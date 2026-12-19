"""Choose which EM iteration to keep, from a finished run's history.

Separate from the driver on purpose. Selection reads `history.jsonl` and nothing else, so a
rule can be revised, or a new one tried, without a GPU and without re-running EM. That is
the whole point of running past the optimum and checkpointing every step.

Four truth-free rules. The first two have the same shape -- stop when something stops moving
-- and both failed on the 6D mock at Gaia's noise (x1), which diverges instead of plateauing.

    plateau_data      how far the model's distance distribution has travelled from the
                      observed catalogue (`w1_to_data`)
    plateau_vk        the E-step's posterior parallax variance on a fixed subset of stars,
                      with common random numbers (`v_k`)
    heldout_evidence  early stopping on the observed-data log evidence of stars excluded
                      from training. The likelihood is unbounded on the training stars but
                      not on these
    control_drift     the model's sharpness in pos_l and pos_b. Parallax error moves d and
                      rescales v_l and v_b, radial-velocity error moves v_los, and NOTHING
                      moves l or b -- so sharpening there did not come from deconvolution

`control_drift` is the one to use. It is the only rule with a reason rather than a shape, and
the only one that reads the score, which is where over-sharpening lives: every other
truth-free quantity here is a low-order summary and cannot see it.

Measured against the truth on three runs, as the excess over the best iteration's gradient
error in the radial position and radial velocity components:

    run            plateau_data          plateau_vk         control_drift
    x1             19 (+96.4% / +61.2%)  6 (+6.3% / +8.7%)  2 (+0.0% / +1.4%)
    x2, first run   -                    -                  3 (+0.0% / +2.9%)
    x2, second run  -                    -                  2 (+7.5% / +6.7%)

`drift_tol=0.2` was chosen after seeing these three runs, so those numbers are in-sample. Out of
sample, on three further runs (one warm-started, two cold): +2.0% on the warm null run, the only one with a
divergence to catch; on the two cold runs the drift never reaches 0.2 and the rule returns the
last iteration, +2.7% and +2.6%, inside the 1.8% scatter of a single fit.

`heldout_evidence` does not decide on this data even with 20% of stars held out: on the warm
null run the truth error rises 14% while held-out evidence stays within 2.3e-3 nats, trendless.

WITH COLD STARTS (`mstep.warm_start: false`) the question changes. Nothing diverges, so there
is nothing to stop; the plateau is reached by iteration 3 at x1 and x2 alike, and the best
estimate is the MEAN gradient field of the plateau iterations (0.925 and 1.046 against
single iterations at 1.026 and 1.115). Use the plateau rules as burn-in detectors -- averaging
from where they fire lands within 0.6% of the best possible window -- and do not use
`control_drift`: a fresh fit's thin-direction sharpness scatters by ±20% between seeds, so it
fires at random (iteration 2 on both cold runs, +7.6% and +9.2%).

For scale, the noisy starting fit is 6-21% worse than the best iteration. Iterations near
the plateau differ by only a few percent, so landing exactly on the best one matters less
than stopping after the drop.

`plateau_data` FAILS at x1. There `w1_to_data` has no trend at all: it wanders inside
the Monte Carlo scatter of 100k model draws for all 21 iterations, so the rule fires on a
coincidence of two adjacent values. It picked 4 on a 12-iteration run and 19 on the rerun to
21. Check `w1_to_prev_iter` against its own resampling noise before trusting it, and treat
the two rules disagreeing as the alarm it is.

`truth` exists only on the mock and is what the others are scored against. Rules that needed
half chains were removed: their noise estimate was biased (the halves carry more bias than
the full fit) and they cost an extra fit per iteration without beating these two.
"""
import json
from pathlib import Path

import numpy as np

from deeppot.denoising import metrics

RULES = ("plateau_data", "plateau_vk", "heldout_evidence", "control_drift")
CONTROL_COMPONENTS = ("pos_l", "pos_b")     # the E-step never moves l or b
TRUTH_KEY = ("truth_metrics", "grad_lnp", "error_over_floor_mean")
COMPONENTS = ("pos_r", "pos_l", "pos_b", "vel_r", "vel_l", "vel_b")


def load_history(run_dir):
    """Read `history.jsonl` into {iteration: record}, current key names. Later records win."""
    out = {}
    for line in (Path(run_dir) / "history.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        r = metrics.migrate(json.loads(line))
        # Runs made before the half chains were removed wrote one record per chain plus a
        # `_cross` record. Keep the deliverable only, or they would overwrite each other.
        if r.get("chain", "full") != "full":
            continue
        out[r["iteration"]] = r
    return out


def series(hist, *keys, default=np.nan):
    """(iterations, values) down a nested key path; NaN where a record lacks it."""
    ks = sorted(hist)
    vals = []
    for k in ks:
        v = hist[k]
        for key in keys:
            v = (v or {}).get(key) if isinstance(v, dict) else None
        vals.append(default if v is None else float(v))
    return np.array(ks), np.array(vals, dtype=float)


def shell_keys(hist):
    """The distance shells any record's truth metrics were also read in, nearest first."""
    keys = {s for r in hist.values()
            for s in ((r.get("truth_metrics") or {}).get("grad_lnp_shells") or {})}
    return sorted(keys, key=lambda s: float(s.split("-")[0]))


def truth_error(hist):
    """(iterations, mean over the six components of the median gradient error)."""
    per_component = [series(hist, "truth_metrics", "grad_lnp", "median_abs_error", c)[1]
                     for c in COMPONENTS]
    return np.array(sorted(hist)), np.mean(per_component, axis=0)


def _plateau(ks, x, tol):
    """First iteration whose step is at most `tol` of the total movement so far.

    Both quantities move fast for a few iterations and then wander, so the rule fires on the
    first small step rather than on a minimum, which would sit wherever the wander happened
    to turn around.
    """
    if not np.isfinite(x).any():
        return -1                    # the run predates this metric; say so rather than guess
    for i in range(2, len(ks)):
        if not (np.isfinite(x[i]) and np.isfinite(x[i - 1]) and np.isfinite(x[0])):
            continue
        total = abs(x[i] - x[0])
        if total > 0 and abs(x[i] - x[i - 1]) <= tol * total:
            return int(ks[i])
    return int(ks[-1]) if len(ks) else -1


def _stop_rising(ks, x, patience):
    """The running maximum, once `patience` iterations have passed without beating it.

    Early stopping, in the ordinary sense. Held-out evidence should rise while denoising is
    recovering real structure and fall once the model sharpens past the data, so its maximum
    is the stopping point -- but it is a noisy series, so a bare argmax would chase the
    largest upward fluctuation.
    """
    if not np.isfinite(x).any():
        return -1
    for i in range(len(ks)):
        head = np.where(np.isfinite(x[:i + 1]), x[:i + 1], -np.inf)
        b = int(np.argmax(head))
        if i - b >= patience:
            return int(ks[b])
    return int(ks[int(np.nanargmax(x))])


def control_drift(hist):
    """(iterations, mean |relative change| since iteration 0) of the control components.

    Parallax error moves d and rescales v_l and v_b; radial-velocity error moves v_los.
    NOTHING in the E-step moves l or b. So the model has no reason from the data to sharpen
    along those two directions, and `median |d ln p / d eta|` there should hold still. When
    it does not, the M-step is putting in structure the E-step never asked for.
    """
    ks = np.array(sorted(hist))
    out = []
    for c in CONTROL_COMPONENTS:
        _, m = series(hist, "truth_free_metrics", "grad_lnp_magnitude", c)
        out.append(np.abs(m / m[0] - 1.0) if len(m) and np.isfinite(m[0]) and m[0] != 0
                   else np.full(len(ks), np.nan))
    return ks, np.mean(out, axis=0)


def _last_within(ks, x, tol):
    """The last iteration before `x` first exceeds `tol`."""
    if not np.isfinite(x).any():
        return -1
    over = np.flatnonzero(np.isfinite(x) & (x > tol))
    return int(ks[max(over[0] - 1, 0)]) if len(over) else int(ks[-1])


def choose(run_dir, rule="plateau_data", tol=0.1, patience=3, drift_tol=0.2):
    """Pick an iteration. Returns the choice and the series behind it."""
    hist = load_history(run_dir)
    if rule == "truth":
        ks, x = series(hist, *TRUTH_KEY)
        if not np.isfinite(x).any():
            # No `data.reference_flow` in this run, so there is no floor to divide by. The
            # raw median error ranks the iterations the same way; only the scale differs.
            ks, x = truth_error(hist)
        if not np.isfinite(x).any():
            raise ValueError("no truth in this run's history")
        return {"rule": rule, "iteration": int(ks[int(np.nanargmin(x))]), "series": x.tolist()}
    if rule == "heldout_evidence":
        ks, x = series(hist, "truth_free_metrics", "heldout_log_evidence")
        return {"rule": rule, "iteration": _stop_rising(ks, x, patience),
                "series": x.tolist(), "patience": patience}
    if rule == "control_drift":
        ks, x = control_drift(hist)
        return {"rule": rule, "iteration": _last_within(ks, x, drift_tol),
                "series": x.tolist(), "drift_tol": drift_tol}
    keys = {"plateau_data": ("truth_free_metrics", "w1_to_data"),
            "plateau_vk": ("truth_free_metrics", "v_k")}.get(rule)
    if keys is None:
        raise ValueError(f"unknown rule {rule!r}")
    ks, x = series(hist, *keys)
    return {"rule": rule, "iteration": _plateau(ks, x, tol), "series": x.tolist(), "tol": tol}


def is_cold_start(run_dir):
    """True when the run refit its flow from scratch every iteration (`mstep.warm_start`)."""
    cfg = json.loads((Path(run_dir) / "provenance.json").read_text())["config"]
    return cfg.get("mstep", {}).get("warm_start", True) is False


def averaging_window(run_dir, last, tol=0.1, min_len=3, fallback=3):
    """(first, last) iteration to average in a cold-start run, chosen without truth.

    With cold starts nothing diverges: the run climbs to a plateau and then wanders by the
    ~2% scatter of a fresh fit, so the estimate is the average over the plateau. It starts
    at the earlier of the two plateau rules, which on the two `5_em` cold runs was iteration
    3 and 4, within 0.3% of the best possible start. On a run with nothing to deconvolve
    their series never move and both sit at the last iteration; when that leaves fewer than
    `min_len` iterations the window starts at `fallback`, where both measured rungs had
    already plateaued.
    """
    picks = [choose(run_dir, r, tol)["iteration"] for r in ("plateau_data", "plateau_vk")]
    picks = [k for k in picks if k >= 1]
    first = min(picks) if picks else fallback
    if last - first + 1 < min_len:
        first = max(1, min(fallback, last - min_len + 1))
    return first, last


def report(run_dir, tol=0.1, patience=3, drift_tol=0.2):
    """Every rule side by side, with the truth answer when the run has one."""
    hist = load_history(run_dir)
    rules = list(RULES) + (["truth"] if any("truth_metrics" in r for r in hist.values())
                           else [])
    out = {}
    for r in rules:
        try:
            out[r] = choose(run_dir, r, tol=tol, patience=patience, drift_tol=drift_tol)
        except Exception as exc:                       # a rule that cannot fire is data
            out[r] = {"rule": r, "iteration": -1, "error": str(exc)}
    ks, err = series(hist, *TRUTH_KEY)
    if not np.isfinite(err).any():
        ks, err = truth_error(hist)
    if np.isfinite(err).any():
        best = np.nanmin(err)
        shells = {s: series(hist, "truth_metrics", "grad_lnp_shells", s, "error_over_floor_mean")[1]
                  for s in shell_keys(hist)}
        for sel in out.values():
            i = np.flatnonzero(ks == sel["iteration"])
            if len(i):
                sel["truth_error_over_floor"] = float(err[i[0]])
                sel["excess_over_best"] = float(err[i[0]] / best - 1.0)
                if shells:
                    sel["truth_error_over_floor_shells"] = {s: float(v[i[0]]) for s, v in shells.items()}
    # On a cold-started run the deliverable is not one iteration but the plateau: its
    # iterations are independent fits and are combined downstream like any flow ensemble
    # (`flow_sampling.combine_log_prob_and_derivatives`). Say which ones.
    try:
        if is_cold_start(run_dir) and hist:
            first, last = averaging_window(run_dir, max(hist), tol=tol)
            out["plateau_window"] = {"rule": "plateau_window", "iteration": int(first),
                                     "iterations": list(range(int(first), int(last) + 1)),
                                     "models": [f"chains/full/iter_{k:03d}/model.eqx"
                                                for k in range(int(first), int(last) + 1)]}
    except (OSError, KeyError, ValueError):
        pass
    return out


def format_report(rep):
    shells = sorted({k for s in rep.values() for k in s.get("truth_error_over_floor_shells", {})},
                    key=lambda k: float(k.split("-")[0]))
    lines = [f"{'rule':<16} {'iteration':>9} {'error/floor':>12} {'excess':>9}"
             + "".join(f" {k:>12}" for k in shells)]
    for r, s in rep.items():
        if r == "plateau_window":
            lines.append(f"{r:<16} {s['iteration']:>9}   the plateau: iterations "
                         f"{s['iterations'][0]}-{s['iterations'][-1]}, combine their models as an ensemble")
            continue
        te, ex = s.get("truth_error_over_floor"), s.get("excess_over_best")
        sh = s.get("truth_error_over_floor_shells", {})
        lines.append(f"{r:<16} {s['iteration']:>9} "
                     f"{('%.3f' % te) if te is not None else '-':>12} "
                     f"{('%+.1f%%' % (100 * ex)) if ex is not None else '-':>9}"
                     + "".join(f" {('%.3f' % sh[k]) if np.isfinite(sh.get(k, np.nan)) else '-':>12}"
                               for k in shells))
    return "\n".join(lines)
