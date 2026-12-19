"""Score quality of a velocity flow without the truth: its CBE residual at held-out stars.

WHY. The potential fit consumes the score of p(v | x), d ln p / dx and d ln p / dv, not
ln p. The held-out NLL, which the flow search minimises, is a KL divergence: a wiggle of
wavenumber k and amplitude a costs a² in NLL but k² a² in the score, and a weight
perturbation at the NLL minimum moves the NLL at second order but the score at first. So
flows that tie in NLL differ in their gradients, and on a mock with a known potential the
NLL-best flow was not the one that recovered the potential best.

WHAT. The fit sees the score only through the CBE operator, the derivative along the
phase-space flow X = (v - u, -(grad Phi + w)), which is divergence-free. For the true
potential and density, X . grad ln f = 0, so the mean square of the residual

    R = (v - u) . (grad_x ln q + grad_x ln n) - (grad Phi + w) . grad_v ln q

at stars drawn from f is exactly the Fisher divergence of ln q along X: the score error
in the one direction the fit uses. With a fixed reference (Phi, n, Omega), a fitted
potential model (`potential.cbe_residual`), the mean |R| of each candidate's score at the
same held-out stars ranks candidates; `paired` gives the difference and its error. Only
first derivatives are needed, and one score file can be scored against any reference
later on the CPU (`residuals`).

Evidence, on a barred mock with a known potential: for a pair of flows tied in NLL, at
2^17 stars of the other half, mean |R| ranks the better one ahead by 18-38% on both halves under
the true force, either flow's own fit, or the other flow's fit, matching the truth's
Omega and rho on both halves and force on one.

WHAT FAILED, kept for comparison (`hessian=True`): the isotropic Hyvärinen score-matching
loss, E_f[1/2 |grad_v ln q|^2 + lap_v ln q] = 1/2 E_f|grad_v ln q - grad_v ln p|^2 + const
(and its x version with a spatial flow and a window w = (1 - r^2/R^2)^2 that removes the
boundary term of a hard spatial cut: E_f[w (1/2 |S|^2 + lap) + grad w . S]). It weights
all six directions alike, mostly ones the fit ignores; it is a small difference of two
large terms (1/2 |s|^2 ~ 24, lap ~ -48), heavy-tailed per star; and on the probe pair it
ranked v38 worse at 3 sigma on the half where v38 recovers the force 35% better. It also
costs 5x more: the Hessian diagonal by nested forward-mode jvps through the ODE
(`flow_vector_fields.with_adjoint(..., diffrax.ForwardMode())`; the default adjoint
admits no second derivative, and central differences at h = 1e-2 were 6% off).

UNITS. eta in data units (kpc, 100 km/s); R in (100 km/s)/kpc, as `potential.cbe_residual`.

    python -m deeppot.score_quality --data D.h5 --rows 131072 --flow-dirs A B ... --out-dir OUT \\
        [--reference-potential P ...] [--max-distance-kpc 4] [--ref NAME] [--hessian [--spatial-flow S] [--window-kpc 4]]

writes OUT/<name>.npz per flow (skipped when present for the same rows) and OUT/table.md
with mean |R| under each reference, paired against `--ref` (default: the first flow).
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from deeppot.utils import FAST_MAX_STEPS, FULL_MAX_STEPS, two_pass_logp

DEFAULTS = {"rows": 65536, "batch_size": 2048, "window_kpc": None, "hessian": False, "reference_potential": None}


# ----------------------------------------------------------------------------------------
# Derivatives through the ODE
# ----------------------------------------------------------------------------------------
def _value_grad_hdiag(f, e):
    """f(e), grad f(e) and the diagonal of its Hessian, by nested forward-mode jvps."""
    import jax
    import jax.numpy as jnp
    eye = jnp.eye(e.shape[0], dtype=e.dtype)

    def along(x, u):
        return jax.jvp(f, (x,), (u,))[1]

    g = jax.vmap(lambda u: along(e, u))(eye)
    h = jax.vmap(lambda u: jax.jvp(lambda x: along(x, u), (e,), (u,))[1])(eye)
    return jnp.concatenate([f(e)[None], g, h])


def _terms_fn(flow, which, hessian=True):
    """Jitted (eta_batch, theta_batch or None) -> (n, 1 + 2d): ln q, grad, Hessian diagonal,
    or (n, 1 + d) without the Hessian (reverse mode, the default adjoint).

    `which` is "velocity" (ln p(v | x), d = 6, derivatives in eta at fixed theta) or
    "spatial" (ln n(x), d = 3). With `hessian`, `flow` must carry the ForwardMode adjoint.
    """
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    if which == "velocity":
        def f(m, e, th):
            return m.log_prob_velocity_given_position(e, th) if th is not None else m.log_prob_velocity_given_position(e)
    else:
        def f(m, e, th):
            return m.log_prob_position(e, th) if th is not None else m.log_prob_position(e)

    def one(m, e, th):
        g = lambda x: f(m, x, th)
        if hessian:
            return _value_grad_hdiag(g, e)
        val, grad = jax.value_and_grad(g)(e)
        return jnp.concatenate([val[None], grad])

    def batch(m, eb, tb):
        if tb is None:
            return jax.vmap(lambda e: one(m, e, None))(eb)
        return jax.vmap(lambda e, th: one(m, e, th))(eb, tb)
    return eqx.filter_jit(batch)


def score_terms(flow, eta, *, theta=None, batch_size=DEFAULTS["batch_size"], spatial=None, hessian=True,
                fast_cap=FAST_MAX_STEPS, full_cap=FULL_MAX_STEPS):
    """ln q, its gradient and (with `hessian`) Hessian diagonal at each row of `eta` (n, 6), as float64.

    Returns `lnp` (n,), `s` (n, 6) = d ln q / d eta, `hdiag` (n, 6) or None, `n_slow` and
    `rate` (rows/s) as `two_pass_logp` reports them; with `spatial` (a flow whose
    `log_prob_position` is ln n_hat) also `lnn`, `g` (n, 3), `hdiag_n` (n, 3) or None. NaN
    where a solve stalled. Rows are solved in fixed batches, so two flows scored on the same
    rows see the same batches.
    """
    import diffrax
    import jax.numpy as jnp
    from deeppot.flow_vector_fields import with_adjoint, with_solver_limits
    eta = np.asarray(eta, np.float32)
    th = None if theta is None else np.asarray(theta, np.float32)

    def run(model, which, x):
        fn = _terms_fn(model, which, hessian)
        capped = {}

        def evaluate(cap, xb):
            if cap not in capped:
                m = with_solver_limits(model, cap, throw=False)
                capped[cap] = with_adjoint(m, diffrax.ForwardMode()) if hessian else m
            e, t = (xb[:, :-th.shape[1]], xb[:, -th.shape[1]:]) if th is not None else (xb, None)
            return fn(capped[cap], jnp.asarray(e), None if t is None else jnp.asarray(t))

        rows = x if th is None else np.concatenate([x, th], axis=1)
        out, n_slow, rate, n_done = two_pass_logp(evaluate, rows, batch_size, fast_cap, full_cap)
        return out, n_slow, rate

    out, n_slow, rate = run(flow, "velocity", eta)
    res = dict(lnp=out[:, 0], s=out[:, 1:7], hdiag=out[:, 7:13] if hessian else None, n_slow=int(n_slow), rate=rate)
    if spatial is not None:
        outn, n_slow_n, _ = run(spatial, "spatial", eta[:, :3])
        res.update(lnn=outn[:, 0], g=outn[:, 1:4], hdiag_n=outn[:, 4:7] if hessian else None, n_slow_n=int(n_slow_n))
    return res


# ----------------------------------------------------------------------------------------
# The CBE residual against a reference potential
# ----------------------------------------------------------------------------------------
def residuals(reference, eta, s, theta=None, batch_size=65536, mask_file=None):
    """R at each row for the scores `s` (n, 6) = d ln q / d eta and a fitted potential model
    `reference` (its Phi, ln n and frame), as float64; NaN where `s` is, and outside the
    potential's training mask `mask_file` (`utils.get_mask_eta`: R there is extrapolation)."""
    from deeppot.potential import cbe_residual
    from deeppot.utils import get_mask_eta
    eta, s = np.asarray(eta, np.float32), np.asarray(s, np.float32)
    R = np.asarray(cbe_residual(reference, eta[:, :3], eta[:, 3:], s[:, :3], s[:, 3:], batch_size=batch_size,
                                theta=theta), np.float64)
    if mask_file is not None:
        R[~get_mask_eta(eta.astype(np.float64), mask_file)[0]] = np.nan
    return R


def cbe_summary(R, weights):
    """Weighted mean |R| and its standard error; NaN rows dropped."""
    return ratio_mean(np.abs(R), weights)


def force_term(reference, eta, s, theta=None, batch_size=65536, mask_file=None):
    """(grad Phi_ref + w) . grad_v ln q at each row: the scale `cbe_rel` divides R by. It is
    R(s = 0) - R(s_x = 0), so the ln n term cancels. NaN where `residuals` gives NaN."""
    s = np.asarray(s, np.float32)
    z = np.zeros_like(s)
    zx = np.concatenate([z[:, :3], s[:, 3:]], axis=1)
    kw = dict(theta=theta, batch_size=batch_size, mask_file=mask_file)
    return residuals(reference, eta, z, **kw) - residuals(reference, eta, zx, **kw)


def cbe_rel(R, F, weights):
    """Mean |R| / mean |F|, F the `force_term`, on the rows where both are finite.

    R is linear in the score, so a smaller score (an underfit or over-smooth flow) lowers mean
    |R| whatever it does to the potential: on the scaling lane's 256k lr probe, lr 1e-4
    underfit (force error 0.115 against 0.044) yet R_true fell from 0.251 to 0.175. Without
    a ln n term in the reference this ratio does not change when the score is scaled. With
    one, R's ln n part stays fixed while the force term shrinks, so a smaller score scores
    worse, not better."""
    ok = np.isfinite(R) & np.isfinite(F)
    return ratio_mean(np.abs(R[ok]), weights[ok])[0] / ratio_mean(np.abs(F[ok]), weights[ok])[0]


# ----------------------------------------------------------------------------------------
# The Hyvärinen terms, the window, and summaries
# ----------------------------------------------------------------------------------------
def window(x, radius_kpc=None):
    """w(x) = (1 - r^2/R^2)^2 inside R, 0 outside, and grad w; w = 1, grad w = 0 without R."""
    x = np.asarray(x, np.float64)
    if radius_kpc is None:
        return np.ones(len(x)), np.zeros_like(x)
    u = 1.0 - np.sum(x ** 2, axis=1) / float(radius_kpc) ** 2
    inside = u > 0
    w = np.where(inside, u ** 2, 0.0)
    gw = np.where(inside[:, None], -4.0 * u[:, None] * x / float(radius_kpc) ** 2, 0.0)
    return w, gw


def per_star(terms, x, window_kpc=None):
    """Per-star contributions: `c_v` (velocity), `c_x` (position, needs the spatial terms,
    else None), and the window `win`. The weighted mean of c over the window mass is the
    Fisher divergence plus a constant (module docstring)."""
    w, gw = window(x, window_kpc)
    s, h = terms["s"], terms["hdiag"]
    c_v = w * (0.5 * np.sum(s[:, 3:] ** 2, axis=1) + np.sum(h[:, 3:], axis=1))
    c_x = None
    if "g" in terms:
        S = s[:, :3] + terms["g"]
        lap = np.sum(h[:, :3], axis=1) + np.sum(terms["hdiag_n"], axis=1)
        c_x = w * (0.5 * np.sum(S ** 2, axis=1) + lap) + np.sum(gw * S, axis=1)
    return dict(c_v=c_v, c_x=c_x, win=w)


def ratio_mean(c, weights, win=None):
    """F = sum(weights c) / sum(weights win) and its standard error (delta method; with
    win = 1 this is the mean and error of `flow_search.paired_delta`). NaN rows are dropped."""
    c, wt = np.asarray(c, np.float64), np.asarray(weights, np.float64)
    win = np.ones_like(c) if win is None else np.asarray(win, np.float64)
    ok = np.isfinite(c)
    c, wt, win = c[ok], wt[ok], win[ok]
    B = np.sum(wt * win)
    F = float(np.sum(wt * c) / B)
    se = float(np.sqrt(np.sum((wt * (c - F * win)) ** 2)) / B)
    return F, se


def paired(c_a, c_b, weights, win=None):
    """F(a) - F(b) on the same rows and its standard error."""
    return ratio_mean(np.asarray(c_a, np.float64) - np.asarray(c_b, np.float64), weights, win)


def evaluate_flow(flow, data, rows, *, batch_size=DEFAULTS["batch_size"], window_kpc=None, spatial=None,
                  hessian=False, reference=None):
    """The one-call evaluation: the first `rows` rows of `data` (eta, weights, optional theta).

    Returns a dict with the per-star arrays `eta`, `weights`, `lnp`, `s` (with `spatial`
    also `lnn`, `g`; with `reference`, a fitted potential model, `R`) and the scalars `nll`,
    `n_rows`, `n_slow`, `rate`, `seconds`, (`cbe_ref`, `cbe_ref_se`, `cbe_rel`). With `hessian` also
    `hdiag`, `c_v`, `win`, `fisher_v`, `fisher_v_se` (and with `spatial` `hdiag_n`, `c_x`,
    `fisher_x`, `fisher_x_se`), the Hyvärinen terms of the module docstring.
    """
    t0 = time.perf_counter()
    eta = np.asarray(data["eta"][:rows], np.float32)
    weights = np.asarray(data["weights"][:rows], np.float64) if "weights" in data else np.ones(len(eta))
    theta = data["theta"][:rows] if "theta" in data and data["theta"] is not None else None
    terms = score_terms(flow, eta, theta=theta, batch_size=batch_size, spatial=spatial, hessian=hessian)
    out = dict(eta=eta, weights=weights.astype(np.float32), lnp=terms["lnp"], s=terms["s"], n_rows=len(eta),
               n_slow=terms["n_slow"], rate=terms["rate"], window_kpc=window_kpc, hessian=bool(hessian))
    if theta is not None:   # kept, so a saved score can be re-scored under a θ-conditioned reference
        out["theta"] = np.asarray(theta, np.float32)
    ok = np.isfinite(terms["lnp"])
    out["nll"] = -float(np.sum(weights[ok] * terms["lnp"][ok]) / np.sum(weights[ok])) if ok.any() else float("nan")
    if spatial is not None:
        out.update(g=terms["g"], lnn=terms["lnn"])
    if hessian:
        ps = per_star(terms, eta[:, :3], window_kpc)
        out.update(hdiag=terms["hdiag"], c_v=ps["c_v"], win=ps["win"])
        out["fisher_v"], out["fisher_v_se"] = ratio_mean(ps["c_v"], weights, ps["win"])
        if spatial is not None:
            out.update(hdiag_n=terms["hdiag_n"], c_x=ps["c_x"])
            out["fisher_x"], out["fisher_x_se"] = ratio_mean(ps["c_x"], weights, ps["win"])
    if reference is not None:
        out["R"] = residuals(reference, eta, terms["s"], theta=theta)
        out["cbe_ref"], out["cbe_ref_se"] = cbe_summary(out["R"], weights)
        out["cbe_rel"] = cbe_rel(out["R"], force_term(reference, eta, terms["s"], theta=theta), weights)
    out["seconds"] = time.perf_counter() - t0
    return out


ARRAY_KEYS = ("eta", "weights", "theta", "lnp", "s", "hdiag", "c_v", "win", "g", "hdiag_n", "lnn", "c_x", "R")
SCALAR_KEYS = ("fisher_v", "fisher_v_se", "fisher_x", "fisher_x_se", "cbe_ref", "cbe_ref_se", "cbe_rel", "nll", "n_rows",
               "n_slow", "rate", "seconds", "window_kpc", "hessian")


def save(path, result, **extra):
    """`result` of `evaluate_flow` as an npz: the arrays, and the scalars in a JSON string `meta`."""
    arrays = {k: result[k] for k in ARRAY_KEYS if result.get(k) is not None}
    meta = {k: result.get(k) for k in SCALAR_KEYS}
    meta.update(extra)
    np.savez(path, meta=json.dumps(meta), **arrays)


def load(path):
    with np.load(path) as z:
        out = {k: z[k] for k in z.files if k != "meta"}
        out.update(json.loads(str(z["meta"])))
    return out


def rows_fingerprint(eta):
    """Identifies the scored rows, so two npz files are paired only on the same rows."""
    return hashlib.sha1(np.ascontiguousarray(np.asarray(eta, np.float32)).tobytes()).hexdigest()[:16]


# ----------------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------------
def select_rows(data, rows, max_distance_kpc=None):
    """The first `rows` rows of `data`, after dropping those beyond `max_distance_kpc`
    (`flow_search.eval_selection`), as a data dict."""
    from deeppot.flow_search import eval_selection
    keep = np.flatnonzero(eval_selection(data["eta"], max_distance_kpc))[:rows]
    return {k: v[keep] for k, v in data.items() if k in ("eta", "weights", "theta") and v is not None}


def _name(d):
    p = Path(d).resolve()
    return "__".join(p.parts[-2:])


def write_table(out_dir, names, ref, references=None, mask_file=None):
    """OUT/table.md: NLL, mean |R| under each reference potential (a dict name -> model; R
    computed here from the saved scores), and the Hyvärinen terms where saved, each paired
    against the flow `ref` on the same rows."""
    out_dir = Path(out_dir)
    references = references or {}
    res = {n: load(out_dir / f"{n}.npz") for n in names if (out_dir / f"{n}.npz").exists()}
    r = res[ref]
    fp = rows_fingerprint(r["eta"])
    has_v, has_x = "c_v" in r, "c_x" in r
    absR = {(n, k): np.abs(residuals(m, a["eta"], a["s"], mask_file=mask_file)) for n, a in res.items()
            for k, m in references.items()}
    rel = {(n, k): cbe_rel(absR[(n, k)], force_term(m, a["eta"], a["s"], mask_file=mask_file), np.asarray(a["weights"], np.float64))
           for n, a in res.items() for k, m in references.items()}
    head = "| flow | NLL | Delta NLL | " + "".join(f"mean abs R ({k}) | Delta | rel R | Delta rel | " for k in references)
    head += ("F_v | Delta F_v | " if has_v else "") + ("F_x | Delta F_x | " if has_x else "") + "slow | s |"
    lines = [f"# Score quality on {r['n_rows']} rows" + (f", window {r['window_kpc']} kpc" if r.get("window_kpc") else ""),
             "",
             "mean abs R is the CBE residual of each flow's score at these stars under a fixed reference potential",
             "(its Phi, ln n and Omega)" + (f", at the stars inside {mask_file}" if mask_file else "")
             + "; rel R is mean abs R over mean abs (grad Phi + w) . grad_v ln q, which a smaller score does not lower"
             + " (`cbe_rel`); F_v, F_x are the Hyvärinen terms, kept for comparison (module docstring).",
             f"Delta is against `{ref}` on the same rows, +- its standard error. Lower is better for all.",
             "", head, "|" + "---|" * (head.count("|") - 1)]
    for n in names:
        if n not in res:
            lines.append(f"| {n} | missing |")
            continue
        a = res[n]
        same = rows_fingerprint(a["eta"]) == fp
        row = f"| {n} | {a['nll']:.5f} | " + (f"{a['nll'] - r['nll']:+.5f}" if same else "-") + " | "
        for k in references:
            m, _ = ratio_mean(absR[(n, k)], a["weights"])
            if same:
                d, e = paired(absR[(n, k)], absR[(ref, k)], r["weights"])
                row += f"{m:.5f} | {d:+.5f} +- {e:.5f} ({100 * d / ratio_mean(absR[(ref, k)], r['weights'])[0]:+.1f}%) | "
                row += f"{rel[(n, k)]:.5f} | {100 * (rel[(n, k)] / rel[(ref, k)] - 1):+.1f}% | "
            else:
                row += f"{m:.5f} | - | {rel[(n, k)]:.5f} | - | "
        for key, fk, on in (("c_v", "fisher_v", has_v), ("c_x", "fisher_x", has_x)):
            if on:
                d = "%+.4g +- %.2g" % paired(a[key], r[key], r["weights"], r["win"]) if same and key in a else "-"
                row += f"{a.get(fk, float('nan')):.5g} | {d} | "
        row += f"{a['n_slow']} | {a['seconds']:.0f} |"
        lines.append(row)
    (out_dir / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--flow-dirs", nargs="+", required=True, help="flow directories (fit_all.load_flow)")
    ap.add_argument("--names", nargs="*", help="one per flow dir; default the last two path components")
    ap.add_argument("--reference-potential", nargs="*", default=[], help="fitted potential dirs (fit_all.load_potential)")
    ap.add_argument("--reference-names", nargs="*", help="one per reference; default the last two path components")
    ap.add_argument("--potential-mask", default=None, help="the references' training mask: R only at stars inside it")
    ap.add_argument("--hessian", action="store_true", help="also the Hyvärinen terms (5x the cost; module docstring)")
    ap.add_argument("--spatial-flow", help="flow dir whose spatial part gives ln n_hat (saved as g; F_x with --hessian)")
    ap.add_argument("--rows", type=int, default=DEFAULTS["rows"])
    ap.add_argument("--batch-size", type=int, default=DEFAULTS["batch_size"])
    ap.add_argument("--window-kpc", type=float, default=None)
    ap.add_argument("--max-distance-kpc", type=float, default=None)
    ap.add_argument("--theta-names", nargs="*", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--ref", help="name of the reference flow for the paired deltas (default: the first)")
    args = ap.parse_args(argv)
    from deeppot import fit_all, utils

    names = args.names or [_name(d) for d in args.flow_dirs]
    if len(names) != len(args.flow_dirs):
        raise SystemExit("--names must match --flow-dirs")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data, _ = utils.load_training_data(args.data, theta_names=args.theta_names)
    sub = select_rows(data, args.rows, args.max_distance_kpc)
    fp = rows_fingerprint(sub["eta"])
    ref_names = args.reference_names or [_name(d) for d in args.reference_potential]
    if len(ref_names) != len(args.reference_potential):
        raise SystemExit("--reference-names must match --reference-potential")
    references = {k: fit_all.load_potential(d) for k, d in zip(ref_names, args.reference_potential)}
    spatial = fit_all.load_flow(args.spatial_flow) if args.spatial_flow else None
    for name, d in zip(names, args.flow_dirs):
        f = out_dir / f"{name}.npz"
        if f.exists():
            old = load(f)
            if old.get("rows_fingerprint") == fp and (spatial is None or "g" in old) and (not args.hessian or "c_v" in old):
                print(f"{name}: exists")
                continue
            raise SystemExit(f"{f} exists for other rows or without the terms asked for; use a new --out-dir")
        flow = fit_all.load_flow(d)
        res = evaluate_flow(flow, sub, args.rows, batch_size=args.batch_size, window_kpc=args.window_kpc,
                            spatial=spatial, hessian=args.hessian)
        save(f, res, rows_fingerprint=fp, flow_dir=str(Path(d).resolve()), data=str(Path(args.data).resolve()),
             spatial_flow=str(Path(args.spatial_flow).resolve()) if args.spatial_flow else None,
             max_distance_kpc=args.max_distance_kpc)
        print(f"{name}: NLL {res['nll']:.5f}"
              + (f" F_v {res['fisher_v']:.5g} +- {res['fisher_v_se']:.2g}" if args.hessian else "")
              + f" ({res['n_slow']} slow, {res['rate'] or 0:.0f} rows/s, {res['seconds']:.0f} s)", flush=True)
    write_table(out_dir, names, args.ref or names[0], references, mask_file=args.potential_mask)


if __name__ == "__main__":
    main()
