"""Command line for the denoising experiments.

    dpot-denoise probe  --data ... [--flow ...]    cheap tests; no EM, answers hyperparameters
    dpot-denoise run    --config config.yaml       the EM loop, resumable
    dpot-denoise estep-shard --config config.yaml --iteration K --shard R N
                                                   chunks R mod N of iteration K's E-step, on
                                                   one GPU; `run` then assembles them
    dpot-denoise select --run  outputs/<run>     which iteration to keep
    dpot-denoise plot   --run  outputs/<run>     the figures
    dpot-denoise extra-plots --run outputs/<run> [--distance-mask MASK.h5]
                                                   DF animations and spread diagnostics
    dpot-denoise sample --flow DIR --out F.npy     draws from a trained flow, e.g. the
                                                   no-noise reference for the figures
    dpot-denoise export --run outputs/<run>      the plateau iterations as flow directories
                        [--window 4 5] [--as-flows 0 --out ../models/df]
    dpot-denoise compare-chains --runs em/a em/b ... --out-dir DIR [--twin-scores F.npz]
                                                   the step against the scatter between
                                                   chains; with twin scores, the error
                                                   against a noise-free fit (CPU)
    dpot-denoise twin-scores --run em/a --flows DIR... --out F.npz
                                                   noise-free flows scored at the run's
                                                   evaluation points (GPU), for the above

`probe` is the one to run first on a new dataset. It says which coordinates carry the
blur, how much leverage the prior has, how fine a structure the data can support, and what
an EM iteration will cost at a target star count.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def _load_cfg(path):
    import yaml
    path = Path(path)
    cfg = yaml.safe_load(path.read_text())
    cfg["_config_dir"] = str(path.parent)
    return cfg


def _read_data(path):
    import h5py
    with h5py.File(path, "r") as f:
        out = {"attrs": dict(f["eta"].attrs), "eta": f["eta"][:]}
        for k in ("astrom", "astrom_clean", "astrom_errors", "eta_clean",
                  "truth_dlnf_deta", "truth_dlnp_deta", "dlnf_deta", "dlnp_deta"):
            if k in f:
                out[k] = f[k][:]
    return out


def cmd_probe(args):
    from deeppot.denoising import probes
    d = _read_data(args.data)
    astrom = d["astrom"].astype(np.float64)
    err = d["astrom_errors"].astype(np.float64)
    score = d.get("truth_dlnf_deta", d.get("dlnf_deta"))
    # The stored truth score sits at the CLEAN positions, so the leverage probe must take
    # its derivative direction there too. Everything else uses the observed astrometry.
    astrom_score = d["astrom_clean"].astype(np.float64) if (
        "truth_dlnf_deta" in d and "astrom_clean" in d) else astrom
    out = {}

    if args.which in ("all", "blur"):
        out["blur_budget"] = probes.blur_budget(astrom_score, err, score)
        dist = float(np.median(1.0 / astrom[:, 2]))
        out["resolution"] = probes.resolution_limits(err, len(astrom), typical_distance_kpc=dist)
        print("\n=== where the blur is, and how much the prior can undo ===")
        for k, v in out["blur_budget"]["share"].items():
            print(f"  {k:<16} {v * 100:6.2f}% of the 1-sigma displacement variance")
        if score is not None:
            print("\n  leverage sigma^2 J (fraction of the error variance the prior can shrink):")
            print(f"  {'coord':<16}{'rung':>6}{'mean':>9}{'median':>9}{'p90':>9}")
            for c, rungs in out["blur_budget"]["leverage"].items():
                for r, s in rungs.items():
                    print(f"  {c:<16}{r:>6}{s['mean']:9.4f}{s['median']:9.4f}{s['p90']:9.4f}")
        print(f"\n=== finest structure the data support (N = {len(astrom):,}) ===")
        print(f"  {'rung':>5}{'sigma_plx':>11}{'k_max':>9}{'res [kpc]':>11}{'max amp':>10}")
        for r in out["resolution"]["rows"]:
            print(f"  x{r['multiplier']:<4.0f}{r['sigma_plx_median']:11.4f}"
                  f"{r['k_max_per_mas']:9.1f}{r.get('resolution_kpc', float('nan')):11.3f}"
                  f"{r['max_amplification']:10.1f}")

    if args.which in ("all", "proposal"):
        out["proposal"] = probes.proposal_check(astrom[:5000], err[:5000], d_max_kpc=args.d_max)
        p = out["proposal"]
        print("\n=== proposal ===")
        print(f"  KS vs exact target: min p-value {p['min_ks_pvalue']:.3f} "
              f"(> 0.01 means it is sampling what it should)")
        print(f"  Gaussian mass removed by the truncation: {p['mean_mass_below_truncation']:.2e} "
              "on average")
        print(f"  stars with no support above the truncation: {p['frac_without_support']:.4%}")

    if args.flow and args.which in ("all", "draws", "cost"):
        from deeppot import fit_all
        from deeppot.denoising import driver
        flow = fit_all.load_flow(args.flow)
        cfg = dict(driver.DEFAULTS["estep"], d_max_kpc=args.d_max)
        # A flow conditioned on θ reads the stars' labels from the data file, by its names.
        theta = None
        if getattr(flow, "theta_dim", 0):
            import h5py
            from deeppot import utils
            with h5py.File(args.data, "r") as f:
                theta = utils.read_theta(f, flow.theta_names)
        if args.which in ("all", "draws"):
            out["draw_scan"] = probes.draw_scan(flow, astrom, err, cfg,
                                                n_stars=args.n_stars, seed=0, theta_obs=theta)
            print("\n=== n_draws ladder (does the fixed point stop moving?) ===")
            print(f"  {'M':>4}{'ESS/M':>9}{'ESS p10':>10}{'shift [sig]':>13}{'seconds':>9}")
            for r in out["draw_scan"]["rows"]:
                print(f"  {r['n_draws']:>4}{r['ess_over_m']:9.3f}{r['ess_p10']:10.2f}"
                      f"{r['mean_shift_vs_largest_sigma']:13.4f}{r['seconds']:9.1f}")
        if args.which in ("all", "cost"):
            out["cost"] = probes.cost_model(flow, d["eta"], n_target=args.n_target,
                                            n_draws=cfg["n_draws"],
                                            batch_size=cfg["log_prob_batch"],
                                            step_seconds=args.step_seconds, theta=theta)
            c = out["cost"]
            print("\n=== cost model ===")
            print(f"  log_prob {c['log_prob_per_second']:.0f} points/s at batch {c['log_prob_batch']}")
            for tag in ("here", "target"):
                p = c[tag]
                print(f"  {tag:<7} n={p['n_star']:>10,}  E-step {p['e_step_hours']:7.2f} h"
                      + (f"  M-step {p['m_step_hours']:.2f} h" if p["m_step_hours"] else ""))
            print(f"  {c['note']}")

    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=2, default=float) + "\n")
        print(f"\nwrote {args.out}")


def cmd_run(args):
    from deeppot.denoising import driver
    cfg = _load_cfg(args.config)
    if args.iterations is not None:
        # Extending a finished run is a resume: raise this and rerun the same command.
        # Setting it to 0 trains only iteration 0, which is the noisy baseline.
        cfg.setdefault("em", {})["n_iterations"] = args.iterations
    run_dir = Path(args.run or (Path(cfg["_config_dir"]) / cfg["out"]))
    driver.run_em(cfg, run_dir, resume=not args.no_resume)


def cmd_estep_shard(args):
    from deeppot.denoising import driver
    cfg = _load_cfg(args.config)
    run_dir = Path(args.run or (Path(cfg["_config_dir"]) / cfg["out"]))
    driver.estep_shard(cfg, run_dir, args.iteration, args.shard)


def cmd_select(args):
    from deeppot.denoising import selection
    rep = selection.report(args.run, tol=args.tol, patience=args.patience,
                           drift_tol=args.drift_tol)
    print(selection.format_report(rep))
    if args.out:
        Path(args.out).write_text(json.dumps(rep, indent=2) + "\n")


def cmd_remake_metrics(args):
    from deeppot.denoising import metrics
    out = metrics.remake(args.run, shells=args.shell)
    print(f"rewrote {len(out['files'])} metrics.json files "
          f"(iterations {out['iterations'][0]}-{out['iterations'][-1]})")
    print("history.jsonl rebuilt" if out["history_rebuilt"] else
          "history.jsonl left alone: its iterations do not match what is on disk")


def cmd_plot(args):
    import h5py
    from deeppot.denoising import plots, selection
    run = Path(args.run)
    out = run / "plots"
    plots.plot_history(run, out / "history.png", tol=args.tol)

    # The iteration to label as selected: `control_drift` on a warm-started run; on a
    # cold-started run the estimate is the plateau average, so the label is the window's
    # first iteration (`selection.py` says why the plateau rules must not pick single
    # iterations there).
    hist = selection.load_history(run)
    if selection.is_cold_start(run):
        sel = selection.averaging_window(run, max(hist), tol=args.tol)[0]
    else:
        sel = selection.choose(run, "control_drift")["iteration"]
    for k in (sel, 0):
        f = run / "chains" / "full" / f"iter_{k:03d}" / "blur_consistency.json"
        if f.exists():
            plots.plot_blur_consistency(
                json.loads(f.read_text()), out / f"blur_iter{k:03d}.png",
                title=f"Blur consistency at iteration {k}"
                      f"{' (selected)' if k == sel else ' (noisy baseline)'}")

    # Score error at the noisy baseline vs the selected iteration.
    paths = {f"iter {k} ({lbl})": run / "chains" / "full" / f"iter_{k:03d}" / "dlnp_eval.npy"
             for k, lbl in ((0, "noisy baseline"), (sel, "selected"))}
    if all(p.exists() for p in paths.values()):
        with h5py.File(run / "eval_set.h5", "r") as f:
            ev = {"eta": f["eta"][:],
                  "truth": {k[6:]: f[k][:] for k in f if k.startswith("truth_")}}
        plots.plot_scores(ev, {k: np.load(v) for k, v in paths.items()},
                          out / "scores.png")

    # The DF at every iteration with saved samples, then all iterations together.
    refs = _refs_from_run(run, args.reference_samples, args.density_reference)
    for s in sorted((run / "chains" / "full").glob("iter_*/samples.npy")):
        plots.plot_iteration(run, int(s.parent.name.split("_")[1]), refs, overwrite=True)
    plots.plot_convergence(run, refs)
    print(f"figures in {out}")


def _refs_from_run(run, reference_samples=None, density_reference=None, *,
                   distance_mask=None, r_max=None, include_shots=True):
    """The figures' reference samples, found through the run's provenance.

    The paths in provenance.json are relative to where the run was launched (the directory
    of run.sh), so launch the plotting commands the same way.
    """
    from deeppot.denoising import plots
    prov = json.loads((Path(run) / "provenance.json").read_text())
    data = prov["config"]["data"]
    base = Path(prov["config"].get("_config_dir", "."))
    reference = reference_samples or (
        base / data["reference_samples"] if data.get("reference_samples") else None)
    density = density_reference or (
        base / data["density_reference"] if data.get("density_reference") else None)
    mstep = prov["config"].get("mstep", {})
    return plots.load_references(
        prov["train_file"], base / data["truth_test"] if data.get("truth_test") else None,
        reference, density, distance_mask=distance_mask, r_max=r_max, include_shots=include_shots,
        keep_cap=float(mstep["keep_weight_cap"]) if mstep.get("keep_weights") else None)


def cmd_extra_plots(args):
    from tempfile import TemporaryDirectory

    from deeppot.denoising import plots
    run = Path(args.run)
    out = Path(args.out_dir) if args.out_dir else run / "plots_extra"
    cut_out = out / "plots_4kpc"
    if args.distance_mask and not args.gifs_only and not Path(args.distance_mask).is_file():
        raise SystemExit(f"Distance mask not found: {args.distance_mask}")

    def draw(folder, distance_mask=None, frames_dir=None):
        refs = _refs_from_run(run, args.reference_samples, args.density_reference,
                              include_shots=False, distance_mask=distance_mask,
                              r_max=4.0 if distance_mask else None)
        window = args.average_window
        plots.plot_df_series(run, refs, folder, iterations=args.iterations, frames_dir=frames_dir,
                             average_window=window)
        plots.plot_velocity_spread(run, refs, out_path=folder / "velocity_spread.png",
                                   average_window=window)
        plots.plot_plateau_spread(run, refs, out_path=folder / "plateau_spread.png",
                                   average_window=window)
        pairs = plots.MASKED_BENCHMARK_PAIRS if distance_mask else plots.BENCHMARK_PAIRS
        plots.plot_benchmark_marginals(run, refs, iterations=args.iterations, out_dir=folder,
                                        frames_dir=frames_dir, pairs=pairs, average_window=window)
        print(f"figures in {folder}")

    def animate(folder, frames_dir=None, fallback_to_plots=False):
        plots.write_animations(run, frame_s=args.frame_seconds, hold_s=args.hold_seconds,
                               out_dir=folder, frames_dir=frames_dir or folder,
                               average_dir=folder, iterations=args.iterations,
                               fallback_to_plots=fallback_to_plots)

    if args.gifs_only:
        animate(out, fallback_to_plots=args.out_dir is None)
        if (cut_out / "iterations").is_dir():
            animate(cut_out)
        return

    draw(out)
    animate(out)
    if args.distance_mask:
        with TemporaryDirectory(prefix="deeppot-em-frames-") as frames_dir:
            draw(cut_out, distance_mask=args.distance_mask, frames_dir=frames_dir)
            animate(cut_out, frames_dir=frames_dir)


def cmd_export(args):
    """The plateau iterations of a cold-started run as ordinary flow directories.

    A cold-started iteration is a refit from scratch on a fresh E-step sample, so the
    iterations of the plateau are an ensemble. An iteration's `model.eqx` is
    `eqx.tree_serialise_leaves` of the class the flow trainer saves, so it becomes a flow
    directory by copying two files: the run's `chains/full/models/metadata.json` and
    `iter_<k>/model.eqx` as `flow-0_model.eqx`. `fit_all.load_flow` then loads it, and
    `flow_sampling` and the workflow treat it like any other member. Each directory also
    gets `em_provenance.json` (run, iteration, rule). Copies, not links, so nothing done to
    a member can reach the run. A directory that exists is left alone.

    Without `--as-flows` the members are `<out>/iter_<kkk>/`, listed in `<out>/flows.txt`
    with `<out>/provenance.json`. With `--as-flows I` they are `<out>/flow_<I>`, `flow_<I+1>`,
    ..., a run's `outputs/<source>/models/df/` layout, so several runs can fill one
    ensemble.
    """
    import shutil
    from datetime import datetime
    import deeppot
    from deeppot.denoising import selection
    run = Path(args.run)
    chain = run / "chains" / "full"
    on_disk = sorted(int(p.parent.name.split("_")[1]) for p in chain.glob("iter_*/model.eqx"))
    if not on_disk:
        raise SystemExit(f"no iteration with a model in {chain}")
    if args.window is not None:
        first, last, rule = args.window[0], args.window[1], "given"
    elif selection.is_cold_start(run):
        first, last = selection.averaging_window(run, last=on_disk[-1])
        rule = "selection.averaging_window"
    else:
        raise SystemExit("a warm-started run has no plateau ensemble; give --window")
    iterations = [k for k in on_disk if first <= k <= last]
    if len(iterations) != last - first + 1 and rule == "given":
        raise SystemExit(f"the window {first}-{last} asks for iterations not on disk ({on_disk})")
    if not iterations:
        raise SystemExit(f"no iteration of {on_disk} inside the window {first}-{last}")
    out = Path(args.out) if args.out else run / "export"
    out.mkdir(parents=True, exist_ok=True)
    stamp = {"run": str(run), "rule": rule, "window": [first, last], "iterations_on_disk": on_disk,
             "made_at": datetime.now().isoformat(timespec="seconds"), **deeppot.provenance()}
    names = [f"iter_{k:03d}" if args.as_flows is None else f"flow_{args.as_flows + j}"
             for j, k in enumerate(iterations)]
    for k, name in zip(iterations, names):
        dst = out / name
        if dst.exists():
            print(f"  {dst} exists; left alone")
            continue
        tmp = out / f".{name}.partial"
        if tmp.exists():
            shutil.rmtree(tmp)      # our own unfinished copy from an interrupted export
        tmp.mkdir()
        shutil.copy2(chain / "models" / "metadata.json", tmp / "metadata.json")
        shutil.copy2(chain / f"iter_{k:03d}" / "model.eqx", tmp / "flow-0_model.eqx")
        (tmp / "em_provenance.json").write_text(json.dumps({**stamp, "iteration": k}, indent=2) + "\n")
        tmp.rename(dst)
        print(f"  wrote {dst} (iteration {k})")
    if args.as_flows is None:
        (out / "flows.txt").write_text("".join(f"{n}\n" for n in names))
        (out / "provenance.json").write_text(json.dumps({**stamp, "iterations": iterations}, indent=2) + "\n")
    print(f"{len(iterations)} member(s), iterations {first}-{last} ({rule}) -> {out}")


def cmd_sample(args):
    """Draws from a trained flow, with the same key and step cap the EM runs use."""
    from deeppot import fit_all
    from deeppot.denoising import driver
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} already exists. Choose another --out; it is not overwritten.")
    flow = fit_all.load_flow(args.flow)
    samples, n_capped = driver.sample_model(flow, args.n, seed=args.seed,
                                            max_steps=args.max_steps)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, samples)
    print(f"wrote {len(samples):,} samples to {out} ({n_capped} dropped at the ODE step cap)")


def cmd_compare_chains(args):
    from deeppot.denoising import plots
    runs = {Path(r).name: Path(r) for r in args.runs}
    if len(runs) != len(args.runs):
        raise SystemExit("give chains with distinct directory names (em/a em/b ...)")
    out = Path(args.out_dir)
    plots.plot_chain_agreement(runs, out / "chain_agreement.png")
    if args.twin_scores:
        plots.plot_twin_error(runs, args.twin_scores, out / "twin_error.png")


def cmd_twin_scores(args):
    """Each noise-free flow's score at a run's evaluation points, with the run's batching."""
    import h5py
    from deeppot import fit_all
    from deeppot.denoising import metrics
    run, out = Path(args.run), Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} already exists. Choose another --out; it is not overwritten.")
    with h5py.File(run / "eval_set.h5", "r") as f:
        eta, index = f["eta"][:], f["index"][:]
    batch = json.loads((run / "provenance.json").read_text())["config"]["eval"]["grad_batch_size"]
    dlnp, lnp = [], []
    for d in args.flows:
        _, _, lp, g = metrics.model_scores(fit_all.load_flow(d), eta, batch)
        dlnp.append(g)
        lnp.append(lp)
        print(f"scored {d}", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, eta=eta, index=index, dlnp=np.stack(dlnp).astype("f4"),
             lnp=np.stack(lnp).astype("f4"), flows=np.array([str(d) for d in args.flows]),
             run=str(run), grad_batch_size=batch)
    print(f"wrote {out}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("probe", help="cheap tests; no EM")
    p.add_argument("--data", required=True)
    p.add_argument("--flow", default=None, help="a trained flow, for the draws/cost probes")
    p.add_argument("--which", default="all",
                   choices=["all", "blur", "proposal", "draws", "cost"])
    p.add_argument("--d-max", type=float, default=8.0)
    p.add_argument("--n-stars", type=int, default=4000)
    p.add_argument("--n-target", type=int, default=4_000_000)
    p.add_argument("--step-seconds", type=float, default=0.010)
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_probe)

    p = sub.add_parser("run", help="the EM loop")
    p.add_argument("--config", required=True)
    p.add_argument("--run", default=None)
    p.add_argument("--iterations", type=int, default=None,
                   help="override n_iterations. 0 trains only the noisy baseline; "
                        "raising it on a finished run extends it by resuming.")
    p.add_argument("--no-resume", action="store_true")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("estep-shard", help="one shard of an iteration's E-step")
    p.add_argument("--config", required=True)
    p.add_argument("--run", default=None)
    p.add_argument("--iteration", type=int, required=True, help="the iteration whose E-step this is (>= 1)")
    p.add_argument("--shard", type=int, nargs=2, required=True, metavar=("R", "N"),
                   help="compute the chunks with index R modulo N")
    p.set_defaults(func=cmd_estep_shard)

    p = sub.add_parser("select", help="which iteration to keep")
    p.add_argument("--run", required=True)
    p.add_argument("--tol", type=float, default=0.1,
                   help="a rule fires when its quantity moves less than this fraction of its total movement")
    p.add_argument("--patience", type=int, default=3,
                   help="heldout_evidence: iterations without a new best before it stops")
    p.add_argument("--drift-tol", type=float, default=0.2,
                   help="control_drift: how far the unblurred components' sharpness may move")
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_select)

    p = sub.add_parser("remake-metrics",
                       help="rewrite a finished run's metrics.json with the current key names")
    p.add_argument("--run", required=True)
    p.add_argument("--shell", nargs=2, type=float, action="append", metavar=("LO", "HI"),
                   help="a distance shell [kpc] to add where missing; repeatable. "
                        "Default: eval.shells_kpc of the run's provenance.json")
    p.set_defaults(func=cmd_remake_metrics)

    p = sub.add_parser("plot", help="figures")
    p.add_argument("--run", required=True)
    p.add_argument("--tol", type=float, default=0.1,
                   help="a rule fires when its quantity moves less than this fraction of its total movement")
    p.add_argument("--reference-samples", default=None,
                   help="samples from the flow trained without noise (`sample`). Overrides "
                        "data.reference_samples from the run's config.")
    p.add_argument("--density-reference", default=None,
                   help="on a mock, the catalogue of the same stars without noise (x0): the "
                        "DF figures are drawn against it instead of the truth file. Overrides "
                        "data.density_reference from the run's config.")
    p.set_defaults(func=cmd_plot)

    p = sub.add_parser("sample", help="draws from a trained flow")
    p.add_argument("--flow", required=True, help="a flow directory, as written by fit_all")
    p.add_argument("--out", required=True, help="an .npy file; refused if it exists")
    p.add_argument("--n", type=int, default=100_000,
                   help="match metrics.n_model_samples of the runs it will be compared with")
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--max-steps", type=int, default=2048, help="ODE step cap per draw")
    p.set_defaults(func=cmd_sample)

    p = sub.add_parser("export", help="the plateau iterations as flow directories")
    p.add_argument("--run", required=True)
    p.add_argument("--window", type=int, nargs=2, default=None, metavar=("FIRST", "LAST"),
                   help="default: selection.averaging_window of a cold-started run")
    p.add_argument("--out", default=None, help="default <run>/export")
    p.add_argument("--as-flows", type=int, default=None, metavar="I",
                   help="name the members flow_<I>, flow_<I+1>, ... (a run's models/df/ layout)")
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("extra-plots",
                       help="flow-benchmark 2D marginals per iteration, and GIFs of every "
                            "per-iteration figure, into plots_extra/")
    p.add_argument("--run", required=True)
    p.add_argument("--out-dir", help="output directory (default: <run>/plots_extra)")
    p.add_argument("--distance-mask", help="HEALPix max-distance HDF5 file. Also draw the "
                   "4 kpc animations and spread plots in plots_4kpc/ using this mask. "
                   "The animation frames are temporary.")
    p.add_argument("--average-window", type=int, nargs=2, metavar=("FIRST", "LAST"),
                   help="inclusive window for the plotted cold-start average. "
                        "Default: the automatic plateau window.")
    p.add_argument("--reference-samples", help="saved .npy samples from the flow trained on x0. "
                   "Overrides data.reference_samples from the run's config.")
    p.add_argument("--iterations", type=int, nargs="*", default=None,
                   help="only these iterations; default every iteration with saved samples")
    p.add_argument("--frame-seconds", type=float, default=1.0,
                   help="how long each iteration shows in the GIFs")
    p.add_argument("--hold-seconds", type=float, default=3.0,
                   help="how long the first and last iteration show before the GIF loops")
    p.add_argument("--gifs-only", action="store_true",
                   help="rebuild the GIFs from the PNGs on disk without redrawing them")
    p.add_argument("--density-reference", default=None,
                   help="on a mock, the catalogue of the same stars without noise (x0): the "
                        "DF figures are drawn against it instead of the truth file. Overrides "
                        "data.density_reference from the run's config.")
    p.set_defaults(func=cmd_extra_plots)

    p = sub.add_parser("compare-chains",
                       help="the step against the scatter between chains, and the error "
                            "against a noise-free twin")
    p.add_argument("--runs", nargs="+", required=True, help="the chains' run directories")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--twin-scores", help="an .npz from `twin-scores`: also draw twin_error.png")
    p.set_defaults(func=cmd_compare_chains)

    p = sub.add_parser("twin-scores", help="noise-free flows scored at a run's evaluation points")
    p.add_argument("--run", required=True, help="any chain of the run: they share the points")
    p.add_argument("--flows", nargs="+", required=True, help="flow directories, as written by fit_all")
    p.add_argument("--out", required=True, help="an .npz file; refused if it exists")
    p.set_defaults(func=cmd_twin_scores)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
