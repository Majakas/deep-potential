"""The pure parts of the flow search and of the trainer's timeout rule. No GPU, milliseconds."""
import numpy as np
import pytest

from deeppot import flow_search as fs
from deeppot.flow_matching_conditional import is_diverged
from deeppot.utils import projected_training_seconds


def test_paired_nll_pick_uses_model_size_and_exact_scored_rows(tmp_path, capsys):
    def trial(name, value, logp, size, scored=(True, True, True, True)):
        path = tmp_path / name
        path.mkdir()
        np.savez(path / "nll_eval.npz", logp=logp, weights=np.ones(4),
                 rows=np.array([0, len(scored)]), scored=scored)
        return dict(id=name, component="velocity", value=value, dir=path,
                    data_fingerprint="same-data", n_params_estimate=size)

    best = trial("best", 1.0, [-1] * 4, 100)
    tied = trial("tied", 1.01, [-1.1, -0.92, -1.1, -0.92], 80)
    other_rows = trial("other_rows", 1.01, [-1.1, -0.92, -1.1, -0.92], 70,
                       (True, False, True, True, True))
    worse = trial("worse", 1.2, [-1.2] * 4, 60)
    assert fs.pick_paired_nll([best, tied, other_rows, worse]) is tied
    assert "nominal best best" in capsys.readouterr().out


def test_paired_nll_pick_by_cbe_ref_takes_the_lowest_residual_among_the_tied(tmp_path, capsys):
    # Rule (b): the NLL tie set decides who may win; the residual under a reference potential decides who does.
    def trial(name, value, logp, size, cbe):
        path = tmp_path / name
        path.mkdir()
        np.savez(path / "nll_eval.npz", logp=logp, weights=np.ones(4), rows=np.array([0, 4]), scored=[True] * 4)
        return dict(id=name, component="velocity", value=value, dir=path, data_fingerprint="same-data",
                    n_params_estimate=size, cbe_ref=cbe)

    best = trial("best", 1.0, [-1] * 4, 100, 0.05)
    tied = trial("tied", 1.01, [-1.1, -0.92, -1.1, -0.92], 80, 0.04)
    worse = trial("worse", 1.2, [-1.2] * 4, 60, 0.01)          # lowest residual, but not tied on NLL
    rows = [best, tied, worse]
    assert [e[0]["id"] for e in fs.paired_nll_ties(rows)] == ["best", "tied"]
    assert fs.pick_paired_nll(rows, select="cbe_ref") is tied
    assert "tied cbe_ref 0.04000, best cbe_ref 0.05000" in capsys.readouterr().out
    best["cbe_ref"] = 0.03
    assert fs.pick_paired_nll(rows, select="cbe_ref") is best   # not the smaller flow
    tied["cbe_ref"] = None
    with pytest.raises(ValueError, match=r"without a cbe_ref: \['tied'\]"):
        fs.pick_paired_nll(rows, select="cbe_ref")


def options():
    block = {"n_epochs": 500, "batch_size": 17133, "lr_opts": {"init": 3e-4}, "loss_opts": {"kinetic_reg": 0.0},
             "vector_field_opts": {"width": 245, "depth": 31, "time_embedding_dim": 71}}
    return {"df": {"time_scheduler_param": 1.78, "spatial_flow_opts": dict(block),
                   "conditional_velocity_flow_opts": {**block, "time_scheduler_param": 1.6}}}


def test_apply_writes_into_the_component_block():
    o = fs.apply(options(), "velocity", {"width": 128, "init": 1e-3, "time_scheduler_param": 1.9})
    b = o["df"]["conditional_velocity_flow_opts"]
    assert b["vector_field_opts"]["width"] == 128 and b["lr_opts"]["init"] == 1e-3
    assert b["time_scheduler_param"] == 1.9 and o["df"]["time_scheduler_param"] == 1.78


def test_base_values_clip_snap_and_fall_back_to_the_df_level():
    params = {"n_epochs": {"type": "int", "low": 150, "high": 400},
              "time_embedding_dim": {"type": "int", "low": 32, "high": 96, "step": 2},
              "init": {"type": "float", "low": 1e-4, "high": 1e-3, "log": True},
              "time_scheduler_param": {"type": "float", "low": 1.5, "high": 2.0}}
    assert fs.base_values(options(), "spatial", params) == {
        "n_epochs": 400, "time_embedding_dim": 72, "init": 3e-4, "time_scheduler_param": 1.78}
    assert fs.base_values(options(), "velocity", params)["time_scheduler_param"] == 1.6
    assert fs.base_values(options(), "spatial", {"sh_max_l": {"type": "int", "low": 3, "high": 8}}) is None


def test_projection_skips_the_compile_epoch_and_counts_earlier_processes():
    assert projected_training_seconds([30.0, 1.0], 0.0, 2, 100) is None
    # 30 s compile epoch, then 1 s epochs: 32 s so far + 97 more epochs of 1 s.
    assert projected_training_seconds([30.0, 1.0, 1.0], 0.0, 3, 100) == pytest.approx(129.0)
    # A resumed run: 500 s in earlier processes, this process started at epoch 50.
    assert projected_training_seconds([40.0, 2.0, 2.0], 500.0, 53, 100) == pytest.approx(500 + 44 + 47 * 2)


def test_divergence_rule_on_the_two_runs_that_diverged_in_the_gdr3_search():
    # The validation loss went from ~4.4 to ~6e28 and stayed there; the run trained on.
    history = [4.889, 4.52, 4.414, 6.1e28]
    assert is_diverged(1e28, 6.1e28, history, 10.0)
    assert not is_diverged(4.43, 4.414, history[:3], 10.0)
    assert not is_diverged(4.43, 4.60, history[:3] + [4.60], 10.0)     # a bad epoch is not divergence
    assert is_diverged(float("nan"), 4.4, history[:3], 10.0)
    assert is_diverged(4.4, float("inf"), history[:3], 10.0)


def test_eval_rows_stay_inside_the_validation_split():
    # 0.25 of 11 rows is 2.75, which rounds to 3; the split holds int(2.75) = 2 rows.
    assert fs.eval_rows(11, 0.25, 0.25) == 2
    assert fs.eval_rows(982_570, 0.25, 0.25) == 245_642
    # Below the cap the count still rounds.
    assert fs.eval_rows(9_317_176, 0.10, 0.25) == 931_718
    with pytest.raises(ValueError):
        fs.eval_rows(100, 0.30, 0.25)


def test_eval_selection_scores_only_rows_inside_the_distance():
    eta = np.array([[1.0, 0, 0, 5, 5, 5], [0, 7.0, 0, 0, 0, 0], [3.0, 4.0, 1.0, 0, 0, 0]])
    np.testing.assert_array_equal(fs.eval_selection(eta, 6.4), [True, False, True])
    assert fs.eval_selection(eta, None).all()
    # Off by default: a search file without the key scores every evaluation row, as before.
    assert fs.NLL_DEFAULTS["max_distance_kpc"] is None


def rows():
    mk = lambda i, v, t: {"id": f"site_a-v{i}", "root_trial": i, "value": v, "train_seconds": t}
    return [mk(1, 1.000, 9000.0), mk(2, 1.001, 3000.0), mk(3, 1.004, 1000.0)]


def test_pick_best_fastest_within_and_explicit():
    rk = rows()
    assert fs.pick(rk)["id"] == "site_a-v1"
    assert fs.pick(rk, within=0.002)["id"] == "site_a-v2"
    assert fs.pick(rk, within=0.01)["id"] == "site_a-v3"
    assert fs.pick(rk, choice="site_a-v3")["id"] == "site_a-v3"
    assert fs.pick(rk, choice="2")["id"] == "site_a-v2"
    with pytest.raises(ValueError):
        fs.pick(rk, choice="site_a-v9")


def test_pareto_front_is_fastest_first_and_strictly_improving():
    front = fs.pareto_front(rows() + [{"id": "slow-bad", "value": 1.01, "train_seconds": 20000.0}])
    assert [r["id"] for r in front] == ["site_a-v3", "site_a-v2", "site_a-v1"]


def test_paired_delta_is_the_nll_difference_with_its_error():
    rng = np.random.default_rng(0)
    w = rng.uniform(0.1, 1.0, 10000)
    b = rng.normal(0.0, 2.0, 10000)             # per-star log p of the better model
    a = b - 0.01 + rng.normal(0.0, 0.05, 10000)  # 0.01 nats worse, small per-star scatter
    delta, err = fs.paired_delta(a, b, w)
    nll = lambda lp: -np.sum(w * lp) / np.sum(w)
    assert delta == pytest.approx(nll(a) - nll(b))
    assert 0 < err < 0.002 and abs(delta - 0.01) < 5 * err


def test_learning_curve_reads_a_running_and_a_finished_trial(tmp_path):
    from deeppot.flow_matching_conditional import save_train_state
    running = tmp_path / "trials" / "7" / "flow"
    running.mkdir(parents=True)
    # 10 s compile epoch, then 2 s epochs; 4 of 100 epochs done.
    hist = {"val_vel": [5.0, 4.0, 3.5, 3.4], "epoch_seconds_vel": [10.0, 2.0, 2.0, 2.0]}
    save_train_state(running / "train_state_conditional_velocity.npz", (np.zeros(3),),
                     {"loss_history": hist, "epochs": 100, "finished": False, "segment_starts": [0],
                      "saved_at": "2026-09-23T10:00:00"})
    c = fs.learning_curve({"dir": str(running.parent), "component": "velocity"})
    np.testing.assert_allclose(c["hours"] * 3600, [10, 12, 14, 16])
    assert c["epochs_done"] == 4 and not c["training_done"]
    assert c["projected_hours"] * 3600 == pytest.approx(16 + 96 * 2.0)

    done = tmp_path / "trials" / "8" / "flow"
    done.mkdir(parents=True)
    (done / "flow_pos_only-0_loss.json").write_text(
        '{"val_pos": [2.0, 1.5], "epoch_seconds_pos": [5.0, 1.0]}')
    c = fs.learning_curve({"dir": str(done.parent), "component": "spatial", "n_epochs": 2})
    assert c["training_done"] and c["saved_at"] is None and c["epochs_done"] == 2
    assert fs.learning_curve({"dir": str(tmp_path / "trials" / "9"), "component": "spatial"}) is None


def test_the_importance_plot_leaves_matplotlib_style_alone(tmp_path):
    import matplotlib
    import optuna
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    (tmp_path / "site" / "spatial").mkdir(parents=True)
    study = optuna.create_study(study_name="spatial",
                                storage=f"sqlite:///{tmp_path / 'site' / 'spatial' / 'study.db'}")
    study.optimize(lambda t: t.suggest_float("a", 0, 1) + t.suggest_float("b", 0, 1) ** 2, n_trials=8)
    before = dict(matplotlib.rcParams)
    fs.plot_importance(tmp_path / "site", "spatial", tmp_path / "importance.png")
    assert (tmp_path / "importance.png").exists()
    assert matplotlib.rcParams["axes.facecolor"] == before["axes.facecolor"]


def test_workers_get_one_component_each_when_there_are_enough_gpus():
    assert fs.worker_sequences(["spatial", "velocity"], 2) == [["spatial"], ["velocity"]]
    assert fs.worker_sequences(["spatial", "velocity"], 4) == [["spatial"], ["velocity"], ["spatial"], ["velocity"]]
    assert fs.worker_sequences(["spatial", "velocity"], 1) == [["spatial", "velocity"]]
    assert fs.worker_sequences(["velocity"], 2) == [["velocity"], ["velocity"]]


def test_the_potential_component_lives_in_the_phi_block():
    o = {"Phi": {"batch_size": 16384, "lr_opts": {"init": 0.005, "warmup_epochs": 2}, "loss_opts": {"alpha": 1.0},
                 "potential_nn_opts": {"type": "MLP", "width": 128, "depth": 4},
                 "selection_function_opts": {"type": "MLP", "width": 128, "depth": 4}, "n_epochs_selfn": 300}}
    fs.apply(o, "potential", {"phi_width": 256, "n_depth": 3, "init": 1e-3, "alpha": 2.0, "n_epochs_selfn": 50})
    b = o["Phi"]
    assert b["potential_nn_opts"]["width"] == 256 and b["selection_function_opts"]["depth"] == 3
    assert b["lr_opts"]["init"] == 1e-3 and b["loss_opts"]["alpha"] == 2.0 and b["n_epochs_selfn"] == 50
    assert fs.estimate_params(o, "potential") == 2 * 256 ** 2 * 4
    params = {"phi_width": {"type": "int", "low": 64, "high": 384, "step": 32},
              "phi_type": {"type": "categorical", "choices": ["MLP", "ResNet"]},
              "batch_size": {"type": "int", "low": 4096, "high": 8192, "log": True}}
    assert fs.base_values(o, "potential", params) == {"phi_width": 256, "phi_type": "MLP", "batch_size": 8192}
    assert fs.estimate_params(options(), "velocity") == 2 * 245 ** 2 * 31
    assert "potential" not in fs.FLOW_COMPONENTS and "potential" in fs.COMPONENTS


def test_the_n_only_component_shares_the_phi_block_and_counts_only_n():
    o = {"Phi": {"potential_nn_opts": {"type": "MLP", "width": 128, "depth": 4},
                 "selection_function_opts": {"type": "MLP", "width": 128, "depth": 4}, "n_epochs_selfn": 300}}
    fs.apply(o, "n_only", {"n_width": 96, "n_epochs_selfn": 80})
    b = o["Phi"]
    assert b["selection_function_opts"]["width"] == 96 and b["n_epochs_selfn"] == 80
    assert b["potential_nn_opts"]["width"] == 128
    assert fs.estimate_params(o, "n_only") == 2 * 96 ** 2 * 4
    assert "n_only" in fs.FIT_COMPONENTS and "n_only" not in fs.FLOW_COMPONENTS
    assert fs.OBJECTIVE["n_only"] == fs.OBJECTIVE["potential"]


def test_a_study_keeps_the_flow_arch_version_its_trials_were_trained_at(tmp_path):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    from deeppot.flow_ot_flow_matching_conditional import ARCH_VERSION

    def study(name):
        return optuna.create_study(study_name=name, storage=f"sqlite:///{tmp_path / name}.db")

    new = study("new")
    assert fs.study_arch_version(new) == ARCH_VERSION
    assert new.user_attrs["flow_arch_version"] == ARCH_VERSION
    assert fs.study_arch_version(study("pinned"), requested=1) == 1
    with pytest.raises(ValueError):
        fs.study_arch_version(new, requested=ARCH_VERSION + 1)
    # A study with trials and no record predates versions: its trials are version 1.
    old = study("old")
    old.enqueue_trial({"x": 0.5})
    assert fs.study_arch_version(old) == 1 and "flow_arch_version" not in old.user_attrs


def test_warm_start_queues_the_best_finished_trials_moved_into_the_new_ranges(tmp_path):
    import optuna
    from optuna.distributions import FloatDistribution, IntDistribution
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    (tmp_path / "site_b" / "velocity").mkdir(parents=True)
    old = optuna.create_study(study_name="velocity", storage=f"sqlite:///{tmp_path / 'site_b' / 'velocity' / 'study.db'}")
    old.set_user_attr("data_fingerprint", "n=10:abc")
    dists = {"film_depth": IntDistribution(2, 3), "init": FloatDistribution(1e-4, 1e-3, log=True)}
    for value, depth, root in ((1.05, 3, None), (np.inf, 2, None), (1.04, 2, 7), (1.10, 3, None)):
        old.add_trial(optuna.trial.create_trial(params={"film_depth": depth, "init": 2e-4}, distributions=dists,
                                                value=value, user_attrs={} if root is None else {"root_trial": root}))
    new_params = {"film_depth": {"type": "int", "low": 3, "high": 4}, "pos_max_freq": {"type": "int", "low": 2, "high": 64}}
    queued, fingerprint, version = fs.warm_start_trials(tmp_path / "site_b", "velocity", new_params, top=2)
    # Best first; the inf trial is not a finished one; film_depth 2 is clipped to the new low;
    # pos_max_freq, not searched before, and init, not searched now, are left out.
    assert [q[0] for q in queued] == [{"film_depth": 3}, {"film_depth": 3}]
    assert [q[1] for q in queued] == [{"warm_start_from": "site_b-v7", "warm_start_value": 1.04},
                                      {"warm_start_from": "site_b-v0", "warm_start_value": 1.05}]
    assert fingerprint == "n=10:abc" and version == 1


def test_pick_by_score_quality_inside_an_nll_band():
    mk = lambda i, v, t, f: {"id": f"site_a-v{i}", "root_trial": i, "value": v, "train_seconds": t, "cbe_ref": f}
    rk = [mk(1, 1.000, 9000.0, 0.080), mk(2, 1.001, 3000.0, 0.060), mk(3, 1.004, 1000.0, 0.055), mk(4, 1.010, 500.0, None)]
    assert fs.pick(rk, select="cbe_ref")["id"] == "site_a-v3"                       # lowest mean |R| of those scored
    assert fs.pick(rk, select="cbe_ref", nll_within=0.002)["id"] == "site_a-v2"     # v3 is outside the NLL band
    assert fs.pick(rk, select="cbe_ref", within=0.01, nll_within=0.002)["id"] == "site_a-v2"
    assert fs.pick(rk, select="cbe_ref", within=0.03)["id"] == "site_a-v3"          # v1 is tied but slower
    assert fs.pick(rk, select="nll")["id"] == "site_a-v1"
    for r in rk:
        r["cbe_rel"] = {"site_a-v1": 0.09, "site_a-v2": 0.07, "site_a-v3": None}.get(r["id"], r.get("cbe_ref"))
    assert fs.pick(rk, select="cbe_rel")["id"] == "site_a-v2"                       # unscored trials cannot win
    with pytest.raises(ValueError):
        fs.pick(rk, select="cbe_ref", nll_within=-1.0)
    with pytest.raises(ValueError):
        fs.pick(rk, select="median")


def test_pick_records_a_winning_baseline_once_and_keeps_the_mtime_after(tmp_path, monkeypatch):
    # The baseline trial's block is already in the options; its choice was not recorded.
    import json
    import os
    from argparse import Namespace
    tdir = tmp_path / "trial0"
    tdir.mkdir()
    opts = options()
    (tdir / "options.json").write_text(json.dumps(opts))
    row = dict(id="site-s0", component="spatial", value=1.0, dir=str(tdir), train_seconds=10.0)
    monkeypatch.setattr(fs, "collect", lambda dirs: [row])
    monkeypatch.setattr(fs, "ranked", lambda rows, comp: rows)
    monkeypatch.setattr(fs, "pick_paired_nll", lambda rows, cost=None, select="nll": rows[0])
    target = tmp_path / "options.json"
    target.write_text(json.dumps(opts))
    args = Namespace(study_dirs=["s"], component="spatial", options=str(target), out=None, min_trials=1,
                     select="nll", reference_potential=None, potential_mask=None, trial=None)
    fs.cmd_pick(args)
    written = json.loads(target.read_text())
    assert written["selection_provenance"]["spatial"]["trial"] == "site-s0"
    assert written["df"] == opts["df"]
    os.utime(target, (1, 1))
    fs.cmd_pick(args)
    assert os.stat(target).st_mtime == 1


def test_pick_takes_an_explicit_trial_and_records_it_beside_the_nominal_best(tmp_path, monkeypatch):
    import json
    from argparse import Namespace
    rows = []
    for i, (value, width) in enumerate([(1.0, 300), (1.001, 100)]):
        tdir = tmp_path / f"trial{i}"
        tdir.mkdir()
        opts = options()
        opts["df"]["conditional_velocity_flow_opts"] = {"vector_field_opts": {"width": width}}
        (tdir / "options.json").write_text(json.dumps(opts))
        rows.append(dict(id=f"w-v{i}", component="velocity", value=value, dir=str(tdir), root_trial=i,
                         train_seconds=1.0))
    monkeypatch.setattr(fs, "collect", lambda dirs: rows)
    monkeypatch.setattr(fs, "ranked", lambda rs, comp: rs)
    target = tmp_path / "options.json"
    target.write_text(json.dumps(options()))
    args = Namespace(study_dirs=["s"], component="velocity", options=str(target), out=str(tmp_path / "sel.json"),
                     min_trials=1, select="nll", reference_potential=None, potential_mask=None, trial="w-v1")
    fs.cmd_pick(args)
    sel = json.loads((tmp_path / "sel.json").read_text())
    assert sel["df"]["conditional_velocity_flow_opts"]["vector_field_opts"]["width"] == 100
    prov = sel["selection_provenance"]["velocity"]
    assert (prov["trial"], prov["nominal_best"], prov["rule"]) == ("w-v1", "w-v0", "explicit (--trial)")


def test_the_baseline_is_queued_once_even_after_another_worker_began_a_trial(tmp_path):
    # srun starts the workers in no fixed order, so an ordinary worker may begin a trial before
    # the designated one looks; the baseline must still be queued, and only once.
    import optuna
    from optuna.distributions import IntDistribution
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    params = {"n_epochs": {"type": "int", "low": 100, "high": 1000}}
    study = optuna.create_study(study_name="spatial", storage=f"sqlite:///{tmp_path / 'spatial.db'}")
    early = study.ask({"n_epochs": IntDistribution(100, 1000)})
    study.tell(early, 1.0)
    assert fs.queue_baseline(study, options(), "spatial", params) == {"n_epochs": 500}
    assert fs.queue_baseline(study, options(), "spatial", params) is None
    assert [t.user_attrs.get("baseline") for t in study.trials] == [None, True]
    # A seeded study carries on from its source's trials, without a baseline of its own.
    seeded = optuna.create_study(study_name="velocity", storage=f"sqlite:///{tmp_path / 'velocity.db'}")
    seeded.add_trial(optuna.trial.create_trial(params={"n_epochs": 300}, distributions={"n_epochs": IntDistribution(100, 1000)},
                                               value=1.0, user_attrs={"seeded_from": "studies/site_b"}))
    assert fs.queue_baseline(seeded, options(), "spatial", params) is None and len(seeded.trials) == 1


def _claim_queued(db, barrier, out):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    study = optuna.load_study(study_name="spatial", storage=f"sqlite:///{db}")
    barrier.wait()
    lock = fs.claim_lock(db.parent)
    try:
        out.put(study.ask().user_attrs.get("baseline", False))
    finally:
        lock.close()


def test_workers_that_start_together_claim_the_queued_baseline_once(tmp_path):
    # optuna's claim of a queued trial is not atomic on SQLite: without claim_lock, every
    # worker of the GDR4 searches claimed and trained the baseline.
    import multiprocessing as mp
    import optuna
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    db = tmp_path / "spatial.db"
    optuna.create_study(study_name="spatial", storage=f"sqlite:///{db}").enqueue_trial(
        {"n_epochs": 500}, user_attrs={"baseline": True})
    ctx = mp.get_context("spawn")
    barrier, out = ctx.Barrier(6), ctx.Queue()
    procs = [ctx.Process(target=_claim_queued, args=(db, barrier, out)) for _ in range(6)]
    for p in procs:
        p.start()
    claimed = [out.get(timeout=120) for _ in procs]
    for p in procs:
        p.join()
    assert sum(claimed) == 1


def test_the_total_counts_scored_running_and_queued_trials_and_a_dead_trial_once(tmp_path):
    # A launch stopped by hand leaves its trials RUNNING with a stopped heartbeat. Relaunched,
    # each must count once (as its queued copy), and a failed or diverged trial not at all.
    import time
    import optuna
    from optuna.distributions import IntDistribution
    from optuna.trial import TrialState
    dist = {"n_epochs": IntDistribution(100, 1000)}
    cfg = {"heartbeat_interval": 1, "grace_period": 2, "max_retry": 1}
    study = fs.open_study(tmp_path, "spatial", None, cfg)
    study.tell(study.ask(dist), 1.0)
    study.tell(study.ask(dist), float("inf"))
    study.tell(study.ask(dist), state=TrialState.FAIL)
    study.enqueue_trial({"n_epochs": 300})
    running = [study.ask(dist), study.ask(dist)]   # the queued one is served first
    for t in running:
        study._storage.record_heartbeat(t._trial_id)
    assert fs.trials_toward_total(study, tmp_path / "spatial") == 3   # the scored one and the two running
    time.sleep(3)
    assert fs.trials_toward_total(study, tmp_path / "spatial") == 3   # both died: failed, and a copy of each queued
    states = [t.state for t in study.trials]
    assert states.count(TrialState.WAITING) == 2 and states.count(TrialState.FAIL) == 3


def _sweep(tmp_path, cfg, barrier, out, locked):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    study = fs.open_study(tmp_path, "spatial", None, cfg)
    barrier.wait()
    if locked:
        fs.trials_toward_total(study, tmp_path / "spatial")
    else:
        optuna.storages.fail_stale_trials(study)
    out.put(True)


def test_sweeps_at_the_same_moment_queue_one_copy_of_a_dead_trial(tmp_path):
    # Unlocked, every worker that swept at once failed the same dead trial and queued a copy
    # of it: the GDR4 6 kpc spatial search trained its s0 six times, together in one directory.
    import multiprocessing as mp
    import time
    from optuna.distributions import IntDistribution
    from optuna.trial import TrialState
    cfg = {"heartbeat_interval": 1, "grace_period": 1, "max_retry": 3}
    study = fs.open_study(tmp_path, "spatial", None, cfg)
    dead = study.ask({"n_epochs": IntDistribution(100, 1000)})
    study._storage.record_heartbeat(dead._trial_id)
    time.sleep(2)
    ctx = mp.get_context("spawn")
    barrier, out = ctx.Barrier(8), ctx.Queue()
    procs = [ctx.Process(target=_sweep, args=(tmp_path, cfg, barrier, out, True)) for _ in range(8)]
    for p in procs:
        p.start()
    [out.get(timeout=120) for _ in procs]
    for p in procs:
        p.join()
    copies = [t for t in study.get_trials() if fs.trial_root(t) == dead.number and t.number != dead.number]
    assert [t.state for t in copies] == [TrialState.WAITING]


def test_a_copy_of_a_trial_that_runs_or_finished_elsewhere_is_a_duplicate(tmp_path):
    # Copies queued by the unlocked sweeps of older studies are claimed one by one: the first
    # trains, and each later one finds it running (or finished) and is dropped unrun.
    import optuna
    from optuna.distributions import IntDistribution
    from optuna.trial import TrialState
    cfg = {"heartbeat_interval": 60, "grace_period": 600, "max_retry": 3}
    study = fs.open_study(tmp_path, "spatial", None, cfg)
    dead = study.ask({"n_epochs": IntDistribution(100, 1000)})
    study.tell(dead, state=TrialState.FAIL)
    retry = optuna.storages.RetryFailedTrialCallback(max_retry=3)
    for _ in range(3):
        retry(study, study.trials[dead.number])
    first, second = study.ask(), study.ask()
    assert fs.trial_root(first) == fs.trial_root(second) == dead.number
    assert fs.live_copy(study, first) is None              # the earlier copy keeps the directory
    assert fs.live_copy(study, second) == first.number
    study.tell(first, 1.0)
    study.tell(second, state=TrialState.FAIL)
    third = study.ask()
    assert fs.live_copy(study, third) == first.number    # the root has finished
    fresh = study.ask({"n_epochs": IntDistribution(100, 1000)})
    assert fs.live_copy(study, fresh) is None
    assert fs.trials_toward_total(study, tmp_path / "spatial") == 2   # root 0 (scored, and a copy running) and the fresh one


def test_pick_and_stitch_refuse_fewer_finished_trials_than_min_trials(tmp_path, monkeypatch):
    # A launcher picks right after its search: what an earlier or failed search left must not pass.
    import json
    from argparse import Namespace
    rows = []
    for comp, i in (("spatial", 0), ("velocity", 0), ("velocity", 1)):
        tdir = tmp_path / f"{comp}{i}"
        tdir.mkdir()
        (tdir / "options.json").write_text(json.dumps(options()))
        rows.append(dict(id=f"site-{comp[0]}{i}", component=comp, state="COMPLETE", value=1.0 + i, dir=str(tdir),
                         root_trial=i, train_seconds=1.0))
    monkeypatch.setattr(fs, "collect", lambda dirs: rows)
    target = tmp_path / "options.json"
    target.write_text(json.dumps(options()))
    pick = Namespace(study_dirs=["s"], component="velocity", options=str(target), out=None, min_trials=3,
                     select="nll", reference_potential=None, potential_mask=None, trial=None)
    with pytest.raises(SystemExit, match="2 finished velocity trials"):
        fs.cmd_pick(pick)
    pick.min_trials = 2
    fs.cmd_pick(pick)
    assert json.loads(target.read_text())["selection_provenance"]["velocity"]["n_finished"] == 2
    stitch = Namespace(study_dirs=["s"], paired_se=True, within=None, select="nll", reference_potential=None,
                       potential_mask=None, spatial=None, velocity=None, nll_within=None, min_trials=2,
                       out_root=str(tmp_path / "stitched"), options_out=str(tmp_path / "stitched.json"), top=3)
    with pytest.raises(SystemExit, match="1 finished spatial trials"):
        fs.cmd_stitch(stitch)


def test_potential_trials_drop_the_rows_outside_the_mask_before_the_split(tmp_path, monkeypatch):
    # The workflow's potential fit masks before it splits; a trial must train and score on those rows.
    import json
    from argparse import Namespace
    import h5py
    from deeppot import fit_all, utils
    with h5py.File(tmp_path / "mask.h5", "w") as f:
        f.create_dataset("max_distance", data=np.full(12, 2.0, dtype="f4")).attrs["nside"] = 1
    r = np.array([0.5, 1.0, 1.5, 3.0, 4.0])
    eta = np.zeros((5, 6), "f4")
    eta[:, 0] = r
    monkeypatch.setattr(utils, "load_flow_samples", lambda fname: {"eta": eta.copy(), "dlnp_deta": np.ones((5, 6), "f4")})
    seen = {}

    def train_potential(df, *a, **k):
        seen["r"] = np.sort(df["eta"][:, 0])
        raise RuntimeError("stop here")
    monkeypatch.setattr(fit_all, "train_potential", train_potential)
    monkeypatch.setattr(utils, "theta_names_in", lambda fname: [])

    class Trial:
        number = 0
        def set_user_attr(self, k, v):
            pass
    search = tmp_path / "search_space_potential.json"
    search.write_text("{}")
    rec = {}
    args = Namespace(data="grads.h5", component="potential", search=str(search))
    value = fs.potential_trial(Trial(), tmp_path, rec, {"Phi": {}}, args, {"mask_file": "mask.h5"},
                               {"eval_frac": 0.2}, 1.0)
    assert value == np.inf and rec["outcome"] == "failed"
    assert list(seen["r"]) == [0.5, 1.0, 1.5]
    assert (rec["rows_inside_mask"], rec["rows_outside_mask"]) == (3, 2)
    assert json.loads((tmp_path / "trial.json").read_text())["mask_file"].endswith("mask.h5")


def test_stitch_tied_stitches_the_spatial_pick_with_each_tied_velocity_trial(monkeypatch):
    # The reference potential of rule (b) is fitted to all the candidates, so it favours none.
    from argparse import Namespace
    real, calls = fs.cmd_stitch, []
    monkeypatch.setattr(fs, "collect", lambda dirs: [])
    monkeypatch.setattr(fs, "ranked", lambda rows, comp: [])
    monkeypatch.setattr(fs, "paired_nll_ties", lambda rows: [({"id": "w-v3"}, 0.0, 0.0), ({"id": "w-v0"}, 1e-4, 2e-4)])
    monkeypatch.setattr(fs, "cmd_stitch", lambda a: calls.append((a.velocity, a.tied, a.paired_se)))
    args = Namespace(study_dirs=["s"], paired_se=True, tied=True, within=None, select="nll", options_out=None, velocity=None)
    real(args)
    assert calls == [("w-v3", False, True), ("w-v0", False, True)]
    with pytest.raises(SystemExit, match="--tied needs --paired-se"):
        real(Namespace(**{**vars(args), "paired_se": False}))


def test_pick_select_cbe_ref_records_the_tied_trials_and_needs_a_reference(tmp_path, monkeypatch):
    import json
    from argparse import Namespace
    rows = []
    for i, (value, logp, cbe) in enumerate(((1.0, [-1] * 4, 0.05), (1.01, [-1.1, -0.92, -1.1, -0.92], 0.04),
                                            (1.2, [-1.2] * 4, 0.01))):
        tdir = tmp_path / f"v{i}"
        tdir.mkdir()
        (tdir / "options.json").write_text(json.dumps(options()))
        np.savez(tdir / "nll_eval.npz", logp=logp, weights=np.ones(4), rows=np.array([0, 4]), scored=[True] * 4)
        rows.append(dict(id=f"w-v{i}", component="velocity", state="COMPLETE", value=value, dir=str(tdir), root_trial=i,
                         data_fingerprint="same", n_params_estimate=100, train_seconds=1.0, _cbe=cbe))
    monkeypatch.setattr(fs, "collect", lambda dirs: rows)
    monkeypatch.setattr(fs, "attach_cbe", lambda rs, ref, mask=None: [r.update(cbe_ref=r["_cbe"]) for r in rs])
    target = tmp_path / "options.json"
    target.write_text(json.dumps(options()))
    args = Namespace(study_dirs=["s"], component="velocity", options=str(target), out=str(tmp_path / "sel.json"),
                     min_trials=1, select="cbe_ref", reference_potential=None, potential_mask=None, trial=None)
    with pytest.raises(SystemExit, match="needs --reference-potential"):
        fs.cmd_pick(args)
    args.reference_potential = "reference/Phi"
    fs.cmd_pick(args)
    prov = json.loads((tmp_path / "sel.json").read_text())["selection_provenance"]["velocity"]
    assert prov["trial"] == "w-v1" and prov["cbe_ref"] == 0.04 and prov["rule"].endswith("lowest cbe_ref")
    assert set(prov["tied"]) == {"w-v0", "w-v1"} and prov["reference_potential"] == "reference/Phi"
