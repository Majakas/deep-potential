"""A flow training cut off and resumed gives the same model as one that ran straight through.

The training runs on the CPU in a subprocess: XLA on the CPU is deterministic, so the two
runs must agree bit for bit. Run B is stopped by the timeout after its third epoch (the
resume state is saved every epoch), then continued by the same call without the timeout.
Both components run, so B's second call also passes the finished-spatial branch.

Run D is started at flow arch_version 1 and cut off the same way. Resumed without a version,
it stays at 1; asked to resume at 2, it refuses.

Run E trains the Fourier frequencies, as every run did before November 2026, and is cut off;
its state is then stripped of the `train_fourier_freqs` key, as a state of that time was.
Resumed without the option it goes on training them; asked to freeze them, it refuses. Run A,
new, kept them fixed.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.slow


def test_resumed_training_matches_uninterrupted(tmp_path):
    env = dict(os.environ, JAX_PLATFORMS="cpu", OMP_NUM_THREADS="4")
    out = subprocess.run([sys.executable, __file__, str(tmp_path)], env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-3000:]
    r = json.loads(out.stdout.strip().splitlines()[-1])
    assert r["first_stop"] == "timeout" and r["first_projected"] is not None
    assert r["resumed_segment_starts"] == [0, 3] and r["resumed_segments"] == 2
    assert r["params_equal"] and r["history_equal"]
    # A learning rate far too high: the run stops at divergence instead of training on.
    assert r["diverged_stop"] == "diverged" and r["diverged_epochs"] < 6
    assert r["v1_resumed_version"] == 1 and r["v1_resumed_pos_dim"] == 1 and r["v1_refused_v2"]
    assert r["new_run_freqs_fixed"] and r["legacy_refused_freeze"] and not r["legacy_resumed_freqs_fixed"]


def _run(tmp):
    import numpy as np
    import jax
    import jax.numpy as jnp
    import equinox as eqx
    from deeppot import fit_all

    rng = np.random.default_rng(0)
    data = {"eta": rng.normal(size=(3000, 6)), "weights": rng.uniform(0.5, 1.0, 3000)}
    lr = {"type": "CosineAnnealing", "init": 1e-3, "lr_factor": 1e-5, "num_cycles": 1, "decay_factor": 0.5,
          "warmup_epochs": 1}
    wild = {**lr, "init": 1e3, "global_norm_clip": 1e9}
    loss = {"kinetic_reg": 0.0, "jacobian_reg": 0.0, "sb_constant": 0.0}

    def df(lr=lr):
        return dict(
            training_method="FlowMatching", time_scheduler_type="power_law", time_scheduler_param=1.8, seed=3,
            validation_frac=0.25, checkpoint_frequency_epochs=-1,
            spatial_flow_opts={"loss_opts": loss, "lr_opts": lr, "n_epochs": 6, "batch_size": 256,
                               "vector_field_opts": {"base_dist_dim": 3, "type": "SHPosTimeResMLP", "width": 16,
                                                     "depth": 2, "time_embedding_dim": 8, "sh_max_l": 2,
                                                     "normalize_SH": True, "include_SH": True, "include_r2": False}},
            conditional_velocity_flow_opts={"loss_opts": loss, "lr_opts": lr, "n_epochs": 6, "batch_size": 256,
                                            "vector_field_opts": {"base_dist_dim": 6, "type": "FilmFourierResMLP",
                                                                  "width": 16, "depth": 2, "time_embedding_dim": 8,
                                                                  "pos_embedding_dim": 8, "pos_max_freq": 4,
                                                                  "film_width": 16, "film_depth": 2}})

    straight, hist_a = fit_all.train_flow_conditional(data, str(tmp / "a"), **df(), resume=True)
    info = {}
    _, stopped = fit_all.train_flow_conditional(
        data, str(tmp / "b"), **df(), resume=True, run_info=info,
        extra_kw={"timeout_hours": 1e-9, "state_every_minutes": 0.0})
    assert stopped is None
    info2 = {}
    resumed, hist_b = fit_all.train_flow_conditional(data, str(tmp / "b"), **df(), resume=True, run_info=info2)
    la = jax.tree_util.tree_leaves(eqx.filter(straight, eqx.is_array))
    lb = jax.tree_util.tree_leaves(eqx.filter(resumed, eqx.is_array))
    same = all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(la, lb))
    keys = [k for k in hist_a if not k.startswith("epoch_seconds")]
    info3 = {}
    _, diverged = fit_all.train_flow_conditional(
        data, str(tmp / "c"), **df(wild), components=("spatial",), run_info=info3,
        extra_kw={"divergence_factor": 10.0})
    _, stopped = fit_all.train_flow_conditional(
        data, str(tmp / "d"), **df(), components=("spatial",), resume=True, flow_arch_version=1,
        extra_kw={"timeout_hours": 1e-9, "state_every_minutes": 0.0})
    assert stopped is None
    try:
        fit_all.train_flow_conditional(data, str(tmp / "d"), **df(), components=("spatial",), resume=True,
                                       flow_arch_version=2)
        refused = False
    except ValueError:
        refused = True
    v1, _ = fit_all.train_flow_conditional(data, str(tmp / "d"), **df(), components=("spatial",), resume=True)

    def freqs_fixed(model):     # FourierFeatures.freqs as built: geomspace(1, max_freq, n)
        f = np.asarray(model.spatial_flow.flow.bijection[0].dynamics_net.time_encoder.freqs)
        return bool(np.array_equal(f, np.asarray(jnp.geomspace(1.0, 1024.0, num=len(f)))))

    _, stopped = fit_all.train_flow_conditional(
        data, str(tmp / "e"), **df(), components=("spatial",), resume=True, train_fourier_freqs=True,
        extra_kw={"timeout_hours": 1e-9, "state_every_minutes": 0.0})
    assert stopped is None
    state = tmp / "e" / "train_state_spatial.npz"
    with np.load(state) as z:
        tree, meta = z["tree"], json.loads(z["meta"].tobytes().decode())
    assert meta.pop("train_fourier_freqs") is True
    np.savez(state, tree=tree, meta=np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8))
    try:
        fit_all.train_flow_conditional(data, str(tmp / "e"), **df(), components=("spatial",), resume=True,
                                       train_fourier_freqs=False)
        refused_freeze = False
    except ValueError:
        refused_freeze = True
    legacy, _ = fit_all.train_flow_conditional(data, str(tmp / "e"), **df(), components=("spatial",), resume=True)
    print(json.dumps({
        "v1_resumed_version": v1.arch_version, "v1_refused_v2": refused,
        "v1_resumed_pos_dim": v1.spatial_flow.flow.bijection[0].dynamics_net.pos_dim,
        "new_run_freqs_fixed": freqs_fixed(straight), "legacy_refused_freeze": refused_freeze,
        "legacy_resumed_freqs_fixed": freqs_fixed(legacy),
        "first_stop": info["spatial"]["stop_reason"], "first_projected": info["spatial"]["projected_seconds"],
        "resumed_segment_starts": info2["spatial"]["segment_starts"], "resumed_segments": info2["spatial"]["segments"],
        "params_equal": bool(same), "history_equal": all(hist_a[k] == hist_b[k] for k in keys),
        "diverged_stop": info3["spatial"]["stop_reason"] if diverged is None else "not stopped",
        "diverged_epochs": info3["spatial"].get("epochs_done")}))


if __name__ == "__main__":
    _run(Path(sys.argv[1]))
