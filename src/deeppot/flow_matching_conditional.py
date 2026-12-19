import hashlib
import io
import json
import os
import time
from datetime import datetime
from functools import partial
from pathlib import Path

import jax.numpy as jnp
import jax
from jaxtyping import Array, Float, PRNGKeyArray

import equinox as eqx
import optax
import numpy as np
from tqdm import trange

from deeppot.flow_ot_flow_matching_conditional import ConditionalPhaseSpaceFlow, val_loss_fn, train_step, get_time_scheduler, custom_filter_spec
from deeppot.utils import projected_training_seconds

# Layout of the resumable training state file. Bump it when the contents change.
STATE_VERSION = 2
# Values of `run` keys that a state file written before the key existed implicitly had.
LEGACY_RUN = {"arch_version": 1, "theta_dim": 0, "train_fourier_freqs": True}
# Per component: the model attribute holding its flow, the loss-history suffix, the checkpoint prefix.
COMPONENTS = {"spatial": ("spatial_flow", "pos", "flow_pos_only"),
              "conditional_velocity": ("conditional_velocity_flow", "vel", "flow"),
              "theta": ("theta_flow", "theta", "flow_theta")}


def with_dynamics_net(model, which_flow, net):
    """`model` with the vector-field network of component `which_flow` replaced by `net`."""
    attr = COMPONENTS[which_flow][0]
    return eqx.tree_at(lambda m: getattr(m, attr).flow.bijection[0].dynamics_net, model, net)


@partial(jax.jit, static_argnames="batch_size")
def _take_batch(perm, start, batch_size, x, x_cond, w):
    """One training batch, gathered on the device from device-resident data."""
    idx = jax.lax.dynamic_slice_in_dim(perm, start, batch_size)
    return x[idx], (None if x_cond is None else x_cond[idx]), w[idx]


def is_diverged(train_loss, val_loss, val_history, factor):
    """True when a loss is not finite, or `val_loss` exceeds `factor` times the lowest of `val_history`."""
    if not (np.isfinite(train_loss) and np.isfinite(val_loss)):
        return True
    finite = [v for v in val_history if np.isfinite(v)]
    return bool(finite) and val_loss > factor * abs(min(finite))


def save_train_state(path, tree, meta):
    """Write the resumable training state (arrays and a JSON header) to one file, atomically."""
    path = Path(path)
    buf = io.BytesIO()
    eqx.tree_serialise_leaves(buf, tree)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, tree=np.frombuffer(buf.getvalue(), dtype=np.uint8),
                 meta=np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8))
    os.replace(tmp, path)


def load_train_state(path, like, expected_run=None):
    """Read a state, optionally checking the run metadata before loading the arrays."""
    with np.load(path) as z:
        meta = json.loads(z["meta"].tobytes().decode())
        if expected_run is not None:
            if expected_run.get("theta_dim") and meta.get("theta_dim") and "training_data_digest" not in meta:
                raise ValueError(f"{path} predates conditioning provenance. Start the fit in a fresh flow directory.")
            saved_run = {key: meta.get(key, LEGACY_RUN.get(key)) for key in expected_run}
            if saved_run != expected_run:
                raise ValueError(f"{path} was written by a different run: {saved_run} != {expected_run}")
        tree = eqx.tree_deserialise_leaves(io.BytesIO(z["tree"].tobytes()), like)
    return tree, meta


def read_train_state_meta(path):
    """The JSON header of a state written by `save_train_state`, without its arrays."""
    with np.load(path) as z:
        return json.loads(z["meta"].tobytes().decode())


def training_data_digest(train_data, val_data):
    """Hash the phase space, weights and ordered labels in both effective splits."""
    digest = hashlib.sha256()
    for part in (train_data, val_data):
        names = ("eta", "weights", "theta") if "theta" in part else ("eta", "weights")
        for name in names:
            values = np.ascontiguousarray(part[name])
            digest.update(json.dumps((name, values.shape, values.dtype.str)).encode())
            digest.update(values)
    return digest.hexdigest()


def resumed_arch_version(flow_dir):
    """The arch_version of the flow a resumed run in `flow_dir` continues, or None if none.

    A saved checkpoint's metadata.json decides; then a training state; either one written
    before versions were recorded is version 1.
    """
    flow_dir = Path(flow_dir)
    if (flow_dir / "metadata.json").exists():
        with open(flow_dir / "metadata.json") as f:
            return json.load(f).get("arch_version", 1)
    states = sorted(flow_dir.glob("train_state_*.npz"))
    if states:
        return read_train_state_meta(states[0]).get("arch_version", 1)
    return None


# ----------------- Main Training Function (Standard Flow Matching) -----------------
def train_flow_matching_model(
    key: PRNGKeyArray,
    model: ConditionalPhaseSpaceFlow,
    which_flow: str,
    optimizer: optax.GradientTransformation,
    schedule: optax.Schedule,
    schedule_type: str,
    lr_final: float,
    train_data: dict,
    val_data: dict,
    norm_mean: Array,
    norm_std: Array,
    epochs: int,
    batch_size: int,
    time_scheduler_type="uniform",
    time_scheduler_param=2.0,
    loss_params={},
    time_logger=None,
    loss_history=None,
    checkpoint_frequency_epochs=-1,
    timeout_hours=None,
    early_stopping_loss_threshold=None,
    state_path=None,
    state_every_minutes=15.0,
    run_info=None,
    divergence_factor=None,
    train_fourier_freqs=None,
    data_digest=None,
):
    """
    Trains one component of a ConditionalPhaseSpaceFlow using standard (non-OT) flow
    matching: `which_flow` is "spatial" (n(x), or n(x | θ)), "conditional_velocity"
    (p(v | x), or p(v | x, θ)) or, for a model with θ, "theta" (g(θ)). With θ the data
    carry `theta` (n, d) beside `eta`, and the per-sample weights apply to every component.

    The data sit on the device and batches are gathered there. The loop reads results
    back to the host once per epoch, not once per step, so the GPU does not wait on
    Python between steps.

    Args (beyond the obvious ones):
        timeout_hours: stop, returning (model, None), when the projected training time
            exceeds this. The projection ignores the first epoch of the process, which
            holds the JIT compile, and adds the time of earlier processes of a resumed run.
        state_path: file for the resumable training state. When given, the trainable
            parameters, optimizer state, RNG key, loss history and training time are
            written there every `state_every_minutes` and at the end. A call that finds
            the file continues from it: same optimizer moments, same place in the LR
            schedule, same RNG stream. The run it was written by must match (component,
            epochs, batch size, training-set size), else ValueError. None: nothing is
            written or resumed.
        divergence_factor: stop, returning (model, None), when an epoch's training or
            validation loss is not finite, or the validation loss exceeds this factor times
            the lowest so far. A run like that does not recover. None: never.
        run_info: optional dict, filled in with how the run ended: `stop_reason`
            ("done", "timeout", "diverged", "lr_threshold", "val_threshold"), `train_seconds` over all
            processes, `epoch_seconds`, `segment_starts` (the epoch each process began
            at), `projected_seconds` when the timeout fired, and the epoch counts.
        train_fourier_freqs: also train the fixed Fourier frequencies and phases of the
            feature encoders (see `custom_filter_spec`). None: False for a new run; a run
            resumed from `state_path` keeps what it was started with, which for a state
            written before the option existed is True. A conflicting explicit value raises.

        data_digest: optional digest of both data splits, reused across components
            for conditioned resumable training. By default it is computed here.

    The loss history gains `epoch_seconds_{pos,vel}`: wall time of each epoch, the
    validation pass included.
    """
    # --- Data and Model Preparation ---
    # The position/velocity split is taken from the model's spatial dimension so that
    # this loop works for any phase-space dimension (6D -> pos_dim=3, the 4D mock -> 2).
    pos_dim = model.spatial_flow.metadata['input_dim']
    # θ, when the model is conditioned on it: the spatial flow's condition is θ, so its
    # normalisation is the θ normalisation.
    theta_dim = model.metadata.get("theta_dim", 0)
    if theta_dim:
        theta_mean, theta_std = model.spatial_flow.cond_mean, model.spatial_flow.cond_std

    if which_flow not in COMPONENTS or (which_flow == "theta" and not theta_dim):
        raise ValueError("which_flow must be 'spatial', 'conditional_velocity', or 'theta' for a model with θ.")
    print({"spatial": "--- Training spatial flow n(x) with standard Flow Matching ---",
           "conditional_velocity": "--- Training conditional velocity flow f(v|x) with standard Flow Matching ---",
           "theta": "--- Training the θ flow g(θ) with standard Flow Matching ---"}[which_flow])
    attr, suffix, flow_save_prefix = COMPONENTS[which_flow]
    dynamics_net = getattr(model, attr).flow.bijection[0].dynamics_net
    train_label, val_label, lr_label, grads_label, time_label = (
        f'train_{suffix}', f'val_{suffix}', f'lr_{suffix}', f'global_grad_norms_{suffix}', f'epoch_seconds_{suffix}')

    def to_device(d):
        # float32 on the device: the same values the jitted step saw when it cast host batches.
        x = jnp.asarray((d['eta'] - norm_mean) / norm_std, dtype=jnp.float32)
        w = jnp.asarray(d['weights'], dtype=jnp.float32)
        th = jnp.asarray((d['theta'] - theta_mean) / theta_std, dtype=jnp.float32) if theta_dim else None
        if which_flow == "theta":
            return th, None, w
        if which_flow == "spatial":
            return x[:, :pos_dim], th, w
        cond = x[:, :pos_dim] if th is None else jnp.concatenate([x[:, :pos_dim], th], axis=1)
        return x[:, pos_dim:], cond, w

    train_x, train_x_cond, train_weights = to_device(train_data)
    val_x, val_x_cond, val_weights = to_device(val_data)
    n_train, n_val = train_x.shape[0], val_x.shape[0]
    val_batch_size = batch_size
    steps_per_epoch = n_train // batch_size

    # --- Setup Schedulers, Optimizer, and Model Partition ---
    time_scheduler = get_time_scheduler(time_scheduler_type, time_scheduler_param)
    # Whether the Fourier frequencies train decides the layout of the saved parameters, so a
    # resumed run must keep it.
    resuming = state_path is not None and Path(state_path).exists()
    if resuming:
        saved = read_train_state_meta(state_path).get("train_fourier_freqs", LEGACY_RUN["train_fourier_freqs"])
        if train_fourier_freqs is not None and bool(train_fourier_freqs) != saved:
            raise ValueError(f"{state_path} was written with train_fourier_freqs={saved}; "
                             f"it cannot continue with {bool(train_fourier_freqs)}.")
        train_fourier_freqs = saved
    train_fourier_freqs = bool(train_fourier_freqs)
    params, static = eqx.partition(dynamics_net, filter_spec=custom_filter_spec(dynamics_net, train_fourier_freqs))
    opt_state = optimizer.init(params)
    lr_of_steps = jax.jit(jax.vmap(schedule))

    if loss_history is None:
        loss_history = {}
    for label in (train_label, val_label, lr_label, grads_label, time_label):
        loss_history.setdefault(label, [])

    # --- Resume from a saved training state ---
    typed_key = bool(jax.dtypes.issubdtype(key.dtype, jax.dtypes.prng_key))
    run = dict(which_flow=which_flow, epochs=epochs, batch_size=batch_size, n_train=n_train, typed_key=typed_key,
               arch_version=model.metadata.get("arch_version", 1), theta_dim=theta_dim,
               train_fourier_freqs=train_fourier_freqs)
    velocity_base = model.metadata.get("velocity_base") if which_flow == "conditional_velocity" else None
    run["velocity_base_digest"] = None
    if velocity_base is not None:
        run["velocity_base_digest"] = hashlib.sha256(json.dumps(velocity_base, sort_keys=True).encode()).hexdigest()
        mixture = model.conditional_velocity_flow.flow.base_dist

        @jax.jit
        def mixture_sample(key, conditions):
            return mixture.sample(key, condition=conditions)

    def draw_source(key, targets, conditions):
        if velocity_base is not None:
            return mixture_sample(key, conditions)
        return jax.random.normal(key, shape=targets.shape)

    if (theta_dim or velocity_base is not None) and state_path is not None:
        run.update(theta_names=model.theta_names,
                   training_data_digest=data_digest or training_data_digest(train_data, val_data))
    seconds_before, segments, segment_starts, finished = 0.0, 1, [], False
    avg_val_loss = 1000000.0
    if resuming:
        like = (params, opt_state, jax.random.key_data(key) if typed_key else key)
        (params, opt_state, key_raw), meta = load_train_state(state_path, like, run)
        key = jax.random.wrap_key_data(key_raw) if typed_key else key_raw
        loss_history.update(meta["loss_history"])
        seconds_before, segments = meta["train_seconds"], meta["segments"] + 1
        segment_starts, finished, avg_val_loss = meta["segment_starts"], meta["finished"], meta["avg_val_loss"]
        model = eqx.tree_at(lambda m: m.checkpoint_index, model, meta["checkpoint_index"])
        print(f"Resuming from {state_path}: epoch {meta['epochs_done']}/{epochs}, "
              f"{seconds_before / 3600:.2f} h of training so far, process {segments}"
              + (" (training had finished)" if finished else ""))

    start_epoch = len(loss_history[train_label])
    step = start_epoch * steps_per_epoch
    segment_starts = segment_starts + [start_epoch]
    segment_seconds = []            # epoch times of this process
    last_state_write = time.perf_counter()

    def write_state(finished=False):
        save_train_state(state_path, (params, opt_state, jax.random.key_data(key) if typed_key else key), dict(
            version=STATE_VERSION, **run, epochs_done=len(loss_history[train_label]), finished=finished,
            train_seconds=seconds_before + float(np.sum(segment_seconds)), segments=segments,
            segment_starts=segment_starts, avg_val_loss=float(avg_val_loss),
            checkpoint_index=int(model.checkpoint_index), loss_history=loss_history,
            saved_at=datetime.now().isoformat(timespec="seconds")))

    def report(stop_reason, projected=None):
        if run_info is not None:
            run_info.update(
                stop_reason=stop_reason, epochs_done=len(loss_history[train_label]), n_epochs=epochs,
                steps_per_epoch=steps_per_epoch, n_train=n_train, batch_size=batch_size,
                train_seconds=seconds_before + float(np.sum(segment_seconds)), segments=segments,
                segment_starts=segment_starts, epoch_seconds=list(loss_history[time_label]),
                projected_seconds=projected)

    print("Starting Standard Flow Matching training...")
    print(f"Number of trainable parameters: {model.count_parameters()}")
    print(f"Number of steps per epoch: {steps_per_epoch}, Batch size: {batch_size}")
    print(f"Number of epochs: {epochs}, Total training samples: {n_train}")
    print(f"Using time scheduler of type {time_scheduler_type} with parameter {time_scheduler_param}")
    print(f"Using loss params {loss_params}")

    # --- Training Loop ---
    stop_reason = "done"
    for epoch in (pbar := trange(start_epoch, start_epoch if finished else epochs)):
        t_epoch = time.perf_counter()
        if time_logger is not None:
            time_logger.start("Training | train")
        # Shuffle training data at the beginning of each epoch
        key, key_shuffle = jax.random.split(key)
        perm = jax.random.permutation(key_shuffle, n_train)
        val_loss_arr = jnp.array(avg_val_loss)

        # Per-step results stay on the device until the end of the epoch.
        step_losses, step_weights, step_grad_norms = [], [], []
        for i in range(steps_per_epoch):
            key, key_step, key_x0 = jax.random.split(key, 3)
            x1_batch, x1_cond_batch, w_batch = _take_batch(
                perm, i * batch_size, batch_size, train_x, train_x_cond, train_weights)
            x0_batch = draw_source(key_x0, x1_batch, x1_cond_batch)
            params, opt_state, loss, grad_norm = train_step(
                params, static, opt_state, key_step, x0_batch, x1_batch, x1_cond_batch, w_batch, optimizer,
                time_scheduler=time_scheduler, schedule_type=schedule_type, val_loss=val_loss_arr,
                loss_params=loss_params
            )
            step_losses.append(loss)
            step_weights.append(jnp.sum(w_batch))
            step_grad_norms.append(grad_norm)

        # Finalize epoch stats: the one host sync of the training pass.
        if step_losses:
            losses = np.asarray(jnp.stack(step_losses), dtype=np.float64)
            weights = np.asarray(jnp.stack(step_weights), dtype=np.float64)
            avg_train_loss = float(np.sum(losses * weights) / np.sum(weights)) if np.sum(weights) > 0 else 0.0
            epoch_grad_norm = float(np.mean(np.asarray(jnp.stack(step_grad_norms))))
            # Logged learning rate: the schedule over this epoch's steps. For the "step"
            # schedule it is scaled by the plateau factor at the end of the epoch.
            lrs = np.asarray(lr_of_steps(jnp.arange(step, step + steps_per_epoch)))
            if schedule_type == "step":
                lrs = lrs * float(optax.tree.get(opt_state, "scale"))
            epoch_lr = float(np.mean(lrs))
        else:
            avg_train_loss, epoch_grad_norm, epoch_lr = 0.0, 0.0, 0.0
        step += steps_per_epoch
        if time_logger is not None:
            time_logger.stop("Training | train")

        # --- Validation Loop ---
        key, key_val_loop = jax.random.split(key)
        if time_logger is not None:
            time_logger.start("Training | val")
        val_losses, val_ws = [], []
        for i in range(0, n_val, val_batch_size):
            key_val_loop, key_step, key_x0 = jax.random.split(key_val_loop, 3)

            x1_batch = val_x[i: i + val_batch_size]
            w_batch = val_weights[i: i + val_batch_size]
            x1_cond_batch = val_x_cond[i: i + val_batch_size] if val_x_cond is not None else None

            x0_batch = draw_source(key_x0, x1_batch, x1_cond_batch)
            val_losses.append(val_loss_fn(params, static, key_step, x0_batch, x1_batch, x1_cond_batch, w_batch, time_scheduler, **loss_params))
            val_ws.append(jnp.sum(w_batch))
        if val_losses:
            v = np.asarray(jnp.stack(val_losses), dtype=np.float64)
            vw = np.asarray(jnp.stack(val_ws), dtype=np.float64)
            avg_val_loss = float(np.sum(v * vw) / np.sum(vw)) if np.sum(vw) > 0 else 0.0
        else:
            avg_val_loss = 0.0

        # --- Logging and Checkpointing ---
        loss_history[train_label].append(avg_train_loss)
        loss_history[val_label].append(avg_val_loss)
        loss_history[lr_label].append(epoch_lr)
        loss_history[grads_label].append(epoch_grad_norm)
        segment_seconds.append(time.perf_counter() - t_epoch)
        loss_history[time_label].append(segment_seconds[-1])
        if time_logger is not None:
            time_logger.stop("Training | val")

        pbar.set_description(
            f"Epoch {epoch+1}/{epochs} | "
            f"Train: {avg_train_loss:.4f} | "
            f"Val: {avg_val_loss:.4f} | "
            f"lr: {loss_history[lr_label][-1]:.4f}"
        )

        # A diverged run does not come back. Without this check it trains on for hours at
        # a loss of ~1e28, and the model is not written.
        if divergence_factor is not None and is_diverged(
                avg_train_loss, avg_val_loss, loss_history[val_label], divergence_factor):
            print(f"Diverged at epoch {epoch + 1}: train loss {avg_train_loss:.4g}, validation loss "
                  f"{avg_val_loss:.4g}. Stopping training.")
            report("diverged")
            return model, None

        if checkpoint_frequency_epochs > 0 and (epoch + 1) % checkpoint_frequency_epochs == 0:
            model = with_dynamics_net(model, which_flow, eqx.combine(params, static))
            model = model.save(loss_history=loss_history, save_prefix=flow_save_prefix)

        if state_path is not None and time.perf_counter() - last_state_write > state_every_minutes * 60:
            write_state()
            last_state_write = time.perf_counter()

        if schedule_type == "step" and loss_history[lr_label][-1] < lr_final:
            print("Early stopping triggered by learning rate threshold.")
            stop_reason = "lr_threshold"
            break

        # Stop if the projected training time is too long.
        if timeout_hours is not None:
            projected = projected_training_seconds(
                segment_seconds, seconds_before, len(loss_history[train_label]), epochs)
            if projected is not None and projected > timeout_hours * 3600:
                print(f"Timeout limit reached: projected {projected / 3600:.2f} h of training "
                      f"exceeds {timeout_hours:.2f} h. Stopping training.")
                report("timeout", projected)
                return model, None

        # Early stopping from 50 epochs onward
        if early_stopping_loss_threshold is not None and epoch >= 50:
            if avg_val_loss > early_stopping_loss_threshold:
                print(f"Early stopping triggered by validation loss threshold: {early_stopping_loss_threshold}.")
                report("val_threshold")
                return model, None

    # --- Final Save ---
    model = with_dynamics_net(model, which_flow, eqx.combine(params, static))
    if state_path is not None:
        # Before model.save, so the state records the checkpoint index this save uses:
        # a resumed finished run then rewrites the same file with the same model.
        write_state(finished=True)
    model = model.save(loss_history=loss_history, save_prefix=flow_save_prefix)
    report(stop_reason)

    return model, loss_history
