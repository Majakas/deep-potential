import matplotlib

matplotlib.use("Agg")

import numpy as np
from pathlib import Path
import copy
import json
import hashlib
import time
import h5py

import jax
import equinox as eqx
import optax
from optax.contrib import reduce_on_plateau

from deeppot import flow_ot_flow_matching
from deeppot import flow_ot_flow_matching_conditional
from deeppot import flow_matching
from deeppot import flow_matching_conditional
from deeppot import utils
from deeppot import flow_benchmarking
from deeppot import potential_benchmarking
from deeppot import flow_sampling
from deeppot import velocity_mixture
from deeppot import potential
from deeppot import flow_ot_dataset_loader_maker
from deeppot.plummer import plummer_sphere

# limit jax gpu usage to be adaptive
import os
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

# The largest fraction of DF points with non-finite gradients (stalled ODE solves) that the
# potential fit drops; above it the run stops (`utils.drop_nonfinite_rows`).
MAX_NONFINITE_DF_FRAC = 1e-3


def get_optimizer_and_schedule(options_lr, steps_per_epoch, epochs):
    """
    Configures and returns an Optax optimizer and learning rate schedule.

    Supports three types of schedules:
    - "CosineAnnealing": A cosine schedule with warm-up and optional restarts.
    - "step": A constant schedule with warm-up, combined with reduce-on-plateau.
    - "warmup_cosine_decay": A standard warm-up followed by cosine decay (default).

    Args:
        options_lr (dict): A dictionary of learning rate options.
        steps_per_epoch (int): The number of training steps in one epoch.
        epochs (int): The total number of training epochs.

    Returns:
        tuple: A tuple containing the configured Optax optimizer and the schedule function.
    """
    global_norm_clip = options_lr.get("global_norm_clip", 1.0)
    if options_lr["type"] == "CosineAnnealing":
        cycle_length = epochs * steps_per_epoch // options_lr["num_cycles"]
        schedule = utils.warmup_cosine_restarts_schedule(
            peak_value=options_lr["init"],
            warmup_steps=options_lr["warmup_epochs"]*steps_per_epoch,
            cycle_length=cycle_length,
            num_cycles=options_lr["num_cycles"],
            decay_factor=options_lr["decay_factor"],
            min_value_ratio=options_lr["lr_factor"]
        )
        optimizer = optax.chain(
            optax.clip_by_global_norm(global_norm_clip),
            optax.radam(schedule)
        )
    elif options_lr["type"] == "step":
        n_warmup = options_lr["warmup_epochs"] * steps_per_epoch
        warmup_schedule = optax.linear_schedule(
            init_value=0.0,
            end_value=options_lr["init"],
            transition_steps=n_warmup
        )
        main_schedule = optax.constant_schedule(options_lr["init"])
        schedule = optax.join_schedules(
            schedules=[warmup_schedule, main_schedule],
            boundaries=[n_warmup]
        )
        # Accumulation defines the number of steps per evaluation
        # Patience is the number of evaluation steps before reducing lr
        optimizer = optax.chain(
            optax.clip_by_global_norm(global_norm_clip),
            optax.radam(learning_rate=schedule),
            reduce_on_plateau(
                factor=0.5,
                patience=options_lr["patience_epochs"],
                atol=options_lr["loss_min_delta"],
                rtol=0.0,
                min_scale=options_lr["final"],
                accumulation_size=options_lr["accumulation_epochs"] * steps_per_epoch,
            )
        )
    else:
        # Schedule has warm-up for one epoch, then cosine decay
        schedule = optax.warmup_cosine_decay_schedule(
            init_value=options_lr["init"],
            warmup_steps=options_lr["warmup_epochs"]*steps_per_epoch,
            decay_steps=epochs*steps_per_epoch,
            peak_value=options_lr["init"],
            end_value=options_lr["final"]
        )
        optimizer = optax.chain(
            optax.clip_by_global_norm(global_norm_clip),
            optax.radam(schedule)
        )
    return optimizer, schedule


def time_scheduler_for(component_opts, default_type="uniform", default_param=2.0):
    """The flow-matching time scheduler of one flow component.

    A component's options block (`spatial_flow_opts` or `conditional_velocity_flow_opts`)
    may carry its own `time_scheduler_type` and `time_scheduler_param`; they win over the
    `df`-level values, which remain the default for blocks that do not. This is what lets
    a hyperparameter search tune the scheduler parameter per component.
    """
    return (component_opts.get("time_scheduler_type", default_type),
            component_opts.get("time_scheduler_param", default_param))


def theta_flow_kwargs(theta_train, theta_names, theta_flow_opts):
    """The θ arguments of `ConditionalPhaseSpaceFlow`, with θ standardised by `theta_train`,
    the training split's labels (n, d). {} when `theta_names` is empty."""
    if not theta_names:
        return {}
    if theta_flow_opts is None:
        raise ValueError("θ conditioning needs theta_flow_opts, the training block of g(θ).")
    theta_mean = np.mean(theta_train, axis=0)
    theta_std = np.std(theta_train, axis=0)
    if not np.all(theta_std > 0):
        raise ValueError(f"θ columns {theta_names} have standard deviations {theta_std}: a constant label conditions nothing.")
    print(f"θ = {list(theta_names)}: mean {theta_mean}, std {theta_std}")
    return dict(theta_mean=theta_mean, theta_std=theta_std, theta_names=list(theta_names),
                theta_vf_params=copy.deepcopy(theta_flow_opts["vector_field_opts"]))


def resolve_velocity_base(velocity_base, train_data, flow_dir):
    """The velocity_base spec a flow is built with.

    A spec holding `params` is returned as given. One holding a `fit` recipe is fitted on
    `train_data` (`velocity_mixture.fit_spec`) and cached in `flow_dir/velocity_base.json`.
    Reusing the cache matters on resume: a refit on a GPU differs by rounding, which would
    change the run's digest. A cache written for another recipe or training set raises.
    """
    if velocity_base is None or "params" in velocity_base:
        return velocity_base
    if "fit" not in velocity_base or set(velocity_base) - {"fit", "whiten"}:
        raise ValueError("velocity_base is either a fitted spec (params, observer, observer_v) or "
                         f"{{'fit': recipe, 'whiten': bool}}; got keys {sorted(velocity_base)}.")
    recipe = dict(velocity_base["fit"], whiten=bool(velocity_base.get("whiten", False)))
    digest = hashlib.sha256()
    for part in (train_data["eta"], train_data["weights"]):
        digest.update(np.ascontiguousarray(part))
    cache = Path(flow_dir) / "velocity_base.json"
    if cache.exists():
        saved = json.loads(cache.read_text())
        if saved["recipe"] != recipe or saved["train_digest"] != digest.hexdigest():
            raise ValueError(f"{cache} was fitted for another recipe or training set. "
                             "Start in a fresh flow directory.")
        print(f"Reusing the velocity base fitted in {cache}.")
        return saved["spec"]
    print(f"Fitting the velocity base ({recipe.get('components', 'default')} components) "
          f"on {len(train_data['eta'])} training rows ...")
    started = time.perf_counter()
    spec = velocity_mixture.fit_spec(train_data["eta"], train_data["weights"], recipe)
    print(f"  done in {time.perf_counter() - started:.0f} s.")
    Path(flow_dir).mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(dict(spec=spec, recipe=recipe, train_digest=digest.hexdigest())))
    return spec


def train_flow_conditional(
    data,
    flow_dir,
    data_fname=None,
    training_method="OTFlowMatching",
    time_scheduler_type="uniform",
    time_scheduler_param=2.0,
    ot_pairings_opts={},
    seed=0,
    validation_frac=0.25,
    checkpoint_frequency_epochs=-1,
    spatial_flow_opts={},
    conditional_velocity_flow_opts={},
    time_logger=None,
    reset_flow_lr=False,
    no_data_shuffling=False,
    extra_kw=dict(),
    components=None,
    resume=False,
    run_info=None,
    flow_arch_version=None,
    theta_names=None,
    theta_flow_opts=None,
    train_fourier_freqs=None,
    velocity_frame=None,
    velocity_base=None,
):
    """
    Initializes and trains a normalizing flow model for the distribution function.

    This function sets up the model, data, optimizer, and then calls the main
    training routine from `flow_ot_flow_matching`.

    Args:
        data (dict): The training data, containing 'eta' and 'weights'.
        flow_dir (str): Directory to save the trained model and checkpoints.
        training_method (str): The type of flow model to train.
        ot_pairings_opts (dict): Dictionary of the params required for precomputing
            OT pairings. If empty, OT pairings are not used.
        time_scheduler_type (str): Type of time scheduler for flow matching.
        time_scheduler_param (float): Parameter for the time scheduler (e.g., power for power law).
            Both are defaults: a component's options block may carry its own values,
            see `time_scheduler_for`.
        seed (int): Random seed for reproducibility. We also make it shuffle the train-test split in a reproducible way.
        n_epochs (int): Number of training epochs.
        batch_size (int): Number of samples per training batch.
        validation_frac (float): Fraction of data to use for validation.
        loss_opts (dict): Dictionary for the hyperparameters in the loss function.
            They mostly control regularization.
        lr_opts (dict): Dictionary of learning rate options.
        vector_field_opts (dict): Options for the vector field neural network.
        time_logger (utils.TimeLogger): Optional logger for timing operations.
        reset_flow_lr (bool): Whether to reset the learning rate when resuming.
        checkpoint_frequency_epochs (int): Frequency (in epochs) for saving checkpoints.
        components (tuple of str): Which components to train. They train in the order
            "spatial" for n(x), "theta" for g(θ) (a model with θ only), "conditional_velocity"
            for p(v | x): each checkpoint holds the whole model, so the velocity flow's
            `flow-*` files, the ones `load` reads, must come after the others. None trains
            all the model has. A hyperparameter search over one component passes only that one; the
            other keeps its random initialisation, and the trained component is stitched
            with its counterpart from another run by `ConditionalPhaseSpaceFlow.from_components`.
            Note the checkpoint prefix: a spatial-only run saves `flow_pos_only-*`, so load
            it with `load_prefix="flow_pos_only"`.
        resume (bool): Keep a resumable training state per component in flow_dir
            (`train_state_<component>.npz`) and continue from it when it exists, so a run
            cut off by a job time limit picks up where it stopped. FlowMatching only.
        run_info (dict): Optional. Filled per component with how its training ended and
            how long it took (see `flow_matching_conditional.train_flow_matching_model`).
        flow_arch_version (int): The vector-field layout of a new model (options.json
            `df.flow_arch_version`; None means the current one, see
            `flow_ot_flow_matching_conditional.ARCH_VERSION`). A resumed run keeps the
            version it was started with, and a different explicit value raises.
        theta_names (list of str): The extra conditioning labels θ (options.json
            `df.theta_names`), which `data["theta"]` holds in this order (see
            `utils.load_training_data`). The model is then g(θ) n(x | θ) p(v | x, θ).
            None or [] trains the model without θ, exactly as before θ existed.
        theta_flow_opts (dict): The training block of g(θ), shaped like the others
            (vector_field_opts, loss_opts, lr_opts, n_epochs, batch_size). Needed with θ.
        train_fourier_freqs (bool): Also train the fixed Fourier frequencies of the feature
            encoders (options.json `df.train_fourier_freqs`), as flows saved before the
            option existed did. None: False for a new run; a resumed run keeps what it
            was started with (see `flow_matching_conditional.train_flow_matching_model`).
        velocity_base (dict): the base of the velocity flow (deeppot.velocity_mixture). Either a
            fitted spec (`params`, `observer`, `observer_v`, in data units), or a recipe under
            `fit` (see `velocity_mixture.fit_spec`), fitted here on this flow's own training
            rows so its validation rows stay held out; the fit is cached in
            `flow_dir/velocity_base.json` (a resumed run reuses it). With `whiten` true the
            flow works in the locally whitened velocity and the global velocity affine is the
            identity. Only the transport is trained here.
        velocity_frame (dict): The coordinates u(x, v) the velocity flow models (options.json
            `df.velocity_frame`, e.g. {"type": "galactocentric_L", "r0": 8.277, "v0": [...]};
            see `flow_ot_flow_matching_conditional.VELOCITY_FRAMES`). The flow trains on (x, u),
            and the model's log_prob and samples stay in (x, v). None: Cartesian v, as before.

    Returns:
        tuple: A tuple containing the trained flow model and the loss history.
    """
    key = jax.random.key(seed)
    arch_version = flow_ot_flow_matching_conditional.choose_arch_version(
        flow_matching_conditional.resumed_arch_version(flow_dir) if resume else None, flow_arch_version, flow_dir)
    velocity_frame = flow_ot_flow_matching_conditional.check_velocity_frame(velocity_frame)
    if velocity_frame is not None:
        # Everything below, the normalisation included, then sees u in place of v.
        data = dict(data, eta=flow_ot_flow_matching_conditional.to_velocity_frame(velocity_frame, data["eta"]))
        print(f"The velocity flow models u(x, v) of the velocity frame {velocity_frame}.")

    if not no_data_shuffling:
        # Shuffle data in a reproducible way
        rng = np.random.default_rng(seed)
        permutation = rng.permutation(len(data["eta"]))
        data = {k: v[permutation] for k, v in data.items()}
    train_data, val_data = utils.split_data(data, validation_frac)
    n_samples = train_data["eta"].shape[0]
    dim = train_data["eta"].shape[1]

    if velocity_base is not None and (velocity_frame is not None or theta_names):
        raise ValueError("velocity_base expects Cartesian velocities conditioned on position alone: "
                         "it cannot be combined with velocity_frame or theta_names.")
    velocity_base = resolve_velocity_base(velocity_base, train_data, flow_dir)
    whiten = velocity_base is not None and bool(velocity_base.get("whiten", False))
    if whiten:
        # Everything below, the normalisation included, then sees w in place of v.
        train_data, val_data = (dict(d, eta=velocity_mixture.whiten_eta(velocity_base, d["eta"]))
                                for d in (train_data, val_data))
        print("The velocity flow models the locally whitened velocity w(x, v) of its base.")

    data_mean = np.mean(train_data["eta"], axis=0)
    data_std = np.std(train_data["eta"], axis=0)
    print(f"Using mean: {data_mean}")
    print(f"       std: {data_std}")
    if whiten:
        # w has mean 0 and covariance I at every position by construction; the measured values
        # above only differ by how well the base matches the stars.
        data_mean[3:], data_std[3:] = 0.0, 1.0

    theta_kw = {}
    if theta_names:
        if "theta" not in data or data["theta"].shape[1:] != (len(theta_names),):
            raise ValueError(f"theta_names {theta_names} given, but data['theta'] is "
                             f"{None if 'theta' not in data else data['theta'].shape}: load the data "
                             "with utils.load_training_data(..., theta_names=...)")
        if training_method == "OTFlowMatching":
            raise NotImplementedError("θ conditioning needs training_method FlowMatching.")
        theta_kw = theta_flow_kwargs(train_data["theta"], theta_names, theta_flow_opts)

    if training_method == "OTFlowMatching":
        if ot_pairings_opts == {}:
            raise ValueError("OT pairings not found, and ot_pairings_opts is empty. Cannot proceed.")
        # Infer the filename pattern of the OT pairing file based on the data file name
        ot_pairings_dir = Path(data_fname).parent / "ot_pairings" / f"pairings_{Path(data_fname).stem}_spatial_seed{ot_pairings_opts['seed']}"

        # Check if the OT pairing files exist
        ot_pairings_exist = any(ot_pairings_dir.glob("train_epochs_*_*.npz")) and any(ot_pairings_dir.glob("val_epochs_*_*.npz"))
        if not ot_pairings_exist:
            print("OT pairings not found, precomputing them now ...")
            flow_ot_dataset_loader_maker.make_ot_dataloader(
                data_fname=data_fname,
                **ot_pairings_opts
            )
            print("OT pairings precomputation done.")

    # NormalizingFlow is a wrapper around a flowjax flow which itself is equipped with
    # a base distribution and a bijection.
    # The bijection is made up of an affine component responsible for data normalization,
    # then a vector field that integrates the source distribution to the target, and finally
    # an affine layer that inverts the first transformation.
    # We optimize the middle vector field using flow matching.
    key, subkey = jax.random.split(key)

    # Initalize the flow model
    # The spatial model needs the position mean and std for spherical harmonics
    spatial_flow_opts["vector_field_opts"]["pos_mean"], spatial_flow_opts["vector_field_opts"]["pos_std"] = data_mean[:dim//2].tolist(), data_std[:dim//2].tolist()
    flow_model = flow_ot_flow_matching_conditional.ConditionalPhaseSpaceFlow(
        key=subkey,
        data_mean=data_mean,
        data_std=data_std,
        spatial_vf_params=spatial_flow_opts["vector_field_opts"],
        conditional_vf_params=conditional_velocity_flow_opts["vector_field_opts"],
        model_dir=flow_dir,
        arch_version=arch_version,
        velocity_frame=velocity_frame, velocity_base=velocity_base,
        **theta_kw,
    )

    data_digest = None
    if resume and theta_kw:
        data_digest = flow_matching_conditional.training_data_digest(train_data, val_data)
    parts = [("spatial", spatial_flow_opts)] + ([("theta", theta_flow_opts)] if theta_kw else []) \
        + [("conditional_velocity", conditional_velocity_flow_opts)]
    if components is None:
        components = tuple(which for which, _ in parts)
    loss_history = None
    for which_flow, training_opts in parts:
        train_ot = training_method == "OTFlowMatching"
        if which_flow != "spatial" and train_ot:
            print("Note: OTFlowMatching is only supported for the spatial flow.")
            train_ot = False
        if which_flow not in components:
            print(f"Skipping the {which_flow} flow: not in components={components}.")
            continue
        loss_opts = training_opts["loss_opts"]
        lr_opts = training_opts["lr_opts"]
        n_epochs = training_opts["n_epochs"]
        batch_size = training_opts["batch_size"]
        ts_type, ts_param = time_scheduler_for(training_opts, time_scheduler_type, time_scheduler_param)

        optimizer, schedule = get_optimizer_and_schedule(
            options_lr=lr_opts,
            steps_per_epoch=n_samples // batch_size,
            epochs=n_epochs
        )

        kwargs = dict(
            key=key, model=flow_model, which_flow=which_flow, optimizer=optimizer, schedule=schedule,
            schedule_type=lr_opts["type"], lr_final=lr_opts.get("final", None),
            train_data=train_data, val_data=val_data,
            norm_mean=data_mean, norm_std=data_std, epochs=n_epochs, batch_size=batch_size,
            time_scheduler_type=ts_type, time_scheduler_param=ts_param,
            loss_params=loss_opts, time_logger=time_logger, loss_history=loss_history,
            checkpoint_frequency_epochs=checkpoint_frequency_epochs,
            train_fourier_freqs=train_fourier_freqs,
        )
        if train_ot:
            if resume or run_info is not None:
                raise NotImplementedError("resume and run_info need training_method FlowMatching")
            ot_pairings_dir = Path(data_fname).parent / "ot_pairings" / f"pairings_{Path(data_fname).stem}_spatial_seed{ot_pairings_opts['seed']}"
            flow_model, loss_history = flow_ot_flow_matching_conditional.train_ot_flow_matching_model(
                **kwargs, ot_pairings_dir=ot_pairings_dir, **extra_kw
            )
        else:
            if resume:
                Path(flow_dir).mkdir(parents=True, exist_ok=True)
                kwargs["state_path"] = Path(flow_dir) / f"train_state_{which_flow}.npz"
                kwargs["data_digest"] = data_digest
            if run_info is not None:
                kwargs["run_info"] = run_info.setdefault(which_flow, {})
            flow_model, loss_history = flow_matching_conditional.train_flow_matching_model(
                **kwargs, **extra_kw
            )
        jax.clear_caches()
        if loss_history is None:
            break

    # We decrease the increment of checkpoint index by 1 so the index stays consistent with what's saved on the disk
    flow_model = eqx.tree_at(lambda m: m.checkpoint_index, flow_model, flow_model.checkpoint_index - 1)

    return flow_model, loss_history


def train_flow(
    data,
    flow_dir,
    data_fname=None,
    training_method="OTFlowMatching",
    ot_pairings_opts={},
    time_scheduler_type="uniform",
    time_scheduler_param=2.0,
    seed=0,
    n_epochs=100,
    batch_size=5000,
    validation_frac=0.25,
    loss_opts={},
    lr_opts={},
    vector_field_opts={},
    time_logger=None,
    reset_flow_lr=False,
    checkpoint_frequency_epochs=-1
):
    """
    Initializes and trains a normalizing flow model for the distribution function.

    This function sets up the model, data, optimizer, and then calls the main
    training routine from `flow_ot_flow_matching`.

    Args:
        data (dict): The training data, containing 'eta' and 'weights'.
        flow_dir (str): Directory to save the trained model and checkpoints.
        training_method (str): The type of flow model to train.
        ot_pairings_opts (dict): Dictionary of the params required for precomputing
            OT pairings. If empty, OT pairings are not used.
        time_scheduler_type (str): Type of time scheduler for flow matching.
        time_scheduler_param (float): Parameter for the time scheduler (e.g., power for power law).
        seed (int): Random seed for reproducibility.
        n_epochs (int): Number of training epochs.
        batch_size (int): Number of samples per training batch.
        validation_frac (float): Fraction of data to use for validation.
        loss_opts (dict): Dictionary for the hyperparameters in the loss function.
            They mostly control regularization.
        lr_opts (dict): Dictionary of learning rate options.
        vector_field_opts (dict): Options for the vector field neural network.
        time_logger (utils.TimeLogger): Optional logger for timing operations.
        reset_flow_lr (bool): Whether to reset the learning rate when resuming.
        checkpoint_frequency_epochs (int): Frequency (in epochs) for saving checkpoints.
        components (tuple of str): Which components to train, in the order given here:
            "spatial" for n(x), "conditional_velocity" for p(v | x). The default trains
            both. A hyperparameter search over one component passes only that one; the
            other keeps its random initialisation, and the trained component is stitched
            with its counterpart from another run by `ConditionalPhaseSpaceFlow.from_components`.
            Note the checkpoint prefix: a spatial-only run saves `flow_pos_only-*`, so load
            it with `load_prefix="flow_pos_only"`.

    Returns:
        tuple: A tuple containing the trained flow model and the loss history.
    """
    key = jax.random.key(seed)

    train_data, val_data = utils.split_data(data, validation_frac)
    n_samples = train_data["eta"].shape[0]
    dim = train_data["eta"].shape[1]

    data_mean = np.mean(train_data["eta"], axis=0)
    data_std = np.std(train_data["eta"], axis=0)
    print(f"Using mean: {data_mean}")
    print(f"       std: {data_std}")

    if training_method == "OTFlowMatching":
        if ot_pairings_opts == {}:
            raise ValueError("OT pairings not found, and ot_pairings_opts is empty. Cannot proceed.")
        # Infer the filename pattern of the OT pairing file based on the data file name
        ot_pairings_dir = Path(data_fname).parent / "ot_pairings" / f"pairings_{Path(data_fname).stem}_seed{ot_pairings_opts['seed']}"

        # Check if the OT pairing files exist
        ot_pairings_exist = any(ot_pairings_dir.glob("train_epochs_*_*.npz")) and any(ot_pairings_dir.glob("val_epochs_*_*.npz"))
        if not ot_pairings_exist:
            print("OT pairings not found, precomputing them now ...")
            flow_ot_dataset_loader_maker.make_ot_dataloader(
                data_fname=data_fname,
                **ot_pairings_opts
            )
            print("OT pairings precomputation done.")

    # NormalizingFlow is a wrapper around a flowjax flow which itself is equipped with
    # a base distribution and a bijection.
    # The bijection is made up of an affine component responsible for data normalization,
    # then a vector field that integrates the source distribution to the target, and finally
    # an affine layer that inverts the first transformation.
    # We optimize the middle vector field using flow matching.
    key, subkey = jax.random.split(key)
    vector_field_opts["pos_mean"], vector_field_opts["pos_std"] = data_mean[:dim//2].tolist(), data_std[:dim//2].tolist()
    flow_model = flow_ot_flow_matching.NormalizingFlow(
        key=subkey,
        data_mean=data_mean,
        data_std=data_std,
        vector_field_params=vector_field_opts,
        model_dir=flow_dir
    )

    # Set up the optimizer
    optimizer, schedule = get_optimizer_and_schedule(
        options_lr=lr_opts,
        steps_per_epoch=n_samples // batch_size,
        epochs=n_epochs
    )
    loss_history = {'train': [], 'val': [], 'lr': []}

    kwargs = dict(key=key, model=flow_model, optimizer=optimizer, schedule=schedule,
                  schedule_type=lr_opts["type"], lr_final=lr_opts.get("final", None),
                  train_data=train_data, val_data=val_data,
                  norm_mean=data_mean, norm_std=data_std, epochs=n_epochs, batch_size=batch_size,
                  time_scheduler_type=time_scheduler_type, time_scheduler_param=time_scheduler_param,
                  loss_params=loss_opts, time_logger=time_logger, loss_history=loss_history,
                  checkpoint_frequency_epochs=checkpoint_frequency_epochs)
    if training_method == "OTFlowMatching":
        ot_pairings_dir = Path(data_fname).parent / "ot_pairings" / f"pairings_{Path(data_fname).stem}_seed{ot_pairings_opts['seed']}"
        flow_model, loss_history = flow_ot_flow_matching.train_ot_flow_matching_model(
            **kwargs, ot_pairings_dir=ot_pairings_dir,
        )
    elif training_method == "FlowMatching":
        flow_model, loss_history = flow_matching.train_flow_matching_model(
            **kwargs
        )
    else:
        raise ValueError(f"Unknown training_method: {training_method}")

    return flow_model, loss_history


def save_df_data(df_data, fname, theta_names=None, attrs=None):
    """Write every array of `df_data` to `fname`. A `theta` entry is written with its
    column names, `theta_names`, by `utils.save_theta`."""
    fname = Path(fname)
    # Make the directory if it doesn't exist
    fname.parent.mkdir(parents=True, exist_ok=True)

    if "theta" in df_data and not theta_names:
        raise ValueError(f"{fname}: theta needs its column names (theta_names).")
    kw = dict(compression="lzf", chunks=True)
    with h5py.File(fname, "w") as f:
        if attrs:
            f.attrs.update(attrs)
        for key in df_data:
            if key == "theta":
                utils.save_theta(f, df_data[key], theta_names, **kw)
            else:
                f.create_dataset(key, data=df_data[key], **kw)


# Phase 0 of the n_obs prior (`n_epochs_nobs_init`): ln n alone, its gradient fitted to
# that of n_obs with the prior's weight w, with no CBE term. Phi and the frame do not
# train. The weight matters: in GDR3 the 1% steepest dln n_obs/dx (up to 145 /kpc, at
# |z| < 0.1 kpc and S ~ 0.2: dust) carry 43% of its mean square, which a fit with w = 1
# spends itself on, and which is selection, not n.
NOBS_INIT_LOSS = dict(cbe_weight=0.0, lambda_nobs_grad=1.0, lambda_nobs_value=0.0,
                      nobs_prior_directions="all", nobs_use_weights=True)


def nobs_weight(df_data, S_full=0.95, S_zero=0.5, scatter=None):
    """Per-sample weight of the n_obs prior, from the completeness bound `S_lo`.

    0 at S_lo <= S_zero, 1 at S_lo >= S_full, linear between: n_obs is the true density
    times the completeness, so it is trusted only where that is close to 1. With
    `scatter` = sigma0 (1/kpc), w is multiplied by sigma0^2 / (sigma0^2 + sigma^2), with
    sigma the scatter of dln n_obs/dq across the spatial flows (`dlnn_obs_scatter`),
    which lowers it where the flows disagree, e.g. at height where stars are few.
    """
    w = np.clip((df_data["S_lo"] - S_zero) / (S_full - S_zero), 0.0, 1.0)
    if scatter:
        w = w * scatter**2 / (scatter**2 + df_data["dlnn_obs_scatter"]**2)
    return w.astype("f4")


def train_potential(
    df_data,
    potential_dir,
    seed=0,
    loss_opts={},
    potential_nn_opts={},
    lr_opts={},
    n_epochs_noselfn=4096,
    n_epochs_selfn=4096,
    batch_size=1024,
    validation_frac=0.25,
    checkpoint_frequency_epochs=-1,
    frameshift_opts=None,
    selection_function_opts=None,
    timeout_hours=None,
    ignore_nobs=False,
    no_data_shuffling=False,
    theta_names=None,
    nobs_prior=None,
    n_epochs_nobs_init=0,
    coord_scale=None,
    shared_selfn=False,
):
    """
    Initializes and trains the gravitational potential model.

    This function sets up the potential model, optimizer, and then runs the
    training loop using the samples generated from the normalizing flow.

    Args:
        df_data (dict): Data containing 'eta' samples and 'df_deta' gradients.
        potential_dir (Path): Directory to save the potential model.
        seed (int): Random seed.
        loss_opts (dict): Options for the loss function.
        potential_nn_opts (dict): Options for the potential model. Supports:
            - Neural network types: 'ResNet', 'MLP' (require 'width', 'depth')
            - Analytic type: 'Analytic' (requires mn1_*, mn2_*, halo_* params)
        lr_opts (dict): Options for the learning rate schedule.
        n_epochs (int): Number of training epochs.
        batch_size (int): Training batch size.
        validation_frac (float): Fraction of data for validation.
        checkpoint_frequency_epochs (int): Frequency for saving checkpoints.
        frameshift_opts (dict): Options for applying a coordinate frame shift.
        selection_function_opts (dict): Options for the selection function model.
        timeout_hours (float): one budget for all phases together. When a phase's projected
            time exceeds what is left, the fit stops and returns (model, None).
        theta_names (list): Names of the columns of `df_data["theta"]`, recorded in the
            model. When the samples carry θ, the ln n network becomes ln n(x, θ), with θ
            standardised by the training split's mean and std.
        nobs_prior (dict): kwargs of `nobs_weight` (S_full, S_zero, scatter), which set the
            per-sample weight `nobs_w` of the n_obs prior (`lambda_nobs_grad`,
            `lambda_nobs_value` in `loss_opts`; `potential.get_phi_loss`). Without it w = 1.
        n_epochs_nobs_init (int): epochs of a phase 0 before the others, which fits ln n
            alone to dln n_obs/dq with the weight w (`NOBS_INIT_LOSS`), so that the fit
            starts from n = n_obs where n_obs is trusted. Give it `nobs_prior`.
            The n_obs prior and phase 0 need `dlnn_obs_dq` and `lnn_obs` in `df_data`, a
            conditional fit (`ignore_nobs`) and an ln n network.
        coord_scale (list of 3 floats): the networks' input scale, in kpc. None takes the std
            of the training split's positions. Set it to compare fits on different rows with
            the same networks: the std follows the rows' mix, so it changes with weighting.
        shared_selfn (bool): one selection function S(x) for every θ. The fit is then the
            full-DF one (not `ignore_nobs`), on θ-conditioned gradients of ln f = ln n_obs(x, θ)
            + ln p(v | x, θ) (`flow_sampling.full_df_gradients`), with ln S a network of x
            alone, so n(x, θ) = n_obs(x, θ) / S(x). θ is then not an input of any network, and
            the model records its names under `shared_selfn`.
        `lambda_counts` and `count_kernel_samples` in `loss_opts` set the count term
        (`potential.count_nll`), the likelihood of star positions in a mask of constant
        completeness; it needs the `count_*` columns in `df_data` (`potential._count_columns`),
        a conditional fit and an ln n network.

    With `df_data["force"]` ((n, 3), the acceleration at each sample; `read_force`) the
    fit is n-only: Phi is not trained and stays at its initialisation, so only the
    `n_epochs_selfn` phase runs, and the metadata records `force_given`. Its Phi is
    meaningless: read such a model's ln n and Omega only.

    Returns:
        tuple: A tuple containing the trained potential model and the loss history.
    """
    key = jax.random.key(seed)
    n_samples = df_data["eta"].shape[0]
    force_given = "force" in df_data
    if force_given and selection_function_opts is None:
        raise ValueError("an n-only fit (force given) needs selection_function_opts: nothing else trains")
    if n_epochs_nobs_init > 0 or loss_opts.get("lambda_nobs_grad", 0) or loss_opts.get("lambda_nobs_value", 0):
        if "dlnn_obs_dq" not in df_data or "lnn_obs" not in df_data:
            raise ValueError("the n_obs prior needs dlnn_obs_dq and lnn_obs in the gradient file")
        if not ignore_nobs or selection_function_opts is None:
            raise ValueError("the n_obs prior acts on the ln n network of a conditional fit: "
                             "it needs --potential-ignore-nobs and selection_function_opts")
    if loss_opts.get("lambda_counts", 0):
        if "count_q" not in df_data or "count_u" not in df_data:
            raise ValueError("the count term needs count_q and count_u in the gradient file (potential._count_columns)")
        if not ignore_nobs or selection_function_opts is None:
            raise ValueError("the count term acts on the ln n network of a conditional fit: "
                             "it needs --potential-ignore-nobs and selection_function_opts")
    if shared_selfn:
        if ignore_nobs or selection_function_opts is None:
            raise ValueError("a selection function shared across theta is the full-DF fit's ln S(x): it needs "
                             "dlnf_deta (no --potential-ignore-nobs) and selection_function_opts")
        if "theta" not in df_data:
            raise ValueError("shared_selfn: the gradient file carries no theta to share the selection function across")
        k = min(4096, n_samples)
        if np.array_equal(df_data["dlnf_deta"][:k], df_data["dlnp_deta"][:k]):
            raise ValueError("shared_selfn: dlnf_deta is a copy of dlnp_deta (gradients sampled with --ignore-nobs). "
                             "Add the observed density first (flow_sampling.full_df_gradients).")
        # θ has served the flows; ln S takes x alone, so the samples' θ goes no further.
        df_data = {key_: v for key_, v in df_data.items() if key_ != "theta"}
    if nobs_prior is not None:
        df_data = dict(df_data, nobs_w=nobs_weight(df_data, **nobs_prior))
        print(f"n_obs prior weight {nobs_prior}: mean {df_data['nobs_w'].mean():.3f}, "
              f"zero at {np.mean(df_data['nobs_w'] == 0):.3f} of the samples")

    if not no_data_shuffling:
        # Shuffle data in a reproducible way
        rng = np.random.default_rng(seed)
        permutation = rng.permutation(len(df_data["eta"]))
        df_data = {k: v[permutation] for k, v in df_data.items()}
    # Make the model
    key, subkey = jax.random.split(key)
    n_val = int(validation_frac * n_samples)
    # potential.train_potential reserves the first n_val rows for validation.
    train_rows = slice(n_val, None)
    scale = (np.std(df_data["eta"][train_rows, :3], axis=0).tolist() if coord_scale is None
             else [float(s) for s in coord_scale])

    # Set scale for coordinate normalization (used by neural network types, ignored by Analytic)
    potential_nn_opts["scale"] = scale
    if selection_function_opts is not None:
        selection_function_opts["scale"] = scale
        if "theta" in df_data:
            # Each θ has its own n(x | θ), so ln n takes θ. Without an ln n network θ is
            # not needed: the gradients are already at fixed θ.
            th = np.asarray(df_data["theta"][train_rows], dtype=np.float64)
            th_std = th.std(axis=0)
            if not np.all(th_std > 0):
                raise ValueError(f"a theta column is constant in the training split (std {th_std})")
            selection_function_opts.update(
                theta_dim=th.shape[1], theta_mean=th.mean(axis=0).tolist(), theta_std=th_std.tolist(),
                theta_names=list(theta_names) if theta_names is not None else [])

    potential_model = potential.PotentialModel(
        subkey, potential_dir, phi_params=potential_nn_opts, frameshift_params=frameshift_opts,
        selection_function_params=selection_function_opts
    )
    if force_given:
        potential_model.metadata["force_given"] = True     # saved with every checkpoint
    # What the ln n network is: ln n with ignore_nobs, else the full-DF fit's ln S correction.
    potential_model.metadata["ignore_nobs"] = bool(ignore_nobs)
    if shared_selfn:
        potential_model.metadata["shared_selfn"] = list(theta_names or [])
    if n_epochs_nobs_init > 0 or nobs_prior is not None:
        potential_model.metadata.update(n_epochs_nobs_init=n_epochs_nobs_init, nobs_prior=nobs_prior)

    # (n_epochs, train_selfn, only_selfn, loss_opts) per phase. We first train without
    # selection function, then with it if applicable. An n-only fit has nothing to train
    # in the first phase. Phase 0, if asked for, starts ln n at n_obs.
    jobs = []
    if n_epochs_nobs_init > 0:
        jobs.append((n_epochs_nobs_init, True, True, dict(loss_opts, **NOBS_INIT_LOSS)))
    if n_epochs_noselfn > 0 and not force_given:
        jobs.append((n_epochs_noselfn, False, False, loss_opts))
    if selection_function_opts is not None and n_epochs_selfn > 0:
        jobs.append((n_epochs_selfn, True, False, loss_opts))

    # `timeout_hours` is one budget for the whole fit: each phase gets what the earlier ones left.
    # A phase stopped by it ends the fit with no history, so a shortened fit is never scored
    # as a finished one (the next phase would otherwise run and its history replace the stop).
    t_start = time.perf_counter()
    for i, (n_epochs, train_selfn, only_selfn, phase_loss_opts) in enumerate(jobs):
        phase_hours = None
        if timeout_hours is not None:
            phase_hours = timeout_hours - (time.perf_counter() - t_start) / 3600
            if phase_hours <= 0:
                print(f"Timeout limit reached: {timeout_hours:.2f} h used before phase {i + 1} of {len(jobs)}.")
                return potential_model, None
        # Set up the optimizer
        optimizer, schedule = get_optimizer_and_schedule(
            options_lr=lr_opts,
            steps_per_epoch=(n_samples - n_val) // batch_size,
            epochs=n_epochs
        )

        potential_model, loss_history = potential.train_potential(
            key,
            potential_model,
            optimizer,
            schedule,
            lr_opts["type"],
            lr_opts.get("final", None),
            df_data,
            n_epochs,
            batch_size, validation_frac, checkpoint_frequency_epochs, phase_loss_opts,
            train_selfn=train_selfn,
            only_selfn=only_selfn,
            reset_lr=True,
            timeout_hours=phase_hours,
            ignore_nobs=ignore_nobs,
        )
        if loss_history is None:
            return potential_model, None

    return potential_model, loss_history


def core_column(eta, core_mask_file):
    """The `core` column of a potential fit with a buffer: 1 for a sample inside `core_mask_file`, 0 outside."""
    core = utils.get_mask_eta(eta, core_mask_file)[0].astype("f4")
    print(f"Core mask {core_mask_file}: {int(core.sum())} of {len(core)} samples inside; the rest are the buffer.")
    if not 0 < core.sum():
        raise ValueError(f"no sample is inside the core mask {core_mask_file}")
    return core

def read_force(fname, eta):
    """The acceleration at each row of `eta`, from `fname` (h5 or npz with `q` and `acc`,
    e.g. a mock's true force at the sample points). The file's rows must be those of `eta`:
    its `q` must equal `eta[:, :3]`. Returns (n, 3) float32, for `df_data["force"]`."""
    if str(fname).endswith(".npz"):
        with np.load(fname) as z:
            q, acc = z["q"], z["acc"]
    else:
        with h5py.File(fname, "r") as f:
            q, acc = f["q"][:], f["acc"][:]
    q = np.asarray(q, dtype=np.float32)
    if q.shape != (len(eta), 3) or not np.array_equal(q, np.asarray(eta[:, :3], dtype=np.float32)):
        raise ValueError(f"{fname}: its q is not the samples' positions row for row ({q.shape} vs {eta.shape})")
    return np.asarray(acc, dtype=np.float32)


def load_flow(flow_dir, checkpoint_index=-1, load_history=False, old_style=False):
    # Loads a trained NormalizingFlow model from a specified directory.
    # This currently assumes that the input dimension is 6
    if old_style:
        flow_model, loss_history = flow_ot_flow_matching.NormalizingFlow.load(Path(flow_dir), load_index=checkpoint_index, load_history=load_history)
    else:
        flow_model, loss_history = flow_ot_flow_matching_conditional.ConditionalPhaseSpaceFlow.load(Path(flow_dir), load_index=checkpoint_index, load_history=load_history)
    if load_history:
        return flow_model, loss_history
    return flow_model


def load_potential(potential_dir, checkpoint_index=-1, load_history=False):
    """
    Loads a trained PotentialModel from a specified directory.

    Args:
        potential_dir: Directory containing the potential model.
        checkpoint_index: Index of checkpoint to load (-1 for latest).
        load_history: Whether to load the loss history.

    Returns:
        The loaded potential model, and optionally the loss history.
    """
    potential_model, loss_history = potential.PotentialModel.load(
        Path(potential_dir), load_index=checkpoint_index, load_history=load_history
    )

    if load_history:
        return potential_model, loss_history
    return potential_model


def main():
    from argparse import ArgumentParser, ArgumentDefaultsHelpFormatter

    parser = ArgumentParser(
        description="Deep Potential: Fit potential from phase-space samples.",
        add_help=True,
        formatter_class=ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", "-i", type=str,
                        required=False, help="Input data.")
    parser.add_argument(
        "--run-dir",
        type=str,
        default="",
        help="Directory of the run. All subsequent model directories are relative to this one.",
    )
    parser.add_argument(
        "--flow-dir",
        type=str,
        default="models/df/flow",
        help="Subdirectory to store flows in.",
    )
    parser.add_argument(
        '--flow-checkpoint-index',
        type=int,
        default=-1,
        help='If needed, the index of the flow checkpoint to load. If -1, loads the latest checkpoint.'
    )
    parser.add_argument(
        "--reset-flow-lr",
        action="store_true",
        help="Reset the learning rate of the flow in the beginning (this is useful when loading in an old model).",
    )
    parser.add_argument(
        "--df-grads-fname",
        type=str,
        default="data/df_gradients.h5",
        help="Filename in which to store the flow samples (positions and flow gradients), relative to run_dir.",
    )
    parser.add_argument(
        "--potential-dir",
        type=str,
        default="models/Phi",
        help="Subdirectory to store the potential in.",
    )
    parser.add_argument(
        "--potential-mask",
        type=str,
        required=False,
        default=None,
        help="Filename for the mask for the potential. The mask is in distance - healpix format.",
    )
    parser.add_argument(
        "--potential-core-mask",
        type=str,
        required=False,
        default=None,
        help="A mask inside --potential-mask: the core volume. Phi and ln n are fitted on every sample inside "
             "--potential-mask, the frame on the samples inside this one alone (potential.get_phi_loss, `core`). "
             "The volume between the two is a buffer.",
    )
    parser.add_argument(
        "--plummer-mask-p-min",
        type=float,
        required=False,
        default=0,
        help="Minimum observation probability for the volume of validity with Plummer Sphere",
    )
    parser.add_argument(
        "--potential-training",
        action="store_true",
        help="Train the potential. If not set, the potential is loaded from potential-dir.",
    )
    parser.add_argument(
        '--potential-ignore-nobs',
        action="store_true",
        help='If set, only fit the potential using f(v | x).',
    )
    parser.add_argument(
        "--potential-shared-selfn",
        action="store_true",
        help="One selection function S(x) for every theta: a full-DF fit (no --potential-ignore-nobs) of "
             "theta-conditioned gradients whose dlnf_deta includes ln n_obs(x, theta) "
             "(flow_sampling.full_df_gradients), with ln S of x alone (train_potential's shared_selfn).",
    )
    parser.add_argument(
        "--potential-force",
        type=str,
        default=None,
        help="An n-only fit: h5/npz with `q` and `acc`, the force at each row of the DF gradient file, "
             "which then replaces Phi; only ln n (and any trainable frame parameter) is fitted.",
    )
    parser.add_argument(
        "--flow-training",
        action="store_true",
        help="Train the flow. If not set, the flow is loaded from flow-dir.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Keep a resumable training state in the flow directory and continue from it if "
             "present. Rerun the same command after a job is cut off. FlowMatching only.",
    )
    parser.add_argument(
        "--no-data-shuffling",
        action="store_true",
        help="Whether to shuffle the data before training. By default, the data is shuffled in a reproducible way based on the seed.",
    )
    parser.add_argument(
        "--flow-ignore-weights",
        action="store_true",
        help="Ignore weights when training the flow.",
    )
    parser.add_argument(
        "--flow-sampling",
        action="store_true",
        help="Sample from the flow. If not set, the flow samples are loaded in when necessary.",
    )
    parser.add_argument(
        "--basic-flow-benchmarking",
        action="store_true",
        help="Whether to compute basic flow benchmarks after the flow training is finished. "
             "Needs --basic-flow-benchmarking-dir.",
    )
    parser.add_argument(
        "--basic-flow-benchmarking-dir",
        type=str,
        default=None,
        help="Where the flow benchmark figures go, e.g. <run>/outputs/bestfit/plots/df/members/flow_0.",
    )
    parser.add_argument(
        "--basic-flow-benchmarking-n-samples",
        type=int,
        default=100000,
        help="Number of samples to use for basic flow benchmarking.",
    )
    parser.add_argument(
        "--basic-flow-benchmarking-skip-loss-calculation",
        action="store_true",
        help="Whether to skip the loss calculation during basic flow benchmarking.",
    )
    parser.add_argument(
        "--basic-flow-benchmarking-spatial-cut",
        action="store_true",
        help="Apply the catalogue's spatial cut and any --potential-mask to both plotted populations.",
    )
    parser.add_argument(
        "--basic-flow-benchmarking-fig-fmt",
        nargs="+",
        default=["png",],
        help="File formats to save basic flow benchmarking figures in.",
    )
    parser.add_argument(
        "--basic-flow-benchmarking-theta",
        choices=("auto", "flow", "catalogue"),
        default="auto",
        help="For a θ-conditioned flow: draw the samples' labels from g(θ) (flow) or from the training "
             "split (catalogue). auto uses g only when its loss history shows it was trained; a stitched "
             "search trial pair has an untrained g.",
    )
    parser.add_argument(
        "--basic-potential-benchmarking",
        action="store_true",
        help="Whether to compute basic potential benchmarks after the potential training is finished. "
             "Needs --basic-potential-benchmarking-dir.",
    )
    parser.add_argument(
        "--basic-potential-benchmarking-gaia-units",
        action="store_true",
        help="Whether to assume Gaia-like units or dimensioneless units for potential plotting.",
    )
    parser.add_argument(
        "--basic-potential-benchmarking-lims",
        type=str,
        default=None,
        help="JSON with fixed limits for the benchmark figures (keys as potential_benchmarking returns them), so figures of different models compare.",
    )
    parser.add_argument(
        "--basic-potential-benchmarking-dir",
        type=str,
        default=None,
        help="Where the potential benchmark figures go, e.g. <run>/outputs/bestfit/plots/potential/members/Phi_0.",
    )
    parser.add_argument(
        "--basic-potential-benchmarking-experimental",
        action="store_true",
        help="Deprecated alias: also draw the numbered cuboids suite in cuboids/. For suite/member selection use python -m deeppot.diagnostics.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=-1,
        help="If passed and non-negative, overwrite the random seed used for generating the DF and the potential."
        "Does not affect the seed used for OT pairings.",
    )
    parser.add_argument(
        "--params",
        type=str,
        help="JSON with kwargs.",
        default="options.json"
    )
    args = parser.parse_args()
    for flag in ('flow', 'potential'):
        if getattr(args, f'basic_{flag}_benchmarking') and getattr(args, f'basic_{flag}_benchmarking_dir') is None:
            parser.error(f'--basic-{flag}-benchmarking needs --basic-{flag}-benchmarking-dir')

    run_dir = Path(args.run_dir)
    flow_dir = run_dir / args.flow_dir
    potential_dir = run_dir / args.potential_dir
    df_grads_fname = run_dir / args.df_grads_fname

    params = utils.load_params(run_dir / args.params)
    # Overwrite the seed if requested
    if args.seed >= 0:
        if "df" in params:
            params["df"]["seed"] = args.seed
        if "flow_sampling" in params:
            params["flow_sampling"]["seed"] = args.seed
        if "Phi" in params:
            params["Phi"]["seed"] = args.seed
    print("Options:")
    print(json.dumps(params, indent=2))

    time_logger = utils.TimeLogger()

    # Print the GPUs available with jax
    print(f"JAX devices: {jax.devices()}")

    # ================= Loading in training data ==================
    # Attrs contain info basic spatial limits on the data
    # The workflow passes a potential fit its options' Phi block alone, without df.
    data, attrs = utils.load_training_data(args.input, theta_names=params.get("df", {}).get("theta_names"))
    if args.flow_ignore_weights:
        data['weights'] = np.ones_like(data['weights'])

    # ================= Training/loading the flow =================
    if args.flow_training:
        benchmarking_r0 = params["df"].pop('benchmarking_r0', 8.277)
        print(f'Loaded {data["eta"].shape[0]} phase-space positions.')

        # Train and save normalizing flows
        print("Training normalizing flows ...")
        time_logger.start('Flow training')
        # TODO: Made the flow training conditional. In the future, we will phase out the old code for train_flow
        flow, loss_history = train_flow_conditional(
            data, flow_dir, args.input, **params["df"],
            reset_flow_lr=args.reset_flow_lr,
            time_logger=time_logger,
            no_data_shuffling=args.no_data_shuffling,
            resume=args.resume,
        )
        time_logger.stop('Flow training')
        print(f"Training took {time_logger.get_duration('Flow training'):.2f} s.")

    if not args.flow_training and args.flow_sampling:
        flow, loss_history = load_flow(flow_dir, args.flow_checkpoint_index, load_history=True)

    # ================= Basic flow benchmarking =================
    if args.basic_flow_benchmarking:
        # If flow has not been read in, read it
        if 'flow' not in locals():
            flow, loss_history = load_flow(flow_dir, args.flow_checkpoint_index, load_history=True)
        validation_frac = params["df"]["validation_frac"]
        spherical_origin = (0, 0, 0)
        benchmarking_r0 = params["df"].pop('benchmarking_r0', 8.277)
        z_sun = utils.DEFAULT_Z_SUN if attrs.get('spatial_unit', 'kpc') == 'kpc' else 0.
        cylindrical_origin = (benchmarking_r0, 0, -z_sun)
        valid_points = None
        if args.basic_flow_benchmarking_spatial_cut:
            if not attrs['has_spatial_cut'] and args.potential_mask is None:
                parser.error('The flow benchmark spatial cut needs catalogue volume attributes or --potential-mask')

            def valid_points(eta):
                inside = utils.finite_rows(eta)
                if attrs['has_spatial_cut']:
                    inside &= utils.get_index_of_points_inside_attrs(eta, attrs)
                if args.potential_mask is not None:
                    inside &= utils.get_mask_eta(eta, args.potential_mask)[0]
                return inside

        flow_benchmarking.benchmark(
            flow, jax.random.key(0), time_logger, *utils.split_data(data, validation_frac),
            loss_history, spherical_origin, cylindrical_origin, save_dir=run_dir / args.basic_flow_benchmarking_dir,
            n_samples=args.basic_flow_benchmarking_n_samples,
            skip_loss_calculation=args.basic_flow_benchmarking_skip_loss_calculation,
            fig_fmt=args.basic_flow_benchmarking_fig_fmt, valid_points=valid_points,
            theta_source=args.basic_flow_benchmarking_theta,
        )

    # Exit if nothing else needs to be done
    if not args.flow_sampling and not args.potential_training and not args.basic_potential_benchmarking:
        return 0

    # ================= Sampling the flow/loading samples =================
    if not args.flow_sampling:
        print("Loading DF gradients ...")
        df_data = utils.load_flow_samples(df_grads_fname)
    else:
        # Sample from the flows and calculate gradients
        print("Sampling from flows ...")
        time_logger.start('Flow sampling')
        # Cut the flow samples to the limits specified by the attributes in
        # training data. Supports one flow
        df_data = flow_sampling.sample_and_calculate_log_prob_derivatives(
            flow_list=[flow],
            attrs_list=[attrs],
            theta_reference=(data["eta"][:, :3], data["theta"]) if "theta" in data else None,
            **params["flow_sampling"]
        )
        time_logger.stop('Flow sampling')
        print(f"Sampling took {time_logger.get_duration('Flow sampling'):.2f} s.")
        save_df_data(df_data, df_grads_fname, theta_names=getattr(flow, "theta_names", None))

    if args.potential_force is not None:
        df_data["force"] = read_force(args.potential_force, df_data["eta"])

    # ================= Applying a spatial mask ================
    if args.potential_mask is not None:
        if args.plummer_mask_p_min > 0:
            # Assume that this is a Plummer Sphere with dust
            # args.potential_mask is assumed to contain the file name of the dustmap
            # The plummer sphere has spatial and velocity scaled up by 10 from unity, and a sharp cut-off at r=8
            print(f"Applying Plummer Sphere mask with p_min = {args.plummer_mask_p_min} ... from dust map {args.potential_mask}")
            plummer = plummer_sphere.PlummerSphereSelfn(
                k=10, gamma=10, r_max=8.0,
                dustmap_fname=args.potential_mask,
                dustmap_n_samples=1024*1024
            )
            p_obs = plummer.p_obs(df_data["eta"][:, :3])
            mask = p_obs >= args.plummer_mask_p_min
        else:
            # Update df_data to include only the data within the mask
            print(f"Applying potential mask from {args.potential_mask} ...")
            mask = utils.get_mask_eta(df_data["eta"], args.potential_mask)[0]
        for key in df_data:
            df_data[key] = df_data[key][mask]
    if args.potential_core_mask is not None:
        df_data["core"] = core_column(df_data["eta"], args.potential_core_mask)

    # ================= Dropping points no flow could solve ================
    # flow_sampling leaves NaN where every flow's ODE solve at a point stalled; such a point
    # cannot enter the potential's loss. More than a few means a broken flow, which raises.
    df_data = utils.drop_nonfinite_rows(df_data, MAX_NONFINITE_DF_FRAC, what="DF points")

    # ================= Training the potential =================
    if args.potential_training:
        print(params["Phi"])
        print("Fitting the potential ...")
        time_logger.start('Potential training')

        train_potential(
            df_data,
            potential_dir,
            **params["Phi"],
            theta_names=(utils.theta_names_in(df_grads_fname) if Path(df_grads_fname).exists()
                         else getattr(flow, "theta_names", None)),
            ignore_nobs=args.potential_ignore_nobs,
            no_data_shuffling=args.no_data_shuffling,
            shared_selfn=args.potential_shared_selfn,
        )
        time_logger.stop('Potential training')
        print(f"Training took {time_logger.get_duration('Potential training'):.2f} s.")

    # ================= Basic potential benchmarking =================
    if args.basic_potential_benchmarking:
        phi_model, loss_history = load_potential(
            potential_dir, load_history=True
        )
        fname_mask = args.potential_mask
        if args.plummer_mask_p_min > 0:
            fname_mask = None
        spherical_origin = (0, 0, 0)
        cylindrical_origin = (
            params['Phi'].get('frameshift_opts', {'r0': 8.277})['r0'],
            0, -utils.DEFAULT_Z_SUN if args.basic_potential_benchmarking_gaia_units else 0.
        )
        potential_benchmarking.benchmark_potential(
            phi_model, loss_history,
            fname_mask, data, attrs, df_data,
            spherical_origin, cylindrical_origin,
            is_gaia=args.basic_potential_benchmarking_gaia_units,
            plot_ntrue=args.potential_ignore_nobs,     # was ~: always truthy, so n_true even for a full-DF fit
            ignore_nobs=args.potential_ignore_nobs,
            value_lims=(json.loads(Path(args.basic_potential_benchmarking_lims).read_text())
                        if args.basic_potential_benchmarking_lims else None),
            save_dir=run_dir / args.basic_potential_benchmarking_dir,
            experimental=args.basic_potential_benchmarking_experimental,
        )

    return 0


if __name__ == "__main__":
    main()
