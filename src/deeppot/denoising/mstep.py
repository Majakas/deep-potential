"""The M-step: refit the flow on the weighted imputations.

Three things this module exists to enforce, each of which the 4D prototype got wrong.

**Budgets are in gradient steps, not epochs.** The imputed set is `n_draws` times larger
than the star count, so reusing a tuned `n_epochs` silently multiplies the training budget
by `n_draws`. A `Budget` is a step count; epochs are derived from it and the actual step
count is checked against the plan.

**The train/validation split is by star.** Splitting the flattened rows puts a star's own
imputed draws on both sides, and the validation loss then measures nothing.

**Every call starts a fresh optimizer, schedule and empty loss history.** The shared
trainer resumes by inferring its start epoch from the length of the history it is handed,
so passing an accumulated history across EM iterations would silently train for zero
epochs. `fit` never passes one, and asserts afterwards that the steps it planned are the
steps that ran.

A flow conditioned on labels θ has a third component, the θ flow g(θ), trained with its
own budget from `df.theta_flow_opts`. It is retrained every M-step because a label computed
from the parallax (M_G) moves with the imputed draws; a noiseless one (Fe/H) does not, and
then the refit costs little and changes nothing.

The peak learning rate is held constant across EM iterations. Decaying it, as the
prototype did, makes the model stop moving because the schedule decayed rather than
because EM converged, which corrupts every iterate-based diagnostic.
"""
import copy
from dataclasses import dataclass, field

import jax
import numpy as np

from deeppot import fit_all
from deeppot.flow_matching_conditional import COMPONENTS as FLOW_COMPONENTS
from deeppot.flow_matching_conditional import train_flow_matching_model

COMPONENTS = ("spatial", "conditional_velocity", "theta")
OPT_KEYS = ("spatial_flow_opts", "conditional_velocity_flow_opts", "theta_flow_opts")


@dataclass
class Budget:
    """Gradient steps for one M-step, per flow component. `theta` is 0 without θ."""
    spatial: int
    velocity: int
    theta: int = 0

    def scaled(self, frac):
        return Budget(max(1, int(round(self.spatial * frac))),
                      max(1, int(round(self.velocity * frac))),
                      max(1, int(round(self.theta * frac))) if self.theta else 0)

    def steps(self):
        return (self.spatial, self.velocity, self.theta)


@dataclass
class MStepReport:
    epochs: dict = field(default_factory=dict)
    steps_planned: dict = field(default_factory=dict)
    steps_run: dict = field(default_factory=dict)
    warmup_epochs: dict = field(default_factory=dict)
    final_train: dict = field(default_factory=dict)
    final_val: dict = field(default_factory=dict)
    n_train_rows: int = 0
    n_val_rows: int = 0
    n_train_stars: int = 0

    def as_dict(self):
        return {k: getattr(self, k) for k in
                ("epochs", "warmup_epochs", "steps_planned", "steps_run",
                 "final_train", "final_val",
                 "n_train_rows", "n_val_rows", "n_train_stars")}


def reference_budget(options, n_train_rows):
    """The tuned budget, in steps, that produced the clean fit.

    `n_train_rows` is the training-set size those hyperparameters were tuned at, so the
    step count is the tuned `n_epochs` times that set's steps per epoch.
    """
    df = options["df"]
    steps = []
    for key in OPT_KEYS:
        if key == "theta_flow_opts" and not df.get("theta_names"):
            continue
        bs = int(df[key]["batch_size"])
        steps.append(int(df[key]["n_epochs"]) * (n_train_rows // bs))
    return Budget(*steps)


def split_by_star(imputation, val_frac, seed):
    """Split imputed rows into train/val by STAR, never by row."""
    stars = np.unique(imputation.star_id)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(stars)
    n_val = int(len(stars) * val_frac)
    val_stars = np.zeros(int(stars.max()) + 1, dtype=bool)
    val_stars[perm[:n_val]] = True
    is_val = val_stars[imputation.star_id]
    def pack(m):
        out = {"eta": np.asarray(imputation.eta[m], dtype="f4"),
               "weights": np.asarray(imputation.w[m], dtype="f4")}
        if imputation.theta is not None:
            out["theta"] = np.asarray(imputation.theta[m], dtype="f4")
        return out
    return pack(~is_val), pack(is_val), int(len(stars) - n_val)


def fit(model, imputation, options, budget, norm_mean, norm_std, key,
        val_frac_stars=0.1, time_logger=None):
    """One M-step. Returns (model, report, loss_history)."""
    train_data, val_data, n_train_stars = split_by_star(
        imputation, val_frac_stars, seed=int(jax.random.key_data(key)[-1]))
    report = MStepReport(
        n_train_rows=len(train_data["eta"]), n_val_rows=len(val_data["eta"]),
        n_train_stars=n_train_stars)

    df = options["df"]
    loss_history = None                       # never carried in; see the module docstring
    for which, okey, planned in zip(COMPONENTS, OPT_KEYS, budget.steps()):
        if which == "theta" and model.theta_flow is None:
            continue
        opts = df[okey]
        batch_size = min(int(opts["batch_size"]), len(train_data["eta"]))
        steps_per_epoch = max(1, len(train_data["eta"]) // batch_size)
        epochs = max(1, int(round(planned / steps_per_epoch)))

        # The tuned warm-up is quoted in epochs of the ORIGINAL training set. An M-step
        # runs fewer, longer epochs -- the imputed set is `n_draws` times bigger and the
        # budget is a fraction of the tuned one -- so copying the number across would ask
        # for more warm-up epochs than the M-step has, and the cosine schedule divides by
        # (cycle - warmup). Preserve the FRACTION of the cycle spent warming up instead.
        lr_opts = copy.deepcopy(opts["lr_opts"])
        warmup_frac = float(lr_opts.get("warmup_epochs", 0)) / max(int(opts["n_epochs"]), 1)
        lr_opts["warmup_epochs"] = int(min(max(0, round(warmup_frac * epochs)),
                                           max(epochs - 1, 0)))

        optimizer, schedule = fit_all.get_optimizer_and_schedule(
            options_lr=lr_opts, steps_per_epoch=steps_per_epoch, epochs=epochs)

        # The component's own time scheduler when its block carries one, else the
        # df-level default; the same rule as fit_all.train_flow_conditional.
        ts_type, ts_param = fit_all.time_scheduler_for(
            opts, df.get("time_scheduler_type", "uniform"), df.get("time_scheduler_param", 2.0))
        key, subkey = jax.random.split(key)
        model, loss_history = train_flow_matching_model(
            key=subkey, model=model, which_flow=which,
            optimizer=optimizer, schedule=schedule,
            schedule_type=lr_opts["type"], lr_final=lr_opts.get("final"),
            train_data=train_data, val_data=val_data,
            norm_mean=norm_mean, norm_std=norm_std,
            epochs=epochs, batch_size=batch_size,
            time_scheduler_type=ts_type, time_scheduler_param=ts_param,
            loss_params=opts["loss_opts"], loss_history=loss_history,
            time_logger=time_logger, checkpoint_frequency_epochs=-1,
            train_fourier_freqs=df.get("train_fourier_freqs"),
        )
        jax.clear_caches()

        label = FLOW_COMPONENTS[which][1]
        ran = len(loss_history[f"train_{label}"])
        report.epochs[which] = epochs
        report.warmup_epochs[which] = lr_opts["warmup_epochs"]
        report.steps_planned[which] = planned
        report.steps_run[which] = ran * steps_per_epoch
        report.final_train[which] = float(loss_history[f"train_{label}"][-1])
        report.final_val[which] = float(loss_history[f"val_{label}"][-1])
        # The trainer reports what it did; the caller checks. This is the guard against
        # the whole class of "silently trained for zero epochs" failures.
        if ran != epochs:
            raise RuntimeError(
                f"{which}: asked for {epochs} epochs, trainer ran {ran}. A non-empty "
                "loss history or an early-stopping trigger is the usual cause.")
    return model, report, loss_history
