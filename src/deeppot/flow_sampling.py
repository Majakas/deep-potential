from tqdm import tqdm
import time
import numpy as np

from deeppot import utils
from deeppot import fit_all
from deeppot.flow_vector_fields import with_solver_limits

import equinox as eqx
import jax
import jax.nn as jnn
import jax.numpy as jnp

from pathlib import Path
import glob
import json
import h5py

# The ODE step cap of a sampling solve (`sample_from_different_flows`): a row that reaches it is redrawn. The rows of
# a batch step together until the slowest is done, so a capped batch costs cap / (typical steps) normal batches: where
# a solve takes ~100 steps, one batch capped at 4096 took 417 s against 10 s.
SAMPLE_MAX_STEPS = 1024

# θ: flows conditioned on extra labels (Fe/H, M_G, ...) take `theta` (n, d) beside eta
# everywhere below. Every gradient is d/d eta at fixed θ, so gradient arrays stay (n, 6).
# Without θ, `theta` is None and each function is exactly what it was before θ existed.


@eqx.filter_jit
def _lnf_fn(model, eta_batch, theta_batch=None):
    if theta_batch is None:
        return jax.vmap(model.log_prob)(eta_batch)
    return jax.vmap(model.log_prob)(eta_batch, theta_batch)


@eqx.filter_jit
def _lnp_fn(model, eta_batch, theta_batch=None):
    if theta_batch is None:
        return jax.vmap(model.log_prob_velocity_given_position)(eta_batch)
    return jax.vmap(model.log_prob_velocity_given_position)(eta_batch, theta_batch)


def _rows(a, sl):
    return None if a is None else a[sl]


def flows_theta_names(flow_list):
    """The θ names the flows are conditioned on ([] for none). All must agree."""
    names = [list(getattr(f, "theta_names", [])) for f in flow_list]
    if any(n != names[0] for n in names):
        raise ValueError(f"The flows are conditioned on different θ: {names}")
    return names[0]


def flow_dirs_theta_names(flow_dirs):
    """`flows_theta_names` from the flows' metadata.json, without loading the models."""
    names = [json.loads((Path(d) / "metadata.json").read_text()).get("theta_names", []) for d in flow_dirs]
    if any(n != names[0] for n in names):
        raise ValueError(f"The flows in {flow_dirs} are conditioned on different θ: {names}")
    return names[0]


def knn_theta_sampler(x_ref, theta_ref, k=64):
    """θ for positions drawn without a flow: each takes the θ of one of its `k` nearest
    reference stars in x (`x_ref` (n, 3), `theta_ref` (n, d)), picked uniformly.

    This is the observed p(θ | x), which keeps θ inside the data's support. Any θ
    distribution is valid for the Boltzmann equation, which holds at each θ; this one
    only sets how the potential's loss weights the θ slices. Returns `draw(rng, x)`.
    """
    from scipy.spatial import cKDTree
    tree = cKDTree(np.asarray(x_ref, dtype="f8"))
    theta_ref = np.asarray(theta_ref, dtype="f4")
    k = int(min(k, len(theta_ref)))

    def draw(rng, x):
        _, idx = tree.query(np.asarray(x, dtype="f8"), k=k)
        idx = np.asarray(idx).reshape(len(x), k)
        return theta_ref[idx[np.arange(len(x)), rng.integers(0, k, len(x))]]

    return draw


def batched_log_prob(model, eta, batch_size=4096, which="both", progress=True, theta=None):
    """Log probabilities WITHOUT gradients, evaluated in batches.

    Separate from :func:`calculate_log_prob_and_derivatives`, which fuses value and
    gradient into a single `value_and_grad` pass. Both exist because the two costs differ
    a lot and are paid in different places: the denoising E-step needs `log_prob` alone
    for every importance sample, and at GDR3 scale that is the dominant term -- so it is
    worth being able to measure and pay for it on its own.

    .. warning::
        **The result depends on ``batch_size``.** ``log_prob`` is a diffrax ODE solve
        under an adaptive stepsize controller, and under ``vmap`` the controller must
        choose one step sequence for the entire batch. Which points share a batch
        therefore changes the accepted steps and shifts the answer by about the solver
        tolerance -- measured at a median of 3e-3 in ln f (~0.3% in f) between batch
        sizes of 256 and 2048, with the same batch size reproducing exactly.

        Two consequences. Hold ``batch_size`` fixed across anything you intend to
        compare, and record it. And treat differences below ~3e-3 in quantities built
        from ln f (EM importance weights, the marginal likelihood L_k) as solver noise
        rather than signal, unless the flow's ``rtol`` has been tightened.

    Args:
        which: ``"full"`` for ln f(x, v), ``"velocity"`` for ln p(v | x), or ``"both"``.
            With θ, "full" is ln g(θ) + ln n(x | θ) + ln p(v | x, θ).
        theta: (n, d) labels for a flow conditioned on θ, else None.

    Returns:
        ``(lnf, lnp)``, each of shape (n,); whichever was not requested is None.
    """
    n = len(eta)
    n_batches = -(-n // batch_size)
    want_f = which in ("full", "both")
    want_p = which in ("velocity", "both")
    lnf = np.zeros(n, dtype="f4") if want_f else None
    lnp = np.zeros(n, dtype="f4") if want_p else None

    steps = range(n_batches)
    if progress:
        steps = tqdm(steps, desc=f"log_prob ({which})")
    for k in steps:
        sl = slice(k * batch_size, (k + 1) * batch_size)
        batch = eta[sl]
        if want_f:
            lnf[sl] = np.asarray(_lnf_fn(model, batch, _rows(theta, sl)))
        if want_p:
            lnp[sl] = np.asarray(_lnp_fn(model, batch, _rows(theta, sl)))
    return lnf, lnp


def value_and_grad_lnf_fn(model, eta_batch, theta_batch=None):
    """Calculates the value and gradient of the log probability of the full phase space.
    With θ the gradient is with respect to eta at fixed θ (the first argument only)."""
    if theta_batch is None:
        return jax.vmap(eqx.filter_value_and_grad(model.log_prob))(eta_batch)
    return jax.vmap(eqx.filter_value_and_grad(model.log_prob))(eta_batch, theta_batch)


def value_and_grad_lnp_fn(model, eta_batch, theta_batch=None):
    """Calculates the value and gradient of the log probability of the velocity given position.
    The velocity gradient is identical to the gradient of the full log probability."""
    if theta_batch is None:
        return jax.vmap(eqx.filter_value_and_grad(model.log_prob_velocity_given_position))(eta_batch)
    return jax.vmap(eqx.filter_value_and_grad(model.log_prob_velocity_given_position))(eta_batch, theta_batch)


def value_and_grad_lnn_fn(model, x_batch, theta_batch=None):
    """Value and gradient of ln n(x), the spatial flow's log density of the position x (n, 3).
    With θ the gradient is with respect to x at fixed θ."""
    if theta_batch is None:
        return jax.vmap(eqx.filter_value_and_grad(model.log_prob_position))(x_batch)
    return jax.vmap(eqx.filter_value_and_grad(model.log_prob_position))(x_batch, theta_batch)


def flow_sample_counts(attrs_list, n_samples):
    """
    How many of `n_samples` each flow draws: proportional to its training count `attrs["n"]`,
    so the pooled sample follows the training mixture. Flows trained on the same rows get equal
    shares. The rounding remainder goes to flow 0, so the counts always sum to `n_samples`.

    Shared by `sample_from_different_flows` and by anything that needs to know the blocks of
    its output (the sample is concatenated flow by flow, in `attrs_list` order).
    """
    tot_n = sum([attrs["n"] for attrs in attrs_list])
    counts = [(attrs["n"] * n_samples) // tot_n for attrs in attrs_list]
    counts[0] += n_samples - sum(counts)  # Fix off by one due to rounding
    return counts


def sample_from_different_flows(
    key,
    flow_list,
    attrs_list,
    n_samples,
    sample_batch_size=5000,
    return_theta=False,
    max_steps=SAMPLE_MAX_STEPS,
):
    """
    Returns a combined sample from different flows, while respecting their own
    spatial boundaries. When getting the averaged differentials at a point,
    only flows are counted whose training data are complete in that volume.

    Flows conditioned on θ draw θ ~ g first; `return_theta=True` then returns (eta, θ),
    and is required. With it and flows without θ, θ is None.

    Each batch's ODE solve stops after `max_steps` (None: the flow's own cap, 100000, which
    raises). A row that reaches the cap comes back NaN, is dropped and redrawn, and the number
    dropped is printed. A batch runs until its slowest row finishes, so one stiff row (one in
    ~1.5M rows of a metallicity-conditioned flow) otherwise holds the batch for most of an hour
    and then raises.
    """
    has_theta = bool(flows_theta_names(flow_list))
    if has_theta and not return_theta:
        raise ValueError("These flows are conditioned on θ: pass return_theta=True to get it with eta.")
    nflow_samples = flow_sample_counts(attrs_list, n_samples)

    # Do ceiling divide
    # https://stackoverflow.com/questions/14822184/is-there-a-ceiling-equivalent-of-operator-in-python
    nflow_batches = [
        -(-nflow_samples[i] // sample_batch_size) for i in range(len(nflow_samples))
    ]
    total_iters = sum(nflow_batches)

    eta = []
    theta = []
    n_dropped = 0
    print("Sampling eta..")

    with tqdm(total=total_iters, desc="Sampling flows") as pbar:
        for i, flow in enumerate(flow_list):
            attrs = attrs_list[i]
            if max_steps is not None:
                flow = with_solver_limits(flow, max_steps, throw=False)

            n_processed = 0
            while True:
                key, sample_key = jax.random.split(key)
                if has_theta:
                    eta_sample, theta_sample = (np.array(a) for a in flow.sample_with_theta(sample_key, sample_batch_size))
                else:
                    eta_sample = np.array(flow.sample(sample_key, sample_batch_size))
                finite = np.isfinite(eta_sample).all(axis=1)
                if not finite.all():
                    n_dropped += int((~finite).sum())
                    eta_sample = eta_sample[finite]
                    if has_theta:
                        theta_sample = theta_sample[finite]
                # Reject samples that are outside the range of validity

                if attrs["has_spatial_cut"]:
                    idx = utils.get_index_of_points_inside_attrs(eta_sample, attrs)
                    idx_size = eta_sample[idx].shape[0]
                    n_keep = min(nflow_samples[i] - n_processed, idx_size)
                    n_processed += n_keep

                    eta.append(eta_sample[idx][:n_keep])
                    if has_theta:
                        theta.append(theta_sample[idx][:n_keep])
                else:
                    n_keep = min(nflow_samples[i] - n_processed, eta_sample.shape[0])
                    eta_sample = eta_sample[:n_keep]
                    n_processed += n_keep

                    eta.append(eta_sample)
                    if has_theta:
                        theta.append(theta_sample[:n_keep])
                # If we have enough samples, we can stop
                if n_processed >= nflow_samples[i]:
                    break

                pbar.update(1)
            jax.clear_caches()

    # All eta will have at least one flow in their volume of validity
    eta = np.concatenate(eta, axis=0)
    print(f'Shape of sampled eta: {eta.shape}; {n_dropped} rows dropped at the solver cap of {max_steps} steps')

    if return_theta:
        return eta, (np.concatenate(theta, axis=0) if has_theta else None)
    return eta


def sample_uniformly_within_mask(
    key,
    flow_list,
    attrs_list,
    fname_mask=None,
    n_samples=10000,
    sample_batch_size=5000,
    theta_sampler=None,
    return_theta=False,
):
    """
    Samples uniformly within a defined volume for the spatial component. Works in two
    mutually exclusive regimes. If fname_mask is not None, then uniformly samples within
    the mask. If r_out is not None, then uniformly samples within a sphere of radius r_out.
    The velocity component is sampled using the conditional component of the flow.

    The key seeds the positions, labels and velocities. Exactly n_samples rows
    are returned. For flows conditioned on θ, θ at each position comes from `theta_sampler`
    (`knn_theta_sampler`), and `return_theta=True` returns (eta, θ), as in
    `sample_from_different_flows`.
    """
    has_theta = bool(flows_theta_names(flow_list))
    if has_theta and (theta_sampler is None or not return_theta):
        raise ValueError("These flows are conditioned on θ: pass a theta_sampler and return_theta=True.")
    if sample_batch_size == -1:
        sample_batch_size = n_samples
    if n_samples <= 0 or sample_batch_size <= 0:
        raise ValueError("n_samples and sample_batch_size must be positive")
    r_out = attrs_list[0]['r_out']
    if "r_in" not in attrs_list[0]:
        r_in = 0.0
    else:
        r_in = attrs_list[0]['r_in']

    position_key, theta_key, key = jax.random.split(key, 3)
    position_rng = np.random.default_rng(np.asarray(jax.random.key_data(position_key)))

    q_grids = []
    n_done = 0
    while n_done < n_samples:
        u = position_rng.random(sample_batch_size)
        costheta = 2 * position_rng.random(sample_batch_size) - 1
        phi = 2 * np.pi * position_rng.random(sample_batch_size)

        theta = np.arccos(costheta)

        r = ((u * (r_out**3 - r_in**3)) + r_in**3)**(1/3)

        x_grid = r * np.sin(theta) * np.cos(phi)
        y_grid = r * np.sin(theta) * np.sin(phi)
        z_grid = r * np.cos(theta)

        q_grid = np.zeros(shape=(sample_batch_size, 3), dtype='f4')
        q_grid[:,0] = x_grid
        q_grid[:,1] = y_grid
        q_grid[:,2] = z_grid

        if fname_mask is not None:
            mask_grid = utils.get_mask_eta(q_grid, fname_mask, r_min=r_in, r_max=r_out)[0]
            q_grid = q_grid[mask_grid]

        q_grid = q_grid[:n_samples - n_done]
        q_grids.append(q_grid)
        n_done += len(q_grid)

    q_grids = np.concatenate(q_grids, axis=0)
    theta_grids = None
    if has_theta:
        theta_rng = np.random.default_rng(np.asarray(jax.random.key_data(theta_key)))
        theta_grids = theta_sampler(theta_rng, q_grids)

    # Sample velocities evenly from the flow models.
    v_grids = []
    n_per_flow, remainder = divmod(n_samples, len(flow_list))
    counts = [n_per_flow + (i < remainder) for i in range(len(flow_list))]
    total_batches = sum(-(-count // sample_batch_size) for count in counts)
    start = 0
    with tqdm(total=total_batches, desc="Sampling velocities") as pbar:
        for flow, count in zip(flow_list, counts):
            if count == 0:
                continue
            end = start + count
            for offset in range(start, end, sample_batch_size):
                rows = slice(offset, min(offset + sample_batch_size, end))
                key, vel_key = jax.random.split(key)
                if has_theta:
                    v_batch = flow.sample_velocity_given_position(vel_key, q_grids[rows], theta_grids[rows])
                else:
                    v_batch = flow.sample_velocity_given_position(vel_key, q_grids[rows])
                v_grids.append(np.asarray(v_batch))
                pbar.update(1)

            start = end
            jax.clear_caches()

    v_grids = np.concatenate(v_grids, axis=0)

    # Combine positions and velocities into full phase space
    eta = np.concatenate([q_grids, v_grids], axis=1)

    if return_theta:
        return eta, theta_grids
    return eta


def _value_and_grad_evaluator(flow, which, n_eta, pbar):
    """`evaluate(cap, rows)` for `utils.two_pass_logp`: (value, d value / d eta) of ln f
    (`which="full"`) or ln p ("velocity") as (n, 1 + n_eta), or (value, d value / dx) of
    ln n(x) ("position") as (n, 1 + n_eta // 2), where rows are eta or (eta, θ).
    NaN where the solve reached `cap`."""
    fn = {"full": value_and_grad_lnf_fn, "velocity": value_and_grad_lnp_fn,
          "position": value_and_grad_lnn_fn}[which]
    n_in = n_eta // 2 if which == "position" else n_eta   # ln n(x) takes the position alone
    capped = {}

    def evaluate(cap, rows):
        if cap not in capped:
            capped[cap] = with_solver_limits(flow, cap, throw=False)
        theta = rows[:, n_eta:] if rows.shape[1] > n_eta else None
        value, grad = fn(capped[cap], rows[:, :n_in], theta)
        if cap == utils.FAST_MAX_STEPS:
            pbar.update(1)
        return np.concatenate([np.asarray(value)[:, None], np.asarray(grad)], axis=1)
    return evaluate


def calculate_log_prob_and_derivatives(eta, flow_list, attrs_list, ignore_nobs=False, grad_batch_size=500,
                                       theta=None):
    """
    Calculates lnf, dlnf/deta, and dlnp/deta for a given sample of phase-space points eta.

    For flows conditioned on θ, `theta` (n, d) gives each point's labels; the gradients
    are d/d eta at fixed θ, and lnf includes ln g(θ), whose gradient in eta is zero.

    Each ODE solve is capped (`utils.two_pass_logp`). A point that a flow cannot solve
    within the flow's own step cap is NaN for that flow, as a point outside its spatial
    cut is: `combine_log_prob_and_derivatives` averages over the other flows, and the
    potential fit drops a point no flow could solve.
    """
    print("Calculating log probabilities and their derivatives..")
    n_batches = -(-len(eta) // grad_batch_size)
    n_eta = eta.shape[1]
    rows = np.asarray(eta) if theta is None else np.concatenate([np.asarray(eta), np.asarray(theta, dtype=eta.dtype)], axis=1)
    parts = ("velocity",) if ignore_nobs else ("full", "velocity")
    dlnf_deta_list = np.zeros((len(flow_list),) + eta.shape, dtype="f4")
    lnf_list = np.zeros((len(flow_list), len(eta)), dtype="f4")
    dlnp_deta_list = np.zeros((len(flow_list),) + eta.shape, dtype="f4")
    lnp_list = np.zeros((len(flow_list), len(eta)), dtype="f4")

    with tqdm(total=n_batches * len(flow_list) * len(parts), desc="Calculating lnf, lnp, dlnf/deta, dlnp/deta") as pbar:
        for i, flow in enumerate(flow_list):
            res = {}
            for which in parts:
                out, n_slow, _, _ = utils.two_pass_logp(
                    _value_and_grad_evaluator(flow, which, n_eta, pbar), rows, grad_batch_size)
                if n_slow:
                    n_stalled = int((~utils.finite_rows(out)).sum())
                    print(f"Flow {i+1} ({which}): {n_slow} points needed more than {utils.FAST_MAX_STEPS} ODE "
                          f"steps; {n_stalled} needed more than {utils.FULL_MAX_STEPS} and are NaN.")
                res[which] = (out[:, 0].astype("f4"), out[:, 1:].astype("f4"))
            lnp, dlnp_deta = res["velocity"]
            if not ignore_nobs:
                lnf, dlnf_deta = res["full"]

            if attrs_list[i]["has_spatial_cut"]:
                print(f'Flow {i+1} has spatial cut. Applying it to gradients and log probabilities.')
                # Replace all out-of-bounds values with np.nan. That way, np.nanmean ignores them.
                idx = utils.get_index_of_points_inside_attrs(eta, attrs_list[i])
                if not ignore_nobs:
                    dlnf_deta[~idx] = np.nan
                    lnf[~idx] = np.nan
                dlnp_deta[~idx] = np.nan
                lnp[~idx] = np.nan

            dlnp_deta_list[i] = dlnp_deta
            lnp_list[i] = lnp
            if not ignore_nobs:
                dlnf_deta_list[i] = dlnf_deta
                lnf_list[i] = lnf
            else:
                dlnf_deta_list[i] = dlnp_deta
                lnf_list[i] = lnp

    return lnf_list, dlnf_deta_list, lnp_list, dlnp_deta_list


def calculate_ln_n_and_derivatives(eta, flow_list, attrs_list, grad_batch_size=2048, theta=None):
    """ln n_obs(x) and d ln n_obs / dx of each flow's spatial part at the positions of `eta`.

    The counterpart of `calculate_log_prob_and_derivatives` for the observed density alone:
    the 3D spatial flow is solved, not the 6D one, so it costs about what ln p does. Points
    outside a flow's spatial cut, and solves that stall, are NaN for that flow. Returns
    (lnn_list (n_flows, n), dlnn_dx_list (n_flows, n, 3)); combine them with
    `combine_log_prob_and_derivatives(lnn, dlnn, lnn, dlnn)`, the same robust mean as the
    gradients of ln f.
    """
    n_eta = eta.shape[1]
    rows = np.asarray(eta) if theta is None else np.concatenate([np.asarray(eta), np.asarray(theta, dtype=eta.dtype)], axis=1)
    n_batches = -(-len(eta) // grad_batch_size)
    lnn_list = np.zeros((len(flow_list), len(eta)), dtype="f4")
    dlnn_list = np.zeros((len(flow_list), len(eta), n_eta // 2), dtype="f4")
    with tqdm(total=n_batches * len(flow_list), desc="Calculating ln n, dln n/dx") as pbar:
        for i, flow in enumerate(flow_list):
            out, n_slow, _, _ = utils.two_pass_logp(
                _value_and_grad_evaluator(flow, "position", n_eta, pbar), rows, grad_batch_size)
            if n_slow:
                n_stalled = int((~utils.finite_rows(out)).sum())
                print(f"Flow {i+1} (position): {n_slow} points needed more than {utils.FAST_MAX_STEPS} ODE "
                      f"steps; {n_stalled} needed more than {utils.FULL_MAX_STEPS} and are NaN.")
            lnn, dlnn = out[:, 0].astype("f4"), out[:, 1:].astype("f4")
            if attrs_list[i]["has_spatial_cut"]:
                idx = utils.get_index_of_points_inside_attrs(eta, attrs_list[i])
                lnn[~idx], dlnn[~idx] = np.nan, np.nan
            lnn_list[i], dlnn_list[i] = lnn, dlnn
    return lnn_list, dlnn_list


def ln_n_obs_of_flow(flow, attrs, eta, theta=None, grad_batch_size=2048):
    """ln n_obs and d ln n_obs / dx of one flow at the rows of `eta`, at the labels `theta` (n, d) for a flow
    conditioned on θ. Then ln n_obs(x, θ) = ln p(x | θ) + ln g(θ): g adds to the value, never to the x-gradient.
    Returns (lnn (n,), dlnn (n, 3)), NaN outside the flow's spatial cut and where its solve stalled."""
    lnn, dlnn = calculate_ln_n_and_derivatives(eta, [flow], [attrs], grad_batch_size=grad_batch_size, theta=theta)
    lnn, dlnn = lnn[0], dlnn[0]
    if theta is not None:
        g = eqx.filter_jit(jax.vmap(flow.log_prob_theta))
        lnn = lnn + np.concatenate([np.asarray(g(theta[i:i + 65536])) for i in range(0, len(theta), 65536)]).astype("f4")
    return lnn, dlnn


def combine_ln_n_obs(lnn_list, dlnn_list):
    """The flows' ln n_obs (`ln_n_obs_of_flow`, stacked) combined as their ln f is (`combine_log_prob_and_derivatives`),
    and the scatter of d ln n_obs / dx across the flows, |std| per row. Rows that no flow solved stay NaN.
    Returns (lnn_obs (n,), dlnn_obs_dq (n, 3), dlnn_obs_scatter (n,))."""
    lnn, dlnn = np.asarray(lnn_list), np.asarray(dlnn_list)
    lnn_obs, dlnn_obs, _, _ = combine_log_prob_and_derivatives(lnn, dlnn, lnn, dlnn)
    return lnn_obs, dlnn_obs, np.linalg.norm(np.nanstd(dlnn, axis=0), axis=1)


def full_df_gradients(df_data, lnn_obs, dlnn_obs_dq):
    """`df_data` (a gradient file's datasets) with lnf and dlnf_deta of the full DF, ln f = ln n_obs + ln p.

    A conditional gradient file (sampled with --ignore-nobs) holds a copy of dlnp_deta as dlnf_deta. This rebuilds
    the full DF's from ln n_obs at the same rows (`combine_ln_n_obs`): what sampling without --ignore-nobs writes,
    up to the flows' combination, here of n_obs and p separately. lnp and dlnp_deta are kept as they are, and the
    n_obs columns are added, so the source stays readable."""
    n_dim = df_data["eta"].shape[1] // 2
    dlnf = np.array(df_data["dlnp_deta"], copy=True)
    dlnf[:, :n_dim] += dlnn_obs_dq
    return dict(df_data, lnf=(df_data["lnp"] + lnn_obs).astype("f4"), dlnf_deta=dlnf,
                lnn_obs=np.asarray(lnn_obs, dtype="f4"), dlnn_obs_dq=np.asarray(dlnn_obs_dq, dtype="f4"))


def std(x, axis=None):
    # return percentile based std
    return 0.5 * (np.nanpercentile(x, 84, axis=axis) - np.nanpercentile(x, 16, axis=axis))


def robust_mean(data, sigma=5.0, max_iter=5, axis=None, use_mad=True):
    """
    Compute a robust mean by sigma-clipping outliers along a given axis.

    Parameters
    ----------
    data : array_like
        Input array.
    sigma : float, optional
        Clipping threshold in standard deviations. Default is 5.
    max_iter : int, optional
        Maximum number of iterations. Default is 5.
    axis : int or None, optional
        Axis along which to compute the mean. If None, flatten the array.
    use_mad : bool, optional
        If True, use median/MAD for robust scale estimation.
        If False, use mean/std.

    Returns
    -------
    clipped_mean : ndarray
        Robust mean computed along the specified axis.
    mask : ndarray (bool)
        Boolean mask of values kept (same shape as input).
    """
    data = np.asanyarray(data, dtype=float)
    mask = np.isfinite(data)
    n0 = np.sum(mask)

    # Initialize working copy
    clipped = np.where(mask, data, np.nan)

    for _ in range(max_iter):
        if use_mad:
            center = np.nanmedian(clipped, axis=axis, keepdims=True)
            scale = 1.4826 * np.nanmedian(np.abs(clipped - center), axis=axis, keepdims=True) + 1e-8
        else:
            center = np.nanmean(clipped, axis=axis, keepdims=True)
            scale = np.nanstd(clipped, axis=axis, keepdims=True) + 1e-8

        # Avoid division by zero
        scale = np.where(scale == 0, np.nan, scale)

        new_mask = np.abs(clipped - center) <= sigma * scale
        new_mask &= np.isfinite(clipped)

        # Stop if mask is unchanged
        if np.all(new_mask == mask):
            break

        mask = new_mask
        clipped = np.where(mask, data, np.nan)

    # Compute final robust mean
    clipped_mean = np.nanmean(clipped, axis=axis)
    n1 = np.sum(mask)
    print(f'Robust mean: {100 * (1 - n1 / n0):.3f}% outliers removed.')
    return clipped_mean


def combine_log_prob_and_derivatives(lnf_list, dlnf_deta_list, lnp_list, dlnp_deta_list):
    """
    Returns the combined gradients and log probabilities over multiple flows. We do this
    by taking the mean of the gradients and probabilities at each point, ignoring
    out-of-bounds values (which are already set to np.nan).

    Before combining the flows, we perform outlier rejection based on how similar the flows are to
    the, initial, averaged flow. This is done by calculating the standard deviation of the deviation
    of the log densities from the averaged log density, and rejecting the flows which deviate too much.
    """
    if len(lnf_list) > 1:
        # Initial robust average to find a baseline
        lnf_best = robust_mean(lnf_list, axis=0)

        # Deviation is calculated in log space
        deviation = std(np.stack(lnf_list, axis=1) - lnf_best[:, None], axis=0)

        # Normalize deviation to be comparable across phase space
        median_deviation = np.nanmedian(deviation)
        if median_deviation > 0:
            deviation /= median_deviation

        threshold = 1.15  # Reject flows that deviate more than this factor times the median deviation
        idx_rejected = deviation > threshold
        n_rejected = np.sum(idx_rejected)
        print(f'Rejecting {n_rejected} out of {lnf_list.shape[0]} flows based on deviation threshold {threshold}.')
        print(f'Rejected flows: {np.where(idx_rejected)[0]}')

        # Create a masked array to perform the final robust mean
        # We mask entire flows, not individual points
        # The mean is taken for the non-log quantities, then converted back to log
        lnf_best = np.log(np.nanmean(np.exp(lnf_list[~idx_rejected]), axis=0))
        dlnf_deta_best = 1 / np.exp(lnf_best)[:, None] * robust_mean(
            np.exp(lnf_list[~idx_rejected])[:, :, None] * dlnf_deta_list[~idx_rejected],
            axis=0,
        )
        lnp_best = np.log(np.nanmean(np.exp(lnp_list[~idx_rejected]), axis=0))
        dlnp_deta_best = 1 / np.exp(lnp_best)[:, None] * robust_mean(
            np.exp(lnp_list[~idx_rejected])[:, :, None] * dlnp_deta_list[~idx_rejected],
            axis=0,
        )

    else:
        lnf_best = lnf_list[0]
        lnp_best = lnp_list[0]
        dlnf_deta_best = dlnf_deta_list[0]
        dlnp_deta_best = dlnp_deta_list[0]

    return lnf_best, dlnf_deta_best, lnp_best, dlnp_deta_best


def combine_gradient_files(paths):
    """Verify the shared sample rows, then combine the saved member gradients."""
    keys = ("lnf", "dlnf_deta", "lnp", "dlnp_deta")
    columns = {key: [] for key in keys}
    cuts = []
    with h5py.File(paths[0], "r") as reference:
        theta_names = utils.theta_names_in(reference)
        samples = {"eta": reference["eta"][:]}
        if "theta" in reference:
            samples["theta"] = utils.read_theta(reference, theta_names)
            if not theta_names or len(samples["theta"]) != len(samples["eta"]):
                raise ValueError(f"{reference.filename}: theta needs named columns aligned with eta")

        value_shape = (len(samples["eta"]),)
        gradient_shape = samples["eta"].shape
        shapes = (value_shape, gradient_shape, value_shape, gradient_shape)
        for i, path in enumerate(paths):
            with h5py.File(path, "r") as member:
                if i > 0:
                    if utils.theta_names_in(member) != theta_names:
                        raise ValueError(f"{path}: theta columns must match {reference.filename} in name and order")
                    utils.check_aligned_h5_rows(reference, member, ("eta", "theta"))
                for key, expected_shape in zip(keys, shapes):
                    if member[key].shape != expected_shape:
                        raise ValueError(f"{path}: {key} must have shape {expected_shape}")
                    columns[key].append(member[key][:].astype("f4"))
                cuts.append(member.attrs.get("spatial_cut_applied"))

    cut_attrs = ({"spatial_cut_applied": bool(cuts[0])}
                 if cuts[0] is not None and all(c == cuts[0] for c in cuts) else {})
    print("Combining gradients")
    combined = combine_log_prob_and_derivatives(*(np.asarray(columns[key]) for key in keys))
    return {**samples, **dict(zip(keys, combined))}, theta_names, cut_attrs


def sample_and_calculate_log_prob_derivatives(
    seed,
    flow_list,
    attrs_list,
    n_samples,
    grad_batch_size=500,
    sample_batch_size=5000,
    ignore_nobs=False,
    fraction_sampled_spatially_uniformly=0.0,
    fname_mask=None,
    theta_reference=None,
    theta_knn=64,
):
    """
    Samples from different flows, calculates log probabilities and their derivatives,
    and combines them.

    For flows conditioned on θ the result also holds `theta`. The spatially uniform
    part then needs `theta_reference` = (x (n, 3), θ (n, d)) of the training stars, from
    which `knn_theta_sampler` draws θ with `theta_knn` neighbours.
    """
    key = jax.random.key(seed)
    eta, theta = draw_samples(key, flow_list, attrs_list, n_samples, sample_batch_size,
                              fraction_sampled_spatially_uniformly, fname_mask, theta_reference, theta_knn)

    lnf_list, dlnf_deta_list, lnp_list, dlnp_deta_list = calculate_log_prob_and_derivatives(
        eta, flow_list, attrs_list, ignore_nobs, grad_batch_size, theta=theta)

    lnf, dlnf_deta, lnp, dlnp_deta = combine_log_prob_and_derivatives(np.array(lnf_list), np.array(dlnf_deta_list), np.array(lnp_list), np.array(dlnp_deta_list))

    ret = {"eta": eta, "dlnf_deta": dlnf_deta, "lnf": lnf, "lnp": lnp, "dlnp_deta": dlnp_deta}
    if theta is not None:
        ret["theta"] = theta
    return ret


def n_uniform_rows(n_samples, fraction_sampled_spatially_uniformly=0.0):
    """How many of the `n_samples` rows of a draw have uniform positions (they come first)."""
    return int(fraction_sampled_spatially_uniformly * n_samples)


def sample_blocks(attrs_list, n_samples, fraction_sampled_spatially_uniformly=0.0):
    """The layout of a draw of `n_samples` rows: (n_uniform, member_counts). The first `n_uniform` rows have
    uniform positions, the rest are drawn from the flows, `member_counts[f]` of them from flow f, in the
    order of `attrs_list` (`flow_sample_counts`, which needs each flow's training count `attrs["n"]`). The
    draw writes both into its file's attributes."""
    n_uniform = n_uniform_rows(n_samples, fraction_sampled_spatially_uniformly)
    if n_uniform == n_samples:                    # no flow rows: no training counts needed (a purely uniform draw)
        return n_uniform, [0] * len(attrs_list)
    return n_uniform, flow_sample_counts(attrs_list, n_samples - n_uniform)


def draw_samples(key, flow_list, attrs_list, n_samples, sample_batch_size, fraction_sampled_spatially_uniformly=0.0,
                 fname_mask=None, theta_reference=None, theta_knn=64):
    """The points the gradients are taken at: (eta, θ), θ None for flows without it.

    `fraction_sampled_spatially_uniformly` of them have uniform positions in the volume
    (`sample_uniformly_within_mask`), the rest are drawn from the flows. θ as in
    `sample_and_calculate_log_prob_derivatives`.
    """
    has_theta = bool(flows_theta_names(flow_list))
    n_uniform_samples = n_uniform_rows(n_samples, fraction_sampled_spatially_uniformly)
    n_flow_samples = n_samples - n_uniform_samples
    eta, theta = [], []
    if n_uniform_samples > 0:
        sampler = None
        if has_theta:
            if theta_reference is None:
                raise ValueError("Uniform positions for flows with θ need theta_reference, the training stars' (x, θ).")
            sampler = knn_theta_sampler(*theta_reference, k=theta_knn)
        key, uniform_key = jax.random.split(key)
        e, t = sample_uniformly_within_mask(uniform_key, flow_list, attrs_list, fname_mask, n_uniform_samples,
                                            sample_batch_size, theta_sampler=sampler, return_theta=True)
        eta.append(e)
        theta.append(t)
    if n_flow_samples > 0:
        e, t = sample_from_different_flows(key, flow_list, attrs_list, n_flow_samples, sample_batch_size,
                                           return_theta=True)
        eta.append(e)
        theta.append(t)
    eta = np.concatenate(eta, axis=0)
    return eta, (np.concatenate(theta, axis=0) if has_theta else None)


if __name__ == "__main__":
    from argparse import ArgumentParser, ArgumentDefaultsHelpFormatter

    parser = ArgumentParser(
        description="Deep Potential: Fit potential from phase-space samples.",
        add_help=True,
        formatter_class=ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", "-i", type=str,
                        required=False, help="Input data.")
    parser.add_argument(
        "--flow-dir-pattern",
        nargs="+",  # allows multiple arguments or one pattern
        default=None,
        help="Filename pattern to load the flows from",
    )
    parser.add_argument(
        "--df-samples-fname",
        type=str,
        default=None,
        help="Filename in which to store the combined samples of all of the flow",
    )
    parser.add_argument(
        "--df-grads-fname-pattern",
        nargs="+",  # allows multiple arguments or one pattern
        type=str,
        default=None,
        help="Filename in which to store the individual gradients of one of the flow",
    )
    parser.add_argument(
        "--df-grads-final-fname",
        type=str,
        default=None,
        help="Filename in which to store the combined gradients of all of the flows",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed.",
    )
    parser.add_argument(
        "--params",
        type=str,
        help="JSON with kwargs.",
        default="options.json"
    )
    parser.add_argument(
        "--ignore-nobs",
        action="store_true",
        help="Assume lnn=0 when calculating gradients and log probabilities.",
    )
    parser.add_argument(
        "--fraction-sampled-spatially-uniformly",
        type=float,
        default=0.0,
        help="Fraction of samples to be drawn spatially uniformly within the mask, instead of from the flow. Can help in phase space volumes with low density so they get more emphasis when training the gravitational potential."
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=None,
        help="Number of rows of the draw, in place of flow_sampling.n_samples of the params file (the projection "
             "figures' own draw is smaller than the master sample).",
    )
    parser.add_argument(
        "--fname-mask",
        type=str,
        default=None,
        help="Filename of the mask to sample uniformly within. Only used if fraction_sampled_spatially_uniformly > 0."
    )
    args = parser.parse_args()

    def expand_inputs(inputs):
        files = []
        for inp in inputs:
            # Case 1: pattern with explicit numeric wildcard
            if "*" in inp:
                files += glob.glob(inp)
            # Case 2: single filename
            else:
                files.append(inp)
        return sorted(set(files))

    n_flows = 1
    if args.flow_dir_pattern is not None:
        n_flows = len(expand_inputs(args.flow_dir_pattern))
    elif args.df_grads_fname_pattern is not None:
        n_flows = len(expand_inputs(args.df_grads_fname_pattern))

    # θ the flows are conditioned on, from their metadata ([] for none). The training
    # stars' θ give the θ at spatially uniform positions.
    theta_names = flow_dirs_theta_names(expand_inputs(args.flow_dir_pattern)) if args.flow_dir_pattern else []

    # 1. Load in the data and attributes
    if args.input is not None:
        data_in, attrs = utils.load_training_data(args.input, theta_names=theta_names or None)
        attrs_list = [attrs for _ in range(n_flows)]
        theta_reference = (data_in["eta"][:, :3], data_in["theta"]) if theta_names else None

    # 2. Sample from flows. Save the combined sample
    if args.df_samples_fname is not None:
        df_samples_fname = Path(args.df_samples_fname)
        if not df_samples_fname.exists():
            # Load in the flows
            if args.flow_dir_pattern is None:
                raise ValueError("If df_samples_fname is specified, flow_dir_pattern must also be specified.")
            print(f'Loading in flows from {args.flow_dir_pattern}')
            flow_fnames = expand_inputs(args.flow_dir_pattern)
            flow_list = [fit_all.load_flow(fname) for fname in flow_fnames]

            key = jax.random.key(args.seed)
            params = utils.load_params(args.params)

            n_samples = args.n_samples or params['flow_sampling']['n_samples']
            batch_size = params['flow_sampling']['sample_batch_size']
            print('Extracting samples from flows')
            eta, theta = draw_samples(key, flow_list, attrs_list, n_samples, batch_size,
                                      args.fraction_sampled_spatially_uniformly, args.fname_mask,
                                      theta_reference, params['flow_sampling'].get('theta_knn', 64))

            # Save the samples. n_uniform and member_counts say which rows each flow drew (the rows have no
            # per-row flag): n_uniform uniform-position rows first, then the flows' blocks in file order.
            print(f'Saving samples to {df_samples_fname}')
            n_uniform, member_counts = sample_blocks(attrs_list, n_samples, args.fraction_sampled_spatially_uniformly)
            fit_all.save_df_data({'eta': eta} if theta is None else {'eta': eta, 'theta': theta}, df_samples_fname,
                                 theta_names=theta_names,
                                 attrs={'spatial_cut_applied': bool(args.fraction_sampled_spatially_uniformly > 0
                                     or any(a['has_spatial_cut'] for a in attrs_list)),
                                        'n_uniform': n_uniform, 'member_counts': member_counts})

    # 3. Calculate gradients from flows. Save the individual gradients
    if args.df_grads_fname_pattern is not None and args.flow_dir_pattern is not None and args.df_samples_fname is not None:
        # If flow_list does not exist, create it
        if 'flow_list' not in locals():
            print(f'Loading in flows from {args.flow_dir_pattern}')
            flow_fnames = expand_inputs(args.flow_dir_pattern)
            flow_list = [fit_all.load_flow(fname) for fname in flow_fnames]

        df_grads_fname_list = expand_inputs(args.df_grads_fname_pattern)
        if len(df_grads_fname_list) != n_flows:
            raise ValueError("Number of files matching df_grads_fname_pattern must be equal to number of flows.")

        for i in range(n_flows):
            df_grads_fname = Path(df_grads_fname_list[i])
            if not df_grads_fname.exists():
                # Load in the samples
                if 'eta' not in locals():
                    print(f'Loading in samples from {args.df_samples_fname}')
                    df_sample = utils.load_flow_samples(args.df_samples_fname, theta_names=theta_names)
                    eta = df_sample['eta']
                    theta = df_sample.get('theta')

                print(f'Calculating gradients for flow {i+1}/{n_flows}')
                params = utils.load_params(args.params)
                grad_batch_size = params['flow_sampling']['grad_batch_size']
                # One flow at a time, named apart from the combination's lists below: those
                # must be read back from every file, or the combination is the last flow alone.
                one = calculate_log_prob_and_derivatives(eta, [flow_list[i]], [attrs_list[i]], args.ignore_nobs,
                                                         grad_batch_size, theta=theta)

                print(f'Saving derivatives to {df_grads_fname}')
                out = {'eta': eta, 'lnf': one[0][0], 'dlnf_deta': one[1][0], 'lnp': one[2][0], 'dlnp_deta': one[3][0]}
                if theta is not None:
                    out['theta'] = theta
                with h5py.File(args.df_samples_fname) as sample_file:
                    cut = sample_file.attrs.get('spatial_cut_applied')
                fit_all.save_df_data(out, df_grads_fname, theta_names=theta_names,
                    attrs={} if cut is None else {'spatial_cut_applied': bool(cut)})

    # 4. Combine gradients from flows. Save the combined gradients
    if args.df_grads_final_fname is not None:
        df_grads_final_fname = Path(args.df_grads_final_fname)
        if not df_grads_final_fname.exists():
            if args.df_grads_fname_pattern is None:
                raise ValueError("If df_grads_final_fname is specified, df_grads_fname_pattern must also be specified.")
            print(f'Loading in individual gradients from {args.df_grads_fname_pattern}')
            df_grads_fname_list = expand_inputs(args.df_grads_fname_pattern)
            if not df_grads_fname_list or len(df_grads_fname_list) != n_flows:
                raise ValueError("Number of files matching df_grads_fname_pattern must equal the number of flows.")

            out, theta_names, cut_attrs = combine_gradient_files(df_grads_fname_list)
            print(f'Saving combined gradients to {df_grads_final_fname}')
            fit_all.save_df_data(out, df_grads_final_fname, theta_names=theta_names, attrs=cut_attrs)
