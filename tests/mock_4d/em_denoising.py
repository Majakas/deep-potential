"""Stochastic-EM denoising for the 4D mock flow.

E-step: importance-sample each star's 2D error distribution in (varpi, v_r), transform to
Cartesian, weight by p_theta(z) * |J|, with adaptive top-up for low-ESS stars.

M-step: retrain the spatial and conditional-velocity flows with the weighted imputed
samples, reusing the shared `train_flow_matching_model` loop.
"""
import copy

import numpy as np
import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp
import equinox as eqx

from deeppot.flow_matching_conditional import train_flow_matching_model
from deeppot.fit_all import get_optimizer_and_schedule

import mock_data as md


# ----------------------------------------------------------------------------------------
# Batched log_prob (the only expensive model call; confined to the E-step)
# ----------------------------------------------------------------------------------------
@eqx.filter_jit
def _logp_chunk(model, z):
    return jax.vmap(model.log_prob)(z)


def batched_log_prob(model, eta, sub_batch=4096):
    """log p_theta(eta) for eta of shape (B, 4), evaluated in sub-batches."""
    eta = jnp.asarray(eta)
    out = []
    for i in range(0, eta.shape[0], sub_batch):
        out.append(_logp_chunk(model, eta[i:i + sub_batch]))
    return jnp.concatenate(out, axis=0)


# ----------------------------------------------------------------------------------------
# Proposal + importance weights
# ----------------------------------------------------------------------------------------
def _propose_and_weight(model, obs, M, key, sub_batch):
    """Draw M error-distribution samples per star, return (z (N,M,4), log_w (N,M))."""
    N = obs['varpi_obs'].shape[0]
    k_varpi, k_vr = jax.random.split(key)

    varpi = obs['varpi_obs'][:, None] + obs['sigma_varpi'][:, None] * jax.random.normal(k_varpi, (N, M))
    v_r = obs['v_r_obs'][:, None] + obs['sigma_vr'][:, None] * jax.random.normal(k_vr, (N, M))
    phi = jnp.broadcast_to(obs['phi'][:, None], (N, M))
    v_t = jnp.broadcast_to(obs['v_t'][:, None], (N, M))

    z = md.obs_to_cartesian(varpi, phi, v_r, v_t)            # (N, M, 4)
    log_J = md.log_jacobian(varpi)                           # (N, M), -inf if varpi<=0

    log_p = batched_log_prob(model, z.reshape(N * M, 4), sub_batch).reshape(N, M)
    log_w = log_p + log_J
    return z, log_w


def _ess_from_logw(log_w):
    """Effective sample size per star from (possibly unnormalized) log weights (N, M).

    A star whose samples are all unphysical (log_norm = -inf) gets ESS = 0, not nan.
    """
    log_norm = logsumexp(log_w, axis=1)                      # (N,)
    w_tilde = jnp.exp(log_w - log_norm[:, None])             # nan in fully-degenerate rows
    ess = 1.0 / jnp.sum(w_tilde ** 2, axis=1)
    return jnp.where(jnp.isfinite(log_norm), ess, 0.0)


def e_step(model, obs, cfg, key, sub_batch=4096):
    """Run the E-step with adaptive top-up.

    Returns a dict with the weighted training samples and diagnostics.
    """
    M_0 = cfg['em']['M_0']
    M_extra = cfg['em']['M_extra']
    ess_min = cfg['em']['ess_min']
    max_rounds = cfg['em']['max_top_up_rounds']
    N = obs['varpi_obs'].shape[0]

    key, k0 = jax.random.split(key)
    z_all, logw_all = _propose_and_weight(model, obs, M_0, k0, sub_batch)
    drawn = jnp.full((N,), M_0)
    ess_initial = _ess_from_logw(logw_all)

    for _ in range(max_rounds):
        ess = _ess_from_logw(logw_all)
        needy = ess < ess_min
        if not bool(jnp.any(needy)):
            break
        idx = jnp.where(needy)[0]
        obs_needy = {k: v[idx] for k, v in obs.items()}
        key, kr = jax.random.split(key)
        z_n, logw_n = _propose_and_weight(model, obs_needy, M_extra, kr, sub_batch)

        # Scatter the needy draws back into full-width arrays (non-needy -> invalid weight).
        z_ex = jnp.zeros((N, M_extra, 4)).at[idx].set(z_n)
        logw_ex = jnp.full((N, M_extra), -jnp.inf).at[idx].set(logw_n)
        z_all = jnp.concatenate([z_all, z_ex], axis=1)
        logw_all = jnp.concatenate([logw_all, logw_ex], axis=1)
        drawn = drawn + needy * M_extra

    # Marginal log-likelihood estimate (the EM objective), averaged over stars with at
    # least one physical sample so a freak all-unphysical star cannot make L_k = -inf:
    #   L = mean_i [ logsumexp_m(log_w) - log(M_i) ]
    per_star_L = logsumexp(logw_all, axis=1) - jnp.log(drawn)
    finite = jnp.isfinite(per_star_L)
    n_degenerate = int(jnp.sum(~finite))
    L_k = float(jnp.sum(jnp.where(finite, per_star_L, 0.0)) / jnp.maximum(jnp.sum(finite), 1))
    ess_final = _ess_from_logw(logw_all)

    # Normalized weights: sum over a star's samples = 1, then rescaled to 1/N_stars total.
    log_norm = logsumexp(logw_all, axis=1, keepdims=True)
    w_tilde = jnp.exp(logw_all - log_norm) / N               # (N, M_cap)

    eta_flat = np.asarray(z_all.reshape(-1, 4))
    w_flat = np.asarray(w_tilde.reshape(-1))
    keep = w_flat > 0
    train_full = {'eta': eta_flat[keep], 'weights': w_flat[keep]}

    return {
        'train_full': train_full,
        'L_k': L_k,
        'n_degenerate': n_degenerate,
        'ess_initial': np.asarray(ess_initial),
        'ess_final': np.asarray(ess_final),
        'drawn': np.asarray(drawn),
    }


# ----------------------------------------------------------------------------------------
# M-step
# ----------------------------------------------------------------------------------------
def split_weighted(data, val_frac, seed):
    """Shuffle and split a weighted {'eta','weights'} dict into train/val."""
    n = data['eta'].shape[0]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    eta, w = data['eta'][perm], data['weights'][perm]
    n_val = int(n * val_frac)
    train = {'eta': eta[n_val:], 'weights': w[n_val:]}
    val = {'eta': eta[:n_val], 'weights': w[:n_val]}
    return train, val


def train_flows(model, train_data, val_data, norm_mean, norm_std, cfg, key,
                epochs_mult=1.0, lr_scale=1.0, epochs_override=None):
    """Train the spatial then conditional-velocity flow on weighted data, warm-starting `model`.

    Each flow trains for its own ``n_epochs`` (from the config), scaled by ``epochs_mult`` --
    so the spatial flow, which has the harder job (the sharp overdensity ring), can be given
    more epochs than the velocity flow. ``epochs_override`` forces a fixed count for both
    (used by the warm start). A fresh optimizer/schedule (cosine annealing, num_cycles=1) is
    built per call, so each EM iteration restarts the LR schedule while continuing from the
    current model weights.
    """
    loss_history = None
    for i, which in enumerate(['spatial', 'conditional_velocity']):
        opts = cfg['df']['spatial_flow_opts'] if i == 0 else cfg['df']['conditional_velocity_flow_opts']
        lr_opts = copy.deepcopy(opts['lr_opts'])
        lr_opts['init'] = lr_opts['init'] * lr_scale

        epochs = epochs_override if epochs_override is not None else max(1, int(round(opts['n_epochs'] * epochs_mult)))
        n_train = train_data['eta'].shape[0]
        batch_size = min(opts['batch_size'], n_train)   # ensure >= 1 full batch per epoch
        steps_per_epoch = max(1, n_train // batch_size)

        optimizer, schedule = get_optimizer_and_schedule(
            options_lr=lr_opts, steps_per_epoch=steps_per_epoch, epochs=epochs,
        )

        key, subkey = jax.random.split(key)
        model, loss_history = train_flow_matching_model(
            key=subkey, model=model, which_flow=which,
            optimizer=optimizer, schedule=schedule,
            schedule_type=lr_opts['type'], lr_final=lr_opts.get('final', None),
            train_data=train_data, val_data=val_data,
            norm_mean=norm_mean, norm_std=norm_std,
            epochs=epochs, batch_size=batch_size,
            loss_params=opts['loss_opts'], loss_history=loss_history,
        )
        jax.clear_caches()
    return model, loss_history


def m_step(model, train_data, val_data, k, norm_mean, norm_std, cfg, key):
    """One EM M-step: per-flow epochs, decayed peak LR, and 2x epochs on the first iteration."""
    lr_scale = cfg['em']['lr_decay_per_iteration'] ** k
    epochs_mult = cfg['em']['steps_first_iteration_multiplier'] if k == 0 else 1.0
    return train_flows(model, train_data, val_data, norm_mean, norm_std, cfg, key,
                       epochs_mult=epochs_mult, lr_scale=lr_scale)
