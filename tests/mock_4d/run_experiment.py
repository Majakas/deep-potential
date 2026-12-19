"""End-to-end denoising experiment on the 4D mock.

generate -> warm start (train on noisy data) -> stochastic-EM denoising -> evaluate -> plot.

Usage:
    python run_experiment.py [--smoke] [--outdir outputs/run]
"""
import os
import sys
import json
import time
import argparse

import numpy as np
import jax
import jax.numpy as jnp

# Sibling experiment modules (mock_data, em_denoising, ...) live next to this file.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mock_data as md
import em_denoising as em
from model_4d import ConditionalPhaseSpaceFlow4D
import plotting


def build_model(cfg, data_mean, data_std, model_dir, seed=0):
    return ConditionalPhaseSpaceFlow4D(
        key=jax.random.key(seed),
        data_mean=jnp.asarray(data_mean), data_std=jnp.asarray(data_std),
        spatial_vf_params=cfg['df']['spatial_flow_opts']['vector_field_opts'],
        conditional_vf_params=cfg['df']['conditional_velocity_flow_opts']['vector_field_opts'],
        model_dir=model_dir,
    )


def mean_log_prob(model, eta, sub_batch):
    return float(jnp.mean(em.batched_log_prob(model, eta, sub_batch)))


def fit_data_model(cfg, eta, model_dir, save_prefix, epochs, key, val_frac, seed=1):
    """Train a converged FM (same architecture) directly on `eta`. Used for the converged
    noisy baseline (eta = noisy data) and the clean oracle (eta = noise-free data)."""
    eta = np.asarray(eta)
    mean, std = eta.mean(axis=0), eta.std(axis=0)
    model = build_model(cfg, mean, std, model_dir, seed=seed)
    tr, va = em.split_weighted({'eta': eta, 'weights': np.ones(eta.shape[0])}, val_frac, seed=seed)
    model, _ = em.train_flows(model, tr, va, mean, std, cfg, key, epochs_override=epochs)
    model = jax.block_until_ready(model)
    model.save(save_prefix=save_prefix)
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true', help='Fast reduced run for verification.')
    parser.add_argument('--outdir', default=None)
    args = parser.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, 'config.json')) as f:
        cfg = json.load(f)

    if args.smoke:
        cfg['data'] = cfg['smoke']['data']
        cfg['em'] = cfg['smoke']['em']
        # Small, equal per-flow epoch counts for a fast smoke run.
        for fl in ('spatial_flow_opts', 'conditional_velocity_flow_opts'):
            cfg['df'][fl]['n_epochs'] = cfg['smoke']['em_epochs']
        warmup_epochs = cfg['smoke']['warmup_epochs']
        cfg['clean_n_epochs'] = cfg['smoke']['warmup_epochs']   # keep smoke baselines fast
        cfg['noisy_n_epochs'] = cfg['smoke']['warmup_epochs']
        outdir = args.outdir or os.path.join(here, 'outputs', 'smoke')
    else:
        warmup_epochs = cfg.get('warmup_n_epochs', 80)
        outdir = args.outdir or os.path.join(here, 'outputs', 'full')

    os.makedirs(outdir, exist_ok=True)
    sub_batch = cfg['em']['sub_batch']
    val_frac = cfg['data']['val_frac']
    t0 = time.time()

    # --- 1. Generate data ---
    N = cfg['data']['N']
    n_train = int(N * cfg['data']['train_frac'])
    n_test = N - n_train
    truth_train = md.generate_truth(jax.random.key(cfg['data']['seed_train']), n_train)
    obs_train = md.observe(jax.random.key(cfg['data']['seed_train'] + 100), truth_train)
    truth_test = md.generate_truth(jax.random.key(cfg['data']['seed_test']), n_test)
    test_eta = np.asarray(truth_test['eta'])
    print(f"Generated {n_train} train / {n_test} test stars.")

    # Fixed normalization from the noisy (warm-start) data; the model's affine denormalizer
    # is baked in at construction so norm stats must stay constant across EM iterations.
    physical = np.asarray(obs_train['varpi_obs'] > 0)
    eta_noisy = np.asarray(obs_train['eta_noisy'])[physical]
    norm_mean = eta_noisy.mean(axis=0)
    norm_std = eta_noisy.std(axis=0)

    # Timing accumulators (wall-clock, GPU-synced at each phase boundary).
    timing = {'warm_start': 0.0, 'e_step': 0.0, 'm_step': 0.0, 'eval': 0.0, 'per_iter': []}

    # --- 2. Warm start on noisy data ---
    model = build_model(cfg, norm_mean, norm_std, os.path.join(outdir, 'model'))
    warm_data = {'eta': eta_noisy, 'weights': np.ones(eta_noisy.shape[0])}
    warm_train, warm_val = em.split_weighted(warm_data, val_frac, seed=0)
    key = jax.random.key(7)
    key, sk = jax.random.split(key)
    print("--- Warm start ---")
    tw = time.time()
    model, _ = em.train_flows(model, warm_train, warm_val, norm_mean, norm_std, cfg, sk,
                              epochs_override=warmup_epochs)
    model = jax.block_until_ready(model)
    timing['warm_start'] = time.time() - tw
    print(f"[time] warm start (EM seed): {timing['warm_start']:.1f}s")
    truth_test_ll = float(jnp.mean(md.truth_log_prob(jnp.asarray(test_eta))))

    # --- 2b. Converged comparison models (symmetric): a noisy baseline trained to
    # convergence on the noisy data, and a clean "oracle" trained on noise-free data.
    # Both use the same architecture; they differ only in their training data. The noisy
    # baseline is the proper "ignore the errors" FM; the oracle shows the irreducible FM bias.
    noisy_epochs = cfg.get('noisy_n_epochs', cfg.get('clean_n_epochs', warmup_epochs))
    clean_epochs = cfg.get('clean_n_epochs', warmup_epochs)
    print(f"--- Converged noisy baseline FM ({noisy_epochs} epochs) ---")
    key, nk = jax.random.split(key)
    noisy_model = fit_data_model(cfg, eta_noisy, os.path.join(outdir, 'noisy_model'),
                                 'flow_noisy', noisy_epochs, nk, val_frac, seed=3)
    noisy_test_ll = mean_log_prob(noisy_model, test_eta, sub_batch)
    print(f"--- Clean (oracle) FM on noise-free data ({clean_epochs} epochs) ---")
    key, ck = jax.random.split(key)
    clean_model = fit_data_model(cfg, np.asarray(truth_train['eta']), os.path.join(outdir, 'clean_model'),
                                 'flow_clean', clean_epochs, ck, val_frac, seed=1)
    clean_test_ll = mean_log_prob(clean_model, test_eta, sub_batch)
    print(f"Noisy baseline / clean-FM / truth test LL = {noisy_test_ll:.4f} / {clean_test_ll:.4f} / {truth_test_ll:.4f}")

    # --- 3. EM loop ---
    hist = {'L_k': [], 'val_loss': [], 'test_ll': [],
            'ess_mean': [], 'ess_median': [], 'ess_p10': [], 'ess_initial_median': []}
    last_estep = None
    L_prev = None
    best_val, since_best = np.inf, 0
    patience = cfg['em'].get('convergence_patience', 3)
    for k in range(cfg['em']['max_em_iterations']):
        print(f"\n=== EM iteration {k} ===")
        key, k_e, k_m = jax.random.split(key, 3)

        te = time.time()
        estep = em.e_step(model, obs_train, cfg, k_e, sub_batch)   # returns numpy -> GPU-synced
        dt_e = time.time() - te
        timing['e_step'] += dt_e
        last_estep = estep

        ess = estep['ess_final']
        hist['L_k'].append(estep['L_k'])
        hist['ess_mean'].append(float(np.mean(ess)))
        hist['ess_median'].append(float(np.median(ess)))
        hist['ess_p10'].append(float(np.percentile(ess, 10)))
        hist['ess_initial_median'].append(float(np.median(estep['ess_initial'])))
        print(f"L_k = {estep['L_k']:.4f} | ESS median {np.median(ess):.1f} "
              f"(initial {np.median(estep['ess_initial']):.1f}) | N_total {estep['train_full']['eta'].shape[0]}"
              f" | degenerate stars {estep['n_degenerate']}")

        train, val = em.split_weighted(estep['train_full'], val_frac, seed=k)
        tm = time.time()
        model, lh = em.m_step(model, train, val, k, norm_mean, norm_std, cfg, k_m)
        model = jax.block_until_ready(model)
        dt_m = time.time() - tm
        timing['m_step'] += dt_m

        tv = time.time()
        val_loss = lh['val_vel'][-1] if lh.get('val_vel') else lh['val_pos'][-1]
        test_ll = mean_log_prob(model, test_eta, sub_batch)
        timing['eval'] += time.time() - tv
        hist['val_loss'].append(float(val_loss))
        hist['test_ll'].append(test_ll)
        timing['per_iter'].append({'e_step': dt_e, 'm_step': dt_m})
        print(f"val_loss = {val_loss:.4f} | test LL = {test_ll:.4f} "
              f"| [time] E {dt_e:.1f}s  M {dt_m:.1f}s")

        # Convergence: stop when the EM objective L_k plateaus, or the validation
        # flow-matching loss stops improving for `patience` iterations.
        if L_prev is not None and abs(estep['L_k'] - L_prev) / (abs(estep['L_k']) + 1e-12) < cfg['em']['convergence_epsilon']:
            print("Converged: marginal log-likelihood plateaued.")
            break
        L_prev = estep['L_k']

        since_best = 0 if val_loss < best_val - 1e-4 else since_best + 1
        best_val = min(best_val, val_loss)
        if since_best >= patience:
            print(f"Converged: validation loss has not improved for {patience} iterations.")
            break

    # --- 4. Save metrics + model ---
    model.save(save_prefix='flow_final')
    timing['total'] = time.time() - t0
    metrics = {
        'history': hist,
        'noisy_test_ll': noisy_test_ll,
        'truth_test_ll': truth_test_ll,
        'clean_test_ll': clean_test_ll,
        'final_test_ll': hist['test_ll'][-1] if hist['test_ll'] else noisy_test_ll,
        'wallclock_sec': timing['total'],
        'timing': timing,
        'smoke': args.smoke,
    }
    with open(os.path.join(outdir, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)

    gap = truth_test_ll - noisy_test_ll
    closed = (metrics['final_test_ll'] - noisy_test_ll) / gap if abs(gap) > 1e-9 else float('nan')
    print(f"\nGap closed: {closed:.1%} of noisy->truth LL gap "
          f"(noisy {noisy_test_ll:.3f} -> final {metrics['final_test_ll']:.3f} / truth {truth_test_ll:.3f})")

    n_it = len(timing['per_iter'])
    print("--- Timing breakdown ---")
    print(f"  warm start : {timing['warm_start']:6.1f}s")
    print(f"  E-step     : {timing['e_step']:6.1f}s total  ({timing['e_step']/max(n_it,1):.1f}s/iter)")
    print(f"  M-step     : {timing['m_step']:6.1f}s total  ({timing['m_step']/max(n_it,1):.1f}s/iter)")
    print(f"  eval (LL)  : {timing['eval']:6.1f}s total")
    print(f"  E:M ratio  : {timing['e_step']/max(timing['m_step'],1e-9):.2f}")
    print(f"  total      : {timing['total']:6.1f}s over {n_it} EM iterations")

    # --- 5. Plots ---
    print("--- Plotting ---")
    plotting.make_all_plots(
        outdir=outdir, cfg=cfg,
        truth_test=truth_test, test_eta=test_eta,
        warm_model=noisy_model, denoised_model=model, clean_model=clean_model,
        obs_train=obs_train, estep=last_estep,
        hist=hist, noisy_test_ll=noisy_test_ll, truth_test_ll=truth_test_ll,
        clean_test_ll=clean_test_ll, noisy_data_eta=eta_noisy,
        sub_batch=sub_batch,
    )
    print(f"Done in {time.time() - t0:.1f}s. Outputs in {outdir}")


if __name__ == '__main__':
    main()
