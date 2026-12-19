"""Stochastic-EM denoising of the distribution function.

Gaia reports a per-star astrometric error, so a flow fitted to the catalogue fits the
*blurred* DF: the truth convolved with a star-dependent kernel. A blurred DF gives a
biased potential. This package removes the blur by alternating

    E-step  impute each star's true phase-space position by importance sampling
            (`estep.impute`, proposal in `proposal`),
    M-step  refit the flow on the weighted imputations (`mstep.fit`).

The iteration is ill-posed: the observed-data likelihood keeps rising while the
deconvolved DF over-sharpens, so *when to stop is the whole problem*. This package
therefore does not stop on a criterion. It runs past the optimum, checkpoints every E and
M step, and leaves the choice of iteration to `metrics` and `select`, which can be re-run
over a finished run's history without a GPU.

    from deeppot.denoising import driver
    driver.run_em(config, run_dir)
"""
