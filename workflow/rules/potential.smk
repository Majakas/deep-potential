"""Potential training -- Phi(x), n(x) and Omega from the combined DF gradients.

`--potential-ignore-nobs` is what makes this the *conditional* method: the observed
counts are ignored and the learned selection-function correction becomes a proxy for
the true tracer density, n(x) proportional to 1/selfn(x).
"""


rule train_potential:
    """Train one neural-network potential from the ensemble gradients."""
    input:
        data=get_source_input_data,
        grads=get_gradients_for_potential,
        params=get_source_params_phi,
    output:
        directory("outputs/{source}/models/Phi{suffix}_n{n_flows}/Phi_{pot_seed}"),
    log:
        out="outputs/{source}/logs/train_potential{suffix}_n{n_flows}_{pot_seed}.out",
        err="outputs/{source}/logs/train_potential{suffix}_n{n_flows}_{pot_seed}.err",
    params:
        mask_arg=(f"--potential-mask {POTENTIAL_MASK_FILE}" if POTENTIAL_MASK_FILE else "")
                 + (f" --potential-core-mask {POTENTIAL_CORE_MASK_FILE}" if POTENTIAL_CORE_MASK_FILE else ""),
    threads: THREADS
    resources:
        mem_mb=MEM_MB,
        runtime=RUNTIME,
        slurm_jobname=lambda w: f"Phi_{w.source}_{w.pot_seed}",
    shell:
        """
        python -m deeppot.fit_all \
            --input {input.data} \
            --df-grads-fname {input.grads} \
            --potential-training \
            --potential-ignore-nobs \
            {params.mask_arg} \
            --potential-dir {output} \
            --params {input.params} \
            --seed {wildcards.pot_seed} \
            > {log.out} 2> {log.err}
        """


rule train_analytic_potential:
    """Fit a parametric (Miyamoto-Nagai disk + NFW halo) potential to the same gradients.

    Useful as a physically interpretable reference for the free-form network. No
    mask argument: the parametric form is global by construction.
    """
    input:
        data=get_source_input_data,
        grads=get_gradients_for_potential,
        params=get_source_params_phi_analytic,
    output:
        directory("outputs/{source}/models/Phi_analytic{suffix}_n{n_flows}/Phi_{pot_seed}"),
    log:
        out="outputs/{source}/logs/train_analytic_potential{suffix}_n{n_flows}_{pot_seed}.out",
        err="outputs/{source}/logs/train_analytic_potential{suffix}_n{n_flows}_{pot_seed}.err",
    threads: THREADS
    resources:
        mem_mb=MEM_MB,
        runtime=RUNTIME,
        slurm_jobname=lambda w: f"PhiA_{w.source}_{w.pot_seed}",
    shell:
        """
        python -m deeppot.fit_all \
            --input {input.data} \
            --df-grads-fname {input.grads} \
            --potential-training \
            --potential-dir {output} \
            --params {input.params} \
            --seed {wildcards.pot_seed} \
            > {log.out} 2> {log.err}
        """


rule train_n_only:
    """Fit ln n alone, with the force given at each sample (`force_file`) in place of Phi.

    On a mock with the true force and frame (Omega fixed in `options_n_only.json`), the
    residual left is the part of the DF gradients' error that no n(x) removes. The model's
    Phi stays at its initialisation and means nothing; read ln n and the residual only.
    """
    input:
        data=get_source_input_data,
        grads=get_gradients_for_potential,
        params=PARAMS_N_ONLY_FILE,
        force=FORCE_FILE or [],
    output:
        directory("outputs/{source}/models/n_only{suffix}_n{n_flows}/n_{pot_seed}"),
    log:
        out="outputs/{source}/logs/train_n_only{suffix}_n{n_flows}_{pot_seed}.out",
        err="outputs/{source}/logs/train_n_only{suffix}_n{n_flows}_{pot_seed}.err",
    wildcard_constraints:
        source=FULL_PIPELINE_PATTERN,
    threads: THREADS
    resources:
        mem_mb=MEM_MB,
        runtime=RUNTIME,
        slurm_jobname=lambda w: f"n_{w.source}_{w.pot_seed}",
    shell:
        """
        python -m deeppot.fit_all \
            --input {input.data} \
            --df-grads-fname {input.grads} \
            --potential-training \
            --potential-ignore-nobs \
            --potential-force {input.force} \
            --potential-dir {output} \
            --params {input.params} \
            --seed {wildcards.pot_seed} \
            > {log.out} 2> {log.err}
        """
