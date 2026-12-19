"""Sampling the flow ensemble and evaluating DF gradients.

Three steps, deliberately separate so the expensive middle one parallelises:

    sample_from_flows     one job -- draw a single shared sample set from all flows
    sample_for_plots      (off the gradient path) the draw the projection figures compare the data with
    calculate_gradients   N jobs  -- each flow's gradients on that shared set
    combine_gradients     one CPU job -- robust combination across flows

The sample set is shared on purpose: every flow must be evaluated at the *same*
phase-space points for the per-point combination across the ensemble to mean
anything. With `samples_file` in the config, every source uses that one fixed set
instead, and `sample_from_flows` does not run. A mixture of populations (`populations`)
runs none of the four: `stack_populations` and `stack_population_draws` stack the
populations' own files.
"""


rule sample_from_flows:
    """Draw the master sample set from the whole flow ensemble."""
    input:
        flows=lambda w: expand(
            f"outputs/{w.source}/models/df/flow{SUFFIX}_{{seed}}",
            seed=get_flow_seeds_for_source(w.source),
        ),
        params=get_source_params_flow_sampling,
        data=get_source_input_data,
    output:
        "outputs/{source}/data/df_samples{suffix}_n{n_flows}.h5",
    log:
        out="outputs/{source}/logs/sample_flow{suffix}_n{n_flows}.out",
        err="outputs/{source}/logs/sample_flow{suffix}_n{n_flows}.err",
    params:
        mask_arg=f"--fname-mask {MASK_FILE}" if MASK_FILE else "",
        fraction_uniform=FRACTION_UNIFORM,
    wildcard_constraints:
        source=FLOW_SOURCE_PATTERN,
    threads: THREADS
    resources:
        mem_mb=MEM_MB,
        runtime=RUNTIME,
        slurm_jobname=lambda w: f"sample_{w.source}",
    shell:
        """
        python -m deeppot.flow_sampling \
            --input {input.data} \
            --flow-dir-pattern {input.flows} \
            --fraction-sampled-spatially-uniformly {params.fraction_uniform} \
            {params.mask_arg} \
            --df-samples-fname {output} \
            --params {input.params} \
            > {log.out} 2> {log.err}
        """


rule sample_for_plots:
    """Draw the flow ensemble's sample for the projection figures: each flow draws its share of
    `plots.projections.n_samples` (the training counts' proportion, uniform fraction 0), so the rows are
    proportional to the DF. The file carries `member_counts` (rows per flow, in file order) and `n_uniform`
    (0); only the df stage's `projections_*` suites read it. Not the master sample, whose uniform-position
    rows have no mark, and not input to any gradient."""
    input:
        flows=lambda w: expand(
            f"outputs/{w.source}/models/df/flow{SUFFIX}_{{seed}}",
            seed=get_flow_seeds_for_source(w.source),
        ),
        params=get_source_params_flow_sampling,
        data=get_source_input_data,
    output:
        "outputs/{source}/data/df_plot_samples{suffix}_n{n_flows}.h5",
    log:
        out="outputs/{source}/logs/sample_for_plots{suffix}_n{n_flows}.out",
        err="outputs/{source}/logs/sample_for_plots{suffix}_n{n_flows}.err",
    params:
        n_samples=PLOT_N_SAMPLES,
        seed=PLOT_SAMPLE_SEED,
    wildcard_constraints:
        source=FLOW_SOURCE_PATTERN,
    threads: THREADS
    resources:
        mem_mb=MEM_MB,
        runtime=RUNTIME,
        slurm_jobname=lambda w: f"plotdraw_{w.source}",
    shell:
        """
        python -m deeppot.flow_sampling \
            --input {input.data} \
            --flow-dir-pattern {input.flows} \
            --fraction-sampled-spatially-uniformly 0 \
            --n-samples {params.n_samples} \
            --seed {params.seed} \
            --df-samples-fname {output} \
            --params {input.params} \
            > {log.out} 2> {log.err}
        """


rule calculate_gradients:
    """Evaluate one flow's log-prob and gradients on the shared sample set."""
    input:
        samples=lambda w: get_samples_for_source(w.source),
        flow="outputs/{source}/models/df/flow{suffix}_{seed}",
        params=get_source_params_flow_sampling,
        data=get_source_input_data,
    output:
        "outputs/{source}/data/df_gradients_individual{suffix}/df_gradients{seed}.h5",
    log:
        out="outputs/{source}/logs/gradient_flow{suffix}_{seed}.out",
        err="outputs/{source}/logs/gradient_flow{suffix}_{seed}.err",
    wildcard_constraints:
        source=FLOW_SOURCE_PATTERN,
    threads: THREADS
    resources:
        mem_mb=MEM_MB,
        runtime=RUNTIME,
        slurm_jobname=lambda w: f"grad_{w.source}_{w.seed}",
    shell:
        """
        python -m deeppot.flow_sampling \
            --input {input.data} \
            --flow-dir-pattern {input.flow} \
            --df-samples-fname {input.samples} \
            --df-grads-fname-pattern {output} \
            --params {input.params} \
            --ignore-nobs \
            > {log.out} 2> {log.err}
        """


rule combine_gradients:
    """Combine per-flow gradients into the ensemble estimate.

    Not a plain median: `flow_sampling.combine_log_prob_and_derivatives` takes a
    MAD-clipped robust mean, rejects flows whose spread exceeds the ensemble median
    by more than 15%, and averages the survivors in linear rather than log space.

    CPU-only and short; the profiles move it off the GPUs. Its memory scales with the
    input and is set here, not in the profiles: four flows' gradients of 1.3 GB peaked at
    8.2 GB, so a flat 8 GB is not enough.
    """
    input:
        gradients=lambda w: expand(
            f"outputs/{w.source}/data/df_gradients_individual{SUFFIX}/df_gradients{{seed}}.h5",
            seed=get_flow_seeds_for_source(w.source),
        ),
    output:
        "outputs/{source}/data/df_gradients{suffix}_n{n_flows}.h5",
    log:
        out="outputs/{source}/logs/combine_gradients{suffix}_n{n_flows}.out",
        err="outputs/{source}/logs/combine_gradients{suffix}_n{n_flows}.err",
    wildcard_constraints:
        source=FLOW_SOURCE_PATTERN,
    threads: 1
    resources:
        mem_mb=lambda w, input: max(8000, int(10 * input.size_mb)),
        runtime=20,
        slurm_jobname=lambda w: f"combine_{w.source}",
    shell:
        """
        python -m deeppot.flow_sampling \
            --df-grads-fname-pattern {input.gradients} \
            --df-grads-final-fname {output} \
            > {log.out} 2> {log.err}
        """


# A mixture of populations (`populations` in the config, see common.smk) stacks its populations' files instead of
# sampling flows; the four rules above match no source of such a run.
if POPULATIONS:

    localrules:
        stack_populations,
        stack_population_draws,

    rule stack_populations:
        """The master sample, a member's gradients or the combined gradients of a mixture: the populations' files of
        the same name, whole, population after population, with one-hot population θ (`deeppot.populations`)."""
        input:
            lambda w: [f"{d}/outputs/{w.source}/data/{w.stacked}" for d in POPULATIONS.values()],
        output:
            "outputs/{source}/data/{stacked}",
        log:
            "outputs/{source}/logs/stack/{stacked}.log",
        params:
            names=" ".join(POPULATIONS),
        wildcard_constraints:
            source="bestfit",
            stacked=r"(df_samples|df_gradients)[^/]*\.h5|df_gradients_individual[^/]*/df_gradients[0-9]+\.h5",
        shell:
            """
            python -m deeppot.populations stack --names {params.names} --inputs {input} --out {output} > {log} 2>&1
            """

    rule stack_population_draws:
        """The mixture's plot draw: each population's draw in proportion to its catalogue's stars, flow by flow, so
        the projection figures compare the whole catalogue with the mixture of the populations' flows."""
        input:
            draws=lambda w: [f"{d}/outputs/{w.source}/data/df_plot_samples{w.suffix}_n{w.n_flows}.h5"
                             for d in POPULATIONS.values()],
            catalogues=list(POPULATION_CATALOGUES.values()),
        output:
            "outputs/{source}/data/df_plot_samples{suffix}_n{n_flows}.h5",
        log:
            "outputs/{source}/logs/stack/df_plot_samples{suffix}_n{n_flows}.log",
        params:
            names=" ".join(POPULATIONS),
        wildcard_constraints:
            source="bestfit",
        shell:
            """
            python -m deeppot.populations stack --names {params.names} --inputs {input.draws} \
                --catalogues {input.catalogues} --out {output} > {log} 2>&1
            """
