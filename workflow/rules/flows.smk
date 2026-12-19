"""Flow training -- one job per ensemble member.

Note the invocation: `python -m deeppot.fit_all`, not a path to a script. That is
what the packaging bought; there is no `scripts_dir` in the config any more, and a
run directory no longer needs to know where the code lives.
"""


rule train_flows:
    """Train one normalizing flow on a source's data.

    The seed is both the ensemble index and the RNG seed, so member i is
    reproducible independently of how many members the run asks for.
    """
    input:
        data=get_source_input_data,
        params=get_source_params_df,
    output:
        directory("outputs/{source}/models/df/flow{suffix}_{seed}"),
    log:
        out="outputs/{source}/logs/flow{suffix}_{seed}.out",
        err="outputs/{source}/logs/flow{suffix}_{seed}.err",
    wildcard_constraints:
        source=FLOW_SOURCE_PATTERN,
    threads: THREADS
    resources:
        mem_mb=MEM_MB,
        runtime=RUNTIME,
        slurm_jobname=lambda w: f"flow_{w.source}_{w.seed}",
    shell:
        """
        python -m deeppot.fit_all \
            --input {input.data} \
            --flow-training \
            --seed {wildcards.seed} \
            --flow-dir {output} \
            --params {input.params} \
            > {log.out} 2> {log.err}
        """
