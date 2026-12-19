"""EM as a run stage: stochastic-EM chains whose plateau iterations become the run's flows.

Declare it in the run's config.yaml::

    em:
      chain_config: em_chain.yaml   # dpot-denoise run's estep, mstep, eval and metrics blocks. Paths in it are
                                    # relative to the run dir; `data` defaults to input_data, `options` to the
                                    # df block of params_file.
      chains: {a: {seed: 12345, model_seed: 42}, b: {seed: 22345, model_seed: 1042}}
      n_iterations: 7
      shards: 4                     # E-step jobs per iteration, one GPU each; 1: the iteration job does it
      members: {a: [5, 6, 7], b: [5, 6, 7]}   # exported as flow_0, flow_1, ... in this order

`all_em` runs every chain to n_iterations. Once `members` is set, `all_bestfit` exports them in
place of training flows, so n_flows must be their number. The loop never stops on a criterion
(`deeppot.denoising.driver`): pick the members afterwards with
`dpot-denoise select --run outputs/em/<chain>`.

Each chain is a `dpot-denoise run` directory, `outputs/em/<chain>/`, with its config beside it:

    em_chain_config   outputs/em/<chain>/config.json: the template, the chain's seeds, its paths
                      rebased onto the chain directory (local)
    em_estep_shard    chunks s mod n of iteration k's E-step, imputed with model k-1 (one GPU)
    em_iteration      `dpot-denoise run --iterations k`: reads the shards' chunks back, then the
                      M-step and the metrics (one GPU)
    em_export         one member iteration as outputs/bestfit/models/df/flow_<j> (local)

A chain's directories are never Snakemake outputs, because the driver resumes from what is on
disk and `rerun-incomplete` would delete a directory output. An iteration's output is its
`metrics.json`, the last file it writes. Every input is `ancient()`, so a touched file never
redoes an iteration. A changed chain config needs a new chain name, since the E-step refuses
chunks written under another config.
"""

EM = config.get("em") or {}
EM_CHAINS = dict(EM.get("chains") or {})
EM_SHARDS = int(EM.get("shards", 1))
EM_MEMBERS = [(c, int(k)) for c, ks in (EM.get("members") or {}).items() for k in ks]

if EM_MEMBERS:
    if SUFFIX:
        raise WorkflowError("em.members: the export names flows flow_<j>, so the run cannot have a suffix")
    if len(EM_MEMBERS) != N_FLOWS:
        raise WorkflowError(f"em.members lists {len(EM_MEMBERS)} iterations, but n_flows is {N_FLOWS}")
    if {c for c, _ in EM_MEMBERS} - set(EM_CHAINS):
        raise WorkflowError(f"em.members names chains not in em.chains ({sorted(EM_CHAINS)})")


def em_iteration_file(chain, k):
    return f"outputs/em/{chain}/chains/full/iter_{int(k):03d}/metrics.json"


def em_chain_config(template, chain):
    """dpot-denoise's config for one chain. It sits in outputs/em/<chain>/, so the run-relative paths are rebased."""
    cfg = yaml.safe_load(Path(template).read_text()) or {}
    rebase = lambda p: p if os.path.isabs(p) else os.path.relpath(p, f"outputs/em/{chain}")
    data = {"train": INPUT_DATA, "truth_test": INPUT_DATA, **(cfg.get("data") or {})}
    cfg["data"] = {k: rebase(v) if isinstance(v, str) else v for k, v in data.items()}
    cfg["options"] = rebase(cfg.get("options", f"outputs/__options/__{PARAMS_STEM}_df.json"))
    cfg["em"] = {**(cfg.get("em") or {}), "n_iterations": int(EM["n_iterations"]), **EM_CHAINS[chain]}
    cfg["out"] = "."
    return cfg


def em_iteration_inputs(w):
    k = int(w.k)
    inputs = {"config": ancient(f"outputs/em/{w.chain}/config.json")}
    if k > 0:
        inputs["previous"] = ancient(em_iteration_file(w.chain, k - 1))
    if k > 0 and EM_SHARDS > 1:
        inputs["shards"] = [ancient(f"outputs/em/{w.chain}/shards/iter_{w.k}_{s}.done") for s in range(EM_SHARDS)]
    return inputs


wildcard_constraints:
    chain="[A-Za-z0-9]+",
    k="[0-9]{3}",
    shard="[0-9]+",


rule em_chain_config:
    input:
        template=EM.get("chain_config", "em_chain.yaml"),
        options=get_source_params_df,
    output:
        "outputs/em/{chain}/config.json",
    params:
        chain=lambda w: EM_CHAINS[w.chain],   # a changed seed rewrites the file
    run:
        write_if_different(em_chain_config(input.template, wildcards.chain), output[0])


rule em_estep_shard:
    """Chunks `shard` mod `shards` of iteration k's E-step. No run lock: the shards write disjoint chunk files."""
    input:
        config=ancient("outputs/em/{chain}/config.json"),
        previous=lambda w: ancient(em_iteration_file(w.chain, int(w.k) - 1)),
    output:
        "outputs/em/{chain}/shards/iter_{k}_{shard}.done",
    log:
        "outputs/em/{chain}/logs/estep_{k}_{shard}.log",
    params:
        n=EM_SHARDS,
    threads: THREADS
    resources:
        mem_mb=MEM_MB,
        runtime=RUNTIME,
        slurm_jobname=lambda w: f"em_{w.chain}_{int(w.k)}_s{w.shard}",
    shell:
        """
        python -m deeppot.denoising.cli estep-shard --config {input.config} \
            --iteration {wildcards.k} --shard {wildcards.shard} {params.n} > {log} 2>&1
        touch {output}
        """


rule em_iteration:
    """Iteration k of a chain. The driver resumes 0..k-1 from disk and reuses the shards' chunks."""
    input:
        unpack(em_iteration_inputs),
    output:
        "outputs/em/{chain}/chains/full/iter_{k}/metrics.json",
    log:
        "outputs/em/{chain}/logs/iter_{k}.log",
    threads: THREADS
    resources:
        mem_mb=MEM_MB,
        runtime=RUNTIME,
        slurm_jobname=lambda w: f"em_{w.chain}_{int(w.k)}",
    shell:
        """
        python -m deeppot.denoising.cli run --config {input.config} --iterations {wildcards.k} > {log} 2>&1
        """


# The flows of a run with em.members: train_flows makes the same paths, so the export wins wherever it applies.
ruleorder: em_export > train_flows


rule em_export:
    """Member j, (chain, k) = em.members' j-th entry, as an ordinary flow directory (copies, not links)."""
    input:
        lambda w: ancient(em_iteration_file(*EM_MEMBERS[int(w.seed)])),
    output:
        directory("outputs/bestfit/models/df/flow_{seed}"),
    log:
        "outputs/bestfit/logs/em_export_{seed}.log",
    wildcard_constraints:
        seed="|".join(str(j) for j in range(len(EM_MEMBERS))) or "(?!)",
    params:
        run=lambda w: f"outputs/em/{EM_MEMBERS[int(w.seed)][0]}",
        k=lambda w: EM_MEMBERS[int(w.seed)][1],
    shell:
        """
        python -m deeppot.denoising.cli export --run {params.run} --window {params.k} {params.k} \
            --as-flows {wildcards.seed} --out outputs/bestfit/models/df > {log} 2>&1
        """


rule all_em:
    """Every chain to n_iterations."""
    input:
        PROVENANCE,
        [em_iteration_file(c, k) for c in EM_CHAINS for k in range(int(EM.get("n_iterations", 0)) + 1)],
