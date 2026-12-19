"""Parameter splitting, x0/v0 perturbation, and the provenance snapshot.

All local rules -- nothing here goes to SLURM.
"""


rule snapshot_provenance:
    """Record what produced this run, before anything trains.

    Runs are deliberately not tracked in git, so this snapshot IS the record: the
    resolved config, the model hyperparameters, the deeppot version and git SHA, and
    the cluster it ran on. `bin/make-archive` collects exactly this directory when
    assembling a paper's Zenodo archive.

    Depends on the option files rather than being a pure side effect, so editing
    hyperparameters refreshes it.
    """
    input:
        params=PARAMS_FILE,
    output:
        manifest=PROVENANCE,
    run:
        import platform
        import shutil
        from datetime import datetime

        import deeppot

        outdir = Path(output.manifest).parent
        outdir.mkdir(parents=True, exist_ok=True)

        shutil.copy2(input.params, outdir / Path(input.params).name)
        for extra in ("config.yaml", PARAMS_N_ONLY_FILE if FORCE_FILE else None):
            if extra and Path(extra).exists():
                shutil.copy2(extra, outdir / Path(extra).name)

        manifest = {
            **deeppot.provenance(),
            "run_dir": str(Path.cwd()),
            "cluster": CLUSTER,
            "hostname": platform.node(),
            "python": platform.python_version(),
            "snakemake_started": datetime.now().astimezone().isoformat(timespec="seconds"),
            "n_flows": N_FLOWS,
            "n_potentials": N_POTENTIALS,
            "input_data": INPUT_DATA,
            "mask_file": MASK_FILE,
            "samples_file": SAMPLES_FILE,
            "gradients_file": GRADIENTS_FILE,
            "potential_mask_file": POTENTIAL_MASK_FILE,
            "potential_core_mask_file": POTENTIAL_CORE_MASK_FILE,
            "force_file": FORCE_FILE,
            "populations": {name: {"run_dir": d, "input_data": POPULATION_CATALOGUES[name]}
                            for name, d in POPULATIONS.items()},
            "error_budget": {
                "bootstrap": BOOTSTRAP_INDICES,
                "resample": RESAMPLE_INDICES,
                "realization": REALIZATION_INDICES,
                "x0v0": X0V0_INDICES,
            },
        }
        Path(output.manifest).write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"Provenance written to {outdir}")


rule split_params:
    """Split options.json into the df / flow_sampling / Phi blocks each step needs.

    Splitting is what makes `ancient()` useful downstream: changing a `Phi`
    hyperparameter leaves the df block byte-identical, `write_if_different` leaves
    its mtime alone, and the flow ensemble is not retrained.
    """
    input:
        PARAMS_FILE,
    output:
        df=f"outputs/__options/__{PARAMS_STEM}_df.json",
        flow_sampling=f"outputs/__options/__{PARAMS_STEM}_flow_sampling.json",
        Phi=f"outputs/__options/__{PARAMS_STEM}_Phi.json",
    run:
        params = json.loads(Path(input[0]).read_text())
        Path(output.df).parent.mkdir(parents=True, exist_ok=True)
        write_if_different({"df": params["df"]}, output.df)
        write_if_different({"flow_sampling": params.get("flow_sampling", {})}, output.flow_sampling)
        write_if_different({"Phi": params["Phi"]}, output.Phi)


rule split_params_analytic:
    """Same, for the parametric-potential option file."""
    input:
        PARAMS_ANALYTIC_FILE,
    output:
        Phi=f"outputs/__options/__{PARAMS_ANALYTIC_STEM}_Phi.json",
    run:
        params = json.loads(Path(input[0]).read_text())
        Path(output.Phi).parent.mkdir(parents=True, exist_ok=True)
        write_if_different({"Phi": params["Phi"]}, output.Phi)


rule generate_x0v0_params:
    """Write the option file for one x0/v0-perturbed member."""
    input:
        base_params=PARAMS_FILE,
    output:
        params="outputs/x0v0_{x0v0_idx}/options.json",
    run:
        base = json.loads(Path(input.base_params).read_text())
        params = generate_x0v0_params(base, int(wildcards.x0v0_idx), config["x0v0"])
        Path(output.params).parent.mkdir(parents=True, exist_ok=True)
        Path(output.params).write_text(json.dumps(params, indent=2))


rule generate_x0v0_params_analytic:
    """Same, for the parametric potential."""
    input:
        base_params=PARAMS_ANALYTIC_FILE,
    output:
        params="outputs/x0v0_{x0v0_idx}/options_analytic.json",
    run:
        base = json.loads(Path(input.base_params).read_text())
        params = generate_x0v0_params(base, int(wildcards.x0v0_idx), config["x0v0"])
        Path(output.params).parent.mkdir(parents=True, exist_ok=True)
        Path(output.params).write_text(json.dumps(params, indent=2))
