"""Diagnostic plots.

These are run diagnostics, not paper figures. Paper figures are built in
`papers/<name>/figures.ipynb` from the run outputs listed in that paper's manifest. The ClearPotential suite is a
run-level comparison using that figure style.
"""


rule plot_df_suites:
    """Saved-array DF diagnostics after the existing gradient pipeline; no Phi input."""
    input:
        # The catalogue the diagnostics read: plots.paths.input_data when set, else the source's data (the same path).
        data=lambda w: plot_source_paths(w.source)["input_data"],
        saved_samples=lambda w: plot_saved_samples(w.source),
        plot_draw=lambda w: plot_draw_inputs(w.source),
        combined=lambda w: plot_gradient_dependencies(w.source),
        individuals=lambda w: [plot_source_paths(w.source)["individuals"][i]
                               for i in plot_members(w.source, "df")],
        # ancient: the flows reach these figures through the gradient and sample files. A later Phi pick
        # rewrites the options file, and must not redraw figures already drawn (the stage refuses to overwrite).
        options=lambda w: ancient(plot_source_paths(w.source)["options"]),
        config="config.yaml",
        mask=POTENTIAL_MASK_FILE or [],
    output:
        PLOT_OUTPUT_ROOT + "/df/metadata.json",
    log:
        "outputs/{source}/logs/plot_df_suites.log",
    params:
        plot_config=json.dumps(config.get("plots", {}), sort_keys=True),
    threads: THREADS
    resources:
        mem_mb=16000,
        runtime=120,
    shell:
        """
        python -m deeppot.diagnostics --stage df --source {wildcards.source} > {log} 2>&1
        """


rule plot_potential_suites:
    """Potential ensemble diagnostics, independent of the training rule's outputs."""
    input:
        data=lambda w: plot_source_paths(w.source)["input_data"],
        combined=lambda w: plot_gradient_dependencies(w.source),
        models=lambda w: [plot_source_paths(w.source)["potentials"][i]
                         for i in plot_members(w.source, "potential")],
        options=lambda w: plot_source_paths(w.source)["options"],
        config="config.yaml",
        mask=POTENTIAL_MASK_FILE or [],
        providers=[config.get("plots", {})[k] for k in ("analytic_selection_cache",)
                   if config.get("plots", {}).get(k)] +
                  ([str(Path(config["plots"]["analytic_selection_model"])/name)
                    for name in ("metadata.json", "reference.npz")]
                   if config.get("plots", {}).get("analytic_selection_model") else []) +
                  ([config["plots"]["clearpotential_projections"]["galactic_context"]["dust_file"]]
                   if config.get("plots", {}).get("clearpotential_projections", {}).get("galactic_context") else []),
    output:
        PLOT_OUTPUT_ROOT + "/potential/metadata.json",
    log:
        "outputs/{source}/logs/plot_potential_suites.log",
    params:
        plot_config=json.dumps(config.get("plots", {}), sort_keys=True),
    threads: THREADS
    resources:
        mem_mb=16000,
        runtime=120,
    shell:
        """
        python -m deeppot.diagnostics --stage potential --source {wildcards.source} > {log} 2>&1
        """
