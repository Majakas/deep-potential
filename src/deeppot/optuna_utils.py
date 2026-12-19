"""Helpers for running Optuna studies with several workers sharing a GPU.

Several worker processes share one study: one per GPU, and one study file for all jobs.
(Measured on an A100: one production-size flow-matching trial keeps the GPU
80-94% busy, so two trials on one GPU add little throughput and slow each trial down;
small networks leave more room.) Several workers introduce three failure modes that a
single-worker loop never hits, and this module handles all three.

**A worker dies mid-trial.** Without help, that trial sits in RUNNING forever: the
process that owned it is gone, so nothing ever moves it to FAIL. The sampler keeps
treating it as in-flight. `heartbeat_interval` makes each worker touch its trial
periodically; a trial whose heartbeat goes stale past `grace_period` is failed
automatically, and `RetryFailedTrialCallback` re-enqueues it.

**Concurrent sqlite writes.** Several processes writing one .db can raise "database is
locked". With ~25 minute trials the write rate is trivial, but a generous busy timeout
costs nothing and removes the failure entirely.

**A resumed study silently changing meaning.** Optuna reloads from the .db by default --
what you want across restarts, and emphatically not what you want after regenerating the
training data, since objective values scored on different datasets are not comparable.
`make_study` fingerprints the data and refuses to resume across a change.

Note what is NOT a failure mode: GPU compute oversubscription. If the workers' combined
demand exceeds the device, CUDA time-slices between contexts and everything runs
proportionally slower. Nothing crashes. GPU *memory* is the hard limit, and that is
handled outside this module by giving each worker a fixed
`XLA_PYTHON_CLIENT_MEM_FRACTION` slice, so an over-ambitious trial can only OOM itself.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import optuna

from deeppot import utils


def check_study_matches_data(study: optuna.Study, fname: Union[str, Path]) -> None:
    """Record the training-data fingerprint on first use; refuse to resume if it changed.

    Three cases, and the third is the subtle one:

    * Empty study -- record the fingerprint and proceed.
    * Fingerprint matches -- proceed.
    * Fingerprint differs, OR the study already holds trials but carries no fingerprint
      at all -- refuse. The second half of that matters for studies created before this
      check existed: silently adopting the current data would stamp them as if they had
      always been scored on it, which is precisely the corruption the check exists to
      prevent.

    Raises ``SystemExit`` with an actionable message rather than an exception, since the
    only sensible responses are "start a fresh study" or "restore the old data" -- not
    something a caller can recover from programmatically.
    """
    fp = utils.data_fingerprint(fname)
    prev = study.user_attrs.get("data_fingerprint")

    if prev == fp:
        return

    if prev is None:
        if not study.trials:
            study.set_user_attr("data_fingerprint", fp)
            study.set_user_attr("data_fname", str(fname))
            return
        raise SystemExit(
            f"\nThis study already holds {len(study.trials)} trials but records no\n"
            f"training-data fingerprint, so there is no way to tell whether they were\n"
            f"scored on the current data ({fp}).\n\n"
            f"If they were, stamp it once and carry on:\n"
            f"    python -c \"import optuna; s=optuna.load_study(study_name='{study.study_name}', \"\\\n"
            f"        \"storage='<url>'); s.set_user_attr('data_fingerprint', '{fp}')\"\n"
            f"If they were not, start a fresh study (move or delete the .db).\n"
        )

    raise SystemExit(
        f"\nThe training data changed since this study was started:\n"
        f"    study was scored on  {prev}\n"
        f"    current data is      {fp}\n"
        f"Trials from the two are not comparable. Start a fresh study (move or\n"
        f"delete the .db), or restore the previous data.\n"
    )


def make_study(
    study_name: str,
    data_fname: Optional[Union[str, Path]] = None,
    storage_path: Optional[Union[str, Path]] = None,
    direction: str = "minimize",
    heartbeat_interval: int = 60,
    grace_period: int = 300,
    sqlite_timeout: int = 60,
    max_retry: int = 1,
    sampler: Optional[optuna.samplers.BaseSampler] = None,
) -> optuna.Study:
    """Create or resume a study that is safe for several concurrent workers.

    Args:
        study_name: Study name; also the default .db basename.
        data_fname: Training set to fingerprint. Skipped when None.
        storage_path: sqlite file. Defaults to ``{study_name}.db`` in the cwd, matching
            the layout the per-component search scripts already use.
        heartbeat_interval: Seconds between heartbeats from a running trial.
        grace_period: Seconds of silence before a trial is presumed dead and failed.
            Must comfortably exceed the longest pause a healthy worker can take -- a
            JIT compile at trial start is the one to watch.
        sqlite_timeout: Seconds to wait on a locked database before erroring.
        max_retry: How many times a trial failed by heartbeat loss is re-enqueued.
        sampler: Passed to ``optuna.create_study``. A sampler is not stored in the study,
            so every process that opens it passes its own; None is optuna's default.
    """
    if storage_path is None:
        storage_path = f"{study_name}.db"

    storage = optuna.storages.RDBStorage(
        url=f"sqlite:///{storage_path}",
        engine_kwargs={"connect_args": {"timeout": sqlite_timeout}},
        heartbeat_interval=heartbeat_interval,
        grace_period=grace_period,
        failed_trial_callback=optuna.storages.RetryFailedTrialCallback(max_retry=max_retry),
    )
    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        load_if_exists=True,
        direction=direction,
        sampler=sampler,
    )
    if data_fname is not None:
        check_study_matches_data(study, data_fname)
    return study
