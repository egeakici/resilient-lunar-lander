"""Run several training jobs, sequentially or in parallel processes.

Each worker process gets its own progress-bar line: a free "slot" (0..workers-1) is taken
from a shared queue when a job starts and returned when it ends, and passed to tqdm as
``position``, so bars never overlap even when jobs finish out of order.
"""

from __future__ import annotations

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any

from tqdm import tqdm

from lander.config import Config, load_config
from lander.training.trainer import Trainer


@dataclass
class Job:
    """One training run: config files merged in order plus ``key=value`` overrides."""

    configs: list[str]
    overrides: list[str] = field(default_factory=list)

    def resolve(self) -> Config:
        return load_config(self.configs, self.overrides)

    @property
    def label(self) -> str:
        cfg = self.resolve()
        return f"{cfg.experiment}/{cfg.variant}/seed_{cfg.seed}"


def _run_job(job: Job, slots: Any, force: bool) -> dict[str, Any]:
    slot = slots.get()
    try:
        return Trainer(job.resolve(), tqdm_position=slot, force=force).run()
    finally:
        slots.put(slot)


def _init_worker(lock: Any) -> None:
    tqdm.set_lock(lock)


def run_jobs(jobs: list[Job], workers: int = 1, force: bool = False) -> list[dict[str, Any]]:
    """Run ``jobs`` with ``workers`` processes; finished runs are skipped unless ``force``.

    Returns:
        The final-evaluation summaries of all jobs (including skipped finished ones).
    """
    pending, results = [], []
    for job in jobs:
        trainer = Trainer(job.resolve(), force=force)
        if trainer.is_finished and not force:
            results.append(trainer.run())  # prints [skip] and returns the stored result
        else:
            pending.append(job)
    print(
        f"{len(jobs)} runs: {len(jobs) - len(pending)} already finished, "
        f"{len(pending)} to run with {min(workers, max(len(pending), 1))} worker(s)"
    )
    if not pending:
        return results

    if workers <= 1:
        for job in pending:
            results.append(Trainer(job.resolve(), force=force).run())
        return results

    workers = min(workers, len(pending))
    ctx = mp.get_context("spawn")
    manager = ctx.Manager()
    slots = manager.Queue()
    for i in range(workers):
        slots.put(i)
    lock = ctx.RLock()
    tqdm.set_lock(lock)
    executor = ProcessPoolExecutor(
        max_workers=workers, mp_context=ctx, initializer=_init_worker, initargs=(lock,)
    )
    try:
        futures = {executor.submit(_run_job, job, slots, force): job for job in pending}
        for future in as_completed(futures):
            try:
                results.append(future.result())
            except Exception as exc:  # report and keep the other runs going
                tqdm.write(f"[error] {futures[future].label}: {exc!r}")
    except KeyboardInterrupt:
        tqdm.write("[interrupted] stopping workers; re-run the same command to resume")
        executor.shutdown(wait=False, cancel_futures=True)
        raise
    finally:
        executor.shutdown(wait=True)
        manager.shutdown()
    # leave room below the progress bars
    print("\n" * workers)
    return results
