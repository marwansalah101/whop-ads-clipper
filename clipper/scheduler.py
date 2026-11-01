"""Tiny persistent scheduler: interval jobs and daily-at-local-time jobs.

Last-run state lives in the kv table so restarts neither skip nor double-run.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Callable, Optional

from .db import Database
from .timeutil import local_date_str, parse_hhmm, to_local

log = logging.getLogger(__name__)


@dataclass
class _Job:
    name: str
    fn: Callable[[float], object]
    every_s: Optional[float] = None
    at: Optional[str] = None
    tz: Optional[str] = None
    run_at_start: bool = True
    weekday: Optional[int] = None  # 0=Mon .. 6=Sun for weekly jobs


class Scheduler:
    def __init__(self, db: Database, prefix: str):
        self.db = db
        self.prefix = prefix
        self.jobs: list[_Job] = []

    def every(self, name: str, seconds: float, fn: Callable[[float], object], run_at_start: bool = True) -> None:
        self.jobs.append(_Job(name, fn, every_s=seconds, run_at_start=run_at_start))

    def daily(self, name: str, hhmm: str, tz: str, fn: Callable[[float], object]) -> None:
        self.jobs.append(_Job(name, fn, at=hhmm, tz=tz))

    def weekly(self, name: str, weekday: str, hhmm: str, tz: str, fn: Callable[[float], object]) -> None:
        days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        self.jobs.append(_Job(name, fn, at=hhmm, tz=tz, weekday=days.index(weekday)))

    def _key(self, job: _Job) -> str:
        return f"sched:{self.prefix}:{job.name}"

    def due(self, job: _Job, now: float) -> bool:
        last = self.db.kv_get(self._key(job))
        if job.every_s is not None:
            if last is None:
                return job.run_at_start
            return now - float(last) >= job.every_s
        today = local_date_str(now, job.tz)
        if last == today:
            return False
        if job.weekday is not None and to_local(now, job.tz).weekday() != job.weekday:
            return False
        t = parse_hhmm(job.at)
        return to_local(now, job.tz).time() >= t

    def mark(self, job: _Job, now: float) -> None:
        self.db.kv_set(self._key(job), now if job.every_s is not None else local_date_str(now, job.tz))

    def run_pending(self, now: Optional[float] = None) -> list[str]:
        now = now or time.time()
        ran = []
        for job in self.jobs:
            if not self.due(job, now):
                continue
            self.mark(job, now)  # mark first: a crashing job must not hot-loop
            try:
                job.fn(now)
            except Exception as e:
                log.exception("scheduled job %s failed", job.name)
                self.db.log_error(f"sched:{job.name}", repr(e))
            ran.append(job.name)
        return ran
