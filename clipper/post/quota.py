"""YouTube Data API quota guard.

Costs come from config (``platforms.youtube.upload_cost_units`` etc.); usage is
tracked per Pacific-time day, which is when Google resets the daily quota.
"""
from __future__ import annotations

import time
from typing import Callable, Optional

from ..config import YouTubeCfg
from ..db import Database
from ..errors import TransientError
from ..timeutil import local_date_str, next_local_time

QUOTA_TZ = "America/Los_Angeles"


class QuotaGuard:
    def __init__(self, db: Database, cfg: Callable[[], YouTubeCfg]):
        self.db = db
        self._cfg = cfg

    @property
    def cfg(self) -> YouTubeCfg:
        return self._cfg()

    def _key(self, now: float) -> str:
        return f"yt_quota:{local_date_str(now, QUOTA_TZ)}"

    def used(self, now: Optional[float] = None) -> int:
        return int(self.db.kv_get(self._key(now or time.time()), 0) or 0)

    def remaining(self, now: Optional[float] = None) -> int:
        return self.cfg.daily_quota_units - self.used(now)

    def seconds_to_reset(self, now: float) -> float:
        return max(60.0, next_local_time(now, QUOTA_TZ, "00:00") - now + 60)

    def require(self, units: int, what: str, now: Optional[float] = None) -> None:
        now = now or time.time()
        if units > self.remaining(now):
            raise TransientError(
                f"youtube quota guard: {what} needs {units} units, {self.remaining(now)} of "
                f"{self.cfg.daily_quota_units} left today (PT)", retry_after=self.seconds_to_reset(now))

    def charge(self, units: int, now: Optional[float] = None) -> None:
        if units <= 0:
            return
        now = now or time.time()
        self.db.kv_set(self._key(now), self.used(now) + units)
