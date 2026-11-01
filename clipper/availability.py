"""Owner availability windows: posting (and TikTok handoffs) only happen while one is open.

Sources: a manual window from Telegram ("Available 1h/2h/4h", stored in kv) and optional
``owner.auto_available`` ranges in the owner's time zone. "Stop" ends the manual window and
suppresses the auto range currently in progress.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from typing import Optional

from .config import AppConfig
from .db import Database
from .timeutil import fmt_local, in_local_range, parse_range, to_local

MANUAL_KEY = "availability:manual"
STOP_KEY = "availability:stopped_until"
CHOICES_MIN = (60, 120, 240)


@dataclass
class Availability:
    open: bool
    until: Optional[float] = None
    started: Optional[float] = None
    source: str = "none"  # manual | auto | none

    def left_s(self, now: float) -> float:
        return max(0.0, (self.until or now) - now)


def _range_bounds(now: float, tz: str, rng: str) -> tuple[float, float]:
    """(start, end) epoch of the occurrence of ``rng`` that contains ``now`` (handles midnight wrap)."""
    start_t, end_t = parse_range(rng)
    d = to_local(now, tz)
    start = d.replace(hour=start_t.hour, minute=start_t.minute, second=0, microsecond=0)
    if start > d:
        start -= timedelta(days=1)
    end = start.replace(hour=end_t.hour, minute=end_t.minute)
    if end <= start:
        end += timedelta(days=1)
    return start.timestamp(), end.timestamp()


def auto_window(cfg: AppConfig, now: float) -> Optional[tuple[float, float]]:
    best = None
    for rng in cfg.owner.auto_available:
        if in_local_range(now, cfg.owner.tz, rng):
            s, e = _range_bounds(now, cfg.owner.tz, rng)
            if best is None or e > best[1]:
                best = (s, e)
    return best


def state(db: Database, cfg: AppConfig, now: float) -> Availability:
    manual = db.kv_get(MANUAL_KEY) or {}
    out = Availability(False)
    if manual.get("until", 0) > now:
        out = Availability(True, float(manual["until"]), float(manual.get("started", now)), "manual")
    auto = auto_window(cfg, now)
    stopped_until = float(db.kv_get(STOP_KEY, 0) or 0)
    if auto and stopped_until < auto[1]:  # "Stop" suppresses the auto range in progress
        if not out.open or auto[1] > (out.until or 0):
            started = out.started if out.open else auto[0]
            out = Availability(True, auto[1], started, "auto" if not out.open else "manual+auto")
    return out


def start(db: Database, minutes: int, now: float) -> float:
    until = now + minutes * 60
    db.kv_set(MANUAL_KEY, {"until": until, "started": now})
    db.kv_delete(STOP_KEY)
    return until


def stop(db: Database, cfg: AppConfig, now: float) -> None:
    db.kv_delete(MANUAL_KEY)
    auto = auto_window(cfg, now)
    db.kv_set(STOP_KEY, auto[1] if auto else now)


def keyboard() -> list[list[dict[str, str]]]:
    return [[{"text": f"🟢 Available {m // 60}h", "callback_data": f"avail:{m}"} for m in CHOICES_MIN],
            [{"text": "⏹ Stop", "callback_data": "avail:stop"}]]


def describe(av: Availability, tz: str) -> str:
    if not av.open:
        return "⏸ Not available: clips wait in the ready queue."
    return f"🟢 Available until {fmt_local(av.until, tz)} ({av.source})"
