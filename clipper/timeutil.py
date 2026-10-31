"""Time-zone helpers.  All timestamps stored in the DB are UTC epoch seconds."""
from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone
from datetime import time as dtime
from zoneinfo import ZoneInfo


def now_ts() -> float:
    return time.time()


def zone(name: str) -> ZoneInfo:
    return ZoneInfo(name)


def to_local(ts: float, tz: str) -> datetime:
    return datetime.fromtimestamp(ts, tz=timezone.utc).astimezone(ZoneInfo(tz))


def parse_hhmm(s: str) -> dtime:
    h, m = s.strip().split(":")
    h_i = int(h)
    if h_i == 24:
        return dtime(23, 59, 59)
    return dtime(h_i, int(m))


def parse_range(s: str) -> tuple[dtime, dtime]:
    a, b = s.split("-")
    return parse_hhmm(a), parse_hhmm(b)


def in_range(t: dtime, rng: tuple[dtime, dtime]) -> bool:
    """Half-open [start, end) test that handles ranges wrapping past midnight."""
    start, end = rng
    if start <= end:
        return start <= t < end
    return t >= start or t < end


def in_local_range(ts: float, tz: str, rng: str) -> bool:
    return in_range(to_local(ts, tz).time(), parse_range(rng))


def in_any_window(ts: float, tz: str, windows: list[str]) -> bool:
    return any(in_local_range(ts, tz, w) for w in windows)


def is_quiet(ts: float, owner_tz: str, quiet_hours: str) -> bool:
    return in_local_range(ts, owner_tz, quiet_hours)


def local_day_start(ts: float, tz: str) -> float:
    d = to_local(ts, tz)
    start = d.replace(hour=0, minute=0, second=0, microsecond=0)
    return start.timestamp()


def local_date_str(ts: float, tz: str) -> str:
    return to_local(ts, tz).strftime("%Y-%m-%d")


def next_local_time(ts: float, tz: str, hhmm: str) -> float:
    """Next occurrence (strictly after ``ts``) of local wall time ``hhmm``."""
    d = to_local(ts, tz)
    t = parse_hhmm(hhmm)
    cand = d.replace(hour=t.hour, minute=t.minute, second=0, microsecond=0)
    if cand.timestamp() <= ts:
        cand = (d + timedelta(days=1)).replace(hour=t.hour, minute=t.minute, second=0, microsecond=0)
    return cand.timestamp()


def fmt_local(ts: float | None, tz: str) -> str:
    if not ts:
        return "-"
    return to_local(ts, tz).strftime("%Y-%m-%d %H:%M %Z")
