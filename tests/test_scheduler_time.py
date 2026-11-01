from clipper.scheduler import Scheduler
from clipper.timeutil import in_any_window, is_quiet, next_local_time, parse_range, in_range
from datetime import time as dtime

from .helpers import cairo, et


def test_ranges_wrap_midnight():
    r = parse_range("22:00-02:00")
    assert in_range(dtime(23, 0), r) and in_range(dtime(1, 59), r) and not in_range(dtime(2, 0), r)


def test_windows_and_quiet_hours():
    assert in_any_window(et(2026, 10, 27, 12), "America/New_York", ["11:00-14:00", "18:00-23:00"])
    assert not in_any_window(et(2026, 10, 27, 15), "America/New_York", ["11:00-14:00", "18:00-23:00"])
    assert is_quiet(cairo(2026, 10, 27, 3), "Africa/Cairo", "01:00-09:00")
    assert not is_quiet(cairo(2026, 10, 27, 9), "Africa/Cairo", "01:00-09:00")
    nxt = next_local_time(cairo(2026, 10, 27, 10), "Africa/Cairo", "09:00")
    assert nxt == cairo(2026, 10, 28, 9)


def test_scheduler_every_and_daily(db):
    calls = []
    s = Scheduler(db, "t")
    s.every("e", 60, lambda now: calls.append(("e", now)))
    s.daily("d", "09:00", "Africa/Cairo", lambda now: calls.append(("d", now)))
    t0 = cairo(2026, 10, 27, 8, 0)
    assert s.run_pending(t0) == ["e"]
    assert s.run_pending(t0 + 30) == []
    assert s.run_pending(t0 + 61) == ["e"]
    t9 = cairo(2026, 10, 27, 9, 0)
    assert "d" in s.run_pending(t9)
    assert "d" not in s.run_pending(t9 + 3600)
    # survives restart (state in kv)
    s2 = Scheduler(db, "t")
    s2.daily("d", "09:00", "Africa/Cairo", lambda now: calls.append(("d2", now)))
    assert s2.run_pending(t9 + 7200) == []
    assert s2.run_pending(cairo(2026, 10, 28, 9, 1)) == ["d"]


def test_scheduler_job_failure_does_not_hot_loop(db):
    s = Scheduler(db, "f")
    s.every("boom", 60, lambda now: 1 / 0)
    assert s.run_pending(1000) == ["boom"]
    assert s.run_pending(1001) == []
    assert db.scalar("SELECT COUNT(*) FROM errors") == 1
