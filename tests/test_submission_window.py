"""Availability windows, immediate submission pings, 25/30-min deadline, pacing inside windows."""
from clipper import availability
from clipper.bot import Bot
from clipper.config import AppConfig
from clipper.post.lifecycle import notify_handoff
from clipper.post.queue import posting_gate
from clipper.poster import Poster
from clipper.track import daily_summary

from .helpers import FakeTelegram, cairo, campaign, et, open_window, seed_rendered_clip
from .test_poster import FakePub, Mgr


def cfg_with(owner=None, posting=None, **camp):
    data = {"campaigns": [campaign(**camp)]}
    if owner:
        data["owner"] = owner
    if posting:
        data["posting"] = posting
    return AppConfig.model_validate(data)


def test_config_defaults():
    cfg = cfg_with()
    assert cfg.campaigns[0].submit_deadline_min == 30
    assert cfg.posting.pace_minutes == 20 and cfg.owner.auto_available == []


def test_manual_window_and_stop(db):
    cfg = cfg_with()
    t = cairo(2026, 11, 2, 12)
    assert not availability.state(db, cfg, t).open
    until = availability.start(db, 120, t)
    av = availability.state(db, cfg, t + 60)
    assert av.open and av.until == until and av.source == "manual"
    assert not availability.state(db, cfg, until + 1).open
    availability.start(db, 60, t)
    availability.stop(db, cfg, t + 600)
    assert not availability.state(db, cfg, t + 601).open


def test_auto_windows_wrap_midnight_and_stop_suppresses_current_only(db):
    cfg = cfg_with(owner={"auto_available": ["18:00-21:00", "23:30-00:30"]})
    assert availability.state(db, cfg, cairo(2026, 11, 2, 19)).open
    av = availability.state(db, cfg, cairo(2026, 11, 2, 23, 45))
    assert av.open and av.until == cairo(2026, 11, 3, 0, 30) and av.source == "auto"
    assert not availability.state(db, cfg, cairo(2026, 11, 2, 22)).open
    availability.stop(db, cfg, cairo(2026, 11, 2, 19))
    assert not availability.state(db, cfg, cairo(2026, 11, 2, 20)).open      # suppressed until 21:00
    assert availability.state(db, cfg, cairo(2026, 11, 3, 18, 5)).open       # next day's range works again


def test_gate_margin_pacing_and_us_preference(db, tmp_path):
    cfg = cfg_with()
    pids = seed_rendered_clip(db, cfg, tmp_path, platforms=("youtube", "instagram"))
    open_window(db, et(2026, 11, 2, 9), 240)  # 09:00-13:00 ET
    assert posting_gate(db, cfg, et(2026, 11, 2, 9, 30))[1].startswith("waiting for a US")
    assert posting_gate(db, cfg, et(2026, 11, 2, 11))[0]
    db.update("posts", pids[0], status="published", published_at=et(2026, 11, 2, 11))
    assert posting_gate(db, cfg, et(2026, 11, 2, 11, 10))[1] == "pacing"       # any platform, 20 min
    assert posting_gate(db, cfg, et(2026, 11, 2, 11, 21))[0]
    assert posting_gate(db, cfg, et(2026, 11, 2, 12, 50))[1] == "availability window closing"
    # a window with no US-window minutes at all: post off-peak, unless strict
    db.kv_delete(availability.MANUAL_KEY)
    open_window(db, et(2026, 11, 3, 2), 60)
    ok, why = posting_gate(db, cfg, et(2026, 11, 3, 2, 5))
    assert ok and why.startswith("off-peak")
    strict = cfg_with(posting={"strict_us_windows": True})
    assert posting_gate(db, strict, et(2026, 11, 3, 2, 5))[1] == "outside US posting window"


def test_one_post_per_20_min_across_platforms(db, tmp_path):
    cfg = cfg_with()
    seed_rendered_clip(db, cfg, tmp_path, platforms=("youtube", "instagram", "tiktok"))
    yt, ig = FakePub(), FakePub()
    poster = Poster(Mgr(cfg), db, {"youtube": yt, "instagram": ig})
    t = et(2026, 11, 2, 11)
    open_window(db, t, 120)
    for m in range(0, 61, 1):
        poster.tick(t + m * 60)
    times = sorted(r["published_at"] for r in db.all("SELECT published_at FROM posts WHERE published_at IS NOT NULL"))
    assert len(times) == 3 and all(b - a >= 20 * 60 for a, b in zip(times, times[1:]))


def make_bot(db, cfg):
    tg = FakeTelegram()
    return Bot(Mgr(cfg), db, tg, 555), tg


def test_submit_ping_is_immediate_even_in_quiet_hours(db, tmp_path):
    cfg = cfg_with()
    pid = seed_rendered_clip(db, cfg, tmp_path)[0]
    night = cairo(2026, 11, 2, 3)
    db.update("posts", pid, status="published", url="https://youtube.com/shorts/x", published_at=night)
    notify_handoff(db, pid, night, 30)
    db.notify("alert", "⚠️ something")
    bot, tg = make_bot(db, cfg)
    for job in ("ops", "hygiene"):
        db.kv_set(f"sched:bot:{job}", night)
    db.kv_set("sched:bot:digest", "2026-11-02")
    bot.tick(night)
    texts = [s[2] for s in tg.sent]
    assert len(texts) == 1 and "LIVE on YouTube" in texts[0] and "whop.com/c" in texts[0] and "youtube.com/shorts/x" in texts[0]
    assert db.one("SELECT status FROM notifications WHERE kind='alert'")["status"] == "pending"  # still held


def test_reminder_at_25_and_expiry_at_30(db, tmp_path):
    cfg = cfg_with()
    pid = seed_rendered_clip(db, cfg, tmp_path)[0]
    t0 = cairo(2026, 11, 2, 19)
    db.update("posts", pid, status="published", url="u", published_at=t0)
    notify_handoff(db, pid, t0, 30)
    bot, tg = make_bot(db, cfg)
    assert bot.submission_watch(t0 + 24 * 60) == (0, 0)
    assert bot.submission_watch(t0 + 25 * 60) == (1, 0)
    assert bot.submission_watch(t0 + 26 * 60) == (0, 0)  # only one reminder
    assert "5 min left" in db.one("SELECT text FROM notifications WHERE kind='submit_reminder'")["text"]
    assert bot.submission_watch(t0 + 30 * 60) == (0, 1)
    assert db.one("SELECT submit_state FROM posts WHERE id=?", (pid,))["submit_state"] == "expired_unsubmitted"
    # late tap is recorded as late, and the day's stats show the miss
    tg.updates = [{"update_id": 1, "callback_query": {"id": "c", "data": f"sub:{pid}", "message": {"message_id": 1, "chat": {"id": 555}}}}]
    bot.poll_updates(0)
    assert db.one("SELECT submit_state FROM posts WHERE id=?", (pid,))["submit_state"] == "submitted_late"
    assert "late" in tg.answers[-1][1]
    s = daily_summary(db, cfg, t0 + 3600)
    assert "1 missed the deadline" in s and "expired_unsubmitted 1" in s


def test_submitted_in_time_and_custom_deadline(db, tmp_path):
    cfg = cfg_with(submit_deadline_min=60)
    pid = seed_rendered_clip(db, cfg, tmp_path)[0]
    t0 = cairo(2026, 11, 2, 19)
    db.update("posts", pid, status="published", url="u", published_at=t0)
    notify_handoff(db, pid, t0, 60)
    bot, tg = make_bot(db, cfg)
    assert bot.submission_watch(t0 + 31 * 60) == (0, 0)  # 60-min campaign: nothing at 30
    assert bot.submission_watch(t0 + 55 * 60) == (1, 0)
    tg.updates = [{"update_id": 1, "callback_query": {"id": "c", "data": f"sub:{pid}", "message": {"message_id": 1, "chat": {"id": 555}}}}]
    bot.poll_updates(0)
    assert db.one("SELECT submit_state FROM posts WHERE id=?", (pid,))["submit_state"] == "submitted"
    assert bot.submission_watch(t0 + 61 * 60) == (0, 0)
    # the pending reminder for a submitted post is not sent
    assert bot.deliver_pending(t0 + 62 * 60) >= 0
    assert db.one("SELECT status FROM notifications WHERE kind='submit_reminder'")["status"] == "digested"


def test_tiktok_gets_reminder_but_no_expiry(db, tmp_path):
    cfg = cfg_with()
    seed_rendered_clip(db, cfg, tmp_path, platforms=("tiktok",))
    t0 = et(2026, 11, 2, 11)
    open_window(db, t0, 60)
    Poster(Mgr(cfg), db, {}).tick(t0)
    bot, _ = make_bot(db, cfg)
    assert bot.submission_watch(t0 + 25 * 60) == (1, 0)
    assert bot.submission_watch(t0 + 45 * 60) == (0, 0)
    assert db.one("SELECT submit_state FROM posts")["submit_state"] == "pending"


def test_availability_buttons_commands_and_ready_nudge(db, tmp_path):
    cfg = cfg_with()
    seed_rendered_clip(db, cfg, tmp_path, n=2)
    bot, tg = make_bot(db, cfg)
    tg.updates = [{"update_id": 1, "message": {"chat": {"id": 555}, "text": "/available"}}]
    bot.poll_updates(0)
    assert "avail:120" in str(tg.sent[-1][3]) and "Ready queue: 2" in tg.sent[-1][2]
    tg.updates = [{"update_id": 2, "callback_query": {"id": "a", "data": "avail:120", "message": {"message_id": 3, "chat": {"id": 555}}}}]
    bot.poll_updates(0)
    assert availability.state(db, cfg, __import__("time").time() + 60).open and "Available until" in tg.sent[-1][2]
    tg.updates = [{"update_id": 3, "callback_query": {"id": "b", "data": "avail:stop", "message": {"message_id": 3, "chat": {"id": 555}}}}]
    bot.poll_updates(0)
    assert not availability.state(db, cfg, __import__("time").time() + 60).open
    # nudge: not in quiet hours, at most every 3 h
    assert not bot.ready_nudge(cairo(2026, 11, 2, 3))
    assert bot.ready_nudge(cairo(2026, 11, 2, 12))
    assert not bot.ready_nudge(cairo(2026, 11, 2, 13))
    n = db.one("SELECT * FROM notifications WHERE kind='availability'")
    assert "2 post(s) ready" in n["text"] and "avail:60" in n["buttons_json"]
