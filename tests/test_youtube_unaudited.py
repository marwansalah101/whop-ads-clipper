"""YouTube unaudited mode (private upload -> Make public -> Done), quota guard, pending_public reminders."""
import sqlite3
import time

import pytest

from clipper.bot import Bot
from clipper.config import AppConfig, YouTubeCfg
from clipper.db import Database
from clipper.errors import TransientError
from clipper.post.base import PublishResult
from clipper.post.quota import QuotaGuard
from clipper.poster import Poster

from .helpers import FakeTelegram, cairo, campaign, et, open_window, seed_rendered_clip
from .test_poster import FakePub, Mgr
from .test_youtube import CTX, pub as yt_pub


def test_unaudited_uploads_private_audited_uses_config():
    p, vids = yt_pub([(None, {"id": "v1"})])
    p.cfg = YouTubeCfg()  # defaults: audited=False
    assert p.manual_public and p.privacy == "private"
    p.cfg = YouTubeCfg(audited=False, privacy="public")
    p.publish(CTX)
    assert vids.bodies[0]["status"]["privacyStatus"] == "private"
    p2, vids2 = yt_pub([(None, {"id": "v2"})])
    p2.cfg = YouTubeCfg(audited=True, privacy="unlisted")
    assert not p2.manual_public
    p2.publish(CTX)
    assert vids2.bodies[0]["status"]["privacyStatus"] == "unlisted"


@pytest.mark.parametrize("cost", [100, 1600])
def test_quota_guard_uses_configured_cost(db, cost):
    ycfg = YouTubeCfg(upload_cost_units=cost, daily_quota_units=3350)
    guard = QuotaGuard(db, lambda: ycfg)
    p, _ = yt_pub([(None, {"id": "a"})] * 40, stats={"a": 1})
    p.cfg, p.quota = ycfg, guard
    uploads = 0
    with pytest.raises(TransientError) as e:
        for _ in range(40):
            p.publish(CTX)
            uploads += 1
    assert uploads == 3350 // cost
    assert guard.used() == uploads * cost
    assert e.value.retry_after and e.value.retry_after <= 25 * 3600
    p.stats(["a"])  # 1 unit still fits
    assert guard.used() == uploads * cost + 1


def test_quota_resets_per_pacific_day(db):
    guard = QuotaGuard(db, lambda: YouTubeCfg(daily_quota_units=100))
    day1 = et(2026, 10, 27, 12)
    guard.charge(100, day1)
    with pytest.raises(TransientError):
        guard.require(1, "x", day1)
    guard.require(100, "x", day1 + 86400)  # next PT day


class ManualPub(FakePub):
    manual_public = True

    def __init__(self, public_ids=()):
        super().__init__()
        self.public_ids = set(public_ids)

    def privacy_status(self, ids):
        return {i: ("public" if i in self.public_ids else "private") for i in ids}


def make_poster(db, tmp_path, pub):
    cfg = AppConfig.model_validate({"campaigns": [campaign()]})
    pids = seed_rendered_clip(db, cfg, tmp_path, n=2)
    open_window(db, et(2026, 10, 27, 11), 24 * 60)
    return Poster(Mgr(cfg), db, {"youtube": pub}), pids, cfg


def test_poster_marks_pending_public_and_asks_owner(db, tmp_path):
    pub = ManualPub()
    poster, pids, _ = make_poster(db, tmp_path, pub)
    poster.tick(et(2026, 10, 27, 12))
    row = db.one("SELECT * FROM posts WHERE id=?", (pids[0],))
    assert row["status"] == "pending_public" and row["published_at"]
    n = db.one("SELECT * FROM notifications")
    assert n["kind"] == "make_public" and "studio.youtube.com/video/vid%d/edit" % pids[0] in n["text"]
    assert f"pub:{pids[0]}" in n["buttons_json"] and "studio.youtube.com" in n["buttons_json"]
    assert db.scalar("SELECT COUNT(*) FROM notifications WHERE kind='submit'") == 0
    # counts toward spacing: no second upload 30 min later
    poster.tick(et(2026, 10, 27, 12, 30))
    assert len(pub.calls) == 1
    # owner made it public in Studio without tapping Done: the 30-min check promotes it
    pub.public_ids.add(f"vid{pids[0]}")
    assert poster.check_pending_public(et(2026, 10, 27, 13)) == 1
    assert db.one("SELECT status, public_at FROM posts WHERE id=?", (pids[0],))["status"] == "published"
    assert db.scalar("SELECT COUNT(*) FROM notifications WHERE kind='submit'") == 1
    assert db.one("SELECT live_at FROM posts WHERE id=?", (pids[0],))["live_at"] == et(2026, 10, 27, 13)  # clock starts at go-live
    assert poster.check_pending_public(et(2026, 10, 27, 13, 30)) == 0  # idempotent


def test_done_button_promotes_and_queues_submission(db, tmp_path):
    poster, pids, cfg = make_poster(db, tmp_path, ManualPub())
    poster.tick(et(2026, 10, 27, 12))
    tg = FakeTelegram()
    bot = Bot(Mgr(cfg), db, tg, 555)
    kb = [[{"text": "Open YouTube Studio", "url": "https://studio"}], [{"text": "✅ Done", "callback_data": f"pub:{pids[0]}"}]]
    tg.updates = [{"update_id": 1, "callback_query": {"id": "c", "data": f"pub:{pids[0]}",
                   "message": {"message_id": 9, "chat": {"id": 555}, "reply_markup": {"inline_keyboard": kb}}}}]
    bot.poll_updates(0)
    assert db.one("SELECT status FROM posts WHERE id=?", (pids[0],))["status"] == "published"
    h = db.one("SELECT * FROM notifications WHERE kind='submit'")
    assert f"sub:{pids[0]}" in h["buttons_json"] and "whop.com/c" in h["text"]
    assert tg.edits[0][1][1][0]["callback_data"] == "noop"
    tg.updates = [{"update_id": 2, "callback_query": {"id": "d", "data": f"pub:{pids[0]}",
                   "message": {"message_id": 9, "chat": {"id": 555}}}}]
    bot.poll_updates(0)
    assert "already published" in tg.answers[-1][1]
    assert db.scalar("SELECT COUNT(*) FROM notifications WHERE kind='submit'") == 1


def test_make_public_bypasses_quiet_hours_and_48h_reminders(db, tmp_path):
    poster, pids, cfg = make_poster(db, tmp_path, ManualPub())
    upload = et(2026, 10, 27, 22)  # 05:00 Cairo: quiet hours, but the owner opened an availability window
    poster.tick(upload)
    tg = FakeTelegram()
    bot = Bot(Mgr(cfg), db, tg, 555)
    for job in ("ops", "hygiene"):
        db.kv_set(f"sched:bot:{job}", upload)
    db.kv_set("sched:bot:digest", "2026-10-27")
    bot.tick(upload)
    sent = [s for s in tg.sent if s[0] == "text"]
    assert len(sent) == 1 and "Uploaded PRIVATE" in sent[0][2] and f"pub:{pids[0]}" in str(sent[0][3])  # immediate
    tg.sent.clear()
    day1 = cairo(2026, 10, 28, 9)
    for job in ("ops", "hygiene"):
        db.kv_set(f"sched:bot:{job}", day1)
    bot.tick(day1)
    assert not any("Make these YouTube Shorts public" in s[2] for s in tg.sent if s[0] == "text")  # already sent, <48h
    # next day (<48h since upload): not re-listed in the digest
    tg.sent.clear()
    day2 = cairo(2026, 10, 29, 9)
    for job in ("ops", "hygiene"):
        db.kv_set(f"sched:bot:{job}", day2)
    bot.tick(day2)
    assert not any("Make these YouTube Shorts public" in s[2] for s in tg.sent if s[0] == "text")
    # >48h still private: listed in every digest until Done
    for day in (30, 31):
        tg.sent.clear()
        t = cairo(2026, 10, day, 9)
        for job in ("ops", "hygiene"):
            db.kv_set(f"sched:bot:{job}", t)
        bot.tick(t)
        msg = next(s for s in tg.sent if s[0] == "text" and "Make these YouTube Shorts public" in s[2])
        assert "⚠️ private for" in msg[2]
    db.execute("UPDATE posts SET status='published' WHERE id=?", (pids[0],))
    tg.sent.clear()
    t = cairo(2026, 11, 1, 9)
    for job in ("ops", "hygiene"):
        db.kv_set(f"sched:bot:{job}", t)
    bot.tick(t)
    assert not any("Make these YouTube Shorts public" in s[2] for s in tg.sent if s[0] == "text")


def test_migration_adds_public_at(tmp_path):
    path = tmp_path / "old.db"
    c = sqlite3.connect(path)
    c.execute("CREATE TABLE posts (id INTEGER PRIMARY KEY, clip_id INTEGER, platform TEXT, status TEXT, external_id TEXT, "
              "url TEXT, attempts INTEGER, last_error TEXT, next_attempt_at REAL, published_at REAL, created_at REAL, updated_at REAL)")
    c.commit()
    c.close()
    db = Database(path)
    cols = {r["name"] for r in db.all("PRAGMA table_info(posts)")}
    assert "public_at" in cols
    assert {"live_at", "submit_state", "submit_reminded_at"} <= cols
    assert "removed_at" in cols
    mcols = {r["name"] for r in db.all("PRAGMA table_info(metrics)")}
    assert {"age_hours", "data_json"} <= mcols
    assert db.scalar("SELECT value FROM meta WHERE key='schema_version'") == "6"
