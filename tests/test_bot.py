import json

from clipper.bot import Bot
from clipper.config import AppConfig

from .helpers import FakeTelegram, cairo, campaign, seed_rendered_clip
from .test_poster import Mgr

OWNER = 555


def make(db, tmp_path):
    cfg = AppConfig.model_validate({"campaigns": [campaign()]})
    pids = seed_rendered_clip(db, cfg, tmp_path, platforms=("youtube", "tiktok"))
    tg = FakeTelegram()
    return Bot(Mgr(cfg), db, tg, OWNER), tg, pids


def test_quiet_hours_hold_then_digest(db, tmp_path):
    bot, tg, pids = make(db, tmp_path)
    night = cairo(2026, 10, 27, 3)
    db.update("posts", pids[0], status="published", url="https://youtube.com/shorts/x", published_at=night)
    db.notify("handoff", "posted", buttons=[[{"text": "✅", "callback_data": f"sub:{pids[0]}"}]], post_id=pids[0])
    db.notify("alert", "⚠️ disk 90%")
    f = tmp_path / "tt.mp4"
    f.write_bytes(b"0")
    db.update("posts", pids[1], status="handoff_sent", published_at=night)
    db.notify("tiktok", "post this on tiktok", file_path=str(f), post_id=pids[1])
    db.kv_set("sched:bot:digest", "2026-10-27")  # today's digest already done
    db.kv_set("sched:bot:ops", night)
    db.kv_set("sched:bot:hygiene", night)
    bot.tick(night)
    # quiet hours: alerts/legacy handoffs wait for the digest; TikTok handoffs (only made in windows) go out at once
    assert [s[0] for s in tg.sent] == ["video", "text"] and "tiktok" in tg.sent[1][2]
    tg.sent.clear()
    nine = cairo(2026, 10, 28, 9, 0)
    db.kv_set("sched:bot:ops", nine)
    bot.tick(nine)
    texts = [s for s in tg.sent if s[0] == "text"]
    digest = texts[0][2]
    assert "Morning digest" in digest and "disk 90%" in digest and "Unsubmitted posts: 2" in digest
    cb = [b[0]["callback_data"] for b in texts[0][3]]
    assert f"sub:{pids[0]}" in cb and f"sub:{pids[1]}" in cb
    assert any("Daily summary" in t[2] for t in texts)
    # alert + legacy handoff folded into the digest (not re-sent); availability buttons offered
    assert not any(t[2] == "posted" for t in texts)
    assert any("Ready queue" in t[2] and "avail:60" in str(t[3]) for t in texts)
    statuses = {r["kind"]: r["status"] for r in db.all("SELECT kind, status FROM notifications")}
    assert statuses == {"handoff": "digested", "alert": "digested", "tiktok": "sent"}


def test_submit_button_marks_submitted(db, tmp_path):
    bot, tg, pids = make(db, tmp_path)
    kb = [[{"text": "✅ Submitted", "callback_data": f"sub:{pids[0]}"}]]
    tg.updates = [{"update_id": 7, "callback_query": {"id": "cb1", "data": f"sub:{pids[0]}",
                   "message": {"message_id": 42, "chat": {"id": OWNER}, "reply_markup": {"inline_keyboard": kb}}}}]
    bot.poll_updates(0)
    assert db.scalar("SELECT COUNT(*) FROM submissions WHERE post_id=?", (pids[0],)) == 1
    assert tg.answers and "submitted" in tg.answers[0][1]
    assert tg.edits[0][1][0][0]["callback_data"] == "noop"
    assert db.kv_get("bot:offset") == 8
    # strangers are ignored
    tg.updates = [{"update_id": 8, "callback_query": {"id": "cb2", "data": f"sub:{pids[1]}",
                   "message": {"message_id": 43, "chat": {"id": 999}}}}]
    bot.poll_updates(0)
    assert db.scalar("SELECT COUNT(*) FROM submissions") == 1


def test_commands(db, tmp_path):
    bot, tg, pids = make(db, tmp_path)
    for text in ("/status", "/pause youtube", "/resume youtube", "/pending", "/summary", "/nope"):
        tg.updates = [{"update_id": 1, "message": {"chat": {"id": OWNER}, "text": text}}]
        bot.poll_updates(0)
    out = "\n".join(s[2] for s in tg.sent)
    assert "Status" in out and "youtube paused" in out and "youtube resumed" in out and "Daily summary" in out
    assert db.platform_paused("youtube") is None


def test_submitted_post_handoff_not_resent(db, tmp_path):
    bot, tg, pids = make(db, tmp_path)
    db.notify("handoff", "posted", post_id=pids[0])
    db.execute("INSERT INTO submissions(post_id, submitted_at) VALUES(?, 1)", (pids[0],))
    assert bot.deliver_pending(cairo(2026, 10, 27, 12)) == 0
