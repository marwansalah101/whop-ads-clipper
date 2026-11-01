from clipper.config import AppConfig
from clipper.errors import AuthError, TransientError
from clipper.post.base import PublishResult
from clipper.poster import Poster

from .helpers import campaign, et, open_window, seed_rendered_clip


class FakePub:
    platform = "youtube"

    def __init__(self, behaviour=None):
        self.behaviour = list(behaviour or [])
        self.calls = []

    def publish(self, ctx):
        self.calls.append(ctx)
        b = self.behaviour.pop(0) if self.behaviour else None
        if isinstance(b, Exception):
            raise b
        return PublishResult(f"vid{ctx.post_id}", f"https://youtube.com/shorts/vid{ctx.post_id}")

    def whoami(self):
        return "chan"


class Mgr:
    def __init__(self, cfg):
        self.cfg = cfg
        self.version = 1

    def get(self):
        return self.cfg


def make(db, tmp_path, pub, platforms=("youtube",), **cfgkw):
    cfg = AppConfig.model_validate({"campaigns": [campaign()], **cfgkw})
    pids = seed_rendered_clip(db, cfg, tmp_path, platforms=platforms, n=2)
    return Poster(Mgr(cfg), db, {"youtube": pub}), pids


def test_publish_in_window_and_handoff(db, tmp_path):
    pub = FakePub()
    poster, pids = make(db, tmp_path, pub)
    poster.tick(et(2026, 10, 27, 12))  # no availability window: stays in the ready queue
    assert not pub.calls
    open_window(db, et(2026, 10, 27, 9))  # 9:00-13:00 ET
    poster.tick(et(2026, 10, 27, 9, 5))  # available, but a US window (11:00) comes later in this window
    assert not pub.calls
    poster.tick(et(2026, 10, 27, 12))
    assert len(pub.calls) == 1
    row = db.one("SELECT * FROM posts WHERE id=?", (pids[0],))
    assert row["status"] == "published" and row["url"].endswith(f"vid{pids[0]}")
    n = db.one("SELECT * FROM notifications WHERE kind='submit'")
    assert "https://whop.com/c" in n["text"] and f"sub:{pids[0]}" in n["buttons_json"] and "within 30 min" in n["text"]
    assert row["submit_state"] == "pending" and row["live_at"] == et(2026, 10, 27, 12)
    poster.tick(et(2026, 10, 27, 12, 30))  # min gap
    assert len(pub.calls) == 1


def test_auth_error_pauses_and_keeps_post(db, tmp_path):
    pub = FakePub([AuthError("youtube", "invalid_grant")])
    poster, pids = make(db, tmp_path, pub)
    open_window(db, et(2026, 10, 27, 11), 600)
    poster.tick(et(2026, 10, 27, 12))
    assert db.platform_paused("youtube")
    assert db.one("SELECT status FROM posts WHERE id=?", (pids[0],))["status"] == "queued"
    assert db.scalar("SELECT COUNT(*) FROM notifications WHERE kind='alert'") == 1
    poster.tick(et(2026, 10, 27, 19))
    assert len(pub.calls) == 1  # paused: no more attempts


def test_transient_retry_then_fail(db, tmp_path):
    pub = FakePub([TransientError("503"), TransientError("503"), TransientError("503")])
    poster, pids = make(db, tmp_path, pub)
    t = et(2026, 10, 27, 11)
    open_window(db, t, 240)
    poster.tick(t)
    row = db.one("SELECT * FROM posts WHERE id=?", (pids[0],))
    assert row["status"] == "queued" and row["next_attempt_at"] == t + 15 * 60
    poster.tick(t + 16 * 60)            # attempt 2 after 15 min backoff
    poster.tick(t + 16 * 60 + 31 * 60)  # attempt 3 after 30 min backoff -> max_attempts
    assert len(pub.calls) == 3 and {c.post_id for c in pub.calls} == {pids[0]}
    assert db.one("SELECT status FROM posts WHERE id=?", (pids[0],))["status"] == "failed"
    assert db.scalar("SELECT COUNT(*) FROM notifications WHERE kind='alert'") == 1


def test_tiktok_handoff(db, tmp_path):
    pub = FakePub()
    poster, pids = make(db, tmp_path, pub, platforms=("tiktok",))
    t = et(2026, 10, 27, 3)  # 10:00 Cairo
    poster.tick(t)
    assert db.scalar("SELECT COUNT(*) FROM notifications") == 0  # TikTok handoffs only during availability
    open_window(db, t, 60)  # no US window inside this hour -> off-peak allowed
    poster.tick(t + 10)
    poster.tick(t + 10 * 60)  # paced: 20 min between posts
    rows = db.all("SELECT * FROM notifications WHERE kind='tiktok'")
    assert len(rows) == 1 and rows[0]["file_path"].endswith(".mp4") and "#Tag" in rows[0]["text"]
    poster.tick(t + 21 * 60)
    assert db.scalar("SELECT COUNT(*) FROM notifications WHERE kind='tiktok'") == 2
    assert {r["status"] for r in db.all("SELECT status FROM posts")} == {"handoff_sent"}
    assert {r["submit_state"] for r in db.all("SELECT submit_state FROM posts")} == {"pending"}


def test_recover_interrupted_publish(db, tmp_path):
    pub = FakePub()
    poster, pids = make(db, tmp_path, pub)
    db.update("posts", pids[0], status="publishing")
    Poster(Mgr(poster.cfg), db, {"youtube": pub})
    assert db.one("SELECT status FROM posts WHERE id=?", (pids[0],))["status"] == "queued"


def test_validate_tokens_resumes(db, tmp_path):
    pub = FakePub()
    poster, _ = make(db, tmp_path, pub)
    db.pause_platform("youtube", "auth: expired")
    poster.validate_tokens(0)
    assert db.platform_paused("youtube") is None
