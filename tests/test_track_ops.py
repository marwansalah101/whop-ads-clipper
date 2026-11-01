import time

from clipper.config import AppConfig
from clipper.ops import check_disk, check_queues, check_services, hygiene
from clipper.track import collect_audience, collect_metrics, daily_summary, est_earnings

from .helpers import campaign, et, open_window, seed_rendered_clip


def test_est_earnings_floor_and_cap():
    assert est_earnings(10_000, 2.0, 1.0, 50) == 20.0
    assert est_earnings(400, 2.0, 1.0, 50) == 0.0     # $0.80 below min payout
    assert est_earnings(100_000, 2.0, 1.0, 50) == 50  # capped


class Tracker:
    def stats(self, ids):
        return {i: {"views": 12_000, "likes": 5, "comments": 1} for i in ids}

    def audience(self):
        return {"US": 70, "CA": 10, "GB": 20}


def test_collect_metrics_and_summary(db, tmp_path):
    cfg = AppConfig.model_validate({"campaigns": [campaign()]})
    pids = seed_rendered_clip(db, cfg, tmp_path, n=2)
    now = time.time()
    db.update("posts", pids[0], status="published", external_id="v1", published_at=now - 3600)
    assert collect_metrics(db, cfg, {"youtube": Tracker()}, now) == 1
    m = db.one("SELECT * FROM metrics")
    assert m["views"] == 12_000 and m["est_earnings"] == 24.0
    assert collect_audience(db, cfg, {"youtube": Tracker()}, now) == 1
    assert collect_audience(db, cfg, {"youtube": Tracker()}, now + 3600) == 0  # weekly
    db.execute("INSERT INTO submissions(post_id, submitted_at) VALUES(?,?)", (pids[0], now))
    s = daily_summary(db, cfg, now)
    assert "posted 1" in s and "submitted 1" in s and "views 12,000" in s and "$24.00" in s and "US 70%" in s


def test_disk_and_queue_alerts(db, tmp_path):
    cfg = AppConfig.model_validate({"campaigns": [campaign()], "paths": {"data_dir": str(tmp_path)}})
    assert check_disk(db, cfg, usage_fn=lambda p: 91.0) == 91.0
    assert db.scalar("SELECT COUNT(*) FROM notifications WHERE kind='alert'") == 1
    created = et(2026, 10, 27, 10)
    seed_rendered_clip(db, cfg, tmp_path, created_at=created)
    assert check_queues(db, cfg, et(2026, 10, 27, 19)) == []  # owner unavailable: waiting is expected
    open_window(db, et(2026, 10, 27, 11), 240)
    found = check_queues(db, cfg, et(2026, 10, 27, 13))
    assert any("youtube queue stuck" in f for f in found)
    assert check_queues(db, AppConfig.model_validate({"campaigns": [campaign()]}), created + 3600) == []


def test_capture_down_alert(db):
    cfg = AppConfig.model_validate({"campaigns": [campaign("l", source_mode="live_twitch", source={"streamers": ["abc"]})]})
    now = 1_800_000_000.0
    for s in ("worker", "poster", "capture"):
        db.execute("INSERT INTO heartbeats(component, ts) VALUES(?,?)", (s, now))
    db.kv_set("live:abc", {"live": True, "since": now - 3600})
    db.execute("INSERT INTO heartbeats(component, ts) VALUES('segments:abc', ?)", (now - 900,))
    problems = check_services(db, cfg, now)
    assert any("capture down for abc" in p for p in problems)


def test_hygiene_deletes_old_renders(db, tmp_path):
    cfg = AppConfig.model_validate({"campaigns": [campaign()], "paths": {"data_dir": str(tmp_path)}})
    now = time.time()
    pids = seed_rendered_clip(db, cfg, tmp_path, platforms=("youtube", "tiktok"), created_at=now - 10 * 86400)
    path = db.one("SELECT render_path FROM clips")["render_path"]
    db.execute("UPDATE posts SET status='published', published_at=?", (now - 9 * 86400,))
    db.execute("UPDATE clips SET rendered_at=?", (now - 10 * 86400,))
    db.update("posts", pids[1], status="queued")
    assert hygiene(db, cfg, now) == 0  # a post still pending: keep file
    db.update("posts", pids[1], status="handoff_sent", published_at=now - 8 * 86400)
    assert hygiene(db, cfg, now) == 1
    import os
    assert not os.path.exists(path)
    assert db.one("SELECT files_deleted_at FROM clips")["files_deleted_at"] is not None
    assert db.scalar("SELECT COUNT(*) FROM clips") == 1  # rows kept
