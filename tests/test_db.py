from clipper.alerts import alert
from clipper.config import AppConfig


def test_sync_campaigns_and_deactivate(db):
    cfg = AppConfig.model_validate({"campaigns": [
        {"name": "a", "campaign_url": "u", "source_mode": "file", "source": {"url": "https://x/a.mp4"}},
        {"name": "b", "campaign_url": "u", "source_mode": "live_twitch", "source": {"streamers": ["xqc"]}},
    ]})
    ids = db.sync_campaigns(cfg.campaigns)
    assert set(ids) == {"a", "b"}
    ids2 = db.sync_campaigns(cfg.campaigns[:1])
    assert ids2["a"] == ids["a"]
    assert db.scalar("SELECT active FROM campaigns WHERE name='b'") == 0


def test_wal_kv_and_notifications(db):
    assert db.scalar("PRAGMA journal_mode") == "wal"
    db.kv_set("x", {"a": 1})
    assert db.kv_get("x") == {"a": 1}
    assert db.kv_get("missing", 5) == 5
    nid = db.notify("info", "hello", buttons=[[{"text": "ok", "callback_data": "x"}]])
    assert db.one("SELECT status FROM notifications WHERE id=?", (nid,))["status"] == "pending"


def test_alert_cooldown(db):
    assert alert(db, "k", "first", cooldown_h=1, now=1000)
    assert not alert(db, "k", "again", cooldown_h=1, now=2000)
    assert alert(db, "k", "later", cooldown_h=1, now=1000 + 3601)
    assert db.scalar("SELECT COUNT(*) FROM notifications WHERE kind='alert'") == 2


def test_platform_pause(db):
    assert db.platform_paused("youtube") is None
    db.pause_platform("youtube", "token")
    assert db.platform_paused("youtube")["reason"] == "token"
    db.resume_platform("youtube")
    assert db.platform_paused("youtube") is None
