from clipper.config import AppConfig
from clipper.post.queue import next_post, platform_slot_open

from .helpers import campaign, cairo, et, seed_rendered_clip


def cfg_with(*camps, **posting):
    return AppConfig.model_validate({"posting": posting or {}, "campaigns": list(camps)})


def publish(db, pid, ts):
    db.update("posts", pid, status="published", published_at=ts)


def test_window_cap_gap(db, tmp_path):
    cfg = cfg_with(campaign())
    pids = seed_rendered_clip(db, cfg, tmp_path, n=8)
    noon = et(2026, 10, 27, 12)
    assert platform_slot_open(db, cfg, "youtube", noon)[0]
    assert platform_slot_open(db, cfg, "youtube", et(2026, 10, 27, 15))[1] == "outside posting window"
    publish(db, pids[0], noon)
    assert platform_slot_open(db, cfg, "youtube", noon + 3600)[1] == "min gap"
    assert platform_slot_open(db, cfg, "youtube", noon + 91 * 60)[0]
    for i, pid in enumerate(pids[1:6]):
        publish(db, pid, noon - 3600 * (i + 1) + 0)  # 5 more today (ET day)
    assert platform_slot_open(db, cfg, "youtube", et(2026, 10, 27, 20))[1] == "daily cap reached"
    assert platform_slot_open(db, cfg, "youtube", et(2026, 10, 28, 12))[0]  # new ET day


def test_paused_and_disabled(db, tmp_path):
    cfg = cfg_with(campaign(), )
    db.pause_platform("youtube", "auth")
    assert platform_slot_open(db, cfg, "youtube", et(2026, 10, 27, 12))[1] == "paused"
    cfg2 = AppConfig.model_validate({"platforms": {"youtube": {"enabled": False}}})
    assert platform_slot_open(db, cfg2, "youtube", et(2026, 10, 27, 12))[1] == "disabled"


def test_submit_window_sensitive_only_when_owner_awake(db, tmp_path):
    cfg = cfg_with(campaign("s", submit_window_sensitive=True), campaign("n"))
    seed_rendered_clip(db, cfg, tmp_path, campaign="s")
    seed_rendered_clip(db, cfg, tmp_path, campaign="n")
    late = et(2026, 10, 27, 22)  # 05:00 Cairo -> quiet hours
    assert is_cairo_quiet(late)
    p = next_post(db, cfg, "youtube", late)
    assert p["campaign_name"] == "n"
    noon = et(2026, 10, 27, 12)  # 19:00 Cairo
    p = next_post(db, cfg, "youtube", noon)
    assert p["campaign_name"] == "s"  # oldest first when awake


def is_cairo_quiet(ts):
    from clipper.timeutil import is_quiet

    return is_quiet(ts, "Africa/Cairo", "01:00-09:00")


def test_fairness_and_cancel_disallowed(db, tmp_path):
    cfg = cfg_with(campaign("a"), campaign("b", allowed_platforms=["instagram"]))
    a = seed_rendered_clip(db, cfg, tmp_path, campaign="a", n=2)
    b = seed_rendered_clip(db, cfg, tmp_path, campaign="b")  # youtube post not allowed for b
    noon = et(2026, 10, 27, 12)
    publish(db, a[0], noon - 7200)
    cfg3 = cfg_with(campaign("a"), campaign("b"))
    seed_rendered_clip(db, cfg3, tmp_path, campaign="b")
    p = next_post(db, cfg, "youtube", noon)
    assert db.one("SELECT status FROM posts WHERE id=?", (b[0],))["status"] == "cancelled"
    assert p["campaign_name"] == "a"


def test_retry_backoff_respected(db, tmp_path):
    cfg = cfg_with(campaign())
    pid = seed_rendered_clip(db, cfg, tmp_path)[0]
    noon = et(2026, 10, 27, 12)
    db.update("posts", pid, next_attempt_at=noon + 600)
    assert next_post(db, cfg, "youtube", noon) is None
    assert next_post(db, cfg, "youtube", noon + 601)["id"] == pid
