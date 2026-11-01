"""Analytics: snapshot schedule, IG/YT collection, removed posts, scoring, report, feedback loop."""
import json
import random

import httpx
import pytest

from clipper.analytics.adapt import Adapter, _CACHE
from clipper.analytics.collect import REMOVED, collect_snapshots, due_posts
from clipper.analytics.report import build_report
from clipper.analytics.score import compute_scores, percentile, views_at
from clipper.auth.tokens import save_token
from clipper.bot import Bot
from clipper.config import AppConfig, InstagramCfg, Rules, ServeCfg
from clipper.db import dumps
from clipper.errors import TransientError
from clipper.post.fileserver import FileServer, Tunnel
from clipper.post.instagram import InstagramPublisher
from clipper.post.queue import posting_gate
from clipper.select.base import build_prompt

from .helpers import FakeTelegram, campaign, et, open_window
from .test_poster import Mgr
from .test_select import brief, cand

H = 3600


def cfg_(**analytics):
    return AppConfig.model_validate({"analytics": analytics, "campaigns": [campaign(), campaign("d")]})


def add_post(db, cfg, platform="youtube", t0=et(2026, 10, 1, 12), style="standard", length=30.0, camp="c", ext=None, hook="Hook"):
    ids = db.sync_campaigns(cfg.campaigns)
    cand_id = db.insert("candidates", campaign_id=ids[camp], source_key="file:1", media_path="/x", win_start=0, win_end=60)
    clip = db.insert("clips", campaign_id=ids[camp], candidate_id=cand_id, source_key="file:1", media_path="/x", start=0,
                     end=length, abs_start=0, abs_end=length, edit_style=style, hook=hook, caption=f"cap {hook}",
                     hashtags_json=dumps(["#Tag"]), transcript_text="crazy ending crazy moment", selector="codex_exec",
                     status="rendered")
    pid = db.insert("posts", clip_id=clip, platform=platform, status="published", external_id=ext or f"x{clip}",
                    url=f"https://e/{clip}", published_at=t0, live_at=t0)
    return pid


def snap(db, pid, t0, age_h, views, **extra):
    db.insert("metrics", post_id=pid, ts=t0 + age_h * H, views=views, likes=extra.get("likes", 0),
              comments=extra.get("comments", 0), est_earnings=0, age_hours=age_h, data_json=dumps({"views": views, **extra}))


def test_schedule_6h_then_daily_then_stop(db):
    cfg = cfg_()
    t0 = et(2026, 10, 1, 12)
    pid = add_post(db, cfg, t0=t0)
    assert [r["id"] for r in due_posts(db, cfg, "youtube", t0 + H)] == [pid]
    snap(db, pid, t0, 1, 10)
    assert due_posts(db, cfg, "youtube", t0 + 4 * H) == []
    assert due_posts(db, cfg, "youtube", t0 + 7 * H)  # 6 h later
    snap(db, pid, t0, 8 * 24, 10)                      # day 8 snapshot
    assert due_posts(db, cfg, "youtube", t0 + 8 * 24 * H + 12 * H) == []   # daily now
    assert due_posts(db, cfg, "youtube", t0 + 9 * 24 * H + H)
    assert due_posts(db, cfg, "youtube", t0 + 31 * 24 * H) == []           # stops after day 30


class Tracker:
    def __init__(self, data=None, exc=None):
        self.data, self.exc, self.calls = data or {}, exc, 0

    def snapshot(self, ids):
        self.calls += 1
        if self.exc:
            raise self.exc
        return {i: self.data.get(i, {"views": 100}) for i in ids}


def test_collect_writes_snapshots_marks_removed_and_backs_off(db):
    cfg = cfg_()
    t0 = et(2026, 10, 1, 12)
    a = add_post(db, cfg, t0=t0, ext="A")
    b = add_post(db, cfg, t0=t0, ext="B")
    n = collect_snapshots(db, cfg, {"youtube": Tracker({"A": {"views": 1234, "likes": 9, "shares": 2}, "B": REMOVED})}, t0 + 6 * H)
    assert n == {"youtube": 1}
    row = db.one("SELECT * FROM metrics WHERE post_id=?", (a,))
    assert row["age_hours"] == 6 and json.loads(row["data_json"])["shares"] == 2
    assert db.one("SELECT removed_at FROM posts WHERE id=?", (b,))["removed_at"] is not None
    assert db.scalar("SELECT COUNT(*) FROM notifications WHERE kind='alert' AND text LIKE '%removed%'") == 1
    # rate limited: back off, retry next cycle, never raises
    bad = Tracker(exc=TransientError("rate limited"))
    t = t0 + 13 * H
    assert collect_snapshots(db, cfg, {"youtube": bad}, t) == {}
    assert collect_snapshots(db, cfg, {"youtube": bad}, t + 30 * 60) == {} and bad.calls == 1   # still backing off
    ok = Tracker()
    assert collect_snapshots(db, cfg, {"youtube": ok}, t + 61 * 60) == {"youtube": 1}           # retried next cycle


class FakeGraph:
    """Insights endpoint that rejects one metric name and reports one deleted media."""

    def __init__(self):
        self.calls = []

    def __call__(self, req):
        p, metric = req.url.path, req.url.params.get("metric", "")
        self.calls.append(metric)
        if "/gone/" in p:
            return httpx.Response(400, json={"error": {"message": "Object with ID 'gone' does not exist", "code": 100,
                                                       "error_subcode": 33}})
        if "ig_reels_avg_watch_time" in metric.split(",") and metric != "views":
            if metric == "ig_reels_avg_watch_time" or "," in metric:
                return httpx.Response(400, json={"error": {"message": "(#100) metric[6] must be one of ...", "code": 100}})
        names = metric.split(",")
        vals = {"views": 1000, "reach": 800, "likes": 50, "comments": 5, "shares": 7, "saved": 3}
        return httpx.Response(200, json={"data": [{"name": n, "values": [{"value": vals.get(n, 0)}]} for n in names]})


def test_instagram_snapshot_validates_metrics_once(tmp_path):
    save_token(tmp_path / "t", "instagram", {"access_token": "TOKEN123456", "host": "graph.facebook.com", "ig_user_id": "1"})
    from clipper.auth.instagram import InstagramAuth

    g = FakeGraph()
    http = httpx.Client(transport=httpx.MockTransport(g))
    fs = FileServer("127.0.0.1", 0, tmp_path / "s")
    pub = InstagramPublisher(InstagramAuth(tmp_path / "t", http), InstagramCfg(), fs,
                             Tunnel(ServeCfg(public_base_url="https://x"), lambda: 1), http=http)
    out = pub.snapshot(["m1", "gone", "m2"])
    assert out["gone"] == REMOVED
    assert out["m1"] == {"views": 1000, "reach": 800, "likes": 50, "comments": 5, "shares": 7, "saves": 3}
    assert pub.unsupported_metrics == ["ig_reels_avg_watch_time"]
    n_probe = len(g.calls)
    pub.snapshot(["m3"])
    assert len(g.calls) == n_probe + 1  # validated once; next calls use the supported list directly


def test_views_interpolation_and_percentile():
    snaps = [(6, {"views": 100}), (18, {"views": 400}), (30, {"views": 700})]
    assert views_at(snaps, 24) == 550 and views_at(snaps, 72) is None
    assert views_at([(24, {"views": 9})], 24) == 9
    assert percentile(5, [1, 5, 9]) == 0.5 and percentile(9, [1, 5, 9]) == 1.0


def seed_scored(db, cfg, n=25, platform="youtube", good_style="punch_in", good_hour=12, bad_hour=19):
    """n mature posts; `good_style` and posts at `good_hour` ET get ~3x views and better retention."""
    for i in range(n):
        good = i % 2 == 0
        hour = good_hour if good else bad_hour
        t0 = et(2026, 9, 1 + i % 27, hour)
        style = good_style if good else "standard"
        length = 22.0 if good else 55.0
        pid = add_post(db, cfg, platform=platform, t0=t0, style=style, length=length, hook=f"{'Win' if good else 'Meh'} {i}")
        base = (3000 if good else 1000) + i * 10
        for age in (6, 24, 72):
            snap(db, pid, t0, age, int(base * age / 72), likes=int(base * 0.05), comments=3, shares=2, saves=1,
                 avg_watch_s=(18 if good else 15))


def test_scoring_labels_and_report(db):
    cfg = cfg_()
    seed_scored(db, cfg, n=25)
    scores = compute_scores(db, cfg)["youtube"]
    assert len(scores) == 25
    winners = [p for p in scores if p.label == "winner"]
    losers = [p for p in scores if p.label == "loser"]
    assert len(winners) == 5 and len(losers) == 5
    assert all(p.features["edit_style"] == "punch_in" for p in winners)
    assert scores[0].score > scores[-1].score and 0 <= scores[-1].score <= 100
    msgs = build_report(db, cfg, et(2026, 11, 1, 9))
    text = "\n".join(msgs)
    assert "25 scored" in text and "feedback loop ON" in text and "top 5" in text and "bottom 5" in text
    assert "Edit style: punch_in" in text and "Length: 20-34s" in text and "Campaign: c" in text
    assert "TikTok: 0 handed off (untracked" in text


def test_report_small_groups_not_enough_data(db):
    cfg = cfg_()
    seed_scored(db, cfg, n=6)
    text = "\n".join(build_report(db, cfg))
    assert "not enough data (n=3)" in text and "feedback loop at 6/20" in text


def test_feedback_loop_inactive_below_threshold_or_disabled(db):
    cfg = cfg_()
    seed_scored(db, cfg, n=10)
    assert not Adapter(db, cfg).active
    _CACHE.clear()
    cfg2 = cfg_(adapt=False)
    seed_scored(db, cfg2, n=25)
    assert not Adapter(db, cfg2).active


def test_style_order_80_20_within_campaign_styles(db):
    cfg = cfg_()
    seed_scored(db, cfg, n=25)
    ad = Adapter(db, cfg, rng=random.Random(1))
    assert ad.active
    allowed = ["standard", "punch_in", "text_theory"]
    firsts = [ad.style_order(allowed, "t")[0] for _ in range(200)]
    share = firsts.count("punch_in") / 200
    assert 0.45 < share < 0.9          # mostly the winning style...
    assert set(firsts) == set(allowed)  # ...but exploration still tries the others
    assert ad.style_order(["standard"]) == ["standard"]               # campaign allows one style: unchanged
    assert db.scalar("SELECT COUNT(*) FROM adaptations WHERE kind='style_order'") >= 200


def test_length_target_respects_campaign_rules(db):
    cfg = cfg_()
    seed_scored(db, cfg, n=25)
    ad = Adapter(db, cfg)
    assert ad.length_target(Rules(min_s=10, max_s=60)) == 27.5   # best bucket 20-34s midpoint
    assert ad.length_target(Rules(min_s=40, max_s=60)) == 40      # clamped to campaign minimum


def test_prompt_examples_and_prompt_text(db):
    cfg = cfg_()
    seed_scored(db, cfg, n=25)
    w, l = Adapter(db, cfg).prompt_examples()
    assert len(w) == 5 and len(l) == 3 and all(x["hook"].startswith("Win") for x in w) and all(x["hook"].startswith("Meh") for x in l)
    b = brief()
    b.preferred_len = 27.5
    p = build_prompt([cand(1)], {"c": b}, winners=w, losers=l)
    assert "WHAT PERFORMED BEST" in p and "WHAT PERFORMED WORST" in p and '"preferred_length_s": 27.5' in p


def test_slot_adaptation_waits_for_better_hour_once_per_hour(db, tmp_path):
    cfg = cfg_(explore_rate=0.0)
    seed_scored(db, cfg, n=25, good_hour=13, bad_hour=11)
    _CACHE.clear()
    open_window(db, et(2026, 11, 3, 11), 180)  # 11:00-14:00 ET window
    ok, why = posting_gate(db, cfg, et(2026, 11, 3, 11, 5))
    assert not ok and "waiting for 13h ET" in why
    assert posting_gate(db, cfg, et(2026, 11, 3, 11, 40))[1] == why          # same decision for the hour
    ok, why = posting_gate(db, cfg, et(2026, 11, 3, 13, 1))
    assert ok and "best slot" in why
    assert db.scalar("SELECT COUNT(*) FROM adaptations WHERE kind='slot'") == 2


def test_stats_command_and_weekly_job(db):
    cfg = cfg_()
    seed_scored(db, cfg, n=6)
    tg = FakeTelegram()
    bot = Bot(Mgr(cfg), db, tg, 555)
    tg.updates = [{"update_id": 1, "message": {"chat": {"id": 555}, "text": "/stats"}}]
    bot.poll_updates(0)
    assert any("Performance report" in s[2] for s in tg.sent)
    from .helpers import cairo

    tg.sent.clear()
    for job in ("ops", "hygiene"):
        db.kv_set(f"sched:bot:{job}", 9e12)
    bot.sched.run_pending(cairo(2026, 11, 7, 9, 5))   # Saturday: digest only, no report
    assert not any("Performance report" in s[2] for s in tg.sent)
    bot.sched.run_pending(cairo(2026, 11, 8, 9, 5))   # Sunday 09:00 Cairo
    assert any("Performance report" in s[2] for s in tg.sent)


def test_youtube_snapshot_data_plus_analytics_and_removed():
    from clipper.config import YouTubeCfg
    from clipper.post.youtube import YouTubePublisher

    class Exec:
        def __init__(self, v):
            self.v = v

        def execute(self):
            return self.v

    class Videos:
        def list(self, part, id, maxResults):
            assert "status" in part
            items = [{"id": "a", "statistics": {"viewCount": "500", "likeCount": "20", "commentCount": "4"},
                      "status": {"uploadStatus": "processed"}},
                     {"id": "r", "statistics": {}, "status": {"uploadStatus": "rejected"}}]
            return Exec({"items": [i for i in items if i["id"] in id.split(",")]})

    class Reports:
        def query(self, **kw):
            assert kw["dimensions"] == "video" and kw["filters"] == "video==a"
            return Exec({"columnHeaders": [{"name": n} for n in ("video", "views", "likes", "comments", "shares",
                                                                    "averageViewDuration", "averageViewPercentage")],
                         "rows": [["a", 480, 20, 4, 6, 14, 71.5]]})

    class Svc:
        def videos(self):
            return Videos()

        def reports(self):
            return Reports()

    class Auth:
        def credentials(self):
            return object()

    pub = YouTubePublisher(Auth(), YouTubeCfg(), service_factory=lambda n, v, c: Svc())
    out = pub.snapshot(["a", "r", "gone"])
    assert out["r"] == REMOVED and out["gone"] == REMOVED
    assert out["a"] == {"views": 500, "likes": 20, "comments": 4, "shares": 6, "avg_watch_s": 14.0, "avg_view_pct": 71.5}
