"""Metric snapshots: every 6 h for the first 7 days after go-live, then daily until day 30."""
from __future__ import annotations

import json
import logging
import time
from typing import Any, Optional

from ..alerts import alert
from ..config import AppConfig
from ..db import Database, dumps
from ..errors import AuthError

log = logging.getLogger(__name__)

REMOVED = "__removed__"
TRACKED_PLATFORMS = ("youtube", "instagram")
TOLERANCE_S = 300


def est_earnings(views: int, rate_per_1k: float, min_payout: float, max_payout: Optional[float]) -> float:
    e = views / 1000.0 * rate_per_1k
    if e < min_payout:
        return 0.0
    if max_payout is not None:
        e = min(e, max_payout)
    return round(e, 2)


def due_posts(db: Database, cfg: AppConfig, platform: str, now: float) -> list:
    a = cfg.analytics
    horizon = now - a.daily_until_days * 86400
    rows = db.all(
        "SELECT p.id, p.external_id, COALESCE(p.live_at, p.published_at) AS t0, k.name AS campaign, "
        "(SELECT MAX(ts) FROM metrics m WHERE m.post_id = p.id) AS last_ts "
        "FROM posts p JOIN clips c ON c.id = p.clip_id JOIN campaigns k ON k.id = c.campaign_id "
        "WHERE p.platform = ? AND p.status = 'published' AND p.external_id IS NOT NULL AND p.removed_at IS NULL "
        "AND COALESCE(p.live_at, p.published_at) >= ?", (platform, horizon))
    out = []
    for r in rows:
        age = now - r["t0"]
        every = a.snapshot_every_h * 3600 if age < 7 * 86400 else 86400
        if r["last_ts"] is None or now - r["last_ts"] >= every - TOLERANCE_S:
            out.append(r)
    return out


def _backoff_key(platform: str) -> str:
    return f"analytics:backoff:{platform}"


def in_backoff(db: Database, platform: str, now: float) -> bool:
    b = db.kv_get(_backoff_key(platform)) or {}
    return float(b.get("until", 0)) > now


def _fail(db: Database, platform: str, now: float, err: str) -> None:
    b = db.kv_get(_backoff_key(platform)) or {}
    n = int(b.get("n", 0)) + 1
    delay = min(24 * 3600, 3600 * 2 ** (n - 1))
    db.kv_set(_backoff_key(platform), {"n": n, "until": now + delay, "error": err[:300]})
    db.log_error(f"analytics:{platform}", err[:1000])
    log.warning("analytics %s failed (%d), retry in %.0f min: %s", platform, n, delay / 60, err)


def mark_removed(db: Database, cfg: AppConfig, post_id: int, platform: str, url: Optional[str], now: float) -> None:
    db.execute("UPDATE posts SET removed_at = ?, updated_at = ? WHERE id = ? AND removed_at IS NULL", (now, now, post_id))
    alert(db, f"removed:{post_id}", f"{platform} post #{post_id} appears removed ({url or 'no url'}); excluded from analytics.",
          cooldown_h=24 * 3650, now=now)


def fetch(tracker: Any, ids: list[str]) -> dict:
    if hasattr(tracker, "snapshot"):
        return tracker.snapshot(ids)
    return tracker.stats(ids)  # legacy trackers: {"views", "likes", "comments"}


def collect_snapshots(db: Database, cfg: AppConfig, trackers: dict[str, Any], now: Optional[float] = None) -> dict[str, int]:
    """Store one snapshot per due post. Errors back off per platform and never raise."""
    now = now or time.time()
    written: dict[str, int] = {}
    for platform, tracker in trackers.items():
        if platform not in TRACKED_PLATFORMS or tracker is None or db.platform_paused(platform):
            continue
        if in_backoff(db, platform, now):
            continue
        rows = due_posts(db, cfg, platform, now)
        if not rows:
            continue
        try:
            data = fetch(tracker, [r["external_id"] for r in rows])
        except AuthError as e:
            db.pause_platform(platform, f"auth: {e}")
            alert(db, f"auth:{platform}", f"{platform} paused: {e}", cfg.ops.alert_cooldown_h)
            continue
        except Exception as e:  # rate limits, 5xx, API drift: retry next cycle, never block posting
            _fail(db, platform, now, f"{type(e).__name__}: {e}")
            continue
        db.kv_delete(_backoff_key(platform))
        n = 0
        for r in rows:
            m = data.get(r["external_id"])
            if m == REMOVED:
                url = db.scalar("SELECT url FROM posts WHERE id = ?", (r["id"],))
                mark_removed(db, cfg, r["id"], platform, url, now)
                continue
            if not m:
                continue
            camp = cfg.campaign(r["campaign"])
            views = int(m.get("views") or 0)
            rate = camp.rate_per_1k.get(platform, 0.0) if camp else 0.0
            earn = est_earnings(views, rate, camp.min_payout if camp else 0, camp.max_payout if camp else None)
            db.insert("metrics", post_id=r["id"], ts=now, views=views, likes=m.get("likes"), comments=m.get("comments"),
                      est_earnings=earn, age_hours=round((now - r["t0"]) / 3600, 2), data_json=dumps(m))
            n += 1
        written[platform] = n
        log.info("analytics %s: %d snapshot(s)", platform, n)
    return written


def snapshots(db: Database, post_id: int) -> list[tuple[float, dict]]:
    rows = db.all("SELECT age_hours, views, likes, comments, data_json FROM metrics WHERE post_id = ? AND age_hours IS NOT NULL "
                  "ORDER BY age_hours", (post_id,))
    out = []
    for r in rows:
        d = json.loads(r["data_json"]) if r["data_json"] else {}
        d.setdefault("views", r["views"])
        d.setdefault("likes", r["likes"])
        d.setdefault("comments", r["comments"])
        out.append((float(r["age_hours"]), d))
    return out
