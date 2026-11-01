"""Posting rules: ET windows, daily cap, spacing, owner-awake constraint, fair ordering."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

from ..config import AppConfig
from ..db import Database
from ..timeutil import in_any_window, is_quiet, local_day_start

DONE_STATUSES = ("published", "handoff_sent", "pending_public")


def published_today(db: Database, cfg: AppConfig, platform: str, now: float) -> int:
    start = local_day_start(now, cfg.posting.tz)
    return int(db.scalar(
        "SELECT COUNT(*) FROM posts WHERE platform = ? AND status IN ('published','handoff_sent','pending_public') AND published_at >= ?",
        (platform, start),
    ) or 0)


def last_published_at(db: Database, platform: str) -> Optional[float]:
    return db.scalar(
        "SELECT MAX(published_at) FROM posts WHERE platform = ? AND status IN ('published','handoff_sent','pending_public')", (platform,)
    )


def platform_slot_open(db: Database, cfg: AppConfig, platform: str, now: float, windowed: bool = True) -> tuple[bool, str]:
    """Can *some* post go out on ``platform`` right now?"""
    if not cfg.platforms.enabled(platform):
        return False, "disabled"
    if db.platform_paused(platform):
        return False, "paused"
    if windowed and not in_any_window(now, cfg.posting.tz, cfg.posting.windows):
        return False, "outside posting window"
    if published_today(db, cfg, platform, now) >= cfg.posting.max_per_day:
        return False, "daily cap reached"
    if windowed:
        last = last_published_at(db, platform)
        if last is not None and now - last < cfg.posting.min_gap_minutes * 60:
            return False, "min gap"
    return True, "ok"


def next_post(db: Database, cfg: AppConfig, platform: str, now: float) -> Optional[dict]:
    """Pick the next eligible queued post (campaign with fewest posts today first, then oldest)."""
    rows = db.all(
        "SELECT p.*, c.render_path, c.campaign_id, k.name AS campaign_name FROM posts p "
        "JOIN clips c ON c.id = p.clip_id JOIN campaigns k ON k.id = c.campaign_id "
        "WHERE p.platform = ? AND p.status = 'queued' AND (p.next_attempt_at IS NULL OR p.next_attempt_at <= ?) "
        "ORDER BY p.created_at, p.id",
        (platform, now),
    )
    if not rows:
        return None
    quiet = is_quiet(now, cfg.owner.tz, cfg.owner.quiet_hours)
    day_start = local_day_start(now, cfg.posting.tz)
    per_campaign_today: dict[int, int] = {}
    best = None
    best_key = None
    for r in rows:
        camp = cfg.campaign(r["campaign_name"])
        if camp is None or not camp.active or platform not in camp.allowed_platforms:
            db.update("posts", r["id"], status="cancelled", last_error="campaign inactive or platform not allowed")
            continue
        if not r["render_path"] or not Path(r["render_path"]).is_file():
            db.update("posts", r["id"], status="failed", last_error="rendered file missing")
            continue
        if camp.submit_window_sensitive and quiet:
            continue
        cid = r["campaign_id"]
        if cid not in per_campaign_today:
            per_campaign_today[cid] = int(db.scalar(
                "SELECT COUNT(*) FROM posts p JOIN clips c ON c.id = p.clip_id WHERE c.campaign_id = ? AND p.platform = ? "
                "AND p.status IN ('published','handoff_sent','pending_public') AND p.published_at >= ?",
                (cid, platform, day_start)) or 0)
        key = (per_campaign_today[cid], r["created_at"], r["id"])
        if best_key is None or key < best_key:
            best, best_key = dict(r), key
    return best


def backoff_s(attempts: int) -> float:
    return min(6 * 3600, 15 * 60 * (2 ** max(0, attempts - 1)))
