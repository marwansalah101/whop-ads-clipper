"""Posting rules.

Global gate (all platforms): an owner availability window must be open with enough time left,
posts are paced ``posting.pace_minutes`` apart (each must be submitted within the deadline), and
inside a window the US (ET) posting windows are preferred.  Per platform: daily cap and gap.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

from ..config import AppConfig
from ..db import Database
from .. import availability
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
    if published_today(db, cfg, platform, now) >= cfg.posting.max_per_day:
        return False, "daily cap reached"
    if windowed:
        last = last_published_at(db, platform)
        if last is not None and now - last < cfg.posting.min_gap_minutes * 60:
            return False, "min gap"
    return True, "ok"


def last_post_event(db: Database) -> Optional[float]:
    return db.scalar("SELECT MAX(published_at) FROM posts WHERE status IN ('published','handoff_sent','pending_public')")


def us_minutes_between(cfg: AppConfig, t0: float, t1: float, step: float = 60.0) -> float:
    mins, t = 0.0, t0
    while t < t1:
        if in_any_window(t, cfg.posting.tz, cfg.posting.windows):
            mins += step / 60
        t += step
    return mins


def posting_gate(db: Database, cfg: AppConfig, now: float) -> tuple[bool, str]:
    """May *any* post go out right now (before per-platform caps)?"""
    av = availability.state(db, cfg, now)
    if not av.open:
        return False, "owner not available"
    latest_start = (av.until or now) - cfg.posting.min_window_left_min * 60
    if now > latest_start:
        return False, "availability window closing"
    last = last_post_event(db)
    if last is not None and now - last < cfg.posting.pace_minutes * 60:
        return False, "pacing"
    if not in_any_window(now, cfg.posting.tz, cfg.posting.windows):
        if cfg.posting.strict_us_windows:
            return False, "outside US posting window"
        if us_minutes_between(cfg, now, latest_start) > 0:
            return False, "waiting for a US posting window inside the availability window"
        return True, "off-peak (no US window in this availability window)"
    return slot_choice(db, cfg, now, av, latest_start)


def slot_choice(db: Database, cfg: AppConfig, now: float, av, latest_start: float) -> tuple[bool, str]:
    """Feedback loop: inside a US window, maybe wait for a later ET hour that has scored better."""
    if not (cfg.analytics.enabled and cfg.analytics.adapt):
        return True, "ok"
    try:
        from ..analytics.adapt import Adapter
        from ..timeutil import to_local

        ad = Adapter.cached(db, cfg, now)
        if not ad.active:
            return True, "ok"
        hour = to_local(now, cfg.posting.tz).hour
        later, t = [], now + 3600 - (now % 3600)
        while t < latest_start:
            h = to_local(t, cfg.posting.tz).hour
            if h != hour and h not in later and in_any_window(t, cfg.posting.tz, cfg.posting.windows):
                later.append(h)
            t += 3600
        key = f"slot_decision:{int(av.started or 0)}:{to_local(now, cfg.posting.tz).strftime('%Y%m%d%H')}"
        wait, reason = ad.should_wait_for_better_slot(hour, later, key)
        return (False, reason) if wait else (True, reason)
    except Exception:  # never block posting on analytics
        return True, "ok"


def next_post(db: Database, cfg: AppConfig, platform: str, now: float, owner_available: bool = False) -> Optional[dict]:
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
        if camp.submit_window_sensitive and quiet and not owner_available:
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
