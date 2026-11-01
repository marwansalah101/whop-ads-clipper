"""Views tracking, earnings estimate, audience split and the daily summary text."""
from __future__ import annotations

import logging
import time
from typing import Any, Optional

from .alerts import alert
from .config import AppConfig, Campaign
from .db import Database, dumps, loads
from .errors import AuthError, TransientError
from .timeutil import fmt_local

log = logging.getLogger(__name__)


from .analytics.collect import collect_snapshots, est_earnings  # noqa: E402  (re-exported)


def collect_metrics(db: Database, cfg: AppConfig, trackers: dict[str, Any], now: Optional[float] = None) -> int:
    """Snapshot due posts (6 h for 7 days, then daily to day 30). Returns rows written."""
    return sum(collect_snapshots(db, cfg, trackers, now).values())


def collect_audience(db: Database, cfg: AppConfig, trackers: dict[str, Any], now: Optional[float] = None, force: bool = False) -> int:
    now = now or time.time()
    n = 0
    for platform, tracker in trackers.items():
        if tracker is None or not hasattr(tracker, "audience") or db.platform_paused(platform):
            continue
        last = db.scalar("SELECT MAX(ts) FROM audience WHERE platform = ?", (platform,))
        if not force and last and now - last < cfg.tracking.audience_every_days * 86400:
            continue
        try:
            countries = tracker.audience()
        except Exception as e:
            log.warning("audience %s failed: %s", platform, e)
            db.log_error("audience", f"{platform}: {e}")
            continue
        db.insert("audience", platform=platform, ts=now, countries_json=dumps(countries))
        n += 1
    return n


def latest_metrics(db: Database) -> dict[int, Any]:
    rows = db.all(
        "SELECT m.* FROM metrics m JOIN (SELECT post_id, MAX(ts) AS ts FROM metrics GROUP BY post_id) x "
        "ON x.post_id = m.post_id AND x.ts = m.ts"
    )
    return {r["post_id"]: r for r in rows}


def audience_line(db: Database) -> list[str]:
    lines = []
    for platform in ("youtube", "instagram"):
        row = db.one("SELECT * FROM audience WHERE platform = ? ORDER BY ts DESC LIMIT 1", (platform,))
        if not row:
            continue
        c = loads(row["countries_json"], {})
        total = sum(c.values()) or 0
        if not total:
            continue
        top = sorted(c.items(), key=lambda kv: -kv[1])[:4]
        us = c.get("US", 0) / total * 100
        lines.append(f"{platform}: US {us:.0f}% · " + ", ".join(f"{k} {v / total * 100:.0f}%" for k, v in top))
    return lines


def daily_summary(db: Database, cfg: AppConfig, now: Optional[float] = None) -> str:
    now = now or time.time()
    since = now - 86400
    latest = latest_metrics(db)
    lines = [f"📊 Daily summary — {fmt_local(now, cfg.owner.tz)}"]
    camps = db.all("SELECT id, name FROM campaigns WHERE active = 1 ORDER BY name")
    tot_views = 0
    tot_earn = 0.0
    tot_expired = 0
    for k in camps:
        made = db.scalar("SELECT COUNT(*) FROM clips WHERE campaign_id = ? AND rendered_at >= ?", (k["id"], since)) or 0
        rejected = db.scalar("SELECT COUNT(*) FROM clips WHERE campaign_id = ? AND status='rejected' AND updated_at >= ?",
                             (k["id"], since)) or 0
        posted = db.scalar(
            "SELECT COUNT(*) FROM posts p JOIN clips c ON c.id = p.clip_id WHERE c.campaign_id = ? "
            "AND p.status IN ('published','handoff_sent','pending_public') AND p.published_at >= ?", (k["id"], since)) or 0
        expired = db.scalar(
            "SELECT COUNT(*) FROM posts p JOIN clips c ON c.id = p.clip_id WHERE c.campaign_id = ? "
            "AND p.submit_state IN ('expired_unsubmitted','submitted_late') AND p.live_at >= ?", (k["id"], since)) or 0
        tot_expired += expired
        awaiting = db.scalar(
            "SELECT COUNT(*) FROM posts p JOIN clips c ON c.id = p.clip_id WHERE c.campaign_id = ? AND p.status = 'pending_public'",
            (k["id"],)) or 0
        submitted = db.scalar(
            "SELECT COUNT(*) FROM submissions s JOIN posts p ON p.id = s.post_id JOIN clips c ON c.id = p.clip_id "
            "WHERE c.campaign_id = ? AND s.submitted_at >= ?", (k["id"], since)) or 0
        post_ids = [r["id"] for r in db.all(
            "SELECT p.id FROM posts p JOIN clips c ON c.id = p.clip_id WHERE c.campaign_id = ?", (k["id"],))]
        views = sum(latest[p]["views"] for p in post_ids if p in latest)
        earn = sum(latest[p]["est_earnings"] for p in post_ids if p in latest)
        tot_views += views
        tot_earn += earn
        lines.append(f"\n• {k['name']}: clips {made} (rejected {rejected}), posted {posted}"
                     + (f" ({awaiting} awaiting public)" if awaiting else "") + f", submitted {submitted}" + (f" (⚠️ {expired} missed the deadline)" if expired else "") + ", "
                     f"views {views:,}, est. ${earn:,.2f}")
    lines.append(f"\nTotal tracked views {tot_views:,} · est. earnings ${tot_earn:,.2f}"
                 + (f" · expired_unsubmitted {tot_expired}" if tot_expired else ""))
    aud = audience_line(db)
    if aud:
        lines.append("\n🌎 Audience (latest weekly): " + " | ".join(aud))
    paused = [p for p in ("youtube", "instagram", "tiktok") if db.platform_paused(p)]
    if paused:
        lines.append("\n⏸ Paused: " + ", ".join(paused))
    return "\n".join(lines)
