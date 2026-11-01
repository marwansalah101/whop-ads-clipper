"""Operational checks: disk, stuck queues, capture health, disk hygiene."""
from __future__ import annotations

import logging
import shutil
import time
from pathlib import Path
from typing import Optional

from . import availability
from .alerts import alert, clear_alert
from .config import AppConfig
from .db import Database
from .timeutil import in_any_window

log = logging.getLogger(__name__)

FINAL_POST_STATES = ("published", "handoff_sent", "failed", "cancelled", "discarded")


def disk_usage_pct(path: Path) -> float:
    path.mkdir(parents=True, exist_ok=True)
    u = shutil.disk_usage(path)
    return u.used / u.total * 100.0


def check_disk(db: Database, cfg: AppConfig, usage_fn=disk_usage_pct) -> Optional[float]:
    pct = usage_fn(cfg.data_dir)
    if pct > cfg.ops.disk_alert_pct:
        alert(db, "disk", f"Disk {pct:.0f}% full (threshold {cfg.ops.disk_alert_pct:.0f}%) at {cfg.data_dir}", cfg.ops.alert_cooldown_h)
    return pct


def window_minutes_between(cfg: AppConfig, t0: float, t1: float, step: float = 300) -> float:
    t, mins = t0, 0.0
    while t < t1:
        if in_any_window(t, cfg.posting.tz, cfg.posting.windows):
            mins += step / 60
        t += step
    return mins


def check_queues(db: Database, cfg: AppConfig, now: Optional[float] = None) -> list[str]:
    now = now or time.time()
    stuck_s = cfg.ops.queue_stuck_h * 3600
    found = []
    av = availability.state(db, cfg, now)
    for platform in ("youtube", "instagram"):
        if db.platform_paused(platform) or not cfg.platforms.enabled(platform):
            continue
        # waiting while the owner is unavailable is expected; only judge time inside an open window
        if not av.open or av.started is None or now - av.started < 3600:
            continue
        oldest = db.scalar("SELECT MIN(created_at) FROM posts WHERE platform = ? AND status = 'queued'", (platform,))
        if oldest is None:
            continue
        since = max(oldest, av.started)
        last_pub = db.scalar("SELECT MAX(published_at) FROM posts WHERE platform = ? AND status IN ('published','pending_public')",
                             (platform,))
        if last_pub and last_pub >= since:
            continue
        if window_minutes_between(cfg, since, now) < 60 and not cfg.posting.strict_us_windows and \
                window_minutes_between(cfg, now, av.until or now) > 0:
            continue  # still waiting for the US slot inside this window
        found.append(f"{platform} queue stuck: nothing published in {(now - since) / 60:.0f} min of availability")
    for label, sql in (
        ("candidates awaiting transcription", "SELECT MIN(created_at) FROM candidates WHERE status = 'new'"),
        ("clips awaiting render", "SELECT MIN(updated_at) FROM clips WHERE status IN ('approved','selected')"),
        ("posts stuck publishing", "SELECT MIN(updated_at) FROM posts WHERE status = 'publishing'"),
    ):
        oldest = db.scalar(sql)
        if oldest and now - oldest > stuck_s:
            found.append(f"{label} for {(now - oldest) / 3600:.1f}h")
    for msg in found:
        alert(db, "stuck:" + msg.split(":")[0].split(" for ")[0], msg, cfg.ops.alert_cooldown_h, now=now)
    return found


def heavy_lock_busy(data_dir: Path) -> bool:
    """True if some process currently holds the heavy-job lock (whisper / render / analysis running)."""
    import fcntl
    import os

    path = Path(data_dir) / "heavy.lock"
    if not path.exists():
        return False
    fd = os.open(path, os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    else:
        fcntl.flock(fd, fcntl.LOCK_UN)
        return False
    finally:
        os.close(fd)


def check_services(db: Database, cfg: AppConfig, now: Optional[float] = None) -> list[str]:
    """Heartbeat-based liveness for worker/poster/capture, plus per-streamer recording health."""
    now = now or time.time()
    down_s = cfg.ops.capture_down_min * 60
    problems = []
    services = ["worker", "poster"]
    if cfg.active_campaigns("live_twitch"):
        services.append("capture")
    for svc in services:
        age = db.heartbeat_age(svc, now)
        limit = cfg.ops.service_stale_min * 60 if svc in ("worker", "poster") else down_s
        if age is not None and age <= limit:
            continue
        if svc == "worker" and age is not None and heavy_lock_busy(cfg.data_dir):
            continue  # a long transcribe/render holds the heavy-job lock: busy, not dead
        msg = f"{svc} service has not reported for {'ever' if age is None else f'{age / 60:.0f} min'}"
        problems.append(msg)
        alert(db, f"service:{svc}", msg, cfg.ops.alert_cooldown_h, now=now)
    for camp in cfg.active_campaigns("live_twitch"):
        for streamer in camp.twitch_source.streamers:
            state = db.kv_get(f"live:{streamer}") or {}
            if not state.get("live"):
                clear_alert(db, f"capture_down:{streamer}")
                continue
            age = db.heartbeat_age(f"segments:{streamer}", now)
            live_for = now - float(state.get("since", now))
            if live_for > down_s and (age is None or age > down_s):
                msg = (f"capture down for {streamer}: live but no new segments for "
                       f"{'ever' if age is None else f'{age / 60:.0f} min'}")
                problems.append(msg)
                alert(db, f"capture_down:{streamer}", msg, cfg.ops.alert_cooldown_h, now=now)
    return problems


def hygiene(db: Database, cfg: AppConfig, now: Optional[float] = None) -> int:
    """Delete rendered files 7 days after all their posts are final; drop stale live windows/tmp."""
    now = now or time.time()
    cutoff = now - cfg.ops.keep_rendered_days * 86400
    removed = 0
    rows = db.all("SELECT id, render_path, rendered_at FROM clips WHERE render_path IS NOT NULL AND files_deleted_at IS NULL "
                  "AND rendered_at < ? AND COALESCE(owner_state, '') NOT IN ('pending', 'regen', 'rerender')", (cutoff,))
    marks = ",".join("?" for _ in FINAL_POST_STATES)
    for r in rows:
        open_posts = db.scalar(f"SELECT COUNT(*) FROM posts WHERE clip_id = ? AND status NOT IN ({marks})",
                               (r["id"], *FINAL_POST_STATES))
        last_done = db.scalar("SELECT MAX(COALESCE(published_at, updated_at)) FROM posts WHERE clip_id = ?", (r["id"],))
        if open_posts or (last_done and last_done > cutoff):
            continue
        Path(r["render_path"]).unlink(missing_ok=True)
        db.update("clips", r["id"], files_deleted_at=now)
        removed += 1
    # live window media no longer referenced by unfinished work
    live = db.all("SELECT id, media_path, status, updated_at FROM candidates WHERE source_id IS NULL AND media_path LIKE ?",
                  (str(cfg.data_dir / "live") + "%",))
    for r in live:
        p = Path(r["media_path"])
        if not p.exists():
            continue
        if r["status"] in ("dropped", "error") and now - r["updated_at"] > 86400:
            p.unlink(missing_ok=True)
            removed += 1
        elif r["status"] == "selected":
            pending = db.scalar("SELECT COUNT(*) FROM clips WHERE candidate_id = ? AND status IN ('selected','approved','rendering')",
                                (r["id"],))
            if not pending and now - r["updated_at"] > cfg.ops.keep_rendered_days * 86400:
                p.unlink(missing_ok=True)
                removed += 1
    tmp = cfg.data_dir / "tmp"
    if tmp.is_dir():
        for f in tmp.iterdir():
            try:
                if f.is_file() and now - f.stat().st_mtime > 86400:
                    f.unlink()
            except OSError:
                pass
    if removed:
        log.info("hygiene removed %d files", removed)
    return removed
