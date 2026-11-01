"""Poster service: per-platform queues, TikTok handoff, tracking, token upkeep."""
from __future__ import annotations

import logging
import os
import signal
import sys
import time
from typing import Any, Callable, Optional

from .alerts import alert, clear_alert
from .config import AppConfig, ConfigManager
from .db import Database, loads
from .errors import AuthError, PublishError, TransientError
from .post.base import PostContext, Publisher, social_caption
from . import availability
from .post.lifecycle import notify_handoff, notify_make_public, promote_public, start_submit_clock, submit_button
from .post.queue import backoff_s, next_post, platform_slot_open, posting_gate
from .scheduler import Scheduler
from .track import collect_audience, collect_metrics

log = logging.getLogger(__name__)

WINDOWED_PLATFORMS = ("youtube", "instagram")
EXIT_CONFIG = 2  # systemd: RestartPreventExitStatus=2


class Poster:
    def __init__(self, cfgm: ConfigManager, db: Database, publishers: dict[str, Publisher],
                 trackers: Optional[dict[str, Any]] = None, maintenance: Optional[list[tuple[str, float, Callable]]] = None):
        self.cfgm = cfgm
        self.db = db
        self.publishers = publishers
        self.trackers = trackers if trackers is not None else dict(publishers)
        self._stop = False
        self.sched = Scheduler(db, "poster")
        cfg = cfgm.get()
        # snapshot collection checks hourly which posts are due (6 h for 7 days, then daily); runs in a thread
        self.sched.every("tracking", 3600, self.run_tracking_async, run_at_start=False)
        self._tracking_thread = None
        self.sched.every("yt_public_check", 5 * 60, self.check_pending_public, run_at_start=False)
        for name, every_s, fn in maintenance or []:
            self.sched.every(name, every_s, fn)
        self.recover()

    @property
    def cfg(self) -> AppConfig:
        return self.cfgm.get()

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_env(cls, cfgm: ConfigManager, db: Database) -> "Poster":
        """Build publishers from tokens/. Missing credentials for an enabled platform = exit 2."""
        cfg = cfgm.get()
        publishers: dict[str, Publisher] = {}
        maintenance: list[tuple[str, float, Callable]] = []
        problems = []
        if cfg.platforms.youtube.enabled:
            from .auth.youtube import YouTubeAuth
            from .post.quota import QuotaGuard
            from .post.youtube import YouTubePublisher

            auth = YouTubeAuth(cfg.tokens_dir)
            if not auth.exists():
                problems.append("youtube enabled but tokens/youtube.json missing: run `python -m clipper.auth youtube`")
            else:
                publishers["youtube"] = YouTubePublisher(
                    auth, cfg.platforms.youtube, quota=QuotaGuard(db, lambda: cfgm.get().platforms.youtube))
        if cfg.platforms.instagram.enabled:
            from .post.instagram import build_instagram

            try:
                ig, ig_maint = build_instagram(cfg, db)
                publishers["instagram"] = ig
                maintenance += ig_maint
            except AuthError as e:
                problems.append(str(e))
        if problems:
            for p in problems:
                log.critical("FATAL: %s", p)
                print(f"FATAL: {p}", file=sys.stderr)
            sys.exit(EXIT_CONFIG)
        poster = cls(cfgm, db, publishers, maintenance=maintenance)
        poster.validate_tokens(time.time())
        poster.sched.every("validate_tokens", 24 * 3600, poster.validate_tokens, run_at_start=False)
        return poster

    def validate_tokens(self, now: float) -> None:
        """Refresh/validate each publisher's credentials; pause + alert on failure, resume on success."""
        from .auth.validate import validate_publisher

        for platform, pub in self.publishers.items():
            ok, detail = validate_publisher(platform, pub)
            if ok:
                paused = self.db.platform_paused(platform)
                if paused and paused.get("reason", "").startswith("auth"):
                    self.db.resume_platform(platform)
                    clear_alert(self.db, f"auth:{platform}")
                    alert(self.db, f"resumed:{platform}", f"{platform} credentials valid again; queue resumed.", 1)
                log.info("%s credentials OK (%s)", platform, detail)
            else:
                self.pause_for_auth(platform, detail)

    def pause_for_auth(self, platform: str, detail: str) -> None:
        self.db.pause_platform(platform, f"auth: {detail}")
        alert(self.db, f"auth:{platform}",
              f"{platform} credentials failed: {detail}\nQueue paused, clips kept. Fix tokens then /resume {platform}.",
              self.cfg.ops.alert_cooldown_h)
        log.error("%s paused: %s", platform, detail)

    def recover(self) -> None:
        stuck = self.db.all("SELECT id, platform FROM posts WHERE status = 'publishing'")
        for r in stuck:
            self.db.update("posts", r["id"], status="queued", last_error="interrupted during publish")
            alert(self.db, f"interrupted:{r['id']}",
                  f"Post {r['id']} ({r['platform']}) was interrupted mid-publish; it will retry. Check for a duplicate upload.", 24)

    # ------------------------------------------------------------------ loop
    def tick(self, now: Optional[float] = None) -> None:
        now = now or time.time()
        self.db.heartbeat("poster")
        self.sched.run_pending(now)
        self.post_one(now)

    def deadline_for(self, post: dict) -> int:
        camp = self.cfg.campaign(post.get("campaign_name") or "")
        return camp.submit_deadline_min if camp else 30

    def post_one(self, now: float) -> Optional[int]:
        """At most one post per tick, only inside an availability window, paced for submission."""
        ok, why = posting_gate(self.db, self.cfg, now)
        if not ok:
            return None
        candidates = []
        for platform in WINDOWED_PLATFORMS + ("tiktok",):
            if platform != "tiktok" and platform not in self.publishers:
                continue
            if platform == "tiktok" and not self.cfg.platforms.tiktok.enabled:
                continue
            slot_ok, _ = platform_slot_open(self.db, self.cfg, platform, now, windowed=platform != "tiktok")
            if not slot_ok:
                continue
            post = next_post(self.db, self.cfg, platform, now, owner_available=True)
            if post is not None:
                candidates.append((post["created_at"], post["id"], platform, post))
        for _created, _pid, platform, post in sorted(candidates, key=lambda c: (c[0], c[1])):
            pid = self.handoff_tiktok_post(post, now) if platform == "tiktok" else self.publish_post(platform, post, now)
            if pid is not None:
                log.info("posted %d on %s (%s)", pid, platform, why)
                return pid
        return None

    def run_forever(self, interval: float = 30.0) -> int:
        signal.signal(signal.SIGTERM, lambda *_: setattr(self, "_stop", True))
        log.info("poster started (platforms: %s)", ", ".join(self.publishers) or "tiktok only")
        while not self._stop:
            try:
                self.tick()
            except Exception as e:
                log.exception("poster tick failed")
                self.db.log_error("poster", repr(e))
            for _ in range(int(interval)):
                if self._stop:
                    break
                time.sleep(1)
        return 0

    # ------------------------------------------------------------------ publishing
    def context(self, post: dict) -> PostContext:
        clip = self.db.one("SELECT * FROM clips WHERE id = ?", (post["clip_id"],))
        camp = self.db.one("SELECT name, campaign_url FROM campaigns WHERE id = ?", (clip["campaign_id"],))
        return PostContext.from_rows(post, clip, camp["name"], camp["campaign_url"])

    def maybe_publish(self, platform: str, now: float) -> Optional[int]:
        """Publish the next queued post on ``platform`` if the global gate and platform slot allow it."""
        ok, _ = posting_gate(self.db, self.cfg, now)
        if not ok or not platform_slot_open(self.db, self.cfg, platform, now)[0]:
            return None
        post = next_post(self.db, self.cfg, platform, now, owner_available=True)
        if post is None:
            return None
        return self.publish_post(platform, post, now)

    def publish_post(self, platform: str, post: dict, now: float) -> Optional[int]:
        ctx = self.context(post)
        self.db.update("posts", post["id"], status="publishing", attempts=post["attempts"] + 1)
        log.info("publishing post %d (clip %d) to %s", post["id"], ctx.clip_id, platform)
        try:
            res = self.publishers[platform].publish(ctx)
        except AuthError as e:
            self.db.update("posts", post["id"], status="queued", attempts=post["attempts"], last_error=str(e)[:500])
            self.pause_for_auth(platform, str(e))
            return None
        except TransientError as e:
            self._retry_or_fail(post, platform, str(e), now, e.retry_after)
            return None
        except (PublishError, Exception) as e:
            log.exception("publish %d failed", post["id"])
            self._retry_or_fail(post, platform, f"{type(e).__name__}: {e}", now, None,
                                permanent=isinstance(e, PublishError))
            return None
        manual_public = bool(getattr(self.publishers[platform], "manual_public", False))
        self.db.update("posts", post["id"], status="pending_public" if manual_public else "published",
                       external_id=res.external_id, url=res.url, published_at=now, last_error=None)
        if manual_public:
            notify_make_public(self.db, post["id"])
            log.info("post %d uploaded private (unaudited project): %s; owner must make it public", post["id"], res.url)
        else:
            notify_handoff(self.db, post["id"], now, self.deadline_for(post))
            log.info("post %d published: %s", post["id"], res.url)
        return post["id"]

    def _retry_or_fail(self, post: dict, platform: str, err: str, now: float, retry_after: Optional[float],
                       permanent: bool = False) -> None:
        attempts = post["attempts"] + 1
        self.db.log_error(f"post:{platform}", f"post {post['id']}: {err}")
        if permanent or attempts >= self.cfg.posting.max_attempts:
            self.db.update("posts", post["id"], status="failed", last_error=err[:1000])
            alert(self.db, f"post_failed:{post['id']}", f"{platform} post {post['id']} failed after {attempts} attempt(s): {err[:300]}",
                  self.cfg.ops.alert_cooldown_h)
            return
        delay = retry_after if retry_after else backoff_s(attempts)
        self.db.update("posts", post["id"], status="queued", last_error=err[:1000], next_attempt_at=now + delay)
        log.warning("post %d will retry in %.0f min: %s", post["id"], delay / 60, err)

    def handoff_tiktok(self, now: float) -> int:
        """TikTok handoffs follow the same availability gate and pacing as publishes (one per call)."""
        ok, _ = posting_gate(self.db, self.cfg, now)
        if not ok or not self.cfg.platforms.tiktok.enabled:
            return 0
        if not platform_slot_open(self.db, self.cfg, "tiktok", now, windowed=False)[0]:
            return 0
        post = next_post(self.db, self.cfg, "tiktok", now, owner_available=True)
        return 1 if post is not None and self.handoff_tiktok_post(post, now) else 0

    def handoff_tiktok_post(self, post: dict, now: float) -> Optional[int]:
        ctx = self.context(post)
        deadline = self.deadline_for(post)
        text = (f"🎵 TikTok to post NOW — {ctx.campaign}\n\n{social_caption(ctx, 2000)}\n\n"
                f"Post it, then submit within {deadline} min: {ctx.campaign_url}")
        self.db.notify("tiktok", text, buttons=submit_button(post["id"]), file_path=ctx.video_path, post_id=post["id"])
        self.db.update("posts", post["id"], status="handoff_sent", published_at=now, attempts=post["attempts"] + 1)
        start_submit_clock(self.db, post["id"], now)
        return post["id"]

    def deadline_for_post_id(self, post_id: int) -> int:
        name = self.db.scalar("SELECT k.name FROM posts p JOIN clips c ON c.id = p.clip_id JOIN campaigns k ON k.id = c.campaign_id "
                              "WHERE p.id = ?", (post_id,))
        return self.deadline_for({"campaign_name": name})

    def check_pending_public(self, now: float) -> int:
        """Promote pending_public YouTube posts the owner already made public (even without tapping Done)."""
        pub = self.publishers.get("youtube")
        if pub is None or not hasattr(pub, "privacy_status") or self.db.platform_paused("youtube"):
            return 0
        # every 5 min while the owner is available (the submission clock is ticking), else every 30 min
        if not availability.state(self.db, self.cfg, now).open:
            last = float(self.db.kv_get("poster:yt_public_check_at", 0) or 0)
            if now - last < 30 * 60:
                return 0
        self.db.kv_set("poster:yt_public_check_at", now)
        rows = self.db.all("SELECT id, external_id FROM posts WHERE platform = 'youtube' AND status = 'pending_public' "
                           "AND external_id IS NOT NULL")
        if not rows:
            return 0
        try:
            status = pub.privacy_status([r["external_id"] for r in rows])
        except AuthError as e:
            self.pause_for_auth("youtube", str(e))
            return 0
        except Exception as e:
            log.warning("pending_public check failed: %s", e)
            return 0
        n = 0
        for r in rows:
            if status.get(r["external_id"]) == "public" and promote_public(self.db, r["id"], now, self.deadline_for_post_id(r["id"])):
                log.info("post %d detected public; submission handoff queued", r["id"])
                n += 1
        return n

    # ------------------------------------------------------------------ tracking
    def run_tracking_async(self, now: float) -> None:
        import threading

        if self._tracking_thread is not None and self._tracking_thread.is_alive():
            return  # previous cycle still running: never queue up, never block posting
        self._tracking_thread = threading.Thread(target=self._tracking_safe, args=(now,), name="analytics", daemon=True)
        self._tracking_thread.start()

    def _tracking_safe(self, now: float) -> None:
        try:
            self.run_tracking(now)
        except Exception as e:
            log.exception("analytics cycle failed")
            self.db.log_error("analytics", repr(e))

    def run_tracking(self, now: float) -> None:
        collect_metrics(self.db, self.cfg, self.trackers, now)
        collect_audience(self.db, self.cfg, self.trackers, now)
