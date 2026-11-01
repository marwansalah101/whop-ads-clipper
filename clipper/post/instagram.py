"""Instagram Reels via graph.facebook.com/{version}/{ig_user_id}/... (Unified-login token).

The Instagram-Login host (graph.instagram.com) is used only when tokens/instagram.json says so.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Callable, Optional

import httpx

from ..alerts import alert
from ..auth.instagram import EXPIRY_ALERT_S, InstagramAuth, _check, fmt_expiry
from ..config import AppConfig, InstagramCfg
from ..db import Database
from ..errors import AuthError, PublishError, TransientError
from .base import PostContext, PublishResult, social_caption
from .fileserver import FileServer, Tunnel

log = logging.getLogger(__name__)


class InstagramPublisher:
    platform = "instagram"

    def __init__(self, auth: InstagramAuth, cfg: InstagramCfg, fileserver: FileServer, tunnel: Tunnel,
                 http: Optional[httpx.Client] = None, sleep: Callable[[float], None] = time.sleep):
        self.auth = auth
        self.cfg = cfg
        self.fileserver = fileserver
        self.tunnel = tunnel
        self.http = http or auth.http
        self.sleep = sleep

    @property
    def base(self) -> str:
        return self.auth.base(self.cfg.api_version)

    def _get(self, path: str, what: str, **params: Any) -> dict:
        try:
            r = self.http.get(f"{self.base}/{path}", params={**params, "access_token": self.auth.token}, timeout=60)
        except httpx.HTTPError as e:
            raise TransientError(f"instagram {what}: {type(e).__name__}") from None
        return _check(r, what)

    def _post(self, path: str, what: str, **data: Any) -> dict:
        try:
            r = self.http.post(f"{self.base}/{path}", data={**data, "access_token": self.auth.token}, timeout=120)
        except httpx.HTTPError as e:
            raise TransientError(f"instagram {what}: {type(e).__name__}") from None
        return _check(r, what)

    def whoami(self) -> str:
        if self.auth.is_unified:  # /me on graph.facebook.com is the (system) user, not the IG account
            me = self._get(self.auth.ig_user_id, "ig user", fields="username")
        else:
            me = self._get("me", "me", fields="user_id,username")
        return f"@{me.get('username')}"

    def quota(self) -> tuple[int, int]:
        body = self._get(f"{self.auth.user_id}/content_publishing_limit", "publishing limit", fields="quota_usage,config")
        data = (body.get("data") or [{}])[0]
        total = int((data.get("config") or {}).get("quota_total") or self.cfg.quota_total)
        return int(data.get("quota_usage") or 0), total

    def publish(self, ctx: PostContext) -> PublishResult:
        usage, total = self.quota()
        if usage >= min(total, self.cfg.quota_total):
            raise TransientError(f"instagram publishing quota used ({usage}/{total} per 24h)", retry_after=3600)
        self.fileserver.start()
        url_path = self.fileserver.register(ctx.video_path)
        try:
            base = self.tunnel.public_url()
            self._check_reachable(base)
            created = self._post(f"{self.auth.user_id}/media", "create container", media_type="REELS",
                                 video_url=base + url_path, caption=social_caption(ctx),
                                 share_to_feed="true" if self.cfg.share_to_feed else "false")
            container = created["id"]
            status = ""
            for _ in range(self.cfg.status_max_polls):
                self.sleep(self.cfg.status_poll_s)
                st = self._get(container, "container status", fields="status_code,status")
                status = st.get("status_code", "")
                if status == "FINISHED":
                    break
                if status in ("ERROR", "EXPIRED"):
                    raise TransientError(f"instagram container {status}: {st.get('status', '')[:200]}")
            if status != "FINISHED":
                raise TransientError(f"instagram container not ready after {self.cfg.status_max_polls} polls ({status})")
            pub = self._post(f"{self.auth.user_id}/media_publish", "media_publish", creation_id=container)
            media_id = pub["id"]
        finally:
            self.fileserver.unregister(url_path)
        try:
            permalink = self._get(media_id, "permalink", fields="permalink").get("permalink")
        except (TransientError, RuntimeError):
            permalink = None
        return PublishResult(media_id, permalink or f"https://www.instagram.com/reels/ (media {media_id})")

    def _check_reachable(self, base: str) -> None:
        for attempt in range(6):
            try:
                if self.http.get(f"{base}/healthz", timeout=10).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            self.sleep(5)
        raise TransientError("public tunnel URL not reachable")

    # ------------------------------------------------------------------ tracking
    def stats(self, media_ids: list[str]) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = {}
        for mid in media_ids:
            try:
                body = self._get(f"{mid}/insights", "insights", metric="views")
            except RuntimeError:
                body = self._get(f"{mid}/insights", "insights", metric="plays")  # older API versions
            views = 0
            for item in body.get("data", []):
                if item.get("values"):
                    views = int(item["values"][0].get("value", 0))
                elif item.get("total_value"):
                    views = int(item["total_value"].get("value", 0))
            out[mid] = {"views": views}
        return out

    def audience(self) -> dict[str, int]:
        body = self._get(f"{self.auth.user_id}/insights", "follower demographics", metric="follower_demographics",
                         period="lifetime", metric_type="total_value", breakdown="country")
        out: dict[str, int] = {}
        for item in body.get("data", []):
            for bd in (item.get("total_value") or {}).get("breakdowns", []):
                for res in bd.get("results", []):
                    out[res["dimension_values"][0]] = int(res.get("value", 0))
        return out


def refresh_job(db: Database, cfg: AppConfig, auth: InstagramAuth, now: float) -> None:
    """Daily: refresh the long-lived token every 30 days; pause + alert on failure / near expiry."""
    try:
        if auth.needs_refresh(now):
            auth.refresh(now)
    except AuthError as e:
        db.pause_platform("instagram", f"auth: {e}")
        alert(db, "auth:instagram", f"Instagram token refresh failed: {e}\nQueue paused, clips kept. "
                                    "Run `python -m clipper.auth instagram` then /resume instagram.", cfg.ops.alert_cooldown_h)
        return
    except TransientError as e:
        log.warning("instagram refresh deferred: %s", e)
    try:
        expires = float(auth.data().get("expires_at", 0))
    except AuthError:
        return
    if expires and expires - now < 7 * 86400:
        alert(db, "ig_expiry", f"Instagram token expires in {(expires - now) / 86400:.1f} days and has not refreshed.",
              cfg.ops.alert_cooldown_h)


def expiry_job(db: Database, cfg: AppConfig, auth: InstagramAuth, now: float) -> None:
    """Unified-login tokens with an expiry: alert 7 days before (they are regenerated, not refreshed)."""
    try:
        expires = auth.expires_at
    except AuthError:
        return
    if not expires:
        return
    left = expires - now
    if left <= 0:
        db.pause_platform("instagram", "auth: Instagram token expired")
        alert(db, "auth:instagram", "Instagram token has EXPIRED. Queue paused, clips kept. Generate a new token, run "
                                    "`python -m clipper.auth instagram --token <TOKEN>`, then /resume instagram.",
              cfg.ops.alert_cooldown_h)
    elif left < EXPIRY_ALERT_S:
        alert(db, "ig_expiry", f"Instagram token expires in {left / 86400:.1f} days ({fmt_expiry(expires)}). "
                               "Generate a new one and run `python -m clipper.auth instagram --token <TOKEN>`.",
              cfg.ops.alert_cooldown_h)


def maintenance_jobs(db: Database, cfg: AppConfig, auth: InstagramAuth) -> list:
    if not auth.is_unified:
        return [("ig_token_refresh", 24 * 3600, lambda now: refresh_job(db, cfg, auth, now))]
    if auth.expires_at == 0:
        return []  # never-expiring system-user token: nothing to refresh or watch
    return [("ig_token_expiry", 12 * 3600, lambda now: expiry_job(db, cfg, auth, now))]


def build_instagram(cfg: AppConfig, db: Database) -> tuple[InstagramPublisher, list]:
    auth = InstagramAuth(cfg.tokens_dir)
    if not auth.exists():
        raise AuthError("instagram", "instagram enabled but tokens/instagram.json missing: run `python -m clipper.auth instagram`")
    fs = FileServer(cfg.serve.bind, cfg.serve.port, cfg.data_dir / "serve")
    tunnel = Tunnel(cfg.serve, lambda: fs.port)
    pub = InstagramPublisher(auth, cfg.platforms.instagram, fs, tunnel)
    return pub, maintenance_jobs(db, cfg, auth)
