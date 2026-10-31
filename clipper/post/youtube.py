"""YouTube Data API v3 resumable upload + stats + Analytics country split."""
from __future__ import annotations

import logging
import random
import socket
import time
from typing import Any, Callable, Optional

from ..auth.youtube import YouTubeAuth
from ..config import YouTubeCfg
from ..errors import AuthError, PublishError, TransientError
from .base import PostContext, PublishResult, youtube_description, youtube_title
from .quota import QuotaGuard

log = logging.getLogger(__name__)

RETRY_STATUS = {500, 502, 503, 504}
MAX_CHUNK_RETRIES = 6
CHUNK = 8 * 1024 * 1024


def _http_error_reason(e: Any) -> str:
    try:
        import json

        body = json.loads(e.content.decode("utf-8"))
        errs = body.get("error", {}).get("errors", [])
        return errs[0].get("reason", "") if errs else body.get("error", {}).get("status", "")
    except Exception:
        return ""


class YouTubePublisher:
    platform = "youtube"

    def __init__(self, auth: YouTubeAuth, cfg: YouTubeCfg, service_factory: Optional[Callable[[str, str, Any], Any]] = None,
                 sleep: Callable[[float], None] = time.sleep, quota: Optional[QuotaGuard] = None):
        self.auth = auth
        self.cfg = cfg
        self.quota = quota
        self._factory = service_factory or self._default_factory
        self.sleep = sleep

    @staticmethod
    def _default_factory(name: str, version: str, creds: Any) -> Any:
        from googleapiclient.discovery import build

        return build(name, version, credentials=creds, cache_discovery=False)

    @property
    def manual_public(self) -> bool:
        """Unaudited API projects can only upload private videos; the owner flips them public."""
        return not self.cfg.audited

    @property
    def privacy(self) -> str:
        return self.cfg.privacy if self.cfg.audited else "private"

    def _charge(self, units: int) -> None:
        if self.quota is not None:
            self.quota.charge(units)

    def _require(self, units: int, what: str) -> None:
        if self.quota is not None:
            self.quota.require(units, what)

    def _service(self, name: str = "youtube", version: str = "v3") -> Any:
        return self._factory(name, version, self.auth.credentials())

    def _media(self, path: str) -> Any:
        from googleapiclient.http import MediaFileUpload

        return MediaFileUpload(path, mimetype="video/mp4", chunksize=CHUNK, resumable=True)

    def _classify(self, e: Exception) -> Exception:
        status = getattr(getattr(e, "resp", None), "status", None)
        reason = _http_error_reason(e)
        if status in (401,) or reason in ("authError", "unauthorized"):
            return AuthError("youtube", f"upload unauthorized ({reason})")
        if reason in ("quotaExceeded", "dailyLimitExceeded", "uploadLimitExceeded", "rateLimitExceeded", "userRateLimitExceeded"):
            return TransientError(f"youtube {reason}", retry_after=6 * 3600)
        if status in RETRY_STATUS:
            return TransientError(f"youtube HTTP {status}")
        if status == 403 and reason in ("forbidden", "insufficientPermissions"):
            return AuthError("youtube", f"forbidden ({reason}); check OAuth scopes")
        return PublishError(f"youtube HTTP {status} {reason}: {str(e)[:300]}")

    def publish(self, ctx: PostContext) -> PublishResult:
        from googleapiclient.errors import HttpError

        body = {
            "snippet": {
                "title": youtube_title(ctx.hook),
                "description": youtube_description(ctx),
                "tags": [t.lstrip("#") for t in ctx.hashtags][:15],
                "categoryId": self.cfg.category_id,
            },
            "status": {"privacyStatus": self.privacy, "selfDeclaredMadeForKids": False},
        }
        self._require(self.cfg.upload_cost_units, "videos.insert")
        try:
            yt = self._service()
            request = yt.videos().insert(part="snippet,status", body=body, media_body=self._media(ctx.video_path))
        except HttpError as e:
            raise self._classify(e) from None
        response = None
        retries = 0
        self._charge(self.cfg.upload_cost_units)  # Google bills the insert even if it later fails
        while response is None:
            try:
                _status, response = request.next_chunk()
            except HttpError as e:
                err = self._classify(e)
                if isinstance(err, TransientError) and err.retry_after is None and retries < MAX_CHUNK_RETRIES:
                    retries += 1
                    self.sleep(min(60, 2 ** retries) + random.random())
                    continue
                raise err from None
            except (ConnectionError, socket.timeout, OSError) as e:
                if retries < MAX_CHUNK_RETRIES:
                    retries += 1
                    self.sleep(min(60, 2 ** retries) + random.random())
                    continue
                raise TransientError(f"youtube upload network error: {e}") from None
        vid = response.get("id")
        if not vid:
            raise PublishError(f"youtube upload returned no id: {response}")
        log.info("youtube upload done: %s", vid)
        return PublishResult(vid, f"https://youtube.com/shorts/{vid}")

    # ------------------------------------------------------------------ tracking
    def video_stats(self, video_ids: list[str]) -> dict[str, dict[str, int]]:
        from googleapiclient.errors import HttpError

        out: dict[str, dict[str, int]] = {}
        yt = self._service()
        for i in range(0, len(video_ids), 50):
            chunk = video_ids[i:i + 50]
            self._require(self.cfg.list_cost_units, "videos.list")
            self._charge(self.cfg.list_cost_units)
            try:
                resp = yt.videos().list(part="statistics", id=",".join(chunk), maxResults=50).execute()
            except HttpError as e:
                raise self._classify(e) from None
            for item in resp.get("items", []):
                st = item.get("statistics", {})
                out[item["id"]] = {"views": int(st.get("viewCount", 0)), "likes": int(st.get("likeCount", 0)),
                                   "comments": int(st.get("commentCount", 0))}
        return out

    def privacy_status(self, video_ids: list[str]) -> dict[str, str]:
        """video id -> privacyStatus (used to auto-detect videos the owner made public)."""
        from googleapiclient.errors import HttpError

        out: dict[str, str] = {}
        yt = self._service()
        for i in range(0, len(video_ids), 50):
            chunk = video_ids[i:i + 50]
            self._require(self.cfg.list_cost_units, "videos.list")
            self._charge(self.cfg.list_cost_units)
            try:
                resp = yt.videos().list(part="status", id=",".join(chunk), maxResults=50).execute()
            except HttpError as e:
                raise self._classify(e) from None
            for item in resp.get("items", []):
                out[item["id"]] = item.get("status", {}).get("privacyStatus", "")
        return out

    def audience_countries(self, start_date: str, end_date: str) -> dict[str, int]:
        from googleapiclient.errors import HttpError

        ya = self._service("youtubeAnalytics", "v2")
        try:
            resp = ya.reports().query(ids="channel==MINE", startDate=start_date, endDate=end_date, metrics="views",
                                      dimensions="country", sort="-views", maxResults=25).execute()
        except HttpError as e:
            raise self._classify(e) from None
        return {row[0]: int(row[1]) for row in resp.get("rows", []) or []}

    def whoami(self) -> str:
        resp = self._service().channels().list(part="snippet", mine=True).execute()
        items = resp.get("items", [])
        if not items:
            raise AuthError("youtube", "token has no YouTube channel")
        return items[0]["snippet"]["title"]

    # uniform tracking interface used by clipper.track
    def stats(self, external_ids: list[str]) -> dict[str, dict[str, int]]:
        return self.video_stats(external_ids)

    def audience(self) -> dict[str, int]:
        from datetime import date, timedelta

        end = date.today()
        return self.audience_countries((end - timedelta(days=28)).isoformat(), end.isoformat())
