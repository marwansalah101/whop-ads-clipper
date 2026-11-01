"""Twitch live status: Helix (when an app's keys exist) or keyless via `streamlink --json`."""
from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import time
from typing import Callable, Optional

import httpx

from ..errors import AuthError, TransientError
from ..logging_setup import register_secret

log = logging.getLogger(__name__)

TOKEN_URL = "https://id.twitch.tv/oauth2/token"
HELIX = "https://api.twitch.tv/helix"


class HelixClient:
    def __init__(self, client_id: str, client_secret: str, http: Optional[httpx.Client] = None):
        if not client_id or not client_secret:
            raise AuthError("twitch", "TWITCH_CLIENT_ID / TWITCH_CLIENT_SECRET missing in .env")
        register_secret(client_secret)
        self.client_id = client_id
        self.client_secret = client_secret
        self.http = http or httpx.Client(timeout=20)
        self._token: Optional[str] = None
        self._expires = 0.0

    @classmethod
    def from_env(cls, http: Optional[httpx.Client] = None) -> "HelixClient":
        return cls(os.environ.get("TWITCH_CLIENT_ID", ""), os.environ.get("TWITCH_CLIENT_SECRET", ""), http)

    def app_token(self, force: bool = False) -> str:
        if not force and self._token and time.time() < self._expires - 300:
            return self._token
        try:
            r = self.http.post(TOKEN_URL, data={"client_id": self.client_id, "client_secret": self.client_secret,
                                                "grant_type": "client_credentials"})
        except httpx.HTTPError as e:
            raise TransientError(f"twitch token: {type(e).__name__}") from None
        if r.status_code in (400, 401, 403):
            raise AuthError("twitch", f"client credentials rejected: {r.text[:200]}")
        if r.status_code >= 300:
            raise TransientError(f"twitch token HTTP {r.status_code}")
        body = r.json()
        self._token = body["access_token"]
        register_secret(self._token)
        self._expires = time.time() + int(body.get("expires_in", 3600))
        return self._token

    def live_streams(self, logins: list[str]) -> dict[str, Optional[dict]]:
        """login -> stream object if live, else None.  One request for up to 100 logins."""
        if not logins:
            return {}
        for attempt in range(2):
            headers = {"Client-Id": self.client_id, "Authorization": f"Bearer {self.app_token(force=attempt > 0)}"}
            try:
                r = self.http.get(f"{HELIX}/streams", params=[("user_login", l) for l in logins] + [("first", "100")],
                                  headers=headers)
            except httpx.HTTPError as e:
                raise TransientError(f"helix streams: {type(e).__name__}") from None
            if r.status_code == 401 and attempt == 0:
                continue
            if r.status_code == 429 or r.status_code >= 500:
                raise TransientError(f"helix streams HTTP {r.status_code}")
            if r.status_code >= 400:
                raise AuthError("twitch", f"helix streams HTTP {r.status_code}: {r.text[:200]}")
            data = r.json().get("data", [])
            live = {d["user_login"].lower(): d for d in data if d.get("type") == "live"}
            return {l: live.get(l) for l in logins}
        raise AuthError("twitch", "helix rejected a fresh app token")


def has_helix_keys(env: Optional[dict] = None) -> bool:
    env = env if env is not None else os.environ
    return bool(env.get("TWITCH_CLIENT_ID", "").strip() and env.get("TWITCH_CLIENT_SECRET", "").strip())


OFFLINE_MARKER = "No playable streams found"


class StreamlinkLiveChecker:
    """Keyless live check: ``streamlink --json https://www.twitch.tv/<login>``.

    streams present -> live (returns metadata); "No playable streams found" -> offline (None);
    anything else -> TransientError (network, Twitch API change, rate limit).
    """

    def __init__(self, timeout_s: int = 45, binary: str = "streamlink", extra_args: Optional[list[str]] = None,
                 runner: Callable[..., subprocess.CompletedProcess] = subprocess.run):
        self.timeout_s = timeout_s
        self.binary = binary
        self.extra_args = list(extra_args or [])
        self.runner = runner

    def check(self, login: str) -> Optional[dict]:
        from ..proc import tool

        binary = tool(self.binary) if "/" not in self.binary else self.binary
        cmd = [binary, "--json", "--loglevel", "warning", *self.extra_args, f"https://www.twitch.tv/{login}"]
        try:
            res = self.runner(cmd, capture_output=True, timeout=self.timeout_s)
        except FileNotFoundError:
            raise TransientError("streamlink not installed") from None
        except subprocess.TimeoutExpired:
            raise TransientError(f"streamlink check for {login} timed out") from None
        out = (res.stdout or b"").decode("utf-8", "replace").strip()
        try:
            data = json.loads(out) if out else {}
        except ValueError:
            data = {}
        if data.get("streams"):
            meta = data.get("metadata") or {}
            return {"title": meta.get("title"), "category": meta.get("category"), "author": meta.get("author"),
                    "streams": sorted(data["streams"])}
        err = data.get("error") or (res.stderr or b"").decode("utf-8", "replace").strip()[-300:] or f"exit {res.returncode}"
        if OFFLINE_MARKER in err:
            return None
        raise TransientError(f"streamlink {login}: {err[:300]}")
