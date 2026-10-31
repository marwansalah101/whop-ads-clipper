"""Twitch Helix (live status) client with app-access-token handling."""
from __future__ import annotations

import logging
import os
import time
from typing import Optional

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
