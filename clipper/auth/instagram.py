"""Instagram API with Instagram Login: token exchange, long-lived token refresh."""
from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any, Optional
from urllib.parse import parse_qs, urlparse

import httpx

from ..errors import AuthError, TransientError
from ..logging_setup import register_secret
from .tokens import load_token, save_token, token_path

log = logging.getLogger(__name__)

TOKEN_NAME = "instagram"
GRAPH = "https://graph.instagram.com"
OAUTH = "https://api.instagram.com/oauth/access_token"
AUTHORIZE = "https://www.instagram.com/oauth/authorize"
SCOPES = "instagram_business_basic,instagram_business_content_publish,instagram_business_manage_insights"
REFRESH_EVERY_S = 30 * 86400
MIN_AGE_FOR_REFRESH_S = 24 * 3600


def _check(r: httpx.Response, what: str) -> dict:
    try:
        body = r.json()
    except ValueError:
        raise TransientError(f"instagram {what}: HTTP {r.status_code} non-JSON") from None
    if r.status_code >= 500:
        raise TransientError(f"instagram {what}: HTTP {r.status_code}")
    err = body.get("error") if isinstance(body, dict) else None
    if err or r.status_code >= 400:
        err = err or {}
        msg = err.get("message") if isinstance(err, dict) else str(err)
        code = err.get("code") if isinstance(err, dict) else None
        if code in (190, 102) or r.status_code == 401:
            raise AuthError("instagram", f"{what}: {msg}")
        if code in (4, 9, 17, 32, 613, 2) or r.status_code == 429:
            raise TransientError(f"instagram {what} rate limited: {msg}", retry_after=3600)
        raise RuntimeError(f"instagram {what} failed: HTTP {r.status_code} code {code}: {msg}")
    return body


class InstagramAuth:
    def __init__(self, tokens_dir: str | Path, http: Optional[httpx.Client] = None):
        self.tokens_dir = Path(tokens_dir)
        self.http = http or httpx.Client(timeout=30)

    def exists(self) -> bool:
        return token_path(self.tokens_dir, TOKEN_NAME).is_file()

    def data(self) -> dict[str, Any]:
        d = load_token(self.tokens_dir, TOKEN_NAME)
        if not d or not d.get("access_token"):
            raise AuthError("instagram", f"missing {token_path(self.tokens_dir, TOKEN_NAME)}; run `python -m clipper.auth instagram`")
        return d

    @property
    def token(self) -> str:
        return self.data()["access_token"]

    @property
    def user_id(self) -> str:
        return str(self.data()["user_id"])

    def needs_refresh(self, now: Optional[float] = None) -> bool:
        now = now or time.time()
        d = self.data()
        refreshed = float(d.get("refreshed_at", 0))
        expires = float(d.get("expires_at", 0))
        if now - refreshed < MIN_AGE_FOR_REFRESH_S:
            return False
        return now - refreshed >= REFRESH_EVERY_S or (expires and expires - now < 10 * 86400)

    def refresh(self, now: Optional[float] = None) -> dict[str, Any]:
        now = now or time.time()
        d = self.data()
        try:
            r = self.http.get(f"{GRAPH}/refresh_access_token",
                              params={"grant_type": "ig_refresh_token", "access_token": d["access_token"]})
        except httpx.HTTPError as e:
            raise TransientError(f"instagram refresh network error: {type(e).__name__}") from None
        body = _check(r, "token refresh")
        d.update(access_token=body["access_token"], expires_at=now + int(body.get("expires_in", 60 * 86400)), refreshed_at=now)
        save_token(self.tokens_dir, TOKEN_NAME, d)
        log.info("instagram long-lived token refreshed")
        return d

    def save_long_lived(self, long_token: str, expires_in: int, now: Optional[float] = None) -> dict[str, Any]:
        now = now or time.time()
        register_secret(long_token)
        try:
            me = _check(self.http.get(f"{GRAPH}/me", params={"fields": "user_id,username", "access_token": long_token}), "me")
        except httpx.HTTPError as e:
            raise TransientError(f"instagram /me network error: {e}") from None
        d = {"access_token": long_token, "user_id": str(me.get("user_id") or me.get("id")), "username": me.get("username"),
             "expires_at": now + expires_in, "refreshed_at": now}
        save_token(self.tokens_dir, TOKEN_NAME, d)
        return d

    def exchange_short(self, short_token: str, app_secret: str) -> dict[str, Any]:
        register_secret(short_token)
        r = self.http.get(f"{GRAPH}/access_token",
                          params={"grant_type": "ig_exchange_token", "client_secret": app_secret, "access_token": short_token})
        body = _check(r, "long-lived exchange")
        return self.save_long_lived(body["access_token"], int(body.get("expires_in", 60 * 86400)))

    def exchange_code(self, code: str, app_id: str, app_secret: str, redirect_uri: str) -> dict[str, Any]:
        r = self.http.post(OAUTH, data={"client_id": app_id, "client_secret": app_secret, "grant_type": "authorization_code",
                                        "redirect_uri": redirect_uri, "code": code})
        body = _check(r, "code exchange")
        if isinstance(body.get("data"), list) and body["data"]:
            body = body["data"][0]
        return self.exchange_short(body["access_token"], app_secret)


def authorize_url(app_id: str, redirect_uri: str) -> str:
    q = httpx.QueryParams({"client_id": app_id, "redirect_uri": redirect_uri, "response_type": "code", "scope": SCOPES,
                           "enable_fb_login": "0", "force_authentication": "1"})
    return f"{AUTHORIZE}?{q}"


def _code_from(value: str) -> str:
    if value.startswith("http"):
        qs = parse_qs(urlparse(value).query)
        value = (qs.get("code") or [""])[0]
    return value.split("#")[0].strip()


def cli_instagram(tokens_dir: Path, short_token: Optional[str] = None, code: Optional[str] = None, refresh: bool = False,
                  http: Optional[httpx.Client] = None, printer=print, reader=input) -> int:
    auth = InstagramAuth(tokens_dir, http)
    if refresh:
        d = auth.refresh()
        printer(f"Refreshed; expires {time.strftime('%Y-%m-%d', time.gmtime(d['expires_at']))}")
        return 0
    app_secret = os.environ.get("IG_APP_SECRET", "")
    if not app_secret:
        printer("IG_APP_SECRET is not set in .env")
        return 2
    if short_token:
        d = auth.exchange_short(short_token, app_secret)
    else:
        app_id = os.environ.get("IG_APP_ID", "")
        redirect = os.environ.get("IG_REDIRECT_URI", "")
        if not app_id or not redirect:
            printer("Set IG_APP_ID and IG_REDIRECT_URI in .env (or pass --short-token).")
            return 2
        if not code:
            printer("Open this URL, approve, then paste the full URL you were redirected to:\n" + authorize_url(app_id, redirect))
            code = reader("> ")
        d = auth.exchange_code(_code_from(code), app_id, app_secret, redirect)
    printer(f"Saved long-lived token for @{d.get('username')} (user {d['user_id']}) to {token_path(tokens_dir, TOKEN_NAME)}")
    return 0
