"""Instagram credentials.

Primary: a Meta "Unified login" token (system user or user) used against
graph.facebook.com/{version}/{ig_user_id}/... -- verified with debug_token.
Fallback (only when tokens/instagram.json says host=graph.instagram.com, or a legacy file
without a host): Instagram API with Instagram Login, long-lived token refreshed every 30 days.
"""
from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional
from urllib.parse import parse_qs, urlparse

import httpx

from ..errors import AuthError, TransientError
from ..logging_setup import register_secret
from .tokens import load_token, save_token, token_path

log = logging.getLogger(__name__)

TOKEN_NAME = "instagram"
HOST_FB = "graph.facebook.com"
HOST_IG = "graph.instagram.com"
GRAPH = f"https://{HOST_IG}"
FB_GRAPH = f"https://{HOST_FB}"
DEFAULT_VERSION = "v23.0"
REQUIRED_SCOPES = ("instagram_content_publish", "instagram_manage_insights")
RECOMMENDED_SCOPES = ("instagram_basic", "pages_show_list", "pages_read_engagement")
ACCEPTED_TOKEN_TYPES = ("SYSTEM_USER", "USER")
EXPIRY_ALERT_S = 7 * 86400
OAUTH = "https://api.instagram.com/oauth/access_token"
AUTHORIZE = "https://www.instagram.com/oauth/authorize"
SCOPES = "instagram_business_basic,instagram_business_content_publish,instagram_business_manage_insights"
REFRESH_EVERY_S = 30 * 86400
MIN_AGE_FOR_REFRESH_S = 24 * 3600


class GraphError(RuntimeError):
    """Non-auth, non-transient Graph API error with Meta's code/subcode."""

    def __init__(self, message: str, code=None, subcode=None, api_message: str = ""):
        super().__init__(message)
        self.code = code
        self.subcode = subcode
        self.api_message = api_message

    @property
    def object_missing(self) -> bool:
        m = self.api_message.lower()
        return self.subcode == 33 or "does not exist" in m or "cannot be loaded due to missing permissions" in m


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
        sub = err.get("error_subcode") if isinstance(err, dict) else None
        raise GraphError(f"instagram {what} failed: HTTP {r.status_code} code {code}: {msg}", code, sub, msg or "")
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
    def host(self) -> str:
        """graph.facebook.com for Unified-login tokens; legacy files without a host are Instagram-Login tokens."""
        return self.data().get("host") or HOST_IG

    @property
    def is_unified(self) -> bool:
        return self.host == HOST_FB

    @property
    def user_id(self) -> str:
        d = self.data()
        return str(d.get("ig_user_id") or d["user_id"])

    ig_user_id = user_id

    def base(self, version: str = DEFAULT_VERSION) -> str:
        return f"https://{self.host}/{version}"

    @property
    def expires_at(self) -> float:
        return float(self.data().get("expires_at") or 0)

    def needs_refresh(self, now: Optional[float] = None) -> bool:
        if self.is_unified:
            return False  # system-user / Unified tokens are regenerated in the Meta dashboard, not refreshed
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
        d = {"access_token": long_token, "host": HOST_IG, "user_id": str(me.get("user_id") or me.get("id")),
             "username": me.get("username"), "expires_at": now + expires_in, "refreshed_at": now}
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


# --------------------------------------------------------------------- Unified login (graph.facebook.com)
def meta_app_credentials() -> tuple[str, str]:
    """Meta app id/secret for debug_token (META_APP_* preferred, IG_APP_* accepted)."""
    app_id = os.environ.get("META_APP_ID") or os.environ.get("IG_APP_ID", "")
    secret = os.environ.get("META_APP_SECRET") or os.environ.get("IG_APP_SECRET", "")
    return app_id, secret


@dataclass
class TokenInfo:
    is_valid: bool
    type: str
    app_id: str
    expires_at: float
    data_access_expires_at: float
    scopes: list[str] = field(default_factory=list)
    user_id: Optional[str] = None

    @property
    def missing_scopes(self) -> list[str]:
        return [s for s in REQUIRED_SCOPES if s not in self.scopes]

    @property
    def missing_recommended(self) -> list[str]:
        return [s for s in RECOMMENDED_SCOPES if s not in self.scopes]


def _get(http: httpx.Client, url: str, what: str, **params: Any) -> dict:
    try:
        return _check(http.get(url, params=params, timeout=30), what)
    except httpx.HTTPError as e:
        raise TransientError(f"instagram {what}: {type(e).__name__}") from None


def debug_token(http: httpx.Client, token: str, app_id: str, app_secret: str, version: str = DEFAULT_VERSION) -> TokenInfo:
    if not app_id or not app_secret:
        raise AuthError("instagram", "META_APP_ID/META_APP_SECRET (or IG_APP_ID/IG_APP_SECRET) must be set in .env for debug_token")
    register_secret(app_secret)
    body = _get(http, f"{FB_GRAPH}/{version}/debug_token", "debug_token", input_token=token,
                access_token=f"{app_id}|{app_secret}")
    d = body.get("data") or {}
    return TokenInfo(is_valid=bool(d.get("is_valid")), type=str(d.get("type", "")).upper(), app_id=str(d.get("app_id", "")),
                     expires_at=float(d.get("expires_at") or 0), data_access_expires_at=float(d.get("data_access_expires_at") or 0),
                     scopes=list(d.get("scopes") or []), user_id=d.get("user_id"))


def discover_ig_user(http: httpx.Client, token: str, version: str = DEFAULT_VERSION) -> tuple[str, Optional[str], str]:
    """Find the IG professional account id: me/accounts{instagram_business_account}, then me/instagram_accounts,
    then the Business-scoped instagram_accounts edge.  Returns (ig_user_id, username, source)."""
    base = f"{FB_GRAPH}/{version}"
    tried = []
    try:
        pages = _get(http, f"{base}/me/accounts", "me/accounts", access_token=token,
                     fields="name,instagram_business_account{id,username}")
        for page in pages.get("data", []):
            iba = page.get("instagram_business_account")
            if iba and iba.get("id"):
                return str(iba["id"]), iba.get("username"), f"page {page.get('name') or page.get('id')}"
        tried.append("me/accounts: no Page with a linked Instagram professional account")
    except (RuntimeError, TransientError) as e:
        tried.append(f"me/accounts: {e}")
    try:
        accts = _get(http, f"{base}/me/instagram_accounts", "me/instagram_accounts", access_token=token, fields="id,username")
        for a in accts.get("data", []):
            if a.get("id"):
                return str(a["id"]), a.get("username"), "me/instagram_accounts"
        tried.append("me/instagram_accounts: empty")
    except (RuntimeError, TransientError) as e:
        tried.append(f"me/instagram_accounts: {e}")
    try:
        biz = _get(http, f"{base}/me/businesses", "me/businesses", access_token=token, fields="id,name")
        for b in biz.get("data", []):
            accts = _get(http, f"{base}/{b['id']}/instagram_accounts", "business instagram_accounts", access_token=token,
                         fields="id,username")
            for a in accts.get("data", []):
                if a.get("id"):
                    return str(a["id"]), a.get("username"), f"business {b.get('name') or b['id']}"
        tried.append("businesses: no Instagram accounts")
    except (RuntimeError, TransientError) as e:
        tried.append(f"businesses: {e}")
    raise AuthError("instagram", "could not find the Instagram account id (pass --ig-user-id): " + "; ".join(tried))


def ig_username(http: httpx.Client, token: str, ig_user_id: str, version: str = DEFAULT_VERSION) -> Optional[str]:
    return _get(http, f"{FB_GRAPH}/{version}/{ig_user_id}", "ig user", access_token=token, fields="username").get("username")


def fmt_expiry(ts: float) -> str:
    return "never" if not ts else time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(ts))


def setup_unified(tokens_dir: Path, token: str, ig_user_id: Optional[str], http: httpx.Client,
                  version: str = DEFAULT_VERSION, printer=print, now: Optional[float] = None) -> dict[str, Any]:
    now = now or time.time()
    register_secret(token)
    app_id, app_secret = meta_app_credentials()
    info = debug_token(http, token, app_id, app_secret, version)
    if not info.is_valid:
        raise AuthError("instagram", "debug_token says the token is not valid")
    if info.type not in ACCEPTED_TOKEN_TYPES:
        raise AuthError("instagram", f"token type {info.type or '?'} not accepted (need SYSTEM_USER or USER)")
    if info.app_id and app_id and info.app_id != app_id:
        printer(f"WARNING: token belongs to app {info.app_id}, .env app id is {app_id}")
    source = "--ig-user-id"
    username = None
    if not ig_user_id:
        ig_user_id, username, source = discover_ig_user(http, token, version)
    try:
        username = ig_username(http, token, ig_user_id, version) or username
    except (RuntimeError, TransientError) as e:
        printer(f"WARNING: could not read the IG username ({e})")
    d = {"access_token": token, "host": HOST_FB, "ig_user_id": str(ig_user_id), "user_id": str(ig_user_id),
         "username": username, "token_type": info.type, "app_id": info.app_id, "expires_at": info.expires_at,
         "data_access_expires_at": info.data_access_expires_at, "scopes": info.scopes, "verified_at": now}
    save_token(tokens_dir, TOKEN_NAME, d)
    printer(f"Saved {info.type} token for @{username} (IG user {ig_user_id}, found via {source}); "
            f"expires {fmt_expiry(info.expires_at)} -> {token_path(tokens_dir, TOKEN_NAME)}")
    if info.missing_scopes:
        printer("WARNING: missing required scopes: " + ", ".join(info.missing_scopes) + " (publishing/insights will fail)")
    if info.missing_recommended:
        printer("note: also recommended: " + ", ".join(info.missing_recommended))
    return d


def describe(auth: "InstagramAuth", version: str = DEFAULT_VERSION, now: Optional[float] = None) -> tuple[bool, str]:
    """One-line status for `python -m clipper check`."""
    now = now or time.time()
    d = auth.data()
    if not auth.is_unified:
        exp = auth.expires_at
        username = _get(auth.http, f"{GRAPH}/{version}/me", "me", access_token=d["access_token"], fields="username").get("username")
        return True, f"@{username} via Instagram-Login host (legacy fallback), expires {fmt_expiry(exp)}"
    app_id, app_secret = meta_app_credentials()
    info = debug_token(auth.http, d["access_token"], app_id, app_secret, version)
    username = ig_username(auth.http, d["access_token"], auth.ig_user_id, version) if info.is_valid else None
    expiry = fmt_expiry(info.expires_at)
    if info.expires_at and info.expires_at - now < EXPIRY_ALERT_S:
        expiry += " (SOON)"
    missing = info.missing_scopes
    ok = info.is_valid and info.type in ACCEPTED_TOKEN_TYPES and not missing and not (info.expires_at and info.expires_at <= now)
    return ok, (f"@{username or '?'} · token {info.type or '?'}{'' if info.is_valid else ' INVALID'} · expires {expiry} · "
                f"missing scopes: {', '.join(missing) if missing else 'none'}")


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
                  http: Optional[httpx.Client] = None, printer=print, reader=input, token: Optional[str] = None,
                  ig_user_id: Optional[str] = None, version: str = DEFAULT_VERSION) -> int:
    auth = InstagramAuth(tokens_dir, http)
    if token:
        try:
            setup_unified(Path(tokens_dir), token, ig_user_id, auth.http, version=version, printer=printer)
        except AuthError as e:
            printer(f"ERROR: {e}")
            return 2
        return 0
    if refresh:
        if auth.exists() and auth.is_unified:
            printer("Unified-login tokens are not refreshed by API; regenerate in the Meta app dashboard and re-run with --token.")
            return 2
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
