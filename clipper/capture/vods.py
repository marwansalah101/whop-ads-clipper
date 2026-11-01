"""Past broadcasts (VODs) for a channel: Helix when keys exist, otherwise yt-dlp (keyless)."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from dataclasses import dataclass
from typing import Callable, Optional

import httpx

from ..errors import AuthError, TransientError
from .twitch import HELIX, HelixClient


@dataclass
class Vod:
    id: str          # "v123456"
    url: str
    title: str
    duration_s: Optional[float] = None
    view_count: Optional[int] = None
    created_at: Optional[str] = None


_DUR = re.compile(r"(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s)?")


def parse_helix_duration(s: str) -> Optional[float]:
    m = _DUR.fullmatch(s or "")
    if not m or not any(m.groups()):
        return None
    h, mi, se = (int(x) if x else 0 for x in m.groups())
    return float(h * 3600 + mi * 60 + se)


class ChannelNotFound(Exception):
    pass


def vods_ytdlp(login: str, limit: int = 10, runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
               timeout_s: int = 120) -> list[Vod]:
    from ..proc import tool

    binary = tool("yt-dlp")
    url = f"https://www.twitch.tv/{login}/videos?filter=archives&sort=time"
    cmd = [binary, "--flat-playlist", "-J", "--playlist-end", str(limit), "--no-warnings", url]
    try:
        res = runner(cmd, capture_output=True, timeout=timeout_s)
    except FileNotFoundError:
        raise TransientError("yt-dlp not installed") from None
    except subprocess.TimeoutExpired:
        raise TransientError("yt-dlp VOD lookup timed out") from None
    if res.returncode != 0:
        err = (res.stderr or b"").decode("utf-8", "replace").strip()
        if "does not exist" in err or "not found" in err.lower():
            raise ChannelNotFound(f"twitch channel {login!r} does not exist")
        raise TransientError(f"yt-dlp VOD lookup failed: {err[-300:]}")
    data = json.loads(res.stdout or b"{}")
    out = []
    for e in (data.get("entries") or [])[:limit]:
        if not e or not e.get("id"):
            continue
        out.append(Vod(str(e["id"]), e.get("url") or f"https://www.twitch.tv/videos/{str(e['id']).lstrip('v')}",
                       e.get("title") or "", e.get("duration"), e.get("view_count")))
    return out


def vods_helix(helix: HelixClient, login: str, limit: int = 10) -> list[Vod]:
    def get(path: str, params) -> dict:
        for attempt in range(2):
            headers = {"Client-Id": helix.client_id, "Authorization": f"Bearer {helix.app_token(force=attempt > 0)}"}
            try:
                r = helix.http.get(f"{HELIX}/{path}", params=params, headers=headers)
            except httpx.HTTPError as e:
                raise TransientError(f"helix {path}: {type(e).__name__}") from None
            if r.status_code == 401 and attempt == 0:
                continue
            if r.status_code == 429 or r.status_code >= 500:
                raise TransientError(f"helix {path} HTTP {r.status_code}")
            if r.status_code >= 400:
                raise AuthError("twitch", f"helix {path} HTTP {r.status_code}")
            return r.json()
        raise AuthError("twitch", "helix rejected a fresh app token")

    users = get("users", {"login": login}).get("data", [])
    if not users:
        raise ChannelNotFound(f"twitch channel {login!r} does not exist")
    vids = get("videos", {"user_id": users[0]["id"], "type": "archive", "first": str(limit)}).get("data", [])
    return [Vod(f"v{v['id']}", v.get("url") or f"https://www.twitch.tv/videos/{v['id']}", v.get("title") or "",
                parse_helix_duration(v.get("duration", "")), v.get("view_count"), v.get("created_at")) for v in vids]


def list_vods(login: str, limit: int = 10, helix: Optional[HelixClient] = None, **kw) -> list[Vod]:
    """Helix when keys are configured, else yt-dlp. Raises ChannelNotFound / TransientError / AuthError."""
    if helix is not None:
        return vods_helix(helix, login, limit)
    return vods_ytdlp(login, limit, **kw)
