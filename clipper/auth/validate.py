"""Startup / on-demand credential validation."""
from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..config import AppConfig
from ..db import Database
from ..errors import AuthError, TransientError


@dataclass
class CheckResult:
    name: str
    ok: bool
    detail: str


def validate_publisher(platform: str, pub: Any) -> tuple[bool, str]:
    """(ok, detail). Network trouble is not an auth failure, so it does not pause the queue."""
    try:
        who = pub.whoami()
        return True, f"authenticated as {who}"
    except AuthError as e:
        return False, str(e)
    except TransientError as e:
        return True, f"could not reach API ({e}); not pausing"
    except Exception as e:  # unexpected API shape etc.
        return False, f"{type(e).__name__}: {e}"


def validate_all(cfg: AppConfig, db: Database, refresh: bool = True) -> list[CheckResult]:
    out: list[CheckResult] = []
    # telegram
    try:
        from ..telegram_api import TelegramClient
        from .telegram import owner_chat_id

        me = TelegramClient(os.environ.get("TELEGRAM_BOT_TOKEN", "")).get_me()
        chat = owner_chat_id(cfg.tokens_dir)
        out.append(CheckResult("telegram", chat is not None,
                               f"bot @{me.get('username')}, owner chat {'linked' if chat else 'NOT linked: run python -m clipper.auth telegram'}"))
    except Exception as e:
        out.append(CheckResult("telegram", False, str(e)))
    # youtube
    if cfg.platforms.youtube.enabled:
        from ..post.youtube import YouTubePublisher
        from .youtube import YouTubeAuth

        ok, detail = validate_publisher("youtube", YouTubePublisher(YouTubeAuth(cfg.tokens_dir), cfg.platforms.youtube))
        out.append(CheckResult("youtube", ok, detail))
    # instagram
    if cfg.platforms.instagram.enabled:
        try:
            from ..post.instagram import build_instagram

            ig, _ = build_instagram(cfg, db)
            ok, detail = validate_publisher("instagram", ig)
            out.append(CheckResult("instagram", ok, detail))
        except AuthError as e:
            out.append(CheckResult("instagram", False, str(e)))
    # twitch (only if live campaigns exist)
    if cfg.active_campaigns("live_twitch"):
        try:
            from ..capture.twitch import HelixClient

            HelixClient.from_env().app_token(force=True)
            out.append(CheckResult("twitch", True, "app access token OK"))
        except Exception as e:
            out.append(CheckResult("twitch", False, str(e)))
        for b in ("streamlink", "ffmpeg"):
            out.append(CheckResult(b, shutil.which(b) is not None, shutil.which(b) or "not on PATH"))
    # llm
    if cfg.llm.provider == "codex_exec":
        binary = shutil.which(cfg.llm.codex.binary)
        auth_file = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex")) / "auth.json"
        out.append(CheckResult("codex", bool(binary) and auth_file.is_file(),
                               f"binary {binary or 'missing'}, auth.json {'present' if auth_file.is_file() else 'missing'}"))
    elif cfg.llm.provider == "anthropic_api":
        out.append(CheckResult("anthropic", bool(os.environ.get("ANTHROPIC_API_KEY")), "ANTHROPIC_API_KEY set"
                               if os.environ.get("ANTHROPIC_API_KEY") else "ANTHROPIC_API_KEY missing"))
    return out
