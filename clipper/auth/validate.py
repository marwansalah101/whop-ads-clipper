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

            from .instagram import describe

            ig, _ = build_instagram(cfg, db)
            ok, detail = describe(ig.auth, cfg.platforms.instagram.api_version)
            out.append(CheckResult("instagram", ok, detail))
        except TransientError as e:
            out.append(CheckResult("instagram", False, f"could not reach the Graph API: {e}"))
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
    # llm chain
    out += check_llm(cfg)
    return out


def check_llm(cfg: AppConfig, runner=None) -> list[CheckResult]:
    import subprocess

    from ..select.codex_exec import smoke_test
    from ..select.runner import anthropic_allowed

    run = runner or subprocess.run
    res: list[CheckResult] = []
    for name in cfg.llm.chain:
        if name == "codex_exec":
            sm = smoke_test(cfg.llm.codex, runner=run)
            res.append(CheckResult("codex", sm.ok, sm.detail))
        elif name == "anthropic_api":
            ok, why = anthropic_allowed(cfg)
            res.append(CheckResult("anthropic", True, f"in chain ({why})" if ok else f"skipped: {why}"))
    res.append(CheckResult("llm chain", True, " -> ".join(cfg.llm.chain)))
    return res
