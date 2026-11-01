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
    # twitch (only if live campaigns exist): Helix with keys, otherwise keyless mode
    if cfg.active_campaigns("live_twitch"):
        out += check_twitch(cfg)
    # llm chain
    out += check_whisper(cfg)
    out += check_render(cfg)
    out += check_llm(cfg)
    return out


def check_render(cfg: AppConfig) -> list[CheckResult]:
    """Headline style needs a text font, the colour emoji font and Pillow's raqm layout (ZWJ emoji)."""
    if not any(c.effective_layout() == "headline" for c in cfg.active_campaigns()):
        return []
    from pathlib import Path

    from .. import faces
    from ..headline import EMOJI_FONT_CANDIDATES, TEXT_FONT_CANDIDATES, find_font

    dirs = (Path(cfg.data_dir) / "fonts",)
    text = find_font(cfg.render.headline_font, TEXT_FONT_CANDIDATES, dirs)
    emoji = find_font(cfg.render.emoji_font, EMOJI_FONT_CANDIDATES)
    try:
        from PIL import features

        raqm = bool(features.check("raqm"))
    except ImportError:
        raqm = False
    face = faces.model_path(Path(cfg.data_dir), cfg.render.face_model)
    ok = bool(text and emoji and raqm)
    detail = (f"text font {Path(text).name if text else 'MISSING'}"
              f"{'' if text and 'TikTok' in text else ' (TikTok Sans not installed: run install.sh)'}, "
              f"emoji font {'ok' if emoji else 'MISSING (apt install fonts-noto-color-emoji)'}, "
              f"raqm {'ok' if raqm else 'MISSING (apt install libraqm0)'}, "
              f"face model {'ok' if face else 'missing (reaction zoom centres on the frame)'}")
    return [CheckResult("headline", ok, detail)]


def check_twitch(cfg: AppConfig, vods_fn=None) -> list[CheckResult]:
    from ..capture.twitch import HelixClient, has_helix_keys
    from ..capture.vods import ChannelNotFound, list_vods

    res: list[CheckResult] = []
    helix = None
    if has_helix_keys():
        try:
            helix = HelixClient.from_env()
            helix.app_token(force=True)
            res.append(CheckResult("twitch", True, "Helix API (app access token OK)"))
        except Exception as e:
            res.append(CheckResult("twitch", False, f"Helix keys set but rejected: {e} "
                                                    "(remove TWITCH_CLIENT_ID/SECRET to use keyless mode)"))
            helix = None
    else:
        res.append(CheckResult("twitch", True, f"keyless mode: live status via streamlink --json every "
                                                f"{cfg.live.keyless_poll_interval_s}s, VODs via yt-dlp, chat via anonymous IRC"))
    bins = ["streamlink", "ffmpeg"] + ([] if helix else ["yt-dlp"])
    for b in bins:
        res.append(CheckResult(b, shutil.which(b) is not None, shutil.which(b) or "not on PATH"))
    lookup = vods_fn or (lambda login: list_vods(login, limit=1, helix=helix))
    for camp in cfg.active_campaigns("live_twitch"):
        for login in camp.twitch_source.streamers:
            try:
                vods = lookup(login)
                res.append(CheckResult(f"ch:{login}", True, f"channel exists ({len(vods)} recent VOD{'s' if len(vods) != 1 else ''} found)"))
            except ChannelNotFound as e:
                res.append(CheckResult(f"ch:{login}", False, f"{e}: fix the name in config.yaml"))
            except Exception as e:  # network/transient: don't fail the check on it
                res.append(CheckResult(f"ch:{login}", True, f"could not verify channel ({e})"))
    return res


AV_RANGE = ((18,), (19,))  # requirements.txt: av>=18,<19 (faster-whisper 1.2.1 breaks on av 19)


def _version(pkg: str) -> str | None:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(pkg)
    except PackageNotFoundError:
        return None


def check_av_version(av_version: str | None) -> CheckResult:
    if av_version is None:
        return CheckResult("pyav", False, "av (PyAV) not installed")
    major = tuple(int(x) for x in av_version.split(".")[:1] if x.isdigit())
    ok = AV_RANGE[0] <= major < AV_RANGE[1]
    return CheckResult("pyav", ok, f"av {av_version}" + ("" if ok else " (need >=18,<19: pip install 'av>=18,<19')"))


def check_whisper(cfg: AppConfig, engine: str = "faster_whisper", seconds: float = 2.0) -> list[CheckResult]:
    """Smoke test: transcribe 2 s of generated audio through the real worker path (subprocess job)."""
    import tempfile
    import time

    from .. import media
    from ..transcribe import SubprocessWhisperTranscriber, transcribe_media

    res = [check_av_version(_version("av"))]
    versions = f"faster-whisper {_version('faster-whisper')}, ctranslate2 {_version('ctranslate2')}"
    with tempfile.TemporaryDirectory(prefix="clipper-whisper-check-") as td:
        src = Path(td) / "tone.wav"
        try:
            media.run([media.FFMPEG, "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                       f"sine=frequency=440:duration={seconds}", "-ac", "1", "-ar", "16000", str(src)], timeout=60)
            tr = SubprocessWhisperTranscriber(cfg.transcribe, download_root=str(cfg.data_dir / "models"), engine=engine)
            t0 = time.monotonic()
            segs = transcribe_media(tr, src, workdir=td, chunk_s=cfg.transcribe.chunk_s)
            took = time.monotonic() - t0
        except Exception as e:
            msg = str(e).strip().splitlines()[-1] if str(e).strip() else repr(e)
            res.append(CheckResult("whisper", False, f"{cfg.transcribe.model} smoke test FAILED: {msg[:300]} ({versions})"))
            return res
    peak = f", peak {tr.last_peak_mb:.0f} MB" if tr.last_peak_mb else ""
    res.append(CheckResult("whisper", True, f"{cfg.transcribe.model} {cfg.transcribe.compute_type}: transcribed {seconds:.0f} s "
                                            f"test tone in {took:.1f}s ({len(segs)} segment(s){peak}; {versions})"))
    return res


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
