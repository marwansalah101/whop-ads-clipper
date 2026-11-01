"""CLI entry point: ``python -m clipper <command>``."""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

from .config import ConfigError, ConfigManager, default_config_path
from .db import Database
from .logging_setup import setup_logging

log = logging.getLogger("clipper")


def _load_env() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:  # pragma: no cover
        return
    load_dotenv(Path.cwd() / ".env", override=False)


def _init(service: str, config: str):
    _load_env()
    try:
        cfgm = ConfigManager(config)
    except ConfigError as e:
        print(f"FATAL: {e}", file=sys.stderr)
        sys.exit(2)
    cfg = cfgm.get()
    setup_logging(service, cfg.data_dir / "logs", max_mb=cfg.ops.log_max_mb, backups=cfg.ops.log_backups)
    db = Database(cfg.data_dir / "clipper.db")
    db.sync_campaigns(cfg.campaigns)
    return cfgm, db


def cmd_worker(args) -> int:
    from .worker import Worker

    cfgm, db = _init("worker", args.config)
    Worker(cfgm, db).run_forever()
    return 0


def cmd_capture(args) -> int:
    from .capture.live import CaptureService

    cfgm, db = _init("capture", args.config)
    return CaptureService.from_env(cfgm, db).run_forever()


def cmd_poster(args) -> int:
    from .poster import Poster

    cfgm, db = _init("poster", args.config)
    return Poster.from_env(cfgm, db).run_forever()


def cmd_bot(args) -> int:
    from .bot import Bot

    cfgm, db = _init("bot", args.config)
    return Bot.from_env(cfgm, db).run_forever()


def cmd_check(args) -> int:
    """Validate config + every enabled platform token. Exit non-zero on any failure."""
    from .auth.validate import validate_all

    cfgm, db = _init("check", args.config)
    results = validate_all(cfgm.get(), db, refresh=True)
    bad = 0
    for r in results:
        print(f"{'OK  ' if r.ok else 'FAIL'} {r.name:<10} {r.detail}")
        bad += 0 if r.ok else 1
    return 1 if bad else 0


def cmd_check_config(args) -> int:
    try:
        cfg = ConfigManager(args.config).get()
    except ConfigError as e:
        print(e, file=sys.stderr)
        return 2
    print(f"config OK: {len(cfg.campaigns)} campaign(s), {len(cfg.active_campaigns())} active")
    return 0


def cmd_bench(args) -> int:
    """Measure transcription and render speed on this machine with synthetic media."""
    import subprocess
    import tempfile

    from .render import RenderJob, render
    from .transcribe import WhisperTranscriber, transcribe_media

    cfgm, _db = _init("bench", args.config)
    cfg = cfgm.get()
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "bench.mp4"
        subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                        "testsrc2=size=1920x1080:rate=30:duration=60", "-f", "lavfi", "-i",
                        "sine=frequency=300:duration=60", "-c:v", "libx264", "-preset", "ultrafast",
                        "-c:a", "aac", "-shortest", str(src)], check=True)
        t0 = time.time()
        render(RenderJob(str(src), 0, 45, str(Path(td) / "out.mp4"), layout="blur_fit", hook="Benchmark hook"), cfg.render)
        t_render = time.time() - t0
        print(f"render 45s blur_fit 1080x1920: {t_render:.1f}s wall ({45 / t_render:.2f}x realtime)")
        if not args.skip_whisper:
            tr = WhisperTranscriber(cfg.transcribe, download_root=str(cfg.data_dir / "models"))
            t0 = time.time()
            transcribe_media(tr, src)
            t_load = time.time() - t0
            t0 = time.time()
            transcribe_media(tr, src)
            t_tr = time.time() - t0
            print(f"whisper {cfg.transcribe.model}: first call (incl. load) {t_load:.1f}s, 60s audio {t_tr:.1f}s ({60 / t_tr:.1f}x realtime)")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="clipper")
    p.add_argument("-c", "--config", default=str(default_config_path()))
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("worker", help="detect/transcribe/select/render loop").set_defaults(fn=cmd_worker)
    sub.add_parser("capture", help="live Twitch capture loop").set_defaults(fn=cmd_capture)
    sub.add_parser("poster", help="platform posting + tracking loop").set_defaults(fn=cmd_poster)
    sub.add_parser("bot", help="Telegram bot, digest, alerts, ops checks").set_defaults(fn=cmd_bot)
    sub.add_parser("check", help="validate config and all tokens").set_defaults(fn=cmd_check)
    sub.add_parser("check-config", help="validate config.yaml only").set_defaults(fn=cmd_check_config)
    b = sub.add_parser("bench", help="measure render + whisper speed")
    b.add_argument("--skip-whisper", action="store_true")
    b.set_defaults(fn=cmd_bench)
    args = p.parse_args(argv)
    return int(args.fn(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
