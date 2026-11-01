"""``python -m clipper.auth {youtube|instagram|telegram|check}``"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from ..config import ConfigError, load_config


def _env() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv(Path.cwd() / ".env", override=False)
    except ImportError:  # pragma: no cover
        pass


def _tokens_dir(args) -> Path:
    if args.tokens_dir:
        return Path(args.tokens_dir)
    try:
        return load_config(args.config).tokens_dir
    except ConfigError:
        return Path("tokens")


def main(argv: list[str] | None = None) -> int:
    _env()
    p = argparse.ArgumentParser(prog="python -m clipper.auth")
    p.add_argument("-c", "--config", default=os.environ.get("CLIPPER_CONFIG", "config.yaml"))
    p.add_argument("--tokens-dir", default=None, help="override tokens directory (default: from config, else ./tokens)")
    sub = p.add_subparsers(dest="cmd", required=True)
    yt = sub.add_parser("youtube", help="browser OAuth on THIS machine (laptop); writes tokens/youtube.json")
    yt.add_argument("--client-secrets", default="client_secret.json", help="OAuth client JSON (Desktop app) from Google Cloud")
    yt.add_argument("--port", type=int, default=0)
    ig = sub.add_parser("instagram", help="store a Meta Unified-login token (or legacy Instagram-Login token)")
    g = ig.add_mutually_exclusive_group()
    g.add_argument("--token", help="system-user or user token from the Meta app dashboard (graph.facebook.com)")
    g.add_argument("--short-token", help="short-lived user token (e.g. from the Meta app dashboard)")
    g.add_argument("--code", help="authorization code / full redirect URL from the OAuth consent")
    ig.add_argument("--ig-user-id", help="Instagram professional account id (discovered automatically if omitted)")
    ig.add_argument("--refresh", action="store_true", help="legacy Instagram-Login tokens only: refresh now")
    tg = sub.add_parser("telegram", help="link the owner chat: send any message to the bot")
    tg.add_argument("--timeout", type=int, default=300)
    sub.add_parser("check", help="validate all credentials (same as python -m clipper check)")
    args = p.parse_args(argv)
    tokens = _tokens_dir(args)

    if args.cmd == "youtube":
        from .youtube import run_local_flow

        if not Path(args.client_secrets).is_file():
            print(f"client secrets file not found: {args.client_secrets}\n"
                  "Create an OAuth client ID of type 'Desktop app' in Google Cloud Console and download it.", file=sys.stderr)
            return 2
        out = run_local_flow(args.client_secrets, tokens, port=args.port)
        print(f"Saved {out}. Copy it to the server: scp {out} <server>:~/clipper/tokens/youtube.json")
        return 0
    if args.cmd == "instagram":
        from .instagram import cli_instagram

        api_version = "v23.0"
        try:
            api_version = load_config(args.config).platforms.instagram.api_version
        except ConfigError:
            pass
        return cli_instagram(tokens, short_token=args.short_token, code=args.code, refresh=args.refresh,
                             token=args.token, ig_user_id=args.ig_user_id, version=api_version)
    if args.cmd == "telegram":
        from ..telegram_api import TelegramClient
        from .telegram import capture_chat_id

        capture_chat_id(TelegramClient(os.environ.get("TELEGRAM_BOT_TOKEN", "")), tokens, timeout_s=args.timeout)
        return 0
    if args.cmd == "check":
        from ..__main__ import main as clipper_main

        return clipper_main(["-c", args.config, "check"])
    return 1


if __name__ == "__main__":
    sys.exit(main())
