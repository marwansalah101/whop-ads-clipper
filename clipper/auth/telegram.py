"""Telegram: capture the owner's chat_id from the first message sent to the bot."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

from ..errors import AuthError
from ..telegram_api import TelegramClient
from .tokens import load_token, save_token

TOKEN_NAME = "telegram"


def capture_chat_id(client: TelegramClient, tokens_dir: str | Path, timeout_s: float = 300,
                    printer=print) -> int:
    me = client.get_me()
    printer(f"Bot @{me.get('username')} is ready. Send it any message from YOUR Telegram account now...")
    # skip anything sent before we started
    pending = client.get_updates(None, timeout=0)
    offset = (pending[-1]["update_id"] + 1) if pending else None
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        for upd in client.get_updates(offset, timeout=20):
            offset = upd["update_id"] + 1
            msg = upd.get("message")
            if msg and msg.get("chat", {}).get("type") == "private":
                chat_id = int(msg["chat"]["id"])
                user = msg.get("from", {})
                save_token(tokens_dir, TOKEN_NAME, {"chat_id": chat_id, "username": user.get("username"),
                                                    "linked_at": time.time()})
                client.get_updates(offset, timeout=0)  # acknowledge
                client.send_message(chat_id, "✅ clipper linked. Alerts, handoffs and the 09:00 digest will arrive here.")
                printer(f"Saved owner chat_id {chat_id} to {Path(tokens_dir) / 'telegram.json'}")
                return chat_id
    raise AuthError("telegram", "no private message received before timeout")


def owner_chat_id(tokens_dir: str | Path) -> Optional[int]:
    data = load_token(tokens_dir, TOKEN_NAME)
    return int(data["chat_id"]) if data and data.get("chat_id") else None
