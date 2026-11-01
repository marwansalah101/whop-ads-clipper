"""Minimal Telegram Bot API client (httpx). Only the bot service polls updates."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional

import httpx

from .errors import AuthError, TransientError
from .logging_setup import register_secret

log = logging.getLogger(__name__)

MAX_TEXT = 4096
MAX_CAPTION = 1024
MAX_DOWNLOAD = 20 * 1024 * 1024  # Bot API getFile limit


class TelegramClient:
    def __init__(self, token: str, http: Optional[httpx.Client] = None, base_url: str = "https://api.telegram.org"):
        if not token:
            raise AuthError("telegram", "TELEGRAM_BOT_TOKEN is not set")
        register_secret(token)
        self.token = token
        self.http = http or httpx.Client(timeout=httpx.Timeout(30, read=70))
        self.base = f"{base_url}/bot{token}"
        self.file_base = f"{base_url}/file/bot{token}"

    def _call(self, method: str, data: Optional[dict] = None, files: Optional[dict] = None, timeout: Optional[float] = None) -> Any:
        try:
            r = self.http.post(f"{self.base}/{method}", data=data, files=files,
                               timeout=timeout if timeout is not None else httpx.USE_CLIENT_DEFAULT)
        except httpx.HTTPError as e:
            raise TransientError(f"telegram {method}: {type(e).__name__}") from None
        try:
            body = r.json()
        except ValueError:
            raise TransientError(f"telegram {method}: HTTP {r.status_code} non-JSON")
        if body.get("ok"):
            return body.get("result")
        desc = body.get("description", "")
        if r.status_code in (401, 404) and method == "getMe":
            raise AuthError("telegram", f"bot token rejected: {desc}")
        if r.status_code == 401:
            raise AuthError("telegram", desc)
        if r.status_code == 429 or r.status_code >= 500:
            retry = (body.get("parameters") or {}).get("retry_after")
            raise TransientError(f"telegram {method}: {desc}", retry_after=retry)
        raise RuntimeError(f"telegram {method} failed: {r.status_code} {desc}")

    @staticmethod
    def _markup(buttons: Optional[list[list[dict[str, str]]]]) -> Optional[str]:
        return json.dumps({"inline_keyboard": buttons}) if buttons else None

    def get_me(self) -> dict:
        return self._call("getMe")

    def get_updates(self, offset: Optional[int], timeout: int = 25) -> list[dict]:
        data = {"timeout": timeout, "allowed_updates": json.dumps(["message", "callback_query"])}
        if offset is not None:
            data["offset"] = offset
        return self._call("getUpdates", data, timeout=timeout + 15) or []

    def send_message(self, chat_id: int | str, text: str, buttons: Optional[list[list[dict[str, str]]]] = None,
                     disable_preview: bool = True) -> int:
        data: dict[str, Any] = {"chat_id": chat_id, "text": text[:MAX_TEXT], "disable_web_page_preview": disable_preview}
        mk = self._markup(buttons)
        if mk:
            data["reply_markup"] = mk
        return int(self._call("sendMessage", data)["message_id"])

    def send_video(self, chat_id: int | str, path: str | Path, caption: str = "",
                   buttons: Optional[list[list[dict[str, str]]]] = None) -> int:
        data: dict[str, Any] = {"chat_id": chat_id, "caption": caption[:MAX_CAPTION], "supports_streaming": "true"}
        mk = self._markup(buttons)
        if mk:
            data["reply_markup"] = mk
        with open(path, "rb") as fh:
            res = self._call("sendVideo", data, files={"video": (Path(path).name, fh, "video/mp4")}, timeout=300)
        return int(res["message_id"])

    def send_photo(self, chat_id: int | str, path: str | Path, caption: str = "",
                   buttons: Optional[list[list[dict[str, str]]]] = None) -> int:
        data: dict[str, Any] = {"chat_id": chat_id, "caption": caption[:MAX_CAPTION]}
        mk = self._markup(buttons)
        if mk:
            data["reply_markup"] = mk
        with open(path, "rb") as fh:
            res = self._call("sendPhoto", data, files={"photo": (Path(path).name, fh, "image/jpeg")}, timeout=120)
        return int(res["message_id"])

    def download_file(self, file_id: str, dest: str | Path) -> Path:
        """getFile + download (the Bot API serves at most 20 MB per file)."""
        info = self._call("getFile", {"file_id": file_id})
        if (info.get("file_size") or 0) > MAX_DOWNLOAD:
            raise ValueError("file is larger than Telegram's 20 MB bot download limit")
        try:
            r = self.http.get(f"{self.file_base}/{info['file_path']}", timeout=300)
            r.raise_for_status()
        except httpx.HTTPError as e:
            raise TransientError(f"telegram file download: {type(e).__name__}") from None
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(r.content)
        return dest

    def answer_callback(self, callback_id: str, text: str = "") -> None:
        self._call("answerCallbackQuery", {"callback_query_id": callback_id, "text": text})

    def edit_markup(self, chat_id: int | str, message_id: int, buttons: Optional[list[list[dict[str, str]]]]) -> None:
        data: dict[str, Any] = {"chat_id": chat_id, "message_id": message_id,
                                "reply_markup": self._markup(buttons) or json.dumps({"inline_keyboard": []})}
        self._call("editMessageReplyMarkup", data)
