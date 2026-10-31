import json

import httpx
import pytest

from clipper.auth.telegram import capture_chat_id, owner_chat_id
from clipper.errors import AuthError, TransientError
from clipper.logging_setup import redact
from clipper.telegram_api import TelegramClient


def client(handler):
    return TelegramClient("123456:SECRETTOKEN", http=httpx.Client(transport=httpx.MockTransport(handler)))


def test_send_message_with_buttons_and_redaction():
    seen = {}

    def h(req):
        seen["url"] = str(req.url)
        seen["body"] = req.content.decode()
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 9}})

    c = client(h)
    assert c.send_message(1, "hi", [[{"text": "x", "callback_data": "sub:1"}]]) == 9
    assert "sendMessage" in seen["url"] and "inline_keyboard" in httpx.QueryParams(seen["body"])["reply_markup"]
    assert "SECRETTOKEN" not in redact(f"GET {seen['url']}")


def test_errors_classified():
    c = client(lambda r: httpx.Response(401, json={"ok": False, "description": "Unauthorized"}))
    with pytest.raises(AuthError):
        c.get_me()
    c = client(lambda r: httpx.Response(429, json={"ok": False, "description": "Too Many", "parameters": {"retry_after": 7}}))
    with pytest.raises(TransientError) as e:
        c.send_message(1, "x")
    assert e.value.retry_after == 7


def test_capture_chat_id(tmp_path):
    calls = {"n": 0}

    def h(req):
        method = req.url.path.rsplit("/", 1)[1]
        if method == "getMe":
            return httpx.Response(200, json={"ok": True, "result": {"username": "bot"}})
        if method == "getUpdates":
            calls["n"] += 1
            if calls["n"] == 1:
                return httpx.Response(200, json={"ok": True, "result": []})
            return httpx.Response(200, json={"ok": True, "result": [
                {"update_id": 5, "message": {"chat": {"id": 4242, "type": "private"}, "from": {"username": "me"}, "text": "hi"}}]})
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 1}})

    assert capture_chat_id(client(h), tmp_path, timeout_s=5, printer=lambda *a: None) == 4242
    assert owner_chat_id(tmp_path) == 4242
