import socket
import threading
import time

import httpx
import pytest

from clipper.capture.chat import TwitchChat
from clipper.capture.twitch import HelixClient
from clipper.errors import AuthError


class FakeIRCServer:
    """Plain-TCP IRC server: sends a PING, 3 PRIVMSGs, then RECONNECT on the first session."""

    def __init__(self):
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(5)
        self.port = self.sock.getsockname()[1]
        self.sessions = []
        threading.Thread(target=self.serve, daemon=True).start()

    def serve(self):
        while True:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            self.sessions.append([])
            threading.Thread(target=self.handle, args=(conn, len(self.sessions)), daemon=True).start()

    def handle(self, conn, n):
        log = self.sessions[n - 1]
        conn.settimeout(5)
        buf = b""
        while b"JOIN" not in buf:
            buf += conn.recv(4096)
        log.append(buf.decode())
        conn.sendall(b"PING :tmi.twitch.tv\r\n")
        for i in range(3):
            conn.sendall(f":u{i}!u{i}@u{i}.tmi.twitch.tv PRIVMSG #abc :hello {i}\r\n".encode())
        try:
            log.append(conn.recv(4096).decode())
        except socket.timeout:
            pass
        if n == 1:
            conn.sendall(b":tmi.twitch.tv RECONNECT\r\n")
            time.sleep(0.2)
            conn.close()
        else:
            time.sleep(3)
            conn.close()


def test_irc_anonymous_pong_count_and_reconnect():
    srv = FakeIRCServer()
    chat = TwitchChat("ABC", host="127.0.0.1", port=srv.port, tls=False)
    chat.start()
    deadline = time.time() + 10
    while time.time() < deadline and len(chat.messages) < 6:
        time.sleep(0.05)
    chat.stop()
    assert len(srv.sessions) >= 2  # reconnected after RECONNECT
    hello = srv.sessions[0][0]
    assert "NICK justinfan" in hello and "JOIN #abc" in hello
    assert "PONG :tmi.twitch.tv" in srv.sessions[0][1]
    assert len(chat.drain()) >= 6 and chat.reconnects >= 1


def test_irc_backoff_on_refused():
    attempts = []

    def connect(host, port, tls):
        attempts.append(time.time())
        raise ConnectionRefusedError("nope")

    chat = TwitchChat("abc", connect=connect)
    chat.start()
    time.sleep(2.5)
    chat.stop()
    assert 2 <= len(attempts) <= 4  # ~1s, ~2s backoff, not a hot loop


def test_helix_token_and_live_status():
    calls = {"token": 0, "streams": 0}

    def h(req):
        if req.url.host == "id.twitch.tv":
            calls["token"] += 1
            return httpx.Response(200, json={"access_token": f"apptoken{calls['token']}", "expires_in": 5000})
        calls["streams"] += 1
        if req.headers["Authorization"] == "Bearer apptoken1" and calls["streams"] == 1:
            return httpx.Response(401, json={})
        assert req.headers["Client-Id"] == "cid"
        assert req.url.params.get_list("user_login") == ["abc", "xyz"]
        return httpx.Response(200, json={"data": [{"user_login": "ABC", "type": "live", "title": "hi"}]})

    hc = HelixClient("cid", "secret", http=httpx.Client(transport=httpx.MockTransport(h)))
    st = hc.live_streams(["abc", "xyz"])
    assert st["abc"]["title"] == "hi" and st["xyz"] is None
    assert calls["token"] == 2  # refreshed after 401
    with pytest.raises(AuthError):
        HelixClient("", "")
