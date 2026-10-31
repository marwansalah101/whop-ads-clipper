"""Anonymous Twitch IRC reader (justinfan) with keepalive and backoff reconnect."""
from __future__ import annotations

import logging
import random
import socket
import ssl
import threading
import time
from collections import deque
from typing import Callable, Optional

log = logging.getLogger(__name__)

IDLE_PING_S = 300.0
PONG_WAIT_S = 30.0
MAX_BACKOFF_S = 60.0


def default_connect(host: str, port: int, tls: bool, timeout: float = 15.0) -> socket.socket:
    raw = socket.create_connection((host, port), timeout=timeout)
    if tls:
        ctx = ssl.create_default_context()
        return ctx.wrap_socket(raw, server_hostname=host)
    return raw


class TwitchChat:
    """Runs in a daemon thread; message timestamps land in ``self.messages`` (a deque)."""

    def __init__(self, channel: str, host: str = "irc.chat.twitch.tv", port: int = 6697, tls: bool = True,
                 connect: Callable[..., socket.socket] = default_connect):
        self.channel = channel.lower().lstrip("#")
        self.host, self.port, self.tls = host, port, tls
        self.connect_fn = connect
        self.messages: deque[float] = deque()
        self.connected = False
        self.reconnects = 0
        self.last_rx = 0.0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._sock: Optional[socket.socket] = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name=f"irc-{self.channel}", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        s = self._sock
        if s is not None:
            try:
                s.close()
            except OSError:
                pass
        if self._thread:
            self._thread.join(timeout=5)
        self.connected = False

    def alive(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    def drain(self) -> list[float]:
        out = []
        while self.messages:
            out.append(self.messages.popleft())
        return out

    # ------------------------------------------------------------------
    def _run(self) -> None:
        backoff = 1.0
        while not self._stop.is_set():
            started = time.time()
            try:
                self._session()
            except (OSError, ssl.SSLError, ConnectionError) as e:
                log.warning("irc %s: %s", self.channel, e)
            self.connected = False
            if self._stop.is_set():
                break
            if time.time() - started > 60:
                backoff = 1.0  # it was a healthy session; reconnect fast
            delay = min(MAX_BACKOFF_S, backoff) * (0.8 + 0.4 * random.random())
            self.reconnects += 1
            log.info("irc %s reconnecting in %.1fs", self.channel, delay)
            self._stop.wait(delay)
            backoff = min(MAX_BACKOFF_S, backoff * 2)

    def _send(self, line: str) -> None:
        assert self._sock is not None
        self._sock.sendall((line + "\r\n").encode("utf-8"))

    def _session(self) -> None:
        self._sock = self.connect_fn(self.host, self.port, self.tls)
        self._sock.settimeout(1.0)
        nick = f"justinfan{random.randint(10000, 99999)}"
        self._send("PASS SCHMOOPIIE")
        self._send(f"NICK {nick}")
        self._send(f"JOIN #{self.channel}")
        self.connected = True
        self.last_rx = time.time()
        pinged_at: Optional[float] = None
        buf = b""
        while not self._stop.is_set():
            try:
                data = self._sock.recv(65536)
                if not data:
                    raise ConnectionError("server closed connection")
            except socket.timeout:
                idle = time.time() - self.last_rx
                if pinged_at is None and idle > IDLE_PING_S:
                    self._send("PING :tmi.twitch.tv")
                    pinged_at = time.time()
                elif pinged_at is not None and time.time() - pinged_at > PONG_WAIT_S:
                    raise ConnectionError("keepalive timeout")
                continue
            self.last_rx = time.time()
            pinged_at = None
            buf += data
            *lines, buf = buf.split(b"\r\n")
            for raw in lines:
                line = raw.decode("utf-8", "replace")
                if line.startswith("PING"):
                    self._send("PONG" + line[4:])
                elif " PRIVMSG #" in line:
                    self.messages.append(self.last_rx)
                elif " RECONNECT" in line:
                    raise ConnectionError("server requested reconnect")
                elif " NOTICE " in line and "Login unsuccessful" in line:
                    raise ConnectionError("login unsuccessful")
        try:
            self._sock.close()
        except OSError:
            pass
