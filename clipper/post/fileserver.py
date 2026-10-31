"""Token-gated video server for Instagram's ``video_url`` fetch, exposed via Cloudflare Tunnel.

Only files explicitly registered are served, each under a random 256-bit path
(``/v/<token>.mp4``); the copy is deleted right after publish.  Nothing else
(no listing, no other paths) is reachable.
"""
from __future__ import annotations

import logging
import os
import re
import secrets
import shutil
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable, Optional

from ..config import ServeCfg
from ..errors import TransientError

log = logging.getLogger(__name__)

_PATH_RE = re.compile(r"^/v/([A-Za-z0-9_-]{32,64})\.mp4$")
_RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")
_TRYCF_RE = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")


class FileServer:
    def __init__(self, bind: str, port: int, serve_dir: Path):
        self.bind = bind
        self.port = port
        self.serve_dir = Path(serve_dir)
        self._tokens: dict[str, Path] = {}
        self._lock = threading.Lock()
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    # -- registry -------------------------------------------------------------
    def register(self, src: str | Path) -> str:
        """Expose ``src`` under a fresh random token; returns the URL path."""
        self.serve_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(self.serve_dir, 0o700)
        token = secrets.token_urlsafe(32)
        dst = self.serve_dir / f"{token}.mp4"
        try:
            os.link(src, dst)
        except OSError:
            shutil.copyfile(src, dst)
        with self._lock:
            self._tokens[token] = dst
        return f"/v/{token}.mp4"

    def unregister(self, url_path: str) -> None:
        m = _PATH_RE.match(url_path)
        if not m:
            return
        with self._lock:
            p = self._tokens.pop(m.group(1), None)
        if p is not None:
            p.unlink(missing_ok=True)

    def lookup(self, url_path: str) -> Optional[Path]:
        m = _PATH_RE.match(url_path.split("?", 1)[0])
        if not m:
            return None
        with self._lock:
            p = self._tokens.get(m.group(1))
        return p if p is not None and p.is_file() else None

    def clear(self) -> None:
        if self.serve_dir.is_dir():
            for f in self.serve_dir.glob("*.mp4"):
                f.unlink(missing_ok=True)
        with self._lock:
            self._tokens.clear()

    # -- http -------------------------------------------------------------------
    def start(self) -> "FileServer":
        if self._httpd is not None:
            return self
        self.clear()
        server = self

        class Handler(BaseHTTPRequestHandler):
            server_version = "clipper"
            sys_version = ""

            def log_message(self, fmt, *args):  # quiet; never log tokens
                log.debug("fileserver %s %s", self.command, self.path.split("/v/")[0])

            def _serve(self, head: bool) -> None:
                if self.path == "/healthz":
                    self.send_response(200)
                    self.send_header("Content-Length", "2")
                    self.end_headers()
                    if not head:
                        self.wfile.write(b"ok")
                    return
                p = server.lookup(self.path)
                if p is None:
                    self.send_error(404)
                    return
                size = p.stat().st_size
                start, end = 0, size - 1
                status = 200
                rng = self.headers.get("Range")
                if rng:
                    m = _RANGE_RE.match(rng.strip())
                    if not m or (not m.group(1) and not m.group(2)):
                        self.send_error(416)
                        return
                    if m.group(1):
                        start = int(m.group(1))
                        end = int(m.group(2)) if m.group(2) else size - 1
                    else:
                        start = max(0, size - int(m.group(2)))
                    end = min(end, size - 1)
                    if start > end:
                        self.send_error(416)
                        return
                    status = 206
                self.send_response(status)
                self.send_header("Content-Type", "video/mp4")
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(end - start + 1))
                if status == 206:
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.end_headers()
                if head:
                    return
                with open(p, "rb") as fh:
                    fh.seek(start)
                    remaining = end - start + 1
                    while remaining > 0:
                        chunk = fh.read(min(1 << 20, remaining))
                        if not chunk:
                            break
                        try:
                            self.wfile.write(chunk)
                        except (BrokenPipeError, ConnectionResetError):
                            return
                        remaining -= len(chunk)

            def do_GET(self):
                self._serve(False)

            def do_HEAD(self):
                self._serve(True)

        self._httpd = ThreadingHTTPServer((self.bind, self.port), Handler)
        self._httpd.daemon_threads = True
        self.port = self._httpd.server_address[1]
        self._thread = threading.Thread(target=self._httpd.serve_forever, name="fileserver", daemon=True)
        self._thread.start()
        log.info("file server listening on %s:%d", self.bind, self.port)
        return self

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        self.clear()


class Tunnel:
    """Public base URL: a configured named tunnel, or a cloudflared quick tunnel we supervise."""

    def __init__(self, cfg: ServeCfg, local_port: Callable[[], int], popen: Callable[..., subprocess.Popen] = subprocess.Popen):
        self.cfg = cfg
        self.local_port = local_port
        self.popen = popen
        self._proc: Optional[subprocess.Popen] = None
        self._url: Optional[str] = None
        self._lock = threading.Lock()

    def public_url(self, wait_s: float = 45.0) -> str:
        if self.cfg.public_base_url:
            return self.cfg.public_base_url.rstrip("/")
        if not self.cfg.quick_tunnel:
            raise TransientError("no serve.public_base_url configured and quick_tunnel disabled")
        with self._lock:
            if self._proc is not None and self._proc.poll() is None and self._url:
                return self._url
            self._start_quick(wait_s)
            return self._url  # type: ignore[return-value]

    def _start_quick(self, wait_s: float) -> None:
        self.stop()
        cmd = [self.cfg.cloudflared_binary, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{self.local_port()}"]
        try:
            self._proc = self.popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        except FileNotFoundError:
            raise TransientError("cloudflared not installed") from None
        found: dict[str, str] = {}

        def reader(stream):
            for line in stream:
                m = _TRYCF_RE.search(line)
                if m and "url" not in found:
                    found["url"] = m.group(0)

        threading.Thread(target=reader, args=(self._proc.stderr,), daemon=True).start()
        deadline = time.time() + wait_s
        while time.time() < deadline and "url" not in found:
            if self._proc.poll() is not None:
                break
            time.sleep(0.2)
        if "url" not in found:
            self.stop()
            raise TransientError("cloudflared quick tunnel did not come up")
        self._url = found["url"]
        log.info("quick tunnel up")

    def stop(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        self._proc = None
        self._url = None
