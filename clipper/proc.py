"""Child-process control: tool resolution, tracked subprocesses, graceful shutdown.

* ``tool(name)`` prefers the venv's own ``bin/`` (next to ``sys.executable``) over PATH, so
  streamlink / yt-dlp resolve the same way under systemd, cron and interactive shells.
* Every long-running child (yt-dlp, ffmpeg, whisper job) is started through ``run()`` /
  ``popen()`` and registered; on SIGTERM ``request_shutdown()`` terminates them all (SIGTERM,
  then SIGKILL after a grace period) and the waiting code raises :class:`Interrupted` so the
  caller can put its work item back into a resumable state.
"""
from __future__ import annotations

import logging
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Optional, Sequence

log = logging.getLogger(__name__)

_children: set[subprocess.Popen] = set()
_lock = threading.Lock()
_shutdown = threading.Event()


class Interrupted(BaseException):
    """Raised when a tracked child was stopped because the service is shutting down.

    BaseException on purpose: generic ``except Exception`` handlers (which mark work as failed)
    must not swallow it; the work item is put back into a resumable state instead.
    """


def tool(name: str) -> str:
    venv_bin = Path(sys.executable).parent / name
    if venv_bin.is_file() and os.access(venv_bin, os.X_OK):
        return str(venv_bin)
    return shutil.which(name) or name


def shutdown_requested() -> bool:
    return _shutdown.is_set()


def reset_shutdown() -> None:  # tests
    _shutdown.clear()


def check_shutdown() -> None:
    if _shutdown.is_set():
        raise Interrupted("shutdown requested")


def popen(cmd: Sequence[str], **kw) -> subprocess.Popen:
    check_shutdown()
    p = subprocess.Popen(list(map(str, cmd)), **kw)
    with _lock:
        _children.add(p)
    return p


def _forget(p: subprocess.Popen) -> None:
    with _lock:
        _children.discard(p)


def run(cmd: Sequence[str], timeout: Optional[float] = None, input_bytes: Optional[bytes] = None,
        on_line: Optional[Callable[[str], None]] = None, env: Optional[dict] = None) -> subprocess.CompletedProcess:
    """Like ``subprocess.run(capture_output=True)``, but tracked and interruptible.

    With ``on_line`` stdout is streamed line by line (for progress parsing) instead of captured.
    """
    p = popen(cmd, stdin=subprocess.PIPE if input_bytes is not None else subprocess.DEVNULL,
              stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
    try:
        if on_line is None:
            try:
                out, err = p.communicate(input=input_bytes, timeout=timeout)
            except subprocess.TimeoutExpired:
                p.kill()
                p.communicate()
                raise
        else:
            err_chunks: list[bytes] = []
            t = threading.Thread(target=lambda: err_chunks.append(p.stderr.read() if p.stderr else b""), daemon=True)
            t.start()
            deadline = None if timeout is None else time.monotonic() + timeout
            assert p.stdout is not None
            for raw in iter(p.stdout.readline, b""):
                try:
                    on_line(raw.decode("utf-8", "replace").rstrip())
                except Exception:
                    log.debug("progress callback failed", exc_info=True)
                if deadline is not None and time.monotonic() > deadline:
                    p.kill()
                    raise subprocess.TimeoutExpired(list(cmd), timeout or 0)
            p.wait()
            t.join(5)
            out, err = b"", b"".join(err_chunks)
    finally:
        _forget(p)
    if _shutdown.is_set() and p.returncode != 0:
        raise Interrupted(f"{Path(str(cmd[0])).name} stopped for shutdown")
    return subprocess.CompletedProcess(list(cmd), p.returncode, out, err)


def request_shutdown(grace_s: float = 5.0) -> int:
    """Stop all tracked children: SIGTERM, then SIGKILL after ``grace_s``. Returns how many were running."""
    _shutdown.set()
    with _lock:
        procs = [p for p in _children if p.poll() is None]
    for p in procs:
        try:
            p.send_signal(signal.SIGTERM)
        except OSError:
            pass
    deadline = time.monotonic() + grace_s
    for p in procs:
        try:
            p.wait(timeout=max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            p.kill()
    if procs:
        log.info("stopped %d child process(es) for shutdown", len(procs))
    return len(procs)


def install_sigterm(on_stop: Optional[Callable[[], None]] = None) -> None:
    """SIGTERM/SIGINT: flag shutdown and stop children (from a thread, so the handler returns at once)."""
    def handler(signum, frame):
        if on_stop:
            on_stop()
        threading.Thread(target=request_shutdown, name="shutdown", daemon=True).start()

    signal.signal(signal.SIGTERM, handler)
    signal.signal(signal.SIGINT, handler)
