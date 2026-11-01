"""Single heavy-job lock: whisper, scene detection and ffmpeg renders never overlap.

A file lock (``fcntl.flock`` on ``<data_dir>/heavy.lock``) serialises heavy work across
processes (worker, ``bench``, ad-hoc CLI runs); a re-entrant thread lock makes nested use
inside one process (e.g. analyse -> transcribe) safe.
"""
from __future__ import annotations

import fcntl
import logging
import os
import resource
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional

log = logging.getLogger(__name__)

_rlock = threading.RLock()
_state = threading.local()
_lock_path: Optional[Path] = None
_fd: Optional[int] = None
_depth = 0
_current: Optional[str] = None


def configure(data_dir: str | Path) -> None:
    """Set where the cross-process lock file lives (call once per process)."""
    global _lock_path
    _lock_path = Path(data_dir) / "heavy.lock"


def current_job() -> Optional[str]:
    return _current


@contextmanager
def heavy_job(name: str) -> Iterator[None]:
    global _fd, _depth, _current
    with _rlock:
        if _depth == 0:
            t0 = time.monotonic()
            if _lock_path is not None:
                _lock_path.parent.mkdir(parents=True, exist_ok=True)
                _fd = os.open(_lock_path, os.O_RDWR | os.O_CREAT, 0o600)
                fcntl.flock(_fd, fcntl.LOCK_EX)
                os.ftruncate(_fd, 0)
                os.write(_fd, f"{os.getpid()} {name}\n".encode())
            waited = time.monotonic() - t0
            if waited > 1:
                log.info("heavy job %s waited %.1fs for the lock", name, waited)
            _current = name
        _depth += 1
        try:
            yield
        finally:
            _depth -= 1
            if _depth == 0:
                _current = None
                if _fd is not None:
                    fcntl.flock(_fd, fcntl.LOCK_UN)
                    os.close(_fd)
                    _fd = None


def self_peak_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def children_peak_mb() -> float:
    return resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0
