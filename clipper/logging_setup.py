"""Logging to stderr (journald) + rotating file, with secret redaction."""
from __future__ import annotations

import logging
import logging.handlers
import os
import re
import sys
from pathlib import Path
from typing import Iterable

_SECRET_ENV_RE = re.compile(r"(TOKEN|SECRET|KEY|PASSWORD|PASS)", re.I)
_TOKENISH_RE = re.compile(
    r"(access_token=|client_secret=|refresh_token=|Bearer\s+|bot)([A-Za-z0-9_\-\.:%]{12,})"
)

_secrets: set[str] = set()


def register_secret(value: str | None) -> None:
    if value and len(value) >= 6:
        _secrets.add(value)


def register_secrets(values: Iterable[str | None]) -> None:
    for v in values:
        register_secret(v)


def register_env_secrets() -> None:
    for k, v in os.environ.items():
        if _SECRET_ENV_RE.search(k):
            register_secret(v)


def redact(text: str) -> str:
    for s in sorted(_secrets, key=len, reverse=True):
        if s in text:
            text = text.replace(s, "***")
    return _TOKENISH_RE.sub(lambda m: m.group(1) + "***", text)


class RedactingFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
        except Exception:
            return True
        red = redact(msg)
        if red != msg:
            record.msg = red
            record.args = ()
        if record.exc_info and record.exc_info[1] is not None:
            record.exc_text = redact(logging.Formatter().formatException(record.exc_info))
            record.exc_info = None
        return True


def setup_logging(service: str, log_dir: Path | None = None, level: str | None = None,
                  max_mb: int = 10, backups: int = 5) -> None:
    register_env_secrets()
    root = logging.getLogger()
    for h in list(root.handlers):
        root.removeHandler(h)
    root.setLevel(level or os.environ.get("CLIPPER_LOG_LEVEL", "INFO"))
    fmt = logging.Formatter(f"%(asctime)s {service} %(levelname)s %(name)s: %(message)s")
    stream = logging.StreamHandler(sys.stderr)
    stream.setFormatter(fmt)
    stream.addFilter(RedactingFilter())
    root.addHandler(stream)
    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        fh = logging.handlers.RotatingFileHandler(
            log_dir / f"{service}.log", maxBytes=max_mb * 1024 * 1024, backupCount=backups
        )
        fh.setFormatter(fmt)
        fh.addFilter(RedactingFilter())
        root.addHandler(fh)
    for noisy in ("httpx", "httpcore", "googleapiclient.discovery_cache", "urllib3", "faster_whisper"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
