"""Owner alerts routed through the notification outbox with de-duplication."""
from __future__ import annotations

import logging
import time
from typing import Optional

from .db import Database

log = logging.getLogger(__name__)


def alert(db: Database, key: str, text: str, cooldown_h: float = 6.0, now: Optional[float] = None) -> bool:
    """Queue an alert unless the same ``key`` fired within ``cooldown_h`` hours.

    Returns True if a notification was queued.
    """
    now = now or time.time()
    kv_key = f"alert:{key}"
    last = db.kv_get(kv_key)
    if last is not None and now - float(last) < cooldown_h * 3600:
        log.info("alert %s suppressed (cooldown)", key)
        return False
    db.kv_set(kv_key, now)
    db.notify("alert", f"⚠️ {text}")
    log.warning("ALERT %s: %s", key, text)
    return True


def clear_alert(db: Database, key: str) -> None:
    db.kv_delete(f"alert:{key}")
