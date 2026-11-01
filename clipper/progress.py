"""Background heartbeat with stage + progress, so long jobs never look dead."""
from __future__ import annotations

import json
import logging
import threading
import time
from typing import Optional

from .db import Database

log = logging.getLogger(__name__)


class Progress:
    """``set(stage, pct, detail)`` from the work loop; a daemon thread writes it every ``every_s``."""

    def __init__(self, db: Database, component: str = "worker", every_s: float = 30.0):
        self.db = db
        self.component = component
        self.every_s = every_s
        self.stage = "idle"
        self.pct: Optional[float] = None
        self.detail = ""
        self.since = time.time()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def set(self, stage: str, pct: Optional[float] = None, detail: str = "") -> None:
        with self._lock:
            if stage != self.stage:
                self.since = time.time()
            self.stage, self.pct, self.detail = stage, (None if pct is None else round(max(0.0, min(100.0, pct)), 1)), detail

    def idle(self) -> None:
        self.set("idle")

    @property
    def busy(self) -> bool:
        return self.stage != "idle"

    def payload(self) -> str:
        with self._lock:
            return json.dumps({"stage": self.stage, "pct": self.pct, "detail": self.detail[:200], "busy": self.busy,
                               "since": self.since})

    def beat(self) -> None:
        self.db.heartbeat(self.component, self.payload())

    def start(self) -> "Progress":
        def loop():
            while not self._stop.wait(self.every_s):
                try:
                    self.beat()
                except Exception:
                    log.debug("heartbeat failed", exc_info=True)

        self.beat()
        self._thread = threading.Thread(target=loop, name=f"heartbeat-{self.component}", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()


def parse_heartbeat(detail: Optional[str]) -> dict:
    try:
        d = json.loads(detail or "")
        return d if isinstance(d, dict) else {}
    except ValueError:
        return {}


def describe(db: Database, component: str, now: Optional[float] = None) -> str:
    now = now or time.time()
    row = db.one("SELECT ts, detail FROM heartbeats WHERE component = ?", (component,))
    if row is None:
        return f"{component}: never seen"
    d = parse_heartbeat(row["detail"])
    age = (now - row["ts"]) / 60
    if d.get("busy"):
        pct = f" {d['pct']:.0f}%" if d.get("pct") is not None else ""
        det = f" ({d['detail']})" if d.get("detail") else ""
        return f"{component}: {d.get('stage')}{pct}{det}, heartbeat {age:.0f} min ago"
    return f"{component}: idle, heartbeat {age:.0f} min ago"
