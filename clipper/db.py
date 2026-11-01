"""SQLite state store (WAL mode, one connection per thread).

Every service is a separate process sharing ``data/clipper.db``; WAL plus a
generous busy timeout keeps concurrent readers/writers happy.
"""
from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

log = logging.getLogger(__name__)

SCHEMA_VERSION = 7

MIGRATIONS = [("posts", "public_at", "REAL"), ("posts", "live_at", "REAL"), ("posts", "submit_state", "TEXT"),
              ("posts", "submit_reminded_at", "REAL"), ("posts", "removed_at", "REAL"),
              ("metrics", "age_hours", "REAL"), ("metrics", "data_json", "TEXT"),
              # v5: story edits (headline style)
              ("clips", "segments_json", "TEXT"), ("clips", "ref_id", "TEXT"), ("clips", "render_style", "TEXT"),
              # v6: owner approval before posting
              ("clips", "owner_state", "TEXT"), ("clips", "owner_at", "REAL"),
              # v7: why a story was repaired / fell back
              ("clips", "story_note", "TEXT")]

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS kv (key TEXT PRIMARY KEY, value TEXT, updated_at REAL);

CREATE TABLE IF NOT EXISTS campaigns (
    id INTEGER PRIMARY KEY,
    name TEXT UNIQUE NOT NULL,
    campaign_url TEXT NOT NULL,
    source_mode TEXT NOT NULL,
    active INTEGER NOT NULL DEFAULT 1,
    config_json TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS sources (
    id INTEGER PRIMARY KEY,
    campaign_id INTEGER NOT NULL REFERENCES campaigns(id),
    kind TEXT NOT NULL,                 -- file
    uri TEXT NOT NULL,                  -- url or original path
    local_path TEXT,
    status TEXT NOT NULL DEFAULT 'pending', -- pending|downloading|ready|analyzing|analyzed|error
    duration REAL,
    width INTEGER,
    height INTEGER,
    transcript_path TEXT,
    error TEXT,
    attempts INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    UNIQUE(campaign_id, uri)
);

CREATE TABLE IF NOT EXISTS candidates (
    id INTEGER PRIMARY KEY,
    campaign_id INTEGER NOT NULL REFERENCES campaigns(id),
    source_id INTEGER REFERENCES sources(id),
    source_key TEXT NOT NULL,           -- 'file:<id>' or 'twitch:<login>'
    streamer TEXT,
    media_path TEXT NOT NULL,
    media_offset REAL NOT NULL DEFAULT 0, -- absolute source time of media t=0 (epoch for live)
    win_start REAL NOT NULL,            -- media-relative window
    win_end REAL NOT NULL,
    peak_t REAL,                        -- media-relative
    score REAL NOT NULL DEFAULT 0,
    edit_style TEXT NOT NULL DEFAULT 'standard',
    signals_json TEXT,
    transcript_json TEXT,
    status TEXT NOT NULL DEFAULT 'new', -- new|ready|selected|dropped|error
    error TEXT,
    batch_id INTEGER,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_cand_status ON candidates(status);

CREATE TABLE IF NOT EXISTS clips (
    id INTEGER PRIMARY KEY,
    campaign_id INTEGER NOT NULL REFERENCES campaigns(id),
    candidate_id INTEGER NOT NULL REFERENCES candidates(id),
    source_key TEXT NOT NULL,
    media_path TEXT NOT NULL,
    start REAL NOT NULL,                -- media-relative
    end REAL NOT NULL,
    abs_start REAL NOT NULL,            -- source-timeline (seconds or epoch)
    abs_end REAL NOT NULL,
    edit_style TEXT NOT NULL,
    hook TEXT NOT NULL,
    caption TEXT NOT NULL,
    hashtags_json TEXT NOT NULL,
    transcript_text TEXT NOT NULL DEFAULT '',
    word_count INTEGER NOT NULL DEFAULT 0,
    selector TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'selected', -- selected|approved|rejected|rendering|rendered|failed
    reject_reason TEXT,
    render_path TEXT,
    render_attempts INTEGER NOT NULL DEFAULT 0,
    rendered_at REAL,
    files_deleted_at REAL,
    segments_json TEXT,                 -- story segments [{start,end,role,zoom,cx,cy}] (media-relative)
    ref_id TEXT,                        -- style reference the selector followed
    render_style TEXT,                  -- layout the current render_path was made with
    owner_state TEXT,                   -- NULL (not needed) | pending | approved | rejected | regen
    owner_at REAL,
    story_note TEXT,                    -- repaired / fallback reason (which rules the selector broke)
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_clips_status ON clips(status);

CREATE TABLE IF NOT EXISTS posts (
    id INTEGER PRIMARY KEY,
    clip_id INTEGER NOT NULL REFERENCES clips(id),
    platform TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'queued', -- queued|publishing|pending_public|published|handoff_sent|failed|cancelled|discarded
    external_id TEXT,
    url TEXT,
    attempts INTEGER NOT NULL DEFAULT 0,
    last_error TEXT,
    next_attempt_at REAL,
    published_at REAL,                  -- upload time (counts toward caps)
    public_at REAL,                     -- unaudited YouTube: when it was made public
    live_at REAL,                       -- when the post went live / was handed off (submission clock starts)
    submit_state TEXT,                  -- pending|submitted|expired_unsubmitted|submitted_late
    submit_reminded_at REAL,
    removed_at REAL,                    -- taken down / deleted on the platform (excluded from scoring)
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    UNIQUE(clip_id, platform)
);
CREATE INDEX IF NOT EXISTS idx_posts_status ON posts(platform, status);

CREATE TABLE IF NOT EXISTS submissions (
    id INTEGER PRIMARY KEY,
    post_id INTEGER UNIQUE NOT NULL REFERENCES posts(id),
    submitted_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS metrics (
    id INTEGER PRIMARY KEY,
    post_id INTEGER NOT NULL REFERENCES posts(id),
    ts REAL NOT NULL,
    views INTEGER NOT NULL DEFAULT 0,
    likes INTEGER,
    comments INTEGER,
    est_earnings REAL NOT NULL DEFAULT 0,
    age_hours REAL,                     -- hours since the post went live
    data_json TEXT                      -- full metric snapshot (platform-specific names normalised)
);
CREATE INDEX IF NOT EXISTS idx_metrics_post ON metrics(post_id, ts);

CREATE TABLE IF NOT EXISTS audience (
    id INTEGER PRIMARY KEY,
    platform TEXT NOT NULL,
    ts REAL NOT NULL,
    countries_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS errors (
    id INTEGER PRIMARY KEY,
    ts REAL NOT NULL,
    component TEXT NOT NULL,
    message TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_errors_ts ON errors(ts);

CREATE TABLE IF NOT EXISTS notifications (
    id INTEGER PRIMARY KEY,
    ts REAL NOT NULL,
    kind TEXT NOT NULL,                 -- alert|handoff|tiktok|summary|info
    text TEXT NOT NULL,
    buttons_json TEXT,
    file_path TEXT,
    post_id INTEGER,
    status TEXT NOT NULL DEFAULT 'pending', -- pending|sent|digested|failed
    attempts INTEGER NOT NULL DEFAULT 0,
    sent_at REAL
);
CREATE INDEX IF NOT EXISTS idx_notif_status ON notifications(status);

CREATE TABLE IF NOT EXISTS adaptations (
    id INTEGER PRIMARY KEY,
    ts REAL NOT NULL,
    kind TEXT NOT NULL,                 -- style_order|length_target|slot|prompt_examples
    detail_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS heartbeats (
    component TEXT PRIMARY KEY,
    ts REAL NOT NULL,
    detail TEXT
);
"""


class Database:
    def __init__(self, path: str | Path):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self.migrate()

    # -- connection --------------------------------------------------------
    def conn(self) -> sqlite3.Connection:
        c = getattr(self._local, "conn", None)
        if c is None:
            c = sqlite3.connect(self.path, timeout=30, isolation_level=None, check_same_thread=False)
            c.row_factory = sqlite3.Row
            c.execute("PRAGMA journal_mode=WAL")
            c.execute("PRAGMA synchronous=NORMAL")
            c.execute("PRAGMA foreign_keys=ON")
            c.execute("PRAGMA busy_timeout=30000")
            self._local.conn = c
        return c

    def close(self) -> None:
        c = getattr(self._local, "conn", None)
        if c is not None:
            c.close()
            self._local.conn = None

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        c = self.conn()
        c.execute("BEGIN IMMEDIATE")
        try:
            yield c
        except BaseException:
            c.execute("ROLLBACK")
            raise
        else:
            c.execute("COMMIT")

    def migrate(self) -> None:
        c = self.conn()
        c.executescript(SCHEMA)
        # additive column migrations for databases created by older versions
        for table, col, decl in MIGRATIONS:
            cols = {r["name"] for r in c.execute(f"PRAGMA table_info({table})")}
            if col not in cols:
                c.execute(f"ALTER TABLE {table} ADD COLUMN {col} {decl}")
        c.execute("INSERT OR REPLACE INTO meta(key, value) VALUES('schema_version', ?)", (str(SCHEMA_VERSION),))

    # -- generic helpers ---------------------------------------------------
    def execute(self, sql: str, params: Iterable[Any] = ()) -> sqlite3.Cursor:
        return self.conn().execute(sql, tuple(params))

    def all(self, sql: str, params: Iterable[Any] = ()) -> list[sqlite3.Row]:
        return self.conn().execute(sql, tuple(params)).fetchall()

    def one(self, sql: str, params: Iterable[Any] = ()) -> Optional[sqlite3.Row]:
        return self.conn().execute(sql, tuple(params)).fetchone()

    def scalar(self, sql: str, params: Iterable[Any] = ()) -> Any:
        row = self.one(sql, params)
        return None if row is None else row[0]

    def insert(self, table: str, **cols: Any) -> int:
        now = time.time()
        if table in _TIMESTAMPED:
            cols.setdefault("created_at", now)
            cols.setdefault("updated_at", now)
        keys = ", ".join(cols)
        marks = ", ".join("?" for _ in cols)
        cur = self.conn().execute(f"INSERT INTO {table} ({keys}) VALUES ({marks})", tuple(cols.values()))
        return int(cur.lastrowid)

    def update(self, table: str, row_id: int, **cols: Any) -> None:
        if table in _TIMESTAMPED:
            cols.setdefault("updated_at", time.time())
        sets = ", ".join(f"{k} = ?" for k in cols)
        self.conn().execute(f"UPDATE {table} SET {sets} WHERE id = ?", (*cols.values(), row_id))

    # -- kv ------------------------------------------------------------------
    def kv_get(self, key: str, default: Any = None) -> Any:
        row = self.one("SELECT value FROM kv WHERE key = ?", (key,))
        if row is None:
            return default
        return json.loads(row["value"])

    def kv_set(self, key: str, value: Any) -> None:
        self.execute(
            "INSERT INTO kv(key, value, updated_at) VALUES(?, ?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at",
            (key, json.dumps(value), time.time()),
        )

    def kv_delete(self, key: str) -> None:
        self.execute("DELETE FROM kv WHERE key = ?", (key,))

    # -- campaigns -----------------------------------------------------------
    def sync_campaigns(self, campaigns: list[Any]) -> dict[str, int]:
        """Upsert campaigns from config; campaigns removed from config become inactive."""
        ids: dict[str, int] = {}
        now = time.time()
        with self.tx() as c:
            names = []
            for camp in campaigns:
                names.append(camp.name)
                cfg_json = camp.model_dump_json()
                row = c.execute("SELECT id FROM campaigns WHERE name = ?", (camp.name,)).fetchone()
                if row:
                    c.execute(
                        "UPDATE campaigns SET campaign_url=?, source_mode=?, active=?, config_json=?, updated_at=? WHERE id=?",
                        (camp.campaign_url, camp.source_mode, int(camp.active), cfg_json, now, row["id"]),
                    )
                    ids[camp.name] = int(row["id"])
                else:
                    cur = c.execute(
                        "INSERT INTO campaigns(name, campaign_url, source_mode, active, config_json, created_at, updated_at) "
                        "VALUES(?,?,?,?,?,?,?)",
                        (camp.name, camp.campaign_url, camp.source_mode, int(camp.active), cfg_json, now, now),
                    )
                    ids[camp.name] = int(cur.lastrowid)
            if names:
                marks = ",".join("?" for _ in names)
                c.execute(f"UPDATE campaigns SET active = 0 WHERE name NOT IN ({marks})", names)
            else:
                c.execute("UPDATE campaigns SET active = 0")
        return ids

    def campaign_id(self, name: str) -> Optional[int]:
        return self.scalar("SELECT id FROM campaigns WHERE name = ?", (name,))

    def campaign_name(self, campaign_id: int) -> Optional[str]:
        return self.scalar("SELECT name FROM campaigns WHERE id = ?", (campaign_id,))

    # -- errors / heartbeats -------------------------------------------------
    def log_error(self, component: str, message: str) -> None:
        try:
            self.execute("INSERT INTO errors(ts, component, message) VALUES(?,?,?)", (time.time(), component, message[:4000]))
        except sqlite3.Error:  # never let error logging crash a service
            log.exception("failed to record error")

    def heartbeat(self, component: str, detail: str = "") -> None:
        self.execute(
            "INSERT INTO heartbeats(component, ts, detail) VALUES(?,?,?) "
            "ON CONFLICT(component) DO UPDATE SET ts = excluded.ts, detail = excluded.detail",
            (component, time.time(), detail),
        )

    def heartbeat_age(self, component: str, now: Optional[float] = None) -> Optional[float]:
        ts = self.scalar("SELECT ts FROM heartbeats WHERE component = ?", (component,))
        if ts is None:
            return None
        return (now or time.time()) - ts

    # -- notifications (outbox consumed by the bot service) ----------------
    def notify(
        self,
        kind: str,
        text: str,
        buttons: Optional[list[list[dict[str, str]]]] = None,
        file_path: Optional[str] = None,
        post_id: Optional[int] = None,
    ) -> int:
        return self.insert(
            "notifications",
            ts=time.time(),
            kind=kind,
            text=text,
            buttons_json=json.dumps(buttons) if buttons else None,
            file_path=file_path,
            post_id=post_id,
        )

    # -- platform pause state -------------------------------------------------
    def pause_platform(self, platform: str, reason: str) -> None:
        self.kv_set(f"paused:{platform}", {"reason": reason, "ts": time.time()})

    def resume_platform(self, platform: str) -> None:
        self.kv_delete(f"paused:{platform}")

    def platform_paused(self, platform: str) -> Optional[dict]:
        return self.kv_get(f"paused:{platform}")


_TIMESTAMPED = {"campaigns", "sources", "candidates", "clips", "posts"}


def dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def loads(s: Optional[str], default: Any = None) -> Any:
    if not s:
        return default
    return json.loads(s)
