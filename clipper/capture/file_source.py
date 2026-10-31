"""File mode: download campaign-approved footage exactly once and keep the original."""
from __future__ import annotations

import logging
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import urlparse

import httpx

from .. import media
from ..config import AppConfig, Campaign
from ..db import Database

log = logging.getLogger(__name__)

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi", ".ts"}
MAX_ATTEMPTS = 3


def slug(s: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "-", s).strip("-").lower() or "x"


def discover_sources(db: Database, campaign_id: int, camp: Campaign) -> int:
    """Create ``sources`` rows for a file campaign. Returns number of new rows."""
    fs = camp.file_source
    uris: list[str] = []
    if fs.url:
        uris.append(fs.url.strip())
    else:
        p = Path(fs.path).expanduser()
        if p.is_dir():
            uris += [str(f.resolve()) for f in sorted(p.iterdir()) if f.suffix.lower() in VIDEO_EXTS and f.is_file()]
        elif p.is_file():
            uris.append(str(p.resolve()))
        else:
            log.warning("campaign %s: source path %s does not exist", camp.name, p)
    new = 0
    for uri in uris:
        cur = db.execute(
            "INSERT OR IGNORE INTO sources(campaign_id, kind, uri, status, created_at, updated_at) VALUES(?,?,?,?,?,?)",
            (campaign_id, "file", uri, "pending", time.time(), time.time()),
        )
        new += cur.rowcount
    return new


def is_direct_url(url: str, client: Optional[httpx.Client] = None) -> bool:
    path = urlparse(url).path.lower()
    if Path(path).suffix in VIDEO_EXTS:
        return True
    if client is None:
        return False
    try:
        r = client.head(url, follow_redirects=True, timeout=20)
        return r.headers.get("content-type", "").startswith("video/")
    except httpx.HTTPError:
        return False


def http_download(url: str, dest: Path, client: httpx.Client) -> Path:
    part = dest.with_suffix(dest.suffix + ".part")
    with client.stream("GET", url, follow_redirects=True, timeout=httpx.Timeout(60, read=300)) as r:
        r.raise_for_status()
        with open(part, "wb") as fh:
            for chunk in r.iter_bytes(1 << 20):
                fh.write(chunk)
    part.replace(dest)
    return dest


def ytdlp_download(url: str, dest_stem: Path, timeout: float = 7200) -> Path:
    if not shutil.which("yt-dlp"):
        raise RuntimeError("yt-dlp not installed")
    out_tmpl = str(dest_stem) + ".%(ext)s"
    cmd = ["yt-dlp", "--no-playlist", "--no-progress", "--restrict-filenames",
           "-f", "bv*[height<=1080]+ba/b[height<=1080]/bv*+ba/b", "--merge-output-format", "mp4",
           "-o", out_tmpl, url]
    res = subprocess.run(cmd, capture_output=True, timeout=timeout)
    if res.returncode != 0:
        raise RuntimeError(f"yt-dlp failed: {res.stderr.decode('utf-8', 'replace')[-800:]}")
    matches = sorted(dest_stem.parent.glob(dest_stem.name + ".*"))
    matches = [m for m in matches if m.suffix.lower() in VIDEO_EXTS]
    if not matches:
        raise RuntimeError("yt-dlp produced no video file")
    return matches[0]


Downloader = Callable[[str, Path], Path]


def default_downloader(client: Optional[httpx.Client] = None) -> Downloader:
    def _dl(url: str, dest_stem: Path) -> Path:
        c = client or httpx.Client()
        if is_direct_url(url, c):
            ext = Path(urlparse(url).path).suffix.lower()
            ext = ext if ext in VIDEO_EXTS else ".mp4"
            return http_download(url, dest_stem.with_suffix(ext), c)
        return ytdlp_download(url, dest_stem)

    return _dl


def fetch_source(db: Database, cfg: AppConfig, src: dict, downloader: Downloader) -> bool:
    """Download (or link) one pending source. Returns True on success."""
    db.update("sources", src["id"], status="downloading", attempts=src["attempts"] + 1)
    camp_name = db.campaign_name(src["campaign_id"]) or "campaign"
    try:
        uri = src["uri"]
        if uri.startswith(("http://", "https://")):
            dest_dir = cfg.data_dir / "sources" / slug(camp_name)
            dest_dir.mkdir(parents=True, exist_ok=True)
            local = downloader(uri, dest_dir / f"src{src['id']}")
        else:
            local = Path(uri)
            if not local.is_file():
                raise FileNotFoundError(uri)
        info = media.probe(local)
        if not info.has_video or info.duration <= 0:
            raise RuntimeError("downloaded file has no video stream")
        db.update("sources", src["id"], status="ready", local_path=str(local), duration=info.duration,
                  width=info.width, height=info.height, error=None)
        log.info("source %d ready: %s (%.0fs %dx%d)", src["id"], local, info.duration, info.width, info.height)
        return True
    except Exception as e:
        attempts = src["attempts"] + 1
        status = "error" if attempts >= MAX_ATTEMPTS else "pending"
        db.update("sources", src["id"], status=status, error=str(e)[:1000])
        db.log_error("file_source", f"source {src['id']} ({src['uri']}): {e}")
        log.error("source %d download failed (%d/%d): %s", src["id"], attempts, MAX_ATTEMPTS, e)
        if status == "error":
            from ..alerts import alert

            alert(db, f"source_failed:{src['id']}", f"Source download failed for {camp_name}: {src['uri']}\n{str(e)[:300]}",
                  cfg.ops.alert_cooldown_h)
        return False
