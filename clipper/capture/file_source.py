"""File mode: download campaign-approved footage exactly once and keep the original."""
from __future__ import annotations

import json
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
    # reactivate a previously removed row whose uri is back in the config
    for uri in uris:
        db.execute("UPDATE sources SET status = CASE WHEN local_path IS NOT NULL AND duration IS NOT NULL THEN 'ready' "
                   "ELSE 'pending' END, error = NULL, updated_at = ? WHERE campaign_id = ? AND uri = ? AND status = 'removed'",
                   (time.time(), campaign_id, uri))
    for uri in uris:
        cur = db.execute(
            "INSERT OR IGNORE INTO sources(campaign_id, kind, uri, status, created_at, updated_at) VALUES(?,?,?,?,?,?)",
            (campaign_id, "file", uri, "pending", time.time(), time.time()),
        )
        new += cur.rowcount
    return new


def remove_stale_sources(db: Database, wanted: dict[int, set[str]]) -> int:
    """Sources whose campaign/uri is no longer in the config -> 'removed' (never processed again)."""
    n = 0
    for r in db.all("SELECT id, campaign_id, uri, status FROM sources WHERE status != 'removed'"):
        if r["uri"] not in wanted.get(r["campaign_id"], set()):
            db.execute("UPDATE sources SET status = 'removed', updated_at = ? WHERE id = ?", (time.time(), r["id"]))
            log.info("source %d (%s) no longer in config: removed", r["id"], r["uri"])
            n += 1
    return n


def config_uris(camp: Campaign) -> set[str]:
    fs = camp.file_source
    if fs.url:
        return {fs.url.strip()}
    p = Path(fs.path).expanduser()
    if p.is_dir():
        return {str(f.resolve()) for f in p.iterdir() if f.suffix.lower() in VIDEO_EXTS and f.is_file()}
    return {str(p.resolve())} if p.exists() else set()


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


YTDLP_FORMAT = "bv*[height<=1080]+ba/b[height<=1080]"  # best <= 1080p, any fps
MIN_FREE_BYTES = 5 * 1024 ** 3
_PCT = re.compile(r"\[download\]\s+([\d.]+)%")


class DiskSpaceError(RuntimeError):
    pass


def ytdlp_args(url: str, max_duration: Optional[float] = None) -> list[str]:
    args = ["--no-playlist", "--continue", "--restrict-filenames", "-f", YTDLP_FORMAT]
    if max_duration:
        args += ["--download-sections", f"*0-{int(max_duration)}"]
    return args + [url]


def ytdlp_estimate(url: str, max_duration: Optional[float] = None, runner=None) -> Optional[float]:
    """Expected download size in bytes from yt-dlp metadata (None if unknown)."""
    from .. import proc

    run = runner or (lambda cmd: proc.run(cmd, timeout=180))
    res = run([proc.tool("yt-dlp"), "--dump-json", "--no-warnings", *ytdlp_args(url, None)])
    if res.returncode != 0:
        return None
    try:
        info = json.loads(res.stdout.decode("utf-8", "replace").splitlines()[0])
    except (ValueError, IndexError):
        return None
    formats = info.get("requested_formats") or [info]
    size = 0.0
    for f in formats:
        b = f.get("filesize") or f.get("filesize_approx")
        if not b and f.get("tbr") and info.get("duration"):
            b = f["tbr"] * 1000 / 8 * info["duration"]
        size += float(b or 0)
    if not size:
        return None
    dur = info.get("duration")
    if max_duration and dur and dur > max_duration:
        size *= max_duration / dur
    return size


def check_disk(dest_dir: Path, expected: Optional[float], free_fn=None) -> None:
    free = (free_fn or (lambda p: shutil.disk_usage(p).free))(dest_dir)
    need = max(MIN_FREE_BYTES, 2 * (expected or 0))
    if free < need:
        raise DiskSpaceError(f"not enough disk: {free / 1e9:.1f} GB free, need {need / 1e9:.1f} GB "
                             f"(2x expected {((expected or 0) / 1e9):.1f} GB, min 5 GB)")


def ytdlp_download(url: str, dest_stem: Path, timeout: float = 7200, max_duration: Optional[float] = None,
                   progress=None, runner=None) -> Path:
    from .. import proc

    out_tmpl = str(dest_stem) + ".%(ext)s"
    cmd = [proc.tool("yt-dlp"), "--newline", "--progress", "--merge-output-format", "mp4", "-o", out_tmpl,
           *ytdlp_args(url, max_duration)]

    def on_line(line: str) -> None:
        m = _PCT.search(line)
        if m and progress:
            progress(float(m.group(1)))

    res = (runner or proc.run)(cmd, timeout=timeout, on_line=on_line)
    if res.returncode != 0:
        raise RuntimeError(f"yt-dlp failed: {res.stderr.decode('utf-8', 'replace')[-800:]}")
    matches = sorted(dest_stem.parent.glob(dest_stem.name + ".*"))
    matches = [m for m in matches if m.suffix.lower() in VIDEO_EXTS and ".part" not in m.name]
    if not matches:
        raise RuntimeError("yt-dlp produced no video file")
    return matches[0]


PARTIAL_RE = re.compile(r"^src(\d+)\..*(\.part|\.ytdl|\.part-Frag\d+.*|Frag\d+.*)$")


def clean_partials(db: Database, cfg: AppConfig) -> int:
    """Delete .part/.ytdl/Frag leftovers of sources that will not resume (removed/error/ready/unknown)."""
    root = cfg.data_dir / "sources"
    if not root.is_dir():
        return 0
    keep = {int(r["id"]) for r in db.all("SELECT id FROM sources WHERE status IN ('pending','downloading')")}
    n = 0
    for f in root.rglob("src*"):
        m = PARTIAL_RE.match(f.name)
        if f.is_file() and m and int(m.group(1)) not in keep:
            f.unlink(missing_ok=True)
            n += 1
    if n:
        log.info("removed %d stale partial download file(s)", n)
    return n


Downloader = Callable[..., Path]


def default_downloader(client: Optional[httpx.Client] = None) -> Downloader:
    def _dl(url: str, dest_stem: Path, max_duration: Optional[float] = None, progress=None) -> Path:
        c = client or httpx.Client()
        if is_direct_url(url, c):
            ext = Path(urlparse(url).path).suffix.lower()
            ext = ext if ext in VIDEO_EXTS else ".mp4"
            try:
                size = float(c.head(url, follow_redirects=True, timeout=20).headers.get("content-length") or 0) or None
            except httpx.HTTPError:
                size = None
            check_disk(dest_stem.parent, size)
            return http_download(url, dest_stem.with_suffix(ext), c)
        check_disk(dest_stem.parent, ytdlp_estimate(url, max_duration))
        return ytdlp_download(url, dest_stem, max_duration=max_duration, progress=progress)

    return _dl


def fetch_source(db: Database, cfg: AppConfig, src: dict, downloader: Downloader, progress=None) -> bool:
    """Download one pending URL source, or use a local file in place (never copied). True on success."""
    from ..proc import Interrupted

    db.update("sources", src["id"], status="downloading", attempts=src["attempts"] + 1)
    camp_name = db.campaign_name(src["campaign_id"]) or "campaign"
    camp = cfg.campaign(camp_name)
    max_dur = camp.file_source.max_duration if camp and camp.source_mode == "file" else None
    try:
        uri = src["uri"]
        if uri.startswith(("http://", "https://")):
            dest_dir = cfg.data_dir / "sources" / slug(camp_name)
            dest_dir.mkdir(parents=True, exist_ok=True)
            try:
                local = downloader(uri, dest_dir / f"src{src['id']}", max_duration=max_dur, progress=progress)
            except TypeError:  # simple downloaders (tests, custom) take (url, dest_stem)
                local = downloader(uri, dest_dir / f"src{src['id']}")
        else:
            local = Path(uri)  # processed in place: local footage is never copied into data/
            if not local.is_file():
                raise FileNotFoundError(uri)
        info = media.probe(local)
        if not info.has_video or info.duration <= 0:
            raise RuntimeError("downloaded file has no video stream")
        db.update("sources", src["id"], status="ready", local_path=str(local), duration=info.duration,
                  width=info.width, height=info.height, error=None)
        log.info("source %d ready: %s (%.0fs %dx%d)", src["id"], local, info.duration, info.width, info.height)
        return True
    except Interrupted:
        db.update("sources", src["id"], status="pending", attempts=src["attempts"])  # resume after restart
        raise
    except DiskSpaceError as e:
        db.update("sources", src["id"], status="error", error=str(e)[:1000])
        db.log_error("file_source", f"source {src['id']}: {e}")
        from ..alerts import alert

        alert(db, f"disk_space:{src['id']}", f"Download aborted for {camp_name}: {e}\n{src['uri']}", cfg.ops.alert_cooldown_h)
        return False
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
