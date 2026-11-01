"""Look-only previews (nothing in the database changes, nothing is queued).

* ``python -m clipper preview-headline "<text>" [--frame img|video] [--out file.png]``: the headline
  block over a sample frame in the real 1080x1920 layout (blurred fill, full-width video, block bottom
  overlapping the video top), as a PNG.  Tune ``headline:`` in config.yaml and run it again.
* ``python -m clipper preview-clip <clip id>``: renders an existing clip with the current style to
  ``data/renders/preview/clip<id>.mp4`` (+ a PNG of its first second).
"""
from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import Optional

from . import media
from .config import AppConfig
from .headline import render_headline_cfg
from .story_render import StoryRenderJob, fg_box

log = logging.getLogger(__name__)


def preview_dir(cfg: AppConfig) -> Path:
    d = Path(cfg.data_dir) / "renders" / "preview"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _sample_frame(frame: Optional[str], td: Path):
    """PIL image of the sample frame: an image file, a frame 30% into a video, or a neutral test card."""
    from PIL import Image, ImageDraw

    if frame:
        p = Path(frame)
        if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
            return Image.open(p).convert("RGB")
        out = td / "frame.png"
        dur = media.probe(str(p)).duration
        media.run([media.FFMPEG, "-nostdin", "-loglevel", "error", "-y", "-ss", f"{dur * 0.3:.2f}", "-i", str(p),
                   "-frames:v", "1", str(out)], timeout=120)
        return Image.open(out).convert("RGB")
    img = Image.new("RGB", (1920, 1080), (40, 44, 52))
    d = ImageDraw.Draw(img)
    for i, c in enumerate([(200, 60, 60), (60, 160, 90), (60, 90, 200), (220, 180, 60), (150, 80, 200)]):
        d.rectangle((i * 384, 0, i * 384 + 383, 1080), fill=c)
    d.ellipse((760, 260, 1160, 660), fill=(235, 205, 180))
    return img


def compose(cfg: AppConfig, text: str, frame_img, out: Path, td: Path) -> Path:
    from PIL import Image, ImageEnhance, ImageFilter

    h = cfg.headline.effective()
    W, H = cfg.render.width, cfg.render.height
    sw, sh = frame_img.size
    if h.background == "black":
        bg = Image.new("RGBA", (W, H), (0, 0, 0, 255))
    else:  # fill, blur, darken (plain text gets the darker fill it needs)
        scale = max(W / sw, H / sh)
        bg = frame_img.resize((int(sw * scale) + 1, int(sh * scale) + 1), Image.BILINEAR)
        left, top = (bg.width - W) // 2, (bg.height - H) // 2
        bg = bg.crop((left, top, left + W, top + H)).filter(ImageFilter.GaussianBlur(cfg.render.bg_blur_sigma / 2))
        darken = h.blur_darken if h.style == "plain" else cfg.render.bg_darken
        bg = ImageEnhance.Brightness(bg).enhance(1.0 - darken).convert("RGBA")
    fw, fh = fg_box(sw, sh, cfg.render)
    fg = frame_img.resize((fw, fh), Image.LANCZOS).convert("RGBA")
    cy = cfg.render.fg_center * H
    fg_top = int(round(cy - fh / 2))
    bg.alpha_composite(fg, ((W - fw) // 2, fg_top))
    hl = render_headline_cfg(text, td / "headline.png", cfg.headline, width=W, font_dirs=(Path(cfg.data_dir) / "fonts",))
    hl_img = Image.open(hl.path)
    if h.style == "plain":
        y = int(max(20, fg_top - h.gap_px - hl.block_bottom))
    else:
        y = int(max(40, fg_top + h.overlap_px - hl.block_bottom))
    bg.alpha_composite(hl_img, (0, y))
    out.parent.mkdir(parents=True, exist_ok=True)
    bg.convert("RGB").save(out)
    log.info("preview %s: %s style, %d line(s) %s, font %s at %d px", out, h.style, len(hl.lines), hl.lines,
             hl.font_path, hl.font_px)
    return out


def preview_headline(cfg: AppConfig, text: str, frame: Optional[str] = None, out: Optional[str] = None) -> Path:
    target = Path(out) if out else preview_dir(cfg) / "headline.png"
    with tempfile.TemporaryDirectory() as td:
        return compose(cfg, text, _sample_frame(frame, Path(td)), target, Path(td))


def load_clip(worker, clip_id: int):
    db, cfg = worker.db, worker.cfg
    row = db.one("SELECT * FROM clips WHERE id = ?", (clip_id,))
    if row is None:
        raise SystemExit(f"no clip {clip_id}")
    clip = dict(row)
    name = db.campaign_name(clip["campaign_id"])
    camp = cfg.campaign(name) if name else None
    if camp is None:
        raise SystemExit(f"clip {clip_id}: campaign {name!r} is not in config.yaml")
    return clip, camp


def new_copy(worker, clip_id: int) -> dict:
    """Regenerate headline + caption for a clip (current voice rules + self-check). No DB writes."""
    from .approval import regenerate_copy

    clip, camp = load_clip(worker, clip_id)
    cand = worker.db.one("SELECT streamer FROM candidates WHERE id = ?", (clip["candidate_id"],))
    try:
        providers = worker.provider_factory(worker.cfg) or []
    except Exception as e:
        log.warning("no LLM providers: %s", e)
        providers = []
    providers = list(providers) if isinstance(providers, (list, tuple)) else [providers]
    res = regenerate_copy(clip, camp, worker.cfg, providers, cand["streamer"] if cand else None)
    res["old_headline"], res["old_caption"] = clip["hook"], clip["caption"]
    return res


def preview_clip(worker, clip_id: int, headline: Optional[str] = None) -> Path:
    """Render clip ``clip_id`` in the current style to data/renders/preview/ (DB untouched).
    ``headline`` overrides the stored one for this preview only."""
    db, cfg = worker.db, worker.cfg
    row = db.one("SELECT * FROM clips WHERE id = ?", (clip_id,))
    if row is None:
        raise SystemExit(f"no clip {clip_id}")
    clip = dict(row)
    if headline:
        clip["hook"] = headline
    name = db.campaign_name(clip["campaign_id"])
    camp = cfg.campaign(name) if name else None
    if camp is None:
        raise SystemExit(f"clip {clip_id}: campaign {name!r} is not in config.yaml")
    if not Path(clip["media_path"]).is_file():
        raise SystemExit(f"clip {clip_id}: source media {clip['media_path']} is gone")
    out = preview_dir(cfg) / f"clip{clip_id}.mp4"
    worker._render_story(clip, camp, out)
    png = out.with_suffix(".png")
    media.run([media.FFMPEG, "-nostdin", "-loglevel", "error", "-y", "-ss", "1.0", "-i", str(out), "-frames:v", "1",
               str(png)], timeout=120)
    return out


__all__ = ["preview_headline", "preview_clip", "StoryRenderJob"]
