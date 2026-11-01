"""Render the "headline" style: 2-6 story segments -> 1080x1920.

Per segment (each its own ``-ss/-t`` input, so unused footage is never decoded):
  background = the segment scaled to fill, gaussian-blurred (done at 1/4 resolution, sigma/4,
  which looks the same as sigma ~40 at full size for a fraction of the CPU) and darkened ~15 %;
  foreground = the source full width (16:9 -> 1080x608), per-segment zoom (1.0 action,
  1.25-1.4 reaction centred on a face, 0.85 reveal), centred at ~52 % height.
Segments are hard cuts; audio uses a real 2-frame ``acrossfade`` (each inner edge is padded by
half the fade, so the audio stays exactly as long as the video).  The Pillow headline PNG sits
on top for the whole clip with its bottom ~20 px over the foreground.  Optional word captions
come from transcribing the *final* audio (never from source-chunk timestamps).
"""
from __future__ import annotations

import logging
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from . import media
from .config import RenderCfg
from .errors import MediaError
from .config import HeadlineCfg
from .headline import render_headline_cfg
from .heavy import heavy_job
from .story import StorySegment, total_length
from .transcribe import Word

log = logging.getLogger(__name__)



@dataclass
class StoryRenderJob:
    media_path: str
    segments: list[StorySegment]
    headline: str
    out_path: str
    keep_original_audio: bool = False
    has_audio: bool = True
    src_w: int = 1920
    src_h: int = 1080
    src_fps: float = 30.0
    captions: Optional[list[tuple[float, float, str]]] = None   # final-timeline cards
    font_dirs: tuple = ()
    headline_cfg: HeadlineCfg = field(default_factory=HeadlineCfg)


def _even(x: float) -> int:
    return max(2, int(round(x / 2.0)) * 2)


def output_fps(src_fps: float, cfg: RenderCfg) -> int:
    f = src_fps if src_fps and src_fps > 1 else cfg.fps
    return int(min(round(f), cfg.max_fps))


def fg_box(src_w: int, src_h: int, cfg: RenderCfg) -> tuple[int, int]:
    aspect = src_w / src_h if src_h else 16 / 9
    w, h = cfg.width, _even(cfg.width / aspect)
    if h > cfg.fg_max_height:
        h = cfg.fg_max_height
        w = _even(h * aspect)
    return w, h


def layout(job: StoryRenderJob, cfg: RenderCfg, block_bottom: int) -> dict:
    """``block_bottom``: y of the headline's bottom edge inside its PNG.

    plain: the text ends ``gap_px`` above the video; box: the block overlaps the video top by ``overlap_px``."""
    h = job.headline_cfg.effective()
    fw, fh = fg_box(job.src_w, job.src_h, cfg)
    cy = cfg.fg_center * cfg.height
    fg_top = cy - fh / 2
    if h.style == "plain":
        hl_y = int(max(20, fg_top - h.gap_px - block_bottom))
    else:
        hl_y = int(max(40, fg_top + h.overlap_px - block_bottom))
    return {"fg_w": fw, "fg_h": fh, "center_y": cy, "fg_top": fg_top, "headline_y": hl_y}


def _pads(segs: list[StorySegment], fade: float) -> list[tuple[float, float]]:
    n = len(segs)
    out = []
    for i, s in enumerate(segs):
        pl = min(fade / 2, s.start) if i > 0 else 0.0
        pr = fade / 2 if i < n - 1 else 0.0
        out.append((pl, pr))
    return out


def audio_graph(job: StoryRenderJob, cfg: RenderCfg, fade: float, normalise: bool) -> tuple[list[str], str]:
    """Filter chains joining the segments' audio with 2-frame crossfades. Returns (chains, out label)."""
    chains, labels = [], []
    for i in range(len(job.segments)):
        chains.append(f"[{i}:a]asetpts=PTS-STARTPTS,aresample=48000,aformat=channel_layouts=stereo[a{i}]")
        labels.append(f"[a{i}]")
    cur = labels[0]
    for i in range(1, len(labels)):
        chains.append(f"{cur}{labels[i]}acrossfade=d={fade:.4f}:c1=tri:c2=tri[x{i}]")
        cur = f"[x{i}]"
    if normalise:
        chains.append(f"{cur}loudnorm=I={cfg.loudnorm_i}:TP=-1.5:LRA=11,aresample=48000[aout]")
    else:
        chains.append(f"{cur}anull[aout]")
    return chains, "[aout]"


def segment_inputs(job: StoryRenderJob, fade: float) -> list[str]:
    args: list[str] = []
    for s, (pl, pr) in zip(job.segments, _pads(job.segments, fade)):
        args += ["-ss", f"{s.start - pl:.3f}", "-t", f"{s.length + pl + pr:.3f}", "-i", job.media_path]
    return args


def build_command(job: StoryRenderJob, cfg: RenderCfg, headline_png: str, block_bottom: int,
                  ass_path: Optional[str] = None) -> tuple[list[str], float]:
    fps = output_fps(job.src_fps, cfg)
    fade = 2.0 / fps
    W, H = cfg.width, cfg.height
    L = layout(job, cfg, block_bottom)
    total = total_length(job.segments)
    n = len(job.segments)
    pads = _pads(job.segments, fade)
    bw, bh = _even(W / 4), _even(H / 4)
    h = job.headline_cfg.effective()
    black = h.background == "black"
    # white plain text has no stroke: over a blurred fill it needs a much darker background
    darken = 1.0 - (h.blur_darken if h.style == "plain" else cfg.bg_darken)
    chains: list[str] = []
    for i, (s, (pl, _pr)) in enumerate(zip(job.segments, pads)):
        head = (f"[{i}:v]trim=start={pl:.4f}:duration={s.length:.4f},setpts=PTS-STARTPTS,fps={fps},setsar=1")
        if black:
            chains.append(f"{head}[f{i}]")
        else:
            chains.append(f"{head},split=2[b{i}][f{i}]")
            chains.append(f"[b{i}]scale={bw}:{bh}:force_original_aspect_ratio=increase:flags=bilinear,crop={bw}:{bh},"
                          f"gblur=sigma={cfg.bg_blur_sigma / 4:.1f},"
                          f"colorchannelmixer=rr={darken:.3f}:gg={darken:.3f}:bb={darken:.3f},"
                          f"scale={W}:{H}:flags=bicubic[bg{i}]")
        if s.zoom > 1.001:
            z = s.zoom
            fg = (f"crop=w=iw/{z:.3f}:h=ih/{z:.3f}:x='min(max({s.cx:.3f}*iw-ow/2,0),iw-ow)':"
                  f"y='min(max({s.cy:.3f}*ih-oh/2,0),ih-oh)',scale={L['fg_w']}:{L['fg_h']}:flags=lanczos")
        elif s.zoom < 0.999:
            fg = f"scale={_even(L['fg_w'] * s.zoom)}:{_even(L['fg_h'] * s.zoom)}:flags=lanczos"
        else:
            fg = f"scale={L['fg_w']}:{L['fg_h']}:flags=lanczos"
        if black:  # solid black 9:16 canvas: pad instead of blur + overlay (cheaper)
            chains.append(f"[f{i}]{fg},pad={W}:{H}:x='(ow-iw)/2':y='{L['center_y']:.1f}-ih/2':color=black,"
                          f"setsar=1[v{i}]")
        else:
            chains.append(f"[f{i}]{fg}[fg{i}]")
            chains.append(f"[bg{i}][fg{i}]overlay=x=(W-w)/2:y={L['center_y']:.1f}-h/2,setsar=1[v{i}]")
    chains.append("".join(f"[v{i}]" for i in range(n)) + f"concat=n={n}:v=1:a=0[vc]")
    chains.append(f"[vc][{n}:v]overlay=0:{L['headline_y']}:shortest=1[vh]")
    tail = "[vh]"
    if ass_path:
        chains.append(f"{tail}ass={media.escape_filter_path(ass_path)}[vs]")
        tail = "[vs]"
    chains.append(f"{tail}format=yuv420p[vout]")
    cmd = [media.FFMPEG, "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-threads", str(cfg.threads)]
    cmd += segment_inputs(job, fade)
    cmd += ["-loop", "1", "-framerate", str(fps), "-t", f"{total:.3f}", "-i", headline_png]
    if job.has_audio:
        a_chains, a_label = audio_graph(job, cfg, fade, normalise=not job.keep_original_audio)
        chains += a_chains
    else:
        cmd += ["-f", "lavfi", "-t", f"{total:.3f}", "-i", "anullsrc=r=48000:cl=stereo"]
        a_label = f"{n + 1}:a"
    budget_bits = cfg.max_file_mb * 8_000_000 * 0.92
    kbps = int(max(1500, min(budget_bits / max(total, 1.0) / 1000 - cfg.story_audio_k, 16000)))
    cmd += ["-filter_complex", ";".join(chains), "-filter_complex_threads", str(cfg.threads),
            "-map", "[vout]", "-map", a_label, "-sws_flags", "lanczos",
            "-c:v", "libx264", "-preset", cfg.story_preset, "-crf", str(cfg.story_crf), "-profile:v", "high",
            "-pix_fmt", "yuv420p", "-maxrate", f"{kbps}k", "-bufsize", f"{kbps * 2}k", "-r", str(fps),
            "-g", str(fps * 2), "-threads", str(cfg.threads),
            "-c:a", "aac", "-b:a", f"{cfg.story_audio_k}k", "-ar", "48000", "-ac", "2",
            "-t", f"{total:.3f}", "-movflags", "+faststart", job.out_path]
    return cmd, total


# ------------------------------------------------------------------------------------- music guard
MUSIC_MIN_UNDER_DB = 18.0


def music_gain_db(voice_lufs: float, music_lufs: float, under_db: float = MUSIC_MIN_UNDER_DB) -> float:
    """Gain for a music bed so it sits at least 18 dB under the original audio.

    clipper adds no music today (style_defaults: original audio only); any future music bed must be
    mixed through ``music_mix_filter`` so this floor can't be bypassed.
    """
    return (voice_lufs - max(under_db, MUSIC_MIN_UNDER_DB)) - music_lufs


def music_mix_filter(voice: str, music: str, voice_lufs: float, music_lufs: float, out: str = "[amix]",
                     under_db: float = MUSIC_MIN_UNDER_DB) -> str:
    g = music_gain_db(voice_lufs, music_lufs, under_db)
    return (f"{music}volume={g:.2f}dB[mbed];{voice}[mbed]amix=inputs=2:duration=first:normalize=0{out}")


# ------------------------------------------------------------------------------------- captions
def final_audio_wav(job: StoryRenderJob, cfg: RenderCfg, out_wav: str) -> str:
    """The clip's final audio track (same cuts + crossfades) as 16 kHz mono, for caption transcription."""
    fps = output_fps(job.src_fps, cfg)
    fade = 2.0 / fps
    chains, label = audio_graph(job, cfg, fade, normalise=False)
    cmd = [media.FFMPEG, "-nostdin", "-hide_banner", "-loglevel", "error", "-y", *segment_inputs(job, fade),
           "-filter_complex", ";".join(chains), "-map", label, "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
           "-t", f"{total_length(job.segments):.3f}", out_wav]
    media.run(cmd, timeout=600)
    return out_wav


_PUNCT_END = re.compile(r"[.!?,;:…]$")


def caption_cards(words: list[Word], max_words: int = 4, min_words: int = 2, gap_s: float = 0.35,
                  total: Optional[float] = None) -> list[tuple[float, float, str]]:
    """Phrase cards of 2-4 words from FINAL-clip word timestamps; no overlaps, no repeated cards."""
    words = [w for w in sorted(words, key=lambda w: w.start) if w.text.strip()]
    groups: list[list[Word]] = []
    cur: list[Word] = []
    for w in words:
        if cur and (len(cur) >= max_words or w.start - cur[-1].end > gap_s
                    or (len(cur) >= min_words and _PUNCT_END.search(cur[-1].text))):
            groups.append(cur)
            cur = []
        cur.append(w)
    if cur:
        if groups and len(cur) < min_words and cur[0].start - groups[-1][-1].end <= gap_s and len(groups[-1]) < max_words:
            groups[-1].extend(cur)
        else:
            groups.append(cur)
    cards: list[tuple[float, float, str]] = []
    for g in groups:
        text = " ".join(w.text.strip() for w in g)
        start, end = g[0].start, g[-1].end + 0.15
        if cards and text.lower() == cards[-1][2].lower():  # whisper sometimes repeats a phrase
            cards[-1] = (cards[-1][0], max(cards[-1][1], end), cards[-1][2])
            continue
        cards.append((start, end, text))
    out = []
    for i, (s, e, t) in enumerate(cards):
        nxt = cards[i + 1][0] if i + 1 < len(cards) else (total if total is not None else e)
        e = min(e, nxt)
        if e - s >= 0.2:
            out.append((round(s, 3), round(e, 3), t))
    return out


def captions_ass(cards: list[tuple[float, float, str]], cfg: RenderCfg) -> str:
    from .render import ass_clean, ass_time

    W, H = cfg.width, cfg.height
    size = int(H * 0.034)
    lines = ["[Script Info]", "ScriptType: v4.00+", f"PlayResX: {W}", f"PlayResY: {H}", "WrapStyle: 0",
             "ScaledBorderAndShadow: yes", "", "[V4+ Styles]",
             "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
             "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
             f"Style: Caption,{cfg.font},{size},&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,"
             f"{max(4, size // 10)},2,2,80,80,{int(H * 0.2)},1", "", "[Events]",
             "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"]
    for s, e, t in cards:
        lines.append(f"Dialogue: 1,{ass_time(s)},{ass_time(e)},Caption,,0,0,0,,{ass_clean(t).upper()}")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------------- render
def render_story(job: StoryRenderJob, cfg: RenderCfg, workdir: Optional[str] = None,
                 progress: Optional[Callable[[float], None]] = None,
                 transcriber=None) -> media.ProbeInfo:
    """Render the headline-style clip. ``transcriber`` is used only when ``job.captions`` is requested
    as [] (empty list = "words on, transcribe the final clip")."""
    from .render import progress_parser

    Path(job.out_path).parent.mkdir(parents=True, exist_ok=True)
    tmp_out = str(Path(job.out_path).with_suffix(".part.mp4"))
    with heavy_job("render"), tempfile.TemporaryDirectory(dir=workdir) as td:
        hl = render_headline_cfg(job.headline, Path(td) / "headline.png", job.headline_cfg, width=cfg.width,
                                 font_dirs=job.font_dirs)
        ass_path = None
        if job.captions is not None:
            cards = job.captions
            if not cards and transcriber is not None and job.has_audio:
                from .transcribe import transcribe_media

                wav = final_audio_wav(job, cfg, str(Path(td) / "final.wav"))
                segs = transcribe_media(transcriber, wav, workdir=td)  # timestamps ARE the final timeline
                cards = caption_cards([w for s in segs for w in s.words], total=total_length(job.segments))
            if cards:
                ass_path = str(Path(td) / "captions.ass")
                Path(ass_path).write_text(captions_ass(cards, cfg), encoding="utf-8")
        cmd, total = build_command(job, cfg, hl.path, hl.block_bottom, ass_path)
        cmd = cmd[:-1] + ["-progress", "pipe:1", "-nostats", cmd[-1]]
        log.info("rendering story %s: %d segment(s), %.1fs", Path(job.out_path).name, len(job.segments), total)
        try:
            media.run(cmd, timeout=cfg.timeout_s, on_line=progress_parser(total, progress))
        except MediaError:
            Path(tmp_out).unlink(missing_ok=True)
            raise
    info = media.probe(job.out_path)
    problems = []
    if (info.width, info.height) != (cfg.width, cfg.height):
        problems.append(f"size {info.width}x{info.height}")
    if abs(info.duration - total) > 0.5:
        problems.append(f"duration {info.duration:.2f} != {total:.2f}")
    if info.size_bytes > cfg.max_file_mb * 1_000_000 * 1.08:
        problems.append(f"file too large ({info.size_bytes / 1e6:.1f} MB)")
    if problems:
        Path(job.out_path).unlink(missing_ok=True)
        raise MediaError("story render verification failed: " + ", ".join(problems))
    return info
