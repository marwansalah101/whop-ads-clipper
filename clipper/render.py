"""Render a 1080x1920 captioned clip with ffmpeg (one render at a time).

Pipeline (single ffmpeg invocation):
  input seek -> layout (split / center_crop / blur_fit) -> edit style
  (punch_in overlay, slow-mo trim/concat) -> ASS (hook + word-by-word captions)
  -> libx264 (bitrate capped so the file fits Telegram's 50 MB) + loudnorm audio.
"""
from __future__ import annotations

import logging
import re
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from . import media
from .config import Crop, RenderCfg
from .errors import MediaError
from .heavy import heavy_job
from .transcribe import Word

log = logging.getLogger(__name__)

SLOWMO_FACTOR = 2.0
SLOWMO_SPAN = 1.6  # seconds of source slowed down
PUNCH_SPAN = 3.0
PUNCH_ZOOM = 1.2


@dataclass
class RenderJob:
    media_path: str
    start: float
    end: float
    out_path: str
    layout: str = "blur_fit"  # split|center_crop|blur_fit
    edit_style: str = "standard"
    hook: str = ""
    words: list[Word] = field(default_factory=list)  # media-relative times
    peak_t: Optional[float] = None  # media-relative
    facecam_crop: Optional[Crop] = None
    content_crop: Optional[Crop] = None
    keep_original_audio: bool = False
    has_audio: bool = True


class TimeMap:
    """Maps clip-relative source time -> output time (only slow-mo changes it)."""

    def __init__(self, duration: float, slow: Optional[tuple[float, float]] = None, factor: float = SLOWMO_FACTOR):
        self.duration = duration
        self.slow = slow
        self.factor = factor

    def __call__(self, t: float) -> float:
        if not self.slow:
            return t
        a, b = self.slow
        if t <= a:
            return t
        if t <= b:
            return a + (t - a) * self.factor
        return t + (b - a) * (self.factor - 1)

    @property
    def out_duration(self) -> float:
        return self(self.duration)


# ----------------------------------------------------------------------------- ASS
_NON_BMP = re.compile("[\U00010000-\U0010FFFF]")


def ass_clean(text: str) -> str:
    text = _NON_BMP.sub("", text)
    text = text.replace("\\", "").replace("{", "(").replace("}", ")").replace("\n", " ")
    return " ".join(text.split())


def wrap_lines(text: str, max_chars: int) -> str:
    words, lines, cur = text.split(), [], ""
    for w in words:
        if cur and len(cur) + 1 + len(w) > max_chars:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        lines.append(cur)
    return "\\N".join(lines)


def ass_time(t: float) -> str:
    t = max(0.0, t)
    cs = int(round(t * 100))
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def build_ass(job: RenderJob, cfg: RenderCfg, tmap: TimeMap) -> str:
    W, H = cfg.width, cfg.height
    font = cfg.font
    cap_size = int(H * 0.040)
    hook_size = int(H * 0.036)
    split = job.layout == "split"
    cap_align, cap_margin = (5, 0) if split else (2, int(H * 0.27))
    lines = [
        "[Script Info]", "ScriptType: v4.00+", f"PlayResX: {W}", f"PlayResY: {H}", "WrapStyle: 0",
        "ScaledBorderAndShadow: yes", "YCbCr Matrix: TV.709", "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
        "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Caption,{font},{cap_size},&H00FFFFFF,&H0000FFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,{max(4, cap_size // 12)},2,{cap_align},70,70,{cap_margin},1",
        f"Style: Hook,{font},{hook_size},&H00000000,&H00000000,&H00FFFFFF,&H00000000,-1,0,0,0,100,100,0,0,3,{max(10, hook_size // 4)},0,8,90,90,{int(H * 0.13)},1",
        f"Style: Banner,{font},{int(hook_size * 0.9)},&H00FFFFFF,&H00FFFFFF,&H000000E0,&H00000000,-1,0,0,0,100,100,2,0,3,{max(8, hook_size // 5)},0,8,90,90,{int(H * 0.13)},1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    out_dur = tmap.out_duration
    hook = ass_clean(job.hook)
    peak_rel = None if job.peak_t is None else job.peak_t - job.start
    if hook:
        if job.edit_style == "text_theory":
            hook_end = out_dur
        else:
            hook_end = min(cfg.hook_seconds, out_dur)
        lines.append(f"Dialogue: 2,{ass_time(0)},{ass_time(hook_end)},Hook,,0,0,0,,{wrap_lines(hook, 22)}")
        if job.edit_style == "wait_for_it" and peak_rel is not None:
            peak_out = tmap(peak_rel)
            if peak_out > hook_end + 1.0:
                lines.append(f"Dialogue: 2,{ass_time(hook_end)},{ass_time(peak_out)},Banner,,0,0,0,,WAIT FOR IT...")
    # word-by-word captions
    ws = []
    for w in job.words:
        rs, re_ = w.start - job.start, w.end - job.start
        if re_ <= 0 or rs >= job.end - job.start:
            continue
        txt = ass_clean(w.text)
        if txt:
            ws.append((tmap(max(rs, 0.0)), tmap(min(re_, job.end - job.start)), txt))
    n = max(1, cfg.caption_words_per_line)
    for ci in range(0, len(ws), n):
        chunk = ws[ci:ci + n]
        for j, (s, e, _t) in enumerate(chunk):
            nxt = ws[ci + j + 1][0] if ci + j + 1 < len(ws) else None
            if nxt is None:
                end = e + 0.3  # let the last word linger briefly
            elif nxt - e < 0.6:
                end = nxt  # close small gaps so captions don't flicker
            else:
                end = e
            if end - s < 0.05:
                end = s + 0.05
            parts = []
            for k, (_s2, _e2, t2) in enumerate(chunk):
                t2 = t2.upper()
                parts.append("{\\c&H0000FFFF&}" + t2 + "{\\c&H00FFFFFF&}" if k == j else t2)
            lines.append(f"Dialogue: 1,{ass_time(s)},{ass_time(min(end, out_dur))},Caption,,0,0,0,,{' '.join(parts)}")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------- filtergraph
def _crop_expr(c: Crop) -> str:
    return f"crop=w=iw*{c.w:.4f}:h=ih*{c.h:.4f}:x=iw*{c.x:.4f}:y=ih*{c.y:.4f}"


def _fill(w: int, h: int) -> str:
    return f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h}"


def _even(x: float) -> int:
    return int(round(x / 2.0)) * 2


def slow_span(job: RenderJob, dur: float) -> Optional[tuple[float, float]]:
    if job.edit_style != "slowmo_detail" or job.keep_original_audio:
        return None
    peak = (job.peak_t - job.start) if job.peak_t is not None else dur * 0.5
    a = min(max(0.5, peak - SLOWMO_SPAN / 2), dur - SLOWMO_SPAN - 0.5)
    if a < 0.5:
        return None
    return round(a, 3), round(a + SLOWMO_SPAN, 3)


def build_filtergraph(job: RenderJob, cfg: RenderCfg, ass_path: str, dur: float) -> tuple[str, Optional[str], TimeMap]:
    W, H = cfg.width, cfg.height
    f: list[str] = []
    src = "[0:v]"
    pre = _crop_expr(job.content_crop) + "," if job.content_crop and job.layout != "split" else ""
    if job.layout == "split":
        hf = _even(H * cfg.facecam_ratio)
        hc = H - hf
        face = _crop_expr(job.facecam_crop) + "," if job.facecam_crop else ""
        cont = _crop_expr(job.content_crop) + "," if job.content_crop else ""
        f.append(f"{src}split=2[sf][sc]")
        f.append(f"[sf]{face}{_fill(W, hf)}[top]")
        f.append(f"[sc]{cont}{_fill(W, hc)}[bot]")
        f.append("[top][bot]vstack=inputs=2,setsar=1[base]")
    elif job.layout == "center_crop":
        f.append(f"{src}{pre}{_fill(W, H)},setsar=1[base]")
    else:  # blur_fit
        bw, bh = _even(W / 4), _even(H / 4)
        f.append(f"{src}{pre}split=2[bgsrc][fgsrc]")
        f.append(f"[bgsrc]{_fill(bw, bh)},boxblur=10:2,scale={W}:{H}[bg]")
        f.append(f"[fgsrc]scale={W}:{H}:force_original_aspect_ratio=decrease[fg]")
        f.append("[bg][fg]overlay=(W-w)/2:(H-h)/2,setsar=1[base]")
    vlabel = "[base]"

    if job.edit_style == "punch_in":
        peak = (job.peak_t - job.start) if job.peak_t is not None else dur * 0.4
        p0 = max(0.0, min(peak - 0.3, dur - 1.0))
        p1 = min(dur, p0 + PUNCH_SPAN)
        zw, zh = _even(W * PUNCH_ZOOM), _even(H * PUNCH_ZOOM)
        f.append(f"{vlabel}split=2[pa][pb]")
        f.append(f"[pb]scale={zw}:{zh},crop={W}:{H}[pz]")
        f.append(f"[pa][pz]overlay=0:0:enable='between(t,{p0:.3f},{p1:.3f})'[styled]")
        vlabel = "[styled]"

    slow = slow_span(job, dur)
    tmap = TimeMap(dur, slow)
    alabel: Optional[str] = "[0:a]" if job.has_audio else None
    if slow:
        a, b = slow
        f.append(f"{vlabel}split=3[v0][v1][v2]")
        f.append(f"[v0]trim=0:{a},setpts=PTS-STARTPTS[w0]")
        f.append(f"[v1]trim={a}:{b},setpts={SLOWMO_FACTOR}*(PTS-STARTPTS)[w1]")
        f.append(f"[v2]trim={b},setpts=PTS-STARTPTS[w2]")
        if alabel:
            f.append(f"{alabel}asplit=3[a0][a1][a2]")
            f.append(f"[a0]atrim=0:{a},asetpts=PTS-STARTPTS[b0]")
            f.append(f"[a1]atrim={a}:{b},asetpts=PTS-STARTPTS,atempo={1 / SLOWMO_FACTOR}[b1]")
            f.append(f"[a2]atrim={b},asetpts=PTS-STARTPTS[b2]")
            f.append("[w0][b0][w1][b1][w2][b2]concat=n=3:v=1:a=1[slowv][slowa]")
            alabel = "[slowa]"
        else:
            f.append("[w0][w1][w2]concat=n=3:v=1:a=0[slowv]")
        vlabel = "[slowv]"

    fontsdir = f":fontsdir={media.escape_filter_path(cfg.fonts_dir)}" if cfg.fonts_dir else ""
    f.append(f"{vlabel}fps={cfg.fps},ass={media.escape_filter_path(ass_path)}{fontsdir},format=yuv420p[vout]")

    if alabel:
        chain = "aresample=48000"
        if not job.keep_original_audio:
            chain = f"loudnorm=I={cfg.loudnorm_i}:TP=-1.5:LRA=11,aresample=48000"
        f.append(f"{alabel}{chain},aformat=channel_layouts=stereo[aout]")
        alabel = "[aout]"
    return ";".join(f), alabel, tmap


def video_kbps_cap(cfg: RenderCfg, out_dur: float) -> int:
    budget_bits = cfg.max_file_mb * 8_000_000 * 0.92
    kbps = budget_bits / max(out_dur, 1.0) / 1000 - cfg.audio_bitrate_k
    return int(max(800, min(kbps, 12000)))


def build_command(job: RenderJob, cfg: RenderCfg, ass_path: str) -> tuple[list[str], TimeMap]:
    dur = job.end - job.start
    graph, alabel, tmap = build_filtergraph(job, cfg, ass_path, dur)
    out_dur = tmap.out_duration
    kbps = video_kbps_cap(cfg, out_dur)
    cmd = [media.FFMPEG, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
           "-threads", str(cfg.threads),  # decoder threads too (fewer frame buffers in flight)
           "-ss", f"{job.start:.3f}", "-t", f"{dur:.3f}", "-i", job.media_path]
    if alabel is None:
        cmd += ["-f", "lavfi", "-t", f"{out_dur:.3f}", "-i", "anullsrc=r=48000:cl=stereo"]
    cmd += ["-filter_complex", graph, "-filter_complex_threads", str(cfg.threads), "-map", "[vout]"]
    cmd += ["-map", alabel if alabel else "1:a"]
    cmd += ["-c:v", "libx264", "-preset", cfg.preset, "-crf", str(cfg.crf), "-maxrate", f"{kbps}k",
            "-bufsize", f"{kbps * 2}k", "-profile:v", "high", "-pix_fmt", "yuv420p", "-r", str(cfg.fps),
            "-g", str(cfg.fps * 2), "-threads", str(cfg.threads),
            "-c:a", "aac", "-b:a", f"{cfg.audio_bitrate_k}k", "-ar", "48000", "-ac", "2",
            "-t", f"{out_dur:.3f}", "-movflags", "+faststart", job.out_path]
    return cmd, tmap


def progress_parser(total_s: float, cb):
    """ffmpeg ``-progress pipe:1`` lines -> percentage callback."""
    def on_line(line: str) -> None:
        if cb and line.startswith(("out_time_us=", "out_time_ms=")):
            try:
                us = int(line.split("=", 1)[1])
            except ValueError:
                return
            cb(min(100.0, 100.0 * us / 1e6 / max(total_s, 0.1)))
    return on_line


def render(job: RenderJob, cfg: RenderCfg, workdir: Optional[str] = None, progress=None) -> media.ProbeInfo:
    """Render ``job`` and verify the output. Raises MediaError on failure."""
    Path(job.out_path).parent.mkdir(parents=True, exist_ok=True)
    tmp_out = str(Path(job.out_path).with_suffix(".part.mp4"))
    with heavy_job("render"), tempfile.TemporaryDirectory(dir=workdir) as td:
        ass_path = str(Path(td) / "subs.ass")
        dur = job.end - job.start
        tmap = TimeMap(dur, slow_span(job, dur))
        Path(ass_path).write_text(build_ass(job, cfg, tmap), encoding="utf-8")
        job_tmp = RenderJob(**{**job.__dict__, "out_path": tmp_out})
        cmd, tmap = build_command(job_tmp, cfg, ass_path)
        log.info("rendering %s [%.2f-%.2f] style=%s layout=%s", Path(job.media_path).name, job.start, job.end, job.edit_style, job.layout)
        try:
            cmd = cmd[:-1] + ["-progress", "pipe:1", "-nostats", cmd[-1]]
            media.run(cmd, timeout=cfg.timeout_s, on_line=progress_parser(tmap.out_duration, progress))
        except MediaError:
            Path(tmp_out).unlink(missing_ok=True)
            raise
    info = media.probe(tmp_out)
    problems = []
    if info.width != cfg.width or info.height != cfg.height:
        problems.append(f"size {info.width}x{info.height}")
    if abs(info.duration - tmap.out_duration) > 1.0:
        problems.append(f"duration {info.duration:.2f} != {tmap.out_duration:.2f}")
    if info.size_bytes > cfg.max_file_mb * 1_000_000 * 1.08:
        problems.append(f"file too large ({info.size_bytes / 1e6:.1f} MB)")
    if not info.has_audio:
        problems.append("no audio track")
    if problems:
        Path(tmp_out).unlink(missing_ok=True)
        raise MediaError("render verification failed: " + ", ".join(problems))
    Path(tmp_out).replace(job.out_path)
    return info
