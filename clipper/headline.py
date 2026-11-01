"""Headline rendering (Pillow -> transparent PNG) and headline-writing rules.

Rendering: black semibold text on white rounded per-line boxes, centred, max 3 balanced lines.
libass can't draw colour emoji, so the headline is drawn with Pillow (raqm layout, which also
handles ZWJ sequences such as ❤️‍🩹) and overlaid by ffmpeg.  Noto Color Emoji is a bitmap
font with a single 109 px strike, so emoji runs are drawn at 109 px and scaled to the line.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

log = logging.getLogger(__name__)

ALLOWED_EMOJI = ("💀", "😭", "🙏", "😂", "🔥", "😳", "❤️‍🩹")
VAGUE_PATTERNS = (
    "left the chat", "wait for it", "wait till the end", "watch till the end", "you won't believe", "you wont believe",
    "nobody expected", "this is crazy", "this is insane", "must watch", "no way", "you have to see", "can't believe what",
    "what happens next", "insane moment", "crazy moment", "this changed everything",
)
# "AI clip page" phrasing: rejected in headlines and post captions (regenerated once, then the fallback)
VOICE_BANNED = (
    "becomes a", "then comes", "turns into", "a whole situation", "chaos ensues", "hilarious", "epic",
    "you won't believe", "you wont believe", "watch as", "the moment when", "listen to", "spot the",
)
VOICE_PUNCT = {";": "semicolon", ":": "colon", "\u2014": "em dash", "\u2013": "dash", " - ": "dash"}
HEADLINE_WORDS = (5, 12)
QUOTE_MAX_WORDS = 6


def _norm_words(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", (text or "").lower().replace("\u2019", "").replace("'", "")))


def voice_problems(text: str) -> list[str]:
    """Plain clip-page voice: no stock AI phrases, no semicolons/colons/dashes."""
    probs = []
    low = " " + _norm_words(text) + " "
    for phrase in VOICE_BANNED:
        if f" {_norm_words(phrase)} " in low:
            probs.append(f"stiff phrase '{phrase}' (write it like texting a friend)")
    for ch, name in VOICE_PUNCT.items():
        if ch in (text or ""):
            probs.append(f"no {name}s")
    return probs


COMMON_TITLE_WORDS = {
    "i", "i'm", "i've", "i'll", "i'd", "omg", "god", "tv", "ai", "ok", "okay", "usa", "us", "america", "american", "nba",
    "nfl", "mid", "the", "then", "when", "after", "before", "while", "why", "what", "how", "who", "his", "her", "their",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday", "twitch", "youtube", "tiktok",
    "instagram", "discord", "chat", "christmas", "halloween", "mr", "mrs", "ms", "dr",
    "he", "she", "they", "we", "you", "this", "that", "these", "those", "his", "my", "our", "a", "an", "everyone",
    "nobody", "someone", "streamer", "guy", "girl", "man", "woman", "kid", "boy", "bro", "mom", "dad", "fans",
    "nothing", "nobody's", "it", "it's", "there", "here", "watch", "when", "if", "even", "just", "first", "last",
}

TEXT_FONT_CANDIDATES = (
    "/usr/local/share/fonts/tiktok-sans/TikTokSans.ttf",
    "/usr/share/fonts/truetype/tiktok-sans/TikTokSans.ttf",
    "/usr/share/fonts/opentype/inter/Inter-SemiBold.otf",
    "/usr/share/fonts/truetype/inter/Inter-SemiBold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
)
EMOJI_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf",
    "/usr/share/fonts/noto/NotoColorEmoji.ttf",
)
EMOJI_STRIKE = 109

# emoji clusters: pictographs + optional variation selector, skin tone, keycap, and ZWJ-joined parts
_PICT = "\U0001F000-\U0001FAFF☀-➿⌀-⏿⬀-⯿←-⇿〰〽㊗㊙©®‼⁉™ℹ"
EMOJI_RE = re.compile(f"[{_PICT}][️\U0001F3FB-\U0001F3FF⃣]*(?:‍[{_PICT}][️\U0001F3FB-\U0001F3FF]*)*")


# ---------------------------------------------------------------------------------------- text
def split_runs(text: str) -> list[tuple[str, bool]]:
    """[(chunk, is_emoji)] preserving order."""
    runs, pos = [], 0
    for m in EMOJI_RE.finditer(text):
        if m.start() > pos:
            runs.append((text[pos:m.start()], False))
        runs.append((m.group(0), True))
        pos = m.end()
    if pos < len(text):
        runs.append((text[pos:], False))
    return [(t, e) for t, e in runs if t]


def visible_len(text: str) -> int:
    """Characters as a reader sees them (an emoji cluster counts as 2)."""
    return sum(2 if e else len(t) for t, e in split_runs(text))


def wrap_balanced(text: str, max_chars: int = 26, max_lines: int = 3, min_lines: int = 1) -> list[str]:
    """Fewest lines (at least ``min_lines``) that fit ``max_chars``, then the most even split."""
    words = text.split()
    if not words:
        return []
    n = len(words)
    lens = [visible_len(w) for w in words]

    def line_len(i: int, j: int) -> int:  # words[i:j]
        return sum(lens[i:j]) + (j - i - 1)

    for lines in range(max(1, min(min_lines, n, max_lines)), max_lines + 1):
        if lines > n:
            break
        best: Optional[tuple[float, list[int]]] = None

        def search(start: int, remaining: int, breaks: list[int]) -> None:
            nonlocal best
            if remaining == 1:
                L = line_len(start, n)
                if L > max_chars:
                    return
                parts = breaks + [n]
                prev, ls = 0, []
                for b in parts:
                    ls.append(line_len(prev, b))
                    prev = b
                key = (max(ls), max(ls) - min(ls))
                if best is None or key < best[0]:
                    best = (key, parts)
                return
            for end in range(start + 1, n - remaining + 2):
                if line_len(start, end) > max_chars:
                    break
                search(end, remaining - 1, breaks + [end])

        search(0, lines, [])
        if best is not None:
            out, prev = [], 0
            for b in best[1]:
                out.append(" ".join(words[prev:b]))
                prev = b
            return out
    # too long for max_lines at max_chars: force max_lines balanced lines (renderer shrinks the font)
    per = max(1, round(n / max_lines))
    return [" ".join(words[i:i + per]) for i in range(0, n, per)][:max_lines - 1] + \
        [" ".join(words[per * (max_lines - 1):])] if n > per * (max_lines - 1) else [" ".join(words)]


# ---------------------------------------------------------------------------------------- fonts
def find_font(explicit: Optional[str], candidates: tuple[str, ...], extra_dirs: tuple[Path, ...] = ()) -> Optional[str]:
    if explicit and Path(explicit).is_file():
        return explicit
    for d in extra_dirs:
        for pat in ("TikTokSans*.ttf", "TikTok*Sans*.ttf"):
            hits = sorted(Path(d).glob(pat)) if Path(d).is_dir() else []
            if hits:
                return str(hits[0])
    for c in candidates:
        if Path(c).is_file():
            return c
    return None


_font_logged: set = set()


def _set_weight(font, weight: int) -> bool:
    """Set the wght axis of a variable font. False for static fonts."""
    try:
        axes = font.get_variation_axes()
    except (OSError, AttributeError):
        return False
    if not axes:
        return False
    values = []
    for ax in axes:
        name = ax.get("name", b"")
        name = name.decode() if isinstance(name, bytes) else str(name)
        if name.lower().startswith("weight"):
            values.append(max(ax.get("minimum", weight), min(ax.get("maximum", weight), weight)))
        else:
            values.append(ax.get("default", ax.get("minimum")))
    font.set_variation_by_axes(values)
    return True


def _ink(font, text: str = "Hamburgefonstiv") -> int:
    return sum(1 for v in font.getmask(text) if v > 127)


def load_text_font(path: str, size: int, weight: int = 600):
    """Load the headline font at ``weight``. Logs (once per file/weight) which file was used and whether
    the weight really applied: a variable font's ink coverage must grow vs. its default instance."""
    from PIL import ImageFont

    font = ImageFont.truetype(path, size, layout_engine=ImageFont.Layout.RAQM)
    base_ink = _ink(font)
    variable = _set_weight(font, weight)
    key = (path, weight)
    if key not in _font_logged:
        _font_logged.add(key)
        family = font.getname()[0] or "?"
        if variable:
            ratio = _ink(font) / max(1, base_ink)
            log.info("headline font %s (%s), weight %d applied (ink x%.2f vs default)", path, family, weight, ratio)
            if weight >= 500 and ratio < 1.1:
                log.warning("headline font %s: weight %d did not make the text heavier; check the font file", path, weight)
        else:
            log.info("headline font %s (%s), static font (weight fixed by the file)", path, family)
    return font


# ---------------------------------------------------------------------------------------- render
@dataclass
class HeadlineImage:
    path: str
    width: int
    height: int
    lines: list[str]
    block_top: int = 0       # y of the white block's top edge inside the PNG
    block_bottom: int = 0    # y of its bottom edge (story_render overlaps this with the video top)
    font_path: str = ""
    font_px: int = 0


def block_mask(widths: list[float], width: int, line_h: int, pad_x: int, pad_y: int, radius: int, top: int,
               height: int, ss: int = 3):
    """The merged text background as an 8-bit mask (``width`` x ``height``).

    Each line gets a rect padded by pad_x/pad_y; with pad_y > 0 neighbouring rects overlap, so the union
    is one shape.  A morphological close (rounds the concave joins where line widths differ) then open
    (rounds the outer corners), both with a disc of ``radius``, gives TikTok's text-background look.
    Drawn at ``ss``x and downsampled for anti-aliased edges.
    """
    import numpy as np
    from PIL import Image

    m = np.zeros((height * ss, width * ss), np.uint8)
    for i, w in enumerate(widths):
        x0, x1 = (width - w) / 2 - pad_x, (width + w) / 2 + pad_x
        y0, y1 = top + i * line_h - pad_y, top + (i + 1) * line_h + pad_y
        m[max(0, int(round(y0 * ss))):int(round(y1 * ss)), max(0, int(round(x0 * ss))):int(round(x1 * ss))] = 255
    r = radius * ss
    if r > 0:
        try:
            import cv2

            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
            pad = r + 2  # OpenCV treats the border as "on" when eroding: keep the shape away from it
            m = cv2.copyMakeBorder(m, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, borderType=cv2.BORDER_CONSTANT, borderValue=0)
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k, borderType=cv2.BORDER_CONSTANT, borderValue=0)
            m = m[pad:-pad, pad:-pad]
        except ImportError:  # no OpenCV: square-ish corners via Pillow min/max filters
            from PIL import ImageFilter

            im = Image.fromarray(m)
            size = 2 * (r // 2) + 1
            im = im.filter(ImageFilter.MaxFilter(size)).filter(ImageFilter.MinFilter(size))
            im = im.filter(ImageFilter.MinFilter(size)).filter(ImageFilter.MaxFilter(size))
            m = np.array(im)
    return Image.fromarray(m).resize((width, height), Image.LANCZOS)


def render_headline(text: str, out_path: str | Path, width: int = 1080, size: int = 66, max_chars: int = 22,
                    max_lines: int = 3, text_font: Optional[str] = None, emoji_font: Optional[str] = None,
                    font_dirs: tuple[Path, ...] = (), radius: int = 20, pad_x: int = 24, pad_y: int = 10,
                    line_height: float = 1.12, weight: int = 600, min_lines: int = 2,
                    side_margin: int = 40) -> HeadlineImage:
    """Black text on one merged white block, centred. Emoji are drawn at cap height."""
    from PIL import Image, ImageDraw, ImageFont

    tf_path = find_font(text_font, TEXT_FONT_CANDIDATES, font_dirs)
    if tf_path is None:
        raise RuntimeError("no headline font found (install TikTok Sans or fonts-inter)")
    ef_path = find_font(emoji_font, EMOJI_FONT_CANDIDATES)
    lines = wrap_balanced(" ".join(text.split()), max_chars, max_lines, min_lines)
    emoji = ImageFont.truetype(ef_path, EMOJI_STRIKE, layout_engine=ImageFont.Layout.RAQM) if ef_path else None

    def layout(px: int):
        font = load_text_font(tf_path, px, weight)
        cap_h = font.getbbox("H", anchor="ls")
        cap_h = cap_h[3] - cap_h[1]
        emoji_h = max(1, round(cap_h * 1.12))

        def emoji_img(run: str):
            tmp = Image.new("RGBA", (EMOJI_STRIKE * 4 * max(1, len(run)), int(EMOJI_STRIKE * 1.4)), (0, 0, 0, 0))
            ImageDraw.Draw(tmp).text((0, 0), run, font=emoji, embedded_color=True)
            bbox = tmp.getbbox()
            if bbox is None:
                return None
            tmp = tmp.crop(bbox)
            w = max(1, round(tmp.width * emoji_h / tmp.height))
            return tmp.resize((w, emoji_h), Image.LANCZOS)

        rows = []
        for line in lines:
            parts, lw = [], 0.0
            for t, is_e in split_runs(line):
                if is_e and emoji is not None:
                    im = emoji_img(t)
                    if im is not None:
                        parts.append(("emoji", im, lw))
                        lw += im.width + round(px * 0.06)
                        continue
                parts.append(("text", t, lw))
                lw += font.getlength(t)
            rows.append((parts, lw))
        return font, cap_h, rows

    px = size
    font, cap_h, rows = layout(px)
    while px > 24 and max(lw for _, lw in rows) + 2 * pad_x > width - 2 * side_margin:
        px -= 2  # a long word that can't wrap: shrink rather than overflow the frame
        font, cap_h, rows = layout(px)
    line_h = round(px * line_height)
    margin = pad_y + 4
    top = margin + pad_y
    height = top + len(rows) * line_h + pad_y + margin
    mask = block_mask([lw for _, lw in rows], width, line_h, pad_x, pad_y, radius, top, height)
    canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    canvas.paste(Image.new("RGBA", (width, height), (255, 255, 255, 255)), (0, 0), mask)
    draw = ImageDraw.Draw(canvas)
    for i, (parts, lw) in enumerate(rows):
        x0 = (width - lw) / 2
        baseline = top + i * line_h + (line_h + cap_h) / 2  # caps optically centred in the line
        for kind, item, dx in parts:
            if kind == "text":
                draw.text((x0 + dx, baseline), item, font=font, fill=(0, 0, 0, 255), anchor="ls")
            else:  # emoji sits on the baseline, at cap height
                canvas.alpha_composite(item, (int(round(x0 + dx)), int(round(baseline - item.height))))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return HeadlineImage(str(out_path), width, height, lines, block_top=top - pad_y,
                         block_bottom=top + len(rows) * line_h + pad_y, font_path=tf_path, font_px=px)


def _emoji_font(path: Optional[str]):
    from PIL import ImageFont

    p = find_font(path, EMOJI_FONT_CANDIDATES)
    return ImageFont.truetype(p, EMOJI_STRIKE, layout_engine=ImageFont.Layout.RAQM) if p else None


def _emoji_image(emoji_font, run: str, height: int):
    """Colour emoji run scaled to ``height`` px (Noto has a single 109 px bitmap strike)."""
    from PIL import Image, ImageDraw

    tmp = Image.new("RGBA", (EMOJI_STRIKE * 4 * max(1, len(run)), int(EMOJI_STRIKE * 1.4)), (0, 0, 0, 0))
    ImageDraw.Draw(tmp).text((0, 0), run, font=emoji_font, embedded_color=True)
    bbox = tmp.getbbox()
    if bbox is None:
        return None
    tmp = tmp.crop(bbox)
    w = max(1, round(tmp.width * height / tmp.height))
    return tmp.resize((w, height), Image.LANCZOS)


def _tokens(text: str) -> list[str]:
    """Words for line breaking; trailing emoji stay glued to the word before them (never alone on a line)."""
    out: list[str] = []
    for w in text.split():
        if out and all(e for _, e in split_runs(w)):
            out[-1] = f"{out[-1]} {w}"
        else:
            out.append(w)
    return out


def wrap_by_width(text: str, measure, max_width: float, max_lines: int = 3, min_first: float = 0.4) -> list[str]:
    """Fewest lines that fit ``max_width`` px, then the most balanced (shortest longest line), never a first
    line under ``min_first`` x the longest.  More than ``max_lines`` lines only when nothing else fits."""
    words = _tokens(" ".join(text.split()))
    if not words:
        return []
    n = len(words)
    widths: dict[tuple[int, int], float] = {}

    def w(i: int, j: int) -> float:
        if (i, j) not in widths:
            widths[(i, j)] = measure(" ".join(words[i:j]))
        return widths[(i, j)]

    for lines in range(1, n + 1):
        best = None

        def search(start: int, remaining: int, breaks: list[int]) -> None:
            nonlocal best
            if remaining == 1:
                if w(start, n) > max_width:
                    return
                parts = breaks + [n]
                prev, ls = 0, []
                for b in parts:
                    ls.append(w(prev, b))
                    prev = b
                longest = max(ls)
                ok = ls[0] >= min_first * longest or lines == 1
                key = (not ok, longest, longest - min(ls))
                if best is None or key < best[0]:
                    best = (key, parts)
                return
            for end in range(start + 1, n - remaining + 2):
                if w(start, end) > max_width:
                    break
                search(end, remaining - 1, breaks + [end])

        search(0, lines, [])
        if best is not None and (not best[0][0] or lines >= max_lines):
            out, prev = [], 0
            for b in best[1]:
                out.append(" ".join(words[prev:b]))
                prev = b
            return out
        if best is not None and best[0][0]:
            continue  # this line count only works with a stubby first line: try one more line
    return [" ".join(words)]


def _plain_metrics(h, font_dirs: tuple[Path, ...] = ()):
    tf_path = find_font(h.font, TEXT_FONT_CANDIDATES, font_dirs)
    if tf_path is None:
        raise RuntimeError("no headline font found (install TikTok Sans or fonts-inter)")
    font = load_text_font(tf_path, h.font_px, h.weight)
    cap = font.getbbox("H", anchor="ls")
    cap_h = cap[3] - cap[1]
    emoji_h = max(1, round(cap_h * 1.12))
    return tf_path, font, cap_h, emoji_h


def plain_measure(h, font_dirs: tuple[Path, ...] = ()):
    """measure(text) -> px width at the plain style's size (emoji counted at cap height)."""
    _p, font, _cap, emoji_h = _plain_metrics(h, font_dirs)
    gap = round(h.font_px * 0.06)

    def measure(text: str) -> float:
        total = 0.0
        for t, is_e in split_runs(text):
            total += (emoji_h * 1.15 * max(1, len(EMOJI_RE.findall(t))) + gap) if is_e else font.getlength(t)
        return total

    return measure


def headline_fit(h, width: int = 1080, font_dirs: tuple[Path, ...] = ()):
    """fit(text) -> lines needed on screen, for the plain style (None for box or when no font is installed)."""
    h = h.effective() if hasattr(h, "effective") else h
    if h.style != "plain":
        return None
    try:
        measure = plain_measure(h, font_dirs)
    except RuntimeError:
        return None
    max_w = width - 2 * h.side_margin
    return lambda text: len(wrap_by_width(text, measure, max_w, h.max_lines))


def plain_line_count(text: str, h, width: int = 1080, font_dirs: tuple[Path, ...] = ()) -> int:
    h = h.effective() if hasattr(h, "effective") else h
    return len(wrap_by_width(text, plain_measure(h, font_dirs), width - 2 * h.side_margin, h.max_lines))


def render_plain(text: str, out_path: str | Path, h, width: int = 1080,
                 font_dirs: tuple[Path, ...] = ()) -> HeadlineImage:
    """White text, no box/stroke/shadow, left-aligned at ``side_margin`` (centred if one short line).

    ``block_bottom`` is the bottom of the last line's glyphs (descenders included), so the renderer can
    put it exactly ``gap_px`` above the video.
    """
    from PIL import Image, ImageDraw

    tf_path, font, cap_h, emoji_h = _plain_metrics(h, font_dirs)
    emoji = _emoji_font(h.emoji_font)
    measure = plain_measure(h, font_dirs)
    max_w = width - 2 * h.side_margin
    lines = wrap_by_width(text, measure, max_w, h.max_lines)
    if len(lines) > h.max_lines:
        log.warning("headline needs %d lines at %d px (max %d): %r", len(lines), h.font_px, h.max_lines, text)
    line_h = round(h.font_px * h.line_height)
    ascent, descent = font.getmetrics()
    top = 8
    height = top + (len(lines) - 1) * line_h + ascent + descent + 8
    canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    widths = [measure(ln) for ln in lines]
    centred = len(lines) == 1 and widths[0] <= h.center_frac * width
    gap = round(h.font_px * 0.06)
    bottom = 0
    for i, line in enumerate(lines):
        x = (width - widths[i]) / 2 if centred else h.side_margin
        baseline = top + ascent + i * line_h
        for t, is_e in split_runs(line):
            if is_e and emoji is not None:
                im = _emoji_image(emoji, t, emoji_h)
                if im is not None:
                    canvas.alpha_composite(im, (int(round(x)), int(round(baseline - im.height))))
                    x += im.width + gap
                    continue
            draw.text((x, baseline), t, font=font, fill=(255, 255, 255, 255), anchor="ls")
            x += font.getlength(t)
        bottom = baseline + descent
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return HeadlineImage(str(out_path), width, height, lines, block_top=top, block_bottom=int(round(bottom)),
                         font_path=tf_path, font_px=h.font_px)


def render_headline_cfg(text: str, out_path: str | Path, h, width: int = 1080,
                        font_dirs: tuple[Path, ...] = ()) -> HeadlineImage:
    """Render with a HeadlineCfg: plain (default) or box."""
    h = h.effective() if hasattr(h, "effective") else h
    if h.style == "plain":
        return render_plain(text, out_path, h, width, font_dirs)
    return render_headline(text, out_path, width=width, size=h.font_px, max_chars=h.max_chars, max_lines=h.max_lines,
                           text_font=h.font, emoji_font=h.emoji_font, font_dirs=font_dirs, radius=h.radius,
                           pad_x=h.pad_x, pad_y=h.pad_y, line_height=h.line_height, weight=h.weight,
                           min_lines=h.min_lines)


# ---------------------------------------------------------------------------------------- rules
_WORD = re.compile(r"[A-Za-z][A-Za-z0-9'’]*")


def headline_problems(text: str, people: list[str], transcript: str = "", max_chars: int = 22,
                      max_lines: int = 3, fit=None) -> list[str]:
    """Headline-writing rules from style_refs.yaml. Empty list = OK.

    ``fit(text) -> lines needed`` (plain style, pixel widths) replaces the character-count fit check."""
    probs: list[str] = []
    t = " ".join((text or "").split())
    if not t:
        return ["empty headline"]
    runs = split_runs(t)
    emojis = [r for r, e in runs if e]
    # emojis: 1-2, only at the end, from the allowed set
    tail = t
    trailing = []
    while True:
        stripped = tail.rstrip()
        last = None
        for m in EMOJI_RE.finditer(stripped):
            last = m
        if last is not None and last.end() == len(stripped):
            trailing.insert(0, last.group(0))
            tail = stripped[:last.start()]
        else:
            break
    if not 1 <= len(trailing) <= 2:
        probs.append(f"needs 1-2 emojis at the end (has {len(trailing)})")
    if len(emojis) != len(trailing):
        probs.append("emojis only at the end")
    bad = [e for e in trailing if e.replace("️", "") not in {a.replace("️", "") for a in ALLOWED_EMOJI}]
    if bad:
        probs.append(f"emoji not allowed: {' '.join(bad)} (use {' '.join(ALLOWED_EMOJI)})")
    body = tail.strip()
    quote = body.startswith(("\"", "“")) and body.rstrip().endswith(("\"", "”"))
    words = _WORD.findall(body)
    if quote:
        if len(words) > QUOTE_MAX_WORDS:
            probs.append(f"quote has {len(words)} words (max {QUOTE_MAX_WORDS})")
        if transcript and _norm_words(body) not in _norm_words(transcript):
            probs.append("quote is not word for word what was said")
    elif not HEADLINE_WORDS[0] <= len(words) <= HEADLINE_WORDS[1]:
        probs.append(f"{len(words)} words (need {HEADLINE_WORDS[0]}-{HEADLINE_WORDS[1]})")
    probs += voice_problems(body)
    caps = [w for w in words if len(w) >= 2 and w.isupper() and w.lower() not in ("ok", "tv", "ai", "omg", "usa", "nba", "nfl")]
    if len(caps) > 1:
        probs.append(f"max one CAPS word (has {', '.join(caps)})")
    low = body.lower()
    for v in VAGUE_PATTERNS:
        if v in low:
            probs.append(f"vague hook '{v}'")
    if not quote:
        known = {p.lower() for name in people for p in name.replace("'s", "").split()}
        tx = (transcript or "").lower()
        lower_words, proper_words = english_words()
        for i, tok in enumerate(re.findall(r"[A-Za-z][A-Za-z0-9'’]*", body)):
            base = re.sub(r"['’]s$", "", tok)
            # Title-case or mixed-case tokens (incl. the first word, where names usually sit) must be grounded
            if base[:1].isupper() and not base.isupper():
                b = base.lower()
                if i == 0 and b in lower_words and base not in proper_words:
                    continue  # an ordinary word that starts the sentence ("Would you say...")
                if b not in known and b not in COMMON_TITLE_WORDS and b not in tx:
                    probs.append(f"'{base}' looks like a name not in campaign.people or the transcript")
    if fit is not None:
        needed = fit(t)
        if needed > max_lines:
            probs.append(f"too long: needs {needed} lines on screen (max {max_lines}); write it shorter")
    else:
        lines = wrap_balanced(t, max_chars, max_lines)
        hard = int(max_chars * 1.2)  # max_chars is the target for line breaks; only clearly-too-long text fails
        if any(visible_len(ln) > hard for ln in lines):
            probs.append(f"too long: must fit {max_lines} lines of ~{max_chars} characters")
    return probs


# ---------------------------------------------------------------------------------------- Title Case
WORDLIST_PATHS = ("/usr/share/dict/american-english", "/usr/share/dict/words")  # apt: wamerican
KEEP_CAPS = {
    "i", "i'm", "i've", "i'll", "i'd", "god", "tv", "ai", "usa", "us", "omg", "nba", "nfl", "america", "american",
    "twitch", "youtube", "tiktok", "instagram", "discord", "christmas", "halloween", "mr", "mrs", "ms", "dr",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday", "january", "february", "march",
    "april", "may", "june", "july", "august", "september", "october", "november", "december",
}
_dict_cache: Optional[tuple[frozenset, frozenset]] = None


def english_words(paths: tuple[str, ...] = WORDLIST_PATHS) -> tuple[frozenset, frozenset]:
    """(lowercase common words, capitalised proper nouns) from the system word list; empty if missing."""
    global _dict_cache
    if _dict_cache is None:
        lower, proper = set(), set()
        for p in paths:
            try:
                for line in Path(p).read_text(encoding="utf-8", errors="ignore").splitlines():
                    w = line.strip()
                    if w[:1].isupper():
                        proper.add(w)
                    elif w:
                        lower.add(w)
                break
            except OSError:
                continue
        _dict_cache = (frozenset(lower), frozenset(proper))
    return _dict_cache


def is_title_case(text: str, min_frac: float = 0.6) -> bool:
    toks = [t for t in _WORD.findall(text) if len(t) >= 2][1:]  # the first word is capitalised anyway
    if len(toks) < 3:
        return False
    return sum(1 for t in toks if t[:1].isupper()) / len(toks) >= min_frac


def normalize_case(text: str, people: list[str], transcript: str = "",
                   words: Optional[tuple[frozenset, frozenset]] = None) -> str:
    """Title Case -> sentence case ("Marlon Gets Scared By The Bottle" -> "Marlon gets scared by the bottle").

    Only for Title Case headlines (in sentence case a capital is intentional).  A capitalised word is
    lowercased when it is an ordinary English word (lowercase entry in the system word list) that is
    not also a proper noun there (Lacy, Will, Mark stay capitalised and are still checked as names), not
    in campaign.people, not always capitalised in the transcript, and not ALL CAPS emphasis.
    """
    if not is_title_case(text):
        return text
    lower, proper = words if words is not None else english_words()
    if not lower:
        return text
    known = {p.lower() for name in people for p in re.split(r"[\s']+", name) if p}
    tx_names = {t for t in _WORD.findall(transcript or "") if t[:1].isupper()} - \
        {t.capitalize() for t in _WORD.findall(transcript or "") if t[:1].islower()}
    first = True

    def fix(m: re.Match) -> str:
        nonlocal first
        tok = m.group(0)
        if first:
            first = False
            return tok
        if not tok[:1].isupper() or (len(tok) >= 2 and tok.isupper()):
            return tok
        base = re.sub(r"['’]s$", "", tok)
        bl = base.lower()
        if bl in KEEP_CAPS or bl in known or base in tx_names:
            return tok
        if bl in COMMON_TITLE_WORDS or (bl in lower and base not in proper):
            return tok[:1].lower() + tok[1:]
        return tok

    return _WORD.sub(fix, text)
