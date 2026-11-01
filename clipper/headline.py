"""Headline rendering (Pillow -> transparent PNG) and headline-writing rules.

Rendering: black semibold text on white rounded per-line boxes, centred, max 3 balanced lines.
libass can't draw colour emoji, so the headline is drawn with Pillow (raqm layout, which also
handles ZWJ sequences such as ❤️‍🩹) and overlaid by ffmpeg.  Noto Color Emoji is a bitmap
font with a single 109 px strike, so emoji runs are drawn at 109 px and scaled to the line.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

ALLOWED_EMOJI = ("💀", "😭", "🙏", "😂", "🔥", "😳", "❤️‍🩹")
VAGUE_PATTERNS = (
    "left the chat", "wait for it", "wait till the end", "watch till the end", "you won't believe", "you wont believe",
    "nobody expected", "this is crazy", "this is insane", "must watch", "no way", "you have to see", "can't believe what",
    "what happens next", "insane moment", "crazy moment", "this changed everything",
)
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


def wrap_balanced(text: str, max_chars: int = 26, max_lines: int = 3) -> list[str]:
    """Fewest lines that fit ``max_chars``, then the most even split (minimise the longest line)."""
    words = text.split()
    if not words:
        return []
    n = len(words)
    lens = [visible_len(w) for w in words]

    def line_len(i: int, j: int) -> int:  # words[i:j]
        return sum(lens[i:j]) + (j - i - 1)

    for lines in range(1, max_lines + 1):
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


def load_text_font(path: str, size: int):
    from PIL import ImageFont

    font = ImageFont.truetype(path, size, layout_engine=ImageFont.Layout.RAQM)
    try:  # variable fonts (TikTok Sans): SemiBold
        axes = font.get_variation_axes()
        values = []
        for ax in axes:
            name = ax.get("name", b"")
            name = name.decode() if isinstance(name, bytes) else str(name)
            values.append(600 if name.lower().startswith("weight") else ax.get("default", ax.get("minimum")))
        if axes:
            font.set_variation_by_axes(values)
    except (OSError, AttributeError):
        pass  # static font
    return font


# ---------------------------------------------------------------------------------------- render
@dataclass
class HeadlineImage:
    path: str
    width: int
    height: int
    lines: list[str]


def render_headline(text: str, out_path: str | Path, width: int = 1080, size: int = 52, max_chars: int = 26,
                    max_lines: int = 3, text_font: Optional[str] = None, emoji_font: Optional[str] = None,
                    font_dirs: tuple[Path, ...] = (), radius: int = 14, pad_x: int = 14, pad_y: int = 8) -> HeadlineImage:
    from PIL import Image, ImageDraw, ImageFont

    tf_path = find_font(text_font, TEXT_FONT_CANDIDATES, font_dirs)
    if tf_path is None:
        raise RuntimeError("no headline font found (install TikTok Sans or fonts-inter)")
    ef_path = find_font(emoji_font, EMOJI_FONT_CANDIDATES)
    lines = wrap_balanced(" ".join(text.split()), max_chars, max_lines)
    font = load_text_font(tf_path, size)
    emoji = ImageFont.truetype(ef_path, EMOJI_STRIKE, layout_engine=ImageFont.Layout.RAQM) if ef_path else None
    ascent, descent = font.getmetrics()
    line_h = ascent + descent
    emoji_h = int(size * 1.05)

    def render_run(run: str, is_emoji: bool) -> Image.Image:
        if is_emoji and emoji is not None:
            tmp = Image.new("RGBA", (EMOJI_STRIKE * 4 * max(1, len(run)), int(EMOJI_STRIKE * 1.4)), (0, 0, 0, 0))
            ImageDraw.Draw(tmp).text((0, 0), run, font=emoji, embedded_color=True)
            bbox = tmp.getbbox()
            if bbox is None:
                return Image.new("RGBA", (1, line_h), (0, 0, 0, 0))
            tmp = tmp.crop(bbox)
            w = max(1, round(tmp.width * emoji_h / tmp.height))
            out = Image.new("RGBA", (w + 2, line_h), (0, 0, 0, 0))
            out.alpha_composite(tmp.resize((w, emoji_h), Image.LANCZOS), (1, max(0, (line_h - emoji_h) // 2 + 1)))
            return out
        w = max(1, int(round(font.getlength(run))))
        out = Image.new("RGBA", (w, line_h), (0, 0, 0, 0))
        ImageDraw.Draw(out).text((0, 0), run, font=font, fill=(0, 0, 0, 255))
        return out

    rendered = []
    for line in lines:
        parts = [render_run(t, e) for t, e in split_runs(line)]
        lw = sum(p.width for p in parts)
        img = Image.new("RGBA", (max(1, lw), line_h), (0, 0, 0, 0))
        x = 0
        for p in parts:
            img.alpha_composite(p, (x, 0))
            x += p.width
        rendered.append(img)
    box_h = line_h + 2 * pad_y
    max_w = width - 40
    scale = min(1.0, max_w / max((r.width + 2 * pad_x) for r in rendered)) if rendered else 1.0
    canvas = Image.new("RGBA", (width, max(1, box_h * len(rendered))), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    for i, r in enumerate(rendered):
        if scale < 1.0:
            r = r.resize((max(1, int(r.width * scale)), max(1, int(r.height * scale))), Image.LANCZOS)
        bw = r.width + 2 * pad_x
        x0 = (width - bw) // 2
        y0 = i * box_h
        draw.rounded_rectangle((x0, y0, x0 + bw, y0 + box_h), radius=radius, fill=(255, 255, 255, 255))
        canvas.alpha_composite(r, (x0 + pad_x, y0 + pad_y + (line_h - r.height) // 2))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return HeadlineImage(str(out_path), canvas.width, canvas.height, lines)


# ---------------------------------------------------------------------------------------- rules
_WORD = re.compile(r"[A-Za-z][A-Za-z0-9'’]*")


def headline_problems(text: str, people: list[str], transcript: str = "", max_chars: int = 26,
                      max_lines: int = 3) -> list[str]:
    """Headline-writing rules from style_refs.yaml. Empty list = OK."""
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
    lo = 1 if quote else 6
    if not lo <= len(words) <= 16:
        probs.append(f"{len(words)} words (need {'1' if quote else '6'}-16)")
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
        for tok in re.findall(r"[A-Za-z][A-Za-z0-9'’]*", body):
            base = re.sub(r"['’]s$", "", tok)
            # Title-case or mixed-case tokens (incl. the first word, where names usually sit) must be grounded
            if base[:1].isupper() and not base.isupper():
                b = base.lower()
                if b not in known and b not in COMMON_TITLE_WORDS and b not in tx:
                    probs.append(f"'{base}' looks like a name not in campaign.people or the transcript")
    lines = wrap_balanced(t, max_chars, max_lines)
    if any(visible_len(ln) > max_chars for ln in lines):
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
