"""Style knowledge base: reference posts the selector imitates (style, not text).

* ``style_refs/style_refs.yaml`` (repo, read-only on the server) holds ``style_defaults``,
  ``headline_rules`` and the manual refs; keyframe strips live next to it.
* ``data/refs/refs_local.yaml`` holds runtime additions: ``/addref`` drafts (status draft ->
  approved/rejected in Telegram) and the weekly top own posts (``source: own``).
* The selector prompt gets the defaults, the rules and the 3 refs most relevant to the batch;
  the ``ref_id`` it follows is stored per clip and reported by analytics.
* At most ``MAX_REFS`` refs: only ``source: own`` refs are dropped to stay under it.

``addref`` analyses a video (duration, scene cuts, a 4-frame keyframe strip, tesseract OCR of
the headline area) and lets the LLM draft the entry (the strip is attached when the codex CLI
supports ``--image``).  Raw reference videos stay in ``data/refs/videos`` (gitignored).
"""
from __future__ import annotations

import difflib
import fcntl
import json
import logging
import re
import shutil
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import yaml

from . import media
from .config import AppConfig
from .db import Database

log = logging.getLogger(__name__)

REPO_FILE = Path(__file__).resolve().parent.parent / "style_refs" / "style_refs.yaml"
MAX_REFS = 30
OWN_PER_WEEK = 3
PROMPT_REFS = 3
REF_FIELDS = ("id", "source_type", "headline", "headline_pattern", "story", "edit", "why_it_works")
_TOKEN = re.compile(r"[a-z]{3,}")
_STOP = set("the and for with that this then from into have has was were are but not you your his her they them "
            "what when who how its it's out off one two get got".split())

DRAFT_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["source_type", "headline", "headline_pattern", "story", "edit", "why_it_works"],
    "properties": {
        "source_type": {"type": "string"},
        "headline": {"type": ["string", "null"]},
        "headline_pattern": {"type": ["string", "null"]},
        "story": {"type": "string"},
        "edit": {"type": "object", "additionalProperties": False,
                 "required": ["duration_s", "cuts", "zoom", "ending"],
                 "properties": {"duration_s": {"type": "number"}, "cuts": {"type": "string"},
                                "zoom": {"type": "string"}, "ending": {"type": "string"}}},
        "why_it_works": {"type": "string"},
    },
}


# ------------------------------------------------------------------------------------ storage
def refs_dir(cfg: AppConfig) -> Path:
    return Path(cfg.data_dir) / "refs"


def local_file(cfg: AppConfig) -> Path:
    return refs_dir(cfg) / "refs_local.yaml"


@contextmanager
def _locked(cfg: AppConfig) -> Iterator[dict]:
    """Read-modify-write refs_local.yaml under an exclusive lock (bot and worker both write it)."""
    path = local_file(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_suffix(".lock"), "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        data = (yaml.safe_load(path.read_text()) if path.is_file() else None) or {}
        data.setdefault("refs", [])
        yield data
        tmp = path.with_suffix(".tmp")
        tmp.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False))
        tmp.replace(path)


def load_kb(cfg: Optional[AppConfig] = None, repo_file: Path = REPO_FILE) -> dict:
    """Repo file + runtime refs. Only approved refs (no status, or status approved) are usable."""
    base = (yaml.safe_load(repo_file.read_text()) if repo_file.is_file() else None) or {}
    refs = [dict(r, origin="repo") for r in base.get("refs") or []]
    if cfg is not None and local_file(cfg).is_file():
        local = yaml.safe_load(local_file(cfg).read_text()) or {}
        ids = {r.get("id") for r in refs}
        refs += [dict(r, origin="local") for r in local.get("refs") or [] if r.get("id") not in ids]
    return {"style_defaults": base.get("style_defaults") or {}, "headline_rules": base.get("headline_rules") or [],
            "refs": refs}


def usable(ref: dict) -> bool:
    return (ref.get("status") or "approved") == "approved"


def ref_ids(cfg: AppConfig) -> set[str]:
    return {str(r["id"]) for r in load_kb(cfg)["refs"] if usable(r) and r.get("id")}


# ------------------------------------------------------------------------------------ prompt
def _tokens(text: str) -> set[str]:
    return {t for t in _TOKEN.findall(text.lower()) if t not in _STOP}


def ref_text(ref: dict) -> str:
    edit = ref.get("edit") or {}
    return " ".join(str(x) for x in (ref.get("source_type"), ref.get("story"), ref.get("headline"),
                                     ref.get("why_it_works"), *(edit.values() if isinstance(edit, dict) else [edit])) if x)


def relevant_refs(refs: list[dict], query: str, k: int = PROMPT_REFS) -> list[dict]:
    """Top-k usable refs by word overlap with the batch (transcripts, streamer, campaign brief).

    Ties go to refs with a headline, then to better-performing own refs, then manual refs."""
    q = _tokens(query)

    def score(r: dict) -> tuple:
        t = _tokens(ref_text(r))
        overlap = len(q & t) / (len(t) ** 0.5 or 1.0)
        return (round(overlap, 4), bool(r.get("headline")), float(r.get("views") or 0), r.get("source") != "own")

    return sorted((r for r in refs if usable(r)), key=score, reverse=True)[:k]


def prompt_context(cfg: AppConfig, cands: list) -> str:
    kb = load_kb(cfg)
    query_parts = []
    for c in cands:
        query_parts += [c.transcript[:1500], c.streamer or "", c.source_mode]
        camp = cfg.campaign(c.campaign)
        if camp is not None:
            query_parts.append(camp.brief)
    refs = relevant_refs(kb["refs"], " ".join(query_parts))
    lines = ["STYLE GUIDE for story candidates (house style, follow it):",
             yaml.safe_dump(kb["style_defaults"], allow_unicode=True, sort_keys=False).strip()]
    if kb["headline_rules"]:
        lines += ["Headline rules:"] + [f"- {r}" for r in kb["headline_rules"]]
    if refs:
        lines.append("STYLE REFERENCES (high-performing posts: copy the structure and pacing, never the words; "
                     "return the id you followed as ref_id):")
        for r in refs:
            lines.append(json.dumps({k: r.get(k) for k in REF_FIELDS if r.get(k) is not None}, ensure_ascii=False))
    return "\n".join(lines)


def clean_ref_id(cfg: AppConfig, ref_id: str) -> Optional[str]:
    rid = (ref_id or "").strip()
    return rid if rid and rid in ref_ids(cfg) else None


# ------------------------------------------------------------------------------------ analysis
@dataclass
class VideoAnalysis:
    path: str
    duration: float
    width: int
    height: int
    cuts: list[float]
    strip: Optional[str]
    ocr: str


def keyframe_strip(path: str, duration: float, out: Path, n: int = 4, height: int = 480) -> Optional[str]:
    """``n`` frames at (i+0.5)/n of the video, side by side, as one jpg."""
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        frames = []
        for i in range(n):
            f = Path(td) / f"f{i}.jpg"
            t = max(0.0, duration * (i + 0.5) / n)
            try:
                media.run([media.FFMPEG, "-nostdin", "-loglevel", "error", "-y", "-ss", f"{t:.2f}", "-i", path,
                           "-frames:v", "1", "-vf", f"scale=-2:{height}", str(f)], timeout=120)
            except media.MediaError as e:
                log.debug("keyframe %d failed: %s", i, e)
                continue
            if f.is_file():
                frames.append(f)
        if not frames:
            return None
        if len(frames) == 1:
            shutil.copy(frames[0], out)
        else:
            args = []
            for f in frames:
                args += ["-i", str(f)]
            media.run([media.FFMPEG, "-nostdin", "-loglevel", "error", "-y", *args, "-filter_complex",
                       f"hstack=inputs={len(frames)}", "-q:v", "3", str(out)], timeout=120)
    return str(out) if out.is_file() else None


def ocr_headline(path: str, duration: float) -> str:
    """Tesseract on the upper half of a frame (where the headline box sits). '' if tesseract is missing."""
    exe = shutil.which("tesseract")
    if not exe:
        return ""
    texts = []
    with tempfile.TemporaryDirectory() as td:
        for frac in (0.3, 0.7):
            img = Path(td) / f"h{frac}.png"
            try:
                media.run([media.FFMPEG, "-nostdin", "-loglevel", "error", "-y", "-ss", f"{duration * frac:.2f}",
                           "-i", path, "-frames:v", "1", "-vf", "crop=iw:ih*0.42:0:ih*0.08,scale=iw*2:-2,format=gray",
                           str(img)], timeout=120)
                res = media.run([exe, str(img), "stdout", "--psm", "6"], timeout=120)
            except media.MediaError as e:
                log.debug("ocr failed: %s", e)
                continue
            text = " ".join(res.stdout.decode("utf-8", "replace").split())
            if text and not any(difflib.SequenceMatcher(None, text, t).ratio() > 0.8 for t in texts):
                texts.append(text)
    return " | ".join(texts)[:400]


def analyze_video(path: str, workdir: Path) -> VideoAnalysis:
    from .detect.scenes import detect_cuts_ffmpeg
    from .heavy import heavy_job

    info = media.probe(path)
    with heavy_job("addref"):
        try:
            cuts = detect_cuts_ffmpeg(path)
        except media.MediaError as e:
            log.warning("scene cuts unavailable for %s: %s", path, e)
            cuts = []
        strip = keyframe_strip(path, info.duration, workdir / "strip.jpg")
        ocr = ocr_headline(path, info.duration)
    return VideoAnalysis(path, info.duration, info.width, info.height, [round(c, 2) for c in cuts], strip, ocr)


def draft_prompt(a: VideoAnalysis, notes: str, kb: dict) -> str:
    examples = [{k: r.get(k) for k in REF_FIELDS if r.get(k) is not None} for r in kb["refs"] if r.get("origin") == "repo"][:2]
    return "\n".join([
        "You are cataloguing a high-performing short-form clip as a style reference for an editor.",
        "Describe how it is edited and why it works, in the same format as these existing references:",
        *[json.dumps(e, ensure_ascii=False) for e in examples],
        "",
        f"Video: {a.duration:.1f} s, {a.width}x{a.height}, {len(a.cuts)} scene cut(s) at {a.cuts[:30]} s.",
        f"OCR of the on-screen headline area (may be noisy or empty): {a.ocr or '(none)'}",
        f"Owner notes: {notes or '(none)'}",
        "The attached image (if any) is a strip of 4 keyframes at 12%, 37%, 62% and 87% of the video.",
        "headline: the on-screen headline exactly as shown (fix OCR noise), or null if there is none.",
        "headline_pattern: the headline with names/objects replaced by <placeholders>, or null.",
        "story: the beats as 'a -> b -> c'. edit.cuts: count or range as text. Answer with JSON only.",
    ])


def draft_ref(cfg: AppConfig, a: VideoAnalysis, notes: str, providers: Optional[list] = None) -> dict:
    """LLM draft of a ref entry; a minimal factual entry if no provider answers."""
    if providers is None:
        from .select.runner import make_providers

        providers = make_providers(cfg)
    kb = load_kb(cfg)
    prompt = draft_prompt(a, notes, kb)
    for p in providers:
        try:
            if a.strip and hasattr(p, "complete") and "images" in p.complete.__code__.co_varnames:
                raw = p.complete(prompt, DRAFT_SCHEMA, images=(a.strip,))
            else:
                raw = p.complete(prompt, DRAFT_SCHEMA)
            text = raw.strip()
            data = json.loads(text[text.index("{"):text.rindex("}") + 1])
            if isinstance(data, dict) and data.get("story"):
                return data
        except Exception as e:
            log.warning("%s could not draft the ref: %s", getattr(p, "name", p), e)
    return {"source_type": notes or "unknown", "headline": a.ocr or None, "headline_pattern": None,
            "story": notes or "(describe the beats)",
            "edit": {"duration_s": round(a.duration, 1), "cuts": str(len(a.cuts)), "zoom": "?", "ending": "?"},
            "why_it_works": "(fill in)"}


def next_ref_id(cfg: AppConfig) -> str:
    ids = {str(r.get("id")) for r in load_kb(cfg)["refs"]}
    n = 1
    while f"ref{n}" in ids:
        n += 1
    return f"ref{n}"


def add_draft(db: Database, cfg: AppConfig, video: str, notes: str = "", providers: Optional[list] = None,
              notify: bool = True) -> dict:
    """Analyse ``video``, draft an entry (status draft) and ask the owner to approve it in Telegram."""
    rid = next_ref_id(cfg)
    vids = refs_dir(cfg) / "videos"
    vids.mkdir(parents=True, exist_ok=True)
    src = Path(video)
    dest = vids / f"{rid}{src.suffix or '.mp4'}"
    if src.resolve() != dest.resolve():
        shutil.copy2(src, dest)
    with tempfile.TemporaryDirectory() as td:
        a = analyze_video(str(dest), Path(td))
        strip = None
        if a.strip:
            strip = refs_dir(cfg) / f"{rid}.jpg"
            shutil.copy(a.strip, strip)
            a.strip = str(strip)
        entry = {"id": rid, "status": "draft", "source": "manual", "keyframes": strip.name if strip else None,
                 "video": str(dest), "added_at": int(time.time()), "notes": notes or None,
                 **draft_ref(cfg, a, notes, providers)}
    with _locked(cfg) as data:
        data["refs"].append(entry)
    if notify:
        text = "📚 New style ref draft " + rid + "\n\n" + yaml.safe_dump(
            {k: entry.get(k) for k in REF_FIELDS if entry.get(k) is not None}, allow_unicode=True, sort_keys=False)
        db.notify("ref", text[:3800], [[{"text": "✅ Approve", "callback_data": f"ref:ok:{rid}"},
                                        {"text": "❌ Reject", "callback_data": f"ref:no:{rid}"}]],
                  file_path=str(strip) if strip else None)
    return entry


def set_status(cfg: AppConfig, rid: str, status: str) -> Optional[dict]:
    """draft -> approved | rejected (rejected entries are removed with their files)."""
    with _locked(cfg) as data:
        for i, r in enumerate(data["refs"]):
            if str(r.get("id")) == rid:
                if status == "rejected":
                    data["refs"].pop(i)
                    for f in (r.get("video"), r.get("keyframes") and str(refs_dir(cfg) / r["keyframes"])):
                        if f:
                            Path(f).unlink(missing_ok=True)
                else:
                    r["status"] = status
                enforce_cap(data["refs"], load_kb(None)["refs"])
                return r
    return None


def enforce_cap(local_refs: list[dict], repo_refs: list[dict], cap: int = MAX_REFS) -> list[dict]:
    """Drop the weakest ``source: own`` refs until repo + local <= cap. Manual refs are never dropped."""
    dropped = []
    while len(repo_refs) + len(local_refs) > cap:
        own = [r for r in local_refs if r.get("source") == "own"]
        if not own:
            break
        worst = min(own, key=lambda r: (float(r.get("views") or 0), r.get("added_at") or 0))
        local_refs.remove(worst)
        dropped.append(worst)
    return dropped


# ------------------------------------------------------------------------------------ telegram inbox
@dataclass
class InboxJob:
    name: str
    meta: Path
    video: Path
    notes: str


def inbox_dir(cfg: AppConfig) -> Path:
    return refs_dir(cfg) / "inbox"


def enqueue(cfg: AppConfig, video: Path, notes: str) -> Path:
    d = inbox_dir(cfg)
    d.mkdir(parents=True, exist_ok=True)
    meta = d / f"{video.stem}.json"
    meta.write_text(json.dumps({"video": str(video), "notes": notes, "ts": time.time()}))
    return meta


def next_inbox_job(cfg: AppConfig) -> Optional[InboxJob]:
    d = inbox_dir(cfg)
    if not d.is_dir():
        return None
    for meta in sorted(d.glob("*.json")):
        try:
            data = json.loads(meta.read_text())
        except ValueError:
            meta.rename(meta.with_suffix(".bad"))
            continue
        return InboxJob(meta.stem, meta, Path(data["video"]), data.get("notes") or "")
    return None


def finish_inbox_job(job: InboxJob, ok: bool) -> None:
    job.meta.rename(job.meta.with_suffix(".done" if ok else ".failed"))
    if ok:
        job.video.unlink(missing_ok=True)  # add_draft copied it into data/refs/videos


def process_inbox_job(db: Database, cfg: AppConfig, job: InboxJob, providers: Optional[list] = None) -> dict:
    entry = add_draft(db, cfg, str(job.video), job.notes, providers)
    finish_inbox_job(job, ok=True)
    return entry


# ------------------------------------------------------------------------------------ own refs
def refresh_own_refs(db: Database, cfg: AppConfig, now: Optional[float] = None, per_week: int = OWN_PER_WEEK) -> list[str]:
    """Weekly: the best-scoring own headline-style posts become refs (``source: own``)."""
    from .analytics.score import compute_scores
    from .story import segments_from_json, total_length

    now = now or time.time()
    scores = compute_scores(db, cfg)
    best: dict[int, tuple[float, int]] = {}
    for posts in scores.values():
        for p in posts:
            if p.label == "winner" or p.score >= 75:
                clip_id = int(db.scalar("SELECT clip_id FROM posts WHERE id = ?", (p.post_id,)))
                if clip_id not in best or best[clip_id][0] < p.score:
                    best[clip_id] = (p.score, p.views)
    existing = {str(r.get("id")) for r in load_kb(cfg)["refs"]}
    added = []
    for clip_id, (score, views) in sorted(best.items(), key=lambda kv: -kv[1][0]):
        if len(added) >= per_week:
            break
        rid = f"own{clip_id}"
        if rid in existing:
            continue
        clip = db.one("SELECT * FROM clips WHERE id = ?", (clip_id,))
        if clip is None or not clip["segments_json"]:
            continue  # only story/headline clips teach the current style
        segs = segments_from_json(clip["segments_json"])
        strip = None
        if clip["render_path"] and Path(clip["render_path"]).is_file():
            strip = keyframe_strip(clip["render_path"], total_length(segs), refs_dir(cfg) / f"{rid}.jpg")
        camp = db.campaign_name(clip["campaign_id"])
        entry = {"id": rid, "source": "own", "status": "approved", "added_at": int(now), "views": int(views),
                 "score": score, "keyframes": Path(strip).name if strip else None,
                 "source_type": f"own post ({camp}, {clip['edit_style']})", "headline": clip["hook"],
                 "story": " -> ".join(s.role for s in segs),
                 "edit": {"duration_s": round(total_length(segs), 1), "cuts": str(max(0, len(segs) - 1)),
                          "zoom": ", ".join(f"{s.role} {s.zoom:.2f}x" for s in segs if abs(s.zoom - 1) > 0.01) or "1.0",
                          "ending": segs[-1].role if segs else "?"},
                 "why_it_works": f"own post: score {score:.0f}/100, {views} views"}
        with _locked(cfg) as data:
            data["refs"].append(entry)
            for gone in enforce_cap(data["refs"], load_kb(None)["refs"]):
                if gone.get("keyframes"):
                    (refs_dir(cfg) / gone["keyframes"]).unlink(missing_ok=True)
        added.append(rid)
    if added:
        log.info("added own refs: %s", added)
    return added
