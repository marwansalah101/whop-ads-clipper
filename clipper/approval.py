"""Owner approval before posting.

``campaign.require_approval`` (default: on until 10 clips of the campaign have been approved):
a rendered clip is sent to Telegram (video + headline + segment list) with Approve / Reject /
New headline buttons, and only approved clips enter the ready queue.  "New headline" asks the
selector for a different headline (same rules), re-renders and asks again.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Optional

from .config import AppConfig, Campaign
from .db import Database, loads
from .errors import SelectionError
from .headline import headline_problems
from .select.base import LLMProvider, contains_banned
from .story import segments_from_json, total_length

log = logging.getLogger(__name__)

APPROVALS_TO_GRADUATE = 10
HEADLINE_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["headline"],
                   "properties": {"headline": {"type": "string"}}}


def approved_count(db: Database, campaign_id: int) -> int:
    return int(db.scalar("SELECT COUNT(*) FROM clips WHERE campaign_id = ? AND owner_state = 'approved'",
                         (campaign_id,)) or 0)


def approval_required(db: Database, camp: Campaign, campaign_id: int) -> bool:
    if camp.require_approval is not None:
        return camp.require_approval
    return approved_count(db, campaign_id) < APPROVALS_TO_GRADUATE


POSTED = ("publishing", "pending_public", "published", "handoff_sent")


def queue_posts(db: Database, cfg: AppConfig, clip_id: int, camp: Campaign) -> int:
    """Put a clip in the ready queue for every enabled, allowed platform (reviving discarded rows)."""
    n = 0
    now = time.time()
    for platform in camp.allowed_platforms:
        if cfg.platforms.enabled(platform):
            db.execute(
                "INSERT INTO posts(clip_id, platform, status, created_at, updated_at) VALUES(?,?,?,?,?) "
                "ON CONFLICT(clip_id, platform) DO UPDATE SET status = 'queued', attempts = 0, last_error = NULL, "
                "next_attempt_at = NULL, updated_at = excluded.updated_at WHERE posts.status = 'discarded'",
                (clip_id, platform, "queued", now, now))
            n += 1
    return n


def discard_posts(db: Database, clip_id: int, reason: str) -> int:
    """Take a clip out of the ready queue: unposted rows -> status discarded (rows are kept)."""
    marks = ",".join("?" * len(POSTED))
    cur = db.execute(f"UPDATE posts SET status = 'discarded', last_error = ?, updated_at = ? "
                     f"WHERE clip_id = ? AND status NOT IN ({marks}) AND status != 'discarded'",
                     (reason[:300], time.time(), clip_id, *POSTED))
    return cur.rowcount if cur is not None and cur.rowcount is not None else 0


def is_posted(db: Database, clip_id: int) -> bool:
    marks = ",".join("?" * len(POSTED))
    return bool(db.scalar(f"SELECT 1 FROM posts WHERE clip_id = ? AND status IN ({marks}) LIMIT 1", (clip_id, *POSTED)))


def old_style(clip: dict, camp: Campaign) -> bool:
    """Rendered with a layout other than the campaign's current one. Renders from before render_style
    was recorded are all pre-headline, so they count as old only when the campaign now uses headline."""
    current = camp.effective_layout()
    style = clip.get("render_style")
    if style is None:
        return current == "headline"
    return style != current


def purge_queue(db: Database, cfg: AppConfig, camp: Campaign) -> dict:
    """Clean the campaign's ready queue (rerender / reanalyze run this first).

    * unposted clips rendered in an old layout leave the queue (posts -> discarded);
    * unposted queued clips you never approved go through approval like new clips, when the campaign
      requires approval (posts -> discarded; approving re-queues them).
    Clips with any post already publishing/published/handed off are never touched.
    """
    cid = db.campaign_id(camp.name)
    stats = {"old_style": 0, "to_approval": 0}
    rows = db.all("SELECT DISTINCT c.* FROM clips c JOIN posts p ON p.clip_id = c.id "
                  "WHERE c.campaign_id = ? AND p.status = 'queued' ORDER BY c.id", (cid,))
    needs_ok = approval_required(db, camp, cid)
    for r in rows:
        clip = dict(r)
        if is_posted(db, clip["id"]):
            continue
        if old_style(clip, camp):
            discard_posts(db, clip["id"], f"old layout {clip.get('render_style') or 'pre-headline'}")
            stats["old_style"] += 1
            log.info("clip %d: %s layout, removed from the ready queue", clip["id"], clip.get("render_style") or "pre-headline")
        elif needs_ok and clip.get("owner_state") != "approved":
            discard_posts(db, clip["id"], "needs approval")
            if clip.get("render_path") and Path(clip["render_path"]).is_file():
                request_approval(db, clip, camp)
            else:
                db.update("clips", clip["id"], owner_state="pending", owner_at=time.time())
            stats["to_approval"] += 1
            log.info("clip %d was queued without approval: sent for approval", clip["id"])
    return stats


def describe_clip(clip: dict, camp: Campaign) -> str:
    segs = segments_from_json(clip.get("segments_json"))
    lines = [f"🎬 Clip #{clip['id']} ({camp.name}) needs your OK before posting", "", f"Headline: {clip['hook']}"]
    if segs:
        lines.append(f"Segments ({total_length(segs):.1f}s):")
        for i, s in enumerate(segs, 1):
            zoom = "" if abs(s.zoom - 1.0) < 0.01 else f", zoom {s.zoom:.2f}"
            lines.append(f"  {i}. {s.role} {s.start:.1f}–{s.end:.1f}s ({s.length:.1f}s{zoom})")
    else:
        lines.append(f"Range: {clip['start']:.1f}–{clip['end']:.1f}s")
    lines += ["", f"Caption: {clip['caption']}", " ".join(loads(clip["hashtags_json"], []))]
    if clip.get("ref_id"):
        lines.append(f"Style ref: {clip['ref_id']}")
    return "\n".join(lines)


def buttons(clip_id: int) -> list[list[dict]]:
    return [[{"text": "✅ Approve", "callback_data": f"appr:ok:{clip_id}"},
             {"text": "❌ Reject", "callback_data": f"appr:no:{clip_id}"}],
            [{"text": "🔁 New headline", "callback_data": f"appr:hl:{clip_id}"}]]


def request_approval(db: Database, clip: dict, camp: Campaign) -> int:
    db.update("clips", clip["id"], owner_state="pending", owner_at=time.time())
    return db.notify("approval", describe_clip(clip, camp), buttons(clip["id"]), file_path=clip.get("render_path"))


def _pending(db: Database, clip_id: int) -> Optional[dict]:
    row = db.one("SELECT * FROM clips WHERE id = ?", (clip_id,))
    return dict(row) if row else None


def approve(db: Database, cfg: AppConfig, clip_id: int) -> str:
    clip = _pending(db, clip_id)
    if clip is None:
        return "unknown clip"
    if clip["owner_state"] != "pending" or clip["status"] != "rendered":
        return f"clip #{clip_id} is {clip['owner_state'] or clip['status']}"
    name = db.campaign_name(clip["campaign_id"])
    camp = cfg.campaign(name) if name else None
    if camp is None:
        return "campaign no longer configured"
    with db.tx():
        db.update("clips", clip_id, owner_state="approved", owner_at=time.time())
        n = queue_posts(db, cfg, clip_id, camp)
    left = APPROVALS_TO_GRADUATE - approved_count(db, clip["campaign_id"])
    tail = f" ({left} more approval(s) until auto-posting)" if camp.require_approval is None and left > 0 else ""
    return f"#{clip_id} approved: queued for {n} platform(s){tail}"


def reject(db: Database, clip_id: int) -> str:
    clip = _pending(db, clip_id)
    if clip is None:
        return "unknown clip"
    if clip["owner_state"] not in ("pending", "regen"):
        return f"clip #{clip_id} is {clip['owner_state'] or clip['status']}"
    db.update("clips", clip_id, status="rejected", reject_reason="rejected by owner", owner_state="rejected",
              owner_at=time.time())
    return f"#{clip_id} rejected"


def request_new_headline(db: Database, clip_id: int) -> str:
    clip = _pending(db, clip_id)
    if clip is None:
        return "unknown clip"
    if clip["owner_state"] != "pending":
        return f"clip #{clip_id} is {clip['owner_state'] or clip['status']}"
    db.update("clips", clip_id, owner_state="regen", owner_at=time.time())
    return f"#{clip_id}: writing a new headline, the re-rendered clip comes back for approval"


# ------------------------------------------------------------------------------ new headline
def headline_prompt(clip: dict, camp: Campaign, spoken: str, cfg: AppConfig, feedback: Optional[str] = None) -> str:
    from .select.base import STORY_INSTRUCTIONS

    rules = [ln for ln in STORY_INSTRUCTIONS.splitlines() if ln.strip().startswith(("- hook", "  "))]
    parts = [
        "Write a NEW on-screen headline for this short clip. The owner rejected the current one.",
        f"Current headline (do not reuse it or its wording): {clip['hook']}",
        "Headline rules:", *rules,
        f"Campaign: {camp.name}. People whose names may be used: {', '.join(camp.people) or '(none: use roles like this streamer)'}",
    ]
    if camp.brief:
        parts.append(f"Campaign brief: {camp.brief[:1000]}")
    if camp.caption_format.hook_examples:
        parts.append("Good headline examples (style only): " + json.dumps(camp.caption_format.hook_examples[:5],
                                                                          ensure_ascii=False))
    parts += [f"What is said in the clip: {spoken[:2500]}", 'Answer with JSON only: {"headline": "..."}']
    if feedback:
        parts.append(f"Your previous answer was rejected: {feedback}")
    return "\n".join(parts)


def new_headline(clip: dict, camp: Campaign, cfg: AppConfig, providers: list[LLMProvider],
                 streamer: Optional[str] = None) -> tuple[str, str]:
    """(headline, source). LLM chain with one retry each; heuristic fallback."""
    from .select.heuristic import story_headline
    from .select.runner import brief_for
    from .select.base import CandidateInfo

    spoken = clip.get("transcript_text") or ""
    people = list(camp.people) + ([streamer] if streamer else [])

    def problems(h: str) -> list[str]:
        h = " ".join(h.split())
        probs = headline_problems(h, people, spoken, cfg.render.headline_max_chars, cfg.render.headline_max_lines)
        if h.lower() == " ".join(clip["hook"].split()).lower():
            probs.append("same as the current headline")
        bad = contains_banned(h, camp.rules.banned_words)
        if bad:
            probs.append(f"banned word {bad!r}")
        return probs

    for p in providers:
        feedback = None
        for _ in range(2):
            try:
                raw = p.complete(headline_prompt(clip, camp, spoken, cfg, feedback), HEADLINE_SCHEMA)
                text = raw.strip().strip("`").removeprefix("json").strip()
                h = " ".join(str(json.loads(text[text.index("{"):text.rindex("}") + 1])["headline"]).split())
            except (SelectionError, ValueError, KeyError) as e:
                feedback = f"invalid answer: {e}"
                continue
            except Exception as e:  # provider down
                log.warning("%s headline failed: %s", p.name, e)
                break
            probs = problems(h)
            if not probs:
                return h, p.name
            feedback = "; ".join(probs)
    cand = CandidateInfo(id=clip["id"], campaign=camp.name, source_mode=camp.source_mode, edit_style="story",
                         win_start=clip["start"], win_end=clip["end"], peak_t=None, score=0.0, transcript=spoken,
                         streamer=streamer)
    h = story_headline(cand, brief_for(camp, 1, cfg), spoken)
    if problems(h):
        alt = "Here is how this moment played out on stream 😳" if camp.source_mode == "live_twitch" else \
            "Here is the moment everyone is talking about 😳"
        h = alt if alt.lower() != clip["hook"].lower() else "This is exactly how the whole thing went down 😭"
    return h, "heuristic"
