"""Post lifecycle transitions shared by the poster and the bot."""
from __future__ import annotations

import time
from typing import Optional

from ..db import Database

PLATFORM_LABEL = {"youtube": "YouTube", "instagram": "Instagram", "tiktok": "TikTok"}
# Notification kinds delivered immediately, even in quiet hours, and never folded into the digest.
URGENT_KINDS = ("submit", "submit_reminder", "tiktok", "make_public", "availability")


def studio_url(video_id: str) -> str:
    return f"https://studio.youtube.com/video/{video_id}/edit"


def submit_button(post_id: int) -> list[list[dict[str, str]]]:
    return [[{"text": "✅ Submitted", "callback_data": f"sub:{post_id}"}]]


def public_buttons(post_id: int, video_id: str) -> list[list[dict[str, str]]]:
    return [[{"text": "Open YouTube Studio", "url": studio_url(video_id)}],
            [{"text": "✅ Done (it's public)", "callback_data": f"pub:{post_id}"}]]


def _post_info(db: Database, post_id: int):
    return db.one(
        "SELECT p.*, c.hook, k.name AS campaign, k.campaign_url FROM posts p JOIN clips c ON c.id = p.clip_id "
        "JOIN campaigns k ON k.id = c.campaign_id WHERE p.id = ?", (post_id,))


def start_submit_clock(db: Database, post_id: int, now: Optional[float] = None) -> None:
    now = now or time.time()
    db.execute("UPDATE posts SET live_at = ?, submit_state = 'pending', submit_reminded_at = NULL WHERE id = ?", (now, post_id))


def notify_handoff(db: Database, post_id: int, now: Optional[float] = None, deadline_min: Optional[int] = None) -> int:
    """The post is live: start the submission clock and ping immediately (bypasses quiet hours/digest)."""
    start_submit_clock(db, post_id, now)
    r = _post_info(db, post_id)
    due = f" within {deadline_min} min" if deadline_min else ""
    return db.notify(
        "submit",
        f"⏱ LIVE on {PLATFORM_LABEL.get(r['platform'], r['platform'])} — {r['campaign']}: submit now{due}!\n\n"
        f"🎬 {r['hook']}\nPost: {r['url']}\nSubmit here: {r['campaign_url']}",
        buttons=submit_button(post_id), post_id=post_id,
    )


def notify_make_public(db: Database, post_id: int) -> int:
    r = _post_info(db, post_id)
    return db.notify(
        "make_public",
        f"🔒 Uploaded PRIVATE to YouTube — {r['campaign']}\n\n🎬 {r['hook']}\n"
        f"Make it public in YouTube Studio (Visibility → Public), then tap Done:\n{studio_url(r['external_id'])}\n"
        f"Short URL once public: {r['url']}",
        buttons=public_buttons(post_id, r["external_id"]), post_id=post_id,
    )


def promote_public(db: Database, post_id: int, now: Optional[float] = None, deadline_min: Optional[int] = None) -> bool:
    """pending_public -> published, then queue the Whop submission handoff. Idempotent."""
    now = now or time.time()
    cur = db.execute("UPDATE posts SET status = 'published', public_at = ?, updated_at = ? "
                     "WHERE id = ? AND status = 'pending_public'", (now, now, post_id))
    if cur.rowcount == 0:
        return False
    notify_handoff(db, post_id, now, deadline_min)
    return True
