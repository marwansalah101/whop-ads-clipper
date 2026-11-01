"""Shared helpers for posting/bot tests."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from clipper.db import dumps


def et(y, mo, d, h, mi=0):
    return datetime(y, mo, d, h, mi, tzinfo=ZoneInfo("America/New_York")).timestamp()


def cairo(y, mo, d, h, mi=0):
    return datetime(y, mo, d, h, mi, tzinfo=ZoneInfo("Africa/Cairo")).timestamp()


class FakeTelegram:
    def __init__(self):
        self.sent = []      # (kind, chat, text, buttons)
        self.updates = []
        self.answers = []
        self.edits = []
        self._mid = 100

    def get_me(self):
        return {"username": "clipbot"}

    def send_message(self, chat_id, text, buttons=None, disable_preview=True):
        self._mid += 1
        self.sent.append(("text", chat_id, text, buttons))
        return self._mid

    def send_video(self, chat_id, path, caption="", buttons=None):
        self._mid += 1
        self.sent.append(("video", chat_id, str(path), caption))
        return self._mid

    def get_updates(self, offset, timeout=25):
        ups, self.updates = self.updates, []
        return ups

    def answer_callback(self, cid, text=""):
        self.answers.append((cid, text))

    def edit_markup(self, chat_id, message_id, buttons):
        self.edits.append((message_id, buttons))


def seed_rendered_clip(db, cfg, tmp_path: Path, campaign="c", platforms=("youtube",), created_at=None, n=1):
    """Create campaign rows + rendered clip(s) + queued posts. Returns list of post ids."""
    ids = db.sync_campaigns(cfg.campaigns)
    post_ids = []
    for i in range(n):
        f = tmp_path / f"{campaign}_{i}_{len(post_ids)}.mp4"
        f.write_bytes(b"\x00" * 1024)
        cand = db.insert("candidates", campaign_id=ids[campaign], source_key="file:1", media_path=str(f), win_start=0, win_end=30)
        clip = db.insert("clips", campaign_id=ids[campaign], candidate_id=cand, source_key="file:1", media_path=str(f),
                         start=0, end=20, abs_start=i * 100, abs_end=i * 100 + 20, edit_style="standard",
                         hook="Nobody saw this coming", caption="Big moment.", hashtags_json=dumps(["#Tag", "#fyp"]),
                         selector="t", status="rendered", render_path=str(f), rendered_at=created_at or 0)
        for p in platforms:
            kw = {"created_at": created_at} if created_at else {}
            post_ids.append(db.insert("posts", clip_id=clip, platform=p, status="queued", **kw))
    return post_ids


def campaign(name="c", **kw):
    c = {"name": name, "campaign_url": f"https://whop.com/{name}", "source_mode": "file",
         "source": {"url": "https://x/a.mp4"}, "allowed_platforms": ["youtube", "instagram", "tiktok"],
         "rate_per_1k": {"youtube": 2.0, "instagram": 1.0}, "min_payout": 1.0, "max_payout": 50.0,
         "rules": {"min_s": 10, "max_s": 30, "required_tags": ["#Tag"]}}
    c.update(kw)
    return c


def open_window(db, now, minutes=240):
    """Owner taps 'Available' at ``now``."""
    from clipper import availability

    return availability.start(db, minutes, now)
