"""Publisher interface and per-platform text formatting."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from ..db import loads


@dataclass
class PublishResult:
    external_id: str
    url: str


@dataclass
class PostContext:
    post_id: int
    clip_id: int
    video_path: str
    hook: str
    caption: str
    hashtags: list[str]
    campaign: str
    campaign_url: str

    @classmethod
    def from_rows(cls, post: Any, clip: Any, campaign_name: str, campaign_url: str) -> "PostContext":
        return cls(post["id"], clip["id"], clip["render_path"], clip["hook"], clip["caption"],
                   loads(clip["hashtags_json"], []), campaign_name, campaign_url)


class Publisher(Protocol):
    platform: str

    def publish(self, ctx: PostContext) -> PublishResult: ...


def youtube_title(hook: str) -> str:
    title = " ".join(hook.split()).strip() or "Watch this"
    suffix = " #Shorts"
    return (title[: 100 - len(suffix)].rstrip() + suffix).replace("<", "").replace(">", "")


def youtube_description(ctx: PostContext) -> str:
    return f"{ctx.caption}\n\n{' '.join(ctx.hashtags)}".replace("<", "").replace(">", "")[:4900]


def social_caption(ctx: PostContext, limit: int = 2200) -> str:
    return f"{ctx.caption}\n\n{' '.join(ctx.hashtags)}".strip()[:limit]
