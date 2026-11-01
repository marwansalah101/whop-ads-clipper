"""Typed configuration with hot reload.

``config.yaml`` is validated with pydantic.  ``ConfigManager.get()`` re-reads the
file when its mtime changes; an invalid edit is logged and the previous good
config is kept so a typo never takes the pipeline down.
"""
from __future__ import annotations

import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

log = logging.getLogger(__name__)

PLATFORMS = ("youtube", "instagram", "tiktok")
EDIT_STYLES = ("standard", "punch_in", "wait_for_it", "text_theory", "slowmo_detail")
_RANGE_RE = re.compile(r"^\s*(\d{1,2}):(\d{2})\s*-\s*(\d{1,2}):(\d{2})\s*$")
_TIME_RE = re.compile(r"^\s*(\d{1,2}):(\d{2})\s*$")


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _check_range(v: str) -> str:
    m = _RANGE_RE.match(v)
    if not m or int(m.group(1)) > 24 or int(m.group(3)) > 24 or int(m.group(2)) > 59 or int(m.group(4)) > 59:
        raise ValueError(f"time range must look like HH:MM-HH:MM, got {v!r}")
    return v.strip()


def _check_time(v: str) -> str:
    m = _TIME_RE.match(v)
    if not m or int(m.group(1)) > 23 or int(m.group(2)) > 59:
        raise ValueError(f"time must look like HH:MM, got {v!r}")
    return v.strip()


class Crop(_Base):
    """Crop rectangle as fractions (0..1) of the source frame."""

    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)
    w: float = Field(gt=0, le=1)
    h: float = Field(gt=0, le=1)

    @model_validator(mode="after")
    def _inside(self) -> "Crop":
        if self.x + self.w > 1.0001 or self.y + self.h > 1.0001:
            raise ValueError("crop rectangle exceeds frame (x+w and y+h must be <= 1)")
        return self


class Rules(_Base):
    min_s: float = Field(default=15, gt=0)
    max_s: float = Field(default=60, gt=0)
    required_tags: list[str] = Field(default_factory=list)
    required_text: list[str] = Field(default_factory=list)
    banned_words: list[str] = Field(default_factory=list)
    keep_original_audio: bool = False

    @field_validator("required_text", mode="before")
    @classmethod
    def _str_to_list(cls, v: Any) -> Any:
        if isinstance(v, str):
            return [v] if v.strip() else []
        return v

    @field_validator("required_tags")
    @classmethod
    def _norm_tags(cls, v: list[str]) -> list[str]:
        return [t if t.startswith("#") else f"#{t}" for t in (s.strip() for s in v) if t]

    @model_validator(mode="after")
    def _order(self) -> "Rules":
        if self.min_s > self.max_s:
            raise ValueError("rules.min_s must be <= rules.max_s")
        return self


class FileSource(_Base):
    url: Optional[str] = None
    path: Optional[str] = None
    max_duration: Optional[float] = Field(default=None, gt=0)  # seconds; only the first N s are downloaded

    @model_validator(mode="after")
    def _one(self) -> "FileSource":
        if bool(self.url) == bool(self.path):
            raise ValueError("file source needs exactly one of 'url' or 'path'")
        return self


class TwitchSource(_Base):
    streamers: list[str] = Field(min_length=1, max_length=2)

    @field_validator("streamers")
    @classmethod
    def _lower(cls, v: list[str]) -> list[str]:
        return [s.strip().lower().lstrip("#") for s in v]


class CaptionFormat(_Base):
    """How post captions must look (validated; a failing caption is regenerated once, else the clip is dropped)."""
    disclosure_tag: Optional[str] = None      # e.g. "#ad" or "Sponsored by @brand"
    disclosure_own_line: bool = True          # the tag sits on its own line right after the caption text
    max_extra_hashtags: Optional[int] = Field(default=None, ge=0)  # hashtags beyond rules.required_tags
    required_mentions: list[str] = Field(default_factory=list)     # e.g. ["@brand"], must appear in the caption
    caption_examples: list[str] = Field(default_factory=list)      # good captions (few-shot, never copied)
    hook_examples: list[str] = Field(default_factory=list)         # good headlines/hooks (few-shot)


class Campaign(_Base):
    name: str = Field(min_length=1)
    campaign_url: str
    active: bool = True
    source_mode: Literal["file", "live_twitch"]
    source: dict[str, Any]
    rate_per_1k: dict[str, float] = Field(default_factory=dict)
    min_payout: float = 0.0
    max_payout: Optional[float] = None
    allowed_platforms: list[Literal["youtube", "instagram", "tiktok"]] = Field(default_factory=lambda: list(PLATFORMS))
    rules: Rules = Field(default_factory=Rules)
    facecam_crop: Optional[Crop] = None
    content_crop: Optional[Crop] = None
    layout: Literal["auto", "headline", "split", "center_crop", "blur_fit"] = "auto"  # auto = headline
    captions: Literal["off", "words"] = "off"   # words: re-transcribe the final clip, 2-4 word cards, lower third
    people: list[str] = Field(default_factory=list)  # real names allowed in headlines (never invented)
    brief: str = ""                                    # campaign brief from the Whop page (goes into the prompt)
    caption_format: CaptionFormat = Field(default_factory=CaptionFormat)
    max_reposts: int = Field(default=1, ge=1)          # clips per source moment (overlapping range)
    # headline/story campaigns: about one candidate moment per N minutes of source (never fewer than max_variants)
    candidate_every_min: float = Field(default=8.0, ge=3.0, le=30.0)
    # owner approves each rendered clip in Telegram before it is queued; None = on until 10 clips are approved
    require_approval: Optional[bool] = None
    max_clips_per_day: int = Field(default=6, ge=0)
    max_variants: int = Field(default=12, ge=1)
    submit_window_sensitive: bool = False
    submit_deadline_min: int = Field(default=30, ge=5)  # Whop submission deadline after the post goes live
    edit_styles: list[str] = Field(default_factory=lambda: list(EDIT_STYLES))
    extra_hashtags: list[str] = Field(default_factory=list)

    @field_validator("captions", mode="before")
    @classmethod
    def _captions(cls, v: Any) -> Any:
        """YAML reads a bare ``off``/``on`` as a boolean."""
        if isinstance(v, bool):
            return "words" if v else "off"
        return v

    @field_validator("edit_styles")
    @classmethod
    def _styles(cls, v: list[str]) -> list[str]:
        bad = [s for s in v if s not in EDIT_STYLES]
        if bad:
            raise ValueError(f"unknown edit_styles {bad}; valid: {EDIT_STYLES}")
        return v or ["standard"]

    @model_validator(mode="after")
    def _source(self) -> "Campaign":
        if self.source_mode == "file":
            FileSource(**self.source)
        else:
            TwitchSource(**self.source)
        for p in self.rate_per_1k:
            if p not in PLATFORMS:
                raise ValueError(f"rate_per_1k has unknown platform {p!r}")
        if self.max_payout is not None and self.max_payout < self.min_payout:
            raise ValueError("max_payout must be >= min_payout")
        return self

    @property
    def file_source(self) -> FileSource:
        return FileSource(**self.source)

    @property
    def twitch_source(self) -> TwitchSource:
        return TwitchSource(**self.source)

    def effective_layout(self) -> str:
        """``auto`` is the "headline" style (blurred fill + full-width foreground + headline box)."""
        return "headline" if self.layout == "auto" else self.layout

    def styles(self) -> list[str]:
        styles = list(self.edit_styles)
        if self.rules.keep_original_audio and "slowmo_detail" in styles:
            styles.remove("slowmo_detail")  # slow-mo would alter the original audio
        return styles or ["standard"]


class OwnerCfg(_Base):
    tz: str = "Africa/Cairo"
    quiet_hours: str = "01:00-09:00"
    digest_time: str = "09:00"
    # Regular hours when you're available to submit (owner tz), in addition to Telegram "Available 1h/2h/4h".
    auto_available: list[str] = Field(default_factory=list)

    @field_validator("auto_available")
    @classmethod
    def _aa(cls, v: list[str]) -> list[str]:
        return [_check_range(r) for r in v]

    @field_validator("quiet_hours")
    @classmethod
    def _qh(cls, v: str) -> str:
        return _check_range(v)

    @field_validator("digest_time")
    @classmethod
    def _dt(cls, v: str) -> str:
        return _check_time(v)


class PostingCfg(_Base):
    tz: str = "America/New_York"
    windows: list[str] = Field(default_factory=lambda: ["11:00-14:00", "18:00-23:00"])
    max_per_day: int = Field(default=6, ge=0)
    min_gap_minutes: int = Field(default=90, ge=0)   # per platform
    max_attempts: int = Field(default=3, ge=1)
    pace_minutes: int = Field(default=20, ge=1)      # any two posts (all platforms) at least this far apart
    min_window_left_min: int = Field(default=15, ge=0)  # don't start a post when the availability window ends sooner
    strict_us_windows: bool = False                  # true: never post outside the ET windows, even when available

    @field_validator("windows")
    @classmethod
    def _windows(cls, v: list[str]) -> list[str]:
        return [_check_range(w) for w in v]


class PathsCfg(_Base):
    data_dir: str = "data"
    tokens_dir: str = "tokens"


class TranscribeCfg(_Base):
    model: str = "base.en"
    compute_type: str = "int8"
    device: str = "cpu"
    threads: int = 2
    language: str = "en"
    vad_filter: bool = True
    # subprocess: load the model in a fresh process per job, freed on exit (low-memory default).
    # inprocess: load per job in the worker and release afterwards.
    isolation: Literal["subprocess", "inprocess"] = "subprocess"
    chunk_s: float = Field(default=600.0, ge=60)   # long media is transcribed in chunks (bounds audio RAM)
    timeout_s: int = 7200


class CodexCfg(_Base):
    binary: str = "codex"
    model: Optional[str] = None
    timeout_s: int = 300
    use_output_schema: bool = True
    extra_args: list[str] = Field(default_factory=list)


class AnthropicCfg(_Base):
    # Off by default: used only when enabled here, listed in llm.chain AND ANTHROPIC_API_KEY is set.
    enabled: bool = False
    model: str = "claude-opus-5-5"
    effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"
    max_tokens: int = 16000
    timeout_s: int = 300
    server_fallback: bool = True  # route safety refusals to a fallback model server-side


LLM_PROVIDERS = ("codex_exec", "anthropic_api", "heuristic")


class LLMCfg(_Base):
    # Providers tried in order for each batch; heuristic is always the final fallback.
    chain: list[Literal["codex_exec", "anthropic_api", "heuristic"]] = Field(
        default_factory=lambda: ["codex_exec", "heuristic"])
    batch_interval_min: int = Field(default=30, ge=1)
    max_batch: int = Field(default=40, ge=1)
    max_story_batch: int = Field(default=12, ge=1)   # story candidates per call (~4k chars of transcript each)
    codex: CodexCfg = Field(default_factory=CodexCfg)
    anthropic: AnthropicCfg = Field(default_factory=AnthropicCfg)

    @model_validator(mode="before")
    @classmethod
    def _legacy_provider(cls, data: Any) -> Any:
        """Accept the old single ``provider:`` key as ``chain: [provider, heuristic]``."""
        if isinstance(data, dict) and "provider" in data:
            data = dict(data)
            prov = data.pop("provider")
            data.setdefault("chain", [prov] if prov == "heuristic" else [prov, "heuristic"])
        return data

    @field_validator("chain")
    @classmethod
    def _chain(cls, v: list[str]) -> list[str]:
        out: list[str] = []
        for p in v:
            if p not in out:
                out.append(p)
        if "heuristic" in out:
            out = out[: out.index("heuristic")]
        return out + ["heuristic"]


class RenderCfg(_Base):
    width: int = 1080
    height: int = 1920
    fps: int = 30
    threads: int = 2
    preset: str = "veryfast"
    crf: int = 21
    audio_bitrate_k: int = 128
    font: str = "DejaVu Sans"
    fonts_dir: Optional[str] = None
    loudnorm_i: float = -14.0
    max_file_mb: float = 45.0
    facecam_ratio: float = Field(default=0.4, gt=0.1, lt=0.9)
    hook_seconds: float = 3.0
    caption_words_per_line: int = 3
    timeout_s: int = 1800
    # "headline" style (the headline block itself is configured in the top-level `headline:` section)
    fg_center: float = 0.52                 # foreground vertical centre (fraction of height)
    fg_max_height: int = 1200
    bg_darken: float = 0.15
    bg_blur_sigma: float = 40.0
    story_crf: int = 18
    story_preset: str = "medium"
    story_audio_k: int = 192
    max_fps: int = 60
    reaction_zoom: float = 1.3
    reveal_zoom: float = 0.85
    captions_model: str = "small.en"
    face_model: Optional[str] = None        # YuNet onnx; default data/models/face_detection_yunet_2023mar.onnx


HEADLINE_STYLE_DEFAULTS = {
    # plain: white text, no box, left-aligned over a black (or dark blurred) canvas
    "plain": {"background": "black", "font_px": 54, "weight": 600, "line_height": 1.15, "max_lines": 3, "min_lines": 1, "max_chars": 40,
              "pad_x": 0, "pad_y": 0, "radius": 0, "overlap_px": 0},
    # box: one merged white block with black text (TikTok text background)
    "box": {"background": "blur", "font_px": 66, "weight": 600, "line_height": 1.12, "max_lines": 3, "min_lines": 2, "max_chars": 22,
            "pad_x": 24, "pad_y": 10, "radius": 20, "overlap_px": 12},
}


class HeadlineCfg(_Base):
    """The on-screen headline. Unset values take the style's defaults (see ``effective()``)."""
    style: Literal["plain", "box"] = "plain"
    background: Optional[Literal["black", "blur"]] = None   # behind the video; default plain: black, box: blur
    font_px: Optional[int] = Field(default=None, ge=24, le=140)       # at 1080 px width
    weight: Optional[int] = Field(default=None, ge=100, le=900)       # variable-font weight (600 SemiBold)
    line_height: Optional[float] = Field(default=None, ge=0.9, le=2.0)  # x font_px
    max_lines: Optional[int] = Field(default=None, ge=1, le=4)
    min_lines: Optional[int] = Field(default=None, ge=1, le=4)
    max_chars: Optional[int] = Field(default=None, ge=8)  # box: per-line target; plain breaks by pixel width
    # plain
    side_margin: int = 40           # px from the frame/video edge; text is left-aligned there
    gap_px: int = 24                # bottom of the text above the video top
    center_frac: float = 0.6        # a single line narrower than this share of the width is centred
    blur_darken: float = 0.45       # plain text over a blurred background needs a darker fill
    # box
    pad_x: Optional[int] = Field(default=None, ge=0)
    pad_y: Optional[int] = Field(default=None, ge=0)      # per line; lines overlap so the block has no gaps
    radius: Optional[int] = Field(default=None, ge=0)     # outer corners and joins between lines
    overlap_px: Optional[int] = None                      # box bottom overlaps the video top by this much
    font: Optional[str] = None        # path; default TikTok Sans (install.sh), then Inter SemiBold, then DejaVu Bold
    emoji_font: Optional[str] = None  # path; default Noto Color Emoji

    def effective(self) -> "HeadlineCfg":
        """A copy with every unset value filled from the style's defaults."""
        d = HEADLINE_STYLE_DEFAULTS[self.style]
        return self.model_copy(update={k: v for k, v in d.items() if getattr(self, k) is None})


class GateCfg(_Base):
    max_silence_ratio: float = 0.5
    silence_noise_db: float = -35.0
    min_words_live: int = 10
    transcript_similarity: float = 0.8
    min_words_for_similarity: int = 6
    min_start_shift_s: float = 5.0
    max_range_overlap: float = 0.75


class LiveCfg(_Base):
    poll_interval_s: int = 60
    segment_s: int = 10
    buffer_minutes: int = 15
    buffer_max_mb: int = 2500
    quality: str = "720p60,720p,best"
    pre_s: float = 40.0
    post_s: float = 20.0
    chat_window_s: int = 5
    baseline_s: int = 600
    min_baseline_s: int = 120
    z_threshold: float = 3.0
    min_rate: float = 0.5          # msg/s floor so dead chats don't trigger
    min_ratio: float = 2.5         # window rate must also be >= this x baseline mean (noise guard)
    audio_boost_ratio: float = 2.0
    audio_window_s: float = 10.0
    audio_boost_factor: float = 1.5
    merge_s: float = 45.0
    max_per_hour: int = 6
    min_coverage: float = 0.8
    ringbuffer_mb: int = Field(default=8, ge=1)   # streamlink --ringbuffer-size (memory per streamer)
    # keyless mode (no TWITCH_CLIENT_ID/SECRET): live status via `streamlink --json`
    keyless_poll_interval_s: int = Field(default=90, ge=30)
    keyless_max_backoff_s: int = Field(default=300, ge=60)
    keyless_alert_after_min: int = Field(default=30, ge=5)
    keyless_check_timeout_s: int = Field(default=45, ge=10)
    offline_grace_polls: int = 2
    streamlink_args: list[str] = Field(default_factory=list)
    irc_host: str = "irc.chat.twitch.tv"
    irc_port: int = 6697
    irc_tls: bool = True


class YouTubeCfg(_Base):
    enabled: bool = True
    # false (default): the API project has not passed the YouTube audit, so uploads go up
    # private and you flip them public in YouTube Studio (Telegram "Make public" + Done).
    audited: bool = False
    privacy: Literal["public", "unlisted", "private"] = "public"  # used only when audited
    category_id: str = "24"
    upload_cost_units: int = Field(default=100, ge=0)   # videos.insert (~100 since Dec 2025)
    list_cost_units: int = Field(default=1, ge=0)       # videos.list per call
    daily_quota_units: int = Field(default=10000, ge=1)
    pending_public_reminder_h: float = 48.0             # keep re-listing in every digest after this


class InstagramCfg(_Base):
    enabled: bool = True
    api_version: str = "v23.0"
    share_to_feed: bool = True
    status_poll_s: int = 60
    status_max_polls: int = 5
    quota_total: int = 50
    app_id_env: str = "IG_APP_ID"


class TikTokCfg(_Base):
    enabled: bool = True


class PlatformsCfg(_Base):
    youtube: YouTubeCfg = Field(default_factory=YouTubeCfg)
    instagram: InstagramCfg = Field(default_factory=InstagramCfg)
    tiktok: TikTokCfg = Field(default_factory=TikTokCfg)

    def enabled(self, platform: str) -> bool:
        return bool(getattr(self, platform).enabled)


class ServeCfg(_Base):
    bind: str = "127.0.0.1"
    port: int = 8787
    public_base_url: Optional[str] = None
    cloudflared_binary: str = "cloudflared"
    quick_tunnel: bool = True


class TrackingCfg(_Base):
    interval_h: float = 6.0
    lookback_days: int = 30
    audience_every_days: int = 7


class AnalyticsCfg(_Base):
    enabled: bool = True
    adapt: bool = True                       # feedback loop (needs min_posts_per_platform scored posts)
    min_posts_per_platform: int = Field(default=20, ge=1)
    explore_rate: float = Field(default=0.2, ge=0, le=1)
    winner_pct: float = Field(default=0.2, gt=0, lt=0.5)
    min_group_n: int = Field(default=5, ge=1)
    snapshot_every_h: float = 6.0            # first 7 days
    daily_until_days: int = 30
    report_weekday: Literal["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"] = "Sun"
    report_time: str = "09:00"               # owner tz
    ig_metrics: list[str] = Field(default_factory=lambda: ["views", "reach", "likes", "comments", "shares", "saved",
                                                           "ig_reels_avg_watch_time"])
    youtube_analytics: bool = True
    slot_margin: float = 5.0                 # score points a later ET hour must beat the current one by

    @field_validator("report_time")
    @classmethod
    def _rt(cls, v: str) -> str:
        return _check_time(v)


class OpsCfg(_Base):
    disk_alert_pct: float = 85.0
    keep_rendered_days: int = 7
    queue_stuck_h: float = 6.0
    capture_down_min: float = 10.0
    service_stale_min: float = 15.0      # worker/poster: alert only after this long without a heartbeat AND idle
    alert_cooldown_h: float = 6.0
    log_max_mb: int = 10
    log_backups: int = 5


class AppConfig(_Base):
    owner: OwnerCfg = Field(default_factory=OwnerCfg)
    posting: PostingCfg = Field(default_factory=PostingCfg)
    paths: PathsCfg = Field(default_factory=PathsCfg)
    transcribe: TranscribeCfg = Field(default_factory=TranscribeCfg)
    llm: LLMCfg = Field(default_factory=LLMCfg)
    render: RenderCfg = Field(default_factory=RenderCfg)
    headline: HeadlineCfg = Field(default_factory=HeadlineCfg)
    gate: GateCfg = Field(default_factory=GateCfg)
    live: LiveCfg = Field(default_factory=LiveCfg)
    platforms: PlatformsCfg = Field(default_factory=PlatformsCfg)
    serve: ServeCfg = Field(default_factory=ServeCfg)
    tracking: TrackingCfg = Field(default_factory=TrackingCfg)
    ops: OpsCfg = Field(default_factory=OpsCfg)
    analytics: AnalyticsCfg = Field(default_factory=AnalyticsCfg)
    campaigns: list[Campaign] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _legacy_headline_keys(cls, data: Any) -> Any:
        """render.headline_font / emoji_font moved to `headline:`; the old size/char keys (copied from the old
        example config with the old 52 px / 26 char defaults) are dropped so the new look applies."""
        if isinstance(data, dict) and isinstance(data.get("render"), dict):
            render = dict(data["render"])
            moved = {"headline_font": "font", "emoji_font": "emoji_font"}
            legacy = [k for k in ("headline_font", "emoji_font", "headline_size", "headline_max_chars",
                                  "headline_max_lines") if k in render]
            if legacy:
                head = dict(data.get("headline") or {})
                for k in legacy:
                    v = render.pop(k)
                    if k in moved and v is not None:
                        head.setdefault(moved[k], v)
                data = {**data, "render": render, "headline": head}
        return data

    @model_validator(mode="after")
    def _unique(self) -> "AppConfig":
        names = [c.name for c in self.campaigns]
        dup = {n for n in names if names.count(n) > 1}
        if dup:
            raise ValueError(f"duplicate campaign names: {sorted(dup)}")
        return self

    # -- convenience -------------------------------------------------------
    def campaign(self, name: str) -> Optional[Campaign]:
        return next((c for c in self.campaigns if c.name == name), None)

    def active_campaigns(self, mode: Optional[str] = None) -> list[Campaign]:
        return [c for c in self.campaigns if c.active and (mode is None or c.source_mode == mode)]

    @property
    def data_dir(self) -> Path:
        return Path(self.paths.data_dir)

    @property
    def tokens_dir(self) -> Path:
        return Path(self.paths.tokens_dir)

    def resolve_paths(self, base: Path) -> "AppConfig":
        """Make relative data/tokens paths relative to the config file's directory."""
        for attr in ("data_dir", "tokens_dir"):
            p = Path(getattr(self.paths, attr))
            if not p.is_absolute():
                setattr(self.paths, attr, str((base / p).resolve()))
        return self


class ConfigError(Exception):
    pass


def load_config(path: str | os.PathLike) -> AppConfig:
    p = Path(path)
    try:
        raw = yaml.safe_load(p.read_text()) or {}
    except FileNotFoundError as e:
        raise ConfigError(f"config file not found: {p}") from e
    except yaml.YAMLError as e:
        raise ConfigError(f"invalid YAML in {p}: {e}") from e
    try:
        cfg = AppConfig.model_validate(raw)
    except Exception as e:  # pydantic.ValidationError
        raise ConfigError(f"invalid config {p}:\n{e}") from e
    return cfg.resolve_paths(p.resolve().parent)


class ConfigManager:
    """Thread-safe hot-reloading holder for :class:`AppConfig`."""

    def __init__(self, path: str | os.PathLike, check_every_s: float = 5.0):
        self.path = Path(path)
        self.check_every_s = check_every_s
        self._lock = threading.Lock()
        self._cfg = load_config(self.path)  # fail loudly on startup
        self._mtime = self._stat()
        self._last_check = time.monotonic()
        self.version = 1
        self.last_error: Optional[str] = None

    def _stat(self) -> float:
        try:
            return self.path.stat().st_mtime
        except FileNotFoundError:
            return -1.0

    def get(self) -> AppConfig:
        now = time.monotonic()
        if now - self._last_check >= self.check_every_s:
            self.reload_if_changed()
        return self._cfg

    def reload_if_changed(self) -> bool:
        with self._lock:
            self._last_check = time.monotonic()
            mtime = self._stat()
            if mtime == self._mtime:
                return False
            self._mtime = mtime
            try:
                cfg = load_config(self.path)
            except ConfigError as e:
                self.last_error = str(e)
                log.error("config reload failed, keeping previous config: %s", e)
                return False
            self._cfg = cfg
            self.version += 1
            self.last_error = None
            log.info("config reloaded (version %d)", self.version)
            return True


def default_config_path() -> Path:
    return Path(os.environ.get("CLIPPER_CONFIG", "config.yaml"))
