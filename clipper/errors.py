"""Shared exception types."""
from __future__ import annotations


class ClipperError(Exception):
    """Base error."""


class MediaError(ClipperError):
    """ffmpeg/ffprobe failure."""


class AuthError(ClipperError):
    """Credentials missing, invalid or not refreshable.  Pauses the platform."""

    def __init__(self, platform: str, message: str):
        super().__init__(f"{platform}: {message}")
        self.platform = platform


class TransientError(ClipperError):
    """Retryable failure (network, 5xx, rate limit, quota)."""

    def __init__(self, message: str, retry_after: float | None = None):
        super().__init__(message)
        self.retry_after = retry_after


class PublishError(ClipperError):
    """Permanent publish failure for one post."""


class SelectionError(ClipperError):
    """LLM provider failed or returned invalid output."""
