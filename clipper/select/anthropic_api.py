"""anthropic_api provider: one Messages API call with a JSON-schema structured output."""
from __future__ import annotations

import logging
from typing import Any, Optional

from ..config import AnthropicCfg
from ..errors import SelectionError
from .base import LLMProvider

log = logging.getLogger(__name__)

FALLBACK_BETA = "server-side-fallback-2026-07-01"


class AnthropicProvider(LLMProvider):
    name = "anthropic_api"

    def __init__(self, cfg: AnthropicCfg, client: Optional[Any] = None):
        self.cfg = cfg
        if client is None:
            import anthropic

            client = anthropic.Anthropic(timeout=cfg.timeout_s, max_retries=2)  # reads ANTHROPIC_API_KEY
        self.client = client

    def complete(self, prompt: str, schema: dict) -> str:
        import anthropic

        kwargs: dict[str, Any] = dict(
            model=self.cfg.model,
            max_tokens=self.cfg.max_tokens,
            messages=[{"role": "user", "content": prompt}],
            output_config={"effort": self.cfg.effort, "format": {"type": "json_schema", "schema": schema}},
        )
        try:
            if self.cfg.server_fallback:
                resp = self.client.beta.messages.create(betas=[FALLBACK_BETA], fallbacks="default", **kwargs)
            else:
                resp = self.client.messages.create(**kwargs)
        except anthropic.AuthenticationError as e:
            raise SelectionError(f"anthropic auth failed (check ANTHROPIC_API_KEY): {e.message}") from None
        except anthropic.RateLimitError as e:
            raise SelectionError(f"anthropic rate limited: {e.message}") from None
        except anthropic.APIStatusError as e:
            raise SelectionError(f"anthropic HTTP {e.status_code}: {e.message}") from None
        except anthropic.APIConnectionError as e:
            raise SelectionError(f"anthropic connection error: {e}") from None
        if resp.stop_reason == "refusal":
            cat = getattr(resp.stop_details, "category", None) if resp.stop_details else None
            raise SelectionError(f"anthropic refused the batch (category {cat})")
        if resp.stop_reason == "max_tokens":
            raise SelectionError("anthropic output hit max_tokens; lower llm.max_batch")
        text = next((b.text for b in resp.content if b.type == "text"), None)
        if not text:
            raise SelectionError("anthropic returned no text block")
        return text
