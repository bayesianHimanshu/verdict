"""
VERDICT Framework - Anthropic Client
Layer: Provider
GxP Relevance: ALCOA+ Attributable, Original — every inference is traceable to a specific
    Claude Sonnet 4.5 model version via the Anthropic API, with full request/response logging.

Description:
    Anthropic API provider for Claude Sonnet 4.5. Uses the anthropic Python SDK with
    the Messages API. API key sourced from ANTHROPIC_API_KEY environment variable.

Mathematical Basis:
    No direct mathematical content. Provides raw InferenceResult data for downstream
    RC, JSD, and FS computations.
"""
from __future__ import annotations

import logging
import os
import time
from typing import Optional

import anthropic

from verdict.providers.provider_base import (
    InferenceResult,
    ProviderBase,
    compute_prompt_hash,
    generate_run_id,
    generate_session_id,
    utc_timestamp,
)

logger = logging.getLogger(__name__)

_MODEL_ID = "claude-sonnet-4-5-20250929"
_MAX_TOKENS = 4096


class BedrockClient(ProviderBase):
    """Anthropic API provider for Claude Sonnet 4.5.

    Named BedrockClient for backward compatibility with the rest of the codebase.
    """

    def __init__(self, session_id: Optional[str] = None) -> None:
        self._session_id = session_id or generate_session_id()
        self._model_id = _MODEL_ID

        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY environment variable is not set")

        self._client = anthropic.Anthropic(api_key=api_key)

        logger.info(
            "AnthropicClient initialized",
            extra={
                "model_id": self._model_id,
                "session_id": self._session_id,
                "timestamp_utc": utc_timestamp(),
            },
        )

    def infer(self, prompt: str, system_prompt: str, temperature: float) -> InferenceResult:
        """Run inference against Claude Sonnet 4.5 via Anthropic Messages API."""
        run_id = generate_run_id()
        prompt_hash = compute_prompt_hash(prompt, system_prompt)

        kwargs: dict = {
            "model": self._model_id,
            "max_tokens": _MAX_TOKENS,
            "temperature": temperature,
            "messages": [
                {"role": "user", "content": prompt},
            ],
        }
        if system_prompt:
            kwargs["system"] = system_prompt

        start_time = time.perf_counter()

        try:
            response = self._client.messages.create(**kwargs)
        except anthropic.APIConnectionError as exc:
            logger.error(
                "Anthropic connection error",
                extra={
                    "model_id": self._model_id,
                    "run_id": run_id,
                    "error": str(exc),
                    "session_id": self._session_id,
                    "timestamp_utc": utc_timestamp(),
                },
            )
            raise
        except anthropic.RateLimitError as exc:
            logger.error(
                "Anthropic rate limit exceeded",
                extra={
                    "model_id": self._model_id,
                    "run_id": run_id,
                    "error": str(exc),
                    "session_id": self._session_id,
                    "timestamp_utc": utc_timestamp(),
                },
            )
            raise
        except anthropic.APIStatusError as exc:
            logger.error(
                "Anthropic API status error",
                extra={
                    "model_id": self._model_id,
                    "run_id": run_id,
                    "status_code": exc.status_code,
                    "error": str(exc),
                    "session_id": self._session_id,
                    "timestamp_utc": utc_timestamp(),
                },
            )
            raise

        latency_ms = (time.perf_counter() - start_time) * 1000.0

        output_text = ""
        for block in response.content:
            if block.type == "text":
                output_text += block.text

        input_tokens = response.usage.input_tokens
        output_tokens = response.usage.output_tokens

        # Anthropic Messages API does not expose token log-probabilities
        token_logprobs: Optional[list[float]] = None

        timestamp = utc_timestamp()

        result = InferenceResult(
            model_id=self._model_id,
            model_version=self._model_id,
            prompt_hash=prompt_hash,
            output_text=output_text,
            token_logprobs=token_logprobs,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            temperature=temperature,
            timestamp_utc=timestamp,
            run_id=run_id,
            session_id=self._session_id,
        )

        logger.info(
            "Anthropic inference completed",
            extra={
                "model_id": self._model_id,
                "run_id": run_id,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "latency_ms": round(latency_ms, 2),
                "session_id": self._session_id,
                "timestamp_utc": timestamp,
            },
        )

        return result

    def get_locked_model_version(self) -> str:
        return self._model_id

    def supports_logprobs(self) -> bool:
        return False
