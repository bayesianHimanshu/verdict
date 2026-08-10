"""
VERDICT Framework - OpenAI Client
Layer: Provider
GxP Relevance: ALCOA+ Attributable, Original — every inference is traceable to a specific
    GPT-5.4 model version via OpenAI API, with token log-probability extraction for
    reproducibility analysis.

Description:
    OpenAI provider for GPT-5.4. Uses the openai Python SDK v1.x with pinned model
    string. Requests logprobs=True and top_logprobs=5 on every call. API key sourced
    exclusively from OPENAI_API_KEY environment variable.

Mathematical Basis:
    No direct mathematical content. Provides raw InferenceResult data including
    token_logprobs for JSD computation in Layer 1.
"""
from __future__ import annotations

import logging
import os
import time
from typing import Optional

from openai import OpenAI, APIConnectionError, APIStatusError, RateLimitError

from verdict.providers.provider_base import (
    InferenceResult,
    ProviderBase,
    compute_prompt_hash,
    generate_run_id,
    generate_session_id,
    utc_timestamp,
)

logger = logging.getLogger(__name__)

_MODEL_ID = "gpt-5.4"
_MAX_TOKENS = 4096
_TOP_LOGPROBS = 5


class OpenAIClient(ProviderBase):
    """OpenAI provider for GPT-5.4."""

    def __init__(self, session_id: Optional[str] = None) -> None:
        self._session_id = session_id or generate_session_id()
        self._model_id = _MODEL_ID

        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY environment variable is not set")

        self._client = OpenAI(api_key=api_key)

        logger.info(
            "OpenAIClient initialized",
            extra={
                "model_id": self._model_id,
                "session_id": self._session_id,
                "timestamp_utc": utc_timestamp(),
            },
        )

    def infer(self, prompt: str, system_prompt: str, temperature: float) -> InferenceResult:
        """Run inference against GPT-5.4 via OpenAI API."""
        run_id = generate_run_id()
        prompt_hash = compute_prompt_hash(prompt, system_prompt)

        messages: list[dict] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        start_time = time.perf_counter()

        try:
            response = self._client.chat.completions.create(
                model=self._model_id,
                messages=messages,
                temperature=temperature,
                max_completion_tokens=_MAX_TOKENS,
                logprobs=True,
                top_logprobs=_TOP_LOGPROBS,
            )
        except RateLimitError as exc:
            logger.error(
                "OpenAI rate limit exceeded",
                extra={
                    "model_id": self._model_id,
                    "run_id": run_id,
                    "error": str(exc),
                    "session_id": self._session_id,
                    "timestamp_utc": utc_timestamp(),
                },
            )
            raise
        except APIConnectionError as exc:
            logger.error(
                "OpenAI connection error",
                extra={
                    "model_id": self._model_id,
                    "run_id": run_id,
                    "error": str(exc),
                    "session_id": self._session_id,
                    "timestamp_utc": utc_timestamp(),
                },
            )
            raise
        except APIStatusError as exc:
            logger.error(
                "OpenAI API status error",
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

        choice = response.choices[0]
        output_text = choice.message.content or ""

        # Extract token log-probabilities
        token_logprobs: Optional[list[float]] = None
        if choice.logprobs and choice.logprobs.content:
            token_logprobs = [
                token_lp.logprob
                for token_lp in choice.logprobs.content
            ]

        input_tokens = response.usage.prompt_tokens if response.usage else 0
        output_tokens = response.usage.completion_tokens if response.usage else 0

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
            "OpenAI inference completed",
            extra={
                "model_id": self._model_id,
                "run_id": run_id,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "latency_ms": round(latency_ms, 2),
                "has_logprobs": token_logprobs is not None,
                "logprob_count": len(token_logprobs) if token_logprobs else 0,
                "session_id": self._session_id,
                "timestamp_utc": timestamp,
            },
        )

        return result

    def get_locked_model_version(self) -> str:
        return self._model_id

    def supports_logprobs(self) -> bool:
        return True
