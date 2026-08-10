"""
VERDICT Framework - HuggingFace / OpenRouter Client
Layer: Provider
GxP Relevance: ALCOA+ Attributable, Original — every inference is traceable to a specific
    model version. Supports two models via API: Gemma-4 via OpenRouter and SmolLM3 via
    HuggingFace Inference API.

Description:
    Dual-model provider handling both Gemma-4 (google/gemma-4-26b-a4b) via OpenRouter
    API and SmolLM3 (HuggingFaceTB/SmolLM3-3B) via HuggingFace Inference API. No local
    GPU inference — all calls are API-based. Token log-probabilities are extracted from
    each provider's response format.

Mathematical Basis:
    No direct mathematical content. Provides raw InferenceResult data including
    token_logprobs for JSD computation in Layer 1.
"""
from __future__ import annotations

import json
import logging
import os
import time
from typing import Optional

import httpx
from huggingface_hub import InferenceClient

from verdict.providers.provider_base import (
    InferenceResult,
    ProviderBase,
    compute_prompt_hash,
    generate_run_id,
    generate_session_id,
    utc_timestamp,
)

logger = logging.getLogger(__name__)

_GEMMA_MODEL_ID = "google/gemma-4-26b-a4b"
_SMOLLM_MODEL_ID = "HuggingFaceTB/SmolLM3-3B"
_OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
_MAX_TOKENS = 4096
_REQUEST_TIMEOUT = 120.0


class OpenRouterGemmaClient(ProviderBase):
    """OpenRouter API provider for Gemma-4 (google/gemma-4-26b-a4b)."""

    def __init__(self, session_id: Optional[str] = None) -> None:
        self._session_id = session_id or generate_session_id()
        self._model_id = _GEMMA_MODEL_ID

        self._api_key = os.environ.get("OPENROUTER_API_KEY")
        if not self._api_key:
            raise ValueError("OPENROUTER_API_KEY environment variable is not set")

        self._http_client = httpx.Client(timeout=_REQUEST_TIMEOUT)

        logger.info(
            "OpenRouterGemmaClient initialized",
            extra={
                "model_id": self._model_id,
                "session_id": self._session_id,
                "timestamp_utc": utc_timestamp(),
            },
        )

    def infer(self, prompt: str, system_prompt: str, temperature: float) -> InferenceResult:
        """Run inference against Gemma-4 via OpenRouter API."""
        run_id = generate_run_id()
        prompt_hash = compute_prompt_hash(prompt, system_prompt)

        messages: list[dict] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": self._model_id,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": _MAX_TOKENS,
            "logprobs": True,
            "top_logprobs": 5,
        }

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/verdict-framework",
            "X-Title": "VERDICT Framework",
        }

        start_time = time.perf_counter()

        try:
            response = self._http_client.post(
                _OPENROUTER_URL,
                json=payload,
                headers=headers,
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            logger.error(
                "OpenRouter HTTP error",
                extra={
                    "model_id": self._model_id,
                    "run_id": run_id,
                    "status_code": exc.response.status_code,
                    "error": exc.response.text[:500],
                    "session_id": self._session_id,
                    "timestamp_utc": utc_timestamp(),
                },
            )
            raise
        except httpx.ConnectError as exc:
            logger.error(
                "OpenRouter connection error",
                extra={
                    "model_id": self._model_id,
                    "run_id": run_id,
                    "error": str(exc),
                    "session_id": self._session_id,
                    "timestamp_utc": utc_timestamp(),
                },
            )
            raise
        except httpx.TimeoutException as exc:
            logger.error(
                "OpenRouter request timeout",
                extra={
                    "model_id": self._model_id,
                    "run_id": run_id,
                    "error": str(exc),
                    "session_id": self._session_id,
                    "timestamp_utc": utc_timestamp(),
                },
            )
            raise

        latency_ms = (time.perf_counter() - start_time) * 1000.0

        data = response.json()
        choice = data.get("choices", [{}])[0]
        output_text = choice.get("message", {}).get("content", "")

        # Extract token log-probabilities from OpenRouter response
        token_logprobs: Optional[list[float]] = None
        logprobs_data = choice.get("logprobs")
        if logprobs_data and isinstance(logprobs_data, dict):
            content_logprobs = logprobs_data.get("content", [])
            if content_logprobs:
                token_logprobs = [
                    entry.get("logprob", 0.0) if isinstance(entry, dict) else float(entry)
                    for entry in content_logprobs
                ]

        usage = data.get("usage", {})
        input_tokens = usage.get("prompt_tokens", 0)
        output_tokens = usage.get("completion_tokens", 0)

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
            "OpenRouter Gemma-4 inference completed",
            extra={
                "model_id": self._model_id,
                "run_id": run_id,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "latency_ms": round(latency_ms, 2),
                "has_logprobs": token_logprobs is not None,
                "session_id": self._session_id,
                "timestamp_utc": timestamp,
            },
        )

        return result

    def get_locked_model_version(self) -> str:
        return self._model_id

    def supports_logprobs(self) -> bool:
        return True


class HFInferenceClient(ProviderBase):
    """HuggingFace Inference API provider for SmolLM3-3B."""

    def __init__(self, session_id: Optional[str] = None) -> None:
        self._session_id = session_id or generate_session_id()
        self._model_id = _SMOLLM_MODEL_ID

        hf_token = os.environ.get("HF_TOKEN")
        if not hf_token:
            raise ValueError("HF_TOKEN environment variable is not set")

        self._client = InferenceClient(model=self._model_id, token=hf_token)

        logger.info(
            "HFInferenceClient initialized",
            extra={
                "model_id": self._model_id,
                "session_id": self._session_id,
                "timestamp_utc": utc_timestamp(),
            },
        )

    def infer(self, prompt: str, system_prompt: str, temperature: float) -> InferenceResult:
        """Run inference against SmolLM3-3B via HuggingFace Inference API."""
        run_id = generate_run_id()
        prompt_hash = compute_prompt_hash(prompt, system_prompt)

        # Build the prompt for chat-style inference
        messages: list[dict] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        # Use temperature=0.01 minimum since some HF models reject exactly 0
        effective_temperature = max(temperature, 0.01)

        start_time = time.perf_counter()

        try:
            response = self._client.chat_completion(
                messages=messages,
                max_tokens=_MAX_TOKENS,
                temperature=effective_temperature,
            )
        except Exception as exc:
            # huggingface_hub may raise various exception types
            error_type = type(exc).__name__
            logger.error(
                "HuggingFace Inference API error",
                extra={
                    "model_id": self._model_id,
                    "run_id": run_id,
                    "error_type": error_type,
                    "error": str(exc)[:500],
                    "session_id": self._session_id,
                    "timestamp_utc": utc_timestamp(),
                },
            )
            raise

        latency_ms = (time.perf_counter() - start_time) * 1000.0

        choice = response.choices[0]
        output_text = choice.message.content or ""

        # Extract token log-probabilities if available
        token_logprobs: Optional[list[float]] = None
        if hasattr(choice, "logprobs") and choice.logprobs is not None:
            if hasattr(choice.logprobs, "content") and choice.logprobs.content:
                token_logprobs = [
                    token_lp.logprob
                    for token_lp in choice.logprobs.content
                    if hasattr(token_lp, "logprob")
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
            "HuggingFace SmolLM3 inference completed",
            extra={
                "model_id": self._model_id,
                "run_id": run_id,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "latency_ms": round(latency_ms, 2),
                "has_logprobs": token_logprobs is not None,
                "session_id": self._session_id,
                "timestamp_utc": timestamp,
            },
        )

        return result

    def get_locked_model_version(self) -> str:
        return self._model_id

    def supports_logprobs(self) -> bool:
        return True
