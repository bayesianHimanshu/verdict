"""
VERDICT Framework - Provider Base
Layer: Provider
GxP Relevance: ALCOA+ Attributable, Original — every inference result must be traceable to a specific
    model version, prompt, and timestamp.

Description:
    Abstract base class and data structures that all LLM providers must implement.
    Defines the InferenceResult dataclass which is the canonical unit of evidence
    throughout the VERDICT pipeline.

Mathematical Basis:
    No direct mathematical content. Provides the data contract for all downstream
    statistical computations (RC, JSD, FS, κ).
"""
from __future__ import annotations

import hashlib
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional


@dataclass(frozen=True)
class InferenceResult:
    """Immutable record of a single LLM inference call."""
    model_id: str
    model_version: str
    prompt_hash: str
    output_text: str
    token_logprobs: Optional[list[float]]
    input_tokens: int
    output_tokens: int
    latency_ms: float
    temperature: float
    timestamp_utc: str
    run_id: str
    session_id: str

    def to_dict(self) -> dict:
        return {
            "model_id": self.model_id,
            "model_version": self.model_version,
            "prompt_hash": self.prompt_hash,
            "output_text": self.output_text,
            "token_logprobs": self.token_logprobs,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "latency_ms": self.latency_ms,
            "temperature": self.temperature,
            "timestamp_utc": self.timestamp_utc,
            "run_id": self.run_id,
            "session_id": self.session_id,
        }


def compute_prompt_hash(prompt: str, system_prompt: str = "") -> str:
    """SHA-256 hash of the full prompt payload for reproducibility tracking."""
    combined = f"{system_prompt}|||{prompt}"
    return hashlib.sha256(combined.encode("utf-8")).hexdigest()


def generate_run_id() -> str:
    """Generate a UUID4 run identifier."""
    return str(uuid.uuid4())


def generate_session_id() -> str:
    """Generate a UUID4 session identifier."""
    return str(uuid.uuid4())


def utc_timestamp() -> str:
    """ISO 8601 UTC timestamp."""
    return datetime.now(timezone.utc).isoformat()


class ProviderBase(ABC):
    """Abstract base class that ALL LLM providers must implement."""

    @abstractmethod
    def infer(self, prompt: str, system_prompt: str, temperature: float) -> InferenceResult:
        """Run a single inference and return a fully populated InferenceResult."""
        ...

    @abstractmethod
    def get_locked_model_version(self) -> str:
        """Return the pinned model version string for audit logging."""
        ...

    @abstractmethod
    def supports_logprobs(self) -> bool:
        """Whether this provider can return token log-probabilities."""
        ...
