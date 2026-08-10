"""
VERDICT Framework - Model Registry
Layer: Provider
GxP Relevance: ALCOA+ Attributable, Consistent — locked model versions ensure reproducibility
    across experiment runs. Any version drift is detected and logged.

Description:
    Immutable registry of the four judge models used in VERDICT. Model IDs and
    versions are fixed for reproducibility. The registry validates that runtime
    model versions match the locked manifest and logs SHA-based version tracking.

Mathematical Basis:
    No direct mathematical content. Ensures the identity function over model
    versions: version_at_runtime == version_at_registration.
"""
from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from typing import Optional

from verdict.providers.provider_base import utc_timestamp

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelSpec:
    """Specification for a single judge model."""
    name: str
    provider: str
    model_id: str
    tier: str
    supports_logprobs: bool
    note: Optional[str] = None


# Locked model manifest — these are NOT configurable at runtime
_MODEL_MANIFEST: dict[str, ModelSpec] = {
    "gpt54": ModelSpec(
        name="gpt54",
        provider="openai",
        model_id="gpt-5.4",
        tier="high_capability",
        supports_logprobs=True,
    ),
    "claude_sonnet45": ModelSpec(
        name="claude_sonnet45",
        provider="bedrock",
        model_id="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        tier="high_capability",
        supports_logprobs=True,
    ),
    "gemma4_27b": ModelSpec(
        name="gemma4_27b",
        provider="openrouter",
        model_id="google/gemma-4-26b-a4b",
        tier="mid_capability",
        supports_logprobs=True,
    ),
    "smollm3_3b": ModelSpec(
        name="smollm3_3b",
        provider="huggingface_inference",
        model_id="HuggingFaceTB/SmolLM3-3B",
        tier="low_capability",
        supports_logprobs=True,
        note="Intentional stress-test juror. Low weight expected in RSJC calibration.",
    ),
}


class ModelRegistry:
    """
    Locked model version manifest with SHA-based version logging.

    The registry is immutable after construction. Any attempt to use a model
    not in the manifest raises a ValueError.
    """

    def __init__(self) -> None:
        self._manifest = dict(_MODEL_MANIFEST)
        self._version_log: list[dict] = []
        logger.info(
            "ModelRegistry initialized",
            extra={
                "models": list(self._manifest.keys()),
                "manifest_hash": self._compute_manifest_hash(),
                "timestamp_utc": utc_timestamp(),
            },
        )

    def get_spec(self, model_name: str) -> ModelSpec:
        """Retrieve model specification by canonical name."""
        if model_name not in self._manifest:
            raise ValueError(
                f"Model '{model_name}' not in locked manifest. "
                f"Available: {list(self._manifest.keys())}"
            )
        return self._manifest[model_name]

    def get_all_specs(self) -> dict[str, ModelSpec]:
        """Return the full locked manifest."""
        return dict(self._manifest)

    def log_runtime_version(self, model_name: str, runtime_version: str) -> None:
        """
        Log the version observed at runtime. If it differs from the locked
        manifest, emit a WARNING — this is a potential reproducibility violation.
        """
        spec = self.get_spec(model_name)
        entry = {
            "model_name": model_name,
            "locked_model_id": spec.model_id,
            "runtime_version": runtime_version,
            "match": spec.model_id == runtime_version,
            "version_sha": hashlib.sha256(runtime_version.encode()).hexdigest()[:16],
            "timestamp_utc": utc_timestamp(),
        }
        self._version_log.append(entry)

        if not entry["match"]:
            logger.warning(
                "Runtime model version MISMATCH — reproducibility may be compromised",
                extra=entry,
            )
        else:
            logger.info("Runtime model version verified", extra=entry)

    def get_version_log(self) -> list[dict]:
        """Return the full version audit log."""
        return list(self._version_log)

    def _compute_manifest_hash(self) -> str:
        """SHA-256 of the serialized manifest for integrity checking."""
        manifest_str = "|".join(
            f"{k}:{v.model_id}:{v.provider}" for k, v in sorted(self._manifest.items())
        )
        return hashlib.sha256(manifest_str.encode()).hexdigest()[:16]

    @property
    def manifest_hash(self) -> str:
        return self._compute_manifest_hash()

    @property
    def model_names(self) -> list[str]:
        return list(self._manifest.keys())
