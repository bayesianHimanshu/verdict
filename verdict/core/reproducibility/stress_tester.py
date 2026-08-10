"""
VERDICT Framework - Stress Tester
Layer: 1
GxP Relevance: ALCOA+ Consistent, Contemporaneous — each inference is logged immediately
    upon receipt, ensuring the audit trail reflects the exact sequence and timing of
    repeated evaluations.

Description:
    Runs n identical inferences against a provider and collects raw outputs for
    reproducibility analysis. Each run is a fresh API call with no caching,
    temperature=0 hardcoded, and minimum 500ms inter-run delay.

Mathematical Basis:
    Provides the raw data {S₁, S₂, ..., Sₙ} and {P₁, P₂, ..., Pₙ} needed for
    RC_surface (score variance) and RC_distribution (JSD over logprob distributions).
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Optional

from verdict.pipeline.audit_trail import AuditTrail
from verdict.providers.provider_base import (
    InferenceResult,
    ProviderBase,
    generate_session_id,
    utc_timestamp,
)

logger = logging.getLogger(__name__)

_TEMPERATURE = 0.0
_DEFAULT_N_RUNS = 30
_INTER_RUN_DELAY_S = 0.5


class StressTester:
    """
    Runs n identical inferences against a provider and collects raw outputs.

    Critical requirements:
    - Each run is a fresh API call (no caching)
    - All runs use temperature=0 (hardcoded, not configurable)
    - Inter-run delay: 500ms minimum (avoid rate limiting artifacts)
    - All InferenceResult objects persisted to JSONL before RC calculation
    - Run IDs are UUID4, session ID shared across all runs
    """

    def __init__(
        self,
        provider: ProviderBase,
        audit_trail: AuditTrail,
        n_runs: int = _DEFAULT_N_RUNS,
        inter_run_delay_s: float = _INTER_RUN_DELAY_S,
        results_dir: Optional[str] = None,
    ) -> None:
        self._provider = provider
        self._audit_trail = audit_trail
        self._n_runs = n_runs
        self._inter_run_delay_s = inter_run_delay_s
        self._results_dir = Path(results_dir or "./results")
        self._results_dir.mkdir(parents=True, exist_ok=True)

    def run(self, prompt: str, system_prompt: str) -> list[InferenceResult]:
        """
        Execute n identical inferences and return all results.

        Each result is logged to the audit trail immediately upon receipt
        and appended to a JSONL file for persistence.
        """
        session_id = self._audit_trail.session_id
        model_id = self._provider.get_locked_model_version()
        results: list[InferenceResult] = []

        jsonl_path = self._results_dir / f"stress_test_{model_id.replace('/', '_')}_{session_id}.jsonl"

        logger.info(
            "StressTester starting",
            extra={
                "model_id": model_id,
                "n_runs": self._n_runs,
                "temperature": _TEMPERATURE,
                "session_id": session_id,
                "timestamp_utc": utc_timestamp(),
            },
        )

        self._audit_trail.log(
            "stress_test_started",
            {
                "model_id": model_id,
                "n_runs": self._n_runs,
                "temperature": _TEMPERATURE,
                "inter_run_delay_s": self._inter_run_delay_s,
            },
        )

        for i in range(self._n_runs):
            try:
                result = self._provider.infer(
                    prompt=prompt,
                    system_prompt=system_prompt,
                    temperature=_TEMPERATURE,
                )
                results.append(result)

                # Persist to JSONL immediately
                with open(jsonl_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(result.to_dict(), default=str) + "\n")

                # Log to audit trail immediately
                self._audit_trail.log(
                    "stress_test_run_completed",
                    {
                        "run_index": i,
                        "run_id": result.run_id,
                        "model_id": result.model_id,
                        "output_length": len(result.output_text),
                        "latency_ms": result.latency_ms,
                        "has_logprobs": result.token_logprobs is not None,
                    },
                )

                logger.debug(
                    "Stress test run %d/%d completed",
                    i + 1,
                    self._n_runs,
                    extra={
                        "run_id": result.run_id,
                        "model_id": model_id,
                        "latency_ms": round(result.latency_ms, 2),
                        "session_id": session_id,
                    },
                )

            except (ConnectionError, TimeoutError, OSError) as exc:
                logger.error(
                    "Stress test run %d/%d failed",
                    i + 1,
                    self._n_runs,
                    extra={
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "model_id": model_id,
                        "session_id": session_id,
                    },
                )
                self._audit_trail.log(
                    "stress_test_run_failed",
                    {
                        "run_index": i,
                        "model_id": model_id,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    },
                )

            # Inter-run delay to avoid rate limiting artifacts
            if i < self._n_runs - 1:
                time.sleep(self._inter_run_delay_s)

        self._audit_trail.log(
            "stress_test_completed",
            {
                "model_id": model_id,
                "total_runs": self._n_runs,
                "successful_runs": len(results),
                "failed_runs": self._n_runs - len(results),
                "jsonl_path": str(jsonl_path),
            },
        )

        logger.info(
            "StressTester completed",
            extra={
                "model_id": model_id,
                "successful_runs": len(results),
                "failed_runs": self._n_runs - len(results),
                "session_id": session_id,
                "timestamp_utc": utc_timestamp(),
            },
        )

        return results
