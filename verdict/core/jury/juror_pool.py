"""
VERDICT Framework - Juror Pool
Layer: 3
GxP Relevance: ALCOA+ Attributable, Complete — orchestrates parallel inference across
    all juror models, ensuring each evaluation is attributable to specific model versions
    and that jury results are complete even if individual jurors fail.

Description:
    Multi-model parallel orchestration using ThreadPoolExecutor. All jurors evaluate
    identical prompts. Failed jurors are logged and excluded. Minimum viable jury
    size is 2; below that, the result is flagged as INSUFFICIENT.

Mathematical Basis:
    Provides raw scores {s₁, s₂, ..., s₄} for downstream naive and RSJC aggregation.
    Disagreement detection: std(scores) > 1.0 on Likert 1-5 scale.
"""
from __future__ import annotations

import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Optional

import numpy as np

from verdict.core.jury.risk_stratifier import RiskStratum, RiskStratifier, StratumAssignment
from verdict.core.jury.weighted_voter import WeightedVoter
from verdict.pipeline.audit_trail import AuditTrail
from verdict.providers.provider_base import (
    InferenceResult,
    ProviderBase,
    compute_prompt_hash,
    generate_session_id,
    utc_timestamp,
)

logger = logging.getLogger(__name__)

_MINIMUM_VIABLE_JURY = 2
_DISAGREEMENT_STD_THRESHOLD = 1.0


@dataclass
class JuryResult:
    """Complete result of a multi-model jury evaluation."""
    prompt_hash: str
    stratum: RiskStratum
    juror_results: dict[str, InferenceResult]
    juror_scores: dict[str, float]
    juror_cots: dict[str, str]
    naive_score: float
    rsjc_score: float
    rsjc_weights: dict[str, float]
    disagreement_detected: bool
    escalate_to_human: bool
    jury_session_id: str
    timestamp_utc: str


class JurorPool:
    """
    Orchestrates parallel inference across all juror models.

    All jurors run on identical prompts via ThreadPoolExecutor. If any juror
    fails, it is logged and the jury continues with remaining jurors.
    Minimum viable jury is 2 jurors.
    """

    def __init__(
        self,
        providers: dict[str, ProviderBase],
        audit_trail: AuditTrail,
        risk_stratifier: Optional[RiskStratifier] = None,
        weighted_voter: Optional[WeightedVoter] = None,
    ) -> None:
        self._providers = providers
        self._audit_trail = audit_trail
        self._risk_stratifier = risk_stratifier or RiskStratifier()
        self._weighted_voter = weighted_voter or WeightedVoter()

    def evaluate(
        self,
        prompt: str,
        system_prompt: str,
        rubric: str,
        rsjc_weights: Optional[dict[str, float]] = None,
        risk_stratum: Optional[RiskStratum] = None,
    ) -> JuryResult:
        """
        Run all jurors in parallel on the same prompt and aggregate scores.
        """
        jury_session_id = generate_session_id()
        prompt_hash = compute_prompt_hash(prompt, system_prompt)

        # Determine risk stratum
        if risk_stratum is None:
            assignment = self._risk_stratifier.stratify(prompt)
            stratum = assignment.stratum
        else:
            stratum = risk_stratum

        # Build full prompt with rubric
        full_prompt = f"{rubric}\n\n---\n\nDocument to evaluate:\n{prompt}"

        # Run jurors in parallel
        juror_results: dict[str, InferenceResult] = {}
        juror_errors: dict[str, str] = {}

        with ThreadPoolExecutor(max_workers=len(self._providers)) as executor:
            futures = {
                executor.submit(
                    provider.infer, full_prompt, system_prompt, 0.0
                ): name
                for name, provider in self._providers.items()
            }

            for future in as_completed(futures):
                juror_name = futures[future]
                try:
                    result = future.result()
                    juror_results[juror_name] = result
                except (ConnectionError, TimeoutError, OSError, ValueError, RuntimeError) as exc:
                    error_msg = f"{type(exc).__name__}: {exc}"
                    juror_errors[juror_name] = error_msg
                    logger.error(
                        "Juror %s failed",
                        juror_name,
                        extra={
                            "error": error_msg,
                            "jury_session_id": jury_session_id,
                        },
                    )
                    self._audit_trail.log(
                        "juror_failure",
                        {
                            "juror_name": juror_name,
                            "error": error_msg,
                            "jury_session_id": jury_session_id,
                        },
                    )

        # Check minimum viable jury
        if len(juror_results) < _MINIMUM_VIABLE_JURY:
            logger.warning(
                "INSUFFICIENT jury — fewer than %d jurors succeeded",
                _MINIMUM_VIABLE_JURY,
                extra={
                    "successful": len(juror_results),
                    "failed": len(juror_errors),
                    "jury_session_id": jury_session_id,
                },
            )

        # Extract scores and CoTs
        juror_scores: dict[str, float] = {}
        juror_cots: dict[str, str] = {}
        score_pattern = re.compile(r"<score>\s*([\d.]+)\s*</score>", re.IGNORECASE)
        cot_pattern = re.compile(r"<reasoning>(.*?)</reasoning>", re.DOTALL | re.IGNORECASE)

        for name, result in juror_results.items():
            # Extract score
            match = score_pattern.search(result.output_text)
            if match:
                try:
                    juror_scores[name] = float(match.group(1))
                except ValueError:
                    logger.warning("Could not parse score for juror %s", name)
                    juror_scores[name] = 0.0
            else:
                logger.warning("No <score> tag found for juror %s", name)
                juror_scores[name] = 0.0

            # Extract CoT
            cot_match = cot_pattern.search(result.output_text)
            juror_cots[name] = cot_match.group(1).strip() if cot_match else ""

        # Compute scores
        naive_score = self._weighted_voter.compute_naive(juror_scores)

        effective_weights = rsjc_weights or {}
        rsjc_score = self._weighted_voter.compute_rsjc(juror_scores, effective_weights)

        # Disagreement detection
        score_values = list(juror_scores.values())
        disagreement_detected = bool(
            len(score_values) >= 2 and float(np.std(score_values)) > _DISAGREEMENT_STD_THRESHOLD
        )

        # Escalation logic
        escalate_to_human = disagreement_detected or stratum == RiskStratum.CRITICAL

        timestamp = utc_timestamp()

        jury_result = JuryResult(
            prompt_hash=prompt_hash,
            stratum=stratum,
            juror_results=juror_results,
            juror_scores=juror_scores,
            juror_cots=juror_cots,
            naive_score=naive_score,
            rsjc_score=rsjc_score,
            rsjc_weights=effective_weights,
            disagreement_detected=disagreement_detected,
            escalate_to_human=escalate_to_human,
            jury_session_id=jury_session_id,
            timestamp_utc=timestamp,
        )

        # Audit trail
        self._audit_trail.log(
            "jury_evaluation_completed",
            {
                "jury_session_id": jury_session_id,
                "prompt_hash": prompt_hash,
                "stratum": stratum.value,
                "jurors_succeeded": list(juror_results.keys()),
                "jurors_failed": list(juror_errors.keys()),
                "juror_scores": juror_scores,
                "naive_score": round(naive_score, 4),
                "rsjc_score": round(rsjc_score, 4),
                "disagreement_detected": disagreement_detected,
                "escalate_to_human": escalate_to_human,
            },
        )

        return jury_result
