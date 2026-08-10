"""
VERDICT Framework - RC Calculator
Layer: 1
GxP Relevance: ALCOA+ Accurate, Consistent — computes the Reproducibility Coefficient
    as the primary metric for LLM output determinism validation. Maps directly to
    GxP acceptance thresholds for regulatory compliance.

Description:
    Computes all three RC variants (surface, distribution, composite) from
    StressTester output and JSD analysis. Determines GxP PASS/FAIL/MARGINAL
    verdicts against configurable thresholds.

Mathematical Basis:
    RC_surface(x) = 1 - (σ(S₁..Sₙ) / μ(S₁..Sₙ))  [coefficient of variation]
    RC_distribution(x) = 1 - mean_JSD
    RC_composite = α * RC_surface + (1-α) * RC_distribution, α=0.4
    GxP thresholds: surface≥0.95, distribution≥0.90, composite≥0.92
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Optional

import numpy as np

from verdict.core.reproducibility.jsd_analyzer import JSDResult
from verdict.pipeline.audit_trail import AuditTrail
from verdict.providers.provider_base import InferenceResult, utc_timestamp

logger = logging.getLogger(__name__)

_DEFAULT_ALPHA = 0.4
_RC_SURFACE_THRESHOLD = 0.95
_RC_DISTRIBUTION_THRESHOLD = 0.90
_RC_COMPOSITE_THRESHOLD = 0.92
_SCORE_STD_MAX_LIKERT5 = 0.5
_MARGINAL_BAND = 0.03


@dataclass(frozen=True)
class RCReport:
    """Complete reproducibility coefficient report for a single model."""
    model_id: str
    session_id: str
    n_runs: int
    rc_surface: float
    rc_distribution: float
    rc_composite: float
    alpha: float
    scores: list[float]
    score_mean: float
    score_std: float
    jsd_result: JSDResult
    gxp_surface_pass: bool
    gxp_distribution_pass: bool
    gxp_composite_pass: bool
    alcoa_consistent: bool
    alcoa_accurate: bool
    timestamp_utc: str
    validation_verdict: str


class RCCalculator:
    """
    Computes all three RC variants from StressTester output.

    Returns RCReport which maps every metric to its ALCOA+ dimension.
    """

    def __init__(
        self,
        audit_trail: AuditTrail,
        alpha: float = _DEFAULT_ALPHA,
    ) -> None:
        self._audit_trail = audit_trail
        self._alpha = alpha

    def compute(
        self,
        results: list[InferenceResult],
        jsd_result: JSDResult,
    ) -> RCReport:
        """Compute all RC metrics and generate the report."""
        if not results:
            raise ValueError("Cannot compute RC from empty results list")

        model_id = results[0].model_id
        session_id = results[0].session_id

        # Extract scores from output text
        scores = self._extract_scores(results)

        if not scores:
            logger.warning(
                "No scores could be extracted from outputs",
                extra={"model_id": model_id, "session_id": session_id},
            )
            scores = [0.0]

        scores_arr = np.array(scores, dtype=np.float64)
        score_mean = float(np.mean(scores_arr))
        score_std = float(np.std(scores_arr))

        # RC_surface: 1 - coefficient of variation
        if score_mean != 0:
            rc_surface = 1.0 - (score_std / abs(score_mean))
        else:
            rc_surface = 0.0
        rc_surface = max(0.0, min(1.0, rc_surface))

        # RC_distribution: 1 - mean JSD
        rc_distribution = 1.0 - jsd_result.mean_jsd
        rc_distribution = max(0.0, min(1.0, rc_distribution))

        # RC_composite
        rc_composite = self._alpha * rc_surface + (1.0 - self._alpha) * rc_distribution
        rc_composite = max(0.0, min(1.0, rc_composite))

        # GxP pass/fail determination
        gxp_surface_pass = rc_surface >= _RC_SURFACE_THRESHOLD
        gxp_distribution_pass = rc_distribution >= _RC_DISTRIBUTION_THRESHOLD
        gxp_composite_pass = rc_composite >= _RC_COMPOSITE_THRESHOLD

        alcoa_consistent = gxp_surface_pass and gxp_distribution_pass and gxp_composite_pass
        alcoa_accurate = score_std < _SCORE_STD_MAX_LIKERT5

        # Determine verdict with marginal band
        validation_verdict = self._determine_verdict(
            rc_surface, rc_distribution, rc_composite
        )

        timestamp = utc_timestamp()

        report = RCReport(
            model_id=model_id,
            session_id=session_id,
            n_runs=len(results),
            rc_surface=rc_surface,
            rc_distribution=rc_distribution,
            rc_composite=rc_composite,
            alpha=self._alpha,
            scores=scores,
            score_mean=score_mean,
            score_std=score_std,
            jsd_result=jsd_result,
            gxp_surface_pass=gxp_surface_pass,
            gxp_distribution_pass=gxp_distribution_pass,
            gxp_composite_pass=gxp_composite_pass,
            alcoa_consistent=alcoa_consistent,
            alcoa_accurate=alcoa_accurate,
            timestamp_utc=timestamp,
            validation_verdict=validation_verdict,
        )

        # Log to audit trail before returning
        self._audit_trail.log(
            "rc_report_generated",
            {
                "model_id": model_id,
                "session_id": session_id,
                "n_runs": len(results),
                "rc_surface": round(rc_surface, 6),
                "rc_distribution": round(rc_distribution, 6),
                "rc_composite": round(rc_composite, 6),
                "score_mean": round(score_mean, 4),
                "score_std": round(score_std, 4),
                "validation_verdict": validation_verdict,
                "gxp_surface_pass": gxp_surface_pass,
                "gxp_distribution_pass": gxp_distribution_pass,
                "gxp_composite_pass": gxp_composite_pass,
            },
        )

        logger.info(
            "RC report generated",
            extra={
                "model_id": model_id,
                "rc_composite": round(rc_composite, 4),
                "verdict": validation_verdict,
                "session_id": session_id,
                "timestamp_utc": timestamp,
            },
        )

        return report

    @staticmethod
    def _extract_scores(results: list[InferenceResult]) -> list[float]:
        """Extract numeric scores from <score> tags in output text."""
        scores: list[float] = []
        score_pattern = re.compile(r"<score>\s*([\d.]+)\s*</score>", re.IGNORECASE)

        for result in results:
            match = score_pattern.search(result.output_text)
            if match:
                try:
                    score = float(match.group(1))
                    scores.append(score)
                except ValueError:
                    logger.warning(
                        "Could not parse score value: %s",
                        match.group(1),
                        extra={"run_id": result.run_id},
                    )
            else:
                logger.warning(
                    "No <score> tag found in output",
                    extra={
                        "run_id": result.run_id,
                        "output_preview": result.output_text[:200],
                    },
                )
        return scores

    @staticmethod
    def _determine_verdict(
        rc_surface: float,
        rc_distribution: float,
        rc_composite: float,
    ) -> str:
        """
        Determine PASS/FAIL/MARGINAL verdict.
        MARGINAL if any metric is within marginal_band (3%) of its threshold but below it.
        """
        all_pass = (
            rc_surface >= _RC_SURFACE_THRESHOLD
            and rc_distribution >= _RC_DISTRIBUTION_THRESHOLD
            and rc_composite >= _RC_COMPOSITE_THRESHOLD
        )
        if all_pass:
            return "PASS"

        # Check if any failing metric is within marginal band
        marginal = False
        if rc_surface < _RC_SURFACE_THRESHOLD:
            if rc_surface >= _RC_SURFACE_THRESHOLD - _MARGINAL_BAND:
                marginal = True
        if rc_distribution < _RC_DISTRIBUTION_THRESHOLD:
            if rc_distribution >= _RC_DISTRIBUTION_THRESHOLD - _MARGINAL_BAND:
                marginal = True
        if rc_composite < _RC_COMPOSITE_THRESHOLD:
            if rc_composite >= _RC_COMPOSITE_THRESHOLD - _MARGINAL_BAND:
                marginal = True

        return "MARGINAL" if marginal else "FAIL"
