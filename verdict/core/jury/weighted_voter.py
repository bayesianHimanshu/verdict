"""
VERDICT Framework - Weighted Voter
Layer: 3
GxP Relevance: ALCOA+ Accurate — implements both naive (uniform) and RSJC
    (risk-stratified) voting algorithms to demonstrate calibration benefit.

Description:
    Computes jury scores using naive (simple mean) and RSJC (weighted by
    per-stratum juror accuracy) voting. Weights are normalized per stratum.

Mathematical Basis:
    Naive: score_naive(x) = (1/|J|) * Σⱼ scoreⱼ(x)
    RSJC:  score_RSJC(x) = Σⱼ wⱼ(R(x)) * scoreⱼ(x)
    Where: wⱼ(R) = accuracy_j_on_R / Σₖ accuracy_k_on_R (normalized)
"""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


class WeightedVoter:
    """RSJC weighted voting algorithm and naive baseline."""

    def compute_naive(self, scores: dict[str, float]) -> float:
        """Simple mean of all juror scores."""
        if not scores:
            return 0.0
        return sum(scores.values()) / len(scores)

    def compute_rsjc(
        self,
        scores: dict[str, float],
        weights: dict[str, float],
    ) -> float:
        """
        Weighted vote using RSJC calibration weights.

        If weights are empty or don't cover all jurors, falls back to
        uniform weights (naive) for missing jurors.
        """
        if not scores:
            return 0.0

        if not weights:
            logger.info("No RSJC weights provided — falling back to naive voting")
            return self.compute_naive(scores)

        # Build effective weights: use RSJC where available, uniform otherwise
        effective_weights: dict[str, float] = {}
        for juror_name in scores:
            if juror_name in weights:
                effective_weights[juror_name] = weights[juror_name]
            else:
                effective_weights[juror_name] = 1.0 / len(scores)

        # Normalize weights to sum to 1
        weight_sum = sum(effective_weights.values())
        if weight_sum > 0:
            effective_weights = {
                k: v / weight_sum for k, v in effective_weights.items()
            }
        else:
            effective_weights = {k: 1.0 / len(scores) for k in scores}

        # Weighted sum
        result = sum(
            effective_weights[juror] * scores[juror]
            for juror in scores
        )

        return result

    @staticmethod
    def normalize_weights(weights: dict[str, float]) -> dict[str, float]:
        """Normalize weights to sum to 1.0."""
        total = sum(weights.values())
        if total <= 0:
            n = len(weights)
            return {k: 1.0 / n for k in weights} if n > 0 else {}
        return {k: v / total for k, v in weights.items()}
