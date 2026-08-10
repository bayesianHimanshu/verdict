"""
VERDICT Framework - JSD Analyzer
Layer: 1
GxP Relevance: ALCOA+ Accurate — computes mathematically exact Jensen-Shannon divergence
    over token log-probability distributions to quantify output non-determinism at the
    distribution level, not just the surface score level.

Description:
    Computes pairwise Jensen-Shannon divergence over token log-probability distributions
    extracted from InferenceResult objects. For providers that do not support native
    logprobs, falls back to character-level bigram distributions as a proxy metric.

Mathematical Basis:
    JSD(P || Q) = (1/2) * KL(P || M) + (1/2) * KL(Q || M)
    Where M = (1/2)(P + Q)
    RC_distribution = 1 - mean(JSD(Pᵢ || Pⱼ)) for all pairs (i,j)
"""
from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from typing import Optional

import numpy as np
from scipy.spatial.distance import jensenshannon

from verdict.providers.provider_base import InferenceResult

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class JSDResult:
    """Result of pairwise JSD computation across stress test runs."""
    pairwise_matrix: np.ndarray  # Shape: (n_runs, n_runs)
    mean_jsd: float
    max_jsd: float
    min_jsd: float
    logprob_native: bool         # Whether native logprobs were used
    proxy_method: Optional[str]  # 'char_bigram' if proxy was used


class JSDAnalyzer:
    """
    Computes pairwise Jensen-Shannon divergence over token log-probability
    distributions extracted from InferenceResult.token_logprobs.

    For providers that do NOT support logprobs:
    - Use character-level bigram distribution of output text as proxy
    - Flag in report: logprob_native=False, proxy_method='char_bigram'
    """

    def compute(self, results: list[InferenceResult]) -> JSDResult:
        """Compute pairwise JSD across all inference results."""
        n = len(results)
        if n < 2:
            return JSDResult(
                pairwise_matrix=np.zeros((n, n)),
                mean_jsd=0.0,
                max_jsd=0.0,
                min_jsd=0.0,
                logprob_native=False,
                proxy_method=None,
            )

        # Determine if native logprobs are available
        has_native_logprobs = all(
            r.token_logprobs is not None and len(r.token_logprobs) > 0
            for r in results
        )

        if has_native_logprobs:
            distributions = [
                self._logprobs_to_distribution(r.token_logprobs)
                for r in results
            ]
            logprob_native = True
            proxy_method = None
        else:
            distributions = [
                self._char_bigram_distribution(r.output_text)
                for r in results
            ]
            logprob_native = False
            proxy_method = "char_bigram"

            logger.info(
                "Using char_bigram proxy for JSD — native logprobs not available",
                extra={"model_id": results[0].model_id},
            )

        # Align distributions to common vocabulary
        aligned = self._align_distributions(distributions)

        # Compute pairwise JSD matrix
        pairwise_matrix = np.zeros((n, n))
        jsd_values: list[float] = []

        for i, j in combinations(range(n), 2):
            jsd_val = float(jensenshannon(aligned[i], aligned[j]) ** 2)
            pairwise_matrix[i][j] = jsd_val
            pairwise_matrix[j][i] = jsd_val
            jsd_values.append(jsd_val)

        mean_jsd = float(np.mean(jsd_values)) if jsd_values else 0.0
        max_jsd = float(np.max(jsd_values)) if jsd_values else 0.0
        min_jsd = float(np.min(jsd_values)) if jsd_values else 0.0

        logger.info(
            "JSD analysis completed",
            extra={
                "n_runs": n,
                "mean_jsd": round(mean_jsd, 6),
                "max_jsd": round(max_jsd, 6),
                "min_jsd": round(min_jsd, 6),
                "logprob_native": logprob_native,
                "proxy_method": proxy_method,
            },
        )

        return JSDResult(
            pairwise_matrix=pairwise_matrix,
            mean_jsd=mean_jsd,
            max_jsd=max_jsd,
            min_jsd=min_jsd,
            logprob_native=logprob_native,
            proxy_method=proxy_method,
        )

    @staticmethod
    def _logprobs_to_distribution(logprobs: list[float]) -> dict[int, float]:
        """Convert token logprobs to a probability distribution via softmax."""
        arr = np.array(logprobs, dtype=np.float64)
        arr = arr - np.max(arr)  # numerical stability
        probs = np.exp(arr)
        probs = probs / np.sum(probs)
        return {i: float(p) for i, p in enumerate(probs)}

    @staticmethod
    def _char_bigram_distribution(text: str) -> dict[str, float]:
        """
        Compute character-level bigram frequency distribution as a proxy
        for token log-probability distributions.
        """
        if len(text) < 2:
            return {"__empty__": 1.0}

        bigrams = [text[i:i + 2] for i in range(len(text) - 1)]
        counts = Counter(bigrams)
        total = sum(counts.values())
        return {bg: count / total for bg, count in counts.items()}

    @staticmethod
    def _align_distributions(distributions: list[dict]) -> list[np.ndarray]:
        """
        Align distributions to a common vocabulary (union of all keys)
        so that JSD can be computed on equal-length vectors.
        """
        all_keys: set = set()
        for dist in distributions:
            all_keys.update(dist.keys())

        sorted_keys = sorted(all_keys, key=str)
        aligned = []

        for dist in distributions:
            vec = np.array(
                [dist.get(k, 1e-10) for k in sorted_keys],
                dtype=np.float64,
            )
            vec = vec / vec.sum()  # re-normalize after adding smoothing
            aligned.append(vec)

        return aligned
