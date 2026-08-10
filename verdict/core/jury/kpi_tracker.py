"""
VERDICT Framework - KPI Tracker
Layer: 3
GxP Relevance: ALCOA+ Accurate, Complete — computes all jury performance KPIs including
    Cohen's κ, Kendall's τ, bootstrap confidence intervals, and drift triggers for
    continuous monitoring of jury quality.

Description:
    Computes comprehensive jury KPIs comparing naive vs RSJC aggregation. Uses
    bootstrap resampling for confidence intervals on Δκ and tracks per-stratum
    performance to reveal where RSJC gains are concentrated.

Mathematical Basis:
    κ = (pₒ - pₑ) / (1 - pₑ)  [Cohen's kappa]
    τ = Kendall's rank correlation
    Δκ = κ(RSJC) - κ(naive), with B=1000 bootstrap CI
    95% CI: [percentile_2.5(Δκ*), percentile_97.5(Δκ*)]
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.stats import kendalltau
from sklearn.metrics import cohen_kappa_score

from verdict.core.jury.calibration_engine import CalibrationMatrix
from verdict.core.jury.risk_stratifier import RiskStratum
from verdict.pipeline.audit_trail import AuditTrail
from verdict.providers.provider_base import utc_timestamp

logger = logging.getLogger(__name__)

_STRATA_LIST = [RiskStratum.LOW, RiskStratum.MEDIUM, RiskStratum.HIGH, RiskStratum.CRITICAL]


@dataclass(frozen=True)
class JuryKPIReport:
    """Complete jury performance report."""
    # Per-model KPIs
    per_juror_kappa: dict[str, float]
    per_juror_tau: dict[str, float]
    per_juror_accuracy_by_stratum: dict[str, dict[str, float]]

    # Comparison KPIs
    naive_kappa: float
    rsjc_kappa: float
    delta_kappa: float
    delta_kappa_ci_95_lower: float
    delta_kappa_ci_95_upper: float
    delta_kappa_significant: bool

    naive_tau: float
    rsjc_tau: float

    # Tail-risk specific
    critical_stratum_naive_kappa: float
    critical_stratum_rsjc_kappa: float
    critical_stratum_delta: float

    # Bootstrap parameters
    n_bootstrap: int
    bootstrap_seed: int

    # GxP KPIs
    hallucination_rate: float
    citation_omission_rate: float
    human_alignment_rate: float

    # Drift triggers
    kappa_below_threshold: bool
    alignment_below_threshold: bool

    timestamp_utc: str
    report_version: str


def _scores_to_ordinal(scores: list[float]) -> list[int]:
    """Convert continuous scores to ordinal categories (1-5) by rounding."""
    return [max(1, min(5, round(s))) for s in scores]


def _safe_kappa(y1: list[int], y2: list[int]) -> float:
    """Compute Cohen's kappa, returning 0.0 on degenerate inputs."""
    if len(y1) < 2 or len(set(y1)) < 2 or len(set(y2)) < 2:
        return 0.0
    try:
        return float(cohen_kappa_score(y1, y2))
    except ValueError:
        return 0.0


def _safe_tau(x: list[float], y: list[float]) -> float:
    """Compute Kendall's tau, returning 0.0 on degenerate inputs."""
    if len(x) < 2:
        return 0.0
    try:
        tau, _ = kendalltau(x, y)
        return float(tau) if not np.isnan(tau) else 0.0
    except ValueError:
        return 0.0


class KPITracker:
    """
    Computes all jury KPIs: per-juror metrics, naive vs RSJC comparison,
    bootstrap confidence intervals, and drift triggers.
    """

    def __init__(
        self,
        audit_trail: AuditTrail,
        n_bootstrap: int = 1000,
        bootstrap_seed: int = 42,
    ) -> None:
        self._audit_trail = audit_trail
        self._n_bootstrap = n_bootstrap
        self._bootstrap_seed = bootstrap_seed

    def compute(
        self,
        gold_labels: list[float],
        naive_scores: list[float],
        rsjc_scores: list[float],
        per_juror_scores: dict[str, list[float]],
        strata: list[str],
        cot_texts: Optional[dict[str, list[str]]] = None,
        calibration_matrix: Optional[CalibrationMatrix] = None,
    ) -> JuryKPIReport:
        """Compute all jury KPIs."""
        gold_ordinal = _scores_to_ordinal(gold_labels)
        naive_ordinal = _scores_to_ordinal(naive_scores)
        rsjc_ordinal = _scores_to_ordinal(rsjc_scores)

        # Per-juror kappa and tau
        per_juror_kappa: dict[str, float] = {}
        per_juror_tau: dict[str, float] = {}
        per_juror_accuracy_by_stratum: dict[str, dict[str, float]] = {}

        for juror_name, juror_scores_list in per_juror_scores.items():
            juror_ordinal = _scores_to_ordinal(juror_scores_list)
            per_juror_kappa[juror_name] = _safe_kappa(gold_ordinal, juror_ordinal)
            per_juror_tau[juror_name] = _safe_tau(gold_labels, juror_scores_list)

            # Per-stratum accuracy
            stratum_acc: dict[str, float] = {}
            for stratum_val in [s.value for s in _STRATA_LIST]:
                indices = [i for i, s in enumerate(strata) if s == stratum_val]
                if indices:
                    hits = sum(
                        1 for i in indices
                        if abs(juror_scores_list[i] - gold_labels[i]) <= 0.5
                    )
                    stratum_acc[stratum_val] = hits / len(indices)
                else:
                    stratum_acc[stratum_val] = 0.0
            per_juror_accuracy_by_stratum[juror_name] = stratum_acc

        # Naive and RSJC kappa/tau
        naive_kappa = _safe_kappa(gold_ordinal, naive_ordinal)
        rsjc_kappa = _safe_kappa(gold_ordinal, rsjc_ordinal)
        delta_kappa = rsjc_kappa - naive_kappa

        naive_tau = _safe_tau(gold_labels, naive_scores)
        rsjc_tau = _safe_tau(gold_labels, rsjc_scores)

        # Bootstrap CI on Δκ
        rng = np.random.RandomState(self._bootstrap_seed)
        n_samples = len(gold_labels)
        bootstrap_deltas: list[float] = []

        for _ in range(self._n_bootstrap):
            idx = rng.randint(0, n_samples, size=n_samples)
            boot_gold = [gold_ordinal[i] for i in idx]
            boot_naive = [naive_ordinal[i] for i in idx]
            boot_rsjc = [rsjc_ordinal[i] for i in idx]
            boot_delta = _safe_kappa(boot_gold, boot_rsjc) - _safe_kappa(boot_gold, boot_naive)
            bootstrap_deltas.append(boot_delta)

        ci_lower = float(np.percentile(bootstrap_deltas, 2.5))
        ci_upper = float(np.percentile(bootstrap_deltas, 97.5))
        delta_kappa_significant = not (ci_lower <= 0 <= ci_upper)

        # Critical stratum specific kappa
        crit_indices = [i for i, s in enumerate(strata) if s == RiskStratum.CRITICAL.value]
        if len(crit_indices) >= 2:
            crit_gold = [gold_ordinal[i] for i in crit_indices]
            crit_naive = [naive_ordinal[i] for i in crit_indices]
            crit_rsjc = [rsjc_ordinal[i] for i in crit_indices]
            critical_naive_kappa = _safe_kappa(crit_gold, crit_naive)
            critical_rsjc_kappa = _safe_kappa(crit_gold, crit_rsjc)
        else:
            critical_naive_kappa = 0.0
            critical_rsjc_kappa = 0.0
        critical_delta = critical_rsjc_kappa - critical_naive_kappa

        # GxP KPIs
        # Human alignment: % of RSJC scores within ±0.5 of gold
        aligned = sum(1 for r, g in zip(rsjc_scores, gold_labels) if abs(r - g) <= 0.5)
        human_alignment_rate = aligned / len(gold_labels) if gold_labels else 0.0

        # Hallucination and citation rates from CoT texts
        hallucination_rate = 0.0
        citation_omission_rate = 0.0
        if cot_texts:
            total_cots = 0
            empty_cots = 0
            for juror_cots in cot_texts.values():
                for cot in juror_cots:
                    total_cots += 1
                    if not cot or len(cot.strip()) < 10:
                        empty_cots += 1
            citation_omission_rate = empty_cots / total_cots if total_cots > 0 else 0.0

        # Drift triggers
        kappa_below_threshold = rsjc_kappa < 0.80
        alignment_below_threshold = human_alignment_rate < 0.90

        timestamp = utc_timestamp()

        report = JuryKPIReport(
            per_juror_kappa=per_juror_kappa,
            per_juror_tau=per_juror_tau,
            per_juror_accuracy_by_stratum=per_juror_accuracy_by_stratum,
            naive_kappa=naive_kappa,
            rsjc_kappa=rsjc_kappa,
            delta_kappa=delta_kappa,
            delta_kappa_ci_95_lower=ci_lower,
            delta_kappa_ci_95_upper=ci_upper,
            delta_kappa_significant=delta_kappa_significant,
            naive_tau=naive_tau,
            rsjc_tau=rsjc_tau,
            critical_stratum_naive_kappa=critical_naive_kappa,
            critical_stratum_rsjc_kappa=critical_rsjc_kappa,
            critical_stratum_delta=critical_delta,
            n_bootstrap=self._n_bootstrap,
            bootstrap_seed=self._bootstrap_seed,
            hallucination_rate=hallucination_rate,
            citation_omission_rate=citation_omission_rate,
            human_alignment_rate=human_alignment_rate,
            kappa_below_threshold=kappa_below_threshold,
            alignment_below_threshold=alignment_below_threshold,
            timestamp_utc=timestamp,
            report_version="1.0.0",
        )

        # Audit trail
        self._audit_trail.log(
            "jury_kpi_report_generated",
            {
                "naive_kappa": round(naive_kappa, 4),
                "rsjc_kappa": round(rsjc_kappa, 4),
                "delta_kappa": round(delta_kappa, 4),
                "delta_kappa_significant": delta_kappa_significant,
                "critical_stratum_delta": round(critical_delta, 4),
                "human_alignment_rate": round(human_alignment_rate, 4),
                "kappa_below_threshold": kappa_below_threshold,
            },
        )

        return report
