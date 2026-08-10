"""
VERDICT Framework - Calibration Engine
Layer: 3
GxP Relevance: ALCOA+ Accurate, Consistent — builds the juror accuracy matrix that
    drives RSJC weighting. Calibration data is hashed for integrity verification.

Description:
    Builds and maintains the juror accuracy matrix per risk stratum using pharma
    synthetic datasets with gold-standard labels. The matrix shape is (n_jurors, n_strata)
    and represents each juror's accuracy on each risk stratum.

Mathematical Basis:
    accuracy_j_R = hits_j_on_R / total_in_R
    where hit = |juror_score - gold_label| <= 0.5
    w_j(R) = accuracy_j_R / Σ_k accuracy_k_R (normalized per stratum)
"""
from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from verdict.core.jury.risk_stratifier import RiskStratum
from verdict.pipeline.audit_trail import AuditTrail
from verdict.providers.provider_base import utc_timestamp

logger = logging.getLogger(__name__)

_HIT_TOLERANCE = 0.5
_STRATA_LIST = [RiskStratum.LOW, RiskStratum.MEDIUM, RiskStratum.HIGH, RiskStratum.CRITICAL]


@dataclass
class CalibrationSample:
    """A single calibration sample with gold-standard label."""
    sample_id: str
    prompt: str
    gold_label_score: float
    risk_stratum: str


@dataclass
class CalibrationMatrix:
    """Juror accuracy matrix across risk strata."""
    juror_names: list[str]
    strata: list[str]
    accuracy_matrix: np.ndarray  # (n_jurors, n_strata)
    sample_counts: np.ndarray    # (n_strata,)
    fit_timestamp_utc: str
    calibration_set_hash: str

    def to_dict(self) -> dict:
        return {
            "juror_names": self.juror_names,
            "strata": self.strata,
            "accuracy_matrix": self.accuracy_matrix.tolist(),
            "sample_counts": self.sample_counts.tolist(),
            "fit_timestamp_utc": self.fit_timestamp_utc,
            "calibration_set_hash": self.calibration_set_hash,
        }


class CalibrationEngine:
    """
    Builds and maintains the juror accuracy matrix per risk stratum.

    Calibration set: pharma synthetic datasets with gold labels.
    Accuracy = hits / total per stratum, where hit = |juror - gold| <= 0.5.
    """

    def __init__(self, audit_trail: AuditTrail, results_dir: Optional[str] = None) -> None:
        self._audit_trail = audit_trail
        self._results_dir = Path(results_dir or "./results")
        self._results_dir.mkdir(parents=True, exist_ok=True)
        self._matrix: Optional[CalibrationMatrix] = None

    def fit(
        self,
        calibration_data: list[CalibrationSample],
        juror_scores: dict[str, dict[str, float]],
    ) -> CalibrationMatrix:
        """
        Build the calibration matrix from calibration data and juror predictions.

        Args:
            calibration_data: List of samples with gold labels
            juror_scores: {juror_name: {sample_id: score}} — predictions from each juror
        """
        juror_names = sorted(juror_scores.keys())
        strata_names = [s.value for s in _STRATA_LIST]
        n_jurors = len(juror_names)
        n_strata = len(_STRATA_LIST)

        accuracy_matrix = np.zeros((n_jurors, n_strata), dtype=np.float64)
        sample_counts = np.zeros(n_strata, dtype=np.int64)

        # Group samples by stratum
        stratum_samples: dict[str, list[CalibrationSample]] = {s.value: [] for s in _STRATA_LIST}
        for sample in calibration_data:
            stratum_key = sample.risk_stratum.lower()
            if stratum_key in stratum_samples:
                stratum_samples[stratum_key].append(sample)

        # Compute accuracy per juror per stratum
        for s_idx, stratum in enumerate(_STRATA_LIST):
            samples = stratum_samples[stratum.value]
            sample_counts[s_idx] = len(samples)

            if not samples:
                continue

            for j_idx, juror_name in enumerate(juror_names):
                hits = 0
                total = 0

                for sample in samples:
                    if sample.sample_id in juror_scores.get(juror_name, {}):
                        predicted = juror_scores[juror_name][sample.sample_id]
                        if abs(predicted - sample.gold_label_score) <= _HIT_TOLERANCE:
                            hits += 1
                        total += 1

                accuracy_matrix[j_idx, s_idx] = hits / total if total > 0 else 0.0

        # Compute calibration set hash
        cal_str = json.dumps(
            [{"id": s.sample_id, "gold": s.gold_label_score, "stratum": s.risk_stratum}
             for s in calibration_data],
            sort_keys=True,
        )
        cal_hash = hashlib.sha256(cal_str.encode()).hexdigest()

        timestamp = utc_timestamp()

        self._matrix = CalibrationMatrix(
            juror_names=juror_names,
            strata=strata_names,
            accuracy_matrix=accuracy_matrix,
            sample_counts=sample_counts,
            fit_timestamp_utc=timestamp,
            calibration_set_hash=cal_hash,
        )

        # Serialize to JSON
        matrix_path = self._results_dir / "calibration_matrix.json"
        with open(matrix_path, "w", encoding="utf-8") as f:
            json.dump(self._matrix.to_dict(), f, indent=2)

        # Audit trail
        self._audit_trail.log(
            "calibration_matrix_fitted",
            {
                "juror_names": juror_names,
                "n_samples": len(calibration_data),
                "sample_counts_per_stratum": sample_counts.tolist(),
                "accuracy_matrix": accuracy_matrix.tolist(),
                "calibration_set_hash": cal_hash,
            },
        )

        logger.info(
            "Calibration matrix fitted",
            extra={
                "n_jurors": n_jurors,
                "n_samples": len(calibration_data),
                "matrix_path": str(matrix_path),
                "timestamp_utc": timestamp,
            },
        )

        return self._matrix

    def get_weights(self, stratum: RiskStratum) -> dict[str, float]:
        """
        Return normalized accuracy weights for the given risk stratum.
        Falls back to uniform weights if no calibration data exists.
        """
        if self._matrix is None:
            logger.warning("No calibration matrix — returning uniform weights")
            return {}

        s_idx = _STRATA_LIST.index(stratum)
        accuracies = self._matrix.accuracy_matrix[:, s_idx]

        # If all accuracies are zero, return uniform
        total = float(np.sum(accuracies))
        if total <= 0:
            n = len(self._matrix.juror_names)
            return {name: 1.0 / n for name in self._matrix.juror_names}

        return {
            name: float(acc / total)
            for name, acc in zip(self._matrix.juror_names, accuracies)
        }
