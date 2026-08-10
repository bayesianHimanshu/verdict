"""
VERDICT Framework - Drift Monitor
Layer: Pipeline
GxP Relevance: ALCOA+ Consistent, Enduring — continuous monitoring of jury performance
    ensures that model degradation is detected before it impacts patient safety decisions.

Description:
    Monitors Cohen's κ over a sliding window and triggers alerts when degradation
    exceeds a configurable threshold. Provides trend statistics for dashboard display.

Mathematical Basis:
    Drift detection: |κ_current - κ_baseline| > threshold triggers investigation.
    Rolling window: last N evaluations used for current κ estimate.
"""
from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np

from verdict.providers.provider_base import utc_timestamp

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DriftAlert:
    """Alert raised when performance drift is detected."""
    metric_name: str
    current_value: float
    baseline_value: float
    delta: float
    threshold: float
    triggered: bool
    timestamp_utc: str


class DriftMonitor:
    """
    Monitors κ degradation over a sliding window.
    Triggers alerts when performance drops exceed threshold.
    """

    def __init__(
        self,
        window_size: int = 100,
        kappa_degradation_trigger: float = 0.05,
    ) -> None:
        self._window_size = window_size
        self._kappa_degradation_trigger = kappa_degradation_trigger
        self._history: deque[float] = deque(maxlen=window_size)
        self._baseline: Optional[float] = None
        self._alert_count = 0

    def update(self, new_kappa: float) -> Optional[DriftAlert]:
        """
        Add a new κ observation and check for drift.
        Returns a DriftAlert if drift is detected, None otherwise.
        """
        self._history.append(new_kappa)

        # Set baseline from first full window
        if self._baseline is None and len(self._history) >= self._window_size:
            self._baseline = float(np.mean(list(self._history)))

        if self._baseline is None:
            return None

        current_mean = float(np.mean(list(self._history)))
        delta = self._baseline - current_mean  # positive = degradation

        triggered = delta > self._kappa_degradation_trigger

        if triggered:
            self._alert_count += 1
            logger.warning(
                "Drift detected: κ degradation of %.4f exceeds threshold %.4f",
                delta,
                self._kappa_degradation_trigger,
                extra={
                    "baseline": round(self._baseline, 4),
                    "current": round(current_mean, 4),
                    "alert_count": self._alert_count,
                },
            )

        alert = DriftAlert(
            metric_name="cohen_kappa",
            current_value=current_mean,
            baseline_value=self._baseline,
            delta=delta,
            threshold=self._kappa_degradation_trigger,
            triggered=triggered,
            timestamp_utc=utc_timestamp(),
        )

        return alert if triggered else None

    def get_trend(self) -> dict:
        """Return windowed statistics for dashboard display."""
        if not self._history:
            return {
                "window_size": self._window_size,
                "observations": 0,
                "baseline": None,
                "current_mean": None,
                "current_std": None,
                "min": None,
                "max": None,
                "alert_count": self._alert_count,
            }

        values = list(self._history)
        return {
            "window_size": self._window_size,
            "observations": len(values),
            "baseline": round(self._baseline, 4) if self._baseline else None,
            "current_mean": round(float(np.mean(values)), 4),
            "current_std": round(float(np.std(values)), 4),
            "min": round(float(np.min(values)), 4),
            "max": round(float(np.max(values)), 4),
            "alert_count": self._alert_count,
        }

    def reset_baseline(self) -> None:
        """Reset the baseline to the current window mean."""
        if self._history:
            self._baseline = float(np.mean(list(self._history)))
            logger.info(
                "Drift monitor baseline reset to %.4f",
                self._baseline,
            )
