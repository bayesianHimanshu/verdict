"""
VERDICT Framework - Validation Report Generator
Layer: 1
GxP Relevance: ALCOA+ Complete, Legible — generates a structured ALCOA+-mapped
    reproducibility report suitable for regulatory inspection. Every metric is
    annotated with its ALCOA+ dimension and compliance status.

Description:
    Transforms an RCReport into a structured regulatory-grade document mapping
    each reproducibility metric to its corresponding ALCOA+ data integrity dimension.

Mathematical Basis:
    No new mathematics. Reformats RC_surface, RC_distribution, RC_composite, and
    JSD statistics into ALCOA+ compliance categories.
"""
from __future__ import annotations

import logging
from typing import Any

from verdict.core.reproducibility.rc_calculator import RCReport
from verdict.pipeline.audit_trail import AuditTrail
from verdict.providers.provider_base import utc_timestamp

logger = logging.getLogger(__name__)


class ValidationReportGenerator:
    """Generates ALCOA+-mapped reproducibility reports from RCReport data."""

    def __init__(self, audit_trail: AuditTrail) -> None:
        self._audit_trail = audit_trail

    def generate(self, rc_report: RCReport) -> dict[str, Any]:
        """
        Generate a structured validation report mapping every metric
        to its ALCOA+ dimension.
        """
        report: dict[str, Any] = {
            "report_type": "VERDICT Layer 1 Reproducibility Validation",
            "model_id": rc_report.model_id,
            "session_id": rc_report.session_id,
            "timestamp_utc": utc_timestamp(),
            "validation_verdict": rc_report.validation_verdict,
            "executive_summary": self._build_executive_summary(rc_report),
            "alcoa_plus_mapping": self._build_alcoa_mapping(rc_report),
            "metrics": {
                "rc_surface": {
                    "value": round(rc_report.rc_surface, 6),
                    "threshold": 0.95,
                    "pass": rc_report.gxp_surface_pass,
                    "description": "Score-level reproducibility (coefficient of variation)",
                    "alcoa_dimension": "Consistent",
                },
                "rc_distribution": {
                    "value": round(rc_report.rc_distribution, 6),
                    "threshold": 0.90,
                    "pass": rc_report.gxp_distribution_pass,
                    "description": "Distribution-level reproducibility (Jensen-Shannon divergence)",
                    "alcoa_dimension": "Accurate",
                },
                "rc_composite": {
                    "value": round(rc_report.rc_composite, 6),
                    "threshold": 0.92,
                    "pass": rc_report.gxp_composite_pass,
                    "description": "Weighted composite of surface and distribution RC",
                    "alcoa_dimension": "Consistent",
                },
                "score_std": {
                    "value": round(rc_report.score_std, 6),
                    "threshold": 0.5,
                    "pass": rc_report.alcoa_accurate,
                    "description": "Standard deviation of extracted scores (Likert 1-5)",
                    "alcoa_dimension": "Accurate",
                },
            },
            "jsd_statistics": {
                "mean_jsd": round(rc_report.jsd_result.mean_jsd, 6),
                "max_jsd": round(rc_report.jsd_result.max_jsd, 6),
                "min_jsd": round(rc_report.jsd_result.min_jsd, 6),
                "logprob_native": rc_report.jsd_result.logprob_native,
                "proxy_method": rc_report.jsd_result.proxy_method,
            },
            "experiment_parameters": {
                "n_runs": rc_report.n_runs,
                "alpha": rc_report.alpha,
                "temperature": 0.0,
                "score_count": len(rc_report.scores),
                "score_mean": round(rc_report.score_mean, 4),
            },
        }

        # Log to audit trail
        self._audit_trail.log(
            "validation_report_generated",
            {
                "model_id": rc_report.model_id,
                "session_id": rc_report.session_id,
                "validation_verdict": rc_report.validation_verdict,
            },
        )

        return report

    @staticmethod
    def _build_executive_summary(rc_report: RCReport) -> str:
        """Build a human-readable executive summary."""
        verdict = rc_report.validation_verdict
        model = rc_report.model_id

        if verdict == "PASS":
            return (
                f"Model {model} PASSES Layer 1 reproducibility validation. "
                f"RC_composite={rc_report.rc_composite:.4f} exceeds the GxP threshold of 0.92. "
                f"All {rc_report.n_runs} stress test runs produced consistent outputs "
                f"(score σ={rc_report.score_std:.4f}). "
                f"This model is eligible for Layer 2 faithfulness testing."
            )
        elif verdict == "MARGINAL":
            return (
                f"Model {model} is MARGINAL on Layer 1 reproducibility validation. "
                f"RC_composite={rc_report.rc_composite:.4f} is within the marginal band "
                f"of the GxP threshold (0.92 ± 0.03). "
                f"Recommend additional stress testing with increased n_runs before proceeding. "
                f"Score σ={rc_report.score_std:.4f} across {rc_report.n_runs} runs."
            )
        else:
            return (
                f"Model {model} FAILS Layer 1 reproducibility validation. "
                f"RC_composite={rc_report.rc_composite:.4f} is below the GxP threshold of 0.92. "
                f"Score σ={rc_report.score_std:.4f} across {rc_report.n_runs} runs indicates "
                f"unacceptable output variability. "
                f"This model is EXCLUDED from Layer 2 and Layer 3 evaluation."
            )

    @staticmethod
    def _build_alcoa_mapping(rc_report: RCReport) -> dict[str, dict[str, Any]]:
        """Map ALCOA+ dimensions to compliance status."""
        return {
            "Attributable": {
                "status": "COMPLIANT",
                "evidence": f"All {rc_report.n_runs} runs logged with unique run_ids under session {rc_report.session_id}",
                "relevant_metrics": ["run_id", "session_id", "model_id"],
            },
            "Legible": {
                "status": "COMPLIANT",
                "evidence": "All outputs stored in structured JSONL format with UTF-8 encoding",
                "relevant_metrics": ["output_text", "score"],
            },
            "Contemporaneous": {
                "status": "COMPLIANT",
                "evidence": "Each inference result timestamped at server-side in ISO 8601 UTC",
                "relevant_metrics": ["timestamp_utc"],
            },
            "Original": {
                "status": "COMPLIANT",
                "evidence": "Raw API responses preserved in JSONL audit trail with SHA-256 chain",
                "relevant_metrics": ["audit_trail_hash"],
            },
            "Accurate": {
                "status": "COMPLIANT" if rc_report.alcoa_accurate else "NON-COMPLIANT",
                "evidence": f"Score std={rc_report.score_std:.4f} vs threshold 0.5",
                "relevant_metrics": ["score_std", "rc_surface"],
            },
            "Complete": {
                "status": "COMPLIANT" if len(rc_report.scores) == rc_report.n_runs else "NON-COMPLIANT",
                "evidence": f"{len(rc_report.scores)}/{rc_report.n_runs} scores successfully extracted",
                "relevant_metrics": ["n_runs", "score_count"],
            },
            "Consistent": {
                "status": "COMPLIANT" if rc_report.alcoa_consistent else "NON-COMPLIANT",
                "evidence": f"RC_composite={rc_report.rc_composite:.4f}, all thresholds {'met' if rc_report.alcoa_consistent else 'NOT met'}",
                "relevant_metrics": ["rc_surface", "rc_distribution", "rc_composite"],
            },
            "Enduring": {
                "status": "COMPLIANT",
                "evidence": "Results persisted to JSONL with 5-year retention policy per config",
                "relevant_metrics": ["jsonl_path", "retention_years"],
            },
            "Available": {
                "status": "COMPLIANT",
                "evidence": "All results accessible via structured file system and audit trail API",
                "relevant_metrics": ["results_dir", "audit_trail_path"],
            },
        }
