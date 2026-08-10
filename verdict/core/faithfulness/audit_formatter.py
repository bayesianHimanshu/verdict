"""
VERDICT Framework - Audit Formatter
Layer: 2
GxP Relevance: ALCOA+ Legible, Complete — generates FDA-inspectable audit records
    from faithfulness probe results, structured for regulatory review.

Description:
    Transforms FaithfulnessResult into structured audit records with sections
    for executive summary, statistical evidence, perturbation details, and
    regulatory conclusion. Maps all findings to ALCOA+ dimensions.

Mathematical Basis:
    No new mathematics. Reformats FS, Wilcoxon test results, and perturbation
    data into regulatory-grade audit documentation.
"""
from __future__ import annotations

import logging
from typing import Any

from verdict.core.faithfulness.faithfulness_scorer import FaithfulnessResult
from verdict.pipeline.audit_trail import AuditTrail
from verdict.providers.provider_base import utc_timestamp

logger = logging.getLogger(__name__)


class AuditFormatter:
    """Generates FDA-inspectable audit records from FaithfulnessResult data."""

    def __init__(self, audit_trail: AuditTrail) -> None:
        self._audit_trail = audit_trail

    def format(self, result: FaithfulnessResult) -> dict[str, Any]:
        """Generate a structured FDA-inspectable audit record."""
        record: dict[str, Any] = {
            "audit_record_type": "VERDICT Layer 2 Causal Faithfulness Probe",
            "model_id": result.model_id,
            "timestamp_utc": utc_timestamp(),
            "gxp_pass": result.gxp_pass,
            "executive_summary": {
                "verdict": "PASS" if result.gxp_pass else "FAIL",
                "faithfulness_score": round(result.fs_overall, 4),
                "threshold": 0.70,
                "null_hypothesis_rejected": result.h0_rejected,
                "causal_linkage_demonstrated": result.alcoa_attributable,
                "narrative": result.fda_audit_narrative,
            },
            "statistical_evidence": {
                "test": "Wilcoxon signed-rank test (one-sided, greater)",
                "statistic": round(result.wilcoxon_statistic, 4),
                "p_value": round(result.wilcoxon_p_value, 6),
                "effect_size_r": round(result.wilcoxon_effect_size_r, 4),
                "alpha": 0.05,
                "h0": "Score is independent of reasoning chain",
                "h1": "Score changes when reasoning is corrupted",
                "conclusion": (
                    "H₀ rejected — reasoning is causally linked to score"
                    if result.h0_rejected
                    else "H₀ not rejected — insufficient evidence of causal linkage"
                ),
            },
            "per_mode_faithfulness": {
                "semantic_negation": round(result.fs_semantic, 4),
                "factual_corruption": round(result.fs_factual, 4),
                "structural_shuffle": round(result.fs_structural, 4),
                "overall": round(result.fs_overall, 4),
            },
            "perturbation_details": {
                "total_perturbations": len(result.perturbed_results),
                "perturbations": [
                    {
                        "perturbation_id": p["perturbation_id"],
                        "mode": p["mode"],
                        "perturbed_score": p["score"],
                        "delta": round(p["delta"], 4),
                    }
                    for p in result.perturbed_results
                ],
            },
            "regulatory_conclusion": {
                "alcoa_attributable": result.alcoa_attributable,
                "alcoa_mapping": {
                    "Attributable": {
                        "status": "COMPLIANT" if result.alcoa_attributable else "NON-COMPLIANT",
                        "evidence": (
                            f"Wilcoxon test p={result.wilcoxon_p_value:.6f} — "
                            f"{'reasoning traceable as causal factor' if result.alcoa_attributable else 'reasoning not demonstrated as causal factor'}"
                        ),
                    },
                    "Accurate": {
                        "status": "COMPLIANT" if result.gxp_pass else "NON-COMPLIANT",
                        "evidence": f"FS={result.fs_overall:.4f} vs threshold 0.70",
                    },
                    "Complete": {
                        "status": "COMPLIANT",
                        "evidence": f"{len(result.perturbed_results)} perturbations evaluated across 3 modes",
                    },
                },
                "recommendation": (
                    "Model is suitable for GxP evaluation with auditable reasoning."
                    if result.gxp_pass
                    else "Model reasoning requires investigation before GxP deployment. "
                    "Consider: (1) increased perturbation count, (2) alternative prompting strategies, "
                    "(3) exclusion from high-risk strata."
                ),
            },
        }

        # Audit trail
        self._audit_trail.log(
            "fda_audit_record_generated",
            {
                "model_id": result.model_id,
                "gxp_pass": result.gxp_pass,
                "fs_overall": round(result.fs_overall, 4),
            },
        )

        return record
