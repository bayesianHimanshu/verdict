"""
VERDICT Framework - GCP Rubric
Layer: Pharma
GxP Relevance: ALCOA+ Complete, Accurate — defines evaluation criteria for Good Clinical
    Practice compliance in clinical trial documentation.

Description:
    GCP evaluation rubric covering protocol adherence, informed consent, adverse event
    reporting, data integrity, and investigator qualifications. Provides both text
    rubric for LLM prompting and DAG structure.

Mathematical Basis:
    Final Score = Σ wᵢ * bᵢ where bᵢ ∈ {0,1} for each DAG node.
"""
from __future__ import annotations

from verdict.pipeline.dag_executor import DAGNode


_GCP_RUBRIC_TEXT = """
GCP COMPLIANCE EVALUATION RUBRIC — Good Clinical Practice

This rubric evaluates clinical trial documentation against ICH E6(R2) Good Clinical Practice
guidelines, 21 CFR Part 312 (US), and EU Clinical Trials Regulation (536/2014).

SECTION 1: PROTOCOL ADHERENCE (Weight: 25%)
Evaluate whether the clinical activity followed the approved protocol:
- Study procedures performed per protocol schedule of assessments
- Inclusion/exclusion criteria properly applied and documented
- Visit windows respected (or deviations documented)
- Prohibited concomitant medications checked and documented
- Protocol amendments implemented correctly with appropriate approvals
Score: 5 = Full protocol adherence with complete documentation
       3 = Minor deviations documented (e.g., visit outside window, minor procedure omission)
       1 = Major protocol violations (e.g., ineligible subject enrolled, critical assessments missed)

SECTION 2: INFORMED CONSENT (Weight: 20%)
Evaluate the informed consent process:
- Consent obtained before any study-related procedure
- Current IRB/EC-approved version of consent form used
- All required elements present (risks, benefits, alternatives, voluntariness)
- Subject had adequate time to consider participation
- Consent documented with subject signature, date, and time
- Re-consent obtained for protocol amendments affecting subject safety
Score: 5 = Complete, properly documented informed consent
       3 = Consent obtained but minor documentation gaps
       1 = Consent not obtained, wrong version used, or missing signatures

SECTION 3: ADVERSE EVENT REPORTING (Weight: 25%)
Evaluate adverse event documentation and reporting:
- All AEs captured with onset date, severity, seriousness, and outcome
- Causality assessment documented by investigator with rationale
- SAEs reported to sponsor within required timeframe (24 hours)
- SUSARs reported to regulatory authorities per expedited timeline
- MedDRA coding accurate and at appropriate level (PT, not HLT)
- Follow-up reports submitted until event resolution
Score: 5 = Complete AE documentation with timely reporting
       3 = AEs documented but causality rationale insufficient or coding imprecise
       1 = AEs not reported, reporting timelines missed, or fatal/LT events mishandled

SECTION 4: DATA INTEGRITY (Weight: 20%)
Evaluate source data and CRF quality:
- Source documents available and legible
- CRF entries consistent with source data
- Corrections made per GCP (single line, dated, initialed, reason noted)
- Query resolution timely and adequate
- Electronic data have appropriate audit trails
Score: 5 = Complete source data verification with clean audit trail
       3 = Minor inconsistencies between source and CRF
       1 = Missing source data, unresolved queries, or data fabrication concerns

SECTION 5: INVESTIGATOR QUALIFICATIONS (Weight: 10%)
Evaluate investigator and site readiness:
- PI qualifications documented (CV, medical license, GCP training)
- Delegation log current and signed by PI
- Sub-investigators properly trained and delegated
- Adequate resources (staff, facilities, time) for study conduct
Score: 5 = All qualifications and delegations properly documented
       3 = Minor gaps in delegation log or training records
       1 = PI qualifications not documented or delegation log missing

OVERALL SCORING:
Weighted sum 1-5. Score ≥3 = acceptable. Score <3 = non-compliance.
"""


class GCPRubric:
    """Good Clinical Practice evaluation rubric."""

    def get_rubric(self) -> str:
        return _GCP_RUBRIC_TEXT

    def get_dag_nodes(self) -> list[DAGNode]:
        return [
            DAGNode(
                node_id="gcp_protocol_adherence",
                question="Were all study procedures performed per the approved protocol, with deviations properly documented?",
                parent_ids=[],
                weight=0.25,
                required=True,
            ),
            DAGNode(
                node_id="gcp_informed_consent",
                question="Was informed consent properly obtained, documented, and maintained using the current approved version?",
                parent_ids=[],
                weight=0.20,
                required=True,
            ),
            DAGNode(
                node_id="gcp_ae_reporting",
                question="Were all adverse events captured, coded correctly, assessed for causality, and reported within required timelines?",
                parent_ids=[],
                weight=0.25,
                required=True,
            ),
            DAGNode(
                node_id="gcp_data_integrity",
                question="Are CRF entries consistent with source data, with proper correction procedures and audit trails?",
                parent_ids=["gcp_protocol_adherence"],
                weight=0.20,
                required=False,
            ),
            DAGNode(
                node_id="gcp_investigator_qual",
                question="Are investigator qualifications, delegation logs, and training records properly documented?",
                parent_ids=[],
                weight=0.10,
                required=False,
            ),
        ]
