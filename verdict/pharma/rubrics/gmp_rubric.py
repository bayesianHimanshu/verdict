"""
VERDICT Framework - GMP Rubric
Layer: Pharma
GxP Relevance: ALCOA+ Complete, Accurate — defines the evaluation criteria for
    Good Manufacturing Practice compliance assessment, structured as a DAG for
    granular, auditable evaluation.

Description:
    GMP evaluation rubric covering documentation completeness, batch record accuracy,
    deviation handling, equipment qualification, and environmental monitoring. Provides
    both a text rubric for LLM prompting and a DAG structure for node-level evaluation.

Mathematical Basis:
    Final Score = Σ wᵢ * bᵢ where bᵢ ∈ {0,1} for each DAG node.
"""
from __future__ import annotations

from verdict.pipeline.dag_executor import DAGNode


_GMP_RUBRIC_TEXT = """
GMP COMPLIANCE EVALUATION RUBRIC — Good Manufacturing Practice

This rubric is used to evaluate records, documents, and procedures against Good Manufacturing
Practice (GMP) standards as defined by ICH Q7, EU GMP Annex 1-20, and 21 CFR Parts 210/211.

SECTION 1: DOCUMENTATION COMPLETENESS (Weight: 25%)
Evaluate whether the record contains all required elements:
- Unique batch/lot number clearly identified
- Date, time, and operator identification on all entries
- Sequential page numbering with no missing pages
- All fields completed (no blank spaces left unexplained)
- Signatures and countersignatures where required by SOP
- Cross-references to related documents (SOPs, specifications, deviations)
Score: 5 = All elements present and properly formatted
       3 = Minor omissions (e.g., missing countersignature on non-critical step)
       1 = Major omissions (e.g., no batch number, unsigned records, missing pages)

SECTION 2: BATCH RECORD ACCURACY (Weight: 25%)
Evaluate the accuracy of recorded data:
- All calculations verified and correct
- Measured values within specified ranges
- No unexplained corrections or alterations
- Raw data entries match summary/report values
- Units of measurement consistently and correctly applied
- In-process control results properly documented
Score: 5 = All data accurate, consistent, and properly verified
       3 = Minor discrepancies (e.g., rounding differences, unit inconsistencies)
       1 = Major errors (e.g., transcription errors, unverified calculations, OOS not flagged)

SECTION 3: DEVIATION HANDLING (Weight: 20%)
Evaluate how deviations from standard procedures were handled:
- All deviations formally documented at time of occurrence
- Impact assessment completed for each deviation
- Root cause investigation initiated within required timeframe
- Corrective and Preventive Actions (CAPA) defined and tracked
- Deviations classified by severity (minor/major/critical)
- Approval signatures from appropriate authority level
Score: 5 = All deviations properly handled per SOP
       3 = Deviations documented but impact assessment incomplete
       1 = Deviations not documented, or investigation not initiated

SECTION 4: EQUIPMENT QUALIFICATION (Weight: 15%)
Evaluate equipment-related compliance:
- Equipment identification (make, model, serial number) recorded
- Calibration status verified and current at time of use
- Calibration certificates referenced with expiry dates
- Equipment logbook updated with usage entry
- Cleaning status verified before use
Score: 5 = Full equipment traceability and current qualification
       3 = Minor gaps (e.g., logbook entry delayed but completed)
       1 = Critical gaps (e.g., expired calibration, no equipment ID)

SECTION 5: ENVIRONMENTAL MONITORING (Weight: 15%)
Evaluate environmental condition compliance:
- Temperature and humidity recorded at required intervals
- Values within specified ranges for the operation
- Environmental monitoring data attributable to specific production periods
- Excursions documented and investigated
- Cleanroom classification verified (where applicable)
Score: 5 = Complete environmental data within specification
       3 = Data present but monitoring intervals irregular
       1 = Missing environmental data or uninvestigated excursions

OVERALL SCORING:
Calculate weighted sum across all sections. Final score 1-5 (integer).
A score of 3 or above indicates acceptable GMP compliance.
A score below 3 indicates non-compliance requiring investigation.
"""


class GMPRubric:
    """Good Manufacturing Practice evaluation rubric."""

    def get_rubric(self) -> str:
        """Return formatted rubric text for LLM prompting."""
        return _GMP_RUBRIC_TEXT

    def get_dag_nodes(self) -> list[DAGNode]:
        """Return DAG structure for node-level evaluation."""
        return [
            DAGNode(
                node_id="gmp_doc_completeness",
                question="Does the record contain all required documentation elements (batch number, dates, signatures, sequential pages)?",
                parent_ids=[],
                weight=0.25,
                required=True,
            ),
            DAGNode(
                node_id="gmp_batch_accuracy",
                question="Are all recorded data values accurate, properly calculated, and consistent between raw data and summaries?",
                parent_ids=["gmp_doc_completeness"],
                weight=0.25,
                required=True,
            ),
            DAGNode(
                node_id="gmp_deviation_handling",
                question="Were all deviations from standard procedures formally documented, investigated, and resolved with CAPA?",
                parent_ids=[],
                weight=0.20,
                required=False,
            ),
            DAGNode(
                node_id="gmp_equipment_qual",
                question="Is all equipment properly identified, calibrated (current), and logged for this operation?",
                parent_ids=[],
                weight=0.15,
                required=False,
            ),
            DAGNode(
                node_id="gmp_env_monitoring",
                question="Are environmental conditions (temperature, humidity, cleanroom class) recorded, within specification, and attributable to the operation?",
                parent_ids=[],
                weight=0.15,
                required=False,
            ),
        ]
