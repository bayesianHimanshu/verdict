"""
VERDICT Framework - GLP Rubric
Layer: Pharma
GxP Relevance: ALCOA+ Complete, Accurate — defines evaluation criteria for Good
    Laboratory Practice compliance in analytical method validation contexts.

Description:
    GLP evaluation rubric covering analytical method validation, equipment calibration,
    sample handling, data recording, and study director oversight. Provides both text
    rubric for LLM prompting and DAG structure.

Mathematical Basis:
    Final Score = Σ wᵢ * bᵢ where bᵢ ∈ {0,1} for each DAG node.
"""
from __future__ import annotations

from verdict.pipeline.dag_executor import DAGNode


_GLP_RUBRIC_TEXT = """
GLP COMPLIANCE EVALUATION RUBRIC — Good Laboratory Practice

This rubric evaluates laboratory documentation against OECD Principles of GLP,
21 CFR Part 58 (US FDA), and EU Directive 2004/10/EC.

SECTION 1: ANALYTICAL METHOD VALIDATION (Weight: 25%)
Evaluate whether the analytical method is properly validated:
- Validation parameters appropriate for intended use (specificity, linearity, accuracy,
  precision, range, LOD, LOQ, robustness)
- Acceptance criteria pre-defined and scientifically justified
- Validation executed per approved protocol
- Statistical analysis appropriate and correctly performed
- Method validation report complete with all raw data referenced
Score: 5 = Complete validation per ICH Q2(R2) with all parameters meeting acceptance criteria
       3 = Validation mostly complete but minor parameters missing or borderline results
       1 = Incomplete validation, failed parameters, or no validation protocol

SECTION 2: EQUIPMENT CALIBRATION (Weight: 20%)
Evaluate laboratory equipment compliance:
- All instruments identified (make, model, serial number, asset ID)
- Calibration current at time of use (certificate on file with expiry date)
- Calibration performed against traceable reference standards
- Qualification status documented (IQ/OQ/PQ as applicable)
- Preventive maintenance schedule followed
Score: 5 = Full traceability and current calibration for all equipment
       3 = Calibration current but minor documentation gaps
       1 = Expired calibration, unqualified equipment, or missing traceability

SECTION 3: SAMPLE HANDLING (Weight: 20%)
Evaluate sample management:
- Sample receipt, storage conditions, and chain of custody documented
- Sample identification unique and traceable to study
- Storage conditions monitored and within specification
- Sample integrity maintained (no evidence of degradation or contamination)
- Retention samples stored per SOP
Score: 5 = Complete chain of custody with proper storage verification
       3 = Minor gaps in chain of custody documentation
       1 = Sample integrity compromised or chain of custody broken

SECTION 4: DATA RECORDING (Weight: 20%)
Evaluate raw data quality and integrity:
- Raw data recorded contemporaneously (at time of observation)
- All entries in permanent ink (or electronic equivalent with audit trail)
- Corrections made properly (single line, initialed, dated, reason given)
- Calculations verified by second person
- Electronic data backed up and audit-trailed
- Chromatograms, spectra, and printouts attached and labeled
Score: 5 = Complete, contemporaneous, properly corrected data records
       3 = Data present but corrections not per SOP or verifications delayed
       1 = Missing raw data, backdated entries, or evidence of data manipulation

SECTION 5: STUDY DIRECTOR OVERSIGHT (Weight: 15%)
Evaluate study management:
- Study director identified and qualified
- Study plan/protocol approved before work began
- Amendments to study plan properly documented and approved
- Final report reviewed and signed by study director
- QA inspections conducted and findings addressed
Score: 5 = Full study director oversight with QA involvement
       3 = Study director oversight present but QA findings partially addressed
       1 = No study director oversight or unapproved study plan

OVERALL SCORING:
Weighted sum 1-5. Score ≥3 = GLP compliant. Score <3 = non-compliant.
"""


class GLPRubric:
    """Good Laboratory Practice evaluation rubric."""

    def get_rubric(self) -> str:
        return _GLP_RUBRIC_TEXT

    def get_dag_nodes(self) -> list[DAGNode]:
        return [
            DAGNode(
                node_id="glp_method_validation",
                question="Is the analytical method properly validated with all required parameters meeting pre-defined acceptance criteria?",
                parent_ids=[],
                weight=0.25,
                required=True,
            ),
            DAGNode(
                node_id="glp_equipment_cal",
                question="Are all instruments properly identified, calibrated (current), qualified, and traceable to reference standards?",
                parent_ids=[],
                weight=0.20,
                required=False,
            ),
            DAGNode(
                node_id="glp_sample_handling",
                question="Is the sample chain of custody complete, with proper identification, storage monitoring, and integrity maintained?",
                parent_ids=[],
                weight=0.20,
                required=False,
            ),
            DAGNode(
                node_id="glp_data_recording",
                question="Are raw data recorded contemporaneously, properly corrected, verified, and backed up with audit trails?",
                parent_ids=["glp_method_validation"],
                weight=0.20,
                required=True,
            ),
            DAGNode(
                node_id="glp_study_director",
                question="Is there documented study director oversight with an approved study plan and QA inspections?",
                parent_ids=[],
                weight=0.15,
                required=False,
            ),
        ]
