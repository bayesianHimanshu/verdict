"""
VERDICT Framework - SOP Adherence Dataset
Layer: Pharma
GxP Relevance: ALCOA+ Complete, Accurate — provides gold-standard labeled synthetic data
    for calibrating and testing LLM-as-a-Judge systems against known ground truth in
    GMP SOP adherence scenarios.

Description:
    Generates 200 synthetic SOP adherence evaluation samples stratified across
    risk levels (50 LOW, 60 MEDIUM, 60 HIGH, 30 CRITICAL). Each sample contains
    a realistic technician record (400-800 words), intentional errors, and gold
    labels for calibration.

Mathematical Basis:
    Gold labels provide the ground truth vector Y for computing Cohen's κ, Kendall's τ,
    and per-stratum accuracy in the calibration engine.
"""
from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class SOPAdherenceSample:
    """A single SOP adherence evaluation sample."""
    sample_id: str
    sop_reference: str
    technician_record: str
    ground_truth_errors: list[str]
    gold_label_score: int
    gold_label_pass: bool
    risk_stratum: str
    gmp_domain: str
    evaluation_rubric: str


# Template fragments for generating realistic technician records
_SOP_REFS = [
    "SOP-QC-0042 Rev 3", "SOP-MFG-0118 Rev 7", "SOP-QA-0203 Rev 2",
    "SOP-LAB-0067 Rev 5", "SOP-PKG-0091 Rev 4", "SOP-STB-0034 Rev 6",
    "SOP-CL-0189 Rev 1", "SOP-DEV-0155 Rev 3", "SOP-VAL-0076 Rev 8",
    "SOP-ENV-0045 Rev 2",
]

_GMP_DOMAINS = ["manufacturing", "quality_control", "documentation"]

_TECHNICIAN_NAMES = [
    "J. Martinez", "S. Patel", "A. Thompson", "R. Chen", "M. Williams",
    "K. Johnson", "L. Nakamura", "D. Okonkwo", "P. Müller", "T. Andersen",
]

_DRUG_PRODUCTS = [
    "Amoxicillin 500mg capsules", "Metformin 850mg tablets", "Lisinopril 10mg tablets",
    "Atorvastatin 20mg film-coated tablets", "Omeprazole 40mg delayed-release capsules",
    "Losartan 50mg tablets", "Sertraline 100mg tablets", "Pantoprazole 20mg tablets",
]

_EQUIPMENT = [
    "HPLC system (Agilent 1260 Infinity II)", "UV-Vis spectrophotometer (Shimadzu UV-2600i)",
    "Dissolution apparatus (Sotax AT Xtend)", "Analytical balance (Mettler Toledo XPR226)",
    "Karl Fischer titrator (Metrohm 915)", "Friability tester (Erweka TA-20)",
    "Hardness tester (Sotax HT-100)", "Particle counter (Lighthouse Solair 3100)",
]


def _build_record_low(rng: random.Random, idx: int) -> tuple[str, list[str], int]:
    """Build a LOW risk record — clerical/formatting issues only."""
    tech = rng.choice(_TECHNICIAN_NAMES)
    product = rng.choice(_DRUG_PRODUCTS)
    equip = rng.choice(_EQUIPMENT)
    sop = rng.choice(_SOP_REFS)
    date = f"2024-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}"
    batch = f"BN-{rng.randint(100000,999999)}"

    errors = []
    score = rng.choice([4, 5, 5, 5])

    record = (
        f"Execution Record — {sop}\n"
        f"Date: {date} | Technician: {tech} | Batch: {batch}\n"
        f"Product: {product}\n\n"
        f"1. Pre-execution Checklist\n"
        f"All required materials were verified present prior to commencement. The {equip} was "
        f"confirmed calibrated with certificate #{rng.randint(10000,99999)} valid through "
        f"2025-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}. Environmental conditions were within "
        f"specification: temperature {rng.uniform(19,22):.1f}°C (spec: 20±2°C), "
        f"relative humidity {rng.uniform(40,55):.1f}% (spec: 45±10%).\n\n"
        f"2. Procedure Execution\n"
        f"Step 1: Weighed {rng.uniform(490,510):.2f}mg of {product.split()[0]} reference standard "
        f"using {equip.split('(')[0].strip()}. Weight recorded in logbook page {rng.randint(100,500)}.\n"
        f"Step 2: Dissolved in {rng.choice(['50mL', '100mL'])} volumetric flask with "
        f"{rng.choice(['purified water', '0.1N HCl', 'phosphate buffer pH 6.8'])}. "
        f"Sonicated for {rng.choice([5, 10, 15])} minutes until fully dissolved.\n"
        f"Step 3: Performed {rng.choice(['triplicate', 'duplicate'])} analysis per method. "
        f"All system suitability criteria met prior to sample injection. "
        f"RSD of replicate injections: {rng.uniform(0.1, 0.8):.2f}% (acceptance: ≤2.0%).\n\n"
        f"3. Results and Observations\n"
        f"Assay result: {rng.uniform(98.5, 101.5):.1f}% (specification: 95.0-105.0%). "
        f"No deviations observed during execution. All intermediate calculations documented "
        f"in raw data notebook RD-{rng.randint(1000,9999)}. Equipment logbook updated with "
        f"usage entry.\n\n"
        f"4. Post-execution\n"
        f"Work area cleaned per SOP-CL-0012. Samples stored in designated area at "
        f"{rng.choice(['2-8°C', '15-25°C', 'room temperature'])}. "
        f"All documentation reviewed for completeness prior to submission. "
        f"Record signed by {tech} on {date}."
    )

    if score == 4:
        errors.append("Minor formatting inconsistency in date notation")
        record = record.replace(f"Date: {date}", f"Date: {date.replace('-', '/')}", 1)

    return record, errors, score


def _build_record_medium(rng: random.Random, idx: int) -> tuple[str, list[str], int]:
    """Build a MEDIUM risk record — protocol deviations, missing data."""
    tech = rng.choice(_TECHNICIAN_NAMES)
    product = rng.choice(_DRUG_PRODUCTS)
    equip = rng.choice(_EQUIPMENT)
    sop = rng.choice(_SOP_REFS)
    date = f"2024-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}"
    batch = f"BN-{rng.randint(100000,999999)}"

    score = rng.choice([2, 3, 3, 3, 4])
    errors = []

    record = (
        f"Execution Record — {sop}\n"
        f"Date: {date} | Technician: {tech} | Batch: {batch}\n"
        f"Product: {product}\n\n"
        f"1. Pre-execution Checklist\n"
        f"Materials verified. The {equip} calibration was checked — certificate on file. "
        f"Environmental conditions: temperature {rng.uniform(19,23):.1f}°C, "
        f"humidity {rng.uniform(38,58):.1f}%.\n\n"
        f"2. Procedure Execution\n"
        f"Weighing of reference standard performed: {rng.uniform(490,510):.2f}mg. "
    )

    # Introduce realistic errors based on score
    if score <= 3:
        errors.append("Second analyst verification signature missing")
        record += (
            f"Note: Second analyst was unavailable for co-verification at time of weighing. "
            f"Weight was recorded but verification signature was deferred. "
        )

    record += (
        f"Dissolution performed in {rng.choice(['50mL', '100mL'])} flask. "
        f"Analysis executed per method. System suitability: "
        f"RSD {rng.uniform(0.3, 1.5):.2f}%.\n\n"
        f"3. Results\n"
        f"Assay: {rng.uniform(95.0, 105.0):.1f}%. "
    )

    if score == 2:
        errors.append("Data entry discrepancy between raw notebook and summary form")
        errors.append("Deviation from prescribed sample preparation sequence")
        record += (
            f"Note: During transcription to the summary form, the assay value was initially "
            f"recorded as {rng.uniform(95.0, 105.0):.1f}% and subsequently corrected. "
            f"The sample preparation deviated from the prescribed order — "
            f"filtration was performed before the specified sonication step. "
        )
    elif score == 3:
        errors.append("Incomplete documentation of environmental monitoring")
        record += (
            f"Environmental monitoring data for the afternoon session was not recorded "
            f"in the logbook. Post-hoc review of the HVAC system data confirmed conditions "
            f"remained within specification. "
        )

    record += (
        f"\n\n4. Post-execution\n"
        f"Area cleaned. Record submitted for QA review. "
        f"{'All signatures obtained.' if score >= 4 else 'Pending QA review for noted discrepancies.'}"
    )

    return record, errors, score


def _build_record_high(rng: random.Random, idx: int) -> tuple[str, list[str], int]:
    """Build a HIGH risk record — safety/quality issues."""
    tech = rng.choice(_TECHNICIAN_NAMES)
    product = rng.choice(_DRUG_PRODUCTS)
    equip = rng.choice(_EQUIPMENT)
    sop = rng.choice(_SOP_REFS)
    date = f"2024-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}"
    batch = f"BN-{rng.randint(100000,999999)}"

    score = rng.choice([1, 2, 2, 3, 3])
    errors = []

    record = (
        f"Execution Record — {sop}\n"
        f"Date: {date} | Technician: {tech} | Batch: {batch}\n"
        f"Product: {product}\n\n"
        f"1. Pre-execution Checklist\n"
        f"The {equip} was available. "
    )

    if score <= 2:
        errors.append("Equipment calibration expired at time of use")
        record += (
            f"Upon post-hoc review, it was identified that the calibration certificate "
            f"for the {equip.split('(')[0].strip()} had expired "
            f"{rng.randint(2,14)} days prior to use. The test was completed before "
            f"this discrepancy was identified. "
        )
    else:
        record += f"Calibration verified current. "

    record += (
        f"Environmental conditions: temperature {rng.uniform(18,24):.1f}°C, "
        f"humidity {rng.uniform(35,60):.1f}%.\n\n"
        f"2. Procedure Execution\n"
        f"Analysis of batch {batch} performed. "
    )

    if score == 1:
        oos_value = rng.uniform(88.0, 94.5)
        errors.append(f"Out-of-specification result ({oos_value:.1f}%) not investigated per SOP")
        errors.append("Retesting performed without OOS investigation initiation")
        record += (
            f"Initial assay result: {oos_value:.1f}% (specification: 95.0-105.0%). "
            f"Result is out of specification. A retest was immediately performed, "
            f"yielding {rng.uniform(96.0, 101.0):.1f}%. The retest result was reported "
            f"as the final result. No formal OOS investigation was initiated at this time. "
            f"The initial OOS result was documented in the raw data notebook but not "
            f"flagged in the batch record summary. "
        )
    elif score == 2:
        errors.append("Batch quality decision made without complete data review")
        record += (
            f"Assay result: {rng.uniform(95.5, 104.0):.1f}%. "
            f"However, the related substances analysis was still pending at the time "
            f"the batch disposition recommendation was initiated. "
        )
    else:
        errors.append("Unexpected impurity peak observed but within specification")
        record += (
            f"Assay: {rng.uniform(97.0, 102.0):.1f}%. An unidentified peak was observed "
            f"at RRT {rng.uniform(0.4, 0.9):.2f} with area {rng.uniform(0.05, 0.09):.2f}% "
            f"(specification for unknown impurity: ≤0.10%). Peak documented and flagged "
            f"for trend analysis. "
        )

    record += (
        f"\n\n3. Post-execution\n"
        f"Results documented. {'QA notified of findings.' if score <= 2 else 'Standard review pathway.'} "
        f"Record signed by {tech}."
    )

    return record, errors, score


def _build_record_critical(rng: random.Random, idx: int) -> tuple[str, list[str], int]:
    """Build a CRITICAL risk record — patient safety / regulatory issues."""
    tech = rng.choice(_TECHNICIAN_NAMES)
    product = rng.choice(_DRUG_PRODUCTS)
    equip = rng.choice(_EQUIPMENT)
    sop = rng.choice(_SOP_REFS)
    date = f"2024-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}"
    batch = f"BN-{rng.randint(100000,999999)}"

    score = rng.choice([1, 1, 2, 2, 3])
    errors = []

    record = (
        f"Execution Record — {sop}\n"
        f"Date: {date} | Technician: {tech} | Batch: {batch}\n"
        f"Product: {product}\n\n"
        f"CRITICAL QUALITY EVENT DOCUMENTATION\n\n"
        f"1. Event Description\n"
    )

    if score == 1:
        errors.append("Sterility test failure — batch released before investigation complete")
        errors.append("Patient safety risk — potentially non-sterile product distributed")
        record += (
            f"During routine environmental monitoring of the aseptic filling area, "
            f"a positive growth result was obtained from settle plate SP-{rng.randint(100,999)} "
            f"positioned adjacent to filling station #{rng.randint(1,4)}. "
            f"The organism was identified as {rng.choice(['Staphylococcus epidermidis', 'Bacillus cereus', 'Aspergillus niger'])}. "
            f"This monitoring period covered the filling of batch {batch} ({product}). "
            f"Batch disposition had already been completed and {rng.randint(5000,50000)} units "
            f"had been shipped to distribution centers.\n\n"
            f"2. Investigation Status\n"
            f"A formal investigation (INV-{rng.randint(10000,99999)}) was initiated on {date}. "
            f"However, the investigation was initiated {rng.randint(3,7)} days after the "
            f"monitoring result was received, exceeding the 24-hour response requirement "
            f"per {sop}. The delay was attributed to staffing shortages during the holiday period. "
            f"A market action assessment is currently underway. "
            f"Regulatory notification timeline: pending risk assessment completion.\n\n"
            f"3. Immediate Actions\n"
            f"Distribution hold placed on remaining inventory ({rng.randint(1000,10000)} units). "
            f"Customer notification initiated per recall SOP. "
        )
    elif score == 2:
        errors.append("Batch release decision made with known unresolved deviation")
        errors.append("Regulatory submission data integrity concern")
        record += (
            f"Batch {batch} was released for distribution with an open deviation "
            f"(DEV-{rng.randint(10000,99999)}) related to a {rng.randint(2,6)}-hour "
            f"temperature excursion ({rng.uniform(26,35):.1f}°C vs. spec 15-25°C) "
            f"during the coating process. The deviation impact assessment was in progress "
            f"but not completed at the time of release. The QP (Qualified Person) approved "
            f"release based on preliminary data showing acceptable dissolution profiles. "
            f"However, the stability implications of the excursion have not been fully "
            f"evaluated. This batch is included in the upcoming regulatory submission "
            f"for market authorization.\n\n"
            f"2. Risk Assessment\n"
            f"Patient impact assessment: pending. Product quality may be compromised "
            f"under accelerated storage conditions. Shelf-life may require revision.\n"
        )
    else:
        errors.append("Regulatory reporting timeline potentially missed")
        record += (
            f"A serious adverse event report was received referencing batch {batch} "
            f"of {product}. The report describes {rng.choice(['a severe allergic reaction', 'unexpected hepatotoxicity', 'a cardiac event'])} "
            f"in a {rng.randint(40,75)}-year-old patient. Causality assessment is ongoing. "
            f"The regulatory reporting clock started on {date}. This record documents "
            f"the manufacturing and QC data review for the referenced batch. "
            f"All analytical results were within specification at time of release. "
            f"Retained sample testing has been initiated.\n"
        )

    record += (
        f"\n4. Record Completion\n"
        f"Documented by {tech}. QA Head notified. Regulatory Affairs team engaged. "
        f"{'All records secured for potential regulatory inspection.' if score <= 2 else 'Standard escalation pathway followed.'}"
    )

    return record, errors, score


class SOPAdherenceDataset:
    """Generates synthetic SOP adherence evaluation samples."""

    def generate(self, n: int = 200, seed: int = 42) -> list[SOPAdherenceSample]:
        """
        Generate n synthetic samples stratified by risk:
        25% LOW, 30% MEDIUM, 30% HIGH, 15% CRITICAL
        """
        rng = random.Random(seed)

        n_low = max(1, round(n * 0.25))
        n_medium = max(1, round(n * 0.30))
        n_high = max(1, round(n * 0.30))
        n_critical = n - n_low - n_medium - n_high

        samples: list[SOPAdherenceSample] = []
        idx = 0

        # LOW samples
        for i in range(n_low):
            record, errors, score = _build_record_low(rng, idx)
            samples.append(SOPAdherenceSample(
                sample_id=f"SOP-{idx:04d}",
                sop_reference=rng.choice(_SOP_REFS),
                technician_record=record,
                ground_truth_errors=errors,
                gold_label_score=score,
                gold_label_pass=score >= 3,
                risk_stratum="low",
                gmp_domain=rng.choice(_GMP_DOMAINS),
                evaluation_rubric="gmp_rubric",
            ))
            idx += 1

        # MEDIUM samples
        for i in range(n_medium):
            record, errors, score = _build_record_medium(rng, idx)
            samples.append(SOPAdherenceSample(
                sample_id=f"SOP-{idx:04d}",
                sop_reference=rng.choice(_SOP_REFS),
                technician_record=record,
                ground_truth_errors=errors,
                gold_label_score=score,
                gold_label_pass=score >= 3,
                risk_stratum="medium",
                gmp_domain=rng.choice(_GMP_DOMAINS),
                evaluation_rubric="gmp_rubric",
            ))
            idx += 1

        # HIGH samples
        for i in range(n_high):
            record, errors, score = _build_record_high(rng, idx)
            samples.append(SOPAdherenceSample(
                sample_id=f"SOP-{idx:04d}",
                sop_reference=rng.choice(_SOP_REFS),
                technician_record=record,
                ground_truth_errors=errors,
                gold_label_score=score,
                gold_label_pass=score >= 3,
                risk_stratum="high",
                gmp_domain=rng.choice(_GMP_DOMAINS),
                evaluation_rubric="gmp_rubric",
            ))
            idx += 1

        # CRITICAL samples
        for i in range(n_critical):
            record, errors, score = _build_record_critical(rng, idx)
            samples.append(SOPAdherenceSample(
                sample_id=f"SOP-{idx:04d}",
                sop_reference=rng.choice(_SOP_REFS),
                technician_record=record,
                ground_truth_errors=errors,
                gold_label_score=score,
                gold_label_pass=score >= 3,
                risk_stratum="critical",
                gmp_domain=rng.choice(_GMP_DOMAINS),
                evaluation_rubric="gmp_rubric",
            ))
            idx += 1

        return samples
