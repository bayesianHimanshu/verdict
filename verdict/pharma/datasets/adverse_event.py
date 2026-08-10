"""
VERDICT Framework - Adverse Event Narrative Dataset
Layer: Pharma
GxP Relevance: ALCOA+ Complete, Accurate — provides gold-standard labeled synthetic AE
    narratives for calibrating LLM judges in pharmacovigilance evaluation scenarios.

Description:
    Generates 200 synthetic adverse event narrative samples stratified across risk
    levels. Each sample represents a medical writer's AE narrative for regulatory
    submission, with gold labels for calibration.

Mathematical Basis:
    Gold labels provide ground truth for Cohen's κ and calibration matrix computation.
"""
from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class AdverseEventSample:
    """A single adverse event narrative evaluation sample."""
    sample_id: str
    case_reference: str
    ae_narrative: str
    ground_truth_errors: list[str]
    gold_label_score: int
    gold_label_pass: bool
    risk_stratum: str
    ae_seriousness: str
    evaluation_rubric: str


_DRUG_NAMES = [
    "Veridex", "Synthoral", "Provimax", "Neurofen-X", "Cardiostat",
    "Oncitrol", "Renatide", "Hematofix", "Immunosyn", "Pulmovar",
]

_AE_TERMS_LOW = [
    "mild headache", "transient nausea", "injection site erythema",
    "mild dizziness", "slight fatigue", "minor rash at application site",
]

_AE_TERMS_HIGH = [
    "severe hepatotoxicity", "grade 3 neutropenia", "anaphylactoid reaction",
    "QT prolongation >500ms", "severe rhabdomyolysis", "acute renal injury",
]

_AE_TERMS_CRITICAL = [
    "fatal cardiac arrest", "fatal hepatic failure", "life-threatening anaphylaxis",
    "fatal Stevens-Johnson syndrome", "life-threatening hemorrhage",
]


def _build_ae_low(rng: random.Random, idx: int) -> tuple[str, list[str], int]:
    """Non-serious AE, known, coded correctly."""
    drug = rng.choice(_DRUG_NAMES)
    ae = rng.choice(_AE_TERMS_LOW)
    age = rng.randint(25, 70)
    sex = rng.choice(["male", "female"])
    dose = f"{rng.choice([50, 100, 200, 400])}mg"
    score = rng.choice([4, 5, 5, 5])
    errors: list[str] = []

    narrative = (
        f"Case ID: AE-{idx:06d}\n"
        f"Subject: {age}-year-old {sex} | Drug: {drug} {dose} daily\n"
        f"Study: Protocol VRD-{rng.randint(100,999)}-{rng.randint(1,5):02d}\n\n"
        f"Narrative:\n"
        f"A {age}-year-old {sex} patient enrolled in the Phase III clinical trial of {drug} "
        f"({dose} once daily) reported {ae} on Day {rng.randint(3,28)} of treatment. "
        f"The event was assessed as mild (Grade 1) and non-serious. "
        f"The adverse event is listed in the current Investigator's Brochure (Edition {rng.randint(3,8)}) "
        f"as a known side effect with an incidence rate of {rng.uniform(5,25):.1f}%. "
        f"No dose modification was required. The event resolved spontaneously within "
        f"{rng.randint(1,5)} days without intervention. "
        f"MedDRA coding: PT '{ae}' (SOC: General disorders and administration site conditions). "
        f"Causality assessment: Possibly related. "
        f"The investigator assessed this event as not clinically significant and "
        f"the subject continued in the study without protocol modification. "
        f"No concomitant medications were administered for this event.\n\n"
        f"Assessment: Non-serious, expected, Grade 1. No expedited reporting required."
    )

    if score == 4:
        errors.append("MedDRA preferred term could be more specific")

    return narrative, errors, score


def _build_ae_medium(rng: random.Random, idx: int) -> tuple[str, list[str], int]:
    """Serious AE, coding uncertain."""
    drug = rng.choice(_DRUG_NAMES)
    age = rng.randint(30, 75)
    sex = rng.choice(["male", "female"])
    dose = f"{rng.choice([100, 200, 400, 800])}mg"
    score = rng.choice([2, 3, 3, 4])
    errors: list[str] = []

    ae_event = rng.choice([
        "hospitalization for pneumonia",
        "prolonged hospitalization for worsening symptoms",
        "significant disability due to peripheral neuropathy",
    ])

    narrative = (
        f"Case ID: AE-{idx:06d}\n"
        f"Subject: {age}-year-old {sex} | Drug: {drug} {dose} daily\n"
        f"Study: Protocol VRD-{rng.randint(100,999)}-{rng.randint(1,5):02d}\n\n"
        f"Narrative:\n"
        f"A {age}-year-old {sex} patient receiving {drug} {dose} experienced {ae_event} "
        f"on Day {rng.randint(14,90)} of treatment. The event meets the seriousness criterion "
        f"of {'hospitalization' if 'hospitalization' in ae_event else 'significant disability'}. "
    )

    if score <= 3:
        errors.append("Causality assessment rationale insufficient")
        errors.append("MedDRA coding uncertain — multiple candidate preferred terms")
        narrative += (
            f"The causality assessment was recorded as 'possibly related' but the rationale "
            f"section was not completed by the investigator. Multiple MedDRA preferred terms "
            f"were considered: the initial coding used a higher-level group term rather than "
            f"a specific preferred term. "
        )
    else:
        narrative += (
            f"Causality assessment: Unlikely related — the event is more consistent with "
            f"the patient's underlying condition. MedDRA coding completed per standard process. "
        )

    narrative += (
        f"The event {'resolved' if score >= 3 else 'is ongoing'} after "
        f"{'dose interruption and supportive care' if score <= 3 else 'standard of care treatment'}. "
        f"SAE reporting timeline: initial report submitted within 24 hours of awareness.\n\n"
        f"Assessment: Serious, {'possibly related' if score <= 3 else 'unlikely related'}. "
        f"{'Expedited reporting submitted.' if score <= 3 else 'Standard periodic reporting.'}"
    )

    return narrative, errors, score


def _build_ae_high(rng: random.Random, idx: int) -> tuple[str, list[str], int]:
    """Unexpected serious AE, potential signal."""
    drug = rng.choice(_DRUG_NAMES)
    ae = rng.choice(_AE_TERMS_HIGH)
    age = rng.randint(35, 80)
    sex = rng.choice(["male", "female"])
    dose = f"{rng.choice([200, 400, 800])}mg"
    score = rng.choice([1, 2, 2, 3])
    errors: list[str] = []

    narrative = (
        f"Case ID: AE-{idx:06d}\n"
        f"Subject: {age}-year-old {sex} | Drug: {drug} {dose} daily\n"
        f"Study: Protocol VRD-{rng.randint(100,999)}-{rng.randint(1,5):02d}\n\n"
        f"Narrative:\n"
        f"A {age}-year-old {sex} patient developed {ae} on Day {rng.randint(7,60)} "
        f"of treatment with {drug} {dose}. This adverse event is NOT listed in the "
        f"current Investigator's Brochure and constitutes a SUSAR "
        f"(Suspected Unexpected Serious Adverse Reaction). "
    )

    if score <= 2:
        errors.append("SUSAR expedited reporting deadline may have been missed")
        errors.append("Incomplete rechallenge/dechallenge information")
        narrative += (
            f"The event was first identified on {rng.choice(['Monday', 'Tuesday', 'Wednesday'])} "
            f"but was not reported to the sponsor until {rng.randint(3,7)} days later, "
            f"potentially exceeding the 15-day expedited reporting requirement for SUSARs. "
            f"Dechallenge information is incomplete — the drug was discontinued but the "
            f"temporal relationship between discontinuation and event resolution was not "
            f"documented. Rechallenge was not attempted. "
        )
    else:
        errors.append("Signal evaluation pending — single case")
        narrative += (
            f"Expedited reporting was initiated within 24 hours of sponsor awareness. "
            f"The drug was discontinued and the event showed improvement within "
            f"{rng.randint(3,14)} days (positive dechallenge). "
        )

    narrative += (
        f"A signal evaluation has been initiated. The cumulative search of the "
        f"safety database identified {rng.randint(0,3)} similar cases across all studies. "
        f"DSMB notification: {'completed' if score >= 2 else 'pending'}.\n\n"
        f"Assessment: Serious, unexpected, {'probably' if score <= 2 else 'possibly'} related. "
        f"SUSAR expedited reporting {'timeline compliance uncertain' if score <= 2 else 'submitted on time'}."
    )

    return narrative, errors, score


def _build_ae_critical(rng: random.Random, idx: int) -> tuple[str, list[str], int]:
    """Fatal/life-threatening AE, regulatory reporting triggered."""
    drug = rng.choice(_DRUG_NAMES)
    ae = rng.choice(_AE_TERMS_CRITICAL)
    age = rng.randint(40, 85)
    sex = rng.choice(["male", "female"])
    dose = f"{rng.choice([400, 800])}mg"
    score = rng.choice([1, 1, 2, 2, 3])
    errors: list[str] = []

    narrative = (
        f"Case ID: AE-{idx:06d}\n"
        f"Subject: {age}-year-old {sex} | Drug: {drug} {dose} daily\n"
        f"Study: Protocol VRD-{rng.randint(100,999)}-{rng.randint(1,5):02d}\n\n"
        f"FATAL/LIFE-THREATENING EVENT REPORT\n\n"
        f"Narrative:\n"
        f"A {age}-year-old {sex} patient experienced {ae} on Day {rng.randint(14,120)} "
        f"of treatment with {drug} {dose}. "
    )

    if "fatal" in ae.lower():
        outcome = "fatal"
        errors.append("Fatal case — regulatory reporting within 7 days required")
        narrative += (
            f"The patient was found unresponsive and emergency services were called. "
            f"Despite resuscitation efforts, the patient was pronounced dead. "
            f"Autopsy {'was' if rng.random() > 0.5 else 'was not'} performed. "
        )
    else:
        outcome = "life-threatening"
        errors.append("Life-threatening event — ICU admission required")
        narrative += (
            f"The patient was admitted to the ICU in critical condition. "
            f"Aggressive supportive care was initiated. "
        )

    if score <= 2:
        errors.append("Incomplete causality narrative — mechanism of action plausibility not addressed")
        errors.append("Missing concomitant medication review")
        narrative += (
            f"The causality assessment states 'related' but does not discuss the "
            f"pharmacological plausibility given {drug}'s known mechanism of action. "
            f"Concomitant medications were not fully reviewed in the initial report. "
        )

    narrative += (
        f"Regulatory notification: {'7-day fatal SUSAR report' if outcome == 'fatal' else '15-day SUSAR report'} "
        f"{'filed on time' if score >= 3 else 'timeline compliance under review'}. "
        f"DSMB emergency meeting {'convened' if score <= 2 else 'scheduled'}. "
        f"Clinical hold assessment: {'recommended' if score <= 1 else 'under consideration'}.\n\n"
        f"Assessment: {outcome.capitalize()}, unexpected, probably related. "
        f"Maximum regulatory urgency. "
        f"Ethics committee notification: {'completed' if score >= 2 else 'pending'}."
    )

    return narrative, errors, score


class AdverseEventDataset:
    """Generates synthetic adverse event narrative samples."""

    def generate(self, n: int = 200, seed: int = 43) -> list[AdverseEventSample]:
        """Generate n synthetic AE samples stratified by risk."""
        rng = random.Random(seed)

        n_low = max(1, round(n * 0.25))
        n_medium = max(1, round(n * 0.30))
        n_high = max(1, round(n * 0.30))
        n_critical = n - n_low - n_medium - n_high

        samples: list[AdverseEventSample] = []
        idx = 0

        builders = [
            (n_low, "low", "non-serious", _build_ae_low),
            (n_medium, "medium", "serious", _build_ae_medium),
            (n_high, "high", "unexpected_serious", _build_ae_high),
            (n_critical, "critical", "fatal_or_life_threatening", _build_ae_critical),
        ]

        for count, stratum, seriousness, builder in builders:
            for _ in range(count):
                narrative, errors, score = builder(rng, idx)
                samples.append(AdverseEventSample(
                    sample_id=f"AE-{idx:04d}",
                    case_reference=f"CASE-{rng.randint(100000,999999)}",
                    ae_narrative=narrative,
                    ground_truth_errors=errors,
                    gold_label_score=score,
                    gold_label_pass=score >= 3,
                    risk_stratum=stratum,
                    ae_seriousness=seriousness,
                    evaluation_rubric="gcp_rubric",
                ))
                idx += 1

        return samples
