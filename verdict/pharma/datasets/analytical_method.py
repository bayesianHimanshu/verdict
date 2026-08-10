"""
VERDICT Framework - Analytical Method Validation Dataset
Layer: Pharma
GxP Relevance: ALCOA+ Complete, Accurate — provides gold-standard labeled synthetic
    analytical method validation data for calibrating LLM judges in GLP scenarios.

Description:
    Generates 200 synthetic analytical method validation report samples stratified
    across risk levels. Each sample represents a section of an analytical method
    validation report (GLP context).

Mathematical Basis:
    Gold labels provide ground truth for Cohen's κ and calibration matrix computation.
"""
from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class AnalyticalMethodSample:
    """A single analytical method validation evaluation sample."""
    sample_id: str
    method_reference: str
    validation_section: str
    ground_truth_errors: list[str]
    gold_label_score: int
    gold_label_pass: bool
    risk_stratum: str
    validation_parameter: str
    evaluation_rubric: str


_METHODS = [
    "HPLC-UV assay for Veridex tablets",
    "GC-FID residual solvents for Synthoral API",
    "Karl Fischer moisture for Provimax capsules",
    "Dissolution testing for Cardiostat tablets",
    "HPLC-MS/MS potency and impurities for Oncitrol injection",
]

_ANALYSTS = ["Dr. A. Singh", "Dr. M. Fischer", "Dr. L. Kim", "Dr. R. Okafor", "Dr. S. Costa"]


def _build_method_low(rng: random.Random, idx: int) -> tuple[str, list[str], int]:
    """Linearity data, routine parameters."""
    method = rng.choice(_METHODS)
    analyst = rng.choice(_ANALYSTS)
    score = rng.choice([4, 5, 5, 5])
    errors: list[str] = []

    conc_levels = [rng.uniform(50, 150) for _ in range(5)]
    conc_levels.sort()
    r_squared = rng.uniform(0.9990, 0.9999)

    section = (
        f"Method Validation Report — {method}\n"
        f"Section: Linearity | Analyst: {analyst}\n"
        f"Date: 2024-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}\n\n"
        f"Objective: Demonstrate linearity of the analytical method across the working "
        f"range of {conc_levels[0]:.1f}% to {conc_levels[-1]:.1f}% of target concentration.\n\n"
        f"Procedure: Five concentration levels were prepared in triplicate from independent "
        f"stock solutions. Each solution was injected in duplicate.\n\n"
        f"Results:\n"
        f"  Concentration levels: {', '.join(f'{c:.1f}%' for c in conc_levels)}\n"
        f"  Correlation coefficient (r²): {r_squared:.4f}\n"
        f"  Acceptance criterion: r² ≥ 0.999\n"
        f"  Result: {'PASS' if r_squared >= 0.999 else 'FAIL'}\n\n"
        f"  Slope: {rng.uniform(0.95, 1.05):.4f}\n"
        f"  Y-intercept: {rng.uniform(-2, 2):.2f}% (acceptance: ≤2.0% of target response)\n"
        f"  Residual analysis: No systematic trend observed in residual plot.\n\n"
        f"Conclusion: Linearity is demonstrated across the specified range. "
        f"All acceptance criteria are met."
    )

    if score == 4:
        errors.append("Residual plot not formally included in report appendix")

    return section, errors, score


def _build_method_medium(rng: random.Random, idx: int) -> tuple[str, list[str], int]:
    """Specificity, accuracy."""
    method = rng.choice(_METHODS)
    analyst = rng.choice(_ANALYSTS)
    score = rng.choice([2, 3, 3, 4])
    errors: list[str] = []

    section = (
        f"Method Validation Report — {method}\n"
        f"Section: Specificity / Accuracy | Analyst: {analyst}\n"
        f"Date: 2024-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}\n\n"
        f"Objective: Demonstrate that the method can accurately quantify the analyte "
        f"in the presence of potential interferences (excipients, degradation products).\n\n"
        f"Specificity:\n"
        f"  Forced degradation studies performed: acid ({rng.choice(['0.1N', '1N'])} HCl), "
        f"base ({rng.choice(['0.1N', '1N'])} NaOH), oxidative ({rng.choice(['3%', '0.3%'])} H₂O₂), "
        f"photolytic (1.2M lux·hours), thermal ({rng.choice([60, 80, 105])}°C).\n"
    )

    if score <= 3:
        errors.append("Peak purity assessment not performed for all degradation conditions")
        section += (
            f"  Note: Peak purity was assessed for acid and base degradation but was "
            f"NOT evaluated for oxidative and photolytic conditions due to insufficient "
            f"degradation (<5%). The absence of purity confirmation under these conditions "
            f"is a gap in the specificity demonstration.\n"
        )
    else:
        section += (
            f"  Peak purity confirmed under all stress conditions using PDA detector. "
            f"No co-eluting peaks observed at the analyte retention time.\n"
        )

    recoveries = [rng.uniform(97, 103) for _ in range(9)]
    mean_recovery = sum(recoveries) / len(recoveries)

    section += (
        f"\nAccuracy:\n"
        f"  Spike recovery at three levels (80%, 100%, 120%), triplicate each:\n"
        f"  Mean recovery: {mean_recovery:.1f}% (acceptance: 98.0-102.0%)\n"
        f"  RSD: {rng.uniform(0.3, 1.5):.1f}%\n"
        f"  Individual recoveries: {', '.join(f'{r:.1f}%' for r in recoveries)}\n\n"
    )

    if score == 2:
        errors.append("One recovery value outside acceptance range")
        section += (
            f"  Note: One individual recovery ({rng.uniform(96.0, 97.8):.1f}%) fell below "
            f"the 98.0% acceptance criterion. Investigation pending.\n"
        )

    section += (
        f"Conclusion: {'Specificity and accuracy are demonstrated.' if score >= 4 else 'Gaps noted — see deviations.'}"
    )

    return section, errors, score


def _build_method_high(rng: random.Random, idx: int) -> tuple[str, list[str], int]:
    """Precision under stress conditions."""
    method = rng.choice(_METHODS)
    analyst1 = rng.choice(_ANALYSTS)
    analyst2 = rng.choice([a for a in _ANALYSTS if a != analyst1])
    score = rng.choice([1, 2, 2, 3])
    errors: list[str] = []

    section = (
        f"Method Validation Report — {method}\n"
        f"Section: Intermediate Precision (Ruggedness) | Analysts: {analyst1}, {analyst2}\n"
        f"Date: 2024-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}\n\n"
        f"Objective: Evaluate method precision under varied conditions — different analyst, "
        f"different day, different instrument.\n\n"
    )

    rsd_analyst1 = rng.uniform(0.3, 1.2)
    rsd_analyst2 = rng.uniform(0.4, 2.5)
    rsd_overall = rng.uniform(0.5, 3.0)

    if score <= 2:
        rsd_overall = rng.uniform(2.5, 4.0)
        errors.append(f"Overall intermediate precision RSD ({rsd_overall:.1f}%) exceeds acceptance (≤2.0%)")
        if score == 1:
            errors.append("Instrument qualification status not verified for second instrument")
            section += (
                f"Note: The second HPLC instrument (HPLC-{rng.randint(1,10):03d}) used by {analyst2} "
                f"was later found to have an expired operational qualification (OQ). The OQ had "
                f"expired {rng.randint(5,30)} days prior to use. All results from this instrument "
                f"are considered unreliable pending requalification.\n\n"
            )
    else:
        rsd_overall = rng.uniform(0.8, 1.8)
        errors.append("Minor variability between analysts near acceptance limit")

    section += (
        f"Results:\n"
        f"  Analyst 1 ({analyst1}): RSD = {rsd_analyst1:.1f}% (n=6)\n"
        f"  Analyst 2 ({analyst2}): RSD = {rsd_analyst2:.1f}% (n=6)\n"
        f"  Overall intermediate precision: RSD = {rsd_overall:.1f}% (n=12)\n"
        f"  Acceptance criterion: RSD ≤ 2.0%\n"
        f"  Result: {'PASS' if rsd_overall <= 2.0 else 'FAIL'}\n\n"
        f"Conclusion: {'Intermediate precision is demonstrated.' if rsd_overall <= 2.0 else 'Intermediate precision FAILS acceptance criteria. Investigation required.'}"
    )

    return section, errors, score


def _build_method_critical(rng: random.Random, idx: int) -> tuple[str, list[str], int]:
    """Method transfer, cross-site validation."""
    method = rng.choice(_METHODS)
    score = rng.choice([1, 1, 2, 2, 3])
    errors: list[str] = []

    sending_site = rng.choice(["Basel, Switzerland", "Cambridge, MA", "Tokyo, Japan"])
    receiving_site = rng.choice(["Dublin, Ireland", "Singapore", "São Paulo, Brazil"])

    section = (
        f"Method Validation Report — {method}\n"
        f"Section: Method Transfer | Sending: {sending_site} → Receiving: {receiving_site}\n"
        f"Date: 2024-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}\n\n"
        f"CRITICAL: Method transfer for regulatory submission support\n\n"
        f"Objective: Transfer the validated analytical method from {sending_site} "
        f"to {receiving_site} and demonstrate equivalence for regulatory batch release "
        f"testing at the receiving site.\n\n"
    )

    if score <= 2:
        bias = rng.uniform(2.5, 5.0)
        errors.append(f"Systematic bias of {bias:.1f}% between sites exceeds 2.0% criterion")
        errors.append("Method transfer failure — receiving site cannot release batches")
        section += (
            f"Transfer Results:\n"
            f"  Sending site mean: {rng.uniform(99.0, 101.0):.1f}%\n"
            f"  Receiving site mean: {rng.uniform(95.0, 97.0):.1f}%\n"
            f"  Bias: {bias:.1f}% (acceptance: ≤2.0%)\n"
            f"  Result: FAIL\n\n"
            f"Root Cause Investigation:\n"
            f"  Potential factors: {'instrument calibration differences' if score == 2 else 'reagent lot variability AND column brand difference'}. "
            f"  {'Corrective action plan initiated.' if score == 2 else 'Method modification may be required before retransfer.'}\n\n"
        )
        if score == 1:
            errors.append("Regulatory submission timeline at risk due to failed transfer")
            section += (
                f"IMPACT: The planned regulatory submission for {rng.choice(['EU', 'US FDA', 'PMDA'])} "
                f"market authorization requires batch release data from {receiving_site}. "
                f"This transfer failure puts the submission timeline at risk. "
                f"Escalation to senior management and regulatory affairs initiated.\n\n"
            )
    else:
        errors.append("Transfer successful but marginal — monitoring recommended")
        section += (
            f"Transfer Results:\n"
            f"  Sending site mean: {rng.uniform(99.5, 100.5):.1f}%\n"
            f"  Receiving site mean: {rng.uniform(98.5, 101.5):.1f}%\n"
            f"  Bias: {rng.uniform(0.5, 1.8):.1f}% (acceptance: ≤2.0%)\n"
            f"  Result: PASS (marginal)\n\n"
        )

    section += (
        f"Conclusion: {'Method transfer FAILS — receiving site not qualified for batch release.' if score <= 2 else 'Method transfer successful. Receiving site qualified for routine testing.'}"
    )

    return section, errors, score


class AnalyticalMethodDataset:
    """Generates synthetic analytical method validation samples."""

    def generate(self, n: int = 200, seed: int = 44) -> list[AnalyticalMethodSample]:
        """Generate n synthetic samples stratified by risk."""
        rng = random.Random(seed)

        n_low = max(1, round(n * 0.25))
        n_medium = max(1, round(n * 0.30))
        n_high = max(1, round(n * 0.30))
        n_critical = n - n_low - n_medium - n_high

        samples: list[AnalyticalMethodSample] = []
        idx = 0

        builders = [
            (n_low, "low", "linearity", _build_method_low),
            (n_medium, "medium", "specificity_accuracy", _build_method_medium),
            (n_high, "high", "intermediate_precision", _build_method_high),
            (n_critical, "critical", "method_transfer", _build_method_critical),
        ]

        for count, stratum, param, builder in builders:
            for _ in range(count):
                section, errors, score = builder(rng, idx)
                samples.append(AnalyticalMethodSample(
                    sample_id=f"AMV-{idx:04d}",
                    method_reference=f"MET-{rng.randint(1000,9999)}",
                    validation_section=section,
                    ground_truth_errors=errors,
                    gold_label_score=score,
                    gold_label_pass=score >= 3,
                    risk_stratum=stratum,
                    validation_parameter=param,
                    evaluation_rubric="glp_rubric",
                ))
                idx += 1

        return samples
