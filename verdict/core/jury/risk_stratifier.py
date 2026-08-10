"""
VERDICT Framework - Risk Stratifier
Layer: 3
GxP Relevance: ALCOA+ Accurate, Complete — deterministic risk stratification ensures
    every evaluation input is assigned a reproducible risk level, enabling risk-aware
    jury weighting for patient safety-critical decisions.

Description:
    Assigns a risk stratum (LOW/MEDIUM/HIGH/CRITICAL) to evaluation inputs using
    keyword matching against a pharma-domain risk vocabulary. Low-confidence assignments
    are bumped one stratum up as a safety measure.

Mathematical Basis:
    Deterministic function: R(x) → {LOW, MEDIUM, HIGH, CRITICAL}
    Confidence-based elevation: if confidence(R(x)) < 0.6, then R'(x) = R(x) + 1
"""
from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from enum import Enum
from typing import Optional

from verdict.providers.provider_base import utc_timestamp

logger = logging.getLogger(__name__)


class RiskStratum(Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


_STRATUM_ORDER = [RiskStratum.LOW, RiskStratum.MEDIUM, RiskStratum.HIGH, RiskStratum.CRITICAL]


@dataclass(frozen=True)
class StratumDefinition:
    """Definition of a risk stratum with pharma-domain context."""
    name: RiskStratum
    description: str
    pharma_examples: list[str]
    patient_impact: str
    regulatory_trigger: bool


@dataclass(frozen=True)
class StratumAssignment:
    """Result of risk stratification for a single input."""
    stratum: RiskStratum
    confidence: float
    keywords_matched: list[str]
    bumped_up: bool
    rationale: str


STRATUM_DEFINITIONS: dict[RiskStratum, StratumDefinition] = {
    RiskStratum.LOW: StratumDefinition(
        name=RiskStratum.LOW,
        description="Clerical errors, non-critical field checks",
        pharma_examples=["label formatting", "document typo", "filing error", "training record"],
        patient_impact="none",
        regulatory_trigger=False,
    ),
    RiskStratum.MEDIUM: StratumDefinition(
        name=RiskStratum.MEDIUM,
        description="Protocol adherence, data completeness",
        pharma_examples=["SOP deviation", "data entry error", "missing signature", "incomplete form"],
        patient_impact="indirect",
        regulatory_trigger=False,
    ),
    RiskStratum.HIGH: StratumDefinition(
        name=RiskStratum.HIGH,
        description="Safety signal evaluation, batch quality decision",
        pharma_examples=["OOS result", "batch rejection", "stability failure", "unexpected impurity"],
        patient_impact="direct",
        regulatory_trigger=False,
    ),
    RiskStratum.CRITICAL: StratumDefinition(
        name=RiskStratum.CRITICAL,
        description="Patient safety, regulatory submission, batch release",
        pharma_examples=["fatal AE", "product recall", "regulatory submission", "batch release"],
        patient_impact="life-threatening",
        regulatory_trigger=True,
    ),
}


# Pharma-domain keyword vocabularies for each stratum
_RISK_KEYWORDS: dict[RiskStratum, set[str]] = {
    RiskStratum.CRITICAL: {
        "fatal", "death", "life-threatening", "life threatening", "recall", "product recall",
        "regulatory submission", "batch release", "patient safety", "serious adverse event",
        "sae", "suspected unexpected serious adverse reaction", "susar", "class i recall",
        "field alert", "market withdrawal", "consent decree", "warning letter",
        "483 observation", "import alert", "clinical hold", "urgent safety measure",
        "expedited reporting", "15-day report", "fatal outcome", "anaphylaxis",
        "cardiac arrest", "renal failure", "hepatotoxicity", "stevens-johnson",
    },
    RiskStratum.HIGH: {
        "out of specification", "oos", "out of trend", "oot", "batch failure",
        "stability failure", "impurity", "contamination", "cross-contamination",
        "sterility failure", "endotoxin", "particulate matter", "potency failure",
        "dissolution failure", "content uniformity", "adverse event", "adverse reaction",
        "safety signal", "unexpected adverse", "serious", "hospitalization",
        "disability", "congenital anomaly", "medically important",
        "deviation major", "critical deviation", "batch rejection",
        "environmental excursion", "temperature excursion", "media fill failure",
    },
    RiskStratum.MEDIUM: {
        "deviation", "minor deviation", "sop deviation", "protocol deviation",
        "missing data", "incomplete", "data integrity", "audit finding",
        "capa", "corrective action", "preventive action", "change control",
        "qualification", "calibration", "validation", "verification",
        "training", "retraining", "documentation error", "signature missing",
        "date discrepancy", "procedure not followed", "non-conformance",
        "variance", "amendment", "protocol amendment",
    },
    RiskStratum.LOW: {
        "typo", "formatting", "label", "clerical", "administrative",
        "filing", "archival", "routine", "scheduled", "periodic review",
        "document control", "version control", "template", "header",
        "footer", "pagination", "font", "margin", "spelling",
    },
}

_CONFIDENCE_BUMP_THRESHOLD = 0.6


class RiskStratifier:
    """
    Assigns a risk stratum to an evaluation input based on:
    1. Keyword matching against pharma-domain risk vocabulary
    2. Rubric metadata (if available)
    3. Confidence score — low confidence inputs are bumped one stratum up

    The stratifier is deterministic (same input → same stratum always).
    """

    def stratify(
        self,
        prompt: str,
        rubric_metadata: Optional[dict] = None,
    ) -> StratumAssignment:
        """Assign a risk stratum to the given prompt."""
        prompt_lower = prompt.lower()

        # Count keyword matches per stratum
        matches_per_stratum: dict[RiskStratum, list[str]] = {
            stratum: [] for stratum in RiskStratum
        }

        for stratum in _STRATUM_ORDER:
            for keyword in _RISK_KEYWORDS[stratum]:
                if keyword in prompt_lower:
                    matches_per_stratum[stratum].append(keyword)

        # Check rubric metadata for explicit stratum
        if rubric_metadata and "risk_stratum" in rubric_metadata:
            explicit_stratum_str = rubric_metadata["risk_stratum"].lower()
            for stratum in RiskStratum:
                if stratum.value == explicit_stratum_str:
                    return StratumAssignment(
                        stratum=stratum,
                        confidence=1.0,
                        keywords_matched=[],
                        bumped_up=False,
                        rationale=f"Explicit stratum from rubric metadata: {explicit_stratum_str}",
                    )

        # Determine stratum by highest-severity match (CRITICAL > HIGH > MEDIUM > LOW)
        assigned_stratum = RiskStratum.LOW
        all_matched: list[str] = []

        for stratum in reversed(_STRATUM_ORDER):
            if matches_per_stratum[stratum]:
                assigned_stratum = stratum
                all_matched = matches_per_stratum[stratum]
                break

        # Compute confidence based on number and specificity of matches
        total_matches = sum(len(v) for v in matches_per_stratum.values())
        primary_matches = len(matches_per_stratum[assigned_stratum])

        if total_matches == 0:
            confidence = 0.3  # No keywords matched — low confidence default
        elif primary_matches >= 3:
            confidence = 0.95
        elif primary_matches == 2:
            confidence = 0.80
        elif primary_matches == 1:
            confidence = 0.60
        else:
            confidence = 0.40

        # Bump up if confidence is below threshold
        bumped_up = False
        if confidence < _CONFIDENCE_BUMP_THRESHOLD:
            idx = _STRATUM_ORDER.index(assigned_stratum)
            if idx < len(_STRATUM_ORDER) - 1:
                assigned_stratum = _STRATUM_ORDER[idx + 1]
                bumped_up = True

        rationale = (
            f"Matched {len(all_matched)} keywords for {assigned_stratum.value} stratum. "
            f"Confidence: {confidence:.2f}."
        )
        if bumped_up:
            rationale += " Bumped up due to low confidence (<0.6)."

        return StratumAssignment(
            stratum=assigned_stratum,
            confidence=confidence,
            keywords_matched=all_matched,
            bumped_up=bumped_up,
            rationale=rationale,
        )
