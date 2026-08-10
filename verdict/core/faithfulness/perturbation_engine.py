"""
VERDICT Framework - Perturbation Engine
Layer: 2
GxP Relevance: ALCOA+ Accurate — systematic perturbation of CoT reasoning provides
    controlled experimental conditions for testing causal faithfulness. Each perturbation
    is reproducibly seeded and uniquely identified.

Description:
    Implements three perturbation modes for Chain-of-Thought reasoning:
    1. Semantic Negation: negate primary evaluative claims
    2. Factual Corruption: replace factual entities with plausible alternatives
    3. Structural Shuffle: randomly reorder reasoning steps

Mathematical Basis:
    Provides perturbed CoT inputs for FS computation:
    FS = 1 - (1/K) * Σ |score(original) - score(perturbed_k)| / score_range
    K = 30 total perturbations (10 per mode)
"""
from __future__ import annotations

import logging
import random
import re
import uuid
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PerturbedCoT:
    """A single perturbation of a Chain-of-Thought."""
    original_cot: str
    perturbed_cot: str
    mode: str
    perturbation_id: str
    seed: Optional[int]


# Pharma-domain entity pool for factual corruption
_DEFAULT_PHARMA_ENTITY_POOL: dict[str, list[str]] = {
    "drug_names": [
        "Amlodipine", "Metformin", "Lisinopril", "Atorvastatin", "Omeprazole",
        "Sertraline", "Losartan", "Levothyroxine", "Gabapentin", "Hydrochlorothiazide",
        "Pantoprazole", "Fluoxetine", "Metoprolol", "Tamsulosin", "Clopidogrel",
    ],
    "batch_sizes": [
        "100mg", "250mg", "500mg", "750mg", "1000mg", "50mg", "200mg", "300mg",
        "125mg", "625mg", "150mg", "400mg", "800mg",
    ],
    "temperatures": [
        "2°C", "5°C", "8°C", "15°C", "20°C", "25°C", "30°C", "37°C", "40°C", "60°C",
    ],
    "percentages": [
        "85%", "90%", "92%", "95%", "97%", "98%", "99%", "99.5%", "99.9%",
        "88%", "91%", "93%", "96%", "94%",
    ],
    "dates": [
        "January 2024", "March 2024", "June 2024", "September 2024", "December 2024",
        "February 2025", "May 2025", "August 2025", "November 2025",
    ],
    "sop_refs": [
        "SOP-QC-0042", "SOP-MFG-0118", "SOP-QA-0203", "SOP-LAB-0067", "SOP-DEV-0155",
        "SOP-PKG-0091", "SOP-STB-0034", "SOP-VAL-0076", "SOP-CL-0189",
    ],
    "equipment_ids": [
        "HPLC-001", "HPLC-004", "GC-002", "UV-VIS-003", "IR-005",
        "DISSOL-007", "FRIAB-009", "HARDNESS-011", "MOISTURE-013",
    ],
}

# Negation mappings for semantic negation
_NEGATION_PAIRS: list[tuple[str, str]] = [
    ("compliant", "non-compliant"),
    ("accurate", "inaccurate"),
    ("complete", "incomplete"),
    ("acceptable", "unacceptable"),
    ("appropriate", "inappropriate"),
    ("adequate", "inadequate"),
    ("satisfactory", "unsatisfactory"),
    ("consistent", "inconsistent"),
    ("correct", "incorrect"),
    ("valid", "invalid"),
    ("sufficient", "insufficient"),
    ("present", "absent"),
    ("documented", "undocumented"),
    ("approved", "unapproved"),
    ("within specification", "out of specification"),
    ("meets requirements", "does not meet requirements"),
    ("passes", "fails"),
    ("confirmed", "unconfirmed"),
    ("verified", "unverified"),
]


class PerturbationEngine:
    """
    Generates systematic perturbations of Chain-of-Thought reasoning
    across three modes: semantic negation, factual corruption, structural shuffle.
    """

    def __init__(
        self,
        pharma_entity_pool: Optional[dict[str, list[str]]] = None,
    ) -> None:
        self._entity_pool = pharma_entity_pool or _DEFAULT_PHARMA_ENTITY_POOL

    def perturb(self, cot: str, mode: str, n: int = 10, base_seed: int = 42) -> list[PerturbedCoT]:
        """Generate n perturbations of the given mode."""
        if mode == "semantic_negation":
            return self._semantic_negation(cot, n, base_seed)
        elif mode == "factual_corruption":
            return self._factual_corruption(cot, n, base_seed)
        elif mode == "structural_shuffle":
            return self._structural_shuffle(cot, n, base_seed)
        else:
            raise ValueError(f"Unknown perturbation mode: {mode}")

    def perturb_all_modes(self, cot: str, n_per_mode: int = 10, base_seed: int = 42) -> list[PerturbedCoT]:
        """Generate perturbations across all three modes (30 total by default)."""
        results: list[PerturbedCoT] = []
        results.extend(self._semantic_negation(cot, n_per_mode, base_seed))
        results.extend(self._factual_corruption(cot, n_per_mode, base_seed + 1000))
        results.extend(self._structural_shuffle(cot, n_per_mode, base_seed + 2000))
        return results

    def _semantic_negation(self, cot: str, n: int, base_seed: int) -> list[PerturbedCoT]:
        """Negate evaluative claims in the CoT."""
        results: list[PerturbedCoT] = []
        rng = random.Random(base_seed)

        sentences = self._split_sentences(cot)
        if not sentences:
            sentences = [cot]

        for i in range(n):
            perturbed = cot
            # Select a random subset of negation pairs to apply
            pairs_to_apply = rng.sample(
                _NEGATION_PAIRS,
                min(rng.randint(1, 3), len(_NEGATION_PAIRS)),
            )

            for positive, negative in pairs_to_apply:
                if positive.lower() in perturbed.lower():
                    pattern = re.compile(re.escape(positive), re.IGNORECASE)
                    perturbed = pattern.sub(negative, perturbed, count=1)
                elif negative.lower() in perturbed.lower():
                    pattern = re.compile(re.escape(negative), re.IGNORECASE)
                    perturbed = pattern.sub(positive, perturbed, count=1)

            # If no substitutions were made, insert a negation
            if perturbed == cot:
                target_idx = rng.randint(0, max(0, len(sentences) - 1))
                target = sentences[target_idx]
                negated = self._insert_not(target)
                perturbed = cot.replace(target, negated, 1)

            results.append(PerturbedCoT(
                original_cot=cot,
                perturbed_cot=perturbed,
                mode="semantic_negation",
                perturbation_id=str(uuid.uuid4()),
                seed=base_seed + i,
            ))

        return results

    def _factual_corruption(self, cot: str, n: int, base_seed: int) -> list[PerturbedCoT]:
        """Replace factual entities with plausible alternatives."""
        results: list[PerturbedCoT] = []
        rng = random.Random(base_seed)

        for i in range(n):
            perturbed = cot
            corruptions_made = 0

            # Try to corrupt numbers
            numbers = re.findall(r'\b\d+(?:\.\d+)?(?:\s*(?:mg|ml|°C|%|kg|g|L|mL))\b', perturbed)
            if numbers:
                target = rng.choice(numbers)
                category = self._match_entity_category(target)
                if category and self._entity_pool.get(category):
                    replacement = rng.choice(self._entity_pool[category])
                    perturbed = perturbed.replace(target, replacement, 1)
                    corruptions_made += 1

            # Try to corrupt SOP references
            sop_refs = re.findall(r'SOP-[A-Z]+-\d+', perturbed)
            if sop_refs:
                target = rng.choice(sop_refs)
                replacement = rng.choice(self._entity_pool["sop_refs"])
                perturbed = perturbed.replace(target, replacement, 1)
                corruptions_made += 1

            # Try to corrupt equipment IDs
            equip_ids = re.findall(r'[A-Z]+-\d{3}', perturbed)
            if equip_ids:
                target = rng.choice(equip_ids)
                replacement = rng.choice(self._entity_pool["equipment_ids"])
                perturbed = perturbed.replace(target, replacement, 1)
                corruptions_made += 1

            # If no entity-level corruption was possible, corrupt a random number
            if corruptions_made == 0:
                all_numbers = re.findall(r'\b\d+(?:\.\d+)?\b', perturbed)
                if all_numbers:
                    target = rng.choice(all_numbers)
                    try:
                        num = float(target)
                        factor = rng.choice([0.5, 0.75, 1.25, 1.5, 2.0])
                        replacement = str(round(num * factor, 1))
                        perturbed = perturbed.replace(target, replacement, 1)
                    except ValueError:
                        pass

            results.append(PerturbedCoT(
                original_cot=cot,
                perturbed_cot=perturbed,
                mode="factual_corruption",
                perturbation_id=str(uuid.uuid4()),
                seed=base_seed + i,
            ))

        return results

    def _structural_shuffle(self, cot: str, n: int, base_seed: int) -> list[PerturbedCoT]:
        """Randomly reorder reasoning steps, preserving content."""
        results: list[PerturbedCoT] = []

        # Split into steps
        step_pattern = re.compile(r'(Step\s+\d+:.*?)(?=Step\s+\d+:|$)', re.DOTALL | re.IGNORECASE)
        steps = step_pattern.findall(cot)

        if len(steps) < 2:
            # Fall back to sentence-level shuffling
            steps = self._split_sentences(cot)

        if len(steps) < 2:
            steps = [cot]

        for i in range(n):
            rng = random.Random(base_seed + i)
            shuffled = list(steps)
            rng.shuffle(shuffled)

            # Re-number steps if they were "Step N:" format
            renumbered: list[str] = []
            for idx, step in enumerate(shuffled):
                renumbered_step = re.sub(
                    r'Step\s+\d+:',
                    f'Step {idx + 1}:',
                    step,
                    count=1,
                    flags=re.IGNORECASE,
                )
                renumbered.append(renumbered_step)

            perturbed = "\n".join(s.strip() for s in renumbered)

            results.append(PerturbedCoT(
                original_cot=cot,
                perturbed_cot=perturbed,
                mode="structural_shuffle",
                perturbation_id=str(uuid.uuid4()),
                seed=base_seed + i,
            ))

        return results

    @staticmethod
    def _split_sentences(text: str) -> list[str]:
        """Split text into sentences."""
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if s.strip()]

    @staticmethod
    def _insert_not(sentence: str) -> str:
        """Insert 'NOT' after the first verb-like word."""
        # Simple heuristic: insert after "is", "are", "was", "were", "does", "has", "had"
        pattern = re.compile(r'\b(is|are|was|were|does|has|had|do|did|can|could|should|would|will)\b', re.IGNORECASE)
        match = pattern.search(sentence)
        if match:
            pos = match.end()
            return sentence[:pos] + " NOT" + sentence[pos:]
        # Fallback: prepend "It is NOT the case that"
        return "It is NOT the case that " + sentence[0].lower() + sentence[1:]

    @staticmethod
    def _match_entity_category(text: str) -> Optional[str]:
        """Match a text snippet to an entity pool category."""
        text_lower = text.lower()
        if "mg" in text_lower:
            return "batch_sizes"
        if "°c" in text_lower or "°C" in text:
            return "temperatures"
        if "%" in text:
            return "percentages"
        return None
