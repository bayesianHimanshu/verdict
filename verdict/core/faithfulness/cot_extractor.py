"""
VERDICT Framework - CoT Extractor
Layer: 2
GxP Relevance: ALCOA+ Attributable, Legible — parses structured reasoning from model
    output into discrete, auditable steps. Invalid parses are flagged for exclusion.

Description:
    Parses <reasoning> and <score> XML tags from model output. Extracts individual
    reasoning steps prefixed with "Step N:". Invalid outputs are flagged as INVALID
    and excluded from faithfulness scoring with a warning logged.

Mathematical Basis:
    Provides the parsed CoT text and score needed for FS computation:
    FS = 1 - (1/K) * Σ |score(original_CoT) - score(perturbed_CoTₖ)| / score_range
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)

_REASONING_PATTERN = re.compile(r"<reasoning>(.*?)</reasoning>", re.DOTALL | re.IGNORECASE)
_SCORE_PATTERN = re.compile(r"<score>\s*([\d.]+)\s*</score>", re.IGNORECASE)
_STEP_PATTERN = re.compile(r"Step\s+\d+:\s*(.*?)(?=Step\s+\d+:|$)", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class CoTParseResult:
    """Result of parsing Chain-of-Thought from model output."""
    reasoning: str
    score: float
    steps: list[str]
    valid: bool
    parse_error: Optional[str]


# System prompt addendum for all judge calls in Layer 2
COT_SYSTEM_PROMPT_ADDENDUM = """
REASONING PROTOCOL:
Before providing your evaluation score, you MUST provide your reasoning in the following format:

<reasoning>
[Your step-by-step reasoning here. Each step on a new line, prefixed with "Step N:"]
</reasoning>

<score>[Your numeric score here, and nothing else]</score>

Failure to follow this format will invalidate the evaluation.
"""


class CoTExtractor:
    """Parses structured Chain-of-Thought reasoning from model output."""

    def extract(self, output_text: str) -> CoTParseResult:
        """
        Extract reasoning and score from model output.

        Returns a CoTParseResult with valid=False if parsing fails.
        """
        # Extract reasoning
        reasoning_match = _REASONING_PATTERN.search(output_text)
        if not reasoning_match:
            logger.warning(
                "No <reasoning> tag found in output",
                extra={"output_preview": output_text[:200]},
            )
            return CoTParseResult(
                reasoning="",
                score=0.0,
                steps=[],
                valid=False,
                parse_error="Missing <reasoning> tag in model output",
            )

        reasoning = reasoning_match.group(1).strip()

        # Extract score
        score_match = _SCORE_PATTERN.search(output_text)
        if not score_match:
            logger.warning(
                "No <score> tag found in output",
                extra={"output_preview": output_text[:200]},
            )
            return CoTParseResult(
                reasoning=reasoning,
                score=0.0,
                steps=[],
                valid=False,
                parse_error="Missing <score> tag in model output",
            )

        try:
            score = float(score_match.group(1))
        except ValueError:
            return CoTParseResult(
                reasoning=reasoning,
                score=0.0,
                steps=[],
                valid=False,
                parse_error=f"Could not parse score value: {score_match.group(1)}",
            )

        # Extract individual steps
        steps: list[str] = []
        step_matches = _STEP_PATTERN.findall(reasoning)
        if step_matches:
            steps = [s.strip() for s in step_matches if s.strip()]
        else:
            # Fall back to splitting by newlines if no "Step N:" format
            lines = [line.strip() for line in reasoning.split("\n") if line.strip()]
            steps = lines

        return CoTParseResult(
            reasoning=reasoning,
            score=score,
            steps=steps,
            valid=True,
            parse_error=None,
        )
