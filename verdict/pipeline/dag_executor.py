"""
VERDICT Framework - DAG Executor
Layer: Pipeline
GxP Relevance: ALCOA+ Accurate, Complete — each evaluation node is independently
    auditable with binary (Yes/No) outputs, eliminating coarseness errors and enabling
    granular traceability of evaluation decisions.

Description:
    Executes a Directed Acyclic Graph of evaluation questions against a document.
    Each node is a binary decision point prompted independently to the judge model.
    Respects parent dependencies and topologically sorts the graph.

Mathematical Basis:
    Final Score = Σᵢ wᵢ * bᵢ where bᵢ ∈ {0, 1} and wᵢ is the node weight.
    Required nodes: if bᵢ = 0 and required_i = True, entire evaluation fails.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Optional

from verdict.pipeline.audit_trail import AuditTrail
from verdict.providers.provider_base import ProviderBase, utc_timestamp, generate_session_id

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DAGNode:
    """A single evaluation node in the DAG."""
    node_id: str
    question: str
    parent_ids: list[str]
    weight: float
    required: bool


@dataclass(frozen=True)
class NodeResult:
    """Result of evaluating a single DAG node."""
    node_id: str
    question: str
    answer: bool
    confidence: float
    reasoning: str
    parent_results_met: bool


@dataclass
class DAGResult:
    """Complete result of executing a DAG evaluation."""
    dag_id: str
    node_results: dict[str, NodeResult]
    final_score: float
    all_required_passed: bool
    execution_order: list[str]
    timestamp_utc: str


class DAGExecutor:
    """
    Executes a DAG evaluation by prompting the judge model once per node.

    Benefits:
    - Forces binary outputs (Yes/No) → eliminates coarseness errors
    - Each node is independently auditable
    - Failed nodes can be traced to specific evaluative questions
    """

    def __init__(self, audit_trail: AuditTrail) -> None:
        self._audit_trail = audit_trail

    def execute(
        self,
        dag: list[DAGNode],
        document: str,
        provider: ProviderBase,
    ) -> DAGResult:
        """Execute the full DAG evaluation."""
        dag_id = generate_session_id()
        execution_order = self._topological_sort(dag)
        node_map = {node.node_id: node for node in dag}
        node_results: dict[str, NodeResult] = {}
        all_required_passed = True

        for node_id in execution_order:
            node = node_map[node_id]

            # Check parent dependencies
            parent_results_met = True
            for parent_id in node.parent_ids:
                parent_result = node_results.get(parent_id)
                if parent_result is None:
                    parent_results_met = False
                    break
                parent_node = node_map[parent_id]
                if parent_node.required and not parent_result.answer:
                    parent_results_met = False
                    break

            if not parent_results_met:
                # Skip this node — parent required check failed
                result = NodeResult(
                    node_id=node_id,
                    question=node.question,
                    answer=False,
                    confidence=0.0,
                    reasoning="Skipped: parent required node failed",
                    parent_results_met=False,
                )
                node_results[node_id] = result
                if node.required:
                    all_required_passed = False
                continue

            # Prompt the model for this node
            prompt = (
                f"Evaluate the following document against this specific criterion.\n\n"
                f"Criterion: {node.question}\n\n"
                f"Document:\n{document}\n\n"
                f"Answer with ONLY 'Yes' or 'No', followed by a brief one-sentence explanation.\n"
                f"Format: [Yes/No]: [explanation]"
            )

            try:
                inference_result = provider.infer(
                    prompt=prompt,
                    system_prompt="You are a GxP compliance evaluator. Answer precisely.",
                    temperature=0.0,
                )

                answer, confidence, reasoning = self._parse_binary_response(
                    inference_result.output_text
                )

            except (ConnectionError, TimeoutError, OSError, ValueError, RuntimeError) as exc:
                logger.error(
                    "DAG node %s evaluation failed: %s",
                    node_id,
                    str(exc),
                )
                answer = False
                confidence = 0.0
                reasoning = f"Evaluation failed: {type(exc).__name__}"

            result = NodeResult(
                node_id=node_id,
                question=node.question,
                answer=answer,
                confidence=confidence,
                reasoning=reasoning,
                parent_results_met=parent_results_met,
            )
            node_results[node_id] = result

            if node.required and not answer:
                all_required_passed = False

        # Compute final score
        final_score = sum(
            node_map[nid].weight * (1.0 if nr.answer else 0.0)
            for nid, nr in node_results.items()
        )

        timestamp = utc_timestamp()

        dag_result = DAGResult(
            dag_id=dag_id,
            node_results=node_results,
            final_score=final_score,
            all_required_passed=all_required_passed,
            execution_order=execution_order,
            timestamp_utc=timestamp,
        )

        # Audit trail
        self._audit_trail.log(
            "dag_evaluation_completed",
            {
                "dag_id": dag_id,
                "n_nodes": len(dag),
                "final_score": round(final_score, 4),
                "all_required_passed": all_required_passed,
                "node_answers": {nid: nr.answer for nid, nr in node_results.items()},
            },
        )

        return dag_result

    @staticmethod
    def _topological_sort(dag: list[DAGNode]) -> list[str]:
        """Topological sort of DAG nodes respecting parent dependencies."""
        node_map = {node.node_id: node for node in dag}
        in_degree: dict[str, int] = {node.node_id: len(node.parent_ids) for node in dag}
        children: dict[str, list[str]] = {node.node_id: [] for node in dag}

        for node in dag:
            for parent_id in node.parent_ids:
                if parent_id in children:
                    children[parent_id].append(node.node_id)

        queue = [nid for nid, deg in in_degree.items() if deg == 0]
        order: list[str] = []

        while queue:
            queue.sort()  # deterministic ordering
            current = queue.pop(0)
            order.append(current)

            for child_id in children.get(current, []):
                in_degree[child_id] -= 1
                if in_degree[child_id] == 0:
                    queue.append(child_id)

        if len(order) != len(dag):
            raise ValueError("DAG contains a cycle — cannot topologically sort")

        return order

    @staticmethod
    def _parse_binary_response(text: str) -> tuple[bool, float, str]:
        """Parse a Yes/No response from the model."""
        text_lower = text.strip().lower()

        if text_lower.startswith("yes"):
            answer = True
            confidence = 0.9
        elif text_lower.startswith("no"):
            answer = False
            confidence = 0.9
        else:
            # Try to find yes/no anywhere
            yes_match = re.search(r'\byes\b', text_lower)
            no_match = re.search(r'\bno\b', text_lower)
            if yes_match and not no_match:
                answer = True
                confidence = 0.7
            elif no_match and not yes_match:
                answer = False
                confidence = 0.7
            else:
                answer = False
                confidence = 0.3

        # Extract reasoning after the yes/no
        reasoning = text.strip()
        colon_idx = text.find(":")
        if colon_idx > 0 and colon_idx < 10:
            reasoning = text[colon_idx + 1:].strip()

        return answer, confidence, reasoning
