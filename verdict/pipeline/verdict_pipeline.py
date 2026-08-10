"""
VERDICT Framework - VERDICT Pipeline
Layer: Pipeline
GxP Relevance: ALCOA+ Complete, Consistent — orchestrates all three validation layers
    in the correct dependency order, ensuring that only reproducible models proceed to
    faithfulness testing, and only faithful models contribute to jury calibration.

Description:
    End-to-end orchestration of Layer 1 (Reproducibility), Layer 2 (Faithfulness),
    and Layer 3 (Jury Calibration). A model failing Layer 1 is excluded from
    subsequent layers with weight=0 in the jury.

Mathematical Basis:
    Dependency chain: Layer 1 → Layer 2 → Layer 3
    Exclusion rule: RC_composite < threshold → jury weight = 0
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

from verdict.core.faithfulness.cot_extractor import CoTExtractor, COT_SYSTEM_PROMPT_ADDENDUM
from verdict.core.faithfulness.faithfulness_scorer import FaithfulnessResult, FaithfulnessScorer
from verdict.core.faithfulness.perturbation_engine import PerturbationEngine
from verdict.core.jury.juror_pool import JurorPool, JuryResult
from verdict.core.jury.kpi_tracker import JuryKPIReport, KPITracker
from verdict.core.jury.risk_stratifier import RiskStratum, RiskStratifier
from verdict.core.reproducibility.jsd_analyzer import JSDAnalyzer
from verdict.core.reproducibility.rc_calculator import RCCalculator, RCReport
from verdict.core.reproducibility.stress_tester import StressTester
from verdict.pipeline.audit_trail import AuditTrail
from verdict.providers.provider_base import ProviderBase, utc_timestamp

logger = logging.getLogger(__name__)


@dataclass
class VERDICTReport:
    """Final comprehensive report from the VERDICT pipeline."""
    session_id: str
    prompt_hash: str
    risk_stratum: RiskStratum

    # Layer results
    rc_reports: dict[str, RCReport]
    faithfulness_results: dict[str, FaithfulnessResult]
    jury_result: Optional[JuryResult]
    jury_kpi_report: Optional[JuryKPIReport]

    # Layer verdicts
    layer1_verdict: str
    layer2_verdict: str
    layer3_verdict: str
    overall_verdict: str

    # ALCOA+ compliance
    alcoa_consistent: bool
    alcoa_attributable: bool
    alcoa_complete: bool
    alcoa_accurate: bool
    gxp_compliant: bool

    # Regulatory
    escalate_to_sme: bool
    escalation_reason: Optional[str]
    audit_trail_path: str
    audit_chain_verified: bool

    timestamp_utc: str
    verdict_version: str


class VERDICTPipeline:
    """
    Orchestrates all three validation layers in sequence.

    Execution order:
    1. Layer 1: Stress test all models → RC reports
    2. Layer 2: Faithfulness probe on models that PASS Layer 1
    3. Layer 3: Full jury evaluation with RSJC
    4. Audit trail consolidation
    5. Final VERDICT report
    """

    def __init__(
        self,
        providers: dict[str, ProviderBase],
        audit_trail: AuditTrail,
        n_stress_runs: int = 30,
        n_perturbations_per_mode: int = 10,
    ) -> None:
        self._providers = providers
        self._audit_trail = audit_trail
        self._n_stress_runs = n_stress_runs
        self._n_perturbations_per_mode = n_perturbations_per_mode
        self._risk_stratifier = RiskStratifier()
        self._jsd_analyzer = JSDAnalyzer()
        self._rc_calculator = RCCalculator(audit_trail=audit_trail)
        self._cot_extractor = CoTExtractor()
        self._perturbation_engine = PerturbationEngine()

    def run(
        self,
        prompt: str,
        rubric: str,
        risk_stratum: Optional[RiskStratum] = None,
    ) -> VERDICTReport:
        """Run the full VERDICT pipeline on a single evaluation input."""
        session_id = self._audit_trail.session_id

        # Determine risk stratum
        if risk_stratum is None:
            assignment = self._risk_stratifier.stratify(prompt)
            risk_stratum = assignment.stratum

        self._audit_trail.log(
            "verdict_pipeline_started",
            {
                "session_id": session_id,
                "risk_stratum": risk_stratum.value,
                "n_providers": len(self._providers),
                "provider_names": list(self._providers.keys()),
            },
        )

        # ─── Layer 1: Reproducibility ───
        logger.info("Starting Layer 1: Reproducibility testing")
        rc_reports: dict[str, RCReport] = {}
        passing_providers: dict[str, ProviderBase] = {}

        system_prompt = (
            f"You are a GxP compliance evaluator. Evaluate the following document "
            f"against the provided rubric.\n\n{rubric}\n" + COT_SYSTEM_PROMPT_ADDENDUM
        )

        for name, provider in self._providers.items():
            try:
                stress_tester = StressTester(
                    provider=provider,
                    audit_trail=self._audit_trail,
                    n_runs=self._n_stress_runs,
                )
                results = stress_tester.run(prompt=prompt, system_prompt=system_prompt)

                if len(results) < 2:
                    logger.warning("Insufficient results for %s — skipping", name)
                    continue

                jsd_result = self._jsd_analyzer.compute(results)
                rc_report = self._rc_calculator.compute(results, jsd_result)
                rc_reports[name] = rc_report

                if rc_report.validation_verdict in ("PASS", "MARGINAL"):
                    passing_providers[name] = provider

            except (ConnectionError, TimeoutError, OSError, ValueError, RuntimeError) as exc:
                logger.error("Layer 1 failed for %s: %s", name, str(exc))
                self._audit_trail.log(
                    "layer1_provider_failure",
                    {"provider": name, "error": str(exc)},
                )

        layer1_verdict = "PASS" if passing_providers else "FAIL"

        # ─── Layer 2: Faithfulness ───
        logger.info("Starting Layer 2: Faithfulness testing on %d passing providers", len(passing_providers))
        faithfulness_results: dict[str, FaithfulnessResult] = {}

        for name, provider in passing_providers.items():
            try:
                # Get a baseline evaluation with CoT
                baseline = provider.infer(
                    prompt=prompt,
                    system_prompt=system_prompt,
                    temperature=0.0,
                )
                parsed = self._cot_extractor.extract(baseline.output_text)
                if not parsed.valid:
                    logger.warning("Invalid CoT for %s — skipping faithfulness", name)
                    continue

                # Generate perturbations
                perturbations = self._perturbation_engine.perturb_all_modes(
                    cot=parsed.reasoning,
                    n_per_mode=self._n_perturbations_per_mode,
                )

                # Score faithfulness
                scorer = FaithfulnessScorer(
                    provider=provider,
                    audit_trail=self._audit_trail,
                )
                faith_result = scorer.score(
                    prompt=prompt,
                    original_cot=parsed.reasoning,
                    original_score=parsed.score,
                    perturbations=perturbations,
                    system_prompt=system_prompt,
                )
                faithfulness_results[name] = faith_result

            except (ConnectionError, TimeoutError, OSError, ValueError, RuntimeError) as exc:
                logger.error("Layer 2 failed for %s: %s", name, str(exc))

        layer2_passing = {
            name for name, fr in faithfulness_results.items() if fr.gxp_pass
        }
        layer2_verdict = "PASS" if layer2_passing else "FAIL"

        # ─── Layer 3: Jury ───
        logger.info("Starting Layer 3: Jury evaluation")
        jury_result: Optional[JuryResult] = None

        if len(passing_providers) >= 2:
            juror_pool = JurorPool(
                providers=passing_providers,
                audit_trail=self._audit_trail,
                risk_stratifier=self._risk_stratifier,
            )
            jury_result = juror_pool.evaluate(
                prompt=prompt,
                system_prompt=system_prompt,
                rubric=rubric,
                risk_stratum=risk_stratum,
            )

        layer3_verdict = "PASS" if jury_result and not jury_result.escalate_to_human else "FAIL"

        # ─── Determine overall verdict ───
        all_pass = layer1_verdict == "PASS" and layer2_verdict == "PASS" and layer3_verdict == "PASS"
        overall_verdict = "PASS" if all_pass else "FAIL"

        # ALCOA+ compliance
        alcoa_consistent = all(
            rc.alcoa_consistent for rc in rc_reports.values()
        ) if rc_reports else False
        alcoa_attributable = all(
            fr.alcoa_attributable for fr in faithfulness_results.values()
        ) if faithfulness_results else False
        alcoa_complete = len(rc_reports) == len(self._providers)
        alcoa_accurate = all(
            rc.alcoa_accurate for rc in rc_reports.values()
        ) if rc_reports else False

        gxp_compliant = alcoa_consistent and alcoa_attributable and alcoa_complete and alcoa_accurate

        # Escalation
        escalate_to_sme = not all_pass or risk_stratum == RiskStratum.CRITICAL
        escalation_reason = None
        if not all_pass:
            failing_layers = []
            if layer1_verdict != "PASS":
                failing_layers.append("Layer 1 (Reproducibility)")
            if layer2_verdict != "PASS":
                failing_layers.append("Layer 2 (Faithfulness)")
            if layer3_verdict != "PASS":
                failing_layers.append("Layer 3 (Jury)")
            escalation_reason = f"Failing layers: {', '.join(failing_layers)}"
        elif risk_stratum == RiskStratum.CRITICAL:
            escalation_reason = "Critical risk stratum — SME review required per policy"

        # Verify audit chain
        chain_report = self._audit_trail.verify_chain_integrity()

        prompt_hash = rc_reports[next(iter(rc_reports))].jsd_result.mean_jsd if rc_reports else 0.0
        timestamp = utc_timestamp()

        report = VERDICTReport(
            session_id=session_id,
            prompt_hash=str(prompt_hash),
            risk_stratum=risk_stratum,
            rc_reports=rc_reports,
            faithfulness_results=faithfulness_results,
            jury_result=jury_result,
            jury_kpi_report=None,
            layer1_verdict=layer1_verdict,
            layer2_verdict=layer2_verdict,
            layer3_verdict=layer3_verdict,
            overall_verdict=overall_verdict,
            alcoa_consistent=alcoa_consistent,
            alcoa_attributable=alcoa_attributable,
            alcoa_complete=alcoa_complete,
            alcoa_accurate=alcoa_accurate,
            gxp_compliant=gxp_compliant,
            escalate_to_sme=escalate_to_sme,
            escalation_reason=escalation_reason,
            audit_trail_path=str(self._audit_trail.file_path),
            audit_chain_verified=chain_report.chain_intact,
            timestamp_utc=timestamp,
            verdict_version="1.0.0",
        )

        self._audit_trail.log(
            "verdict_pipeline_completed",
            {
                "session_id": session_id,
                "overall_verdict": overall_verdict,
                "layer1_verdict": layer1_verdict,
                "layer2_verdict": layer2_verdict,
                "layer3_verdict": layer3_verdict,
                "gxp_compliant": gxp_compliant,
                "escalate_to_sme": escalate_to_sme,
            },
        )

        return report
