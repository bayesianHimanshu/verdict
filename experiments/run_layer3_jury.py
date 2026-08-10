"""
VERDICT Framework - Layer 3 Experiment Runner
Runs jury calibration and evaluation with RSJC weighted voting.

Usage:
    python experiments/run_layer3_jury.py
    python experiments/run_layer3_jury.py --models gpt54 claude_sonnet45
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

sys.path.insert(0, str(Path(__file__).parent.parent))

from verdict.core.jury.calibration_engine import CalibrationEngine, CalibrationSample
from verdict.core.jury.juror_pool import JurorPool
from verdict.core.jury.kpi_tracker import KPITracker
from verdict.core.jury.risk_stratifier import RiskStratum, RiskStratifier
from verdict.core.jury.weighted_voter import WeightedVoter
from verdict.pipeline.audit_trail import AuditTrail
from verdict.pipeline.dag_executor import DAGExecutor
from verdict.pipeline.drift_monitor import DriftMonitor
from verdict.providers.bedrock_client import BedrockClient
from verdict.providers.hf_client import HFInferenceClient, OpenRouterGemmaClient
from verdict.providers.openai_client import OpenAIClient
from verdict.pharma.datasets.adverse_event import AdverseEventDataset
from verdict.pharma.datasets.analytical_method import AnalyticalMethodDataset
from verdict.pharma.datasets.sop_adherence import SOPAdherenceDataset
from verdict.pharma.rubrics.gmp_rubric import GMPRubric
from verdict.pharma.rubrics.gcp_rubric import GCPRubric
from verdict.pharma.rubrics.glp_rubric import GLPRubric

load_dotenv()

logging.basicConfig(
    level=os.environ.get("VERDICT_LOG_LEVEL", "INFO"),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

RESULTS_DIR = Path(os.environ.get("VERDICT_RESULTS_DIR", "./results"))
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CALIBRATION_SAMPLES = 100
HOLDOUT_SAMPLES = 50


def build_providers(session_id: str) -> dict[str, object]:
    """Initialize all available providers."""
    providers: dict[str, object] = {}
    builder_map = {
        "gpt54": lambda: OpenAIClient(session_id=session_id),
        "claude_sonnet45": lambda: BedrockClient(session_id=session_id),
        "gemma4_27b": lambda: OpenRouterGemmaClient(session_id=session_id),
        "smollm3_3b": lambda: HFInferenceClient(session_id=session_id),
    }

    for name, builder in builder_map.items():
        try:
            providers[name] = builder()
        except (ValueError, ImportError) as exc:
            logger.warning("Skipping %s: %s", name, exc)

    return providers


ALL_MODEL_NAMES = ["gpt54", "claude_sonnet45", "gemma4_27b", "smollm3_3b"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="VERDICT Layer 3: Risk-Stratified Jury Calibration")
    parser.add_argument(
        "--models",
        nargs="+",
        choices=ALL_MODEL_NAMES,
        default=None,
        help=f"Run only these models. Choices: {ALL_MODEL_NAMES}. Default: all available.",
    )
    return parser.parse_args()


def extract_score_from_output(text: str) -> float:
    """Extract numeric score from model output."""
    match = re.search(r"<score>\s*([\d.]+)\s*</score>", text, re.IGNORECASE)
    if match:
        return float(match.group(1))
    return 0.0


def main() -> None:
    args = parse_args()
    console = Console()
    console.print("[bold]VERDICT Layer 3: Risk-Stratified Jury Calibration[/bold]\n")

    audit_trail = AuditTrail()
    session_id = audit_trail.session_id

    providers = build_providers(session_id)

    # Filter to requested models
    if args.models:
        providers = {k: v for k, v in providers.items() if k in args.models}

    if len(providers) < 2:
        console.print("[red]Need at least 2 providers for jury evaluation[/red]")
        return

    console.print(f"Providers loaded: {list(providers.keys())}")

    system_prompt = (
        "You are a GxP compliance evaluator.\n\n"
        "REASONING PROTOCOL:\n"
        "Before providing your evaluation score, you MUST provide your reasoning:\n\n"
        "<reasoning>\n[Your step-by-step reasoning]\n</reasoning>\n\n"
        "<score>[Your numeric score 1-5]</score>\n\n"
        "Scoring: 1=Major non-compliance, 5=Full compliance"
    )

    # Load datasets for calibration
    sop_data = SOPAdherenceDataset().generate(n=200)
    ae_data = AdverseEventDataset().generate(n=200)
    amv_data = AnalyticalMethodDataset().generate(n=200)

    # Combine and split into calibration and holdout
    all_samples = []
    for s in sop_data[:CALIBRATION_SAMPLES]:
        all_samples.append({
            "sample_id": s.sample_id,
            "text": s.technician_record,
            "gold_score": s.gold_label_score,
            "stratum": s.risk_stratum,
        })
    for s in ae_data[:CALIBRATION_SAMPLES]:
        all_samples.append({
            "sample_id": s.sample_id,
            "text": s.ae_narrative,
            "gold_score": s.gold_label_score,
            "stratum": s.risk_stratum,
        })
    for s in amv_data[:CALIBRATION_SAMPLES]:
        all_samples.append({
            "sample_id": s.sample_id,
            "text": s.validation_section,
            "gold_score": s.gold_label_score,
            "stratum": s.risk_stratum,
        })

    cal_samples = all_samples[:CALIBRATION_SAMPLES]
    holdout_samples = all_samples[CALIBRATION_SAMPLES:CALIBRATION_SAMPLES + HOLDOUT_SAMPLES]

    console.print(f"Calibration samples: {len(cal_samples)}")
    console.print(f"Holdout samples: {len(holdout_samples)}")

    # Phase 1: Calibration — get each juror's scores on calibration set
    console.print("\n[bold]Phase 1: Calibration[/bold]")
    juror_cal_scores: dict[str, dict[str, float]] = {name: {} for name in providers}

    for i, sample in enumerate(cal_samples):
        if i % 10 == 0:
            console.print(f"  Calibrating sample {i+1}/{len(cal_samples)}")

        for name, provider in providers.items():
            try:
                result = provider.infer(
                    prompt=sample["text"],
                    system_prompt=system_prompt,
                    temperature=0.0,
                )
                score = extract_score_from_output(result.output_text)
                juror_cal_scores[name][sample["sample_id"]] = score
            except (ConnectionError, TimeoutError, OSError, ValueError, RuntimeError) as exc:
                logger.warning("Calibration failed for %s on %s: %s", name, sample["sample_id"], exc)

    # Build calibration matrix
    calibration_data = [
        CalibrationSample(
            sample_id=s["sample_id"],
            prompt=s["text"][:200],
            gold_label_score=float(s["gold_score"]),
            risk_stratum=s["stratum"],
        )
        for s in cal_samples
    ]

    cal_engine = CalibrationEngine(audit_trail=audit_trail)
    cal_matrix = cal_engine.fit(calibration_data, juror_cal_scores)
    console.print("Calibration matrix computed")

    # Phase 2: DAG-based evaluation using all three rubrics (GMP, GCP, GLP)
    console.print("\n[bold]Phase 2: DAG Evaluation (GMP / GCP / GLP Rubrics)[/bold]")
    dag_executor = DAGExecutor(audit_trail=audit_trail)

    rubric_map = {
        "gmp": {"rubric": GMPRubric(), "prefix": "SOP"},
        "gcp": {"rubric": GCPRubric(), "prefix": "AE"},
        "glp": {"rubric": GLPRubric(), "prefix": "AMV"},
    }

    first_provider_name = next(iter(providers))
    first_provider = providers[first_provider_name]
    dag_results: list[dict] = []

    for rubric_name, rubric_info in rubric_map.items():
        rubric_obj = rubric_info["rubric"]
        dag_nodes = rubric_obj.get_dag_nodes()
        prefix = rubric_info["prefix"]

        # Select holdout samples matching this rubric's domain
        matching_samples = [
            s for s in holdout_samples if s["sample_id"].startswith(prefix)
        ][:5]  # 5 samples per rubric = 15 total

        if not matching_samples:
            # Fallback: use first 5 holdout samples
            matching_samples = holdout_samples[:5]

        console.print(f"\n  [cyan]{rubric_name.upper()}[/cyan] rubric — {len(matching_samples)} samples via {first_provider_name}")

        for i, sample in enumerate(matching_samples):
            console.print(f"    DAG eval {i+1}/{len(matching_samples)}: {sample['sample_id']}")
            dag_result = dag_executor.execute(
                dag=dag_nodes,
                document=sample["text"],
                provider=first_provider,
            )
            dag_results.append({
                "sample_id": sample["sample_id"],
                "rubric": rubric_name,
                "dag_score": dag_result.final_score,
                "all_required_passed": dag_result.all_required_passed,
                "node_answers": {nid: nr.answer for nid, nr in dag_result.node_results.items()},
            })

    # Phase 3: Holdout evaluation with jury + drift monitoring
    console.print("\n[bold]Phase 3: Holdout Jury Evaluation[/bold]")
    risk_stratifier = RiskStratifier()
    weighted_voter = WeightedVoter()
    drift_monitor = DriftMonitor(window_size=50, kappa_degradation_trigger=0.05)
    juror_pool = JurorPool(
        providers=providers,
        audit_trail=audit_trail,
        risk_stratifier=risk_stratifier,
        weighted_voter=weighted_voter,
    )

    gold_labels: list[float] = []
    naive_scores: list[float] = []
    rsjc_scores_list: list[float] = []
    per_juror_scores: dict[str, list[float]] = {name: [] for name in providers}
    strata: list[str] = []
    drift_alerts: list[dict] = []

    for i, sample in enumerate(holdout_samples):
        if i % 10 == 0:
            console.print(f"  Evaluating holdout {i+1}/{len(holdout_samples)}")

        stratum_str = sample["stratum"]
        stratum_enum = RiskStratum(stratum_str)
        weights = cal_engine.get_weights(stratum_enum)

        jury_result = juror_pool.evaluate(
            prompt=sample["text"],
            system_prompt=system_prompt,
            rubric="Evaluate GxP compliance on a 1-5 scale.",
            rsjc_weights=weights,
            risk_stratum=stratum_enum,
        )

        gold_labels.append(float(sample["gold_score"]))
        naive_scores.append(jury_result.naive_score)
        rsjc_scores_list.append(jury_result.rsjc_score)
        strata.append(stratum_str)

        for name in providers:
            if name in jury_result.juror_scores:
                per_juror_scores[name].append(jury_result.juror_scores[name])
            else:
                per_juror_scores[name].append(0.0)

        # Feed drift monitor — compute rolling agreement with gold
        rsjc_ordinal = max(1, min(5, round(jury_result.rsjc_score)))
        gold_ordinal = max(1, min(5, round(float(sample["gold_score"]))))
        # Use a simple match rate as proxy for κ in the rolling window
        match = 1.0 if rsjc_ordinal == gold_ordinal else 0.0
        alert = drift_monitor.update(match)
        if alert:
            drift_alerts.append({
                "sample_index": i,
                "current_value": alert.current_value,
                "baseline_value": alert.baseline_value,
                "delta": alert.delta,
            })
            console.print(f"    [yellow]DRIFT ALERT at sample {i}: Δ={alert.delta:.4f}[/yellow]")

    # Phase 4: Compute KPIs
    console.print("\n[bold]Phase 4: KPI Computation[/bold]")
    kpi_tracker = KPITracker(audit_trail=audit_trail)
    kpi_report = kpi_tracker.compute(
        gold_labels=gold_labels,
        naive_scores=naive_scores,
        rsjc_scores=rsjc_scores_list,
        per_juror_scores=per_juror_scores,
        strata=strata,
        calibration_matrix=cal_matrix,
    )

    # Save results
    results = {
        "dag_evaluation": dag_results,
        "drift_monitoring": {
            "alerts": drift_alerts,
            "trend": drift_monitor.get_trend(),
        },
        "calibration_matrix": cal_matrix.to_dict(),
        "kpi_report": {
            "naive_kappa": kpi_report.naive_kappa,
            "rsjc_kappa": kpi_report.rsjc_kappa,
            "delta_kappa": kpi_report.delta_kappa,
            "delta_kappa_ci_95": [kpi_report.delta_kappa_ci_95_lower, kpi_report.delta_kappa_ci_95_upper],
            "delta_kappa_significant": kpi_report.delta_kappa_significant,
            "naive_tau": kpi_report.naive_tau,
            "rsjc_tau": kpi_report.rsjc_tau,
            "critical_stratum_naive_kappa": kpi_report.critical_stratum_naive_kappa,
            "critical_stratum_rsjc_kappa": kpi_report.critical_stratum_rsjc_kappa,
            "critical_stratum_delta": kpi_report.critical_stratum_delta,
            "human_alignment_rate": kpi_report.human_alignment_rate,
            "per_juror_kappa": kpi_report.per_juror_kappa,
            "per_juror_tau": kpi_report.per_juror_tau,
        },
    }

    # Save results — merge with existing if present
    output_path = RESULTS_DIR / "layer3_jury_results.json"
    existing: dict = {}
    if output_path.exists():
        with open(output_path, "r", encoding="utf-8") as f:
            existing = json.load(f)
        console.print(f"Merging with existing results for: {list(existing.keys())}")

    existing.update(results)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(existing, f, indent=2, default=str)
    console.print(f"\nResults saved to {output_path}")

    # Print summary
    table = Table(title="Layer 3 Jury KPI Summary")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right")

    table.add_row("Naive κ", f"{kpi_report.naive_kappa:.4f}")
    table.add_row("RSJC κ", f"{kpi_report.rsjc_kappa:.4f}")
    table.add_row("Δκ", f"{kpi_report.delta_kappa:.4f}")
    table.add_row("Δκ 95% CI", f"[{kpi_report.delta_kappa_ci_95_lower:.4f}, {kpi_report.delta_kappa_ci_95_upper:.4f}]")
    table.add_row("Δκ Significant", f"{'Yes' if kpi_report.delta_kappa_significant else 'No'}")
    table.add_row("Critical Δκ", f"{kpi_report.critical_stratum_delta:.4f}")
    table.add_row("Human Alignment", f"{kpi_report.human_alignment_rate:.4f}")

    console.print()
    console.print(table)

    # Per-juror table
    juror_table = Table(title="Per-Juror Performance")
    juror_table.add_column("Juror", style="cyan")
    juror_table.add_column("κ", justify="right")
    juror_table.add_column("τ", justify="right")

    for name in sorted(kpi_report.per_juror_kappa.keys()):
        juror_table.add_row(
            name,
            f"{kpi_report.per_juror_kappa[name]:.4f}",
            f"{kpi_report.per_juror_tau[name]:.4f}",
        )

    console.print(juror_table)

    # DAG evaluation summary
    dag_table = Table(title="DAG Evaluation Summary (GMP / GCP / GLP)")
    dag_table.add_column("Sample", style="cyan")
    dag_table.add_column("Rubric", style="magenta")
    dag_table.add_column("DAG Score", justify="right")
    dag_table.add_column("Required Passed", justify="center")

    for dr in dag_results:
        passed_style = "[green]Yes[/green]" if dr["all_required_passed"] else "[red]No[/red]"
        dag_table.add_row(dr["sample_id"], dr["rubric"].upper(), f"{dr['dag_score']:.2f}", passed_style)

    console.print()
    console.print(dag_table)

    # Drift monitoring summary
    trend = drift_monitor.get_trend()
    console.print(f"\n[bold]Drift Monitor:[/bold] {trend['observations']} observations, "
                  f"{len(drift_alerts)} alerts triggered")
    if trend["baseline"] is not None:
        console.print(f"  Baseline: {trend['baseline']:.4f}, Current: {trend['current_mean']:.4f}")

    # Generate figures
    console.print("\n[bold]Generating figures...[/bold]")
    from verdict.plotting.figures import FigureGenerator
    fig_gen = FigureGenerator(results_dir=str(RESULTS_DIR))
    paths = fig_gen.generate_all()
    for p in paths:
        console.print(f"  Saved: {p}")


if __name__ == "__main__":
    main()
