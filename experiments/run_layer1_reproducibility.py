"""
VERDICT Framework - Layer 1 Experiment Runner
Runs reproducibility stress testing across all 4 models.

Usage:
    python experiments/run_layer1_reproducibility.py
    python experiments/run_layer1_reproducibility.py --models claude_sonnet45 gemma4_27b
    python experiments/run_layer1_reproducibility.py --models smollm3_3b
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from verdict.core.reproducibility.jsd_analyzer import JSDAnalyzer
from verdict.core.reproducibility.rc_calculator import RCCalculator
from verdict.core.reproducibility.stress_tester import StressTester
from verdict.core.reproducibility.validation_report import ValidationReportGenerator
from verdict.pipeline.audit_trail import AuditTrail
from verdict.providers.bedrock_client import BedrockClient
from verdict.providers.hf_client import HFInferenceClient, OpenRouterGemmaClient
from verdict.providers.model_registry import ModelRegistry
from verdict.providers.openai_client import OpenAIClient
from verdict.pharma.datasets.sop_adherence import SOPAdherenceDataset

load_dotenv()

logging.basicConfig(
    level=os.environ.get("VERDICT_LOG_LEVEL", "INFO"),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

RESULTS_DIR = Path(os.environ.get("VERDICT_RESULTS_DIR", "./results"))
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
N_SAMPLES = 20
N_STRESS_RUNS = 30


def build_providers(session_id: str) -> dict[str, object]:
    """Initialize all providers. Skip those with missing credentials."""
    providers = {}

    try:
        providers["gpt54"] = OpenAIClient(session_id=session_id)
        logger.info("OpenAI GPT-5.4 provider initialized")
    except ValueError as exc:
        logger.warning("Skipping GPT-5.4: %s", exc)

    try:
        providers["claude_sonnet45"] = BedrockClient(session_id=session_id)
        logger.info("Bedrock Claude Sonnet 4.5 provider initialized")
    except (ValueError, ImportError) as exc:
        logger.warning("Skipping Claude Sonnet 4.5: %s", exc)

    try:
        providers["gemma4_27b"] = OpenRouterGemmaClient(session_id=session_id)
        logger.info("OpenRouter Gemma-4 provider initialized")
    except ValueError as exc:
        logger.warning("Skipping Gemma-4: %s", exc)

    try:
        providers["smollm3_3b"] = HFInferenceClient(session_id=session_id)
        logger.info("HuggingFace SmolLM3 provider initialized")
    except ValueError as exc:
        logger.warning("Skipping SmolLM3: %s", exc)

    return providers


ALL_MODEL_NAMES = ["gpt54", "claude_sonnet45", "gemma4_27b", "smollm3_3b"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="VERDICT Layer 1: Reproducibility Stress Testing")
    parser.add_argument(
        "--models",
        nargs="+",
        choices=ALL_MODEL_NAMES,
        default=None,
        help=f"Run only these models. Choices: {ALL_MODEL_NAMES}. Default: all available.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    console = Console()
    console.print("[bold]VERDICT Layer 1: Reproducibility Stress Testing[/bold]\n")

    audit_trail = AuditTrail()
    session_id = audit_trail.session_id
    registry = ModelRegistry()

    # Load providers
    providers = build_providers(session_id)
    if not providers:
        console.print("[red]No providers available. Check API keys in .env[/red]")
        return

    # Filter to requested models
    if args.models:
        providers = {k: v for k, v in providers.items() if k in args.models}
        if not providers:
            console.print(f"[red]None of the requested models ({args.models}) are available[/red]")
            return

    console.print(f"Providers loaded: {list(providers.keys())}")

    # Load dataset
    dataset = SOPAdherenceDataset()
    samples = dataset.generate(n=200)[:N_SAMPLES]
    console.print(f"Loaded {len(samples)} SOP adherence samples\n")

    # System prompt for evaluation
    system_prompt = (
        "You are a GxP compliance evaluator. Evaluate the following SOP execution record "
        "for adherence to Good Manufacturing Practice standards.\n\n"
        "REASONING PROTOCOL:\n"
        "Before providing your evaluation score, you MUST provide your reasoning in the following format:\n\n"
        "<reasoning>\n[Your step-by-step reasoning here. Each step on a new line, prefixed with \"Step N:\"]\n</reasoning>\n\n"
        "<score>[Your numeric score here (1-5), and nothing else]</score>\n\n"
        "Scoring: 1=Major non-compliance, 2=Significant issues, 3=Minor issues, 4=Mostly compliant, 5=Full compliance"
    )

    jsd_analyzer = JSDAnalyzer()
    rc_calculator = RCCalculator(audit_trail=audit_trail)
    report_generator = ValidationReportGenerator(audit_trail=audit_trail)

    all_rc_reports: dict[str, list[dict]] = {}

    for provider_name, provider in providers.items():
        console.print(f"\n[bold cyan]Testing {provider_name}...[/bold cyan]")
        rc_reports_for_model: list[dict] = []

        stress_tester = StressTester(
            provider=provider,
            audit_trail=audit_trail,
            n_runs=N_STRESS_RUNS,
        )

        for i, sample in enumerate(samples):
            console.print(f"  Sample {i+1}/{len(samples)}: {sample.sample_id}")

            results = stress_tester.run(
                prompt=sample.technician_record,
                system_prompt=system_prompt,
            )

            if len(results) < 2:
                console.print(f"    [yellow]Insufficient results ({len(results)}), skipping[/yellow]")
                continue

            jsd_result = jsd_analyzer.compute(results)
            rc_report = rc_calculator.compute(results, jsd_result)

            report_dict = {
                "sample_id": sample.sample_id,
                "model_id": rc_report.model_id,
                "rc_surface": rc_report.rc_surface,
                "rc_distribution": rc_report.rc_distribution,
                "rc_composite": rc_report.rc_composite,
                "score_mean": rc_report.score_mean,
                "score_std": rc_report.score_std,
                "mean_jsd": jsd_result.mean_jsd,
                "validation_verdict": rc_report.validation_verdict,
                "n_runs": rc_report.n_runs,
            }
            rc_reports_for_model.append(report_dict)

        all_rc_reports[provider_name] = rc_reports_for_model

    # Save results — merge with existing if present
    output_path = RESULTS_DIR / "layer1_rc_results.json"
    existing: dict = {}
    if output_path.exists():
        with open(output_path, "r", encoding="utf-8") as f:
            existing = json.load(f)
        console.print(f"Merging with existing results for: {list(existing.keys())}")

    existing.update(all_rc_reports)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(existing, f, indent=2, default=str)
    all_rc_reports = existing  # so summary table shows everything
    console.print(f"\nResults saved to {output_path}")

    # Print summary table
    table = Table(title="Layer 1 Reproducibility Summary")
    table.add_column("Model", style="cyan")
    table.add_column("RC Surface", justify="right")
    table.add_column("RC Distribution", justify="right")
    table.add_column("RC Composite", justify="right")
    table.add_column("Mean JSD", justify="right")
    table.add_column("Verdict", style="bold")

    for model_name, reports in all_rc_reports.items():
        if not reports:
            table.add_row(model_name, "-", "-", "-", "-", "[red]NO DATA[/red]")
            continue

        import numpy as np
        avg_surface = np.mean([r["rc_surface"] for r in reports])
        avg_dist = np.mean([r["rc_distribution"] for r in reports])
        avg_comp = np.mean([r["rc_composite"] for r in reports])
        avg_jsd = np.mean([r["mean_jsd"] for r in reports])

        n_pass = sum(1 for r in reports if r["validation_verdict"] == "PASS")
        verdict_text = f"{n_pass}/{len(reports)} PASS"
        verdict_style = "[green]" if n_pass == len(reports) else "[yellow]" if n_pass > 0 else "[red]"

        table.add_row(
            model_name,
            f"{avg_surface:.4f}",
            f"{avg_dist:.4f}",
            f"{avg_comp:.4f}",
            f"{avg_jsd:.6f}",
            f"{verdict_style}{verdict_text}[/]",
        )

    console.print()
    console.print(table)

    # Verify audit trail
    chain_report = audit_trail.verify_chain_integrity()
    console.print(
        f"\nAudit trail: {chain_report.verified_entries} entries, "
        f"chain intact: {chain_report.chain_intact}"
    )

    # Generate figures
    console.print("\n[bold]Generating figures...[/bold]")
    from verdict.plotting.figures import FigureGenerator
    fig_gen = FigureGenerator(results_dir=str(RESULTS_DIR))
    paths = fig_gen.generate_all()
    for p in paths:
        console.print(f"  Saved: {p}")


if __name__ == "__main__":
    main()
