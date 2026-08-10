"""
VERDICT Framework - Full Pipeline Experiment Runner
Runs all three layers in sequence on a demonstration set.

Usage:
    python experiments/run_full_verdict.py
"""
from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

sys.path.insert(0, str(Path(__file__).parent.parent))

from verdict.pipeline.audit_trail import AuditTrail
from verdict.pipeline.verdict_pipeline import VERDICTPipeline
from verdict.providers.bedrock_client import BedrockClient
from verdict.providers.hf_client import HFInferenceClient, OpenRouterGemmaClient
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
N_DEMO_SAMPLES = 20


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


def main() -> None:
    console = Console()
    console.print("[bold]VERDICT Full Pipeline — Demonstration Run[/bold]\n")

    audit_trail = AuditTrail()
    session_id = audit_trail.session_id

    providers = build_providers(session_id)
    if len(providers) < 2:
        console.print("[red]Need at least 2 providers for full pipeline[/red]")
        return

    console.print(f"Providers: {list(providers.keys())}")

    # Load demonstration samples
    dataset = SOPAdherenceDataset()
    samples = dataset.generate(n=200)[:N_DEMO_SAMPLES]
    console.print(f"Demonstration samples: {len(samples)}\n")

    rubric = (
        "Evaluate this GxP SOP execution record for compliance.\n"
        "Consider: documentation completeness, procedural adherence, "
        "data integrity, equipment qualification, and regulatory compliance.\n"
        "Score 1-5: 1=Major non-compliance, 5=Full compliance."
    )

    pipeline = VERDICTPipeline(
        providers=providers,
        audit_trail=audit_trail,
        n_stress_runs=10,  # Reduced for demo
        n_perturbations_per_mode=5,  # Reduced for demo
    )

    all_reports: list[dict] = []

    for i, sample in enumerate(samples):
        console.print(f"[bold]Sample {i+1}/{len(samples)}: {sample.sample_id}[/bold]")

        report = pipeline.run(
            prompt=sample.technician_record,
            rubric=rubric,
        )

        report_dict = {
            "sample_id": sample.sample_id,
            "risk_stratum": report.risk_stratum.value,
            "layer1_verdict": report.layer1_verdict,
            "layer2_verdict": report.layer2_verdict,
            "layer3_verdict": report.layer3_verdict,
            "overall_verdict": report.overall_verdict,
            "gxp_compliant": report.gxp_compliant,
            "escalate_to_sme": report.escalate_to_sme,
            "escalation_reason": report.escalation_reason,
            "n_models_layer1_pass": sum(
                1 for rc in report.rc_reports.values()
                if rc.validation_verdict in ("PASS", "MARGINAL")
            ),
            "n_models_layer2_pass": sum(
                1 for fr in report.faithfulness_results.values()
                if fr.gxp_pass
            ),
        }
        all_reports.append(report_dict)

        verdict_color = "[green]" if report.overall_verdict == "PASS" else "[red]"
        console.print(
            f"  {verdict_color}{report.overall_verdict}[/] | "
            f"L1:{report.layer1_verdict} L2:{report.layer2_verdict} L3:{report.layer3_verdict} | "
            f"Stratum:{report.risk_stratum.value}\n"
        )

    # Save results
    output_path = RESULTS_DIR / "full_verdict_results.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_reports, f, indent=2, default=str)
    console.print(f"\nResults saved to {output_path}")

    # Summary table
    table = Table(title="VERDICT Full Pipeline Summary")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right")

    n_total = len(all_reports)
    n_pass = sum(1 for r in all_reports if r["overall_verdict"] == "PASS")
    n_fail = sum(1 for r in all_reports if r["overall_verdict"] == "FAIL")
    n_escalate = sum(1 for r in all_reports if r["escalate_to_sme"])
    n_gxp = sum(1 for r in all_reports if r["gxp_compliant"])

    table.add_row("Total Samples", str(n_total))
    table.add_row("Overall PASS", f"[green]{n_pass}[/green]")
    table.add_row("Overall FAIL", f"[red]{n_fail}[/red]")
    table.add_row("GxP Compliant", str(n_gxp))
    table.add_row("Escalated to SME", str(n_escalate))

    console.print()
    console.print(table)

    # Per-stratum breakdown
    stratum_table = Table(title="Results by Risk Stratum")
    stratum_table.add_column("Stratum", style="cyan")
    stratum_table.add_column("Count")
    stratum_table.add_column("Pass")
    stratum_table.add_column("Fail")

    for stratum in ["low", "medium", "high", "critical"]:
        stratum_reports = [r for r in all_reports if r["risk_stratum"] == stratum]
        s_pass = sum(1 for r in stratum_reports if r["overall_verdict"] == "PASS")
        s_fail = len(stratum_reports) - s_pass
        stratum_table.add_row(stratum.upper(), str(len(stratum_reports)), str(s_pass), str(s_fail))

    console.print(stratum_table)

    # Audit trail verification
    chain_report = audit_trail.verify_chain_integrity()
    console.print(
        f"\nAudit trail: {chain_report.verified_entries} entries, "
        f"chain intact: {'[green]YES[/green]' if chain_report.chain_intact else '[red]NO[/red]'}"
    )

    # Generate all available figures
    console.print("\n[bold]Generating figures...[/bold]")
    from verdict.plotting.figures import FigureGenerator
    fig_gen = FigureGenerator(results_dir=str(RESULTS_DIR))
    paths = fig_gen.generate_all()
    for p in paths:
        console.print(f"  Saved: {p}")


if __name__ == "__main__":
    main()
