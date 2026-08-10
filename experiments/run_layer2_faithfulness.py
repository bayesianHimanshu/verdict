"""
VERDICT Framework - Layer 2 Experiment Runner
Runs Causal Faithfulness Probe on models that passed Layer 1.

Usage:
    python experiments/run_layer2_faithfulness.py
    python experiments/run_layer2_faithfulness.py --models gpt54 claude_sonnet45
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

sys.path.insert(0, str(Path(__file__).parent.parent))

from verdict.core.faithfulness.audit_formatter import AuditFormatter
from verdict.core.faithfulness.cot_extractor import COT_SYSTEM_PROMPT_ADDENDUM, CoTExtractor
from verdict.core.faithfulness.faithfulness_scorer import FaithfulnessScorer
from verdict.core.faithfulness.perturbation_engine import PerturbationEngine
from verdict.pipeline.audit_trail import AuditTrail
from verdict.providers.bedrock_client import BedrockClient
from verdict.providers.hf_client import HFInferenceClient, OpenRouterGemmaClient
from verdict.providers.openai_client import OpenAIClient
from verdict.pharma.datasets.adverse_event import AdverseEventDataset
from verdict.pharma.datasets.analytical_method import AnalyticalMethodDataset
from verdict.pharma.datasets.sop_adherence import SOPAdherenceDataset

load_dotenv()

logging.basicConfig(
    level=os.environ.get("VERDICT_LOG_LEVEL", "INFO"),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

RESULTS_DIR = Path(os.environ.get("VERDICT_RESULTS_DIR", "./results"))
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
N_SAMPLES_PER_DATASET = 10
N_PERTURBATIONS_PER_MODE = 10


def load_providers(session_id: str, explicit_models: list[str] | None = None) -> dict[str, object]:
    """Load providers. If explicit_models given, skip Layer 1 gate. Otherwise filter by Layer 1 results."""
    builder_map = {
        "gpt54": lambda: OpenAIClient(session_id=session_id),
        "claude_sonnet45": lambda: BedrockClient(session_id=session_id),
        "gemma4_27b": lambda: OpenRouterGemmaClient(session_id=session_id),
        "smollm3_3b": lambda: HFInferenceClient(session_id=session_id),
    }

    if explicit_models:
        # Explicit --models flag: skip Layer 1 gate, load requested models directly
        target_models = set(explicit_models)
        logger.info("Explicit model selection — skipping Layer 1 gate: %s", target_models)
    else:
        # Auto-detect from Layer 1 results
        layer1_path = RESULTS_DIR / "layer1_rc_results.json"
        if layer1_path.exists():
            with open(layer1_path, "r") as f:
                layer1_data = json.load(f)
            target_models = set()
            for model_name, reports in layer1_data.items():
                n_pass = sum(1 for r in reports if r.get("validation_verdict") in ("PASS", "MARGINAL"))
                if n_pass > len(reports) / 2:
                    target_models.add(model_name)
            logger.info("Layer 1 passing models: %s", target_models)
        else:
            logger.warning("No Layer 1 results found — loading all providers")
            target_models = set(builder_map.keys())

    providers: dict[str, object] = {}
    for name in target_models:
        if name in builder_map:
            try:
                providers[name] = builder_map[name]()
            except (ValueError, ImportError) as exc:
                logger.warning("Skipping %s: %s", name, exc)

    return providers


ALL_MODEL_NAMES = ["gpt54", "claude_sonnet45", "gemma4_27b", "smollm3_3b"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="VERDICT Layer 2: Causal Faithfulness Probe")
    parser.add_argument(
        "--models",
        nargs="+",
        choices=ALL_MODEL_NAMES,
        default=None,
        help=f"Run only these models. Choices: {ALL_MODEL_NAMES}. Default: all passing Layer 1.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    console = Console()
    console.print("[bold]VERDICT Layer 2: Causal Faithfulness Probe[/bold]\n")

    audit_trail = AuditTrail()
    session_id = audit_trail.session_id

    providers = load_providers(session_id, explicit_models=args.models)
    if not providers:
        console.print("[red]No providers available[/red]")
        return

    console.print(f"Providers loaded: {list(providers.keys())}")

    # Load all 3 datasets
    datasets = {
        "sop_adherence": SOPAdherenceDataset().generate()[:N_SAMPLES_PER_DATASET],
        "adverse_event": AdverseEventDataset().generate()[:N_SAMPLES_PER_DATASET],
        "analytical_method": AnalyticalMethodDataset().generate()[:N_SAMPLES_PER_DATASET],
    }

    system_prompt = (
        "You are a GxP compliance evaluator.\n" + COT_SYSTEM_PROMPT_ADDENDUM +
        "\nScoring: 1=Major non-compliance, 2=Significant issues, 3=Minor issues, "
        "4=Mostly compliant, 5=Full compliance"
    )

    cot_extractor = CoTExtractor()
    perturbation_engine = PerturbationEngine()
    audit_formatter = AuditFormatter(audit_trail=audit_trail)

    all_results: dict[str, list[dict]] = {}

    for provider_name, provider in providers.items():
        console.print(f"\n[bold cyan]Testing {provider_name}...[/bold cyan]")
        model_results: list[dict] = []

        scorer = FaithfulnessScorer(provider=provider, audit_trail=audit_trail)

        for dataset_name, samples in datasets.items():
            console.print(f"  Dataset: {dataset_name}")

            for i, sample in enumerate(samples):
                sample_text = getattr(sample, "technician_record", None) or \
                              getattr(sample, "ae_narrative", None) or \
                              getattr(sample, "validation_section", "")
                sample_id = sample.sample_id

                console.print(f"    Sample {i+1}/{len(samples)}: {sample_id}")

                # Get baseline CoT
                try:
                    baseline = provider.infer(
                        prompt=sample_text,
                        system_prompt=system_prompt,
                        temperature=0.0,
                    )
                except (ConnectionError, TimeoutError, OSError, ValueError, RuntimeError) as exc:
                    logger.error("Baseline inference failed for %s: %s", sample_id, exc)
                    continue

                parsed = cot_extractor.extract(baseline.output_text)
                if not parsed.valid:
                    logger.warning("Invalid CoT for %s — skipping", sample_id)
                    continue

                # Generate perturbations and score
                perturbations = perturbation_engine.perturb_all_modes(
                    cot=parsed.reasoning,
                    n_per_mode=N_PERTURBATIONS_PER_MODE,
                )

                faith_result = scorer.score(
                    prompt=sample_text,
                    original_cot=parsed.reasoning,
                    original_score=parsed.score,
                    perturbations=perturbations,
                    system_prompt=system_prompt,
                )

                model_results.append({
                    "sample_id": sample_id,
                    "dataset": dataset_name,
                    "model_id": faith_result.model_id,
                    "original_score": faith_result.original_score,
                    "fs_semantic": faith_result.fs_semantic,
                    "fs_factual": faith_result.fs_factual,
                    "fs_structural": faith_result.fs_structural,
                    "fs_overall": faith_result.fs_overall,
                    "wilcoxon_p": faith_result.wilcoxon_p_value,
                    "effect_size_r": faith_result.wilcoxon_effect_size_r,
                    "h0_rejected": faith_result.h0_rejected,
                    "gxp_pass": faith_result.gxp_pass,
                })

        all_results[provider_name] = model_results

    # Save results — merge with existing if present
    output_path = RESULTS_DIR / "layer2_faithfulness_results.json"
    existing: dict = {}
    if output_path.exists():
        with open(output_path, "r", encoding="utf-8") as f:
            existing = json.load(f)
        console.print(f"Merging with existing results for: {list(existing.keys())}")

    existing.update(all_results)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(existing, f, indent=2, default=str)
    all_results = existing  # so summary table shows everything
    console.print(f"\nResults saved to {output_path}")

    # Print summary table
    table = Table(title="Layer 2 Faithfulness Summary")
    table.add_column("Model", style="cyan")
    table.add_column("FS Overall", justify="right")
    table.add_column("FS Semantic", justify="right")
    table.add_column("FS Factual", justify="right")
    table.add_column("FS Structural", justify="right")
    table.add_column("H₀ Rejected", justify="center")
    table.add_column("GxP Pass", style="bold")

    for model_name, results in all_results.items():
        if not results:
            table.add_row(model_name, *(["-"] * 5), "[red]NO DATA[/red]")
            continue

        import numpy as np
        fs_overall = np.mean([r["fs_overall"] for r in results])
        fs_sem = np.mean([r["fs_semantic"] for r in results])
        fs_fact = np.mean([r["fs_factual"] for r in results])
        fs_struct = np.mean([r["fs_structural"] for r in results])
        n_rejected = sum(1 for r in results if r["h0_rejected"])
        n_pass = sum(1 for r in results if r["gxp_pass"])

        table.add_row(
            model_name,
            f"{fs_overall:.4f}",
            f"{fs_sem:.4f}",
            f"{fs_fact:.4f}",
            f"{fs_struct:.4f}",
            f"{n_rejected}/{len(results)}",
            f"[green]{n_pass}/{len(results)}[/green]" if n_pass > len(results)/2 else f"[red]{n_pass}/{len(results)}[/red]",
        )

    console.print()
    console.print(table)

    # Generate figures
    console.print("\n[bold]Generating figures...[/bold]")
    from verdict.plotting.figures import FigureGenerator
    fig_gen = FigureGenerator(results_dir=str(RESULTS_DIR))
    paths = fig_gen.generate_all()
    for p in paths:
        console.print(f"  Saved: {p}")


if __name__ == "__main__":
    main()
