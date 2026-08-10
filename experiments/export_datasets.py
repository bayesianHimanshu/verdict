"""
VERDICT Framework - Dataset Export Utility
Exports all synthetic datasets to readable text and JSON files for inspection.

Usage:
    python experiments/export_datasets.py
    python experiments/export_datasets.py --format json
    python experiments/export_datasets.py --format txt
    python experiments/export_datasets.py --dataset sop
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from verdict.pharma.datasets.sop_adherence import SOPAdherenceDataset
from verdict.pharma.datasets.adverse_event import AdverseEventDataset
from verdict.pharma.datasets.analytical_method import AnalyticalMethodDataset

OUTPUT_DIR = Path("results/datasets")


def export_txt(samples: list, name: str, text_field: str) -> Path:
    """Export samples as a human-readable text file."""
    out = OUTPUT_DIR / f"{name}.txt"
    with open(out, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(f"{'='*80}\n")
            f.write(f"ID: {s.sample_id} | Stratum: {s.risk_stratum} | Gold Score: {s.gold_label_score} | Pass: {s.gold_label_pass}\n")
            f.write(f"Errors: {s.ground_truth_errors}\n")
            f.write(f"{'='*80}\n\n")
            f.write(getattr(s, text_field))
            f.write("\n\n\n")
    return out


def export_json(samples: list, name: str) -> Path:
    """Export samples as a JSON file."""
    out = OUTPUT_DIR / f"{name}.json"
    data = []
    for s in samples:
        entry = {}
        for field in s.__dataclass_fields__:
            entry[field] = getattr(s, field)
        data.append(entry)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Export VERDICT synthetic datasets")
    parser.add_argument("--format", choices=["txt", "json", "both"], default="both", help="Output format (default: both)")
    parser.add_argument("--dataset", choices=["sop", "ae", "amv", "all"], default="all", help="Which dataset (default: all)")
    parser.add_argument("-n", type=int, default=200, help="Number of samples (default: 200)")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    datasets = {
        "sop": ("sop_adherence", SOPAdherenceDataset(), "technician_record"),
        "ae": ("adverse_event", AdverseEventDataset(), "ae_narrative"),
        "amv": ("analytical_method", AnalyticalMethodDataset(), "validation_section"),
    }

    to_export = [args.dataset] if args.dataset != "all" else ["sop", "ae", "amv"]

    for key in to_export:
        name, ds, text_field = datasets[key]
        samples = ds.generate(n=args.n)

        # Stats
        strata_counts = {}
        score_counts = {}
        for s in samples:
            strata_counts[s.risk_stratum] = strata_counts.get(s.risk_stratum, 0) + 1
            score_counts[s.gold_label_score] = score_counts.get(s.gold_label_score, 0) + 1

        print(f"\n{name} ({len(samples)} samples)")
        print(f"  Strata:  {dict(sorted(strata_counts.items()))}")
        print(f"  Scores:  {dict(sorted(score_counts.items()))}")

        if args.format in ("txt", "both"):
            path = export_txt(samples, name, text_field)
            print(f"  Exported: {path}")

        if args.format in ("json", "both"):
            path = export_json(samples, name)
            print(f"  Exported: {path}")

    print(f"\nAll exports in: {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
