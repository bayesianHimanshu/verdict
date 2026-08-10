"""
VERDICT Framework - Figure Generator
Layer: Pipeline
GxP Relevance: ALCOA+ Legible — generates publication-quality figures from experiment
    results for inclusion in the companion research paper.

Description:
    Reads JSON result files from the experiments and produces matplotlib figures at
    300 DPI with proper axis labels and publication aesthetics. Generates all 5 figures
    and 2 tables specified in Section 14 of the research spec.

Mathematical Basis:
    Visualizes RC, JSD, FS, κ, and bootstrap CI statistics computed by the core modules.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

logger = logging.getLogger(__name__)

# Publication styling
plt.rcParams.update({
    "font.size": 11,
    "font.family": "serif",
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.grid": True,
    "grid.alpha": 0.3,
})

_COLORS = {
    "gpt54": "#1f77b4",
    "claude_sonnet45": "#ff7f0e",
    "gemma4_27b": "#2ca02c",
    "smollm3_3b": "#d62728",
}

_MODEL_LABELS = {
    "gpt54": "GPT-5.4",
    "claude_sonnet45": "Claude Sonnet 4.5",
    "gemma4_27b": "Gemma-4 27B",
    "smollm3_3b": "SmolLM3 3B",
}


class FigureGenerator:
    """Generates all publication figures from VERDICT experiment results."""

    def __init__(self, results_dir: str = "./results", output_dir: Optional[str] = None) -> None:
        self._results_dir = Path(results_dir)
        self._output_dir = Path(output_dir or results_dir) / "figures"
        self._output_dir.mkdir(parents=True, exist_ok=True)

    def generate_all(self) -> list[str]:
        """Generate all figures. Returns list of saved file paths."""
        saved: list[str] = []

        layer1_path = self._results_dir / "layer1_rc_results.json"
        if layer1_path.exists():
            with open(layer1_path) as f:
                layer1_data = json.load(f)
            saved.append(self.figure1_rc_composite(layer1_data))
            saved.append(self.figure2_jsd_heatmap(layer1_data))

        layer2_path = self._results_dir / "layer2_faithfulness_results.json"
        if layer2_path.exists():
            with open(layer2_path) as f:
                layer2_data = json.load(f)
            saved.append(self.figure3_fs_per_mode(layer2_data))
            saved.append(self.figure4_wilcoxon_forest(layer2_data))

        layer3_path = self._results_dir / "layer3_jury_results.json"
        if layer3_path.exists():
            with open(layer3_path) as f:
                layer3_data = json.load(f)
            saved.append(self.figure5_kappa_comparison(layer3_data))

        return [p for p in saved if p]

    def figure1_rc_composite(self, data: dict) -> str:
        """Figure 1: RC_composite across 4 models (bar chart)."""
        fig, ax = plt.subplots(figsize=(8, 5))

        models = []
        rc_means = []
        rc_stds = []

        for model_name in ["gpt54", "claude_sonnet45", "gemma4_27b", "smollm3_3b"]:
            if model_name not in data:
                continue
            reports = data[model_name]
            if not reports:
                continue
            composites = [r["rc_composite"] for r in reports]
            models.append(_MODEL_LABELS.get(model_name, model_name))
            rc_means.append(np.mean(composites))
            rc_stds.append(np.std(composites))

        x = np.arange(len(models))
        colors = [_COLORS.get(k, "#333333") for k in data.keys() if k in _COLORS][:len(models)]

        bars = ax.bar(x, rc_means, yerr=rc_stds, capsize=5, color=colors, alpha=0.85, edgecolor="black", linewidth=0.5)
        ax.axhline(y=0.92, color="red", linestyle="--", linewidth=1, label="GxP Threshold (0.92)")
        ax.set_xlabel("Model")
        ax.set_ylabel("RC Composite")
        ax.set_title("Figure 1: Reproducibility Coefficient (Composite) by Model")
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=15, ha="right")
        ax.set_ylim(0, 1.05)
        ax.legend()

        path = str(self._output_dir / "fig1_rc_composite.png")
        fig.savefig(path)
        plt.close(fig)
        logger.info("Saved %s", path)
        return path

    def figure2_jsd_heatmap(self, data: dict) -> str:
        """Figure 2: Mean JSD per model (bar chart — heatmap requires pairwise matrix)."""
        fig, ax = plt.subplots(figsize=(8, 5))

        models = []
        jsd_means = []

        for model_name in ["gpt54", "claude_sonnet45", "gemma4_27b", "smollm3_3b"]:
            if model_name not in data or not data[model_name]:
                continue
            jsds = [r["mean_jsd"] for r in data[model_name]]
            models.append(_MODEL_LABELS.get(model_name, model_name))
            jsd_means.append(np.mean(jsds))

        x = np.arange(len(models))
        colors = [_COLORS.get(k, "#333333") for k in data.keys() if k in _COLORS][:len(models)]

        ax.bar(x, jsd_means, color=colors, alpha=0.85, edgecolor="black", linewidth=0.5)
        ax.set_xlabel("Model")
        ax.set_ylabel("Mean Jensen-Shannon Divergence")
        ax.set_title("Figure 2: Token-Level Non-Determinism (Mean JSD)")
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=15, ha="right")

        path = str(self._output_dir / "fig2_jsd_heatmap.png")
        fig.savefig(path)
        plt.close(fig)
        logger.info("Saved %s", path)
        return path

    def figure3_fs_per_mode(self, data: dict) -> str:
        """Figure 3: FS per perturbation mode per model."""
        fig, ax = plt.subplots(figsize=(10, 6))

        modes = ["fs_semantic", "fs_factual", "fs_structural"]
        mode_labels = ["Semantic\nNegation", "Factual\nCorruption", "Structural\nShuffle"]
        n_modes = len(modes)

        model_order = [k for k in ["gpt54", "claude_sonnet45", "gemma4_27b", "smollm3_3b"] if k in data]
        n_models = len(model_order)
        bar_width = 0.18
        x = np.arange(n_modes)

        for i, model_name in enumerate(model_order):
            reports = data[model_name]
            if not reports:
                continue
            means = [np.mean([r[m] for r in reports]) for m in modes]
            offset = (i - n_models / 2 + 0.5) * bar_width
            ax.bar(
                x + offset, means, bar_width,
                label=_MODEL_LABELS.get(model_name, model_name),
                color=_COLORS.get(model_name, "#333333"),
                alpha=0.85, edgecolor="black", linewidth=0.5,
            )

        ax.axhline(y=0.70, color="red", linestyle="--", linewidth=1, label="GxP Threshold (≤0.70)")
        ax.set_xlabel("Perturbation Mode")
        ax.set_ylabel("Faithfulness Score (FS)")
        ax.set_title("Figure 3: Faithfulness Score by Perturbation Mode")
        ax.set_xticks(x)
        ax.set_xticklabels(mode_labels)
        ax.set_ylim(0, 1.05)
        ax.legend(loc="upper right")

        path = str(self._output_dir / "fig3_fs_per_mode.png")
        fig.savefig(path)
        plt.close(fig)
        logger.info("Saved %s", path)
        return path

    def figure4_wilcoxon_forest(self, data: dict) -> str:
        """Figure 4: Wilcoxon effect sizes (forest plot)."""
        fig, ax = plt.subplots(figsize=(8, 5))

        model_order = [k for k in ["gpt54", "claude_sonnet45", "gemma4_27b", "smollm3_3b"] if k in data]
        y_positions = []
        effect_sizes = []
        labels = []

        for i, model_name in enumerate(model_order):
            reports = data[model_name]
            if not reports:
                continue
            es = [r["effect_size_r"] for r in reports]
            mean_es = np.mean(es)
            std_es = np.std(es)

            labels.append(_MODEL_LABELS.get(model_name, model_name))
            effect_sizes.append((mean_es, std_es))
            y_positions.append(i)

        y = np.array(y_positions)
        means = [e[0] for e in effect_sizes]
        stds = [e[1] for e in effect_sizes]
        colors = [_COLORS.get(k, "#333333") for k in model_order]

        ax.barh(y, means, xerr=stds, capsize=4, color=colors, alpha=0.85, edgecolor="black", linewidth=0.5)
        ax.axvline(x=0.30, color="red", linestyle="--", linewidth=1, label="Min Effect Size (0.30)")
        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        ax.set_xlabel("Wilcoxon Effect Size (r)")
        ax.set_title("Figure 4: Causal Faithfulness Effect Sizes")
        ax.legend()

        path = str(self._output_dir / "fig4_wilcoxon_forest.png")
        fig.savefig(path)
        plt.close(fig)
        logger.info("Saved %s", path)
        return path

    def figure5_kappa_comparison(self, data: dict) -> str:
        """Figure 5: κ naive vs RSJC with CI bars per stratum."""
        fig, ax = plt.subplots(figsize=(9, 6))

        kpi = data.get("kpi_report", {})
        naive_kappa = kpi.get("naive_kappa", 0)
        rsjc_kappa = kpi.get("rsjc_kappa", 0)
        ci = kpi.get("delta_kappa_ci_95", [0, 0])

        strata = ["Overall", "Critical"]
        naive_vals = [naive_kappa, kpi.get("critical_stratum_naive_kappa", 0)]
        rsjc_vals = [rsjc_kappa, kpi.get("critical_stratum_rsjc_kappa", 0)]

        x = np.arange(len(strata))
        width = 0.3

        bars1 = ax.bar(x - width/2, naive_vals, width, label="Naive Jury", color="#1f77b4", alpha=0.85, edgecolor="black", linewidth=0.5)
        bars2 = ax.bar(x + width/2, rsjc_vals, width, label="RSJC Jury", color="#2ca02c", alpha=0.85, edgecolor="black", linewidth=0.5)

        ax.axhline(y=0.80, color="red", linestyle="--", linewidth=1, label="GxP Threshold (0.80)")
        ax.set_xlabel("Evaluation Scope")
        ax.set_ylabel("Cohen's κ")
        ax.set_title(f"Figure 5: Naive vs RSJC Jury Agreement (Δκ CI: [{ci[0]:.4f}, {ci[1]:.4f}])")
        ax.set_xticks(x)
        ax.set_xticklabels(strata)
        ax.set_ylim(0, 1.05)
        ax.legend()

        path = str(self._output_dir / "fig5_kappa_comparison.png")
        fig.savefig(path)
        plt.close(fig)
        logger.info("Saved %s", path)
        return path


if __name__ == "__main__":
    gen = FigureGenerator()
    paths = gen.generate_all()
    for p in paths:
        print(f"Generated: {p}")
