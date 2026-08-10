# VERDICT

**Validation and Explainability framework for Reproducible, Deterministic, Inspectable Compliance Testing**

A multi-model LLM evaluation validation framework that empirically addresses three unsolved problems in deploying LLM-as-a-Judge systems within GxP-regulated pharmaceutical environments.

## Three Validation Layers

| Layer | Problem | VERDICT's Answer |
|-------|---------|-----------------|
| Layer 1 | Temperature=0 does not guarantee determinism | Reproducibility Coefficient (RC) with Jensen-Shannon divergence |
| Layer 2 | Chain-of-Thought is post-hoc rationalization | Causal Faithfulness Probe (CFP) with Wilcoxon signed-rank test |
| Layer 3 | Aggregate jury accuracy masks tail-risk failures | Risk-Stratified Jury Calibration (RSJC) with bootstrap CI on Cohen's κ |

## Models

| Role | Model | Access |
|------|-------|--------|
| Frontier Proprietary | GPT-5.4 | OpenAI API |
| Frontier Proprietary | Claude Sonnet 4.5 | AWS Bedrock |
| Open Source Large | Gemma-4 26B | OpenRouter API |
| Open Source Small | SmolLM3 3B | HuggingFace Inference API |

## Quick Start

```bash
# 1. Install dependencies
uv sync

# 2. Configure environment
cp .env.example .env
# Fill in API keys

# 3. Run individual layers
python experiments/run_layer1_reproducibility.py
python experiments/run_layer2_faithfulness.py
python experiments/run_layer3_jury.py

# 4. Run full pipeline
python experiments/run_full_verdict.py
```

## Project Structure

```
verdict/
├── configs/                    # YAML configuration files
├── experiments/                # Experiment runner scripts
├── results/                    # Output directory for results and figures
└── verdict/
    ├── providers/              # LLM provider clients (Bedrock, OpenAI, HF, OpenRouter)
    ├── core/
    │   ├── reproducibility/    # Layer 1: RC, JSD, stress testing
    │   ├── faithfulness/       # Layer 2: CFP, perturbation engine, Wilcoxon
    │   └── jury/               # Layer 3: RSJC, calibration, KPI tracking
    ├── pipeline/               # DAG executor, audit trail, drift monitor, orchestration
    ├── pharma/
    │   ├── datasets/           # Synthetic GxP evaluation datasets (SOP, AE, AMV)
    │   └── rubrics/            # GMP, GCP, GLP evaluation rubrics
    └── plotting/               # Publication-quality figure generation
```

## Key Metrics

- **RC_composite**: Weighted combination of score-level and distribution-level reproducibility
- **Faithfulness Score (FS)**: Measures causal linkage between CoT reasoning and evaluation scores
- **Cohen's κ**: Inter-rater agreement between jury and gold-standard human labels
- **Δκ**: Improvement of RSJC over naive jury, with bootstrap 95% CI

## GxP Compliance

All operations are logged to an append-only, hash-chained audit trail compliant with 21 CFR Part 11 and ALCOA+ data integrity principles.
