# Maternal Mental Health & "Silenced Distress" — Exploratory AI Methods Showcase

An exploratory machine learning project investigating perinatal depression risk, with a focus on detecting **under-reported ("silenced") distress** — cases where self-reported mood items appear low but somatic symptoms and domestic stressors suggest hidden risk, a pattern that can occur in high-stigma household settings.

> **Note:** This is a methodological prototype for research/portfolio purposes. It is **not** a clinically validated diagnostic tool and should not be used for real-world screening or treatment decisions.

## Why This Project

I've seen women around me struggle quietly after having a baby — exhausted, overwhelmed, and often carrying real distress that never gets named as depression. A lot of that struggle is shaped by social factors: pressure from in-laws, financial strain, lack of support at home, and a culture where admitting to low mood can feel shameful or risky. In many households, it's simply not safe or acceptable to say "I'm depressed," so women express it instead through physical symptoms, fatigue, or withdrawal.

Standard depression screening relies heavily on self-reported mood questions, which under-report distress exactly in these settings. This project grew out of wanting to understand that gap: whether a model trained to notice *discordance* between somatic/environmental signals and self-reported mood — and explicitly informed by social context like household structure, financial security, and family relationships — can flag cases that traditional screening would miss, while being honest about the methodological limits of doing so.

## Key Contributions

- **Constructed "Silenced Distress" target** — flags cases with elevated somatic symptoms and domestic stress alongside low self-reported cognitive/affective symptoms, as a proxy for potential under-reporting.
- **Leak-free dual-head PyTorch network** — jointly predicts standard clinical risk (Head A) and silenced-distress discordance (Head B) from non-overlapping feature sets, with no PHQ-9 cognitive items or target-construction formulas used as inputs.
- **Threshold sensitivity analysis** — stress-tests how much the flagged population shifts (via Jaccard similarity) as the construct's cutoffs are perturbed.
- **Exploratory causal modeling (DoWhy)** — builds a directed acyclic graph (DAG) of hypothesized relationships (e.g. household structure, financial security, in-law relationship) and tests estimates with placebo and subset refutation checks.
- **Constrained counterfactual recourse** — searches for actionable changes (e.g. sleep, appearance acceptance) that could shift predicted risk, while holding immutable demographic features fixed, evaluated on a held-out test split.
- **Subgroup fairness audit (Fairlearn)** — measures false positive/negative rate disparities across household and financial subgroups.
- **Structured communication brief generator** — uses a FLAN-T5 model to turn model outputs into a plain-language, pipeline-grounded summary.

## Methodology Overview

| Stage | Techniques |
|---|---|
| Data preparation | Cleaning, type coercion, provenance tracking |
| Target construction | Rule-based "Silenced Distress" flag + sensitivity analysis |
| Modeling | Dual-head PyTorch neural network (multi-task learning) |
| Causal analysis | DAG specification, effect estimation, refutation testing (DoWhy) |
| Recourse | Constrained counterfactual search (held-out evaluation) |
| Fairness | Subgroup error-rate auditing (Fairlearn) |
| Communication | Template-grounded natural language generation (FLAN-T5) |

## Tech Stack

`Python` · `PyTorch` · `scikit-learn` · `DoWhy` · `Fairlearn` · `Hugging Face Transformers` · `pandas` / `NumPy` · `Matplotlib`

## Results

| Metric | Value |
|---|---|
| Head A (Clinical Risk) ROC-AUC | 0.853 |
| Head A (Clinical Risk) Brier Score | 0.149 |
| Head B (Silenced Distress) ROC-AUC | 0.842 |
| Head B (Silenced Distress) PR-AUC | 0.355 |
| Head B (Silenced Distress) Brier Score | 0.181 |
| Silenced Distress prevalence in data | 12.33% (1,727 / 14,008) |
| Threshold sensitivity (median Jaccard, ±1 perturbation) | 0.517 |
| Causal estimate: in-law friction → depression score | +0.265 |
| Placebo refutation estimate (should be ≈ 0) | 0.019 |
| 80% subset refutation estimate | 0.273 |
| Fairness — FPR disparity (Joint vs Nuclear household) | 0.009 |
| Fairness — FNR disparity (Joint vs Nuclear household) | 0.028 |

**How to read these:**
- **Head B's PR-AUC (0.355) matters more than its ROC-AUC**, since Silenced Distress is only ~12% of the data — random guessing would score ~0.123 on PR-AUC, so this model performs roughly 3x better than chance on a rare, self-constructed label.
- **The placebo refutation estimate (0.019) landing near zero**, alongside a stable 80% subset estimate (0.273, close to the original 0.265), is evidence the in-law-friction → depression association isn't just a modeling artifact.
- **Fairness disparities are low** (FPR 0.009, FNR 0.028) — the model doesn't systematically fail joint-household mothers more than nuclear-household ones. This speaks to model fairness specifically; it doesn't contradict the causal finding that household stress affects the underlying outcome.
- **Threshold sensitivity (median Jaccard 0.517) is the main caveat**: nudging the construct's cutoffs by ±1 changes roughly half the flagged population. This reflects a real limitation of the heuristic label itself, not the modeling — worth stating plainly rather than glossing over.

### ROC Curves — Dual-Head Model

![ROC Curves — Dual-Head Model](results/roc_curves.png)

### Precision-Recall Curve — Silenced Distress (Head B)

![Precision-Recall Curve — Silenced Distress (Head B)](results/pr_curve.png)

### Fairness Audit — Error Rates by Subgroup

![Fairness Audit — Error Rates by Subgroup](results/fairness_audit.png)

### Silenced Distress Construct — Threshold Sensitivity

![Silenced Distress Construct — Threshold Sensitivity](results/threshold_sensitivity.png)

## Limitations & Methodological Caveats

- **Constructed label, not a diagnosis.** "Silenced Distress" is a heuristic rule (`Somatic ≥ 5`, `Cognitive ≤ 4`, `Domestic Stress ≥ 1`), not a clinically validated outcome. Prevalence figures should be treated as dataset-specific, not population-representative.
- **Observational causal estimates.** The DAG reflects assumed, not confirmed, causal structure; unmeasured confounding cannot be ruled out.
- **Class imbalance.** Rare/constructed classes are evaluated with precision, recall, and PR-curve diagnostics rather than accuracy alone.
- **Dataset provenance.** The dataset's exact collection methodology should be verified before any claims are made from this work; it is treated here as exploratory research data only.

## Dataset

This project uses a perinatal depression survey dataset (loaded from a local CSV in the original notebook environment). See the notebook for the full feature list and preprocessing steps.

## Running the Notebook

```bash
pip install -r requirements.txt
jupyter notebook post-partum-depression.ipynb
```

Update the dataset path near the top of the notebook to point to your local copy of the data.

## Disclaimer

This work is intended for educational and portfolio purposes to demonstrate applied ML, causal inference, fairness auditing, and NLP techniques. It is not peer-reviewed, not clinically validated, and must not be used to inform real diagnostic, treatment, or screening decisions.
