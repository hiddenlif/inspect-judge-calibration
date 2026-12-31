# inspect-judge-calibration

An [Inspect AI](https://inspect.aisi.org.uk/) extension package with `@metric` estimators for calibrated LLM-as-judge evaluations:

- **`rogan_gladen(sensitivity, specificity, clip=True)`**: Rogan-Gladen (1978) prevalence correction for binary judges given calibration sensitivity (`Se`) and specificity (`Sp`).
- **`rogan_gladen_ci(tp, fn, tn, fp, confidence=0.95, clip=True)`**: Rogan-Gladen prevalence correction with a delta-method standard error and confidence interval that propagates both evaluation-set sampling variance and finite-sample calibration variance.
- **`ppi_mean(cal_predictions, cal_labels, confidence=0.95, power_tuning=True, clip=True)`**: Prediction-Powered Inference (PPI) and power-tuned PPI++ (Angelopoulos et al., 2023) for binary or continuous judge scores.
- **`clustered_bootstrap_ci(cluster_key=None, confidence=0.95, n_bootstrap=2000, seed=42)`**: Size-weighted cluster bootstrap intervals with finite-cluster Student-*t* scaling for repeated epochs or shared-document prompt families.
- **Paired two-model comparisons (`compare_eval_logs`, `mcnemar_exact`, `paired_clustered_bootstrap`, `holm_bonferroni`)**: Compare two saved Inspect `EvalLog` runs on matched `(sample_id, epoch)` pairs using exact two-sided McNemar tests, paired cluster-resampled confidence intervals, and Holm-Bonferroni multiple-testing adjustment.

All four metrics use `@metric(scores="unreduced")` and accept only JSON-safe parameters so saved `.eval` logs replay deterministically with `inspect_ai.log.recompute_metrics()`.

## Installation

```bash
pip install inspect-judge-calibration
```

Or with `uv`:

```bash
uv pip install inspect-judge-calibration
```

Or directly from GitHub:

```bash
pip install git+https://github.com/hiddenlif/inspect-judge-calibration.git
```

The package registers an `inspect_ai` setuptools entry point (`inspect_judge_calibration = "inspect_judge_calibration._registry"`), so Inspect discovers the metrics automatically once installed.

## Quick start

```python
from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.scorer import model_graded_qa
from inspect_judge_calibration import (
    calibration_summary,
    clustered_bootstrap_ci,
    ppi_mean,
    rogan_gladen,
    rogan_gladen_ci,
)

# 1. Measure judge error on a human-labeled calibration slice
cal_judge_preds = [1, 1, 1, 1, 0, 1, 0, 0, 0, 0]
cal_human_labels = [1, 1, 1, 0, 1, 0, 0, 0, 0, 0]
cal = calibration_summary(cal_judge_preds, cal_human_labels)

# 2. Attach calibration-aware metrics to an Inspect scorer
@task
def calibrated_eval() -> Task:
    return Task(
        dataset=[
            Sample(
                input="Explain why randomized blinding prevents observer bias.",
                target="Blinding prevents raters from knowing treatment assignment.",
                metadata={"paper_id": "study-01"},
            ),
        ],
        scorer=model_graded_qa(),
        metrics=[
            rogan_gladen(
                sensitivity=cal.sensitivity or 0.0,
                specificity=cal.specificity or 0.0,
            ),
            rogan_gladen_ci(
                tp=cal.counts.tp,
                fn=cal.counts.fn,
                tn=cal.counts.tn,
                fp=cal.counts.fp,
            ),
            ppi_mean(
                cal_predictions=cal_judge_preds,
                cal_labels=cal_human_labels,
            ),
            clustered_bootstrap_ci(cluster_key="paper_id"),
        ],
    )
```

## Statistical notes

1. **Rogan-Gladen estimates underlying positive prevalence.** Given an observed judge positive rate $\hat{p}$, sensitivity $\mathrm{Se} = P(\hat{Y}=1 \mid Y=1)$, and specificity $\mathrm{Sp} = P(\hat{Y}=0 \mid Y=0)$ measured on a calibration slice drawn from the same target distribution and judge prompt, the corrected prevalence is:

   $$\hat{\theta} = \frac{\hat{p} + \mathrm{Sp} - 1}{\mathrm{Se} + \mathrm{Sp} - 1}$$

   This estimates the true positive rate of the evaluated system, whereas judge accuracy requires ground-truth labels on every evaluation item. Both `rogan_gladen` and `rogan_gladen_ci` check $\mathrm{Se} + \mathrm{Sp} - 1 > 0$ at construction time and raise `ValueError` on non-binary Inspect scores (`PARTIAL`, `NOANSWER`, containers, or non-0/1 floats) instead of silently mapping them to `0`.

2. **Propagating calibration uncertainty prevents undercoverage.** Standard `stderr()` and `ci_wilson()` treat judge predictions as exact labels and produce overly narrow intervals when the human calibration slice is small. `rogan_gladen_ci` uses the Rogan and Gladen (1978) delta-method variance over `(n_eval, tp + fn, tn + fp)`, and `ppi_mean` combines evaluation-set variance with the variance of the calibration residuals (`y_cal - lambda * f_cal`).

3. **Clustered intervals handle repeated epochs and shared documents.** When `cluster_key=None`, `clustered_bootstrap_ci` groups observations by `sample_id` so multi-epoch runs do not treat repeated evaluations of the same item as independent. When `cluster_key` is set, it groups by `sample_metadata[cluster_key]`.

## Development

```bash
uv venv .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/pytest
.venv/bin/ruff check src tests
.venv/bin/mypy src tests
```

## License

MIT
