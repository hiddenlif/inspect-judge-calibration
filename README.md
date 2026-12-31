# inspect-judge-calibration

An [Inspect AI](https://inspect.aisi.org.uk/) extension package with `@metric` estimators for calibrated LLM-as-judge evaluations:

- **`rogan_gladen(sensitivity, specificity, clip=True)`**: Rogan-Gladen (1978) prevalence correction for binary judges given calibration sensitivity (`Se`) and specificity (`Sp`).
- **`rogan_gladen_ci(tp, fn, tn, fp, confidence=0.95, clip=True)`**: Rogan-Gladen prevalence correction with a delta-method standard error and confidence interval that propagates both evaluation-set sampling variance and finite-sample calibration variance.
- **`ppi_mean(cal_predictions, cal_labels, confidence=0.95, power_tuning=True, clip=True)`**: Prediction-Powered Inference (PPI) and power-tuned PPI++ (Angelopoulos et al., 2023) for binary or continuous judge scores.
- **`stratified_rogan_gladen(group_key, calibration, weights=None)`** and **`stratified_ppi_mean(group_key, calibration, weights=None)`**: The same two corrections with a separate human-labeled calibration slice for each stratum, such as a model family, and a pooled weighted estimate.
- **`clustered_bootstrap_ci(cluster_key=None, confidence=0.95, n_bootstrap=2000, seed=42)`**: Size-weighted cluster bootstrap intervals with finite-cluster Student-*t* scaling for repeated epochs or shared-document prompt families.
- **Paired two-model comparisons (`compare_eval_logs`, `mcnemar_exact`, `paired_clustered_bootstrap`, `holm_bonferroni`)**: Compare two saved Inspect `EvalLog` runs on matched `(sample_id, epoch)` pairs using exact two-sided McNemar tests, paired cluster-resampled confidence intervals, and Holm-Bonferroni multiple-testing adjustment.
- **Saved-log checks (`analyze_eval_log_diagnostics`)**: Measure how much clustering widens the standard error, whether longer completions score higher, and how many samples have no usable score.

All six metrics use `@metric(scores="unreduced")` and accept only JSON-safe parameters so saved `.eval` logs replay deterministically with `inspect_ai.log.recompute_metrics()`.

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

The declared minimum is `inspect-ai` 0.3.241, the first version with `@metric(scores="unreduced")`.

## Correct each model family separately

A judge can make different errors on different groups. Suppose it wrongly passes 41.7% of bad answers from one model family and 0% from another. One shared sensitivity and specificity is then wrong for both. `stratified_rogan_gladen` reads each sample's stratum from `sample.metadata[group_key]` and applies that stratum's own calibration counts.

```python
from inspect_judge_calibration import stratified_ppi_mean, stratified_rogan_gladen

metrics = [
    stratified_rogan_gladen(
        group_key="model_family",
        calibration={
            "family-a": {"tp": 57, "fn": 3, "tn": 35, "fp": 25},
            "family-b": {"tp": 54, "fn": 6, "tn": 60, "fp": 0},
        },
    ),
    stratified_ppi_mean(
        group_key="model_family",
        calibration={
            "family-a": {"predictions": [1, 1, 0, 1, 0, 1], "labels": [1, 0, 0, 1, 0, 1]},
            "family-b": {"predictions": [1, 0, 0, 0, 1, 0], "labels": [1, 1, 0, 0, 1, 0]},
        },
    ),
]
```

Each metric returns pooled values (`prevalence` or `estimate`, `variance`, `se`, `ci_low`, `ci_high`) and the same values per stratum, for example `prevalence[family-a]`. The functions `stratified_rogan_gladen_estimate` and `stratified_ppi_estimate` do the same calculation on plain lists.

By default each stratum counts in proportion to its share of the evaluation scores, and the interval describes that fixed mix. Pass `weights={"family-a": 0.3, "family-b": 0.7}` to target a different mix.

A bad calibration slice raises `ValueError` when you create the metric, before any model call. That covers a slice with no positives or no negatives, one where the judge does no better than chance, and one with fewer than two PPI pairs. A sample whose stratum has no calibration raises `ValueError` during scoring.

## Check a saved log for clustering and invalid scores

```python
from inspect_ai.log import read_eval_log
from inspect_judge_calibration import analyze_eval_log_diagnostics

d = analyze_eval_log_diagnostics(read_eval_log("run.eval"), cluster_key="subject_name")
print(d.se_inflation, d.length_score_spearman, d.invalid_rate)
```

- `se_inflation` is the clustered standard error divided by the standard error you'd get if every sample were independent. A value of 3 means the usual interval is three times too narrow.
- `length_score_pearson` and `length_score_spearman` correlate completion length with score. Length is in characters, or in output tokens with `length_unit="tokens"`.
- `invalid_rate` is the share of samples that are `NOANSWER`, `PARTIAL`, missing a score, or truncated. Inspect stores a provider's `length` stop reason as `max_tokens`, so the check counts `max_tokens` and `model_length`.

## Compare two models with the example script

[`examples/medmcqa_paired_analysis.py`](https://github.com/hiddenlif/inspect-judge-calibration/blob/main/examples/medmcqa_paired_analysis.py) compares two saved `.eval` logs. It clusters by `subject_name`, runs one McNemar test per subject with Holm-Bonferroni adjustment, and prints the diagnostics for each log.

```bash
python examples/medmcqa_paired_analysis.py                            # synthetic demo, no API calls
python examples/medmcqa_paired_analysis.py model_a.eval model_b.eval  # your own logs
```

## Statistical notes

1. **Rogan-Gladen estimates underlying positive prevalence.** Given an observed judge positive rate $\hat{p}$, sensitivity $\mathrm{Se} = P(\hat{Y}=1 \mid Y=1)$, and specificity $\mathrm{Sp} = P(\hat{Y}=0 \mid Y=0)$ measured on a calibration slice drawn from the same target distribution and judge prompt, the corrected prevalence is:

   $$\hat{\theta} = \frac{\hat{p} + \mathrm{Sp} - 1}{\mathrm{Se} + \mathrm{Sp} - 1}$$

   This estimates the true positive rate of the evaluated system, whereas judge accuracy requires ground-truth labels on every evaluation item. Both `rogan_gladen` and `rogan_gladen_ci` check $\mathrm{Se} + \mathrm{Sp} - 1 > 0$ at construction time and raise `ValueError` on non-binary Inspect scores (`PARTIAL`, `NOANSWER`, containers, or non-0/1 floats) instead of silently mapping them to `0`.

2. **Propagating calibration uncertainty prevents undercoverage.** Standard `stderr()` and `ci_wilson()` treat judge predictions as exact labels and produce overly narrow intervals when the human calibration slice is small. `rogan_gladen_ci` uses the Rogan and Gladen (1978) delta-method variance over `(n_eval, tp + fn, tn + fp)`, and `ppi_mean` combines evaluation-set variance with the variance of the calibration residuals (`y_cal - lambda * f_cal`) and uses a Student-*t* quantile for small calibration slices.

3. **Clustered intervals handle repeated epochs and shared documents.** When `cluster_key=None`, `clustered_bootstrap_ci` groups observations by `sample_id` so multi-epoch runs do not treat repeated evaluations of the same item as independent. When `cluster_key` is set, it groups by `sample_metadata[cluster_key]`. The Rogan-Gladen and PPI interval metrics also count repeated epochs of a sample as one cluster. With only one cluster the standard error can't be estimated, so it's reported as NaN.

4. **Zero observed errors still leave uncertainty.** If a judge makes no mistakes on 60 calibration examples, its true error rate may still be above zero. When a proportion is exactly 0 or 1, the variance uses `(x + 0.5) / (n + 1)` in place of `x / n`, so the interval keeps a positive width.

5. **Simulated coverage of the stratified 95% intervals.** The test suite simulates a judge with a 41.7% false-positive rate in one stratum (true prevalence 0.95) and 0% in the other (true prevalence 0.10). Each stratum has 150 evaluation samples and 120 calibration labels. Over 2,000 simulated evaluations, the pooled interval contained the true value 95.7% of the time for `stratified_rogan_gladen_estimate` and 93.9% for `stratified_ppi_estimate`. One shared Rogan-Gladen correction managed 40.5%.

   PPI intervals run narrow when calibration data is scarce. In separate 2,000-run simulations with 20 labels per stratum, the pooled PPI interval covered 92.7%, and setting `power_tuning=False` raised that to 95.5%. PPI intervals for a single stratum covered as little as 86% when its true prevalence was 0.97 with 100 labels. `clustered_bootstrap_ci` still returns a zero-width interval when every score is identical.

## Development

```bash
uv venv .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/pytest
.venv/bin/ruff check src tests examples
.venv/bin/mypy src tests examples
```

## License

MIT
