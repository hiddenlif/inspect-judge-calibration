"""Regression tests for defects found in v0.2.1."""

from __future__ import annotations

import math
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from inspect_ai import Task
from inspect_ai import eval as inspect_eval
from inspect_ai.dataset import Sample
from inspect_ai.log import EvalLog
from inspect_ai.scorer import (
    MetricProtocol,
    SampleScore,
    Score,
    Scorer,
    Target,
    mean,
    scorer,
)
from inspect_ai.solver import TaskState

from inspect_judge_calibration import (
    calibration_summary,
    clustered_bootstrap_ci,
    clustered_bootstrap_estimate,
    compare_eval_logs,
    judge_confusion_counts,
    mcnemar_exact,
    paired_clustered_bootstrap,
    ppi_estimate,
    ppi_mean,
    rogan_gladen_ci,
    rogan_gladen_ci_estimate,
)
from inspect_judge_calibration._stats import _norm_ppf, _t_ppf, _t_two_sided_p


@scorer(metrics=[mean()])
def metadata_scorer() -> Scorer:
    async def score(state: TaskState, target: Target) -> Score:
        value = state.metadata["value"]
        return Score(value=math.nan if value == "nan" else value)

    return score


def _log(values: list[object], groups: list[str] | None = None) -> EvalLog:
    samples = [
        Sample(
            id=f"q{i}",
            input="x",
            metadata={"value": v, "group": groups[i] if groups else "g"},
        )
        for i, v in enumerate(values)
    ]
    log = inspect_eval(
        Task(dataset=samples, scorer=metadata_scorer()),
        model="mockllm/model",
        log_dir=None,
        display="none",
    )[0]
    assert log.status == "success"
    return log


def _scores(
    values: list[float],
    ids: list[str | int | None],
    metadata: list[dict[str, object]] | None = None,
) -> list[SampleScore]:
    return [
        SampleScore(
            score=Score(value=v),
            sample_id=ids[i],
            sample_metadata=metadata[i] if metadata else {},
        )
        for i, v in enumerate(values)
    ]


@pytest.mark.parametrize("positives", [0, 10])
def test_rogan_gladen_ci_has_width_at_prevalence_zero_and_one(positives: int) -> None:
    # v0.2.1 returned se=0 and a zero-width interval from 10 samples and a perfect judge
    res = rogan_gladen_ci_estimate(positives, 10, tp=20, fn=0, tn=20, fp=0)
    assert res.prevalence == positives / 10
    assert res.se > 0.0
    assert 0.05 < res.ci_high - res.ci_low < 0.5


def test_rogan_gladen_ci_counts_error_of_perfect_calibration_slice() -> None:
    small = rogan_gladen_ci_estimate(50, 100, tp=5, fn=0, tn=5, fp=0)
    large = rogan_gladen_ci_estimate(50, 100, tp=5000, fn=0, tn=5000, fp=0)
    assert small.se > 1.5 * large.se


def test_rogan_gladen_ci_unchanged_away_from_boundary() -> None:
    res = rogan_gladen_ci_estimate(140, 200, tp=45, fn=5, tn=42, fp=8)
    p, se, sp = 0.7, 0.9, 0.84
    j = se + sp - 1.0
    theta = (p + sp - 1.0) / j
    var = p * (1 - p) / 200 + theta**2 * se * (1 - se) / 50 + (1 - theta) ** 2 * sp * (1 - sp) / 50
    assert res.se == pytest.approx(math.sqrt(var) / j, rel=1e-12)


@pytest.mark.parametrize("value", [math.nan, math.inf, -0.1])
def test_rogan_gladen_ci_rejects_bad_observed_rate_variance(value: float) -> None:
    with pytest.raises(ValueError, match="observed_rate_variance"):
        rogan_gladen_ci_estimate(5, 10, tp=9, fn=1, tn=9, fp=1, observed_rate_variance=value)


def test_ppi_has_width_when_all_binary_scores_agree() -> None:
    res = ppi_estimate([1.0] * 5, [1.0] * 5, [1.0] * 5, clip=True)
    assert res.estimate == 1.0
    assert res.se > 0.0
    assert res.ci_low < 1.0


def test_ppi_single_evaluation_sample_includes_evaluation_variance() -> None:
    # v0.2.1 set the evaluation variance to 0 for n_eval=1
    cal = [1.0, 0.0] * 200
    res = ppi_estimate([1.0], cal, cal, power_tuning=False)
    assert res.se == pytest.approx(0.5, abs=0.02)


def test_ppi_clip_rejects_scores_outside_unit_interval() -> None:
    # v0.2.1 returned estimate=1.0 for a 1 to 10 rubric because ppi_mean clips by default
    with pytest.raises(ValueError, match="clip=False"):
        ppi_mean([7, 8, 5, 6], [6, 8, 5, 7])
    metric_fn = cast(MetricProtocol, ppi_mean([7, 8, 5, 6], [6, 8, 5, 7], clip=False))
    out = metric_fn(_scores([7, 8, 6, 9], ["a", "b", "c", "d"]))
    assert isinstance(out, dict)
    assert 5.0 < float(cast(float, out["estimate"])) < 9.0


def test_ppi_mean_rejects_parameters_that_cannot_be_replayed() -> None:
    # NumPy arrays and integers were stored in the log as text or null
    with pytest.raises(TypeError, match="tolist"):
        ppi_mean(cast(list[float], np.array([1.0, 0.0])), [1.0, 0.0])
    with pytest.raises(TypeError, match="tolist"):
        ppi_mean([1.0, 0.0], cast(list[float], [np.int64(1), np.int64(0)]))


def test_repeating_epochs_does_not_shrink_intervals() -> None:
    values = [1.0] * 30 + [0.0] * 20
    ids: list[str | int | None] = [f"s{i}" for i in range(50)]
    cal = [1.0, 0.0, 1.0, 0.0, 1.0] * 20
    labels = [1.0, 0.0, 0.0, 0.0, 1.0] * 20
    for metric_fn in (rogan_gladen_ci(90, 10, 85, 15), ppi_mean(cal, labels)):
        call = cast(MetricProtocol, metric_fn)
        once = cast(dict[str, float], call(_scores(values, ids)))
        repeated = cast(dict[str, float], call(_scores(values * 5, ids * 5)))
        assert repeated["se"] == pytest.approx(once["se"], rel=0.02)


def test_single_cluster_interval_is_undefined() -> None:
    res = clustered_bootstrap_estimate([1.0, 0.0, 1.0], ["a"] * 3)
    assert res.mean == pytest.approx(2 / 3)
    assert math.isnan(res.se) and math.isnan(res.ci_low) and math.isnan(res.ci_high)

    paired = paired_clustered_bootstrap([1.0, 1.0], [0.0, 0.0], ["a", "a"])
    assert math.isnan(paired.se) and math.isnan(paired.ci_low) and math.isnan(paired.ci_high)
    assert paired.p_value == 1.0


def test_paired_p_value_with_identical_cluster_differences() -> None:
    # v0.2.1 reported p=0.0005 from two clusters
    res = paired_clustered_bootstrap([1.0, 1.0], [0.0, 0.0], ["a", "b"])
    assert res.p_value == 0.5


def test_paired_p_value_agrees_with_interval_for_few_clusters() -> None:
    # v0.2.1 rejected a true null in about 12% of runs with 5 clusters at p < 0.05
    rng = np.random.default_rng(1)
    trials = 600
    rejected = 0
    for seed in range(trials):
        diffs = rng.normal(size=5).tolist()
        res = paired_clustered_bootstrap(
            diffs, [0.0] * 5, list("abcde"), n_bootstrap=300, seed=seed
        )
        rejected += res.p_value < 0.05
        if res.p_value < 0.05:
            assert not res.ci_low <= 0.0 <= res.ci_high
    assert rejected / trials <= 0.075


def test_clusters_without_a_label() -> None:
    metric_fn = cast(MetricProtocol, clustered_bootstrap_ci("k", n_bootstrap=100))
    with pytest.raises(ValueError, match="missing cluster_key"):
        metric_fn(_scores([1, 0], ["a", "b"], [{"k": None}, {"k": "x"}]))

    # A missing sample_id used its position, which could equal another sample's id
    by_id = cast(MetricProtocol, clustered_bootstrap_ci(n_bootstrap=100))
    out = cast(dict[str, float], by_id(_scores([1, 0, 1], [1, None, 3])))
    assert out["n_clusters"] == 3.0


def test_mcnemar_with_more_than_a_thousand_discordant_pairs() -> None:
    # v0.2.1 raised OverflowError
    balanced = mcnemar_exact([1] * 600 + [0] * 600, [0] * 600 + [1] * 600)
    assert balanced.p_value == 1.0
    lopsided = mcnemar_exact([1] * 700 + [0] * 500, [0] * 700 + [1] * 500)
    # Same binomial tail summed from log-gamma terms
    log_total = math.lgamma(1201) - 1200 * math.log(2)
    tail = math.fsum(
        math.exp(log_total - math.lgamma(i + 1) - math.lgamma(1201 - i)) for i in range(501)
    )
    assert lopsided.p_value == pytest.approx(2 * tail, rel=1e-9)


def test_numpy_integer_and_bool_labels() -> None:
    preds = cast(list[int], np.array([1, 0, 1, 0]))
    labels = cast(list[int], np.array([True, False, False, False]))
    counts = judge_confusion_counts(preds, labels)
    assert (counts.tp, counts.fn, counts.tn, counts.fp) == (1, 0, 2, 1)
    assert mcnemar_exact(preds, labels).a_only == 1
    with pytest.raises(ValueError, match="binary"):
        judge_confusion_counts(cast(list[int], np.array([2])), [1])


def test_kappa_is_undefined_for_one_class() -> None:
    summary = calibration_summary([1, 1, 1], [1, 1, 1])
    assert summary.cohen_kappa is None
    assert summary.specificity is None


def test_compare_eval_logs_skips_unscored_samples() -> None:
    cmp = compare_eval_logs(_log([1, 0, 1, 1]), _log([1, 0, 0, "nan"]), n_bootstrap=100)
    assert cmp.n_matched_pairs == 3
    assert cmp.n_unmatched_a == 1
    assert cmp.n_unmatched_b == 0


def test_compare_eval_logs_rejects_inconsistent_logs() -> None:
    log = _log([1, 0], ["x", "y"])
    with pytest.raises(ValueError, match="in log_b"):
        compare_eval_logs(log, _log([1, 0], ["y", "x"]), cluster_key="group", n_bootstrap=100)
    with pytest.raises(ValueError, match="no samples scored by 'other'"):
        compare_eval_logs(log, log, scorer_name="other")
    assert log.samples is not None
    duplicated = log.model_copy(update={"samples": [*log.samples, log.samples[0]]})
    with pytest.raises(ValueError, match="duplicate"):
        compare_eval_logs(duplicated, log, n_bootstrap=100)


def test_student_t_quantile_and_tail_probability() -> None:
    # Reference values from standard t tables
    assert _t_ppf(0.975, 1) == pytest.approx(12.7062047, rel=1e-7)
    assert _t_ppf(0.975, 5) == pytest.approx(2.5705818, rel=1e-7)
    assert _t_ppf(0.975, 1_000_000) == pytest.approx(_norm_ppf(0.975), rel=1e-5)
    assert _t_ppf(0.975, math.inf) == _norm_ppf(0.975)
    assert _t_two_sided_p(-2.5705818, 5) == pytest.approx(0.05, rel=1e-6)


def test_declared_inspect_version_supports_unreduced_metrics() -> None:
    # v0.2.1 declared inspect-ai>=0.3.100, where importing this package raised TypeError.
    # metric(scores=...) first appears in 0.3.241.
    pyproject = (Path(__file__).parent.parent / "pyproject.toml").read_text(encoding="utf-8")
    assert '"inspect-ai>=0.3.241"' in pyproject
