"""Unit and Monte Carlo coverage tests for inspect_judge_calibration._stats."""

from __future__ import annotations

import math

import numpy as np
import pytest

from inspect_judge_calibration import (
    calibration_summary,
    clustered_bootstrap_estimate,
    judge_confusion_counts,
    ppi_estimate,
    rogan_gladen_ci_estimate,
    rogan_gladen_point,
)


def test_judge_confusion_counts_and_summary() -> None:
    preds = [1, 1, 1, 1, 0, 1, 0, 0, 0, 0]
    gold = [1, 1, 1, 0, 1, 0, 0, 0, 0, 0]
    counts = judge_confusion_counts(preds, gold)
    assert (counts.tp, counts.fn, counts.tn, counts.fp) == (3, 1, 4, 2)
    assert counts.n_positive == 4
    assert counts.n_negative == 6
    assert counts.total == 10

    summary = calibration_summary(preds, gold)
    assert summary.sensitivity == pytest.approx(0.75)
    assert summary.specificity == pytest.approx(4 / 6)
    assert summary.youden_j == pytest.approx(0.75 + 4 / 6 - 1.0)
    assert summary.cohen_kappa is not None
    assert 0.3 < summary.cohen_kappa < 0.5


def test_rogan_gladen_worked_example_and_clipping() -> None:
    # Worked example: p_hat=0.70, Se=0.90, Sp=0.85 => (0.70 + 0.85 - 1) / 0.75 = 0.733333...
    est = rogan_gladen_point(0.70, sensitivity=0.90, specificity=0.85)
    assert est == pytest.approx(0.55 / 0.75, rel=1e-12)

    # Raw negative estimate when observed_rate < 1 - specificity
    raw_neg = rogan_gladen_point(0.05, sensitivity=0.90, specificity=0.85, clip=False)
    assert raw_neg < 0.0
    assert rogan_gladen_point(0.05, sensitivity=0.90, specificity=0.85, clip=True) == 0.0

    # Raw estimate > 1 when observed_rate > sensitivity
    raw_hi = rogan_gladen_point(0.95, sensitivity=0.90, specificity=0.85, clip=False)
    assert raw_hi > 1.0
    assert rogan_gladen_point(0.95, sensitivity=0.90, specificity=0.85, clip=True) == 1.0


def test_rogan_gladen_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="sensitivity \\+ specificity - 1"):
        rogan_gladen_point(0.5, sensitivity=0.5, specificity=0.5)
    with pytest.raises(ValueError, match="sensitivity \\+ specificity - 1"):
        rogan_gladen_point(0.5, sensitivity=0.4, specificity=0.5)
    with pytest.raises(ValueError, match="sensitivity"):
        rogan_gladen_point(0.5, sensitivity=math.nan, specificity=0.9)
    with pytest.raises(ValueError, match="specificity"):
        rogan_gladen_point(0.5, sensitivity=0.9, specificity=1.2)


def test_rogan_gladen_ci_propagates_calibration_uncertainty() -> None:
    # Identical Se=0.90, Sp=0.85, observed=140/200, but 10x smaller calibration slice => wider CI
    small_cal = rogan_gladen_ci_estimate(140, 200, tp=18, fn=2, tn=17, fp=3)
    large_cal = rogan_gladen_ci_estimate(140, 200, tp=180, fn=20, tn=170, fp=30)

    assert small_cal.prevalence == pytest.approx(large_cal.prevalence)
    assert small_cal.se > large_cal.se
    assert (small_cal.ci_high - small_cal.ci_low) > (large_cal.ci_high - large_cal.ci_low)


def test_rogan_gladen_ci_empirical_coverage() -> None:
    rng = np.random.default_rng(2026)
    true_theta = 0.60
    se_true = 0.90
    sp_true = 0.85
    n_eval = 300
    n_cal_pos = 120
    n_cal_neg = 120
    trials = 400
    hits = 0

    for _ in range(trials):
        y_eval = rng.binomial(1, true_theta, size=n_eval)
        f_eval = np.where(
            y_eval == 1,
            rng.binomial(1, se_true, size=n_eval),
            rng.binomial(1, 1.0 - sp_true, size=n_eval),
        )
        tp = int(rng.binomial(n_cal_pos, se_true))
        tn = int(rng.binomial(n_cal_neg, sp_true))
        res = rogan_gladen_ci_estimate(
            int(f_eval.sum()),
            n_eval,
            tp=tp,
            fn=n_cal_pos - tp,
            tn=tn,
            fp=n_cal_neg - tn,
            confidence=0.95,
        )
        if res.ci_low <= true_theta <= res.ci_high:
            hits += 1

    assert hits / trials >= 0.93


def test_ppi_estimate_beats_naive_ci_under_biased_judge() -> None:
    rng = np.random.default_rng(7)
    true_theta = 0.55
    judge_tpr = 0.92
    judge_fpr = 0.30  # Biased judge inflates naive mean by ~+9 percentage points
    trials = 300
    naive_hits = 0
    ppi_hits = 0

    for _ in range(trials):
        y_eval = rng.binomial(1, true_theta, size=250)
        f_eval = np.where(
            y_eval == 1,
            rng.binomial(1, judge_tpr, size=250),
            rng.binomial(1, judge_fpr, size=250),
        )
        y_cal = rng.binomial(1, true_theta, size=80)
        f_cal = np.where(
            y_cal == 1,
            rng.binomial(1, judge_tpr, size=80),
            rng.binomial(1, judge_fpr, size=80),
        )
        res = ppi_estimate(
            f_eval.tolist(),
            f_cal.tolist(),
            y_cal.tolist(),
            confidence=0.95,
            power_tuning=True,
            clip=True,
        )
        if res.ci_low <= true_theta <= res.ci_high:
            ppi_hits += 1

        naive_mean = float(np.mean(f_eval))
        naive_se = float(np.std(f_eval, ddof=1) / math.sqrt(len(f_eval)))
        if naive_mean - 1.96 * naive_se <= true_theta <= naive_mean + 1.96 * naive_se:
            naive_hits += 1

    assert ppi_hits / trials >= 0.92
    assert ppi_hits > naive_hits + 50


def test_ppi_power_tuning_false_sets_lambda_one() -> None:
    res = ppi_estimate(
        [1.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        [1.0, 1.0, 0.0, 0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        power_tuning=False,
    )
    assert res.lambda_hat == 1.0
    assert res.raw_estimate == pytest.approx(res.naive_mean + res.rectifier)


def test_clustered_bootstrap_wider_for_correlated_clusters() -> None:
    # 12 clusters of 5 identical observations vs 60 independent singletons with the same values
    values = [1.0] * 30 + [0.0] * 30
    correlated_clusters = [f"doc-{i // 5}" for i in range(60)]
    independent_clusters = [f"item-{i}" for i in range(60)]

    res_corr = clustered_bootstrap_estimate(values, correlated_clusters, n_bootstrap=2000, seed=42)
    res_ind = clustered_bootstrap_estimate(values, independent_clusters, n_bootstrap=2000, seed=42)

    assert res_corr.n_clusters == 12
    assert res_ind.n_clusters == 60
    assert res_corr.mean == pytest.approx(0.5)
    assert res_corr.se > res_ind.se * 1.8
    assert (res_corr.ci_high - res_corr.ci_low) > (res_ind.ci_high - res_ind.ci_low) * 1.8
