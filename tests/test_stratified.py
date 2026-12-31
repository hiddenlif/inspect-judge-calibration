"""Tests for stratified judge calibration: values, errors, coverage, and log replay."""

from __future__ import annotations

import math
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from inspect_ai import Task
from inspect_ai import eval as inspect_eval
from inspect_ai._util.registry import registry_lookup
from inspect_ai.dataset import Sample
from inspect_ai.log import EvalLog, read_eval_log, recompute_metrics, write_eval_log
from inspect_ai.scorer import MetricProtocol, SampleScore, Score, match

from inspect_judge_calibration import (
    judge_confusion_counts,
    ppi_estimate,
    rogan_gladen_ci_estimate,
    stratified_ppi_estimate,
    stratified_ppi_mean,
    stratified_rogan_gladen,
    stratified_rogan_gladen_estimate,
)

COUNTS = {
    "a": {"tp": 45, "fn": 5, "tn": 30, "fp": 20},
    "b": {"tp": 40, "fn": 10, "tn": 50, "fp": 0},
}
PAIRS = {
    "a": {"predictions": [1.0, 1.0, 1.0, 0.0, 1.0, 0.0], "labels": [1.0, 0.0, 1.0, 0.0, 1.0, 0.0]},
    "b": {"predictions": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0], "labels": [1.0, 1.0, 0.0, 0.0, 1.0, 0.0]},
}
MOCK_OUTPUT = "Default output from mockllm/model."


def _scores(values: list[object], strata: list[object]) -> list[SampleScore]:
    return [
        SampleScore(
            score=Score(value=v),  # type: ignore[arg-type]
            sample_id=f"s{i}",
            sample_metadata={"family": strata[i]},
        )
        for i, v in enumerate(values)
    ]


def test_pooled_rogan_gladen_is_weighted_sum_of_strata() -> None:
    preds = [1] * 60 + [0] * 40 + [1] * 10 + [0] * 40
    strata = ["a"] * 100 + ["b"] * 50
    res = stratified_rogan_gladen_estimate(preds, strata, COUNTS)
    a = rogan_gladen_ci_estimate(60, 100, **COUNTS["a"])  # type: ignore[arg-type]
    b = rogan_gladen_ci_estimate(10, 50, **COUNTS["b"])  # type: ignore[arg-type]

    assert [p.stratum for p in res.strata] == ["a", "b"]
    assert (res.strata[0].estimate, res.strata[0].se) == (a.prevalence, a.se)
    assert (res.strata[1].ci_low, res.strata[1].ci_high) == (b.ci_low, b.ci_high)
    assert res.estimate == pytest.approx((2 * a.prevalence + b.prevalence) / 3)
    assert res.variance == pytest.approx((4 * a.se**2 + b.se**2) / 9)
    assert res.se == pytest.approx(math.sqrt(res.variance))
    assert res.ci_high - res.ci_low == pytest.approx(2 * 1.959964 * res.se, rel=1e-6)


def test_target_weights_replace_evaluation_shares() -> None:
    preds = [1] * 60 + [0] * 40 + [1] * 10 + [0] * 40
    strata = ["a"] * 100 + ["b"] * 50
    res = stratified_rogan_gladen_estimate(preds, strata, COUNTS, weights={"a": 1, "b": 3})
    assert [p.weight for p in res.strata] == [0.25, 0.75]
    expected = 0.25 * res.strata[0].estimate + 0.75 * res.strata[1].estimate
    assert res.estimate == pytest.approx(expected)


def test_one_stratum_matches_unstratified_estimators() -> None:
    preds = [1, 0, 1, 1, 0, 1, 0, 1]
    rg = stratified_rogan_gladen_estimate(preds, ["a"] * 8, {"a": COUNTS["a"]})
    plain = rogan_gladen_ci_estimate(5, 8, **COUNTS["a"])  # type: ignore[arg-type]
    assert (rg.estimate, rg.ci_low, rg.ci_high) == pytest.approx(
        (plain.prevalence, plain.ci_low, plain.ci_high)
    )

    cal = PAIRS["a"]
    ppi = stratified_ppi_estimate(preds, ["a"] * 8, {"a": cal})
    ref = ppi_estimate(preds, cal["predictions"], cal["labels"])
    assert (ppi.estimate, ppi.se, ppi.ci_low, ppi.ci_high) == pytest.approx(
        (ref.estimate, ref.se, ref.ci_low, ref.ci_high)
    )


def test_strata_without_evaluation_samples_are_listed() -> None:
    res = stratified_rogan_gladen_estimate([1, 0, 1], ["a"] * 3, COUNTS)
    assert res.unused_strata == ("b",)
    assert [p.stratum for p in res.strata] == ["a"]


def test_random_inputs_keep_basic_properties() -> None:
    rng = np.random.default_rng(3)
    for _ in range(150):
        k = int(rng.integers(1, 5))
        n = int(rng.integers(k, 80))
        strata = [f"s{i % k}" for i in range(n)]
        preds = rng.integers(0, 2, size=n).tolist()
        counts: dict[str, dict[str, int]] = {}
        pairs: dict[str, dict[str, list[float]]] = {}
        for i in range(k):
            tp, tn = (int(x) for x in rng.integers(12, 21, size=2))
            counts[f"s{i}"] = {"tp": tp, "fn": 20 - tp, "tn": tn, "fp": 20 - tn}
            m = int(rng.integers(2, 30))
            pairs[f"s{i}"] = {
                "predictions": rng.integers(0, 2, size=m).astype(float).tolist(),
                "labels": rng.integers(0, 2, size=m).astype(float).tolist(),
            }
        order = rng.permutation(n)
        for res, shuffled in (
            (
                stratified_rogan_gladen_estimate(preds, strata, counts),
                stratified_rogan_gladen_estimate(
                    [preds[i] for i in order], [strata[i] for i in order], counts
                ),
            ),
            (
                stratified_ppi_estimate(preds, strata, pairs, clip=True),
                stratified_ppi_estimate(
                    [preds[i] for i in order], [strata[i] for i in order], pairs, clip=True
                ),
            ),
        ):
            assert 0.0 <= res.ci_low <= res.estimate <= res.ci_high <= 1.0
            assert res.se > 0.0 and math.isfinite(res.se)
            assert sum(p.weight for p in res.strata) == pytest.approx(1.0)
            assert sum(p.n_eval for p in res.strata) == n
            assert (shuffled.estimate, shuffled.se) == pytest.approx((res.estimate, res.se))


@pytest.mark.parametrize("value", [0, 1])
def test_extreme_outcomes_keep_a_positive_width(value: int) -> None:
    preds = [value] * 20
    strata = ["a", "b"] * 10
    perfect = {"tp": 10, "fn": 0, "tn": 10, "fp": 0}
    rg = stratified_rogan_gladen_estimate(preds, strata, {"a": perfect, "b": perfect})
    pair = {"predictions": [1.0, 0.0] * 5, "labels": [1.0, 0.0] * 5}
    ppi = stratified_ppi_estimate(preds, strata, {"a": pair, "b": pair}, clip=True)
    for res in (rg, ppi):
        assert res.estimate == pytest.approx(value, abs=0.2)
        assert res.ci_high > res.ci_low


def test_missing_strata_raise() -> None:
    with pytest.raises(ValueError, match=r"No calibration was given for strata \['c'\]"):
        stratified_rogan_gladen_estimate([1, 0], ["a", "c"], COUNTS)
    with pytest.raises(ValueError, match=r"No calibration was given for strata \['c'\]"):
        stratified_ppi_estimate([1, 0], ["a", "c"], PAIRS)
    with pytest.raises(ValueError, match="No weight was given"):
        stratified_rogan_gladen_estimate([1, 0], ["a", "b"], COUNTS, weights={"a": 1.0})
    with pytest.raises(ValueError, match="positive weight but no evaluation samples"):
        stratified_rogan_gladen_estimate([1, 0], ["a", "a"], COUNTS, weights={"a": 1, "b": 1})
    with pytest.raises(ValueError, match="at least one evaluation sample"):
        stratified_rogan_gladen_estimate([], [], COUNTS)


@pytest.mark.parametrize(
    "bad",
    [
        {"tp": 0, "fn": 0, "tn": 5, "fp": 5},
        {"tp": 5, "fn": 5, "tn": 0, "fp": 0},
        {"tp": 5, "fn": 5, "tn": 5, "fp": 5},
        {"tp": 2, "fn": 8, "tn": 5, "fp": 5},
        {"tp": -1, "fn": 5, "tn": 5, "fp": 5},
        {"tp": 5, "fn": 5, "tn": 5},
    ],
)
def test_unusable_rogan_gladen_slice_raises_at_construction(bad: dict[str, int]) -> None:
    with pytest.raises(ValueError, match="stratum 'bad'"):
        stratified_rogan_gladen("family", {"a": COUNTS["a"], "bad": bad})


@pytest.mark.parametrize(
    "bad",
    [
        {"predictions": [], "labels": []},
        {"predictions": [1.0], "labels": [1.0]},
        {"predictions": [1.0, 0.0], "labels": [1.0]},
        {"predictions": [math.nan, 0.0], "labels": [1.0, 0.0]},
        {"predictions": [math.inf, 0.0], "labels": [1.0, 0.0]},
        {"predictions": [0.2, 0.4, 0.9], "labels": [0.2, 0.4, 0.9]},
        {"predictions": [0.2, 0.4, 0.9], "labels": [0.5, 0.5, 0.5]},
        {"predictions": [3.0, 4.0, 2.0], "labels": [3.0, 5.0, 1.0]},
        {"predictions": [1.0, 0.0]},
    ],
)
def test_unusable_ppi_slice_raises_at_construction(bad: dict[str, list[float]]) -> None:
    with pytest.raises(ValueError, match="stratum 'bad'"):
        stratified_ppi_mean("family", {"a": PAIRS["a"], "bad": bad})


def test_other_invalid_arguments() -> None:
    with pytest.raises(ValueError, match="at least one stratum"):
        stratified_rogan_gladen("family", {})
    with pytest.raises(TypeError, match="keys must be strings"):
        stratified_rogan_gladen("family", cast(dict[str, dict[str, int]], {1: COUNTS["a"]}))
    with pytest.raises(ValueError, match="group_key"):
        stratified_rogan_gladen("", COUNTS)
    with pytest.raises(TypeError, match="tolist"):
        stratified_ppi_mean(
            "family",
            {
                "a": {
                    "predictions": cast(list[float], np.array([1.0, 0.0])),
                    "labels": [1.0, 0.0],
                }
            },
        )
    for weights in ({"a": -1.0, "b": 2.0}, {"a": 0.0, "b": 0.0}, {"a": math.nan, "b": 1.0}):
        with pytest.raises(ValueError, match="weight"):
            stratified_rogan_gladen("family", COUNTS, weights=weights)
    with pytest.raises(ValueError, match="more than one stratum"):
        stratified_rogan_gladen_estimate([1, 0], ["a", "b"], COUNTS, eval_cluster_ids=["x", "x"])
    with pytest.raises(ValueError, match="equal length"):
        stratified_rogan_gladen_estimate([1, 0], ["a"], COUNTS)


def test_metrics_report_nan_without_scores() -> None:
    for metric_fn in (
        stratified_rogan_gladen("family", COUNTS),
        stratified_ppi_mean("family", PAIRS),
    ):
        out = cast(dict[str, float], cast(MetricProtocol, metric_fn)([]))
        assert out.pop("n_strata") == 0.0
        assert len(out) == 6
        assert all(math.isnan(v) for v in out.values())


def test_metric_rejects_bad_samples() -> None:
    rg = cast(MetricProtocol, stratified_rogan_gladen("family", COUNTS))
    for bad in ("P", "N", 0.5, {"x": 1}, [1]):
        with pytest.raises(ValueError):
            rg(_scores([bad], ["a"]))
    for stratum in (None, ["a"]):
        with pytest.raises(ValueError, match="group_key"):
            rg(_scores([1], [stratum]))
    with pytest.raises(ValueError, match="No calibration"):
        rg(_scores([1], ["unknown"]))


def _coverage(n_trials: int, seed: int) -> tuple[float, float, float]:
    """Share of 95% intervals holding the true mean: RG, PPI, and one shared RG correction."""
    # (prevalence, sensitivity, specificity, evaluation size, calibration size per class)
    design = {"a": (0.95, 0.95, 0.583, 150, 60), "b": (0.10, 0.90, 1.0, 150, 60)}
    truth = sum(d[0] * d[3] for d in design.values()) / sum(d[3] for d in design.values())
    rng = np.random.default_rng(seed)
    hits = [0, 0, 0]

    def judge(y: np.ndarray, se: float, sp: float) -> np.ndarray:
        return np.where(y == 1, rng.random(y.size) < se, rng.random(y.size) >= sp).astype(int)

    for _ in range(n_trials):
        preds: list[int] = []
        strata: list[str] = []
        counts: dict[str, dict[str, int]] = {}
        pairs: dict[str, dict[str, list[float]]] = {}
        for name, (theta, se, sp, n, m) in design.items():
            preds += judge(rng.binomial(1, theta, n), se, sp).tolist()
            strata += [name] * n
            gold = np.repeat([1, 0], m)
            c = judge_confusion_counts(judge(gold, se, sp).tolist(), gold.tolist())
            counts[name] = {"tp": c.tp, "fn": c.fn, "tn": c.tn, "fp": c.fp}
            y_cal = rng.binomial(1, theta, 2 * m)
            pairs[name] = {
                "predictions": judge(y_cal, se, sp).astype(float).tolist(),
                "labels": y_cal.astype(float).tolist(),
            }
        shared = {key: counts["a"][key] + counts["b"][key] for key in counts["a"]}
        rg = stratified_rogan_gladen_estimate(preds, strata, counts)
        ppi = stratified_ppi_estimate(preds, strata, pairs, clip=True)
        one = rogan_gladen_ci_estimate(sum(preds), len(preds), **shared)  # type: ignore[arg-type]
        intervals = [(r.ci_low, r.ci_high) for r in (rg, ppi)] + [(one.ci_low, one.ci_high)]
        for i, (low, high) in enumerate(intervals):
            hits[i] += low <= truth <= high
    return hits[0] / n_trials, hits[1] / n_trials, hits[2] / n_trials


def test_coverage_with_different_error_rates_per_stratum() -> None:
    # The judge's false-positive rate is 41.7% in stratum a and 0% in stratum b
    rg, ppi, shared = _coverage(2000, seed=2026)
    print(f"coverage over 2000 trials: RG {rg:.4f}, PPI {ppi:.4f}, shared RG {shared:.4f}")
    assert rg >= 0.93
    assert ppi >= 0.93
    assert shared < 0.90


def _metric_values(log: EvalLog) -> dict[str, float]:
    assert log.results is not None
    return {name: float(m.value) for name, m in log.results.scores[0].metrics.items()}


@pytest.mark.parametrize("suffix", ["eval", "json"])
def test_eval_and_recompute_round_trip_through_a_log_file(tmp_path: Path, suffix: str) -> None:
    samples = [
        Sample(
            id=f"q{i}",
            input=f"q{i}",
            target=MOCK_OUTPUT if i % 3 else "other",
            metadata={"family": "a" if i < 7 else "b"},
        )
        for i in range(12)
    ]
    task = Task(
        dataset=samples,
        scorer=match(),
        metrics=[
            stratified_rogan_gladen("family", COUNTS, weights={"a": 0.5, "b": 0.5}),
            stratified_ppi_mean("family", PAIRS),
        ],
    )
    log = inspect_eval(task, model="mockllm/model", epochs=2, log_dir=None, display="none")[0]
    assert log.status == "success"
    original = _metric_values(log)
    assert {"prevalence", "prevalence[a]", "ci_high[b]", "estimate", "estimate[b]"} <= set(original)
    assert original["n_eval[a]"] == 14.0
    assert original["weight[a]"] == 0.5

    path = str(tmp_path / f"log.{suffix}")
    write_eval_log(log, path)
    replayed = read_eval_log(path)
    recompute_metrics(replayed)
    assert _metric_values(replayed) == pytest.approx(original, rel=1e-12, abs=1e-12)


def test_new_metrics_are_registered() -> None:
    for name in ("stratified_rogan_gladen", "stratified_ppi_mean"):
        assert registry_lookup("metric", f"inspect_judge_calibration/{name}") is not None
