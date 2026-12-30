"""Integration tests for Inspect AI @metric contracts, registry, and log recomputation."""

from __future__ import annotations

import importlib.metadata
from collections.abc import Sequence
from typing import cast

import pytest
from inspect_ai import Task
from inspect_ai import eval as inspect_eval
from inspect_ai._util.registry import registry_lookup
from inspect_ai.dataset import Sample
from inspect_ai.log import recompute_metrics
from inspect_ai.scorer import (
    CORRECT,
    INCORRECT,
    NOANSWER,
    PARTIAL,
    Metric,
    MetricProtocol,
    SampleScore,
    Score,
    Value,
    match,
)

from inspect_judge_calibration import (
    clustered_bootstrap_ci,
    ppi_mean,
    rogan_gladen,
    rogan_gladen_ci,
)


def _sample_scores(
    values: Sequence[object],
    cluster_ids: Sequence[str] | None = None,
) -> list[SampleScore]:
    out: list[SampleScore] = []
    for i, val in enumerate(values):
        meta = {"family": cluster_ids[i]} if cluster_ids is not None else {}
        out.append(
            SampleScore(
                score=Score(value=val),  # type: ignore[arg-type]
                sample_id=f"s-{i}",
                sample_metadata=meta,
            )
        )
    return out


def _call(metric_fn: Metric, scores: list[SampleScore]) -> Value:
    return cast(MetricProtocol, metric_fn)(scores)


def test_rogan_gladen_metric_accepts_binary_and_rejects_nonbinary() -> None:
    m = rogan_gladen(sensitivity=0.90, specificity=0.85)
    scores = _sample_scores([CORRECT] * 7 + [INCORRECT] * 3)
    assert _call(m, scores) == pytest.approx((0.70 + 0.85 - 1.0) / 0.75)

    numeric_scores = _sample_scores([1, 1, 1, 1, 1, 1, 1, 0, 0, 0])
    assert _call(m, numeric_scores) == pytest.approx((0.70 + 0.85 - 1.0) / 0.75)

    # Empty score list follows Inspect's accuracy() convention
    assert _call(m, []) == 0.0

    for bad_value in [PARTIAL, NOANSWER, 0.5, 2, "yes", {"a": 1}, [1]]:
        with pytest.raises(ValueError):
            _call(m, _sample_scores([bad_value]))


def test_rogan_gladen_ci_metric_returns_expected_keys() -> None:
    m = rogan_gladen_ci(tp=45, fn=5, tn=42, fp=8, confidence=0.95)
    out = _call(m, _sample_scores([CORRECT] * 14 + [INCORRECT] * 6))
    assert isinstance(out, dict)
    assert set(out.keys()) == {
        "prevalence",
        "se",
        "ci_low",
        "ci_high",
        "observed_rate",
        "sensitivity",
        "specificity",
    }
    assert out["observed_rate"] == pytest.approx(0.70)
    assert out["sensitivity"] == pytest.approx(0.90)
    assert out["specificity"] == pytest.approx(0.84)
    assert float(out["ci_low"]) <= float(out["prevalence"]) <= float(out["ci_high"])


def test_ppi_mean_metric_works_on_inspect_scores() -> None:
    m = ppi_mean(
        cal_predictions=[1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0],
        cal_labels=[1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        confidence=0.95,
        power_tuning=True,
        clip=True,
    )
    out = _call(m, _sample_scores([CORRECT] * 6 + [INCORRECT] * 4))
    assert isinstance(out, dict)
    assert out["naive_mean"] == pytest.approx(0.60)
    assert float(out["estimate"]) < float(out["naive_mean"])
    assert 0.0 <= float(out["ci_low"]) <= float(out["estimate"]) <= float(out["ci_high"]) <= 1.0


def test_clustered_bootstrap_metric_by_metadata_key_and_missing_key() -> None:
    m = clustered_bootstrap_ci(cluster_key="family", n_bootstrap=500, seed=123)
    scores = _sample_scores(
        [CORRECT, CORRECT, INCORRECT, INCORRECT, CORRECT, INCORRECT],
        cluster_ids=["fam-a", "fam-a", "fam-b", "fam-b", "fam-c", "fam-c"],
    )
    out = _call(m, scores)
    assert isinstance(out, dict)
    assert out["n_clusters"] == 3.0
    assert out["mean"] == pytest.approx(0.5)
    assert float(out["ci_low"]) <= float(out["mean"]) <= float(out["ci_high"])

    with pytest.raises(ValueError, match="missing cluster_key"):
        _call(m, _sample_scores([CORRECT]))


def test_inspect_eval_and_recompute_metrics_roundtrip() -> None:
    """Run a real Inspect eval and verify recompute_metrics() reproduces all metrics."""
    samples = [
        Sample(
            input=f"q-{i}",
            target="Default output from mockllm/model.",
            metadata={"grp": f"g-{i // 2}"},
        )
        if i % 2 == 0
        else Sample(input=f"q-{i}", target="something else", metadata={"grp": f"g-{i // 2}"})
        for i in range(8)
    ]

    task = Task(
        dataset=samples,
        scorer=match(),
        metrics=[
            rogan_gladen(sensitivity=0.90, specificity=0.85),
            rogan_gladen_ci(tp=45, fn=5, tn=42, fp=8),
            ppi_mean(
                cal_predictions=[1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
                cal_labels=[1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            ),
            clustered_bootstrap_ci(cluster_key="grp", n_bootstrap=500, seed=7),
        ],
    )

    logs = inspect_eval(task, model="mockllm/model", log_dir=None, display="none")
    assert len(logs) == 1
    log = logs[0]
    assert log.results is not None
    assert len(log.results.scores) == 1

    original_metrics = {
        name: metric_obj.value
        for name, metric_obj in log.results.scores[0].metrics.items()
    }
    assert any("rogan_gladen" in name for name in original_metrics)
    assert "prevalence" in original_metrics
    assert "estimate" in original_metrics
    assert "n_clusters" in original_metrics

    # Recompute metrics from serialized EvalLog and verify exact deterministic agreement
    recomputed_log = log.model_copy(deep=True)
    recompute_metrics(recomputed_log)
    assert recomputed_log.results is not None
    recomputed_metrics = {
        name: metric_obj.value
        for name, metric_obj in recomputed_log.results.scores[0].metrics.items()
    }

    assert recomputed_metrics.keys() == original_metrics.keys()
    for name, value in original_metrics.items():
        assert recomputed_metrics[name] == pytest.approx(value, rel=1e-12, abs=1e-12)


def test_entry_point_and_multi_epoch_sample_clustering() -> None:
    """Verify Inspect AI setuptools entry point and default per-sample clustering across epochs."""
    eps = importlib.metadata.entry_points(group="inspect_ai")
    assert any(ep.name == "inspect_judge_calibration" for ep in eps)

    for metric_name in ("rogan_gladen", "rogan_gladen_ci", "ppi_mean", "clustered_bootstrap_ci"):
        assert registry_lookup("metric", f"inspect_judge_calibration/{metric_name}") is not None

    samples = [
        Sample(id=f"item-{i}", input=f"q-{i}", target="Default output from mockllm/model.")
        if i % 2 == 0
        else Sample(id=f"item-{i}", input=f"q-{i}", target="wrong")
        for i in range(6)
    ]
    task = Task(
        dataset=samples,
        scorer=match(),
        metrics=[clustered_bootstrap_ci(cluster_key=None, n_bootstrap=400, seed=11)],
    )
    logs = inspect_eval(task, model="mockllm/model", epochs=2, log_dir=None, display="none")
    assert logs[0].results is not None
    metrics_out = {m: obj.value for m, obj in logs[0].results.scores[0].metrics.items()}
    # 6 samples x 2 epochs = 12 observations clustered into 6 sample_id clusters
    assert metrics_out["n_clusters"] == pytest.approx(6.0)

