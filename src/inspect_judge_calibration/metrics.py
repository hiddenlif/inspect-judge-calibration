"""Inspect AI @metric definitions for calibrated LLM-as-judge evaluation."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from inspect_ai.scorer import (
    CORRECT,
    INCORRECT,
    MetricProtocol,
    SampleScore,
    Value,
    metric,
)

from inspect_judge_calibration._stats import (
    _observed_rate_variance,
    _validate_confidence,
    _validate_min_youden,
    _validate_non_negative_int,
    _validate_unit_probability,
    clustered_bootstrap_estimate,
    ppi_estimate,
    rogan_gladen_ci_estimate,
    rogan_gladen_point,
)
from inspect_judge_calibration._stratified import (
    StratifiedResult,
    _validate_ppi_calibration,
    _validate_rogan_gladen_calibration,
    _validate_stratum_weights,
    stratified_ppi_estimate,
    stratified_rogan_gladen_estimate,
)


def _extract_strict_binary(value: Value) -> int:
    """Extract a strict binary 0/1 outcome from an Inspect Score value.

    Accepts CORRECT ("C"), INCORRECT ("I"), bool, and exact numeric 0/1.
    Rejects PARTIAL ("P"), NOANSWER ("N"), non-binary numbers, strings, and
    container values rather than silently mapping them to 0.
    """
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, str):
        if value == CORRECT:
            return 1
        if value == INCORRECT:
            return 0
        raise ValueError(
            f"Expected binary Inspect score ('{CORRECT}', '{INCORRECT}', 0, or 1), got {value!r}"
        )
    if isinstance(value, int):
        if value in (0, 1):
            return value
        raise ValueError(f"Expected binary score 0 or 1, got integer {value!r}")
    if isinstance(value, float):
        if math.isfinite(value) and value in (0.0, 1.0):
            return int(value)
        raise ValueError(f"Expected binary score 0.0 or 1.0, got float {value!r}")
    raise ValueError(
        f"Expected scalar binary score ('{CORRECT}', '{INCORRECT}', 0, or 1), "
        f"got {type(value).__name__}: {value!r}"
    )


def _extract_numeric_score(value: Value) -> float:
    """Extract a finite scalar numeric score from an Inspect Score value.

    Maps CORRECT ("C") -> 1.0, INCORRECT ("I") -> 0.0, bool -> 0.0/1.0,
    and finite int/float directly. Rejects PARTIAL, NOANSWER, arbitrary strings,
    NaN/Inf, and container values.
    """
    if isinstance(value, bool):
        return float(int(value))
    if isinstance(value, str):
        if value == CORRECT:
            return 1.0
        if value == INCORRECT:
            return 0.0
        raise ValueError(
            f"Unsupported string score {value!r}; expected '{CORRECT}', '{INCORRECT}', "
            "or a finite number"
        )
    if isinstance(value, (int, float)):
        out = float(value)
        if not math.isfinite(out):
            raise ValueError(f"Score value must be finite, got {value!r}")
        return out
    raise ValueError(
        f"Expected scalar numeric or binary score, got {type(value).__name__}: {value!r}"
    )


def _is_unscored(value: object) -> bool:
    """Whether a score is NaN, the marker Inspect uses for samples it leaves out of metrics."""
    return isinstance(value, float) and math.isnan(value)


def _cluster_label(
    metadata: Mapping[str, Any] | None, key: str, sample_id: object, source: str
) -> str:
    """Read a grouping value from sample metadata, rejecting absent and None values."""
    value = (metadata or {}).get(key)
    if value is None:
        raise ValueError(f"Sample {sample_id!r} is missing cluster_key {key!r} in {source}")
    return str(value)


def _sample_cluster_ids(scores: Sequence[SampleScore]) -> list[str]:
    """One label per sample_id; a score without a sample_id is its own cluster."""
    return [
        f"id:{s.sample_id}" if s.sample_id is not None else f"index:{idx}"
        for idx, s in enumerate(scores)
    ]


def _json_number_list(name: str, values: object) -> list[float]:
    """Validate a list of plain numbers.

    Inspect stores metric parameters in the log as given. NumPy arrays and integers are
    not written as numbers, so a log holding them could not be replayed.
    """
    if not isinstance(values, (list, tuple)):
        raise TypeError(
            f"{name} must be a list of numbers, got {type(values).__name__}; "
            "convert arrays with .tolist()"
        )
    for item in values:
        if not isinstance(item, (int, float)):
            raise TypeError(
                f"{name} must contain plain Python numbers, got {type(item).__name__}; "
                "convert arrays with .tolist()"
            )
    return [float(item) for item in values]


@metric(scores="unreduced")
def rogan_gladen(
    sensitivity: float,
    specificity: float,
    clip: bool = True,
    min_youden: float = 1e-9,
) -> MetricProtocol:
    """Rogan-Gladen prevalence metric for a calibrated binary judge.

    Computes ``theta_hat = (p_hat + specificity - 1) / (sensitivity + specificity - 1)``
    where ``p_hat`` is the judge's observed positive rate on the evaluation set.
    All parameters are JSON-safe primitives so saved eval logs can replay via
    ``recompute_metrics()``.

    Args:
        sensitivity: Judge true-positive rate ``P(judge=1 | human=1)`` in ``[0, 1]``.
        specificity: Judge true-negative rate ``P(judge=0 | human=0)`` in ``[0, 1]``.
        clip: Clamp the finite estimate to ``[0, 1]`` when ``True`` (default).
        min_youden: Minimum allowed Youden's ``J = sensitivity + specificity - 1``.
    """
    se = _validate_unit_probability("sensitivity", sensitivity)
    sp = _validate_unit_probability("specificity", specificity)
    tol = _validate_min_youden(min_youden)
    if se + sp - 1.0 <= tol:
        raise ValueError(
            f"Rogan-Gladen metric requires sensitivity + specificity - 1 > {tol}, "
            f"got {se + sp - 1.0:.6g} (sensitivity={se}, specificity={sp})"
        )

    def _metric(scores: list[SampleScore]) -> float:
        if not scores:
            return 0.0
        binaries = [_extract_strict_binary(s.score.value) for s in scores]
        observed_rate = sum(binaries) / len(binaries)
        return rogan_gladen_point(
            observed_rate,
            sensitivity=se,
            specificity=sp,
            clip=clip,
            min_youden=tol,
        )

    return _metric


@metric(scores="unreduced")
def rogan_gladen_ci(
    tp: int,
    fn: int,
    tn: int,
    fp: int,
    confidence: float = 0.95,
    clip: bool = True,
    min_youden: float = 1e-9,
) -> MetricProtocol:
    """Rogan-Gladen prevalence metric with calibration-aware uncertainty interval.

    Propagates both evaluation-set binomial variance and finite-sample calibration
    variance from the 2x2 confusion counts ``(tp, fn, tn, fp)`` via the Rogan-Gladen
    (1978) delta-method variance estimator. Returns a dictionary flattened by Inspect
    into ``prevalence``, ``se``, ``ci_low``, ``ci_high``, ``observed_rate``,
    ``sensitivity``, and ``specificity``. Repeated epochs of a sample are treated as one
    cluster, so running more epochs does not count as more independent samples.
    """
    tp_i = _validate_non_negative_int("tp", tp)
    fn_i = _validate_non_negative_int("fn", fn)
    tn_i = _validate_non_negative_int("tn", tn)
    fp_i = _validate_non_negative_int("fp", fp)
    conf = _validate_confidence(confidence)
    tol = _validate_min_youden(min_youden)

    # Validate calibration counts and denominator at metric construction time
    rogan_gladen_ci_estimate(
        0,
        0,
        tp=tp_i,
        fn=fn_i,
        tn=tn_i,
        fp=fp_i,
        confidence=conf,
        clip=clip,
        min_youden=tol,
    )

    def _metric(scores: list[SampleScore]) -> dict[str, float]:
        binaries = [_extract_strict_binary(s.score.value) for s in scores]
        res = rogan_gladen_ci_estimate(
            sum(binaries),
            len(binaries),
            tp=tp_i,
            fn=fn_i,
            tn=tn_i,
            fp=fp_i,
            confidence=conf,
            clip=clip,
            min_youden=tol,
            observed_rate_variance=(
                _observed_rate_variance(
                    np.asarray(binaries, dtype=float), _sample_cluster_ids(scores)
                )
                if scores
                else None
            ),
        )
        return {
            "prevalence": res.prevalence,
            "se": res.se,
            "ci_low": res.ci_low,
            "ci_high": res.ci_high,
            "observed_rate": res.observed_rate,
            "sensitivity": res.sensitivity,
            "specificity": res.specificity,
        }

    return _metric


@metric(scores="unreduced")
def ppi_mean(
    cal_predictions: Sequence[float],
    cal_labels: Sequence[float],
    confidence: float = 0.95,
    power_tuning: bool = True,
    clip: bool = True,
) -> MetricProtocol:
    """Prediction-Powered Inference (PPI / PPI++) metric for calibrated judge means.

    Combines judge scores on the evaluation set with paired ``(cal_predictions, cal_labels)``
    from a human-labeled calibration slice, propagating finite calibration variance into
    the returned confidence interval. Accepts JSON-safe lists of floats so saved eval logs
    replay cleanly through ``recompute_metrics()``. With the default ``clip=True`` every
    score must be in ``[0, 1]``; pass ``clip=False`` for other scales such as 1 to 10.
    Repeated epochs of a sample are treated as one cluster.
    """
    conf = _validate_confidence(confidence)
    cal_preds_list = _json_number_list("cal_predictions", cal_predictions)
    cal_labels_list = _json_number_list("cal_labels", cal_labels)
    # Validate calibration arrays eagerly
    ppi_estimate(
        [],
        cal_preds_list,
        cal_labels_list,
        confidence=conf,
        power_tuning=power_tuning,
        clip=clip,
    )

    def _metric(scores: list[SampleScore]) -> dict[str, float]:
        eval_vals = [_extract_numeric_score(s.score.value) for s in scores]
        res = ppi_estimate(
            eval_vals,
            cal_preds_list,
            cal_labels_list,
            confidence=conf,
            power_tuning=power_tuning,
            clip=clip,
            eval_cluster_ids=_sample_cluster_ids(scores),
        )
        return {
            "estimate": res.estimate,
            "se": res.se,
            "ci_low": res.ci_low,
            "ci_high": res.ci_high,
            "naive_mean": res.naive_mean,
            "rectifier": res.rectifier,
            "lambda_hat": res.lambda_hat,
        }

    return _metric


@metric(scores="unreduced")
def clustered_bootstrap_ci(
    cluster_key: str | None = None,
    confidence: float = 0.95,
    n_bootstrap: int = 2000,
    seed: int = 42,
    clip: bool = False,
) -> MetricProtocol:
    """Clustered bootstrap mean and confidence interval for correlated eval samples.

    Groups scores by ``sample_metadata[cluster_key]`` when ``cluster_key`` is set
    (for example, a shared manuscript, prompt family, or patient ID), or by
    ``sample_id`` when ``cluster_key is None`` (clustering repeated epochs of the
    same sample). With a single cluster the standard error and interval are NaN.
    """
    conf = _validate_confidence(confidence)
    # Validate parameters eagerly
    clustered_bootstrap_estimate(
        [],
        [],
        confidence=conf,
        n_bootstrap=n_bootstrap,
        seed=seed,
        clip=clip,
    )

    def _metric(scores: list[SampleScore]) -> dict[str, float]:
        if not scores:
            return {
                "mean": 0.0,
                "se": 0.0,
                "ci_low": 0.0,
                "ci_high": 0.0,
                "n_clusters": 0.0,
            }
        values: list[float] = []
        for sample_score in scores:
            values.append(_extract_numeric_score(sample_score.score.value))
        if cluster_key is not None:
            cluster_ids = [
                _cluster_label(s.sample_metadata, cluster_key, s.sample_id, "sample_metadata")
                for s in scores
            ]
        else:
            cluster_ids = _sample_cluster_ids(scores)

        res = clustered_bootstrap_estimate(
            values,
            cluster_ids,
            confidence=conf,
            n_bootstrap=n_bootstrap,
            seed=seed,
            clip=clip,
        )
        return {
            "mean": res.mean,
            "se": res.se,
            "ci_low": res.ci_low,
            "ci_high": res.ci_high,
            "n_clusters": float(res.n_clusters),
        }

    return _metric


def _sample_strata(scores: Sequence[SampleScore], group_key: str) -> list[str]:
    strata: list[str] = []
    for s in scores:
        value = (s.sample_metadata or {}).get(group_key)
        if value is None:
            raise ValueError(
                f"Sample {s.sample_id!r} is missing group_key {group_key!r} in sample_metadata"
            )
        if not isinstance(value, (str, int, float)):
            raise ValueError(
                f"Sample {s.sample_id!r} has a {type(value).__name__} for group_key "
                f"{group_key!r}; expected a string, number, or bool"
            )
        strata.append(str(value))
    return strata


def _validate_group_key(group_key: object) -> None:
    if not isinstance(group_key, str) or not group_key:
        raise ValueError(f"group_key must be a non-empty string, got {group_key!r}")


def _stratified_output(
    res: StratifiedResult, estimate_name: str, observed_name: str
) -> dict[str, float]:
    out = {
        estimate_name: res.estimate,
        "variance": res.variance,
        "se": res.se,
        "ci_low": res.ci_low,
        "ci_high": res.ci_high,
        observed_name: res.observed_mean,
        "n_strata": float(len(res.strata)),
    }
    for part in res.strata:
        out[f"{estimate_name}[{part.stratum}]"] = part.estimate
        out[f"variance[{part.stratum}]"] = part.variance
        out[f"se[{part.stratum}]"] = part.se
        out[f"ci_low[{part.stratum}]"] = part.ci_low
        out[f"ci_high[{part.stratum}]"] = part.ci_high
        out[f"{observed_name}[{part.stratum}]"] = part.observed_mean
        out[f"weight[{part.stratum}]"] = part.weight
        out[f"n_eval[{part.stratum}]"] = float(part.n_eval)
    return out


def _empty_stratified_output(estimate_name: str, observed_name: str) -> dict[str, float]:
    """Pooled values for an evaluation with no scored samples."""
    names = (estimate_name, "variance", "se", "ci_low", "ci_high", observed_name)
    return {**dict.fromkeys(names, math.nan), "n_strata": 0.0}


@metric(scores="unreduced")
def stratified_rogan_gladen(
    group_key: str,
    calibration: Mapping[str, Mapping[str, int]],
    weights: Mapping[str, float] | None = None,
    confidence: float = 0.95,
    clip: bool = True,
    min_youden: float = 1e-9,
) -> MetricProtocol:
    """Rogan-Gladen correction with separate judge error rates for each stratum.

    Each sample's stratum is ``str(sample_metadata[group_key])``. The metric returns the pooled
    ``prevalence``, ``variance``, ``se``, ``ci_low``, ``ci_high``, ``observed_rate``, and
    ``n_strata``, plus per-stratum values such as ``prevalence[model-a]``.

    Args:
        group_key: Sample metadata key that holds the stratum, for example ``"model_family"``.
        calibration: ``{stratum: {"tp": int, "fn": int, "tn": int, "fp": int}}``.
        weights: Target share of each stratum. Defaults to its share of the evaluation scores.
        confidence: Confidence level of the intervals.
        clip: Clamp reported estimates and intervals to ``[0, 1]``.
        min_youden: Each stratum must have sensitivity + specificity - 1 above this value.

    Raises:
        ValueError: At construction if a calibration slice is unusable, and at scoring time if
            a stratum has no calibration or a weighted stratum has no samples.
    """
    _validate_group_key(group_key)
    conf = _validate_confidence(confidence)
    tol = _validate_min_youden(min_youden)
    _validate_rogan_gladen_calibration(calibration, tol)
    _validate_stratum_weights(weights)

    def _metric(scores: list[SampleScore]) -> dict[str, float]:
        if not scores:
            return _empty_stratified_output("prevalence", "observed_rate")
        res = stratified_rogan_gladen_estimate(
            [_extract_strict_binary(s.score.value) for s in scores],
            _sample_strata(scores, group_key),
            calibration,
            weights=weights,
            eval_cluster_ids=_sample_cluster_ids(scores),
            confidence=conf,
            clip=clip,
            min_youden=tol,
        )
        return _stratified_output(res, "prevalence", "observed_rate")

    return _metric


@metric(scores="unreduced")
def stratified_ppi_mean(
    group_key: str,
    calibration: Mapping[str, Mapping[str, Sequence[float]]],
    weights: Mapping[str, float] | None = None,
    confidence: float = 0.95,
    power_tuning: bool = True,
    clip: bool = True,
) -> MetricProtocol:
    """Prediction-powered mean with a separate calibration slice for each stratum.

    Each sample's stratum is ``str(sample_metadata[group_key])``. The metric returns the pooled
    ``estimate``, ``variance``, ``se``, ``ci_low``, ``ci_high``, ``naive_mean``, and
    ``n_strata``, plus per-stratum values such as ``estimate[model-a]``.

    Args:
        group_key: Sample metadata key that holds the stratum, for example ``"model_family"``.
        calibration: ``{stratum: {"predictions": [...], "labels": [...]}}`` with paired judge
            scores and human labels as plain Python lists.
        weights: Target share of each stratum. Defaults to its share of the evaluation scores.
        confidence: Confidence level of the intervals.
        power_tuning: Choose the PPI++ weight on judge scores separately in each stratum.
        clip: Clamp to ``[0, 1]``. Requires every score to be in ``[0, 1]``.

    Raises:
        ValueError: At construction if a calibration slice is unusable, and at scoring time if
            a stratum has no calibration or a weighted stratum has no samples.
    """
    _validate_group_key(group_key)
    conf = _validate_confidence(confidence)
    _validate_ppi_calibration(calibration, clip)
    for stratum, entry in calibration.items():
        for name, values in entry.items():
            _json_number_list(f"{name} for stratum {stratum!r}", values)
    _validate_stratum_weights(weights)

    def _metric(scores: list[SampleScore]) -> dict[str, float]:
        if not scores:
            return _empty_stratified_output("estimate", "naive_mean")
        res = stratified_ppi_estimate(
            [_extract_numeric_score(s.score.value) for s in scores],
            _sample_strata(scores, group_key),
            calibration,
            weights=weights,
            eval_cluster_ids=_sample_cluster_ids(scores),
            confidence=conf,
            power_tuning=power_tuning,
            clip=clip,
        )
        return _stratified_output(res, "estimate", "naive_mean")

    return _metric
