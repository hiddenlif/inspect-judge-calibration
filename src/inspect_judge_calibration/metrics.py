"""Inspect AI @metric definitions for calibrated LLM-as-judge evaluation."""

from __future__ import annotations

import math
from collections.abc import Sequence

from inspect_ai.scorer import (
    CORRECT,
    INCORRECT,
    MetricProtocol,
    SampleScore,
    Value,
    metric,
)

from inspect_judge_calibration._stats import (
    _validate_confidence,
    _validate_min_youden,
    _validate_non_negative_int,
    _validate_unit_probability,
    clustered_bootstrap_estimate,
    ppi_estimate,
    rogan_gladen_ci_estimate,
    rogan_gladen_point,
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
    ``sensitivity``, and ``specificity``.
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
    replay cleanly through ``recompute_metrics()``.
    """
    conf = _validate_confidence(confidence)
    cal_preds_list = [float(x) for x in cal_predictions]
    cal_labels_list = [float(x) for x in cal_labels]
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
    same sample).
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
        cluster_ids: list[str] = []
        for idx, sample_score in enumerate(scores):
            values.append(_extract_numeric_score(sample_score.score.value))
            if cluster_key is not None:
                meta = sample_score.sample_metadata or {}
                if cluster_key not in meta:
                    raise ValueError(
                        f"Sample {sample_score.sample_id!r} is missing cluster_key {cluster_key!r} "
                        "in sample_metadata"
                    )
                cluster_ids.append(str(meta[cluster_key]))
            else:
                cid = sample_score.sample_id if sample_score.sample_id is not None else idx
                cluster_ids.append(str(cid))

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
