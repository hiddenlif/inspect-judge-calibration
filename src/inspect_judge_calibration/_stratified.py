"""Judge calibration computed separately per stratum and pooled with known weights.

A judge can have different error rates for different groups of samples, for example a 42%
false-positive rate on one model family and 0% on another. One shared correction is then
wrong for every group. These estimators correct each stratum with its own calibration slice
and combine the corrected values as ``sum(w_s * estimate_s)`` with variance
``sum(w_s**2 * variance_s)``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from inspect_judge_calibration._stats import (
    ConfusionCounts,
    _coerce_binary_01,
    _observed_rate_variance,
    _satterthwaite_df,
    _t_ppf,
    _validate_confidence,
    _validate_non_negative_int,
    ppi_estimate,
    rogan_gladen_ci_estimate,
)

_COUNT_KEYS = ("tp", "fn", "tn", "fp")
_PPI_KEYS = ("predictions", "labels")


@dataclass(frozen=True)
class StratumEstimate:
    """Corrected estimate for one stratum, using only that stratum's calibration slice."""

    stratum: str
    estimate: float
    raw_estimate: float
    variance: float
    se: float
    ci_low: float
    ci_high: float
    observed_mean: float
    weight: float
    n_eval: int
    n_cal: int


@dataclass(frozen=True)
class StratifiedResult:
    """Pooled weighted estimate with its per-stratum parts.

    ``unused_strata`` lists calibrated strata that had no evaluation samples and
    therefore did not contribute.
    """

    estimate: float
    raw_estimate: float
    variance: float
    se: float
    ci_low: float
    ci_high: float
    observed_mean: float
    n_eval: int
    strata: tuple[StratumEstimate, ...]
    unused_strata: tuple[str, ...]


def _validate_strata_mapping(name: str, value: object) -> None:
    if not isinstance(value, Mapping):
        raise TypeError(
            f"{name} must be a mapping from stratum to values, got {type(value).__name__}"
        )
    if not value:
        raise ValueError(f"{name} must contain at least one stratum")
    for key in value:
        if not isinstance(key, str):
            raise TypeError(
                f"{name} keys must be strings so that saved logs can be replayed, "
                f"got {type(key).__name__} {key!r}"
            )


def _validate_entry_keys(stratum: str, entry: object, expected: tuple[str, ...]) -> None:
    if not isinstance(entry, Mapping):
        raise TypeError(
            f"calibration for stratum {stratum!r} must be a mapping, got {type(entry).__name__}"
        )
    if set(entry) != set(expected):
        raise ValueError(
            f"calibration for stratum {stratum!r} must have exactly the keys "
            f"{list(expected)}, got {sorted(map(str, entry))}"
        )


def _validate_stratum_weights(weights: Mapping[str, float] | None) -> dict[str, float] | None:
    if weights is None:
        return None
    _validate_strata_mapping("weights", weights)
    out: dict[str, float] = {}
    for stratum, weight in weights.items():
        if isinstance(weight, bool) or not isinstance(weight, (int, float)):
            raise TypeError(
                f"weight for stratum {stratum!r} must be a real number, "
                f"got {type(weight).__name__}"
            )
        if not math.isfinite(weight) or weight < 0.0:
            raise ValueError(
                f"weight for stratum {stratum!r} must be finite and non-negative, got {weight!r}"
            )
        out[stratum] = float(weight)
    total = math.fsum(out.values())
    if not (math.isfinite(total) and total > 0.0):
        raise ValueError("weights must have a positive finite sum")
    return {stratum: weight / total for stratum, weight in out.items()}


def _validate_rogan_gladen_calibration(
    calibration: Mapping[str, Mapping[str, int]], min_youden: float
) -> dict[str, ConfusionCounts]:
    """Check every calibration slice up front so a bad one fails before any model calls."""
    _validate_strata_mapping("calibration", calibration)
    out: dict[str, ConfusionCounts] = {}
    for stratum, entry in calibration.items():
        _validate_entry_keys(stratum, entry, _COUNT_KEYS)
        tp, fn, tn, fp = (
            _validate_non_negative_int(f"{key} for stratum {stratum!r}", entry[key])
            for key in _COUNT_KEYS
        )
        try:
            rogan_gladen_ci_estimate(0, 0, tp=tp, fn=fn, tn=tn, fp=fp, min_youden=min_youden)
        except ValueError as exc:
            raise ValueError(f"Unusable calibration for stratum {stratum!r}: {exc}") from exc
        out[stratum] = ConfusionCounts(tp=tp, fn=fn, tn=tn, fp=fp)
    return out


def _validate_ppi_calibration(
    calibration: Mapping[str, Mapping[str, Sequence[float]]], clip: bool
) -> dict[str, tuple[list[float], list[float]]]:
    """Check every calibration slice up front so a bad one fails before any model calls."""
    _validate_strata_mapping("calibration", calibration)
    out: dict[str, tuple[list[float], list[float]]] = {}
    for stratum, entry in calibration.items():
        _validate_entry_keys(stratum, entry, _PPI_KEYS)
        preds = [float(x) for x in entry["predictions"]]
        labels = [float(x) for x in entry["labels"]]
        try:
            ppi_estimate([], preds, labels, clip=clip)
            if not set(preds) | set(labels) <= {0.0, 1.0}:
                residuals = np.subtract(labels, preds)
                if np.ptp(labels) <= 1e-12 or np.ptp(residuals) <= 1e-12:
                    raise ValueError(
                        "labels, or labels minus predictions, are all identical, "
                        "so the calibration variance cannot be estimated"
                    )
        except ValueError as exc:
            raise ValueError(f"Unusable calibration for stratum {stratum!r}: {exc}") from exc
        out[stratum] = (preds, labels)
    return out


@dataclass(frozen=True)
class _StratumFit:
    estimate: float
    raw_estimate: float
    se: float
    ci_low: float
    ci_high: float
    observed_mean: float
    n_cal: int
    df: float


def _pool(
    values: Sequence[float],
    strata: Sequence[str],
    cluster_ids: Sequence[str] | None,
    calibrated: Sequence[str],
    weights: Mapping[str, float] | None,
    confidence: float,
    clip: bool,
    fit: Callable[[str, list[float], list[str]], _StratumFit],
) -> StratifiedResult:
    conf = _validate_confidence(confidence)
    normalized = _validate_stratum_weights(weights)
    n_eval = len(values)
    if n_eval == 0:
        raise ValueError("Stratified estimation requires at least one evaluation sample")
    ids = [str(i) for i in range(n_eval)] if cluster_ids is None else list(cluster_ids)
    if not (len(strata) == len(ids) == n_eval):
        raise ValueError(
            "eval_predictions, eval_strata, and eval_cluster_ids must have equal length, "
            f"got {n_eval}, {len(strata)}, and {len(ids)}"
        )

    groups: dict[str, list[int]] = {}
    cluster_stratum: dict[str, str] = {}
    for idx, (stratum, cid) in enumerate(zip(strata, ids, strict=True)):
        groups.setdefault(stratum, []).append(idx)
        if cluster_stratum.setdefault(cid, stratum) != stratum:
            raise ValueError(f"Cluster {cid!r} appears in more than one stratum")

    uncalibrated = sorted(set(groups) - set(calibrated))
    if uncalibrated:
        raise ValueError(f"No calibration was given for strata {uncalibrated}")
    if normalized is None:
        normalized = {stratum: len(idxs) / n_eval for stratum, idxs in groups.items()}
    else:
        unweighted = sorted(set(groups) - set(normalized))
        if unweighted:
            raise ValueError(f"No weight was given for strata {unweighted}")
        absent = sorted(s for s, w in normalized.items() if w > 0.0 and s not in groups)
        if absent:
            raise ValueError(f"Strata {absent} have a positive weight but no evaluation samples")

    parts: list[StratumEstimate] = []
    variance_terms: list[tuple[float, float]] = []
    for stratum in sorted(groups):
        idxs = groups[stratum]
        res = fit(stratum, [values[i] for i in idxs], [ids[i] for i in idxs])
        variance_terms.append(((normalized[stratum] * res.se) ** 2, res.df))
        parts.append(
            StratumEstimate(
                stratum=stratum,
                estimate=res.estimate,
                raw_estimate=res.raw_estimate,
                variance=res.se**2,
                se=res.se,
                ci_low=res.ci_low,
                ci_high=res.ci_high,
                observed_mean=res.observed_mean,
                weight=normalized[stratum],
                n_eval=len(idxs),
                n_cal=res.n_cal,
            )
        )

    # Pool the unclipped values: clipping each stratum first would bias the weighted sum.
    raw = math.fsum(p.weight * p.raw_estimate for p in parts)
    variance = math.fsum(var for var, _ in variance_terms)
    se = math.sqrt(variance)
    crit = _t_ppf(0.5 + 0.5 * conf, _satterthwaite_df(variance_terms))

    def bound(x: float) -> float:
        return min(1.0, max(0.0, x)) if clip else x

    estimate = bound(raw)
    return StratifiedResult(
        estimate=estimate,
        raw_estimate=raw,
        variance=variance,
        se=se,
        ci_low=bound(estimate - crit * se),
        ci_high=bound(estimate + crit * se),
        observed_mean=math.fsum(p.weight * p.observed_mean for p in parts),
        n_eval=n_eval,
        strata=tuple(parts),
        unused_strata=tuple(sorted(set(calibrated) - set(groups))),
    )


def stratified_rogan_gladen_estimate(
    eval_predictions: Sequence[int | float | bool],
    eval_strata: Sequence[str],
    calibration: Mapping[str, Mapping[str, int]],
    *,
    weights: Mapping[str, float] | None = None,
    eval_cluster_ids: Sequence[str] | None = None,
    confidence: float = 0.95,
    clip: bool = True,
    min_youden: float = 1e-9,
) -> StratifiedResult:
    """Correct binary judge outcomes per stratum with Rogan-Gladen, then pool.

    Args:
        eval_predictions: Judge outcomes (0 or 1) on the evaluation set.
        eval_strata: Stratum of each evaluation outcome.
        calibration: ``{stratum: {"tp": int, "fn": int, "tn": int, "fp": int}}``.
        weights: Share of each stratum in the target population, rescaled to sum to 1.
            By default each stratum is weighted by its share of the evaluation outcomes,
            and the interval describes that fixed mix.
        eval_cluster_ids: Labels marking repeated outcomes, such as epochs of one sample.
        confidence: Confidence level of the intervals.
        clip: Clamp reported estimates and intervals to ``[0, 1]``.
        min_youden: Each stratum must have sensitivity + specificity - 1 above this value.

    Raises:
        ValueError: If a stratum has no calibration, no weight, or an unusable calibration
            slice, or if a stratum with positive weight has no evaluation outcomes.
    """
    counts = _validate_rogan_gladen_calibration(calibration, min_youden)
    binaries = [_coerce_binary_01(x) for x in eval_predictions]

    def fit(stratum: str, values: list[float], ids: list[str]) -> _StratumFit:
        c = counts[stratum]
        res = rogan_gladen_ci_estimate(
            int(sum(values)),
            len(values),
            tp=c.tp,
            fn=c.fn,
            tn=c.tn,
            fp=c.fp,
            confidence=confidence,
            clip=clip,
            min_youden=min_youden,
            observed_rate_variance=_observed_rate_variance(np.asarray(values, dtype=float), ids),
        )
        return _StratumFit(
            estimate=res.prevalence,
            raw_estimate=res.raw_prevalence,
            se=res.se,
            ci_low=res.ci_low,
            ci_high=res.ci_high,
            observed_mean=res.observed_rate,
            n_cal=c.total,
            df=math.inf,
        )

    return _pool(
        binaries, eval_strata, eval_cluster_ids, list(counts), weights, confidence, clip, fit
    )


def stratified_ppi_estimate(
    eval_predictions: Sequence[float],
    eval_strata: Sequence[str],
    calibration: Mapping[str, Mapping[str, Sequence[float]]],
    *,
    weights: Mapping[str, float] | None = None,
    eval_cluster_ids: Sequence[str] | None = None,
    confidence: float = 0.95,
    power_tuning: bool = True,
    clip: bool = False,
) -> StratifiedResult:
    """Estimate a mean per stratum with prediction-powered inference (PPI), then pool.

    Args:
        eval_predictions: Judge scores on the evaluation set.
        eval_strata: Stratum of each evaluation score.
        calibration: ``{stratum: {"predictions": [...], "labels": [...]}}`` with paired judge
            scores and human labels.
        weights: Share of each stratum in the target population, rescaled to sum to 1.
            By default each stratum is weighted by its share of the evaluation scores,
            and the interval describes that fixed mix.
        eval_cluster_ids: Labels marking repeated scores, such as epochs of one sample.
        confidence: Confidence level of the intervals.
        power_tuning: Choose the PPI++ weight on judge scores separately in each stratum.
        clip: Clamp reported estimates and intervals to ``[0, 1]``.

    Raises:
        ValueError: If a stratum has no calibration, no weight, or an unusable calibration
            slice, or if a stratum with positive weight has no evaluation scores.
    """
    slices = _validate_ppi_calibration(calibration, clip)

    def fit(stratum: str, values: list[float], ids: list[str]) -> _StratumFit:
        preds, labels = slices[stratum]
        res = ppi_estimate(
            values,
            preds,
            labels,
            confidence=confidence,
            power_tuning=power_tuning,
            clip=clip,
            eval_cluster_ids=ids,
        )
        return _StratumFit(
            estimate=res.estimate,
            raw_estimate=res.raw_estimate,
            se=res.se,
            ci_low=res.ci_low,
            ci_high=res.ci_high,
            observed_mean=res.naive_mean,
            n_cal=res.n_cal,
            df=res.df,
        )

    return _pool(
        [float(x) for x in eval_predictions],
        eval_strata,
        eval_cluster_ids,
        list(slices),
        weights,
        confidence,
        clip,
        fit,
    )
