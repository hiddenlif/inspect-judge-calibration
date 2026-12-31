"""Checks on a saved Inspect EvalLog: cluster effects, length correlation, invalid scores."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
from inspect_ai.scorer import NOANSWER, PARTIAL

from inspect_judge_calibration._stats import _ZERO_VARIANCE, _clustered_variance_of_mean
from inspect_judge_calibration.metrics import _cluster_label, _extract_numeric_score, _is_unscored

if TYPE_CHECKING:
    from inspect_ai.log import EvalLog, EvalSample

LengthUnit = Literal["characters", "tokens"]

# Inspect rewrites a provider's "length" to "max_tokens". "model_length" means the model ran
# out of context window. All three cut the completion short.
_TRUNCATED_STOP_REASONS = frozenset({"length", "max_tokens", "model_length"})


@dataclass(frozen=True)
class EvalLogDiagnostics:
    """Diagnostics for one scorer in an EvalLog. Each sample epoch counts as one sample.

    ``se_inflation`` is ``se_clustered / se_naive``. The numeric fields use the
    ``n_numeric`` samples that have a usable score. They are None when the value is
    undefined, for example a correlation when every score is the same. The rates divide by
    ``n_samples``. A sample that is both truncated and NOANSWER adds one to each of those
    counts but only one to ``n_invalid``.
    """

    scorer_name: str
    cluster_key: str | None
    n_samples: int
    n_numeric: int
    n_clusters: int
    mean_score: float | None
    se_naive: float | None
    se_clustered: float | None
    se_inflation: float | None
    length_unit: LengthUnit
    mean_length: float | None
    length_score_pearson: float | None
    length_score_spearman: float | None
    n_noanswer: int
    n_partial: int
    n_missing: int
    n_truncated: int
    n_invalid: int
    noanswer_rate: float
    partial_rate: float
    missing_rate: float
    truncated_rate: float
    invalid_rate: float


def _pearson(x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) < 2 or np.ptp(x) == 0.0 or np.ptp(y) == 0.0:
        return None
    dx = x - x.mean()
    dy = y - y.mean()
    denominator = math.sqrt(float(dx @ dx)) * math.sqrt(float(dy @ dy))
    if denominator == 0.0:
        return None
    return min(1.0, max(-1.0, float(dx @ dy) / denominator))


def _average_ranks(x: np.ndarray) -> np.ndarray:
    """Ranks starting at 1, with tied values sharing the mean of their positions."""
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    last = np.cumsum(counts)
    ranks: np.ndarray = (last - (counts - 1) / 2.0)[inverse.ravel()]
    return ranks


def _completion_length(sample: EvalSample, unit: LengthUnit) -> float:
    if unit == "characters":
        return float(len(sample.output.completion))
    usage = sample.output.usage
    if usage is None:
        raise ValueError(
            f"Sample {sample.id!r} epoch {sample.epoch} has no token usage; "
            "use length_unit='characters'"
        )
    return float(usage.output_tokens)


def _is_truncated(sample: EvalSample) -> bool:
    choices = sample.output.choices
    return bool(choices) and str(choices[0].stop_reason) in _TRUNCATED_STOP_REASONS


def analyze_eval_log_diagnostics(
    log: EvalLog,
    cluster_key: str | None = None,
    *,
    scorer_name: str | None = None,
    length_unit: LengthUnit = "characters",
) -> EvalLogDiagnostics:
    """Measure cluster effects, length correlation, and invalid scores in a saved log.

    Args:
        log: An EvalLog read with its samples (not ``header_only``).
        cluster_key: Sample metadata key that defines clusters. By default epochs of the
            same sample form a cluster.
        scorer_name: Scorer to analyze. Defaults to the first scorer in the log.
        length_unit: Measure completion length in ``"characters"`` or output ``"tokens"``.

    NOANSWER, PARTIAL, and missing scores (no score, None, or Inspect's NaN "unscored"
    marker) are counted and left out of the numeric fields. A truncated sample keeps its
    score in the numeric fields.

    Raises:
        ValueError: If the log has no samples, the scorer is absent, a sample lacks
            ``cluster_key``, or a score is a list, a dict, or an unknown string.
    """
    if length_unit not in ("characters", "tokens"):
        raise ValueError(f"length_unit must be 'characters' or 'tokens', got {length_unit!r}")
    samples = log.samples or []
    if not samples:
        raise ValueError("EvalLog contains no samples")
    if scorer_name is None:
        scorer_name = next((name for s in samples for name in (s.scores or {})), None)
        if scorer_name is None:
            raise ValueError("EvalLog contains no scored samples")
    elif not any(scorer_name in (s.scores or {}) for s in samples):
        available = sorted({name for s in samples for name in (s.scores or {})})
        raise ValueError(f"EvalLog has no scores from {scorer_name!r}; available: {available}")

    n_noanswer = n_partial = n_missing = n_truncated = n_invalid = 0
    values: list[float] = []
    lengths: list[float] = []
    clusters: list[str] = []
    for sample in samples:
        truncated = _is_truncated(sample)
        n_truncated += truncated
        score = (sample.scores or {}).get(scorer_name)
        value = None if score is None else score.value
        unusable = True
        if value is None or _is_unscored(value):
            n_missing += 1
        elif value == NOANSWER:
            n_noanswer += 1
        elif value == PARTIAL:
            n_partial += 1
        else:
            unusable = False
            try:
                values.append(_extract_numeric_score(value))
            except ValueError as exc:
                raise ValueError(f"Sample {sample.id!r} epoch {sample.epoch}: {exc}") from exc
            lengths.append(_completion_length(sample, length_unit))
            clusters.append(
                str(sample.id)
                if cluster_key is None
                else _cluster_label(sample.metadata, cluster_key, sample.id, "metadata")
            )
        n_invalid += truncated or unusable

    scores = np.asarray(values, dtype=float)
    length_arr = np.asarray(lengths, dtype=float)
    n_numeric = len(values)
    n_clusters = len(set(clusters))
    se_naive = float(np.std(scores, ddof=1)) / math.sqrt(n_numeric) if n_numeric > 1 else None
    se_clustered = (
        math.sqrt(_clustered_variance_of_mean(scores, clusters)[0]) if n_clusters > 1 else None
    )
    inflation = (
        se_clustered / se_naive
        if se_clustered is not None and se_naive is not None and se_naive**2 > _ZERO_VARIANCE
        else None
    )
    n = len(samples)
    return EvalLogDiagnostics(
        scorer_name=scorer_name,
        cluster_key=cluster_key,
        n_samples=n,
        n_numeric=n_numeric,
        n_clusters=n_clusters,
        mean_score=float(scores.mean()) if n_numeric else None,
        se_naive=se_naive,
        se_clustered=se_clustered,
        se_inflation=inflation,
        length_unit=length_unit,
        mean_length=float(length_arr.mean()) if n_numeric else None,
        length_score_pearson=_pearson(length_arr, scores),
        length_score_spearman=_pearson(_average_ranks(length_arr), _average_ranks(scores)),
        n_noanswer=n_noanswer,
        n_partial=n_partial,
        n_missing=n_missing,
        n_truncated=n_truncated,
        n_invalid=n_invalid,
        noanswer_rate=n_noanswer / n,
        partial_rate=n_partial / n,
        missing_rate=n_missing / n,
        truncated_rate=n_truncated / n,
        invalid_rate=n_invalid / n,
    )
