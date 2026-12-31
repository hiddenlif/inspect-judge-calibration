"""Paired two-model comparison statistics and Inspect EvalLog comparison helpers.

Implements:
- Exact two-sided McNemar test on discordant binary pairs (using math.comb, no scipy)
- Paired size-weighted clustered bootstrap difference with Student-t envelope
- Holm-Bonferroni step-down multiple-testing p-value adjustment
- Direct paired comparison of two Inspect AI EvalLog objects by (sample_id, epoch)
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from inspect_judge_calibration._stats import (
    _ZERO_VARIANCE,
    _coerce_binary_01,
    _t_ppf,
    _t_two_sided_p,
    _validate_confidence,
)
from inspect_judge_calibration.metrics import _cluster_label, _extract_numeric_score, _is_unscored

if TYPE_CHECKING:
    from inspect_ai.log import EvalLog


@dataclass(frozen=True)
class McNemarResult:
    """Exact two-sided McNemar test result for paired binary outcomes."""

    n_pairs: int
    both_correct: int
    both_incorrect: int
    a_only: int
    b_only: int
    rate_a: float
    rate_b: float
    delta: float
    p_value: float
    odds_ratio: float | None


@dataclass(frozen=True)
class PairedBootstrapResult:
    """Paired clustered bootstrap difference (mean_a - mean_b) and confidence interval."""

    n_pairs: int
    n_clusters: int
    mean_a: float
    mean_b: float
    delta: float
    se: float
    ci_low: float
    ci_high: float
    p_value: float


@dataclass(frozen=True)
class EvalLogComparison:
    """Paired statistical comparison between two Inspect AI EvalLog runs."""

    scorer_name: str
    n_matched_pairs: int
    n_unmatched_a: int
    n_unmatched_b: int
    bootstrap: PairedBootstrapResult
    mcnemar: McNemarResult | None


def mcnemar_exact(
    scores_a: Sequence[int | float | bool],
    scores_b: Sequence[int | float | bool],
) -> McNemarResult:
    """Compute exact two-sided McNemar test on paired binary outcomes (A minus B)."""
    if len(scores_a) != len(scores_b):
        raise ValueError(
            f"scores_a and scores_b must have equal length, got {len(scores_a)} and {len(scores_b)}"
        )
    n = len(scores_a)
    if n == 0:
        raise ValueError("mcnemar_exact requires at least one paired observation")

    both_1 = both_0 = a_only = b_only = 0
    for raw_a, raw_b in zip(scores_a, scores_b, strict=True):
        a = _coerce_binary_01(raw_a)
        b = _coerce_binary_01(raw_b)
        if a == 1 and b == 1:
            both_1 += 1
        elif a == 0 and b == 0:
            both_0 += 1
        elif a == 1 and b == 0:
            a_only += 1
        else:
            b_only += 1

    discordant = a_only + b_only
    if discordant == 0:
        p_val = 1.0
    else:
        k = min(a_only, b_only)
        # Exact two-sided binomial(discordant, 0.5) tail probability
        # Divide exact integers: 0.5**discordant underflows above about 1,000 pairs
        tail = sum(math.comb(discordant, i) for i in range(k + 1)) / 2**discordant
        p_val = min(1.0, 2.0 * tail)

    rate_a = (both_1 + a_only) / n
    rate_b = (both_1 + b_only) / n
    odds_ratio = (None if a_only == 0 else math.inf) if b_only == 0 else a_only / b_only

    return McNemarResult(
        n_pairs=n,
        both_correct=both_1,
        both_incorrect=both_0,
        a_only=a_only,
        b_only=b_only,
        rate_a=rate_a,
        rate_b=rate_b,
        delta=rate_a - rate_b,
        p_value=p_val,
        odds_ratio=odds_ratio,
    )


def paired_clustered_bootstrap(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    cluster_ids: Sequence[str],
    *,
    confidence: float = 0.95,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> PairedBootstrapResult:
    """Compute paired cluster-resampled difference (mean_a - mean_b) and CI.

    The p-value is the larger of the bootstrap p-value and the Student-t p-value with
    ``n_clusters - 1`` degrees of freedom, matching the wider-of-two rule used for the CI.
    When every cluster shows the same non-zero difference, the p-value is at least the
    exact sign-flip bound ``2 ** (1 - n_clusters)``. With a single cluster, ``se`` and the
    interval are NaN and the p-value is 1.
    """
    conf = _validate_confidence(confidence)
    if isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, int) or n_bootstrap < 100:
        raise ValueError(f"n_bootstrap must be an integer >= 100, got {n_bootstrap!r}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(f"seed must be an integer, got {type(seed).__name__}")
    if not (len(scores_a) == len(scores_b) == len(cluster_ids)):
        raise ValueError(
            "scores_a, scores_b, and cluster_ids must have equal length, "
            f"got {len(scores_a)}, {len(scores_b)}, and {len(cluster_ids)}"
        )

    n = len(scores_a)
    if n == 0:
        raise ValueError("paired_clustered_bootstrap requires at least one paired observation")

    arr_a = np.asarray(scores_a, dtype=float)
    arr_b = np.asarray(scores_b, dtype=float)
    if not (np.all(np.isfinite(arr_a)) and np.all(np.isfinite(arr_b))):
        raise ValueError("scores_a and scores_b must contain only finite numbers")

    diffs = arr_a - arr_b
    mean_a = float(np.mean(arr_a))
    mean_b = float(np.mean(arr_b))
    delta = float(np.mean(diffs))

    groups: dict[str, list[int]] = {}
    for idx, cid in enumerate(cluster_ids):
        groups.setdefault(str(cid), []).append(idx)

    cluster_means = np.array([float(np.mean(diffs[idxs])) for idxs in groups.values()], dtype=float)
    cluster_weights = np.array([len(idxs) for idxs in groups.values()], dtype=float)
    n_clusters = len(cluster_means)

    if n_clusters == 1:
        return PairedBootstrapResult(
            n_pairs=n,
            n_clusters=1,
            mean_a=mean_a,
            mean_b=mean_b,
            delta=delta,
            se=math.nan,
            ci_low=math.nan,
            ci_high=math.nan,
            p_value=1.0,
        )

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_clusters, size=(n_bootstrap, n_clusters))
    w_draws = cluster_weights[draws]
    boot_deltas = np.sum(cluster_means[draws] * w_draws, axis=1) / np.sum(w_draws, axis=1)

    scale = math.sqrt(n_clusters / (n_clusters - 1))
    boot_deltas = delta + (boot_deltas - float(np.mean(boot_deltas))) * scale

    alpha = 1.0 - conf
    lo_pct, hi_pct = np.percentile(
        boot_deltas,
        [100.0 * (alpha / 2.0), 100.0 * (1.0 - alpha / 2.0)],
    )
    stderr = float(np.std(boot_deltas, ddof=1))
    t_crit = _t_ppf(1.0 - alpha / 2.0, df=n_clusters - 1)

    ci_low = min(float(lo_pct), delta - t_crit * stderr)
    ci_high = max(float(hi_pct), delta + t_crit * stderr)

    # Two-sided bootstrap p-value centered at zero null
    centered = boot_deltas - delta
    p_value = float((np.sum(np.abs(centered) >= abs(delta)) + 1.0) / (n_bootstrap + 1.0))
    if stderr**2 > _ZERO_VARIANCE:
        p_value = max(p_value, _t_two_sided_p(delta / stderr, n_clusters - 1))
    else:
        p_value = max(p_value, 2.0 ** (1 - n_clusters))

    return PairedBootstrapResult(
        n_pairs=n,
        n_clusters=n_clusters,
        mean_a=mean_a,
        mean_b=mean_b,
        delta=delta,
        se=stderr,
        ci_low=ci_low,
        ci_high=ci_high,
        p_value=p_value,
    )


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Adjust p-values for multiple testing using the Holm-Bonferroni step-down method."""
    m = len(p_values)
    if m == 0:
        return []
    clean: list[float] = []
    for p in p_values:
        if isinstance(p, bool) or not isinstance(p, (int, float)):
            raise TypeError(f"p_values must contain real numbers, got {type(p).__name__}")
        pf = float(p)
        if not math.isfinite(pf) or pf < 0.0 or pf > 1.0:
            raise ValueError(f"Each p-value must be finite in [0, 1], got {p!r}")
        clean.append(pf)

    order = sorted(range(m), key=lambda idx: clean[idx])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, orig_idx in enumerate(order):
        val = min(1.0, (m - rank) * clean[orig_idx])
        running_max = max(running_max, val)
        adjusted[orig_idx] = running_max
    return adjusted


def _extract_log_scores(
    log: EvalLog,
    scorer_name: str | None,
    cluster_key: str | None,
) -> tuple[str, dict[tuple[str, int], tuple[float, str]]]:
    samples = log.samples or []
    resolved_scorer = scorer_name
    extracted: dict[tuple[str, int], tuple[float, str]] = {}

    for sample in samples:
        scores_map = sample.scores or {}
        if not scores_map:
            continue
        if resolved_scorer is None:
            resolved_scorer = next(iter(scores_map.keys()))
        if resolved_scorer not in scores_map:
            continue
        value = scores_map[resolved_scorer].value
        if _is_unscored(value):
            continue
        val = _extract_numeric_score(value)
        if cluster_key is not None:
            cid = _cluster_label(sample.metadata, cluster_key, sample.id, "metadata")
        else:
            cid = str(sample.id)
        key = (str(sample.id), int(sample.epoch))
        if key in extracted:
            raise ValueError(f"EvalLog contains duplicate sample id and epoch {key!r}")
        extracted[key] = (val, cid)

    if resolved_scorer is None:
        raise ValueError("EvalLog contains no scored samples")
    if not extracted:
        raise ValueError(f"EvalLog contains no samples scored by {resolved_scorer!r}")
    return resolved_scorer, extracted


def compare_eval_logs(
    log_a: EvalLog,
    log_b: EvalLog,
    *,
    scorer_name: str | None = None,
    cluster_key: str | None = None,
    confidence: float = 0.95,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> EvalLogComparison:
    """Pair two Inspect AI EvalLog runs by (sample_id, epoch) and compute paired CIs and McNemar.

    Computes ``log_a - log_b`` across matched ``(sample_id, epoch)`` pairs. When all matched
    scores are strictly binary (0.0 or 1.0), also computes ``mcnemar_exact``. Samples with a
    NaN score (Inspect's "unscored" marker) are skipped, as Inspect does for its own metrics.
    """
    resolved_a, map_a = _extract_log_scores(log_a, scorer_name, cluster_key)
    resolved_b, map_b = _extract_log_scores(log_b, resolved_a, cluster_key)
    if resolved_a != resolved_b:  # pragma: no cover - log_b is always read with resolved_a
        raise ValueError(f"Scorer mismatch between logs: {resolved_a!r} vs {resolved_b!r}")

    matched_keys = sorted(set(map_a.keys()) & set(map_b.keys()))
    if not matched_keys:
        raise ValueError("No overlapping (sample_id, epoch) pairs found between log_a and log_b")

    vals_a: list[float] = []
    vals_b: list[float] = []
    cids: list[str] = []
    for key in matched_keys:
        va, cid_a = map_a[key]
        vb, cid_b = map_b[key]
        if cid_a != cid_b:
            raise ValueError(
                f"Sample {key[0]!r} epoch {key[1]} has cluster {cid_a!r} in log_a "
                f"but {cid_b!r} in log_b"
            )
        vals_a.append(va)
        vals_b.append(vb)
        cids.append(cid_a)

    boot = paired_clustered_bootstrap(
        vals_a,
        vals_b,
        cids,
        confidence=confidence,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )

    is_binary = all(v in (0.0, 1.0) for v in vals_a) and all(v in (0.0, 1.0) for v in vals_b)
    mcn = mcnemar_exact(vals_a, vals_b) if is_binary else None

    return EvalLogComparison(
        scorer_name=resolved_a,
        n_matched_pairs=len(matched_keys),
        n_unmatched_a=len(map_a) - len(matched_keys),
        n_unmatched_b=len(map_b) - len(matched_keys),
        bootstrap=boot,
        mcnemar=mcn,
    )
