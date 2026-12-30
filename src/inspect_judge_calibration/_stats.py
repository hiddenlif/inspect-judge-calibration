"""Pure-NumPy statistical estimators for calibrated LLM-as-judge evaluation.

Implements:
- Judge confusion-matrix summaries (sensitivity, specificity, Youden's J, Cohen's kappa)
- Rogan-Gladen (1978) prevalence correction and delta-method calibration-aware intervals
- Prediction-Powered Inference (PPI) and power-tuned PPI++ (Angelopoulos et al., 2023)
- Size-weighted clustered bootstrap intervals with finite-cluster Student-t envelope
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ConfusionCounts:
    """2x2 confusion counts for a binary judge against human ground-truth labels."""

    tp: int
    fn: int
    tn: int
    fp: int

    @property
    def n_positive(self) -> int:
        return self.tp + self.fn

    @property
    def n_negative(self) -> int:
        return self.tn + self.fp

    @property
    def total(self) -> int:
        return self.tp + self.fn + self.tn + self.fp


@dataclass(frozen=True)
class CalibrationSummary:
    """Judge calibration statistics computed on a human-labeled calibration slice."""

    counts: ConfusionCounts
    sensitivity: float | None
    specificity: float | None
    youden_j: float | None
    cohen_kappa: float | None


@dataclass(frozen=True)
class RoganGladenCIResult:
    """Rogan-Gladen prevalence point estimate and calibration-aware confidence interval."""

    prevalence: float
    raw_prevalence: float
    se: float
    ci_low: float
    ci_high: float
    observed_rate: float
    sensitivity: float
    specificity: float
    youden_j: float
    n_eval: int
    n_cal_pos: int
    n_cal_neg: int


@dataclass(frozen=True)
class PPIResult:
    """Prediction-Powered Inference (PPI / PPI++) point estimate and confidence interval."""

    estimate: float
    raw_estimate: float
    se: float
    ci_low: float
    ci_high: float
    naive_mean: float
    rectifier: float
    lambda_hat: float
    n_eval: int
    n_cal: int


@dataclass(frozen=True)
class ClusteredBootstrapResult:
    """Cluster-resampled mean estimate and confidence interval."""

    mean: float
    se: float
    ci_low: float
    ci_high: float
    n_observations: int
    n_clusters: int


def _validate_unit_probability(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out) or out < 0.0 or out > 1.0:
        raise ValueError(f"{name} must be a finite number in [0, 1], got {value!r}")
    return out


def _validate_confidence(confidence: float) -> float:
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise TypeError(f"confidence must be a real number, got {type(confidence).__name__}")
    out = float(confidence)
    if not math.isfinite(out) or out <= 0.0 or out >= 1.0:
        raise ValueError(f"confidence must be strictly between 0 and 1, got {confidence!r}")
    return out


def _validate_min_youden(min_youden: float) -> float:
    if isinstance(min_youden, bool) or not isinstance(min_youden, (int, float)):
        raise TypeError(f"min_youden must be a real number, got {type(min_youden).__name__}")
    out = float(min_youden)
    if not math.isfinite(out) or out < 0.0 or out >= 1.0:
        raise ValueError(f"min_youden must be finite and in [0, 1), got {min_youden!r}")
    return out


def _validate_non_negative_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")
    return value


def _norm_ppf(p: float) -> float:
    """Inverse standard normal CDF via Peter Acklam's rational approximation (rel err < 1.15e-9)."""
    if not 0.0 < p < 1.0:
        raise ValueError(f"Normal quantile requires 0 < p < 1, got {p}")

    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )

    p_low = 0.02425
    p_high = 1.0 - p_low

    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p <= p_high:
        q = p - 0.5
        r = q * q
        return (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
            * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
    )


def _beta_cf(a: float, b: float, x: float) -> float:
    """Lentz's continued fraction for the regularized incomplete beta function."""
    tiny = 1e-300
    eps = 3e-16
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, 201):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _reg_inc_beta(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    front = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _beta_cf(a, b, x) / a
    return 1.0 - front * _beta_cf(b, a, 1.0 - x) / b


def _t_ppf(p: float, df: int) -> float:
    """Inverse Student-t CDF via bisection on the regularized incomplete beta CDF."""
    if not 0.0 < p < 1.0:
        raise ValueError(f"Student-t quantile requires 0 < p < 1, got {p}")
    if df < 1:
        raise ValueError(f"Student-t quantile requires df >= 1, got {df}")
    if p == 0.5:
        return 0.0
    if p < 0.5:
        return -_t_ppf(1.0 - p, df)

    def cdf(t_val: float) -> float:
        x = df / (df + t_val * t_val)
        return 1.0 - 0.5 * _reg_inc_beta(df / 2.0, 0.5, x)

    hi = 1.0
    while cdf(hi) < p:
        hi *= 2.0
    lo = 0.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if cdf(mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _coerce_binary_01(value: object) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int) and value in (0, 1):
        return value
    if isinstance(value, float) and math.isfinite(value) and value in (0.0, 1.0):
        return int(value)
    raise ValueError(f"Expected binary 0/1 value, got {value!r}")


def judge_confusion_counts(
    predictions: Sequence[int | float | bool],
    labels: Sequence[int | float | bool],
) -> ConfusionCounts:
    """Count (tp, fn, tn, fp) for binary judge predictions against binary human labels."""
    if len(predictions) != len(labels):
        raise ValueError(
            "predictions and labels must have the same length, "
            f"got {len(predictions)} and {len(labels)}"
        )
    tp = fn = tn = fp = 0
    for pred, label in zip(predictions, labels, strict=True):
        p = _coerce_binary_01(pred)
        y = _coerce_binary_01(label)
        if p == 1 and y == 1:
            tp += 1
        elif p == 0 and y == 1:
            fn += 1
        elif p == 0 and y == 0:
            tn += 1
        else:
            fp += 1
    return ConfusionCounts(tp=tp, fn=fn, tn=tn, fp=fp)


def calibration_summary(
    predictions: Sequence[int | float | bool],
    labels: Sequence[int | float | bool],
) -> CalibrationSummary:
    """Compute sensitivity, specificity, Youden's J, and Cohen's kappa on a calibration slice."""
    counts = judge_confusion_counts(predictions, labels)
    n = counts.total
    if n == 0:
        return CalibrationSummary(
            counts=counts,
            sensitivity=None,
            specificity=None,
            youden_j=None,
            cohen_kappa=None,
        )

    se = counts.tp / counts.n_positive if counts.n_positive > 0 else None
    sp = counts.tn / counts.n_negative if counts.n_negative > 0 else None
    youden = (se + sp - 1.0) if (se is not None and sp is not None) else None

    p_obs = (counts.tp + counts.tn) / n
    p_pred = (counts.tp + counts.fp) / n
    p_gold = (counts.tp + counts.fn) / n
    p_exp = p_pred * p_gold + (1.0 - p_pred) * (1.0 - p_gold)
    kappa = (p_obs - p_exp) / (1.0 - p_exp) if abs(1.0 - p_exp) > 1e-12 else 1.0

    return CalibrationSummary(
        counts=counts,
        sensitivity=se,
        specificity=sp,
        youden_j=youden,
        cohen_kappa=kappa,
    )


def rogan_gladen_point(
    observed_rate: float,
    sensitivity: float,
    specificity: float,
    *,
    clip: bool = True,
    min_youden: float = 1e-9,
) -> float:
    """Compute the Rogan-Gladen (1978) corrected prevalence from observed rate, Se, and Sp."""
    p_hat = _validate_unit_probability("observed_rate", observed_rate)
    se = _validate_unit_probability("sensitivity", sensitivity)
    sp = _validate_unit_probability("specificity", specificity)
    tol = _validate_min_youden(min_youden)

    youden_j = se + sp - 1.0
    if youden_j <= tol:
        raise ValueError(
            f"Rogan-Gladen estimator requires sensitivity + specificity - 1 > {tol}, "
            f"got {youden_j:.6g} (sensitivity={se}, specificity={sp})"
        )

    raw = (p_hat + sp - 1.0) / youden_j
    if clip:
        return min(1.0, max(0.0, raw))
    return raw


def rogan_gladen_ci_estimate(
    observed_positives: int,
    n_eval: int,
    *,
    tp: int,
    fn: int,
    tn: int,
    fp: int,
    confidence: float = 0.95,
    clip: bool = True,
    min_youden: float = 1e-9,
) -> RoganGladenCIResult:
    """Compute Rogan-Gladen prevalence and delta-method CI propagating calibration error.

    Uses the Rogan & Gladen (1978, Am. J. Epidemiol.) variance estimator:
        Var(theta_hat) = (1 / J^2) * [
            p_hat * (1 - p_hat) / n_eval
            + theta_var^2 * Se * (1 - Se) / n_cal_pos
            + (1 - theta_var)^2 * Sp * (1 - Sp) / n_cal_neg
        ]
    where theta_var is clamped to [0, 1] so boundary estimates stay well-behaved.
    """
    n_eval_i = _validate_non_negative_int("n_eval", n_eval)
    obs_pos_i = _validate_non_negative_int("observed_positives", observed_positives)
    if obs_pos_i > n_eval_i:
        raise ValueError(f"observed_positives ({obs_pos_i}) cannot exceed n_eval ({n_eval_i})")

    tp_i = _validate_non_negative_int("tp", tp)
    fn_i = _validate_non_negative_int("fn", fn)
    tn_i = _validate_non_negative_int("tn", tn)
    fp_i = _validate_non_negative_int("fp", fp)
    conf = _validate_confidence(confidence)
    tol = _validate_min_youden(min_youden)

    n_cal_pos = tp_i + fn_i
    n_cal_neg = tn_i + fp_i
    if n_cal_pos == 0 or n_cal_neg == 0:
        raise ValueError(
            "Calibration set must contain at least one positive (tp + fn > 0) "
            "and one negative (tn + fp > 0) example; "
            f"got n_cal_pos={n_cal_pos}, n_cal_neg={n_cal_neg}"
        )

    se_hat = tp_i / n_cal_pos
    sp_hat = tn_i / n_cal_neg
    youden_j = se_hat + sp_hat - 1.0
    if youden_j <= tol:
        raise ValueError(
            f"Rogan-Gladen estimator requires sensitivity + specificity - 1 > {tol}, "
            f"got {youden_j:.6g} (sensitivity={se_hat:.4f}, specificity={sp_hat:.4f})"
        )

    if n_eval_i == 0:
        return RoganGladenCIResult(
            prevalence=0.0,
            raw_prevalence=0.0,
            se=0.0,
            ci_low=0.0,
            ci_high=0.0,
            observed_rate=0.0,
            sensitivity=se_hat,
            specificity=sp_hat,
            youden_j=youden_j,
            n_eval=0,
            n_cal_pos=n_cal_pos,
            n_cal_neg=n_cal_neg,
        )

    p_hat = obs_pos_i / n_eval_i
    raw = (p_hat + sp_hat - 1.0) / youden_j
    theta_clamped = min(1.0, max(0.0, raw))
    prevalence = theta_clamped if clip else raw

    var_p = p_hat * (1.0 - p_hat) / n_eval_i
    var_se = se_hat * (1.0 - se_hat) / n_cal_pos
    var_sp = sp_hat * (1.0 - sp_hat) / n_cal_neg
    var_theta = (
        var_p
        + (theta_clamped * theta_clamped) * var_se
        + ((1.0 - theta_clamped) ** 2) * var_sp
    ) / (youden_j * youden_j)
    stderr = math.sqrt(max(0.0, var_theta))

    z = _norm_ppf(0.5 + 0.5 * conf)
    ci_low = prevalence - z * stderr
    ci_high = prevalence + z * stderr
    if clip:
        ci_low = min(1.0, max(0.0, ci_low))
        ci_high = min(1.0, max(0.0, ci_high))

    return RoganGladenCIResult(
        prevalence=prevalence,
        raw_prevalence=raw,
        se=stderr,
        ci_low=ci_low,
        ci_high=ci_high,
        observed_rate=p_hat,
        sensitivity=se_hat,
        specificity=sp_hat,
        youden_j=youden_j,
        n_eval=n_eval_i,
        n_cal_pos=n_cal_pos,
        n_cal_neg=n_cal_neg,
    )


def ppi_estimate(
    eval_predictions: Sequence[float],
    cal_predictions: Sequence[float],
    cal_labels: Sequence[float],
    *,
    confidence: float = 0.95,
    power_tuning: bool = True,
    clip: bool = False,
) -> PPIResult:
    """Compute Prediction-Powered Inference (PPI / PPI++) mean estimate and CI.

    Estimator (Angelopoulos et al., Science 2023; PPI++ 2023):
        theta_hat = lam * mean(f_eval) + mean(y_cal - lam * f_cal)
    When power_tuning=True, sets lam = clip(Cov(y_cal, f_cal) / ((1 + n_cal/n_eval) * Var(f)), 0, 1)
    using pooled Var(f); when power_tuning=False, sets lam = 1.0 (classical PPI).
    """
    conf = _validate_confidence(confidence)
    if len(cal_predictions) != len(cal_labels):
        raise ValueError(
            "cal_predictions and cal_labels must have equal length, "
            f"got {len(cal_predictions)} and {len(cal_labels)}"
        )
    n_cal = len(cal_predictions)
    if n_cal < 2:
        raise ValueError(f"PPI requires at least 2 calibration samples, got {n_cal}")

    f_cal = np.asarray(cal_predictions, dtype=float)
    y_cal = np.asarray(cal_labels, dtype=float)
    if not (np.all(np.isfinite(f_cal)) and np.all(np.isfinite(y_cal))):
        raise ValueError("cal_predictions and cal_labels must contain only finite numbers")

    n_eval = len(eval_predictions)
    if n_eval == 0:
        return PPIResult(
            estimate=0.0,
            raw_estimate=0.0,
            se=0.0,
            ci_low=0.0,
            ci_high=0.0,
            naive_mean=0.0,
            rectifier=0.0,
            lambda_hat=0.0,
            n_eval=0,
            n_cal=n_cal,
        )

    f_eval = np.asarray(eval_predictions, dtype=float)
    if not np.all(np.isfinite(f_eval)):
        raise ValueError("eval_predictions must contain only finite numbers")

    naive_mean = float(np.mean(f_eval))
    var_f_eval = float(np.var(f_eval, ddof=1)) if n_eval > 1 else 0.0

    if power_tuning:
        # Estimate Cov(Y, f) on calibration set and Var(f) pooled across eval + cal
        cov_yf = float(np.cov(y_cal, f_cal, ddof=1)[0, 1])
        f_pooled = np.concatenate([f_cal, f_eval])
        var_f_pooled = float(np.var(f_pooled, ddof=1)) if len(f_pooled) > 1 else 0.0
        if var_f_pooled <= 1e-12:
            lam = 0.0
        else:
            lam_raw = cov_yf / ((1.0 + n_cal / n_eval) * var_f_pooled)
            lam = min(1.0, max(0.0, lam_raw))
    else:
        lam = 1.0

    rectifier_vals = y_cal - lam * f_cal
    rectifier = float(np.mean(rectifier_vals))
    raw_estimate = lam * naive_mean + rectifier
    estimate = min(1.0, max(0.0, raw_estimate)) if clip else raw_estimate

    var_rect = float(np.var(rectifier_vals, ddof=1))
    var_ppi = (lam * lam * var_f_eval) / n_eval + var_rect / n_cal
    stderr = math.sqrt(max(0.0, var_ppi))

    z = _norm_ppf(0.5 + 0.5 * conf)
    ci_low = estimate - z * stderr
    ci_high = estimate + z * stderr
    if clip:
        ci_low = min(1.0, max(0.0, ci_low))
        ci_high = min(1.0, max(0.0, ci_high))

    return PPIResult(
        estimate=estimate,
        raw_estimate=raw_estimate,
        se=stderr,
        ci_low=ci_low,
        ci_high=ci_high,
        naive_mean=naive_mean,
        rectifier=rectifier,
        lambda_hat=lam,
        n_eval=n_eval,
        n_cal=n_cal,
    )


def clustered_bootstrap_estimate(
    values: Sequence[float],
    cluster_ids: Sequence[str],
    *,
    confidence: float = 0.95,
    n_bootstrap: int = 2000,
    seed: int = 42,
    clip: bool = False,
) -> ClusteredBootstrapResult:
    """Compute size-weighted cluster bootstrap mean and CI with Student-t envelope."""
    conf = _validate_confidence(confidence)
    if isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, int) or n_bootstrap < 100:
        raise ValueError(f"n_bootstrap must be an integer >= 100, got {n_bootstrap!r}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(f"seed must be an integer, got {type(seed).__name__}")
    if len(values) != len(cluster_ids):
        raise ValueError(
            "values and cluster_ids must have equal length, "
            f"got {len(values)} and {len(cluster_ids)}"
        )

    n_obs = len(values)
    if n_obs == 0:
        return ClusteredBootstrapResult(
            mean=0.0,
            se=0.0,
            ci_low=0.0,
            ci_high=0.0,
            n_observations=0,
            n_clusters=0,
        )

    arr = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(arr)):
        raise ValueError("values must contain only finite numbers")

    groups: dict[str, list[int]] = {}
    for idx, cid in enumerate(cluster_ids):
        groups.setdefault(str(cid), []).append(idx)

    cluster_means = np.array([float(np.mean(arr[idxs])) for idxs in groups.values()], dtype=float)
    cluster_weights = np.array([len(idxs) for idxs in groups.values()], dtype=float)
    n_clusters = len(cluster_means)
    mean_est = float(np.mean(arr))

    if n_clusters == 1:
        val = min(1.0, max(0.0, mean_est)) if clip else mean_est
        return ClusteredBootstrapResult(
            mean=val,
            se=0.0,
            ci_low=val,
            ci_high=val,
            n_observations=n_obs,
            n_clusters=1,
        )

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_clusters, size=(n_bootstrap, n_clusters))
    w_draws = cluster_weights[draws]
    boot_means = np.sum(cluster_means[draws] * w_draws, axis=1) / np.sum(w_draws, axis=1)

    # Small-sample cluster variance inflation factor sqrt(C / (C - 1))
    scale = math.sqrt(n_clusters / (n_clusters - 1))
    boot_means = mean_est + (boot_means - float(np.mean(boot_means))) * scale

    alpha = 1.0 - conf
    lo_pct, hi_pct = np.percentile(boot_means, [100.0 * (alpha / 2.0), 100.0 * (1.0 - alpha / 2.0)])
    stderr = float(np.std(boot_means, ddof=1))
    t_crit = _t_ppf(1.0 - alpha / 2.0, df=n_clusters - 1)

    ci_low = min(float(lo_pct), mean_est - t_crit * stderr)
    ci_high = max(float(hi_pct), mean_est + t_crit * stderr)
    if clip:
        mean_est = min(1.0, max(0.0, mean_est))
        ci_low = min(1.0, max(0.0, ci_low))
        ci_high = min(1.0, max(0.0, ci_high))

    return ClusteredBootstrapResult(
        mean=mean_est,
        se=stderr,
        ci_low=ci_low,
        ci_high=ci_high,
        n_observations=n_obs,
        n_clusters=n_clusters,
    )
