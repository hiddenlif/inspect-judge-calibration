"""Calibrated LLM-as-judge evaluation metrics for Inspect AI."""

from inspect_judge_calibration._stats import (
    CalibrationSummary,
    ClusteredBootstrapResult,
    ConfusionCounts,
    PPIResult,
    RoganGladenCIResult,
    calibration_summary,
    clustered_bootstrap_estimate,
    judge_confusion_counts,
    ppi_estimate,
    rogan_gladen_ci_estimate,
    rogan_gladen_point,
)
from inspect_judge_calibration.metrics import (
    clustered_bootstrap_ci,
    ppi_mean,
    rogan_gladen,
    rogan_gladen_ci,
)

__version__ = "0.1.0"

__all__ = [
    "CalibrationSummary",
    "ClusteredBootstrapResult",
    "ConfusionCounts",
    "PPIResult",
    "RoganGladenCIResult",
    "__version__",
    "calibration_summary",
    "clustered_bootstrap_ci",
    "clustered_bootstrap_estimate",
    "judge_confusion_counts",
    "ppi_estimate",
    "ppi_mean",
    "rogan_gladen",
    "rogan_gladen_ci",
    "rogan_gladen_ci_estimate",
    "rogan_gladen_point",
]
