"""Calibrated LLM-as-judge evaluation metrics and paired comparison tools for Inspect AI."""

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
from inspect_judge_calibration.compare import (
    EvalLogComparison,
    McNemarResult,
    PairedBootstrapResult,
    compare_eval_logs,
    holm_bonferroni,
    mcnemar_exact,
    paired_clustered_bootstrap,
)
from inspect_judge_calibration.metrics import (
    clustered_bootstrap_ci,
    ppi_mean,
    rogan_gladen,
    rogan_gladen_ci,
)

__version__ = "0.2.1"

__all__ = [
    "CalibrationSummary",
    "ClusteredBootstrapResult",
    "ConfusionCounts",
    "EvalLogComparison",
    "McNemarResult",
    "PPIResult",
    "PairedBootstrapResult",
    "RoganGladenCIResult",
    "__version__",
    "calibration_summary",
    "clustered_bootstrap_ci",
    "clustered_bootstrap_estimate",
    "compare_eval_logs",
    "holm_bonferroni",
    "judge_confusion_counts",
    "mcnemar_exact",
    "paired_clustered_bootstrap",
    "ppi_estimate",
    "ppi_mean",
    "rogan_gladen",
    "rogan_gladen_ci",
    "rogan_gladen_ci_estimate",
    "rogan_gladen_point",
]
