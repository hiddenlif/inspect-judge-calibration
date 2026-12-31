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
from inspect_judge_calibration._stratified import (
    StratifiedResult,
    StratumEstimate,
    stratified_ppi_estimate,
    stratified_rogan_gladen_estimate,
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
from inspect_judge_calibration.diagnostics import EvalLogDiagnostics, analyze_eval_log_diagnostics
from inspect_judge_calibration.metrics import (
    clustered_bootstrap_ci,
    ppi_mean,
    rogan_gladen,
    rogan_gladen_ci,
    stratified_ppi_mean,
    stratified_rogan_gladen,
)

__version__ = "0.3.0"

__all__ = [
    "CalibrationSummary",
    "ClusteredBootstrapResult",
    "ConfusionCounts",
    "EvalLogComparison",
    "EvalLogDiagnostics",
    "McNemarResult",
    "PPIResult",
    "PairedBootstrapResult",
    "RoganGladenCIResult",
    "StratifiedResult",
    "StratumEstimate",
    "__version__",
    "analyze_eval_log_diagnostics",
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
    "stratified_ppi_estimate",
    "stratified_ppi_mean",
    "stratified_rogan_gladen",
    "stratified_rogan_gladen_estimate",
]
