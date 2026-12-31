"""Compare two models on MedMCQA-style questions from two saved Inspect logs.

Run it without arguments to see it work on made-up data:

    python examples/medmcqa_paired_analysis.py

Or give it two of your own .eval files that answered the same questions:

    python examples/medmcqa_paired_analysis.py model_a.eval model_b.eval

Every sample needs ``subject_name`` in its metadata, and scores must be correct or incorrect.
The demo questions, answers, and accuracies are synthetic. They are not MedMCQA items and the
printed numbers say nothing about any real model. The demo makes no API calls.
"""

from __future__ import annotations

import argparse
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from inspect_ai import Task
from inspect_ai import eval as inspect_eval
from inspect_ai.dataset import Sample
from inspect_ai.log import EvalLog, read_eval_log
from inspect_ai.model import ModelOutput
from inspect_ai.scorer import CORRECT, answer
from inspect_ai.solver import Generate, Solver, TaskState, solver

from inspect_judge_calibration import (
    EvalLogDiagnostics,
    analyze_eval_log_diagnostics,
    compare_eval_logs,
    holm_bonferroni,
    mcnemar_exact,
)

CLUSTER_KEY = "subject_name"
SUBJECTS = (
    "Anatomy",
    "Biochemistry",
    "Dental",
    "Medicine",
    "Pathology",
    "Pharmacology",
    "Physiology",
    "Surgery",
)
QUESTIONS_PER_SUBJECT = 25


@solver
def canned_answers(outputs: dict[str, tuple[str, bool]]) -> Solver:
    """Return a prepared completion for each sample instead of calling a model."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        text, truncated = outputs[str(state.sample_id)]
        state.output = ModelOutput.from_content(
            "demo", text, stop_reason="max_tokens" if truncated else "stop"
        )
        return state

    return solve


def write_demo_log(name: str, accuracy: float, seed: int, log_dir: Path) -> Path:
    """Write one .eval log whose accuracy varies by subject around ``accuracy``."""
    rng = np.random.default_rng(seed)
    samples: list[Sample] = []
    outputs: dict[str, tuple[str, bool]] = {}
    for subject in SUBJECTS:
        subject_accuracy = float(np.clip(accuracy + rng.normal(0.0, 0.15), 0.05, 0.95))
        for i in range(QUESTIONS_PER_SUBJECT):
            sample_id = f"{subject.lower()}-{i:02d}"
            is_correct = rng.random() < subject_accuracy
            truncated = rng.random() < 0.03
            reasoning = "Reasoning step. " * int(rng.integers(2, 12))
            # The answer comes first, so a completion cut short in the reasoning is still scored.
            text = f"ANSWER: {'A' if is_correct else 'B'}\n{reasoning}"
            outputs[sample_id] = (text, truncated)
            samples.append(
                Sample(
                    id=sample_id,
                    input=f"Synthetic {subject} question {i}",
                    target="A",
                    metadata={CLUSTER_KEY: subject},
                )
            )
    log = inspect_eval(
        Task(name=name, dataset=samples, solver=canned_answers(outputs), scorer=answer("letter")),
        model="mockllm/model",
        log_dir=str(log_dir),
        log_format="eval",
        display="none",
    )[0]
    if log.status != "success":
        raise RuntimeError(f"Demo eval {name} ended with status {log.status}")
    return Path(log.location)


def binary_scores(log: EvalLog, scorer_name: str) -> dict[tuple[str, int], tuple[str, int]]:
    """Map (sample id, epoch) to (subject, 0 or 1) for every scored sample."""
    return {
        (str(s.id), s.epoch): (
            str(s.metadata[CLUSTER_KEY]),
            int(s.scores[scorer_name].value in (CORRECT, 1)),
        )
        for s in log.samples or []
        if s.scores and scorer_name in s.scores
    }


def optional(value: float | None, spec: str = ".3f") -> str:
    return "n/a" if value is None else format(value, spec)


def print_diagnostics(label: str, d: EvalLogDiagnostics) -> None:
    print(f"\n{label}: accuracy {optional(d.mean_score)} on {d.n_numeric} scored samples")
    print(
        f"  standard error: {optional(d.se_naive, '.4f')} if samples were independent, "
        f"{optional(d.se_clustered, '.4f')} clustered by {d.cluster_key} "
        f"(ratio {optional(d.se_inflation, '.2f')})"
    )
    print(
        f"  completion length vs score: Pearson {optional(d.length_score_pearson)}, "
        f"Spearman {optional(d.length_score_spearman)}"
    )
    print(
        f"  invalid samples: {d.invalid_rate:.1%} (NOANSWER {d.n_noanswer}, "
        f"PARTIAL {d.n_partial}, missing {d.n_missing}, truncated {d.n_truncated})"
    )


def analyze(path_a: Path, path_b: Path) -> None:
    log_a = read_eval_log(str(path_a))
    log_b = read_eval_log(str(path_b))

    cmp = compare_eval_logs(log_a, log_b, cluster_key=CLUSTER_KEY)
    boot = cmp.bootstrap
    print(f"Scorer {cmp.scorer_name!r}: {cmp.n_matched_pairs} matched pairs")
    print(
        f"Accuracy A - B: {boot.delta:+.3f}, 95% CI [{boot.ci_low:+.3f}, {boot.ci_high:+.3f}] "
        f"from {boot.n_clusters} {CLUSTER_KEY} clusters, p = {boot.p_value:.4f}"
    )
    if cmp.mcnemar is None:
        raise SystemExit("The scores aren't all 0 or 1, so McNemar tests don't apply.")
    print(f"McNemar p = {cmp.mcnemar.p_value:.4f} (treats questions as independent)")

    # One McNemar test per subject, adjusted for running several tests.
    scores_a = binary_scores(log_a, cmp.scorer_name)
    scores_b = binary_scores(log_b, cmp.scorer_name)
    by_subject: dict[str, tuple[list[int], list[int]]] = defaultdict(lambda: ([], []))
    for key in sorted(scores_a.keys() & scores_b.keys()):
        subject, a = scores_a[key]
        by_subject[subject][0].append(a)
        by_subject[subject][1].append(scores_b[key][1])
    subjects = sorted(by_subject)
    tests = [mcnemar_exact(*by_subject[s]) for s in subjects]
    adjusted = holm_bonferroni([t.p_value for t in tests])

    print(f"\n{'subject':<16}{'n':>4}{'A':>7}{'B':>7}{'A - B':>8}{'p':>8}{'Holm p':>8}")
    for subject, test, p_adj in zip(subjects, tests, adjusted, strict=True):
        print(
            f"{subject:<16}{test.n_pairs:>4}{test.rate_a:>7.2f}{test.rate_b:>7.2f}"
            f"{test.delta:>+8.2f}{test.p_value:>8.3f}{p_adj:>8.3f}"
        )

    print_diagnostics("Model A", analyze_eval_log_diagnostics(log_a, CLUSTER_KEY))
    print_diagnostics("Model B", analyze_eval_log_diagnostics(log_b, CLUSTER_KEY))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Paired comparison of two Inspect .eval logs")
    parser.add_argument("logs", nargs="*", type=Path, help="two .eval files (omit for the demo)")
    args = parser.parse_args(argv)
    if len(args.logs) == 2:
        analyze(*args.logs)
    elif not args.logs:
        print("Synthetic demo data. These numbers don't describe any real model.\n")
        with tempfile.TemporaryDirectory() as tmp:
            analyze(
                write_demo_log("demo_model_a", 0.72, 1, Path(tmp)),
                write_demo_log("demo_model_b", 0.58, 2, Path(tmp)),
            )
    else:
        parser.error("give two .eval files, or none to run the demo")


if __name__ == "__main__":
    main()
