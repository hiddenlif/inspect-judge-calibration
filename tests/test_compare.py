"""Tests for paired model comparisons (McNemar, clustered bootstrap, Holm-Bonferroni, EvalLog)."""

from __future__ import annotations

import math

import pytest
from inspect_ai import Task
from inspect_ai import eval as inspect_eval
from inspect_ai.dataset import Sample
from inspect_ai.scorer import match

from inspect_judge_calibration import (
    compare_eval_logs,
    holm_bonferroni,
    mcnemar_exact,
    paired_clustered_bootstrap,
)


def test_mcnemar_exact_known_discordant_pairs() -> None:
    # 10 pairs where A wins and B loses, 1 pair where B wins and A loses => exact two-sided p
    a = [1] * 20 + [0] * 10 + [1] * 10 + [0] * 1
    b = [1] * 20 + [0] * 10 + [0] * 10 + [1] * 1
    res = mcnemar_exact(a, b)
    expected_p = 2.0 * (math.comb(11, 0) + math.comb(11, 1)) * (0.5**11)
    assert res.n_pairs == 41
    assert (res.both_correct, res.both_incorrect, res.a_only, res.b_only) == (20, 10, 10, 1)
    assert res.delta == pytest.approx(9 / 41)
    assert res.p_value == pytest.approx(expected_p, rel=1e-12)
    assert res.odds_ratio == pytest.approx(10.0)


def test_mcnemar_exact_zero_discordant_pairs() -> None:
    res = mcnemar_exact([1, 0, 1, 0], [1, 0, 1, 0])
    assert res.delta == 0.0
    assert res.p_value == 1.0
    assert res.odds_ratio is None


def test_paired_clustered_bootstrap_detects_clear_delta() -> None:
    # 20 clusters x 2 observations where A beats B by +0.5 in 16 clusters and ties in 4
    scores_a: list[float] = []
    scores_b: list[float] = []
    cids: list[str] = []
    for i in range(20):
        for _ in range(2):
            cids.append(f"doc-{i}")
            if i < 16:
                scores_a.append(1.0)
                scores_b.append(0.5)
            else:
                scores_a.append(0.5)
                scores_b.append(0.5)

    res = paired_clustered_bootstrap(scores_a, scores_b, cids, n_bootstrap=2000, seed=42)
    assert res.n_pairs == 40
    assert res.n_clusters == 20
    assert res.delta == pytest.approx(0.4)
    assert res.ci_low > 0.2
    assert res.ci_high < 0.6
    assert res.p_value < 0.01


def test_holm_bonferroni_step_down_monotonicity() -> None:
    adjusted = holm_bonferroni([0.04, 0.005, 0.02, 0.50])
    # Sorted: 0.005*4=0.02, 0.02*3=0.06, 0.04*2=0.08, 0.50*1=0.50
    assert adjusted == pytest.approx([0.08, 0.02, 0.06, 0.50])

    # Check step-down monotonicity enforcement: [0.01, 0.012] => [0.02, max(0.02, 0.012)=0.02]
    assert holm_bonferroni([0.01, 0.012]) == pytest.approx([0.02, 0.02])
    assert holm_bonferroni([]) == []


def test_compare_eval_logs_pairs_real_inspect_runs() -> None:
    samples_a = [
        Sample(
            id=f"q-{i}",
            input=f"prompt {i}",
            target="Default output from mockllm/model." if i < 6 else "other",
            metadata={"family": f"fam-{i // 2}"},
        )
        for i in range(8)
    ]
    samples_b = [
        Sample(
            id=f"q-{i}",
            input=f"prompt {i}",
            target="Default output from mockllm/model." if i < 2 else "other",
            metadata={"family": f"fam-{i // 2}"},
        )
        for i in range(8)
    ]
    log_a = inspect_eval(
        Task(dataset=samples_a, scorer=match()),
        model="mockllm/model",
        log_dir=None,
        display="none",
    )[0]
    log_b = inspect_eval(
        Task(dataset=samples_b, scorer=match()),
        model="mockllm/model",
        log_dir=None,
        display="none",
    )[0]

    cmp = compare_eval_logs(log_a, log_b, cluster_key="family", n_bootstrap=500, seed=7)
    assert cmp.scorer_name == "match"
    assert cmp.n_matched_pairs == 8
    assert cmp.n_unmatched_a == 0
    assert cmp.n_unmatched_b == 0
    assert cmp.bootstrap.delta == pytest.approx(0.5)
    assert cmp.bootstrap.n_clusters == 4
    assert cmp.mcnemar is not None
    assert (cmp.mcnemar.a_only, cmp.mcnemar.b_only) == (4, 0)
