"""Tests for analyze_eval_log_diagnostics and the example script."""

from __future__ import annotations

import math
import runpy
from pathlib import Path

import numpy as np
import pytest
from inspect_ai.log import EvalConfig, EvalDataset, EvalLog, EvalSample, EvalSpec
from inspect_ai.model import ModelOutput, ModelUsage
from inspect_ai.scorer import Score

from inspect_judge_calibration import analyze_eval_log_diagnostics
from inspect_judge_calibration.diagnostics import _average_ranks

EXAMPLE = Path(__file__).parent.parent / "examples" / "medmcqa_paired_analysis.py"


def _sample(
    idx: int,
    value: object,
    *,
    length: int = 10,
    stop: str = "stop",
    group: object = "g",
    epoch: int = 1,
    tokens: int | None = None,
) -> EvalSample:
    output = ModelOutput.from_content("m", "x" * length, stop_reason=stop)  # type: ignore[arg-type]
    if tokens is not None:
        output.usage = ModelUsage(output_tokens=tokens)
    return EvalSample(
        id=f"q{idx}",
        epoch=epoch,
        input="x",
        target="t",
        output=output,
        scores=None if value is None else {"judge": Score(value=value)},  # type: ignore[arg-type]
        metadata={"group": group},
    )


def _log(samples: list[EvalSample] | None) -> EvalLog:
    spec = EvalSpec(
        created="2026-01-01T00:00:00+00:00",
        task="t",
        dataset=EvalDataset(),
        model="m",
        config=EvalConfig(),
    )
    return EvalLog(eval=spec, samples=samples)


def test_cluster_inflation_for_identical_cluster_members() -> None:
    # 10 clusters of 8 identical scores: SE ratio is sqrt(8) up to small-sample factors
    samples = [_sample(i, int(i // 8 < 5), group=f"c{i // 8}") for i in range(80)]
    d = analyze_eval_log_diagnostics(_log(samples), "group")
    assert (d.n_samples, d.n_numeric, d.n_clusters) == (80, 80, 10)
    assert d.mean_score == 0.5
    assert d.se_naive == pytest.approx(math.sqrt(0.25 / 79))
    assert d.se_clustered == pytest.approx(math.sqrt(0.25 / 9))
    assert d.se_inflation == pytest.approx(math.sqrt(79 / 9))


def test_default_clusters_are_sample_ids() -> None:
    single = analyze_eval_log_diagnostics(_log([_sample(i, i % 2) for i in range(10)]))
    assert single.se_inflation == pytest.approx(1.0)
    repeated = [_sample(i, i % 2, epoch=e) for i in range(10) for e in (1, 2, 3)]
    assert repeated.pop().epoch == 3  # uneven epochs
    d = analyze_eval_log_diagnostics(_log(repeated))
    assert (d.n_numeric, d.n_clusters) == (29, 10)
    assert d.se_inflation is not None and d.se_inflation > 1.5


def test_length_correlations() -> None:
    lengths = [1, 2, 4, 8, 1000]
    scores = [0.1, 0.2, 0.3, 0.4, 0.5]
    samples = [_sample(i, scores[i], length=lengths[i]) for i in range(5)]
    d = analyze_eval_log_diagnostics(_log(samples))
    assert d.length_score_spearman == pytest.approx(1.0)
    assert d.length_score_pearson == pytest.approx(float(np.corrcoef(lengths, scores)[0, 1]))
    assert d.mean_length == 203.0
    # Ranks of ties are averaged
    assert _average_ranks(np.array([3.0, 1.0, 3.0, 2.0])).tolist() == [3.5, 1.0, 3.5, 2.0]


def test_token_lengths() -> None:
    samples = [_sample(i, i, tokens=t) for i, t in enumerate([5, 7, 9])]
    d = analyze_eval_log_diagnostics(_log(samples), length_unit="tokens")
    assert d.mean_length == 7.0
    assert d.length_score_pearson == pytest.approx(1.0)
    with pytest.raises(ValueError, match="token usage"):
        analyze_eval_log_diagnostics(_log([_sample(0, 1)]), length_unit="tokens")
    with pytest.raises(ValueError, match="length_unit"):
        analyze_eval_log_diagnostics(_log(samples), length_unit="words")  # type: ignore[arg-type]


def test_invalid_scores_are_counted_once_per_sample() -> None:
    samples = [
        _sample(0, "C"),
        _sample(1, "I"),
        _sample(2, "N"),
        _sample(3, "P"),
        _sample(4, None),
        _sample(5, math.nan),
        _sample(6, "C", stop="max_tokens"),
        _sample(7, "N", stop="length"),  # Inspect stores this as max_tokens
        _sample(8, "I", stop="model_length"),
        _sample(9, "C"),
    ]
    d = analyze_eval_log_diagnostics(_log(samples))
    assert (d.n_noanswer, d.n_partial, d.n_missing, d.n_truncated) == (2, 1, 2, 3)
    assert d.n_invalid == 7
    assert d.invalid_rate == 0.7
    assert (d.noanswer_rate, d.partial_rate) == (0.2, 0.1)
    assert (d.missing_rate, d.truncated_rate) == (0.2, 0.3)
    assert d.n_numeric == 5
    assert d.mean_score == pytest.approx(0.6)


def test_undefined_statistics_are_none() -> None:
    constant = analyze_eval_log_diagnostics(_log([_sample(i, 1, length=i) for i in range(5)]))
    assert constant.length_score_pearson is None
    assert constant.length_score_spearman is None
    assert constant.se_inflation is None

    one_cluster = analyze_eval_log_diagnostics(_log([_sample(i, i % 2) for i in range(4)]), "group")
    assert one_cluster.se_naive is not None
    assert one_cluster.se_clustered is None

    none_valid = analyze_eval_log_diagnostics(_log([_sample(0, "N")]))
    assert none_valid.mean_score is None
    assert none_valid.mean_length is None
    assert none_valid.invalid_rate == 1.0


def test_sample_without_model_output() -> None:
    sample = _sample(0, "C")
    sample.output = ModelOutput()
    d = analyze_eval_log_diagnostics(_log([sample]))
    assert (d.n_truncated, d.mean_length) == (0, 0.0)


def test_diagnostics_errors() -> None:
    good = _sample(0, 1)
    with pytest.raises(ValueError, match="no samples"):
        analyze_eval_log_diagnostics(_log(None))
    with pytest.raises(ValueError, match="no samples"):
        analyze_eval_log_diagnostics(_log([]))
    with pytest.raises(ValueError, match="no scored samples"):
        analyze_eval_log_diagnostics(_log([_sample(0, None)]))
    with pytest.raises(ValueError, match="available: \\['judge'\\]"):
        analyze_eval_log_diagnostics(_log([good]), scorer_name="other")
    with pytest.raises(ValueError, match="missing cluster_key"):
        analyze_eval_log_diagnostics(_log([good]), "absent")
    with pytest.raises(ValueError, match="missing cluster_key"):
        analyze_eval_log_diagnostics(_log([_sample(0, 1, group=None)]), "group")
    for container in ({"a": 1}, [1, 2], "maybe"):
        with pytest.raises(ValueError, match="Sample 'q0' epoch 1"):
            analyze_eval_log_diagnostics(_log([_sample(0, container)]))


def test_example_script_runs(capsys: pytest.CaptureFixture[str]) -> None:
    main = runpy.run_path(str(EXAMPLE))["main"]
    main([])
    out = capsys.readouterr().out
    assert "200 matched pairs" in out
    assert "from 8 subject_name clusters" in out
    assert "Holm p" in out
    assert "invalid samples" in out
