import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.check_prior_equivalence import (
    build_parser,
    command_compare,
    compare_scored,
    sample_contexts,
    wilson_interval,
)
from scripts.remote.score_contexts import write_scores

MODEL = "Qwen/Qwen2.5-32B"


def _stored(n_contexts: int = 12, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for model in (MODEL, "gpt2"):
        for index in range(n_contexts):
            vector = rng.dirichlet(np.full(36, 0.3))
            rows.append(
                {"prior_model": model, "context_prefix": f"ctx{index:02d} ", "p_lm": vector.tolist()}
            )
    return pd.DataFrame(rows)


def test_sample_contexts_is_reproducible_distinct_and_from_the_model():
    stored = _stored()
    first = sample_contexts(stored, MODEL, n=5, seed=0)
    assert first == sample_contexts(stored, MODEL, n=5, seed=0)
    assert first != sample_contexts(stored, MODEL, n=5, seed=1)
    assert len(first) == 5 and len(set(first)) == 5
    assert set(first) <= set(stored.loc[stored.prior_model == MODEL, "context_prefix"])
    with pytest.raises(ValueError):
        sample_contexts(stored, MODEL, n=50, seed=0)
    with pytest.raises(ValueError):
        sample_contexts(stored, "not-a-model", n=2, seed=0)


def test_compare_scored_identical_rows_agree_exactly():
    stored = _stored()
    scored = stored[stored.prior_model == MODEL].copy()
    result = compare_scored(stored, scored, MODEL)
    assert result["n_contexts"] == 12
    assert result["top_symbol_agreement"] == 1.0
    assert result["top_symbol_disagreements"] == 0
    assert result["max_abs_diff"] == 0.0
    assert result["mean_abs_diff"] == 0.0
    assert result["mean_kl_bits"] == pytest.approx(0.0, abs=1e-12)
    assert result["disagreements"] == []


def test_compare_scored_reports_the_metrics_it_names():
    stored = pd.DataFrame(
        {
            "prior_model": [MODEL, MODEL],
            "context_prefix": ["a", "b"],
            "p_lm": [
                [0.5, 0.3] + [0.2 / 34] * 34,
                [0.4, 0.4] + [0.2 / 34] * 34,
            ],
        }
    )
    scored = pd.DataFrame(
        {
            "prior_model": [MODEL, MODEL],
            "context_prefix": ["b", "a"],  # a different row order must not matter
            "p_lm": [
                [0.3, 0.5] + [0.2 / 34] * 34,   # top symbol flips for "b" (a near-tie)
                [0.5, 0.3] + [0.2 / 34] * 34,   # identical for "a"
            ],
        }
    )
    result = compare_scored(stored, scored, MODEL)
    assert result["n_contexts"] == 2
    assert result["top_symbol_agreement"] == 0.5
    assert result["top_symbol_disagreements"] == 1
    # "b" differs by 0.1 on two symbols and 0 elsewhere; "a" matches
    assert result["max_abs_diff"] == pytest.approx(0.1)
    assert result["mean_abs_diff"] == pytest.approx((0.2 / 36 + 0.0) / 2)
    assert result["mean_l1"] == pytest.approx(0.1)
    assert result["mean_kl_bits"] > 0
    (flip,) = result["disagreements"]
    assert flip["context"] == "b"
    assert (flip["stored_top"], flip["scored_top"]) == ("A", "B")
    assert flip["stored_top_two_gap"] == pytest.approx(0.0)


def test_compare_scored_requires_every_sampled_context_in_the_stored_table():
    stored = _stored()
    scored = stored[stored.prior_model == MODEL].copy()
    scored.loc[scored.index[0], "context_prefix"] = "never stored"
    with pytest.raises(ValueError):
        compare_scored(stored, scored, MODEL)


def test_compare_scored_rejects_nan_rather_than_calling_it_agreement():
    stored = _stored()
    scored = stored[stored.prior_model == MODEL].copy()
    vector = list(scored.iloc[0]["p_lm"])
    vector[3] = float("nan")
    scored.at[scored.index[0], "p_lm"] = vector
    with pytest.raises(ValueError):
        compare_scored(stored, scored, MODEL)


def test_wilson_interval_brackets_the_proportion():
    low, high = wilson_interval(197, 200)
    assert 0.94 < low < 0.985 < high < 1.0
    assert wilson_interval(200, 200)[1] == pytest.approx(1.0)


COMMIT = "1818d35814b8319459f4bd55ed1ac8709630f003"


def _mixed(vectors: pd.Series, weight: float) -> list:
    """Each vector mixed with the uniform distribution (rows still sum to 1)."""
    return [((1 - weight) * np.asarray(v) + weight / 36).tolist() for v in vectors]


def _write_scored(path: Path, stored: pd.DataFrame, contexts, dtype: str, weight: float,
                  with_metadata: bool = True) -> Path:
    rows = stored[(stored.prior_model == MODEL) & stored.context_prefix.isin(contexts)].copy()
    rows["p_lm"] = _mixed(rows["p_lm"], weight)
    if with_metadata:
        write_scores(
            rows.reset_index(drop=True),
            {"dtype": dtype, "device": "mps", "resolved_commit": COMMIT, "requested_revision": "main"},
            path,
        )
    else:
        rows.reset_index(drop=True).to_parquet(path)
    return path


def _compare_arguments(tmp_path: Path, stored: pd.DataFrame, scored, primary_dtype="float16"):
    stored_path = tmp_path / "priors.parquet"
    stored.to_parquet(stored_path)
    return argparse.Namespace(
        stored=stored_path, model=MODEL, n=5, seed=0, out=tmp_path / "equivalence.json",
        scored=list(scored), primary_dtype=primary_dtype,
    )


def _two_runs(tmp_path: Path, stored: pd.DataFrame):
    sample = sample_contexts(stored, MODEL, n=5, seed=0)
    # bfloat16 is listed first and is the noisier run
    bf16 = _write_scored(tmp_path / "bf16.parquet", stored, sample, "bfloat16", weight=0.20)
    fp16 = _write_scored(tmp_path / "fp16.parquet", stored, sample, "float16", weight=0.01)
    return sample, bf16, fp16


def test_compare_defaults_to_a_float16_primary_run():
    arguments = build_parser().parse_args(["compare", "--scored", "x.parquet"])
    assert arguments.primary_dtype == "float16"


def test_compare_primary_run_is_chosen_by_dtype_not_by_file_order(tmp_path):
    stored = _stored()
    _, bf16, fp16 = _two_runs(tmp_path, stored)
    arguments = _compare_arguments(tmp_path, stored, [bf16, fp16])
    command_compare(arguments)
    report = json.loads(arguments.out.read_text())
    runs = {run["dtype"]: run for run in report["runs"]}
    assert [run["dtype"] for run in report["runs"]] == ["bfloat16", "float16"]
    assert report["primary_run"]["dtype"] == "float16"
    assert report["primary_run"]["max_abs_diff"] == runs["float16"]["max_abs_diff"]
    assert runs["bfloat16"]["max_abs_diff"] > runs["float16"]["max_abs_diff"]
    assert report["resolved_commit"] == COMMIT

    arguments = _compare_arguments(tmp_path, stored, [bf16, fp16], primary_dtype="bfloat16")
    command_compare(arguments)
    assert json.loads(arguments.out.read_text())["primary_run"]["dtype"] == "bfloat16"


def test_compare_raises_when_the_primary_dtype_run_is_missing(tmp_path):
    stored = _stored()
    _, bf16, _ = _two_runs(tmp_path, stored)
    arguments = _compare_arguments(tmp_path, stored, [bf16], primary_dtype="float16")
    with pytest.raises(ValueError, match="float16"):
        command_compare(arguments)
    assert not arguments.out.exists()


def test_compare_raises_a_clear_error_for_a_file_without_metadata(tmp_path):
    stored = _stored()
    sample = sample_contexts(stored, MODEL, n=5, seed=0)
    bare = _write_scored(tmp_path / "bare.parquet", stored, sample, "float16", 0.01, with_metadata=False)
    arguments = _compare_arguments(tmp_path, stored, [bare])
    with pytest.raises(ValueError, match="score_contexts"):
        command_compare(arguments)


def test_compare_requires_the_scored_contexts_to_be_exactly_the_sample(tmp_path):
    stored = _stored()
    sample = sample_contexts(stored, MODEL, n=5, seed=0)
    other = sorted(set(stored.loc[stored.prior_model == MODEL, "context_prefix"]) - set(sample))
    too_few = _write_scored(tmp_path / "few.parquet", stored, sample[:-1], "float16", 0.01)
    with pytest.raises(ValueError, match="sample"):
        command_compare(_compare_arguments(tmp_path, stored, [too_few]))
    # five stored contexts, one of them not in the sample: right size, wrong set
    swapped = _write_scored(tmp_path / "swap.parquet", stored, sample[:-1] + other[:1], "float16", 0.01)
    with pytest.raises(ValueError, match="sample"):
        command_compare(_compare_arguments(tmp_path, stored, [swapped]))


def test_compare_scored_rejects_rows_that_do_not_sum_to_one():
    stored = _stored()
    scored = stored[stored.prior_model == MODEL].copy()
    vector = np.asarray(scored.iloc[0]["p_lm"]) * 1.01
    scored.at[scored.index[0], "p_lm"] = vector.tolist()
    with pytest.raises(ValueError, match="sum"):
        compare_scored(stored, scored, MODEL)
