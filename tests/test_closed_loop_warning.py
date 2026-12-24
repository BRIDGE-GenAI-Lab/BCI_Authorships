"""The driver of the closed-loop warning replay (scripts/closed_loop_warning.py): its bootstrap and contrasts."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))

import closed_loop_warning as script  # noqa: E402
from run_stats import CLUSTER, cluster_bootstrap, participant_mean  # noqa: E402


def test_the_paired_bootstrap_uses_the_draws_of_the_cluster_bootstrap():
    rng = np.random.default_rng(4)
    values = rng.normal(size=11)
    frame = pd.DataFrame({CLUSTER: [f"p{i}" for i in range(11)], "x": values})
    ours = script.paired_bootstrap({"x": values}, n_replicates=200)["x"]
    theirs = cluster_bootstrap(frame, lambda d: participant_mean(d, "x"), n_replicates=200)
    assert ours["estimate"] == pytest.approx(theirs["estimate"])
    assert ours["ci_low"] == pytest.approx(theirs["ci_low"]) and ours["ci_high"] == pytest.approx(theirs["ci_high"])


def test_a_contrast_is_resampled_on_the_same_participants_as_its_policies():
    a, b = np.array([0.9, 0.8, 0.7, 0.95, 0.85, 0.6]), np.array([0.88, 0.82, 0.65, 0.9, 0.8, 0.7])
    out = script.paired_bootstrap({"a": a, "b": b, "a-b": a - b}, n_replicates=300)
    assert out["a-b"]["estimate"] == pytest.approx(out["a"]["estimate"] - out["b"]["estimate"])


def _summaries(n=8, seed=0):
    rng = np.random.default_rng(seed)
    index = [f"S:P{i}" for i in range(n)]
    out = {}
    for policy in script.POLICIES:
        frame = pd.DataFrame({m: rng.uniform(0.5, 1.0, n) for m in script.METRICS}, index=index)
        frame["characters"] = 100
        if policy.startswith("warning"):
            frame["warning_rate"] = rng.uniform(0, 0.2, n)
        out[policy] = frame
    return out


def test_summary_holds_every_policy_metric_and_contrast():
    result = script.summarize(_summaries(), n_replicates=50)
    assert set(result["policies"]) == set(script.POLICIES)
    for policy in script.POLICIES:
        assert set(script.METRICS) <= set(result["policies"][policy])
    assert "warning_rate" in result["policies"]["warning_ncf"] and "warning_rate" not in result["policies"]["P1"]
    assert set(result["contrasts"]) == {f"{a}-{b}" for a, b in script.CONTRASTS}
    sums = _summaries()
    expected = (sums["warning_ncf"]["delivered_accuracy"] - sums["warning_baseline"]["delivered_accuracy"]).mean()
    assert result["contrasts"]["warning_ncf-warning_baseline"]["delivered_accuracy"]["estimate"] == pytest.approx(expected)


def test_corpus_paths_in_the_digest_are_relative_to_the_project(tmp_path):
    inside = script.PROJECT / "data" / "replay_corpora" / "comm2" / "comm2.txt"
    outside = tmp_path / "elsewhere" / "imagine.txt"
    out = script.relative_inputs({"comm2": {"path": str(inside), "sha256": "a"}, "imagine": {"path": str(outside)}})
    assert out["comm2"]["path"] == "data/replay_corpora/comm2/comm2.txt" and out["comm2"]["sha256"] == "a"
    assert out["imagine"]["path"] == "imagine.txt"
