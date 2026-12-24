"""Synthetic tests for assembling the error-propagation digest."""
import copy
import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from propagation_digest import build  # noqa: E402

CONFIG = json.dumps({"seed": 20261217, "bootstrap_replicates": 2000}).encode()
SHA = hashlib.sha256(CONFIG).hexdigest()
COMPARATORS = ("neural_top_p", "neural_margin", "fused_entropy", "disagreement", "random")


def summary(model, effect):
    interval = lambda e: {"estimate": e, "ci_low": e - 0.1, "ci_high": e + 0.1}  # noqa: E731
    cell = {"verification_burden": {"selected_events": 3, "eligible_events": 30, "fraction": 0.1},
            "utilities": {name: 1.0 for name in COMPARATORS + ("prior_share",)},
            "paired_differences": {name: {**interval(0.2), "valid_replicates": 2000, "requested_replicates": 2000}
                                   for name in COMPARATORS}}
    return {"model": model, "config_sha256": SHA, "pilot": False, "n_participants": 47, "participants_with_events": 40,
            "n_events": 30, "positive_effect_events": 5, "negative_effect_events": 2, "zero_effect_events": 23,
            "total_positions_affected": 9, "downstream_positions_prevented": 6, "downstream_positions_induced": 3,
            "conditional_mean": {**interval(effect), "valid_replicates": 2000},
            "conditional_mean_10": {**interval(effect / 2), "valid_replicates": 2000},
            "eligible_participants_by_fold": {str(f): 8 for f in range(5)},
            "ranking": {"0.05": cell, "0.1": copy.deepcopy(cell), "0.2": copy.deepcopy(cell)}}


def manifest(passes):
    return {"config_sha256": SHA, "pilot": False, "passes": passes, "messages": 655, "code_sha256": {"x": "1"},
            "prior_meta": {}, "environment": {"platform": "Darwin"}}


def comparison(ngram_low_positive=True):
    checks = {f"{m}:{c}": True for m in ("ngram5_kn", "Qwen/Qwen2.5-32B") for c in COMPARATORS[:4]}
    checks["ngram5_kn:neural_margin"] = ngram_low_positive
    return {"decision": "supported" if ngram_low_positive else "not supported", "checks": checks}


def inputs():
    return ({"ngram5_kn": summary("ngram5_kn", 0.8), "Qwen/Qwen2.5-32B": summary("Qwen/Qwen2.5-32B", 0.1)},
            {"ngram5_kn": manifest(5), "Qwen/Qwen2.5-32B": manifest(2)})


def test_digest_paths_are_tracer_friendly_and_values_carried():
    summaries, manifests = inputs()
    digest = build(CONFIG, summaries, manifests, {}, comparison(False))
    ref = digest["models"]["reference_prior"]
    assert digest["models"]["ngram5_kn"]["downstream_effect"] == {"estimate": 0.8, "ci_low": 0.7000000000000001, "ci_high": 0.9}
    assert ref["passes"] == 2 and ref["ranking"]["budget_10"]["selected_events"] == 3
    assert ref["ranking"]["budget_10"]["prior_share_minus"]["random"]["estimate"] == 0.2
    assert digest["prior_share_lower_bounds_above_zero"]["ngram5_kn"]["neural_margin"] is False
    assert digest["all_lower_bounds_above_zero"] is False
    def keys(node):
        if isinstance(node, dict):
            for key, value in node.items():
                yield key
                yield from keys(value)
    assert not any("." in key for model in digest["models"].values() for key in keys(model["ranking"]))


def test_missing_model_or_pilot_is_refused():
    summaries, manifests = inputs()
    with pytest.raises(ValueError, match="both models"):
        build(CONFIG, {"ngram5_kn": summaries["ngram5_kn"]}, manifests, {}, comparison())
    summaries["ngram5_kn"]["pilot"] = True
    with pytest.raises(ValueError, match="pilot"):
        build(CONFIG, summaries, manifests, {}, comparison())


def test_incomplete_bootstrap_or_comparison_is_refused():
    summaries, manifests = inputs()
    summaries["Qwen/Qwen2.5-32B"]["ranking"]["0.1"]["paired_differences"]["random"]["valid_replicates"] = 1990
    with pytest.raises(ValueError, match="incomplete bootstrap"):
        build(CONFIG, summaries, manifests, {}, comparison())
    summaries, manifests = inputs()
    with pytest.raises(ValueError, match="comparison incomplete"):
        build(CONFIG, summaries, manifests, {}, {"decision": "incomplete", "reason": "x"})


def test_summary_from_other_configuration_is_refused():
    summaries, manifests = inputs()
    summaries["ngram5_kn"]["config_sha256"] = "other"
    with pytest.raises(ValueError, match="configuration"):
        build(CONFIG, summaries, manifests, {}, comparison())
