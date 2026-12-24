"""Tests for the digest of the word-boundary smoke check: built from the stored smoke output and the
stored 12b prior cache and rows, without scoring a context."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from authorship.grid import SYMBOLS, symbol_index

N = len(SYMBOLS)


def _module():
    from scripts import word_boundary_smoke_digest

    return word_boundary_smoke_digest


def _toy(n_plain=600, n_space=60, seed=3):
    """A toy 12b cache (raw priors keyed by context) and conversational rows with contexts ending in a space."""
    rng = np.random.default_rng(seed)
    letters = np.array(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"))
    plain = ["".join(rng.choice(letters, size=k)) for k in rng.integers(1, 9, size=n_plain)]
    spaced = [f"{word} " for word in plain[:n_space]]
    cache = {}
    for context in dict.fromkeys(plain + spaced):
        weights = rng.random(N) + (5.0 * (np.arange(N) == symbol_index(" ")) if context.endswith(" ") else 0.0)
        cache[context] = weights / weights.sum()
    rows = pd.DataFrame(
        {
            "context": spaced + plain[:20],
            "target": [str(rng.choice(letters)) for _ in range(n_space + 20)],
            "context_correct": True,
        }
    )
    return cache, rows


def _stored_smoke(module, cache, rows):
    """A stored smoke output consistent with the toy inputs (the boundary-aware side made up)."""
    _, _, pairs = module.smoke_samples(cache, rows)
    primary = np.stack([cache[c] for c in pairs["context"]])
    targets = pairs["target"].map(symbol_index).to_numpy()
    return {
        "tokenizer": {"bare_space_token_id": 220},
        "canonical_next_token_checks_of_500": {"hello|1": 500},
        "plain": {"n": 20, "identical": 20, "max_abs_difference": 0.0},
        "after_space": {
            "n": len(pairs),
            "space_top_primary": int((primary.argmax(axis=1) == symbol_index(" ")).sum()),
            "space_top_word_boundary": 0,
            "target_top_primary": int((primary.argmax(axis=1) == targets).sum()),
            "target_top_word_boundary": 11,
            "median_target_probability_primary": float(np.median(primary[np.arange(len(targets)), targets])),
            "median_target_probability_word_boundary": 0.19,
            "examples": [
                {"context": c[-30:], "target": t, "primary_top": SYMBOLS[int(cache[c].argmax())], "word_boundary_top3": [t, "Z", "Y"]}
                for c, t in list(zip(pairs["context"], pairs["target"]))[:8]
            ],
        },
    }


def test_rank_counts_the_symbols_with_a_higher_probability():
    module = _module()
    vector = np.array([0.1, 0.5, 0.2, 0.2] + [0.0] * (N - 4))
    assert module.rank(vector, 1) == 1
    assert module.rank(vector, 2) == 2 and module.rank(vector, 3) == 2  # ties share a rank
    assert module.rank(vector, 0) == 4


def test_build_reports_the_stored_counts_and_the_primary_values_per_context():
    module = _module()
    cache, rows = _toy()
    smoke = _stored_smoke(module, cache, rows)
    digest = module.build(smoke, cache, rows)
    summary = digest["summary"]
    assert summary["space_ranked_first"] == {"n": 40, "primary": smoke["after_space"]["space_top_primary"], "word_boundary_aware": 0}
    assert summary["target_ranked_first"]["word_boundary_aware"] == 11
    assert summary["median_target_probability"]["word_boundary_aware"] == 0.19
    contexts = digest["after_space"]["contexts"]
    assert len(contexts) == 40
    first = contexts[0]
    vector = cache[first["context"]]
    assert first["primary"]["target_rank"] == module.rank(vector, symbol_index(first["target"]))
    assert first["primary"]["space_rank"] == module.rank(vector, symbol_index(" "))
    assert first["primary"]["target_probability"] == float(vector[symbol_index(first["target"])])
    # the boundary-aware values per context were not stored: missing, never invented
    assert first["word_boundary_aware"]["target_probability"] is None
    assert first["word_boundary_aware"]["top3_stored"] == [first["target"], "Z", "Y"]
    assert contexts[8]["word_boundary_aware"]["top3_stored"] is None
    assert len(digest["not_ending_in_space"]["contexts"]) == 20
    assert digest["not_ending_in_space"]["n_identical"] == 20
    assert not any(c.endswith(" ") for c in digest["not_ending_in_space"]["contexts"])
    json.dumps(digest, allow_nan=False)


def test_build_refuses_a_reconstruction_that_does_not_match_the_stored_smoke():
    module = _module()
    cache, rows = _toy()
    smoke = _stored_smoke(module, cache, rows)
    wrong = json.loads(json.dumps(smoke))
    wrong["after_space"]["space_top_primary"] += 1
    with pytest.raises(SystemExit, match="does not reproduce"):
        module.build(wrong, cache, rows)
    wrong = json.loads(json.dumps(smoke))
    wrong["after_space"]["examples"][0]["target"] = "?"
    with pytest.raises(SystemExit, match="does not reproduce"):
        module.build(wrong, cache, rows)
