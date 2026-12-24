"""Tests for scoring every correct conversational prefix that ends in a space with the
word-boundary-aware reference prior (resumable, checked against the first-character caches)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from authorship.grid import SYMBOLS
from authorship.replay import PriorCache

N = len(SYMBOLS)


def _module():
    from scripts import score_word_boundary_prefixes

    return score_word_boundary_prefixes


def _prior(contexts):
    rows = []
    for context in contexts:
        weights = np.ones(N)
        weights[len(context) % N] += 3.0
        rows.append(weights / weights.sum())
    return np.stack(rows)


class Recording:
    def __init__(self):
        self.calls = []

    def __call__(self, contexts):
        self.calls.append(list(contexts))
        return _prior(contexts)


def test_correct_prefixes_are_distinct_and_in_order():
    module = _module()
    # every prefix the speller's text passes through when each character is right: text[:i], i < len
    assert module.correct_prefixes(["AB C", "AB D", "X"]) == ["", "A", "AB", "AB "]
    assert module.correct_prefixes(["HI  YO"]) == ["", "H", "HI", "HI ", "HI  ", "HI  Y"]
    assert module.ending_in_space(module.correct_prefixes(["HI  YO", "A B"])) == ["HI ", "HI  ", "A "]


def test_scoring_is_resumable_and_writes_the_prior_cache_format(tmp_path):
    from scripts import free_composition

    module = _module()
    meta = {"prior": "toy", "word_boundary_aware": True}
    path = tmp_path / "prior_cache_wb.parquet"
    first = Recording()
    scored = module.score_into_cache(["A ", "AB ", "A "], first, path, meta)
    assert scored == 2 and [c for call in first.calls for c in call] == ["A ", "AB "]
    stored = free_composition.load_prior_cache(path, meta)
    assert sorted(stored) == ["A ", "AB "]
    np.testing.assert_array_equal(stored["AB "], _prior(["AB "])[0])
    # a second run scores only what is missing
    again = Recording()
    assert module.score_into_cache(["A ", "AB ", "ABC "], again, path, meta) == 1
    assert again.calls == [["ABC "]]
    # a cache scored with another prior is refused
    with pytest.raises(SystemExit):
        module.score_into_cache(["A "], Recording(), path, {"prior": "toy"})


def test_scoring_checkpoints_the_cache(tmp_path, monkeypatch):
    module = _module()
    saves = []
    real = module.save_prior_cache

    def save(path, cache, meta):
        saves.append(len(cache.cache))
        real(path, cache, meta)

    monkeypatch.setattr(module, "save_prior_cache", save)
    clock = iter(float(t) for t in range(0, 10_000, 400))
    module.score_into_cache(["A ", "B ", "C ", "D "], Recording(), tmp_path / "c.parquet", {"prior": "toy"},
                            checkpoint_seconds=600, clock=lambda: next(clock))
    assert saves[-1] == 4 and len(saves) >= 2


def test_misses_list_the_prefixes_the_first_character_cache_lacks():
    module = _module()
    prefixes = ["", "A", "A ", "A B"]
    misses = module.missing_from(prefixes, {"": 1, "A": 1, "A B": 1})
    assert misses == {"n": 1, "n_ending_in_space": 1, "n_not_ending_in_space": 0, "contexts": ["A "]}
    json.dumps(misses)


def test_main_scores_both_caches_from_one_loaded_model_and_writes_the_report(tmp_path, monkeypatch):
    import pandas as pd

    import authorship.priors as priors
    import remote.score_contexts as score_contexts
    from scripts import free_composition

    module = _module()
    revision = "a" * 40
    texts = ["HI YOU", "GO NOW", "HI THERE"]
    monkeypatch.setattr(module, "load_targets", lambda corpora, digits, sets: (
        {"conversational": [(f"c{k}", text) for k, text in enumerate(texts * 4)]}, {"comm2": {"sha256": "x"}}))
    records = tmp_path / "flash.parquet"
    pd.DataFrame({"study_participant_id": ["StudyB:B_01", "StudyB:B_02"]}).to_parquet(records)
    standard = free_composition.reference_prior_meta("toy/model", revision, "cpu", "float32")
    primary = tmp_path / "primary.parquet"
    seed = PriorCache(_prior)
    seed(["", "H", "HI", "HI ", "G"])  # every other correct prefix is missing from it
    free_composition.save_prior_cache(primary, seed, standard)
    loads = []

    class FakePrior:
        def __init__(self, folder, device=None, dtype=None, word_boundary_aware=False):
            loads.append(word_boundary_aware)

        def priors(self, contexts):
            assert all(context.endswith(" ") for context in contexts)
            return _prior(contexts)[:, ::-1].copy()  # a different value from the first-character one

        def first_character_prior(self, context):
            return _prior([context])[0]

    monkeypatch.setattr(score_contexts, "resolve_snapshot", lambda model, rev: ("/snap", rev))
    monkeypatch.setattr(priors, "TransformerPrior", FakePrior)
    out = tmp_path / "g1"
    module.main(["--decoder-records", str(records), "--characters-per-participant", "6", "--primary-cache", str(primary),
                 "--model", "toy/model", "--revision", revision, "--device", "cpu", "--dtype", "float32", "--out-dir", str(out)])
    assert loads == [True]  # one model, both projections
    report = json.loads((out / "g1_report.json").read_text())
    assert (out / "DONE_G1").exists()
    wb = free_composition.load_prior_cache(out / "prior_cache_wb.parquet", dict(standard, word_boundary_aware=True))
    pool = [(f"c{k}", text) for k, text in enumerate(texts * 4)]
    dealt = [text for _, _, text in free_composition.assign("conversational", pool, ["StudyB:B_01", "StudyB:B_02"], 6)]
    prefixes = module.correct_prefixes(dealt)
    spaced = sorted(module.ending_in_space(prefixes))
    assert spaced and sorted(wb) == spaced and report["n_ending_in_space"] == len(spaced)
    assert report["n_messages"] == len(dealt) and report["n_correct_prefixes"] == len(prefixes)
    np.testing.assert_array_equal(wb[spaced[0]], _prior([spaced[0]])[0][::-1])
    missing = free_composition.load_prior_cache(out / "prior_cache_fc_missing.parquet", standard)
    expected_missing = sorted(set(prefixes) - {"", "H", "HI", "HI ", "G"})
    assert sorted(missing) == expected_missing == sorted(report["missing_from_first_character_caches"]["contexts"])
    for context in expected_missing:
        np.testing.assert_array_equal(missing[context], _prior([context])[0])
    entry = report["first_character_missing"]
    assert entry["n_contexts"] == len(missing) and entry["prior_meta"] == standard
    assert entry["n_not_ending_in_space"] + entry["n_ending_in_space"] == len(missing)
    assert "not scored twice" in entry["not_ending_in_space_serve_both_projections"]

