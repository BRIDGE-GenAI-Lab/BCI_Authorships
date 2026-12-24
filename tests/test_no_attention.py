"""Flash evidence without attention and the silent cap (Table S64)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from authorship.no_attention import no_attention_scores, source_flashes  # noqa: E402

LIT = np.array([0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0], bool)
ONSET = np.arange(16) * 0.25


def test_no_target_flash_supplies_a_score():
    scores = np.where(LIT, 1000.0, 0.0)
    for mode in ("nontarget", "late"):
        assert no_attention_scores(scores, LIT, ONSET, np.random.default_rng(0), mode).max() == 0.0


def test_late_flashes_follow_every_target_by_more_than_the_response():
    assert source_flashes(LIT, ONSET, "late").tolist() == [0, 5, 6, 7, 12, 13, 14, 15]


def test_too_few_flashes_is_missing():
    assert no_attention_scores(np.zeros(16), np.ones(16, bool), ONSET, np.random.default_rng(0), "nontarget") is None


def test_rotation_keeps_the_scores():
    scores = np.arange(16.0)
    got = no_attention_scores(scores, LIT, ONSET, np.random.default_rng(0), "rotated")
    assert np.array_equal(np.sort(got), scores) and not np.array_equal(got, scores)


def _grid(rule, tau=.8):
    import dynamic_stopping as ds
    grid = ds.rules_grid()
    return grid[(grid.rule == rule) & (grid.tau == tau)].head(1).assign(cell=0).reset_index(drop=True)


def _replay(rule, path, prior, tau=.8):
    import no_attention_outputs as nao
    return nao.replay([path], prior[None], np.array([0]), _grid(rule, tau))


def test_confident_prior_alone_counts_as_an_output_at_the_first_flash():
    prior = np.full(36, .05 / 35); prior[3] = .95
    out = _replay("P1", np.full((20, 36), 1 / 36), prior)
    assert out["output"][0, 0] == 1 and out["flashes"][0, 0] == 1


def test_cap_is_silent_under_every_rule():
    flat = np.full((20, 36), 1 / 36)
    for rule in ("P0", "P1", "P3"):
        out = _replay(rule, flat, flat[0])
        assert out["output"][0, 0] == 0 and out["correct_output"][0, 0] == 0


def test_agreement_rule_never_emits_against_the_neural_choice():
    rng = np.random.default_rng(3)
    path = rng.dirichlet(np.full(36, .1), 30); prior = rng.dirichlet(np.full(36, .1))
    import dynamic_stopping as ds
    commits = ds._commit_arrays(path, prior[None], ds._GridSpec(_grid("P3", .5)))
    assert commits["capped"][0, 0] or commits["emitted"][0, 0] == commits["neural_argmax"][0, 0]
