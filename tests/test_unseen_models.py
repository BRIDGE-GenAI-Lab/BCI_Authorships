"""Each neural language model as the one that no rule has seen, and shared bits of single letters."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from authorship.free_text import MEASURES, type_messages  # noqa: E402
from authorship.information_share import bits_moved, fuse, shared_bits  # noqa: E402
from share_level import AIMS, FITTED, rules  # noqa: E402
from unseen_models import FINE, LOG, WEIGHTS, Recorded, divided, leave_one_out, letter_auroc, light, oracle, rank, words  # noqa: E402


@pytest.fixture
def learners():
    """Features and loss curves of 4 models with 25 spellers each."""
    rng = np.random.default_rng(3)
    x = rng.random((100, 4))
    harm = np.cumsum(rng.random((100, len(FINE))), 1) * (0.2 + x[:, 3:]) * 0.002
    return np.column_stack([np.ones(100), x, x ** 2]), harm


def test_left_out_model_never_enters_the_learning_set(learners):
    features, harm = learners
    before = leave_one_out(features, harm, 4)
    features, harm = features.copy(), harm.copy()
    features[:25, 1:] *= 0.5
    harm[:25] *= 3
    after = leave_one_out(features, harm, 4)
    for rule in before:
        assert np.allclose(before[rule][0], after[rule][0], rtol=1e-6)  # model 0 is left out here
        assert not np.allclose(before[rule][1], after[rule][1])


def test_learned_maps_equal_those_of_the_main_rules(learners):
    features, harm = learners
    found, others = leave_one_out(features, harm, 4), np.arange(100) >= 25
    dial = np.tile(LOG, (75, 1))
    learner = {"weight": np.exp(dial[0]), "harm": harm[others], "features": features[others], "dial": dict.fromkeys(
        ("ncf_share", "fixed_weight", "model_bits", "entropy_drop", "three_entropy_share", "disagreement", "posterior_entropy"), dial)}
    main = rules(learner)
    for rule in FITTED:
        assert found[rule][0] == pytest.approx(main[rule], abs=1e-5)
    assert found["fixed_weight"][0] == pytest.approx(main["fixed_weight"], abs=0.05)


def test_oracle_weight_keeps_the_loss_at_the_target():
    harm = np.vstack([np.linspace(0, 0.1, len(FINE)), np.full(len(FINE), 0.001), np.full(len(FINE), 0.5)])
    at = oracle(harm)
    for a, aim in enumerate(AIMS):
        assert harm[0, at[0, a]] <= aim < harm[0, at[0, a] + 1]
    assert (at[1] == len(FINE) - 1).all() and (at[2] == 0).all()  # a loss never reached, and one always above the target


def test_constant_rule_has_no_rank():
    assert np.isnan(rank(np.arange(5.0), np.zeros(5))) and np.isnan(rank(np.arange(5.0), np.array([0, 0.01, 0, 0.01, 0])))
    assert rank(np.arange(5.0), 2 * np.arange(5.0)) == pytest.approx(1.0)


def test_recorded_contexts_give_the_fused_posterior_of_each_letter():
    rng = np.random.default_rng(0)
    q, p = (rng.dirichlet(np.ones(36), 4) for _ in range(2))
    sums = type_messages(q[None], np.array([0, 1, 2, 3]), [np.array([i]) for i in range(4)], np.zeros(4, int), np.ones((1, 4), bool), Recorded(p), np.ones(1))
    values = dict(zip(MEASURES, sums[0, 0, 0, 0] / 4))
    neural, model = bits_moved(fuse(q, p), q, p)
    assert values["prior_bits"] == pytest.approx(model.mean()) and values["neural_bits"] == pytest.approx(neural.mean())
    assert values["shared_bits"] == pytest.approx(shared_bits(q, p).mean())


def test_light_reads_the_measures_at_full_weight_and_the_loss_on_the_fine_grid():
    rows = np.zeros((1, 2, len(WEIGHTS), 2, 3, len(MEASURES)))
    rows[..., MEASURES.index("neural_top")] = 0.6
    rows[..., MEASURES.index("harm")] = np.arange(len(WEIGHTS))[None, None, :, None, None]
    rows[0, 1, 3, 0, :, MEASURES.index("shared_bits")] = 1.0
    found = light(rows)
    assert found["features"][:, 1].tolist() == pytest.approx([0.6, 0.6])
    assert found["harm"][0, [0, -1]].tolist() == [0, len(WEIGHTS) - 1] and FINE[found["largest"][1]] == pytest.approx(WEIGHTS[3], rel=0.03)


def test_words_of_a_recording_are_kept_together():
    table = pd.DataFrame({"study_participant_id": ["a"] * 5 + ["b"] * 2, "target_symbol": list("THEATON")[:7], "relative_path": ["x"] * 5 + ["y"] * 2,
                          "position_in_phrase": [0, 1, 2, 0, 1, 0, 1]})
    assert [m.tolist() for m in words(table).messages] == [[0, 1, 2], [3, 4], [5, 6]]


def test_per_letter_auroc_counts_every_letter_once():
    score, positive = np.array([3.0, 1.0, 2.0, 0.0]), np.array([True, True, False, False])
    group, counts = np.array([0, 1, 1, 1]), np.ones((2, 2), int)
    assert letter_auroc(score, positive, group, counts)["estimate"] == pytest.approx(0.75)
    assert letter_auroc(-score, positive, group, counts)["estimate"] == pytest.approx(0.25)


def test_a_participant_with_a_single_word_is_in_neither_set():
    table = pd.DataFrame({"study_participant_id": ["a"] * 4 + ["b"] * 4, "target_symbol": list("ABCDEFEF"), "relative_path": ["x"] * 4 + ["y"] * 4,
                          "position_in_phrase": [0, 1, 0, 1, 0, 1, 0, 1]})
    setting, counting = divided(words(table))
    assert not (setting | counting)[4:].any() and (setting ^ counting)[:4].all()
