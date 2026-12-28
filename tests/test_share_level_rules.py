"""Rules that set the language model's weight, on spellers built so that the right answer is known."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import share_level as script  # noqa: E402
from authorship.free_text import MEASURES  # noqa: E402
from authorship.level_control import outcome  # noqa: E402

WEIGHTS = script.WEIGHTS


def spellers(confidence, strength):
    """[speller, weight, set, participant, measure]: harm is 0.4 times the share, which grows with the model's strength and
    falls with confidence in the EEG."""
    share = (np.asarray(strength)[:, None] * (1.2 - np.asarray(confidence))[:, None] * WEIGHTS[None] ** 0.8)
    m = np.zeros((*share.shape, 2, 3, len(MEASURES)))
    values = {"letters": 1, "neural_bits": 1 - share, "prior_bits": share, "harm": 0.4 * share, "neural_correct": 0.8, "correct": 0.8 - 0.4 * share,
              "changed": 0.6 * share, "fused_entropy": 1 - 0.5 * share, "neural_entropy": 1, "prior_entropy": 3, "neural_top": np.asarray(confidence)[:, None]}
    for name, v in values.items():
        m[..., MEASURES.index(name)] = np.broadcast_to(v, share.shape)[:, :, None, None]
    return m


def test_a_curve_from_confidence_serves_the_language_model_it_was_learned_with_and_not_a_stronger_one():
    confidence = np.linspace(0.3, 0.9, 12)
    learned = script.rules(script.read_curves(spellers(confidence, np.full(12, 0.3))))
    same, stronger = (script.table_of([(script.read_curves(spellers(confidence, np.full(12, s))), learned)]) for s in (0.3, 0.45))
    two = script.AIMS.index(0.02)
    assert same["confidence_fitted"][two]["distance"] < 0.001 and same["ncf_share"][two]["distance"] < 0.001
    assert stronger["ncf_share"][two]["distance"] < 0.001          # one level of the share follows both sources
    assert stronger["confidence_fitted"][two]["distance"] > 0.007  # confidence does not know the language model
    assert stronger["fixed_weight"][two]["distance"] > 0.007


def test_measures_of_the_usual_fusion_are_read_at_weight_one_wherever_it_lies_on_the_grid():
    rows = spellers([0.5], [0.3])
    wide = np.concatenate([rows, 3 * rows[:, -1:]], axis=1)
    at_one = script.read_curves(rows)["features"]
    assert np.allclose(script.read_curves(wide, weights=np.append(WEIGHTS, 2.3))["features"], at_one)
    assert at_one.shape[1] == len(script.FITTED["four_measures_fitted"]) == 9
    assert at_one[0, script.FITTED["confidence_fitted"]] == pytest.approx([1, 0.5, 0.25])
    share = 0.3 * (1.2 - 0.5)                                       # the share at weight 1
    assert at_one[0, script.FITTED["ncf_share_fitted"]] == pytest.approx([1, share, share ** 2])
    assert at_one[0, script.FITTED["three_measures_fitted"]] == pytest.approx([1, 0.5, 0.6 * share, 1 - 0.5 * share, 0.25, (0.6 * share) ** 2, (1 - 0.5 * share) ** 2])


def test_harm_is_also_counted_among_the_letters_the_eeg_had_right():
    c = {"harm": np.array([[0.02], [0.04]]), "gain": np.zeros((2, 1)), "eeg_correct": np.array([[0.5], [0.8]])}
    o = outcome(c, np.zeros(2, int), 0.02)
    assert o["mean_of_right"] == pytest.approx(0.045) and o["worst_of_right"] == pytest.approx(0.05) and o["distance"] == pytest.approx(0.01)


def two_language_models(confidence):
    return {m: {h: script.read_curves(spellers(confidence, np.full(len(confidence), s))) for h in "AB"} for m, s in (("weak", 0.2), ("strong", 0.45))}


def test_unseen_language_models_are_read_apart_and_together():
    confidence = np.linspace(0.3, 0.9, 6)
    learned = {h: script.rules(script.read_curves(spellers(confidence, np.full(6, 0.3)))) for h in "AB"}
    users = two_language_models(confidence)
    out = script.used_elsewhere(script.with_own_weight(learned, users), users)
    assert set(out) == {"weak", "strong", "all"}
    one = lambda g, rule="fixed_weight": out[g][rule][1]["mean"]  # noqa: E731
    assert one("all") == pytest.approx((one("weak") + one("strong")) / 2) and one("weak") < 0.02 < one("strong")
    assert one("weak", script.OWN) == pytest.approx(0.02, abs=5e-4) and one("strong", script.OWN) == pytest.approx(0.02, abs=5e-4)


def test_the_usual_fusion_gives_every_speller_the_full_weight():
    rows = spellers([0.4, 0.8], [0.3, 0.3])
    wide = np.concatenate([rows, 3 * rows[:, -1:]], axis=1)          # a grid that goes on beyond the full weight
    for c in (script.read_curves(rows), script.read_curves(wide, weights=np.append(WEIGHTS, 2.3))):
        at = script.positions(c, "usual_fusion", script.rules(c)["usual_fusion"])
        assert at.shape == (2, len(script.AIMS)) and np.allclose(c["weight"][at], 1, atol=0.02)
        harm = script.table_of([(c, script.rules(c))])["usual_fusion"]
        assert [row["mean"] for row in harm] == pytest.approx([0.4 * 0.3 * (0.8 + 0.4) / 2] * 3, rel=0.03)


def test_weights_given_follow_the_language_model_only_with_rules_that_see_it():
    confidence = np.linspace(0.3, 0.9, 12)
    learned = {h: script.rules(script.read_curves(spellers(confidence, np.full(12, 0.3)))) for h in "AB"}
    users = two_language_models(confidence)
    given = script.weights_given(script.with_own_weight(learned, users), users)
    assert given["weak"]["ncf_share"] > 1.5 * given["strong"]["ncf_share"]
    assert given["weak"]["true_letters"] == pytest.approx(given["weak"]["ncf_share"], rel=0.05)
    for blind in ("fixed_weight", "confidence_fitted", "usual_fusion"):
        assert given["weak"][blind] == pytest.approx(given["strong"][blind])
    assert given["weak"][script.OWN] > 1.5 * given["strong"][script.OWN]


def test_the_weight_of_one_speller_is_named_by_the_half_that_uses_it():
    confidence = np.linspace(0.3, 0.9, 12)
    learned = {h: script.rules(script.read_curves(spellers(confidence, np.full(12, s)))) for h, s in (("A", 0.2), ("B", 0.45))}
    users = {"m": {h: script.read_curves(spellers(confidence, np.full(12, 0.3))) for h in "AB"}}
    learned = script.with_own_weight(learned, users)
    each = [script.weights_of_one(learned, users, {"m": i})["m"] for i in range(12)]
    mean = script.weights_given(learned, users)["m"]
    for rule in mean:
        assert np.exp(np.mean([np.log(w[rule][h]) for w in each for h in "AB"])) == pytest.approx(mean[rule])
    assert each[0]["fixed_weight"]["B"] > each[0]["fixed_weight"]["A"]      # half B uses what half A learned, from the weaker language model


def test_the_three_measures_with_ncf_are_set_against_the_three_without():
    kept, rules = ("sd", "worst", "gain", "mean", "sd_of_right", "distance"), ("ncf_share", "ncf_share_fitted", "fixed_weight", "three_measures_fitted", "four_measures_fitted")
    all_at = lambda x: [{k: x for k in kept} for _ in script.AIMS]  # noqa: E731
    table = lambda d: {r: all_at(v + w * d) for r, v, w in zip(rules, (0.01, 0.02, 0.04, 0.03, 0.05), (0, 0, 0, 1, 3))}  # noqa: E731
    out = script.with_intervals(table(0), [table(d) for d in np.linspace(-0.01, 0.01, 201)])
    for k in kept:
        e = out["four_measures_fitted"]["2%"][f"{k}_minus_three_measures"]
        assert [e[x] for x in ("estimate", "ci_low", "ci_high")] == pytest.approx([0.02, 0.001, 0.039])  # paired within each draw
    assert not [k for r in rules[:4] for k in out[r]["2%"] if "three_measures" in k]
