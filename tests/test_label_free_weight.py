"""A weight for the language model set where shared bits are largest, beside the rules that need training."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from authorship.free_text import MEASURES  # noqa: E402
from authorship.message_cells import Cells  # noqa: E402
from label_free_weight import LABEL_FREE, RULES, best_and_shortfall, outcomes, reading, shared_bits_position  # noqa: E402
from share_level import AIMS, WEIGHTS, letter_sets  # noqa: E402

DIGESTS = ROOT / "results" / "digests"


def rows_of(shared, gain=None, participants=2):
    """Rates [speller, weight, set, participant, measure] with given shared bits and accuracy by weight."""
    shared = np.asarray(shared, float)
    out = np.full((*shared.shape, 2, participants, len(MEASURES)), 0.1)
    out[..., MEASURES.index("shared_bits")] = shared[..., None, None]
    out[..., MEASURES.index("neural_correct")] = 0.0
    out[..., MEASURES.index("correct")] = (np.arange(shared.shape[1]) if gain is None else np.asarray(gain, float))[None, :, None, None]
    return out


def test_position_is_the_maximum_of_mean_shared_bits():
    fine = np.exp(np.linspace(np.log(WEIGHTS[0]), 0, 50))
    shared = np.zeros((2, len(WEIGHTS)))
    shared[0, 4], shared[1, -1] = 1.0, 0.3
    at = shared_bits_position(shared, WEIGHTS, fine)
    assert fine[at[0]] == pytest.approx(WEIGHTS[4], rel=0.04) and at[1] == len(fine) - 1


def test_the_label_free_weight_is_the_same_at_every_target_loss_and_needs_no_learned_rule():
    shared = np.zeros((1, len(WEIGHTS)))
    shared[0, 6] = 1.0
    found = outcomes([(reading(rows_of(shared)), {})], [LABEL_FREE])
    assert found[LABEL_FREE]["gain"] == pytest.approx([6.0] * len(AIMS), abs=0.1)


def test_the_weight_is_set_in_one_set_of_letters_and_counted_in_the_other():
    rows = rows_of(np.zeros((1, len(WEIGHTS))))
    rows[0, 2, 0, :, MEASURES.index("shared_bits")] = 1.0  # letters that set the weight
    rows[0, 8, 1, :, MEASURES.index("shared_bits")] = 9.0  # letters in which the outcome is counted
    c = reading(rows)
    assert c["weight"][c["largest"][0]] == pytest.approx(WEIGHTS[2], rel=0.03)


def test_worst_shortfall_is_the_largest_over_settings():
    gains = {"one": {"a": [5.0, 5.0, 5.0], "b": [4.0, 6.0, 5.0]}, "two": {"a": [1.0, 1.0, 1.0], "b": [3.0, 1.0, 0.5]}}
    found = best_and_shortfall(gains)
    assert found["a"]["worst"] == [2.0, 1.0, 0.0] and found["b"]["worst"] == [1.0, 0.0, 0.5]
    assert found["a"]["where"][:2] == ["two", "one"] and found["a"]["by_setting"]["one"] == [0.0, 1.0, 0.0]


def test_setting_and_counting_letters_share_no_message_text():
    texts = [[1, 2, 3], [4, 5], [1, 2, 3], [6, 7, 8, 9], [4, 5]]
    ends = np.cumsum([len(t) for t in texts])
    cells = Cells(np.zeros(ends[-1], int), np.concatenate(texts), [np.arange(e - len(t), e) for e, t in zip(ends, texts)], np.arange(ends[-1]), np.concatenate(texts))
    sets = letter_sets(cells, np.random.default_rng(0))
    setting, counting = ({tuple(cells.targets[m]) for m in cells.messages if s[m].all()} for s in sets[:2])
    assert setting and counting and not setting & counting and not (sets[0] & sets[1]).any()


def test_rates_equal_the_stored_digests():
    found = json.loads((DIGESTS / "label_free_weight_digest.json").read_text())["settings"]
    main, neural = (json.loads((DIGESTS / f"{n}_digest.json").read_text()) for n in ("share_level", "share_level_neural"))
    stored = {"first_cohort": main["results"]["everyday"], "second_cohort": main["further_cohorts"]["second"]["rules"],
              "third_cohort": main["further_cohorts"]["third"]["rules"], "unseen_models": neural["learned_with_ngrams_used_with_others"]["results"]["all"]}
    for setting, rules in stored.items():
        for rule in RULES:
            if rule != LABEL_FREE:
                here = [x["gain"]["estimate"] for x in found[setting][rule].values()]
                assert here == pytest.approx([rules[rule][a]["gain"]["estimate"] for a in ("1%", "2%", "3%")], abs=1e-9), (setting, rule)
