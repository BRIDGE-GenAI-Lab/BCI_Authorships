"""Repeated divisions of the messages must be the ones the main analysis would have typed."""
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT = Path(__file__).resolve().parents[1]
for entry in (PROJECT, PROJECT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from authorship.free_text import MEASURES  # noqa: E402
from authorship.level_control import rates  # noqa: E402
from authorship.message_cells import Cells  # noqa: E402
from label_free_weight import best_and_shortfall, reading  # noqa: E402
from message_divisions import LEARNED, SWEEP, at_equal_loss, divided, gain_at, half_of_texts, over_divisions, texts_of_people, typed_by_text  # noqa: E402
from share_level import AIMS, WEIGHTS as TYPED, letter_sets, rules, typed  # noqa: E402

WEIGHTS = np.array([0.3, 1.0])


class OneContext:
    """A language model with the same prior in every context."""

    def __init__(self, prior):
        self.prior = np.asarray(prior, float)

    def contexts(self, _):
        return self

    def start(self, shape):
        return np.zeros(shape, int)

    def log_lookup(self, states):
        return np.broadcast_to(np.log2(self.prior), (*states.shape, 36)).copy()

    def advance(self, states, emitted):
        return states


@pytest.fixture()
def letters():
    rng = np.random.default_rng(3)
    texts, messages, people, targets, start = {p: [rng.integers(0, 26, n) for n in (4, 3, 5, 2, 4)[:k]] for p, k in (("p2", 5), ("p1", 4), ("p3", 2))}, [], [], [], 0
    for _ in range(2):  # every text is drawn twice
        for person, of in texts.items():
            for text in of:
                messages.append(np.arange(start, start + len(text)))
                start += len(text)
                people += [person] * len(text)
                targets += list(text)
    n = len(targets)
    q = rng.dirichlet(np.full(36, 0.2), (3, n))
    return Cells(np.array(people), np.array(targets), messages, np.arange(n), np.array(targets)), q, OneContext(rng.dirichlet(np.ones(36)))


def test_every_text_of_a_participant_has_one_code(letters):
    cells, _, _ = letters
    code, owner = texts_of_people(cells)
    assert list(owner) == ["p1"] * 4 + ["p2"] * 5 + ["p3"] * 2
    first, second = np.split(code, 2)
    assert (first == second).all() and (owner[code] == cells.people).all()


def test_a_division_is_the_one_of_the_main_analysis_and_leaves_no_text_on_both_sides(letters):
    cells, _, _ = letters
    code, owner = texts_of_people(cells)
    chosen = half_of_texts(owner, np.random.default_rng(11))
    reading, counting = letter_sets(cells, np.random.default_rng(11))[:2]
    assert (chosen[code] == reading).all() and (~chosen[code] == counting).all()
    assert [int(chosen[owner == p].sum()) for p in ("p1", "p2", "p3")] == [2, 2, 1]


def test_sums_over_texts_give_the_rates_of_typing_with_that_division(letters):
    cells, q, language = letters
    code, owner = texts_of_people(cells)
    sums = typed_by_text(q, cells, language, {5: 1.3}, WEIGHTS)
    for seed in (1, 2):
        direct = typed(q, cells, letter_sets(cells, np.random.default_rng(seed))[:2], language, {5: 1.3}, WEIGHTS)
        assert np.allclose(rates(divided(sums, owner, half_of_texts(owner, np.random.default_rng(seed)))), direct, equal_nan=True)


def test_summary_over_divisions_gives_mean_range_and_how_often_a_rule_is_closest():
    found = [{"a": {"worst": [0.1]}, "b": {"worst": [0.2]}}, {"a": {"worst": [0.3]}, "b": {"worst": [0.2]}}, {"a": {"worst": [0.2]}, "b": {"worst": [0.8]}}]
    out = over_divisions(found)
    assert out["a"]["mean"] == pytest.approx([0.2]) and out["b"]["mean"] == pytest.approx([0.4])
    assert out["a"]["highest"] == [0.3] and out["a"]["low"][0] < out["a"]["high"][0] <= 0.3
    assert out["a"]["closest"] == pytest.approx([2 / 3]) and out["b"]["closest"] == pytest.approx([1 / 3])


def test_gain_is_read_where_the_actual_loss_passes_the_level():
    assert gain_at(0.02, [0.005, 0.01, 0.03], [1.0, 2.0, 4.0]) == pytest.approx(3.0)
    assert np.isnan(gain_at(0.02, [0.025, 0.03], [1.0, 2.0])) and np.isnan(gain_at(0.02, [0.001, 0.01], [1.0, 2.0]))


@pytest.fixture()
def spellers():
    """Curves of 40 random spellers, in which loss grows with the weight and gain has its largest value inside the range."""
    rng, w = np.random.default_rng(5), np.log(TYPED / TYPED[0]) / np.log(TYPED[-1] / TYPED[0])
    rows = rng.uniform(0.2, 0.4, (40, len(TYPED), 2, 6, len(MEASURES)))
    steep = rng.uniform(0.02, 0.12, (40, 1, 1, 1))
    harm = steep * w[None, :, None, None] ** 2
    own = rng.uniform(0.6, 0.8, (40, 1, 1, 1))
    for name, value in (("harm", harm), ("neural_correct", own), ("correct", own + 0.3 * steep * w[None, :, None, None] - harm / 2),
                        ("prior_bits", 0.1 + steep * w[None, :, None, None]), ("neural_bits", 2.0), ("changed", steep * w[None, :, None, None])):
        rows[..., MEASURES.index(name)] = value
    return reading(rows)


def test_rules_learned_at_more_target_rates_hold_those_of_the_main_ones(spellers):
    main, more = rules(spellers), rules(spellers, SWEEP)
    keep = [SWEEP.index(a) for a in AIMS]
    for rule in LEARNED:
        assert np.allclose(np.atleast_2d(np.asarray(more[rule]))[:, keep], np.atleast_2d(np.asarray(main[rule])))


def test_rules_that_order_spellers_alike_gain_alike_at_equal_loss(spellers):
    found = at_equal_loss([(spellers, rules(spellers, SWEEP))])
    assert set(found) == set(LEARNED) and all(np.isfinite(v) for v in found.values())
    j = np.abs(spellers["harm"].mean(0) - 0.02).argmin()  # one weight for all spellers, at a mean loss of 2%
    assert found["fixed_weight"] == pytest.approx(spellers["gain"][:, j].mean(), abs=2e-4)


def test_shortfall_can_be_read_at_a_single_level():
    found = best_and_shortfall({"one": {"a": [5.0], "b": [4.0]}, "two": {"a": [1.0], "b": [3.0]}})
    assert found["a"]["worst"] == [2.0] and found["b"]["worst"] == [1.0] and found["a"]["where"] == ["two"]
