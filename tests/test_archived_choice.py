"""Evidence read from archived choices alone, checked on constructed sessions."""
import numpy as np
import pytest

from authorship.archived_choice import NEIGHBOURS, beta_of_rates, choice_posterior, neighbour_share, reliability


def test_a_choice_holds_its_reliability_and_spreads_the_rest():
    q = choice_posterior([3, 10], [0.9, 0.5])
    assert q.sum(1) == pytest.approx([1.0, 1.0]) and q[0, 3] == 0.9 and q[1, 10] == 0.5
    assert np.allclose(np.delete(q[0], 3), 0.1 / 35) and np.allclose(np.delete(q[1], 10), 0.5 / 35)


def test_errors_can_be_placed_in_the_row_and_column_of_the_choice():
    q = choice_posterior([0], [0.8], near=0.6)[0]
    assert q.sum() == pytest.approx(1.0) and NEIGHBOURS[0].sum() == 10
    assert np.allclose(q[NEIGHBOURS[0]], 0.2 * 0.6 / 10)
    far = ~NEIGHBOURS[0]
    far[0] = False
    assert np.allclose(q[far], 0.2 * 0.4 / 25)


def test_reliability_never_reads_the_choice_itself_and_follows_the_session():
    people = np.repeat(["a", "b", "c", "d"], 40)
    units = np.repeat(["a1", "a2", "b1", "b2", "c1", "c2", "d1", "d2"], 20)
    right = np.concatenate([np.arange(20) < k for k in (19, 8, 18, 10, 20, 14, 17, 12)])
    a = reliability(right, units, people)
    changed = right.copy()
    changed[0] = ~changed[0]
    assert reliability(changed, units, people)[0] == a[0]  # its own outcome does not enter
    assert a[:20].mean() > 0.85 and a[20:40].mean() < 0.55
    assert ((a > 0) & (a < 1)).all()
    with pytest.raises(ValueError, match="more than one participant"):
        reliability(right, np.repeat("one", 160), people)


def test_choices_that_are_not_counted_change_no_other_reliability():
    people = np.repeat(["a", "b", "c", "d"], 40)
    units = np.repeat(["a1", "a2", "b1", "b2", "c1", "c2", "d1", "d2"], 20)
    right = np.concatenate([np.arange(20) < k for k in (19, 8, 18, 10, 20, 14, 17, 12)])
    counted = units != "b2"                                           # one session made with a language model
    a = reliability(right, units, people, counted)
    assert np.allclose(a[counted], reliability(right[counted], units[counted], people[counted]))
    changed = np.where(counted, right, True)
    assert np.allclose(reliability(changed, units, people, counted), a)
    of_people = reliability(right, people, people, counted)
    assert np.allclose(of_people[counted], reliability(right[counted], people[counted], people[counted]))
    targets, chosen = np.zeros(6, int), np.array([1, 7, 7, 6, 0, 8])
    who, known = np.array(list("aabbbb")), np.array([True, True, True, True, True, False])
    assert np.allclose(neighbour_share(chosen, targets, who, known)[known], neighbour_share(chosen[known], targets[known], who[known]))


def test_reliability_is_the_success_rate_when_sessions_are_drawn_from_a_beta():
    rng = np.random.default_rng(1)
    rate = rng.beta(6.0, 1.5, 400)
    units = np.repeat(np.arange(400), 25)
    right = rng.random(len(units)) < rate[units]
    a, b = beta_of_rates(np.bincount(units, right), np.bincount(units))
    assert a / (a + b) == pytest.approx(0.8, abs=0.02) and 4.0 < a + b < 13.0
    estimated = reliability(right, units, np.repeat(np.arange(100), 100))
    for low, high in ((0.4, 0.7), (0.7, 0.85), (0.85, 1.0)):
        inside = (estimated >= low) & (estimated < high)
        assert right[inside].mean() == pytest.approx(estimated[inside].mean(), abs=0.03)


def test_neighbour_share_comes_from_the_other_participants_errors():
    people = np.array(["a", "a", "b", "b", "b"])
    targets = np.array([0, 0, 0, 0, 0])
    chosen = np.array([1, 0, 7, 6, 0])  # a: one error in the row; b: one far error and one in the column
    assert neighbour_share(chosen, targets, people).tolist() == [0.5, 0.5, 1.0, 1.0, 1.0]


def test_a_rate_is_read_at_the_accuracy_wanted_and_a_decoder_that_departs_from_the_curve_is_seen():
    from authorship.archived_choice import read_at_accuracy

    accuracy = np.linspace(30, 90, 12)[:, None] + np.array([0.0, 1.0])
    rate = 0.002 * (accuracy - 95) ** 2 + 1.0
    decoder = np.repeat(["a", "b", "c"], 4)
    out = read_at_accuracy(accuracy, rate, decoder, np.array([80.0, 70.0]))
    assert out["read"] == pytest.approx([0.002 * 15**2 + 1, 0.002 * 25**2 + 1])
    assert out["left_out"]["largest"] == pytest.approx(0.0, abs=1e-8)
    rate[decoder == "b"] += 2.0
    worse = read_at_accuracy(accuracy, rate, decoder, np.array([80.0, 70.0]))
    assert worse["left_out"]["by_decoder"]["b"] == pytest.approx(2.0)
    empty = read_at_accuracy(accuracy, rate, decoder, np.array([80.0, np.nan]))  # nobody of the group was drawn
    assert np.isfinite(empty["read"][0]) and np.isnan(empty["read"][1])


def test_a_decoder_built_from_the_one_left_out_is_left_out_with_it():
    from authorship.archived_choice import read_at_accuracy

    decoder = np.repeat(["a", "b", "mean of a and b", "c"], 6)
    accuracy = np.tile(np.linspace(40, 95, 6), 4)[:, None]
    rate = 0.05 * (100.0 - accuracy) + np.isin(decoder, ["a", "b", "mean of a and b"])[:, None]   # the family sits one point higher
    related = {"a": ["mean of a and b"], "b": ["mean of a and b"], "mean of a and b": ["a", "b"]}
    plain = read_at_accuracy(accuracy, rate, decoder, np.array([80.0]))
    out = read_at_accuracy(accuracy, rate, decoder, np.array([80.0]), related)
    assert "left_out_with_related" not in plain and out["left_out"] == plain["left_out"]
    assert out["left_out_with_related"]["by_decoder"]["mean of a and b"] == pytest.approx(1.0)       # only c is left
    assert out["left_out_with_related"]["by_decoder"]["c"] == pytest.approx(plain["left_out"]["by_decoder"]["c"])
    assert out["left_out_with_related"]["mean"] > plain["left_out"]["mean"]
