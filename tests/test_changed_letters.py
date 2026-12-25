"""The learned reading of corrected and overturned letters: shares of the changed letters from six measures without targets."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from authorship.changed_letters import SIX, fitted, read  # noqa: E402


def spellers(rng, n, slope):
    """Spellers whose shares of corrected and overturned letters follow their measures exactly."""
    m = {k: rng.random(n) for k in SIX}
    m["changed"] = 0.05 + 0.3 * rng.random(n)
    right = 0.4 + slope * (m["shared_bits"] - 0.5) - 0.2 * m["changed"]
    wrong = 0.3 - slope * (m["prior_entropy"] - 0.5)
    return m, {"rescue": right * m["changed"], "capture": wrong * m["changed"]}


def test_shares_that_follow_the_measures_are_found_in_other_spellers():
    rng = np.random.default_rng(0)
    learned = fitted(*spellers(rng, 40, 0.3))
    measures, counts = spellers(rng, 15, 0.3)
    found = read(learned, measures)
    for kind in ("rescue", "capture"):
        assert np.allclose(found[kind], counts[kind], atol=1e-10), kind


def test_a_reading_never_exceeds_the_changed_letters_nor_falls_below_nothing():
    rng = np.random.default_rng(1)
    learned = fitted(*spellers(rng, 40, 0.3))
    measures, _ = spellers(rng, 15, 0.3)
    measures["shared_bits"], measures["prior_entropy"] = np.linspace(-20, 20, 15), np.linspace(20, -20, 15)
    found = read(learned, measures)
    for kind in ("rescue", "capture"):
        assert found[kind].min() == 0 and np.allclose(found[kind].max(), measures["changed"][found[kind].argmax()]), kind
        assert (found[kind] <= measures["changed"] + 1e-15).all()


def test_spellers_with_more_changed_letters_count_more_and_those_without_any_do_not_count():
    rng = np.random.default_rng(2)
    measures, counts = spellers(rng, 40, 0.3)
    before = read(fitted(measures, counts), measures)
    few = {k: np.append(v, rng.random()) for k, v in measures.items()}
    few["changed"][-1] = 0.0
    after = read(fitted(few, {k: np.append(v, 0.0) for k, v in counts.items()}), measures)
    assert np.allclose(after["capture"], before["capture"], atol=1e-10) and np.isfinite(after["rescue"]).all()
    noisy = {k: v.copy() for k, v in counts.items()}
    rare = {k: v.copy() for k, v in measures.items()}
    rare["changed"][0], noisy["capture"][0], noisy["rescue"][0] = 1e-9, 1e-9, 0.0  # one letter, overturned: a share of 1
    off = np.abs(read(fitted(rare, noisy), {k: v[1:] for k, v in rare.items()})["capture"] - counts["capture"][1:]).max()
    assert off < 1e-6


def test_the_measures_are_those_that_typing_stores():
    from authorship.free_text import MEASURES
    assert set(SIX) <= set(MEASURES) and len(SIX) == 6


def test_letters_along_further_axes():
    """The weight analysis reads spellers by weights at once."""
    rng = np.random.default_rng(3)
    learned = fitted(*spellers(rng, 40, 0.3))
    measures, counts = spellers(rng, 12, 0.3)
    square = read(learned, {k: v.reshape(3, 4) for k, v in measures.items()})
    assert square["rescue"].shape == (3, 4) and square["rescue"] == pytest.approx(counts["rescue"].reshape(3, 4), abs=1e-10)
