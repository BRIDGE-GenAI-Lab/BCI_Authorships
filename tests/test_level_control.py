import numpy as np
import pytest

from authorship.free_text import MEASURES
from authorship.level_control import DIALS, FINE, curves, fit_level, outcome, picks, rates, weighted


def spellers(n=12, seed=0):
    """Synthetic spellers whose harm is 0.4 times the prior's share, with other relations to the weight."""
    rng, w = np.random.default_rng(seed), np.array([0.03, 0.1, 0.3, 1.0])
    scale = rng.uniform(0.02, 0.4, n)[:, None]
    m = np.zeros((n, 4, len(MEASURES)))
    share = scale * w[None] ** 0.8
    m[..., MEASURES.index("neural_bits")] = 1 - share
    m[..., MEASURES.index("prior_bits")] = share
    m[..., MEASURES.index("harm")] = 0.4 * share
    m[..., MEASURES.index("correct")] = 0.8 - 0.4 * share
    m[..., MEASURES.index("neural_correct")] = 0.8
    m[..., MEASURES.index("changed")] = 0.4 * share * rng.uniform(1, 3, n)[:, None]
    m[..., MEASURES.index("letters")] = 1
    return m, w


def test_one_share_level_gives_one_harm_when_harm_follows_the_share():
    m, w = spellers()
    c = curves(m, m, w)
    level = fit_level(c, "ncf_share", [0.01])[0]
    share, fixed = (outcome(c, picks(c["dial"][d], fit_level(c, d, [0.01]))[:, 0]) for d in ("ncf_share", "fixed_weight"))
    assert abs(level - 0.025) < 0.002
    assert share["sd"] < 0.001 < fixed["sd"]
    assert abs(share["mean"] - 0.01) < 0.001 and abs(fixed["mean"] - 0.01) < 0.001


def test_picks_reach_the_level_or_stop_at_the_last_weight():
    v = np.linspace(0, 1, FINE)[None] * np.array([[1.0], [0.2]])
    at = picks(v, [0.5])[:, 0]
    assert v[0, at[0]] >= 0.5 > v[0, at[0] - 1]
    assert at[1] == FINE - 1


def test_participants_count_equally_and_missing_ones_are_left_out():
    sums = np.zeros((1, 1, 3, len(MEASURES)))
    sums[0, 0, :, MEASURES.index("letters")] = [10, 1000, 0]
    sums[0, 0, :, MEASURES.index("harm")] = [1, 0, 0]
    r = rates(sums)
    assert np.isnan(r[0, 0, 2]).all()
    assert weighted(r)[0, 0, MEASURES.index("harm")] == pytest.approx(0.05)
    assert weighted(r, [3, 1, 5])[0, 0, MEASURES.index("harm")] == pytest.approx(0.075)


def test_every_dial_rises_with_the_weight():
    m, w = spellers()
    m[..., MEASURES.index("fused_entropy")] = 1 - 0.5 * m[..., MEASURES.index("prior_bits")]
    m[..., MEASURES.index("neural_entropy")] = 1.0
    m[..., MEASURES.index("prior_entropy")] = 3.0
    c = curves(m, m, w)
    for name in DIALS:
        assert (np.diff(c["dial"][name], axis=1) >= 0).all(), name
