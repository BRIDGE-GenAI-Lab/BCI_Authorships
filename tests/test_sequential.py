"""Tests for the sequential posterior and stopping-rule engine."""

from __future__ import annotations

import math

import numpy as np
import pytest

from authorship.attribution import attribution_row, fuse
from authorship.calibration import apply_temperature, calibrated_fusion_frame, fit_temperature
from authorship.flashes import posterior_path
from authorship.grid import SYMBOLS
from authorship import sequential
from authorship.sequential import (
    RULES,
    Commit,
    bci_utility_bits_per_min,
    calibrate_paths,
    effective_prior,
    fit_partial_temperatures,
    replay_selection,
    wolpaw_itr_bits_per_min,
)

N = len(SYMBOLS)
UNIFORM = np.full(N, 1.0 / N)


def _row(top: float, symbol: int = 0) -> np.ndarray:
    row = np.full(N, (1.0 - top) / (N - 1))
    row[symbol] = top
    return row


def _path(tops, symbols=0) -> np.ndarray:
    if np.isscalar(symbols):
        symbols = [symbols] * len(tops)
    return np.stack([_row(top, symbol) for top, symbol in zip(tops, symbols)])


def _prior_on(symbol: int, mass: float) -> np.ndarray:
    prior = np.full(N, (1.0 - mass) / (N - 1))
    prior[symbol] = mass
    return prior


def _random_path(rng: np.random.Generator, n_flashes: int, target: int, signal: float = 0.8) -> np.ndarray:
    membership = (rng.random((n_flashes, N)) < 0.33).astype(float)
    scores = rng.normal(0.0, 1.0, n_flashes) + signal * membership[:, target]
    return posterior_path(scores, membership, np.ones(n_flashes, dtype=bool))


# ---------------------------------------------------------------- rule semantics


def test_rules_constant():
    assert RULES == ("P0", "P1", "P1a", "P2", "P3", "P4", "P5", "P6")


def test_p0_commits_when_neural_crosses():
    path = _path([0.2, 0.4, 0.6, 0.8, 0.95, 0.97, 0.99])
    commit = replay_selection(path, _prior_on(7, 0.5), rule="P0", tau=0.9)
    assert isinstance(commit, Commit)
    assert commit.n_flashes == 5
    assert commit.emitted == 0
    assert commit.neural_argmax == 0
    assert commit.neural_top_p == pytest.approx(0.95)
    assert not commit.capped
    assert not commit.prior_hastened
    assert not commit.reversal
    # P0 is the neural-only system: the prior (even a strong one on another symbol) is ignored.
    assert commit.ncf == 1.0
    assert commit.fused_top_p == pytest.approx(0.95)


def test_p1_prior_hastens_commit():
    path = _path([0.3, 0.6, 0.8, 0.95])
    prior = _prior_on(0, 0.2)
    # preconditions of the scenario, read from the shared fusion function
    assert fuse(path[0], prior).max() < 0.9
    assert fuse(path[1], prior).max() >= 0.9
    assert path[1].max() < 0.9
    commit = replay_selection(path, prior, rule="P1", tau=0.9)
    assert commit.n_flashes == 2
    assert commit.emitted == 0
    assert commit.prior_hastened
    assert not commit.reversal
    assert not commit.capped
    assert commit.neural_top_p == pytest.approx(0.6)
    assert commit.fused_top_p >= 0.9
    # P0 on the same path waits for the neural evidence alone
    assert replay_selection(path, prior, rule="P0", tau=0.9).n_flashes == 4


def test_prior_hastened_is_false_when_neural_crosses_at_the_same_flash():
    path = _path([0.5, 0.95, 0.99])
    commit = replay_selection(path, _prior_on(0, 0.2), rule="P1", tau=0.9)
    assert commit.n_flashes == 2
    assert commit.neural_top_p >= 0.9
    assert not commit.prior_hastened


@pytest.mark.parametrize(
    "rule, extra",
    [("P2", {"tau_n": 0.5}), ("P3", {}), ("P4", {"kappa": 1.0}), ("P5", {"tau_c": 0.9}), ("P6", {"delta": 0.1})],
)
def test_capped_commit_is_never_prior_hastened(rule, extra):
    # The strong prior on symbol 0 keeps the fused posterior above tau at every flash while the
    # neural posterior stays below it, but the extra condition of the rule is never met: neural
    # support of the fused symbol is 0.3 (< tau_n), the neural argmax is symbol 1 (P3), the
    # NCF is below kappa = 1 (P4), the neural top probability is 0.5 (< tau_c, P5) and the prior
    # pulls the fused posterior about 1.7 bits from the neural one (> delta, P6). The selection is
    # forced at its last flash.
    prior = _prior_on(0, 0.9)
    disagree = np.full(N, 0.2 / 34)
    disagree[1], disagree[0] = 0.5, 0.3
    path = np.stack([disagree] * 3)
    assert fuse(path[-1], prior).max() >= 0.9
    assert path[-1].max() < 0.9
    commit = replay_selection(path, prior, rule=rule, tau=0.9, **extra)
    assert commit.capped
    assert commit.n_flashes == 3
    assert commit.fused_top_p >= 0.9 > commit.neural_top_p
    assert not commit.prior_hastened
    # the same state is prior-hastened when the rule without an extra condition triggers on it
    triggered = replay_selection(path, prior, rule="P1", tau=0.9)
    assert not triggered.capped
    assert triggered.prior_hastened


def test_p3_waits_for_agreement():
    # Neural argmax is symbol 1 for three flashes while a strong prior on symbol 0 pushes the
    # fused posterior over 0.9 with a different argmax; at flash 4 the neural argmax moves to 0.
    prior = _prior_on(0, 0.9)
    disagree = np.full(N, 0.2 / 34)
    disagree[1], disagree[0] = 0.5, 0.3
    agree = np.full(N, 0.1 / 35)
    agree[0] = 0.9
    path = np.stack([disagree, disagree, disagree, agree, agree])
    p1 = replay_selection(path, prior, rule="P1", tau=0.9)
    assert p1.n_flashes == 1
    assert p1.emitted == 0
    assert p1.neural_argmax == 1
    assert p1.reversal
    p3 = replay_selection(path, prior, rule="P3", tau=0.9)
    assert p3.n_flashes == 4
    assert p3.emitted == 0
    assert p3.neural_argmax == 0
    assert not p3.reversal
    assert not p3.capped


def test_p2_requires_neural_support_of_the_fused_symbol():
    prior = _prior_on(0, 0.9)
    weak = np.full(N, 0.2 / 34)
    weak[1], weak[0] = 0.5, 0.3  # neural support of the fused argmax (symbol 0) is 0.3
    strong = np.full(N, 0.1 / 35)
    strong[0] = 0.9
    path = np.stack([weak, weak, strong])
    assert fuse(weak, prior).max() >= 0.9
    assert replay_selection(path, prior, rule="P1", tau=0.9).n_flashes == 1
    assert replay_selection(path, prior, rule="P2", tau=0.9, tau_n=0.2).n_flashes == 1
    p2 = replay_selection(path, prior, rule="P2", tau=0.9, tau_n=0.5)
    assert p2.n_flashes == 3
    assert not p2.capped


def test_p4_kappa_one_never_commits_early():
    path = _path([0.4, 0.6, 0.8, 0.9, 0.95])
    prior = _prior_on(0, 0.3)
    commit = replay_selection(path, prior, rule="P4", tau=0.5, kappa=1.0)
    assert commit.capped
    assert commit.n_flashes == len(path)
    # with the prior removed the neural evidence cannot be displaced, NCF is 1 by definition,
    # and the same rule commits at the first flash that meets tau
    uniform = replay_selection(path, UNIFORM, rule="P4", tau=0.5, kappa=1.0)
    assert not uniform.capped
    assert uniform.n_flashes == 2
    assert uniform.ncf == 1.0


def test_p4_kappa_zero_equals_p1():
    rng = np.random.default_rng(3)
    for _ in range(6):
        path = _random_path(rng, 60, int(rng.integers(N)))
        prior = rng.dirichlet(np.full(N, 0.5))
        p1 = replay_selection(path, prior, rule="P1", tau=0.8)
        p4 = replay_selection(path, prior, rule="P4", tau=0.8, kappa=0.0)
        assert (p1.n_flashes, p1.emitted, p1.capped) == (p4.n_flashes, p4.emitted, p4.capped)


def test_p4_waits_for_the_neural_share():
    # A strong prior on symbol 0 carries the fused posterior over tau at flash 1 while the neural
    # evidence is still weak (NCF about 0.11); P4 waits until the neural share reaches kappa.
    prior = _prior_on(0, 0.6)
    path = _path([0.12, 0.2, 0.5, 0.8, 0.97])
    p1 = replay_selection(path, prior, rule="P1", tau=0.85)
    assert p1.n_flashes == 1
    assert p1.prior_hastened
    assert p1.ncf < 0.2
    p4 = replay_selection(path, prior, rule="P4", tau=0.85, kappa=0.7)
    assert p4.n_flashes == 4
    assert not p4.capped
    assert p4.ncf >= 0.7
    assert p4.prior_hastened  # neural top p is 0.8 < 0.85 while the fused posterior is above it
    assert replay_selection(path, prior, rule="P4", tau=0.85, kappa=0.3).n_flashes == 3


def test_p5_requires_neural_confidence():
    # A prior of 0.9 on symbol 0 carries the fused posterior over tau = 0.9 from the first flash while the
    # neural top probability climbs 0.15, 0.25, 0.35, 0.6 on the same symbol: P5 waits for it to reach tau_c.
    prior = _prior_on(0, 0.9)
    path = _path([0.15, 0.25, 0.35, 0.6])
    assert all(fuse(row, prior).max() >= 0.9 for row in path)
    assert replay_selection(path, prior, rule="P1", tau=0.9).n_flashes == 1
    for tau_c, flash in ((0.1, 1), (0.2, 2), (0.3, 3), (0.5, 4)):
        commit = replay_selection(path, prior, rule="P5", tau=0.9, tau_c=tau_c)
        assert commit.n_flashes == flash and not commit.capped, tau_c
        assert commit.neural_top_p >= tau_c
        if flash > 1:
            assert path[flash - 2].max() < tau_c  # the flash before was still below the floor
        assert commit.prior_hastened  # fused at or above 0.9 while the neural top probability is below it
    never = replay_selection(path, prior, rule="P5", tau=0.9, tau_c=0.7)
    assert never.capped and never.n_flashes == 4 and not never.prior_hastened
    # The floor reads the neural top probability, not the neural support of the fused symbol (that is P2):
    # neural 0.4 on symbol 2 and 0.1 on symbol 0 under a prior of 0.97 on symbol 0.
    split = np.full(N, 0.5 / 34)
    split[2], split[0] = 0.4, 0.1
    split_path, split_prior = np.stack([split, split]), _prior_on(0, 0.97)
    assert fuse(split, split_prior).max() >= 0.9 and int(fuse(split, split_prior).argmax()) == 0
    p5 = replay_selection(split_path, split_prior, rule="P5", tau=0.9, tau_c=0.3)
    assert (p5.n_flashes, p5.emitted, p5.neural_argmax, p5.reversal, p5.capped) == (1, 0, 2, True, False)
    assert replay_selection(split_path, split_prior, rule="P2", tau=0.9, tau_n=0.3).capped
    # Neural-fallback twin: only a capped commit changes, to the neural argmax.
    fused_cap = replay_selection(split_path, split_prior, rule="P5", tau=0.9, tau_c=0.5)
    neural_cap = replay_selection(split_path, split_prior, rule="P5", tau=0.9, tau_c=0.5, cap_fallback="neural")
    assert fused_cap.capped and fused_cap.emitted == 0 and fused_cap.reversal
    assert neural_cap.capped and neural_cap.emitted == 2 and not neural_cap.reversal
    assert neural_cap._replace(emitted=0, reversal=True) == fused_cap
    assert replay_selection(split_path, split_prior, rule="P5", tau=0.9, tau_c=0.3, cap_fallback="neural") == p5
    with pytest.raises(ValueError, match="tau_c"):
        replay_selection(path, prior, rule="P5", tau=0.9)
    with pytest.raises(ValueError, match="tau_c"):
        replay_selection(path, prior, rule="P5", tau=0.9, tau_c=float("nan"))


def _hand_pull_bits(a: float, m: float) -> tuple[float, float]:
    """Fused top probability and D(f||n) in bits, by hand, for neural top ``a`` and prior top ``m`` on one symbol.

    With every other symbol equal in both sources, f_0 = a m / (a m + (1 - a)(1 - m) / 35) and the other 35
    fused probabilities are equal, so D(f||n) = f_0 log2(f_0 / a) + (1 - f_0) log2((1 - f_0) / (1 - a)).
    """
    f0 = a * m / (a * m + (1.0 - a) * (1.0 - m) / 35.0)
    return f0, f0 * math.log2(f0 / a) + (1.0 - f0) * math.log2((1.0 - f0) / (1.0 - a))


def test_p6_caps_prior_pull():
    # Neural top probability 0.2, 0.5, 0.8, 0.95 on symbol 0 under a prior of 0.9 on the same symbol: the
    # fused posterior is above tau = 0.9 throughout, and the prior pulls it 2.20, 0.97, 0.31 and 0.07 bits
    # away from the neural posterior. P6 commits at the first flash whose pull is at most delta.
    tops, mass = (0.2, 0.5, 0.8, 0.95), 0.9
    path, prior = _path(list(tops)), _prior_on(0, mass)
    hand = [_hand_pull_bits(a, mass) for a in tops]
    assert [round(pull, 2) for _, pull in hand] == [2.2, 0.97, 0.31, 0.07]
    assert all(f0 >= 0.9 for f0, _ in hand)
    for row, (_, pull) in zip(path, hand):  # the hand formula is the package's divergence
        assert attribution_row(row, prior, fuse(row, prior), 0)["prior_displacement_bits"] == pytest.approx(
            pull, rel=1e-9)
    assert replay_selection(path, prior, rule="P1", tau=0.9).n_flashes == 1
    for delta in (0.1, 0.25, 0.5, 1.0):
        expected = next(t for t, (_, pull) in enumerate(hand, start=1) if pull <= delta)
        commit = replay_selection(path, prior, rule="P6", tau=0.9, delta=delta)
        assert commit.n_flashes == expected and not commit.capped, delta
    assert [replay_selection(path, prior, rule="P6", tau=0.9, delta=d).n_flashes for d in (0.1, 0.25, 0.5, 1.0)] == [
        4, 4, 3, 2]
    assert replay_selection(path, prior, rule="P6", tau=0.9, delta=0.05).capped
    # A uniform prior pulls nothing: P6 is P1 whatever delta.
    for delta in (0.1, 1.0):
        assert replay_selection(path, UNIFORM, rule="P6", tau=0.9, delta=delta) == replay_selection(
            path, UNIFORM, rule="P1", tau=0.9)
    # A prior of 0.95 on symbol 1 against neural evidence rising on symbol 0: P1 commits to the prior's
    # symbol at flash 1; P6 never does (the pull stays above 4 bits) and caps, and its neural-fallback twin
    # emits the neural argmax there.
    capture_path, capture_prior = _path([0.3, 0.45, 0.6]), _prior_on(1, 0.95)
    p1 = replay_selection(capture_path, capture_prior, rule="P1", tau=0.9)
    assert (p1.n_flashes, p1.emitted, p1.reversal) == (1, 1, True)
    for row in capture_path:
        assert attribution_row(row, capture_prior, fuse(row, capture_prior), 0)["prior_displacement_bits"] > 4.0
    fused_cap = replay_selection(capture_path, capture_prior, rule="P6", tau=0.9, delta=1.0)
    neural_cap = replay_selection(capture_path, capture_prior, rule="P6", tau=0.9, delta=1.0, cap_fallback="neural")
    assert fused_cap.capped and fused_cap.n_flashes == 3 and fused_cap.emitted == 1
    assert neural_cap.capped and neural_cap.emitted == 0 and not neural_cap.reversal
    with pytest.raises(ValueError, match="delta"):
        replay_selection(path, prior, rule="P6", tau=0.9)
    with pytest.raises(ValueError, match="delta"):
        replay_selection(path, prior, rule="P6", tau=0.9, delta=float("nan"))
    # A threshold the rule does not read is not inspected.
    replay_selection(path, prior, rule="P1", tau=0.9, tau_c=float("nan"), delta=float("nan"))
    replay_selection(path, prior, rule="P5", tau=0.9, tau_c=0.3, delta=float("nan"))


def test_never_satisfied_commits_at_last_flash():
    rng = np.random.default_rng(5)
    path = _random_path(rng, 25, 4)
    prior = rng.dirichlet(np.full(N, 0.5))
    for rule in RULES:
        commit = replay_selection(path, prior, rule=rule, tau=1.01, tau_n=0.1, kappa=0.1, tau_c=0.1, delta=1.0)
        assert commit.capped
        assert commit.n_flashes == 25
        assert not isinstance(commit.n_flashes, np.integer)


def test_min_flashes_delays_the_commit_and_can_exhaust_the_path():
    path = _path([0.95, 0.96, 0.97, 0.98, 0.99])
    prior = _prior_on(0, 0.1)
    assert replay_selection(path, prior, rule="P1", tau=0.9, min_flashes=0).n_flashes == 1
    assert replay_selection(path, prior, rule="P1", tau=0.9, min_flashes=1).n_flashes == 1
    assert replay_selection(path, prior, rule="P1", tau=0.9, min_flashes=4).n_flashes == 4
    assert replay_selection(path, prior, rule="P0", tau=0.9, min_flashes=5).n_flashes == 5
    beyond = replay_selection(path, prior, rule="P1", tau=0.9, min_flashes=9)
    assert beyond.capped
    assert beyond.n_flashes == 5


def test_commit_field_types():
    commit = replay_selection(_path([0.5, 0.95]), _prior_on(0, 0.1), rule="P1", tau=0.9)
    assert type(commit.n_flashes) is int
    assert type(commit.emitted) is int
    assert type(commit.neural_argmax) is int
    assert type(commit.neural_top_p) is float
    assert type(commit.fused_top_p) is float
    assert type(commit.ncf) is float
    assert type(commit.prior_hastened) is bool
    assert type(commit.reversal) is bool
    assert type(commit.capped) is bool


def test_ties_go_to_the_lowest_index():
    both = np.full(N, 0.2 / 34)
    both[3], both[9] = 0.4, 0.4
    commit = replay_selection(np.stack([both]), UNIFORM, rule="P0", tau=0.3)
    assert commit.emitted == 3
    assert commit.neural_argmax == 3
    fused = replay_selection(np.stack([both]), UNIFORM, rule="P1", tau=0.3)
    assert fused.emitted == 3
    # a completely flat posterior and a flat prior tie everywhere
    flat = replay_selection(np.stack([UNIFORM]), UNIFORM, rule="P1", tau=0.0)
    assert flat.emitted == 0
    assert flat.ncf == 1.0


def test_input_validation():
    path = _path([0.5, 0.95])
    prior = _prior_on(0, 0.1)
    with pytest.raises(ValueError, match="rule"):
        replay_selection(path, prior, rule="P9", tau=0.9)
    with pytest.raises(ValueError, match="tau_n"):
        replay_selection(path, prior, rule="P2", tau=0.9)
    with pytest.raises(ValueError, match="kappa"):
        replay_selection(path, prior, rule="P4", tau=0.9)
    with pytest.raises(ValueError, match="min_flashes"):
        replay_selection(path, prior, rule="P1", tau=0.9, min_flashes=-1)
    with pytest.raises(ValueError, match="neural_path"):
        replay_selection(path[:, :30], prior, rule="P1", tau=0.9)
    with pytest.raises(ValueError, match="neural_path"):
        replay_selection(path[:0], prior, rule="P1", tau=0.9)
    with pytest.raises(ValueError, match="neural_path"):
        replay_selection(path * 2.0, prior, rule="P1", tau=0.9)
    with pytest.raises(ValueError, match="prior"):
        replay_selection(path, prior[:10], rule="P1", tau=0.9)
    with pytest.raises(ValueError, match="prior"):
        replay_selection(path, prior * 2.0, rule="P1", tau=0.9)
    nan_path = path.copy()
    nan_path[0, 0] = np.nan
    with pytest.raises(ValueError, match="neural_path"):
        replay_selection(nan_path, prior, rule="P1", tau=0.9)


def test_nan_thresholds_are_rejected_for_the_rules_that_use_them():
    path = _path([0.5, 0.95])
    prior = _prior_on(0, 0.1)
    with pytest.raises(ValueError, match="tau_n"):
        replay_selection(path, prior, rule="P2", tau=0.9, tau_n=float("nan"))
    with pytest.raises(ValueError, match="kappa"):
        replay_selection(path, prior, rule="P4", tau=0.9, kappa=float("nan"))
    with pytest.raises(ValueError, match="tau"):
        replay_selection(path, prior, rule="P1", tau=float("nan"))
    # a threshold the rule does not read is not inspected
    replay_selection(path, prior, rule="P1", tau=0.9, tau_n=float("nan"), kappa=float("nan"))
    replay_selection(path, prior, rule="P3", tau=0.9, tau_n=float("nan"), kappa=float("nan"))


@pytest.mark.parametrize("excess, accepted", [(5e-6, True), (2e-5, False)])
def test_sum_tolerance_matches_the_shared_validation(excess, accepted):
    # attribution._validate accepts a total within np.isclose(total, 1, atol=1e-6) (default rtol
    # 1e-5): 1 + 5e-6 passes and 1 + 2e-5 does not; the engine accepts and rejects the same inputs.
    row = _row(0.6) * (1.0 + excess)
    path = np.stack([row, _row(0.95)])
    prior = _prior_on(0, 0.1) * (1.0 + excess)

    def shared_accepts(neural, prior_vector):
        try:
            fuse(neural, prior_vector)
        except ValueError:
            return False
        return True

    def engine_accepts(neural_path, prior_vector):
        try:
            replay_selection(neural_path, prior_vector, rule="P1", tau=0.9)
        except ValueError:
            return False
        return True

    assert shared_accepts(row, _prior_on(0, 0.1)) is accepted
    assert engine_accepts(path, _prior_on(0, 0.1)) is accepted
    assert shared_accepts(_row(0.6), prior) is accepted
    assert engine_accepts(path[1:], prior) is accepted


# ---------------------------------------------------------------- effective prior and fusion


def test_p1a_mixture_is_distribution():
    rng = np.random.default_rng(7)
    prior = rng.dirichlet(np.full(N, 0.1))
    mixed = effective_prior(prior, "P1a")
    assert mixed.shape == (N,)
    assert mixed.sum() == pytest.approx(1.0, abs=1e-12)
    assert (mixed >= 0.1 / N - 1e-15).all()
    assert np.allclose(mixed, 0.9 * prior + 0.1 / N)
    fuse(UNIFORM, mixed)  # accepted by the shared fusion function
    assert np.array_equal(effective_prior(prior, "P1"), prior)
    for rule in ("P2", "P3", "P4"):
        assert np.array_equal(effective_prior(prior, rule), prior)
    assert np.allclose(effective_prior(prior, "P0"), UNIFORM)


def test_p1a_keeps_neural_evidence_able_to_overrule_a_near_certain_prior():
    # A prior that all but rules out symbol 0 fixes the P1 emission on symbol 1; the uniform
    # tenth of the P1a mixture lets decisive neural evidence for symbol 0 win.
    prior = _prior_on(1, 1.0 - 35e-9)
    path = _path([0.999, 0.9995], symbols=0)
    assert fuse(path[0], prior).argmax() == 1
    assert fuse(path[0], effective_prior(prior, "P1a")).argmax() == 0
    p1 = replay_selection(path, prior, rule="P1", tau=0.9)
    p1a = replay_selection(path, prior, rule="P1a", tau=0.9)
    assert (p1.n_flashes, p1.emitted, p1.reversal) == (1, 1, True)
    assert (p1a.n_flashes, p1a.emitted, p1a.reversal) == (1, 0, False)
    assert p1a.ncf > p1.ncf


def test_vectorised_fusion_matches_the_shared_fuse():
    rng = np.random.default_rng(11)
    path = _random_path(rng, 40, 2)
    prior = rng.dirichlet(np.full(N, 0.3))
    rows = sequential._fuse_rows(path, prior)
    for t in range(len(path)):
        assert np.allclose(rows[t], fuse(path[t], prior), rtol=0, atol=1e-14)


def test_final_flash_matches_attribution_row():
    rng = np.random.default_rng(13)
    for _ in range(25):
        target = int(rng.integers(N))
        path = _random_path(rng, 30, target)
        prior = rng.dirichlet(np.full(N, 0.4))
        neural = path[-1]
        for rule, eff in (("P1", prior), ("P1a", 0.9 * prior + 0.1 / N), ("P3", prior)):
            commit = replay_selection(path, prior, rule=rule, tau=1.01, tau_n=0.1, kappa=0.1)
            assert commit.capped and commit.n_flashes == 30
            fused = fuse(neural, eff)
            row = attribution_row(neural, eff, fused, target)
            assert commit.emitted == SYMBOLS.index(row["emitted_symbol"])
            assert commit.neural_argmax == row["neural_argmax"]
            assert commit.reversal == (row["fused_argmax"] != row["neural_argmax"])
            assert commit.fused_top_p == pytest.approx(row["p_fused_emitted"], abs=1e-12)
            assert commit.ncf == pytest.approx(row["ncf"], abs=1e-9)
        p0 = replay_selection(path, prior, rule="P0", tau=1.01)
        assert p0.emitted == int(neural.argmax())
        assert not p0.reversal


def test_ncf_is_one_for_a_uniform_prior_and_zero_for_uniform_neural_evidence():
    rng = np.random.default_rng(17)
    path = _random_path(rng, 20, 5)
    flat_path = np.tile(UNIFORM, (6, 1))
    prior = rng.dirichlet(np.full(N, 0.4))
    assert replay_selection(path, UNIFORM, rule="P1", tau=1.01).ncf == 1.0
    # flat neural evidence leaves the posterior equal to the prior: no neural displacement
    assert replay_selection(flat_path, prior, rule="P1", tau=1.01).ncf == pytest.approx(0.0, abs=1e-9)
    # both sources flat: defined as 1 (the prior cannot displace the posterior), never NaN
    both_flat = replay_selection(flat_path, UNIFORM, rule="P4", tau=0.0, kappa=1.0)
    assert both_flat.ncf == 1.0
    assert not both_flat.capped
    assert both_flat.n_flashes == 1


def test_ncf_helper_handles_degenerate_rows_without_nan():
    flat = np.tile(UNIFORM, (3, 1))
    assert np.array_equal(sequential._ncf_rows(flat, flat, UNIFORM), np.ones(3))
    peaked = np.tile(_row(0.9), (2, 1))
    assert np.array_equal(sequential._ncf_rows(peaked, peaked, UNIFORM), np.ones(2))


# ---------------------------------------------------------------- differential check against fuse + attribution_row


def _reference_replay(path, prior, rule, tau, tau_n, kappa, min_flashes, tau_c=None, delta=None):
    """Row-by-row restatement of the specification using fuse and attribution_row."""
    if rule == "P0":
        eff = UNIFORM
    elif rule == "P1a":
        eff = 0.9 * prior + 0.1 / N
    else:
        eff = prior
    total = len(path)
    for t in range(max(1, min_flashes), total + 1):
        n_t = path[t - 1]
        f_t = fuse(n_t, eff)
        f_arg, n_arg = int(np.argmax(f_t)), int(np.argmax(n_t))
        if rule == "P0":
            ok = n_t.max() >= tau
        else:
            ok = f_t.max() >= tau
            if rule == "P2":
                ok = ok and n_t[f_arg] >= tau_n
            if rule == "P3":
                ok = ok and n_arg == f_arg
            if rule == "P4":
                ncf = attribution_row(n_t, eff, f_t, 0)["ncf"]
                ok = ok and bool(ncf >= kappa)
            if rule == "P5":
                ok = ok and n_t.max() >= tau_c
            if rule == "P6":
                ok = ok and attribution_row(n_t, eff, f_t, 0)["prior_displacement_bits"] <= delta
        if ok:
            return t, (n_arg if rule == "P0" else f_arg), False
    t = total
    n_t = path[t - 1]
    f_t = fuse(n_t, eff)
    return t, (int(np.argmax(n_t)) if rule == "P0" else int(np.argmax(f_t))), True


def test_replay_matches_a_row_by_row_reference():
    rng = np.random.default_rng(23)
    taus = [0.5, 0.7, 0.9, 0.99, 1.01]
    for _ in range(10):
        target = int(rng.integers(N))
        path = _random_path(rng, 60, target, signal=float(rng.uniform(0.3, 1.2)))
        prior = rng.dirichlet(np.full(N, 0.5))
        for rule in RULES:
            for _ in range(2):
                tau = float(rng.choice(taus))
                tau_n = float(rng.choice([0.1, 0.3, 0.5]))
                kappa = float(rng.choice([0.5, 0.9, 1.0]))
                min_flashes = int(rng.choice([0, 1, 18, 500]))
                tau_c = float(rng.choice([0.1, 0.3, 0.5]))
                delta = float(rng.choice([0.1, 0.5, 1.0]))
                commit = replay_selection(
                    path, prior, rule=rule, tau=tau, tau_n=tau_n, kappa=kappa, tau_c=tau_c, delta=delta,
                    min_flashes=min_flashes,
                )
                t, emitted, capped = _reference_replay(path, prior, rule, tau, tau_n, kappa, min_flashes,
                                                       tau_c=tau_c, delta=delta)
                assert (commit.n_flashes, commit.emitted, commit.capped) == (t, emitted, capped), (
                    rule, tau, tau_n, kappa, tau_c, delta, min_flashes)
                n_t = path[t - 1]
                assert commit.neural_argmax == int(np.argmax(n_t))
                assert commit.neural_top_p == pytest.approx(float(n_t.max()), abs=1e-15)
                assert commit.reversal == (emitted != int(np.argmax(n_t)))
                eff = {"P0": UNIFORM, "P1a": 0.9 * prior + 0.1 / N}.get(rule, prior)
                expected_hastened = (
                    not capped and rule != "P0" and fuse(n_t, eff).max() >= tau and n_t.max() < tau
                )
                assert commit.prior_hastened == expected_hastened


# ---------------------------------------------------------------- partial-flash temperatures


def _calibration_set(rng, n_participants=10, per_participant=3, length=40, sharp=True):
    paths, targets, groups = [], [], []
    for participant in range(n_participants):
        for _ in range(per_participant):
            target = int(rng.integers(N))
            path = _random_path(rng, length, target, signal=1.0)
            paths.append(path)
            targets.append(target)
            groups.append(f"P{participant:02d}")
    return paths, np.array(targets), np.array(groups)


def _fit_time_fold_map(groups, n_folds=5):
    folds = sequential._fold_of_path(groups, n_folds)
    return {str(g): int(f) for g, f in zip(groups, folds)}


def test_fold_assignment_mirrors_calibrated_fusion_frame():
    import pandas as pd

    rng = np.random.default_rng(31)
    groups = np.repeat([f"P{i:02d}" for i in range(11)], [3, 5, 2, 4, 3, 6, 2, 3, 4, 5, 2])
    n = len(groups)
    frame = pd.DataFrame(
        {
            "participant": groups,
            "p_neural": list(rng.dirichlet(np.full(N, 0.3), size=n)),
            "p_lm": list(rng.dirichlet(np.full(N, 0.3), size=n)),
            "target_index": rng.integers(0, N, size=n),
        }
    )
    calibrated = calibrated_fusion_frame(frame, "participant", n_folds=5)
    folds = sequential._fold_of_path(groups, 5)
    assert sorted(set(folds.tolist())) == [0, 1, 2, 3, 4]
    used = calibrated["t_neural_used"].to_numpy()
    for fold in range(5):
        # every row that calibrated_fusion_frame calibrated together shares a temperature
        assert len(set(used[folds == fold].tolist())) == 1
    # a participant never straddles two folds
    for participant in np.unique(groups):
        assert len(set(folds[groups == participant].tolist())) == 1


def test_partial_temperatures_are_fitted_on_the_other_folds_rows_of_each_bin():
    rng = np.random.default_rng(37)
    paths, targets, groups = _calibration_set(rng, length=40)
    temperatures = fit_partial_temperatures(paths, targets, groups)
    assert len(temperatures) == 5
    folds = sequential._fold_of_path(groups, 5)
    for fold in range(5):
        assert sorted(temperatures[fold]) == [0, 1, 2]  # 40 flashes -> bins of 18, 18, 4
        train = [i for i in range(len(paths)) if folds[i] != fold]
        for bin_index in range(3):
            lo, hi = 18 * bin_index, 18 * (bin_index + 1)
            rows = np.concatenate([paths[i][lo:hi] for i in train])
            hits = np.concatenate([np.full(len(paths[i][lo:hi]), targets[i]) for i in train])
            assert temperatures[fold][bin_index] == pytest.approx(fit_temperature(rows, hits))
            assert type(temperatures[fold][bin_index]) is float


def test_partial_temperature_uses_other_folds_only():
    rng = np.random.default_rng(41)
    paths, targets, groups = _calibration_set(rng, length=40)
    baseline = fit_partial_temperatures(paths, targets, groups)
    folds = sequential._fold_of_path(groups, 5)
    held = 2
    perturbed_paths = [p.copy() for p in paths]
    perturbed_targets = targets.copy()
    for i in np.flatnonzero(folds == held):
        # make the held-out fold's rows badly miscalibrated: sharp wrong posteriors
        perturbed_paths[i] = _path([0.99] * 40, symbols=int((targets[i] + 7) % N))
        perturbed_targets[i] = targets[i]
    perturbed = fit_partial_temperatures(perturbed_paths, perturbed_targets, groups)
    assert perturbed[held] == baseline[held]  # exactly unchanged: it never saw its own rows
    for fold in range(5):
        if fold != held:
            assert perturbed[fold] != baseline[fold]  # the other folds trained on them


def test_empty_training_bin_falls_back_to_the_nearest_lower_bin():
    rng = np.random.default_rng(43)
    # nine participants with 18-flash paths and one participant whose paths run 54 flashes
    paths, targets, groups = [], [], []
    for participant in range(10):
        length = 54 if participant == 9 else 18
        for _ in range(3):
            target = int(rng.integers(N))
            paths.append(_random_path(rng, length, target, signal=1.0))
            targets.append(target)
            groups.append(f"P{participant:02d}")
    targets = np.array(targets)
    groups = np.array(groups)
    temperatures = fit_partial_temperatures(paths, targets, groups)
    folds = sequential._fold_of_path(groups, 5)
    long_fold = int(folds[groups == "P09"][0])
    for fold in range(5):
        assert sorted(temperatures[fold]) == [0, 1, 2]
        if fold == long_fold:
            # bins 1 and 2 hold only this fold's own rows: nothing to fit on, so bin 0's temperature
            assert temperatures[fold][1] == temperatures[fold][0]
            assert temperatures[fold][2] == temperatures[fold][0]
        else:
            long_rows = [i for i in range(len(paths)) if folds[i] != fold and len(paths[i]) == 54]
            assert long_rows  # bins 1 and 2 are fitted on the long participant's rows
            rows = np.concatenate([paths[i][18:36] for i in long_rows])
            hits = np.concatenate([np.full(18, targets[i]) for i in long_rows])
            assert temperatures[fold][1] == pytest.approx(fit_temperature(rows, hits))


def test_fit_partial_temperatures_validation():
    rng = np.random.default_rng(47)
    paths, targets, groups = _calibration_set(rng, n_participants=4, length=20)
    with pytest.raises(ValueError, match="groups"):
        fit_partial_temperatures(paths, targets, groups)  # 4 participants < 5 folds
    paths, targets, groups = _calibration_set(rng, n_participants=6, length=20)
    with pytest.raises(ValueError, match="same length"):
        fit_partial_temperatures(paths, targets[:-1], groups)
    with pytest.raises(ValueError, match="targets"):
        fit_partial_temperatures(paths, targets + 40, groups)
    with pytest.raises(ValueError, match="flashes_per_bin"):
        fit_partial_temperatures(paths, targets, groups, flashes_per_bin=0)


def test_calibrate_paths_applies_the_held_out_folds_temperatures():
    rng = np.random.default_rng(53)
    paths, targets, groups = _calibration_set(rng, length=40)
    temperatures = fit_partial_temperatures(paths, targets, groups)
    calibrated = calibrate_paths(paths, groups, temperatures)
    folds = sequential._fold_of_path(groups, 5)
    assert len(calibrated) == len(paths)
    for i, (raw, out) in enumerate(zip(paths, calibrated)):
        assert out.shape == raw.shape
        assert np.allclose(out.sum(axis=1), 1.0)
        for t in (0, 17, 18, 35, 36, 39):
            expected = apply_temperature(raw[t], temperatures[folds[i]][t // 18])
            assert np.allclose(out[t], expected, rtol=0, atol=1e-15)
    # the inputs are not modified
    assert paths[0] is not calibrated[0]


def test_calibrate_paths_identity_at_unit_temperature_and_custom_bin_width():
    rng = np.random.default_rng(59)
    paths, targets, groups = _calibration_set(rng, length=24)
    fold_map = _fit_time_fold_map(groups)
    unit = sequential.PartialTemperatures([{0: 1.0, 1: 1.0, 2: 1.0} for _ in range(5)], fold_map)
    calibrated = calibrate_paths(paths, groups, unit)
    for raw, out in zip(paths, calibrated):
        assert np.allclose(raw, out, rtol=0, atol=1e-12)
    hot = sequential.PartialTemperatures(
        [{0: 2.0, 1: 4.0, 2: 1.0} for _ in range(5)], fold_map, flashes_per_bin=12
    )
    wide = calibrate_paths(paths, groups, hot)
    assert np.allclose(wide[0][12], apply_temperature(paths[0][12], 4.0), rtol=0, atol=1e-15)
    assert np.allclose(wide[0][11], apply_temperature(paths[0][11], 2.0), rtol=0, atol=1e-15)


def test_calibrate_paths_uses_the_nearest_lower_bin_beyond_the_fitted_range():
    rng = np.random.default_rng(61)
    paths, _, groups = _calibration_set(rng, length=40)
    temperatures = sequential.PartialTemperatures(
        [{0: 1.0, 1: 3.0} for _ in range(5)], _fit_time_fold_map(groups)  # bin 2 absent
    )
    calibrated = calibrate_paths(paths, groups, temperatures)
    assert np.allclose(calibrated[0][39], apply_temperature(paths[0][39], 3.0), rtol=0, atol=1e-15)


def _unequal_participants(rng, sizes, length=20):
    paths, targets, groups = [], [], []
    for participant, size in enumerate(sizes):
        for _ in range(size):
            target = int(rng.integers(N))
            paths.append(_random_path(rng, length, target, signal=1.0))
            targets.append(target)
            groups.append(f"P{participant:02d}")
    return paths, np.array(targets), np.array(groups)


def test_fit_returns_the_fit_time_fold_of_every_participant():
    rng = np.random.default_rng(71)
    paths, targets, groups = _unequal_participants(rng, [6, 5, 5, 4, 4, 3, 3, 2, 2, 2])
    fitted = fit_partial_temperatures(paths, targets, groups)
    assert isinstance(fitted, list) and len(fitted) == 5
    assert all(isinstance(by_bin, dict) for by_bin in fitted)
    assert fitted.flashes_per_bin == 18
    assert fitted.fold_of == _fit_time_fold_map(groups)
    assert set(fitted.fold_of) == {f"P{i:02d}" for i in range(10)}


def test_calibrate_paths_keeps_the_fit_time_fold_when_the_set_changes():
    # Participants with unequal numbers of selections: dropping selections of one participant
    # renumbers GroupKFold's folds, so a fold looked up by position would hand a participant
    # temperatures fitted on its own rows.
    rng = np.random.default_rng(73)
    paths, targets, groups = _unequal_participants(rng, [30, 28, 26, 24, 22, 20, 18, 16, 14, 12])
    fitted = fit_partial_temperatures(paths, targets, groups)
    fit_folds = sequential._fold_of_path(groups, 5)

    keep = np.ones(len(groups), dtype=bool)
    keep[np.flatnonzero(groups == "P00")[:20]] = False
    subset_paths = [p for p, k in zip(paths, keep) if k]
    subset_groups = groups[keep]
    # the scenario matters: a fold rebuilt from the subset alone moves participants to other folds
    rebuilt = sequential._fold_of_path(subset_groups, 5)
    subset_fit_folds = fit_folds[keep]
    assert (rebuilt != subset_fit_folds).any()

    calibrated = calibrate_paths(subset_paths, subset_groups, fitted)
    assert len(calibrated) == len(subset_paths)
    for raw, out, fold in zip(subset_paths, calibrated, subset_fit_folds):
        for t in (0, 17, 18, 19):
            expected = apply_temperature(raw[t], fitted[int(fold)][t // 18])
            assert np.allclose(out[t], expected, rtol=0, atol=1e-15)
    # and on the full set the subset's calibration is unchanged for the participants kept whole
    full = calibrate_paths(paths, groups, fitted)
    kept_indices = np.flatnonzero(keep)
    for position, index in enumerate(kept_indices):
        assert np.array_equal(calibrated[position], full[index])


def test_calibrate_paths_rejects_a_participant_the_fit_never_saw():
    rng = np.random.default_rng(79)
    paths, targets, groups = _unequal_participants(rng, [6, 5, 5, 4, 4, 3, 3, 2, 2, 2])
    fitted = fit_partial_temperatures(paths, targets, groups)
    new_groups = groups.copy()
    new_groups[0] = "P99"
    with pytest.raises(ValueError, match="P99"):
        calibrate_paths(paths, new_groups, fitted)


def test_calibrate_paths_needs_the_fitted_temperatures_object():
    rng = np.random.default_rng(83)
    paths, targets, groups = _unequal_participants(rng, [6, 5, 5, 4, 4, 3, 3, 2, 2, 2])
    fitted = fit_partial_temperatures(paths, targets, groups)
    with pytest.raises(TypeError, match="fit_partial_temperatures"):
        calibrate_paths(paths, groups, list(fitted))
    with pytest.raises(ValueError, match="same length"):
        calibrate_paths(paths, groups[:-1], fitted)


def test_partial_temperatures_object_validates_its_fold_map():
    with pytest.raises(ValueError, match="fold"):
        sequential.PartialTemperatures([{0: 1.0}] * 5, {"P00": 7})
    with pytest.raises(ValueError, match="flashes_per_bin"):
        sequential.PartialTemperatures([{0: 1.0}] * 5, {"P00": 0}, flashes_per_bin=0)


def test_paths_are_validated_when_fitting_and_calibrating():
    rng = np.random.default_rng(89)
    paths, targets, groups = _unequal_participants(rng, [6, 5, 5, 4, 4, 3, 3, 2, 2, 2])
    fitted = fit_partial_temperatures(paths, targets, groups)
    not_nan = [p.copy() for p in paths]
    not_nan[2][3, 4] = np.nan
    unnormalised = [p.copy() for p in paths]
    unnormalised[2][0] *= 2.0
    negative = [p.copy() for p in paths]
    negative[2][1, 0] = -0.01
    for bad in (not_nan, unnormalised, negative):
        with pytest.raises(ValueError, match=r"paths\[2\]"):
            fit_partial_temperatures(bad, targets, groups)
        with pytest.raises(ValueError, match=r"paths\[2\]"):
            calibrate_paths(bad, groups, fitted)
    with pytest.raises(ValueError, match=r"paths\[0\]"):
        fit_partial_temperatures([paths[0][:, :30]] + paths[1:], targets, groups)


def test_calibration_improves_overconfident_late_posteriors():
    rng = np.random.default_rng(67)
    paths, targets, groups = _calibration_set(rng, n_participants=12, length=36)
    # sharpen every row (a systematically overconfident decoder)
    sharp = [np.asarray([apply_temperature(r, 0.4) for r in p]) for p in paths]
    temperatures = fit_partial_temperatures(sharp, targets, groups)
    assert all(temperatures[f][1] > 1.2 for f in range(5))  # flattening needed
    calibrated = calibrate_paths(sharp, groups, temperatures)
    before = np.mean([-np.log(p[-1, t]) for p, t in zip(sharp, targets)])
    after = np.mean([-np.log(p[-1, t]) for p, t in zip(calibrated, targets)])
    assert after < before


# ---------------------------------------------------------------- throughput measures


def test_itr_and_utility_known_values():
    # Wolpaw 2002: N = 2, P = 0.9 carries 0.531 bits per selection
    assert wolpaw_itr_bits_per_min(0.9, 2, 60.0) == pytest.approx(0.5310, abs=1e-4)
    # perfect accuracy carries log2 N bits per selection
    assert wolpaw_itr_bits_per_min(1.0, 36, 60.0) == pytest.approx(math.log2(36))
    assert wolpaw_itr_bits_per_min(1.0, 36, 10.0) == pytest.approx(6.0 * math.log2(36))
    # chance and below carry nothing
    assert wolpaw_itr_bits_per_min(1.0 / 36, 36, 10.0) == 0.0
    assert wolpaw_itr_bits_per_min(0.01, 36, 10.0) == 0.0
    assert wolpaw_itr_bits_per_min(0.0, 36, 10.0) == 0.0
    assert wolpaw_itr_bits_per_min(0.5, 2, 10.0) == 0.0
    # an independent evaluation of the closed form
    p, n = 0.8, 36
    bits = math.log2(n) + p * math.log2(p) + (1 - p) * math.log2((1 - p) / (n - 1))
    assert wolpaw_itr_bits_per_min(p, n, 12.5) == pytest.approx(bits * 60.0 / 12.5)
    assert wolpaw_itr_bits_per_min(0.9, 36, 10.0) > wolpaw_itr_bits_per_min(0.8, 36, 10.0) > 0.0

    # utility: (2p - 1) log2(n - 1) selections-equivalent bits, zero at p <= 0.5
    assert bci_utility_bits_per_min(0.75, 36, 10.0) == pytest.approx(0.5 * math.log2(35) * 6.0)
    assert bci_utility_bits_per_min(1.0, 36, 60.0) == pytest.approx(math.log2(35))
    assert bci_utility_bits_per_min(0.5, 36, 10.0) == 0.0
    assert bci_utility_bits_per_min(0.4, 36, 10.0) == 0.0
    assert bci_utility_bits_per_min(0.0, 36, 10.0) == 0.0


def test_itr_and_utility_validation():
    for function in (wolpaw_itr_bits_per_min, bci_utility_bits_per_min):
        with pytest.raises(ValueError):
            function(1.2, 36, 10.0)
        with pytest.raises(ValueError):
            function(-0.1, 36, 10.0)
        with pytest.raises(ValueError):
            function(0.9, 1, 10.0)
        with pytest.raises(ValueError):
            function(0.9, 36, 0.0)


# ---------------------------------------------------------------- cap fallback


def _cap_fallback_case():
    """Neural evidence rising on symbol 0 to 0.6; a prior of 0.95 on symbol 1 keeps the fused argmax on 1."""
    path = _path([0.2, 0.35, 0.5, 0.6])
    return path, _prior_on(1, 0.95)


def test_cap_fallback_fused_reproduces_the_commit_exactly():
    # Expected values: replay_selection as it stood before cap_fallback existed, on these inputs.
    path, prior = _cap_fallback_case()
    expected = {
        ("P1", 0.5, None, None): (1, 1, 0, 0.2, 0.939597315436241, 0.004733107946845449, True, True, False),
        ("P2", 0.5, 0.5, None): (4, 1, 0, 0.6, 0.8848968729208244, 0.054036481523871895, False, True, True),
        ("P3", 0.5, None, None): (4, 1, 0, 0.6, 0.8848968729208244, 0.054036481523871895, False, True, True),
        ("P4", 0.5, None, 0.9): (4, 1, 0, 0.6, 0.8848968729208244, 0.054036481523871895, False, True, True),
        ("P0", 0.99, None, None): (4, 0, 0, 0.6, 0.6000000000000004, 1.0, False, False, True),
    }
    for (rule, tau, tau_n, kappa), values in expected.items():
        default = replay_selection(path, prior, rule=rule, tau=tau, tau_n=tau_n, kappa=kappa)
        fused = replay_selection(path, prior, rule=rule, tau=tau, tau_n=tau_n, kappa=kappa, cap_fallback="fused")
        assert default == fused
        assert tuple(fused) == values


def test_cap_fallback_neural_emits_the_neural_argmax_only_at_a_capped_commit():
    path, prior = _cap_fallback_case()
    for rule, extra in (("P2", {"tau_n": 0.5}), ("P3", {}), ("P4", {"kappa": 0.9})):
        fused = replay_selection(path, prior, rule=rule, tau=0.5, **extra)
        neural = replay_selection(path, prior, rule=rule, tau=0.5, cap_fallback="neural", **extra)
        assert fused.capped and neural.capped
        assert fused.emitted == 1 and neural.emitted == 0 == int(path[-1].argmax())
        assert not neural.reversal and not neural.prior_hastened
        # Everything else about the commit is unchanged.
        assert (neural.n_flashes, neural.neural_argmax, neural.neural_top_p, neural.fused_top_p, neural.ncf) == (
            fused.n_flashes, fused.neural_argmax, fused.neural_top_p, fused.fused_top_p, fused.ncf)
    # A commit the rule triggers is untouched by the fallback (here P1 at flash 1, a reversal).
    triggered = replay_selection(path, prior, rule="P1", tau=0.5, cap_fallback="neural")
    assert triggered == replay_selection(path, prior, rule="P1", tau=0.5)
    assert not triggered.capped and triggered.emitted == 1
    # P0 already emits the neural argmax at its cap.
    assert replay_selection(path, prior, rule="P0", tau=0.99, cap_fallback="neural") == replay_selection(
        path, prior, rule="P0", tau=0.99)


def test_cap_fallback_is_validated():
    path, prior = _cap_fallback_case()
    with pytest.raises(ValueError):
        replay_selection(path, prior, rule="P3", tau=0.5, cap_fallback="prior")
