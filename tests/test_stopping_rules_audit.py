"""Tests for what each stopping rule emits (scripts/stopping_rules_audit.py, authorship/sequential.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import stopping_rules_audit as sra  # noqa: E402
from authorship.sequential import N_SYMBOLS, replay_selection  # noqa: E402

PATH, PRIOR = sra.scenarios()["mismatch"]


def _commit(rule, fallback="fused", **extra):
    parameters = {**sra.RULE_PARAMETERS[rule], **extra}
    return replay_selection(PATH, PRIOR, rule=rule, tau=0.9, cap_fallback=fallback, **parameters)


@pytest.mark.parametrize("rule", ["P1", "P2", "P4", "P5", "P6"])
def test_an_early_commit_emits_the_fused_symbol_even_when_the_neural_winner_differs(rule):
    commit = _commit(rule)
    assert not commit.capped and commit.n_flashes == 1
    assert commit.neural_argmax == 0 and commit.emitted == 1 and commit.reversal


def test_neural_fallback_does_not_change_an_early_commit():
    assert _commit("P2", "neural").emitted == 1 and not _commit("P2", "neural").capped


def test_the_agreement_accelerator_waits_and_the_neural_fallback_returns_the_neural_symbol_at_the_cap():
    fused, neural = _commit("P3", "fused"), _commit("P3", "neural")
    assert fused.capped and neural.capped and fused.n_flashes == neural.n_flashes == 2
    assert fused.emitted == 1 and neural.emitted == 0 and not neural.reversal and not neural.prior_hastened


def test_a_rule_that_fails_its_extra_condition_is_capped_and_emits_by_the_fallback():
    stalled = _commit("P2", "neural", tau_n=0.45)       # the neural probability of the fused symbol is only 0.40
    assert stalled.capped and stalled.emitted == 0
    stalled = _commit("P4", "fused", kappa=1.1)
    assert stalled.capped and stalled.emitted == 1


def test_the_agreement_accelerator_with_neural_fallback_never_emits_a_symbol_the_neural_posterior_does_not_lead():
    rng = np.random.default_rng(7)
    for _ in range(300):
        n_flash = int(rng.integers(1, 8))
        path = rng.dirichlet(np.full(N_SYMBOLS, 0.2), size=n_flash)
        prior = rng.dirichlet(np.full(N_SYMBOLS, 0.2))
        commit = replay_selection(path, prior, rule="P3", tau=0.6, cap_fallback="neural")
        assert commit.emitted == commit.neural_argmax and not commit.reversal


def test_other_rules_can_reverse_the_neural_winner_before_the_cap():
    rng = np.random.default_rng(11)
    found = {rule: False for rule in ("P2", "P4", "P5", "P6")}
    for _ in range(400):
        path = rng.dirichlet(np.full(N_SYMBOLS, 0.15), size=int(rng.integers(1, 6)))
        prior = rng.dirichlet(np.full(N_SYMBOLS, 0.15))
        for rule in found:
            commit = replay_selection(path, prior, rule=rule, tau=0.7, cap_fallback="neural",
                                      **{"P2": {"tau_n": 0.05}, "P4": {"kappa": 0.0}, "P5": {"tau_c": 0.0},
                                         "P6": {"delta": 1e9}}[rule])
            found[rule] |= bool(commit.reversal and not commit.capped)
    assert all(found.values())


def test_exact_threshold_tie_commits_and_a_late_crossing_commits_late():
    path, prior = sra.scenarios()["tie"]
    tie = replay_selection(path, prior, rule="P0", tau=0.5)
    assert tie.n_flashes == 2 and not tie.capped
    path, prior = sra.scenarios()["late"]
    late = replay_selection(path, prior, rule="P0", tau=0.9)
    assert late.n_flashes == 2 and not late.capped


def test_no_crossing_commits_at_the_last_flash_and_is_not_marked_as_hastened():
    path, prior = sra.scenarios()["none"]
    commit = replay_selection(path, prior, rule="P1", tau=0.9)
    assert commit.capped and commit.n_flashes == 3 and not commit.prior_hastened


def test_truth_table_has_every_rule_and_scenario():
    rows = sra.truth_table()
    assert {r["rule"] for r in rows} == set(sra.RULE_PARAMETERS)
    assert {r["scenario"] for r in rows} == set(sra.scenarios())
    assert all(r["emission_differs_from_neural"] is False for r in rows if r["rule"] == "P0")
