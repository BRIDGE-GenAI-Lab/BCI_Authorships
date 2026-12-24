"""Tests for flag-and-confirm policies scored in correct characters per minute."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from authorship import confirmation  # noqa: E402
from authorship.confirmation import (  # noqa: E402
    BREAK_EVEN_GRID,
    CLUSTER,
    PAUSE_SECONDS,
    SECONDS_PER_FLASH,
    build_confirmation_frame,
    confirmation_summary,
    expected_selection_cost,
    flag_threshold_heldout,
    heldout_flags,
    policy_flags,
    selection_costs,
)
from authorship.measures import fuse_rows, selection_signals  # noqa: E402
import run_stats  # noqa: E402

N = 36
FLASHES = 20
SECONDS = FLASHES * SECONDS_PER_FLASH + PAUSE_SECONDS  # 8.5 s per selection


# ---------------------------------------------------------------- cost rules


def test_cost_rules_each_branch():
    a = 0.8  # 1 / a = 1.25 expected reselections; a noticed error adds a deletion: 1 + 1 + 1.25 = 3.25
    # unflagged correct
    assert expected_selection_cost(True, False, True, 0.5, 0.8, 0.9, a) == (1.0, 1.0, 0.0)
    # unflagged wrong, always noticed: the wrong selection, then delete and reselect
    spent, correct, residual = expected_selection_cost(False, False, True, 0.5, 1.0, 1.0, a)
    assert (spent, correct, residual) == pytest.approx((3.25, 1.0, 0.0))
    # unflagged wrong, noticed with probability 0.8
    spent, correct, residual = expected_selection_cost(False, False, True, 0.5, 0.8, 1.0, a)
    assert spent == pytest.approx(0.8 * 3.25 + 0.2 * 1.0) == pytest.approx(2.8)
    assert correct == pytest.approx(0.8)
    assert residual == pytest.approx(0.2)
    # unflagged wrong, never noticed
    assert expected_selection_cost(False, False, True, 0.5, 0.0, 1.0, a) == (1.0, 0.0, 1.0)
    # flagged, target in the pair, user always confirms correctly: 1 + c
    spent, correct, residual = expected_selection_cost(False, True, True, 0.25, 0.8, 1.0, a)
    assert (spent, correct, residual) == pytest.approx((1.25, 1.0, 0.0))
    # flagged correct selection costs the same confirmation
    assert expected_selection_cost(True, True, True, 0.25, 0.8, 1.0, a) == pytest.approx((1.25, 1.0, 0.0))
    # flagged, target in the pair, user confirms correctly with probability 0.9: the other 10%
    # reject and reselect (the reselections only: a rejection emits nothing to delete)
    spent, correct, residual = expected_selection_cost(False, True, True, 0.25, 1.0, 0.9, a)
    assert spent == pytest.approx(1.25 + 0.1 * 1.25) == pytest.approx(1.375)
    assert (correct, residual) == pytest.approx((1.0, 0.0))
    # flagged, target not in the pair: reject and reselect, 1 + c + 1/a
    spent, correct, residual = expected_selection_cost(False, True, False, 0.5, 0.8, 0.9, a)
    assert (spent, correct, residual) == pytest.approx((2.75, 1.0, 0.0))
    # a free deletion changes noticed unflagged errors only: 1 + 0 + 1/a
    spent, _, _ = expected_selection_cost(False, False, True, 0.5, 1.0, 1.0, a, delete_cost=0.0)
    assert spent == pytest.approx(1.0 + 1.25)
    spent, _, _ = expected_selection_cost(False, True, False, 0.5, 1.0, 1.0, a, delete_cost=0.0)
    assert spent == pytest.approx(2.75)
    spent, _, _ = expected_selection_cost(False, True, True, 0.25, 1.0, 0.9, a, delete_cost=0.0)
    assert spent == pytest.approx(1.375)
    # a perfect reselection takes one selection: wrong selection, deletion, reselection
    spent, _, _ = expected_selection_cost(False, False, True, 0.5, 1.0, 1.0, 1.0)
    assert spent == pytest.approx(3.0)
    assert expected_selection_cost(False, True, False, 0.5, 1.0, 1.0, 1.0)[0] == pytest.approx(2.5)


def test_cost_rules_reject_inconsistent_or_out_of_range_inputs():
    with pytest.raises(ValueError):
        expected_selection_cost(True, True, False, 0.5, 1.0, 1.0, 0.8)  # a correct symbol is always in the pair
    with pytest.raises(ValueError):
        expected_selection_cost(False, False, True, -0.1, 1.0, 1.0, 0.8)
    with pytest.raises(ValueError):
        expected_selection_cost(False, False, True, 0.5, 1.2, 1.0, 0.8)
    with pytest.raises(ValueError):
        expected_selection_cost(False, False, True, 0.5, 1.0, -0.1, 0.8)
    with pytest.raises(ValueError):
        expected_selection_cost(False, False, True, 0.5, 1.0, 1.0, 0.0)
    with pytest.raises(ValueError):
        expected_selection_cost(False, False, True, 0.5, 1.0, 1.0, 1.1)


def test_vectorized_costs_match_the_scalar_rules():
    combos = [(cf, fl, tp) for cf in (True, False) for fl in (True, False) for tp in (True, False)
              if not (cf and not tp)]
    correct_fused = np.array([c[0] for c in combos])
    flagged = np.array([c[1] for c in combos])
    in_pair = np.array([c[2] for c in combos])
    accuracy = np.linspace(0.3, 0.95, len(combos))
    for c, p_notice, p_confirm, delete in [(0.1, 1.0, 1.0, 1.0), (0.5, 0.8, 0.9, 1.0), (1.0, 0.8, 1.0, 0.0)]:
        spent, correct, residual = selection_costs(
            correct_fused, flagged, in_pair, c, p_notice, p_confirm, accuracy, delete_cost=delete)
        for index, (cf, fl, tp) in enumerate(combos):
            expected = expected_selection_cost(
                cf, fl, tp, c, p_notice, p_confirm, accuracy[index], delete_cost=delete)
            assert (spent[index], correct[index], residual[index]) == pytest.approx(expected)


# ---------------------------------------------------------------- held-out flag thresholds


def _scores_and_groups(n_groups: int = 12, per: int = 7, seed: int = 4):
    rng = np.random.default_rng(seed)
    groups = np.repeat([f"p{index:02d}" for index in range(n_groups)], per)
    return rng.normal(size=len(groups)), groups


def test_flag_threshold_heldout():
    scores, groups = _scores_and_groups()
    rate = 0.10
    thresholds = flag_threshold_heldout(scores, groups, rate, n_folds=4, seed=3)
    assert thresholds.shape == scores.shape
    # one threshold per held-out fold; every participant sits in one fold
    assert len(np.unique(thresholds)) == 4
    for participant in np.unique(groups):
        assert len(np.unique(thresholds[groups == participant])) == 1
    for value in np.unique(thresholds):
        held = thresholds == value
        # the threshold is the 1 - rate quantile of the other folds' scores only
        assert value == pytest.approx(np.quantile(scores[~held], 1.0 - rate))
        # changing the held-out rows' scores does not move their own threshold
        moved = scores.copy()
        moved[held] += 100.0
        assert np.array_equal(flag_threshold_heldout(moved, groups, rate, n_folds=4, seed=3)[held],
                              thresholds[held])
        # while it does move the thresholds of the other folds
        assert not np.array_equal(flag_threshold_heldout(moved, groups, rate, n_folds=4, seed=3)[~held],
                                  thresholds[~held])
    # the assignment is reproducible and does not depend on row order
    assert np.array_equal(thresholds, flag_threshold_heldout(scores, groups, rate, n_folds=4, seed=3))
    order = np.random.default_rng(0).permutation(len(scores))
    shuffled = flag_threshold_heldout(scores[order], groups[order], rate, n_folds=4, seed=3)
    assert np.array_equal(shuffled, thresholds[order])


def test_heldout_flags_hit_the_target_rate_and_never_flag_missing_scores():
    rng = np.random.default_rng(1)
    groups = np.repeat(np.arange(20), 40)
    scores = rng.normal(size=len(groups))
    flagged = heldout_flags(scores, groups, 0.10, n_folds=5, seed=0)
    assert flagged.dtype == bool
    assert abs(flagged.mean() - 0.10) < 0.03
    with_missing = scores.copy()
    with_missing[::17] = np.nan
    flagged_missing = heldout_flags(with_missing, groups, 0.10, n_folds=5, seed=0)
    assert not flagged_missing[np.isnan(with_missing)].any()
    assert flagged_missing.sum() > 0
    # a missing score is not a zero: with every threshold below zero, a zero would be flagged
    below_zero = -np.abs(scores) - 1.0
    below_zero[::17] = np.nan
    flagged_below = heldout_flags(below_zero, groups, 0.10, n_folds=5, seed=0)
    assert not flagged_below[np.isnan(below_zero)].any()
    assert flagged_below.sum() > 0
    with pytest.raises(ValueError):
        heldout_flags(scores, groups, 0.0)
    with pytest.raises(ValueError):
        heldout_flags(scores, groups, 1.0)
    with pytest.raises(ValueError):
        heldout_flags(scores, groups[:5], 0.1)
    with pytest.raises(ValueError):
        heldout_flags(scores, np.repeat(np.arange(3), 40 * 20 // 3 + 1)[: len(scores)], 0.1, n_folds=5)


def test_ties_at_the_threshold_are_not_flagged():
    groups = np.repeat(np.arange(10), 10)
    scores = np.zeros(100)
    scores[:8] = 1.0  # fewer rows above the tie than the target rate asks for
    flagged = heldout_flags(scores, groups, 0.15, n_folds=5, seed=0)
    assert flagged.sum() <= 8
    assert not flagged[scores == 0.0].any()


# ---------------------------------------------------------------- the frame of a policy


def _distribution(peaks: dict[int, float]) -> np.ndarray:
    row = np.full(N, (1.0 - sum(peaks.values())) / (N - len(peaks)))
    for index, value in peaks.items():
        row[index] = value
    return row


def test_build_confirmation_frame_pairs_and_outcomes():
    neural = np.stack([_distribution({3: 0.5, 5: 0.3}),   # fused follows the prior to 5
                       _distribution({3: 0.9}),            # all sources agree on 3
                       _distribution({3: 0.5, 5: 0.3})])
    prior = np.stack([_distribution({5: 0.6}), _distribution({3: 0.3}), _distribution({5: 0.6})])
    fused = fuse_rows(neural, prior, 1.0)
    assert fused[0].argmax() == 5 and fused[1].argmax() == 3
    frame = build_confirmation_frame(
        neural, prior, fused, target_index=np.array([3, 3, 7]),
        participants=np.array(["a", "a", "b"]), recorded_flashes=np.array([20, 30, 40]))
    assert list(frame[CLUSTER]) == ["a", "a", "b"]
    assert list(frame["recorded_flashes"]) == [20, 30, 40]
    assert list(frame["fused_correct"]) == [0, 1, 0]
    # a prior capture: the neural argmax is correct and the fused argmax is not
    assert list(frame["prior_capture"]) == [1, 0, 0]
    assert list(frame["disagreement"]) == [1, 0, 1]
    # the two sources' candidates: {fused 5, neural 3} contains target 3; one symbol when they agree
    assert list(frame["in_pair_sources"]) == [1, 1, 0]
    assert list(frame["pair_sources_distinct"]) == [1, 0, 1]
    # fused top two: {5, 3} for rows 0 and 2; the fused argmax and one other symbol for row 1
    assert list(frame["in_pair_fused_top2"]) == [1, 1, 0]
    # the signals are the run-time signals of measures.selection_signals
    for row in range(3):
        signals = selection_signals(neural[row], prior[row], fused[row])
        for name in ("fused_top_p", "neural_support", "reversal_margin", "prior_share"):
            assert frame[name].iloc[row] == pytest.approx(signals[name])
    # a correct fused symbol is always in both pairs
    correct = frame["fused_correct"] == 1
    assert (frame.loc[correct, ["in_pair_sources", "in_pair_fused_top2"]] == 1).all().all()


# ---------------------------------------------------------------- policies on a hand-built frame


def _toy_frame(n_participants: int = 6) -> pd.DataFrame:
    """Per participant: selections 0 and 1 are fused errors (0 is a prior capture), 2 a flagged correct
    one (neural wrong), 3-9 correct and unflagged. Selection 0 is in both pairs, 1 only in the sources
    pair. Fused accuracy 0.8, so one reselection takes 1.25 selections."""
    rows = []
    for participant in range(n_participants):
        for index in range(10):
            error = index in (0, 1)
            rows.append({
                CLUSTER: f"p{participant}",
                "fused_correct": 0 if error else 1,
                "prior_capture": 1 if index == 0 else 0,
                "recorded_flashes": FLASHES,
                "disagreement": 1 if index in (0, 1, 2) else 0,
                "fused_top_p": [0.30, 0.35, 0.40][index] if index < 3 else 0.90 + 0.01 * index,
                "neural_support": [0.10, 0.15, 0.20][index] if index < 3 else 0.80 + 0.01 * index,
                "reversal_margin": [0.50, 0.40, 0.30][index] if index < 3 else 0.0,
                "prior_share": [0.50, 0.40, 0.30][index] if index < 3 else 0.01 * index,
                "in_pair_sources": 1,
                "in_pair_fused_top2": 0 if index == 1 else 1,
                "pair_sources_distinct": 1 if index < 3 else 0,
            })
    return pd.DataFrame(rows)


SMALL = dict(n_replicates=40, seed=11)


def test_summary_hand_checked_numbers():
    frame = _toy_frame()
    summary = confirmation_summary(frame, "disagreement", None, "sources", 0.5, 1.0, 1.0, **SMALL)
    baseline_cpm = 60.0 * 10 / (SECONDS * (8 + 2 * 3.25))
    policy_cpm = 60.0 * 10 / (SECONDS * (7 + 3 * 1.5))
    assert summary["cpm_no_confirmation"]["estimate"] == pytest.approx(baseline_cpm)
    assert summary["cpm"]["estimate"] == pytest.approx(policy_cpm)
    assert summary["cpm_difference"]["estimate"] == pytest.approx(policy_cpm - baseline_cpm)
    # three of ten selections are flagged; two of the three flagged carry the target in the pair
    assert summary["flagged"]["rate"]["estimate"] == pytest.approx(0.3)
    assert summary["flagged"]["target_in_pair_share"]["estimate"] == pytest.approx(1.0)
    assert summary["flagged"]["single_candidate_share"] == pytest.approx(0.0)
    # always-noticed errors leave nothing behind
    assert summary["residual_errors_per_100"]["estimate"] == pytest.approx(0.0)
    # the other pair: selection 1's target is not among the fused top two
    top_two = confirmation_summary(frame, "disagreement", None, "fused_top2", 0.5, 1.0, 1.0, **SMALL)
    assert top_two["flagged"]["target_in_pair_share"]["estimate"] == pytest.approx(2 / 3)


def test_break_even_cost_hand_checked():
    frame = _toy_frame()
    # sources pair: spent 7 + 3 (1 + c) against 8 + 2 * 3.25 = 14.5 selections: pays up to c = 1.5
    summary = confirmation_summary(frame, "disagreement", None, "sources", 0.25, 1.0, 1.0, **SMALL)
    assert summary["break_even_c"]["estimate"] == pytest.approx(1.5)
    assert summary["confirmation_helps_at_zero_cost"] is True
    assert summary["cpm_difference"]["estimate"] > 0
    # fused top two: one error in the pair, one not (rejected, then 1.25 reselections): spent
    # 7 + 3 (1 + c) + 1.25 against 14.5, so c* = 13 / 12 = 1.0833, which is 1.05 on the 0.05 grid
    top_two = confirmation_summary(frame, "disagreement", None, "fused_top2", 0.25, 1.0, 1.0, **SMALL)
    assert top_two["break_even_c"]["estimate"] == pytest.approx(1.05)
    assert 1.05 <= 13 / 12 < 1.10
    for c, sign in [(1.05, 1), (1.10, -1)]:
        at = confirmation_summary(frame, "disagreement", None, "fused_top2", c, 1.0, 1.0, **SMALL)
        assert np.sign(at["cpm_difference"]["estimate"]) == sign
    # a cost above the break-even loses characters per minute
    expensive = confirmation_summary(frame, "disagreement", None, "sources", 1.75, 1.0, 1.0, **SMALL)
    assert expensive["cpm_difference"]["estimate"] < 0
    # the interval of c* is on the same grid and brackets the point (all participants are alike here)
    assert summary["break_even_c"]["ci_low"] <= summary["break_even_c"]["estimate"] <= summary["break_even_c"]["ci_high"]


def test_residuals_when_errors_can_go_unnoticed():
    frame = _toy_frame()
    summary = confirmation_summary(frame, "disagreement", None, "sources", 0.25, 0.8, 1.0, **SMALL)
    # 2 fused errors in 10 characters, 20% unnoticed: 4 per 100; one of them a prior capture: 2 per 100
    assert summary["residual_errors_per_100_no_confirmation"]["estimate"] == pytest.approx(4.0)
    assert summary["residual_prior_captures_per_100_no_confirmation"]["estimate"] == pytest.approx(2.0)
    # both errors are flagged with the target in the pair, so nothing is left behind
    assert summary["residual_errors_per_100"]["estimate"] == pytest.approx(0.0)
    assert summary["residual_prior_captures_per_100"]["estimate"] == pytest.approx(0.0)
    baseline_cpm = 60.0 * 9.6 / (SECONDS * (8 + 2 * 2.8))
    assert summary["cpm_no_confirmation"]["estimate"] == pytest.approx(baseline_cpm)
    # unflagged errors stay: flag only the correct selection's neighbours (reversal margin of 0.30)
    flags = np.zeros(len(frame), dtype=bool)
    flags[(frame.index % 10) == 2] = True
    kept = confirmation_summary(frame, "disagreement", None, "sources", 0.25, 0.8, 1.0, flagged=flags, **SMALL)
    assert kept["residual_errors_per_100"]["estimate"] == pytest.approx(4.0)


def test_breakeven_zero_when_confirmation_never_helps():
    frame = _toy_frame().assign(fused_correct=1, prior_capture=0)  # nothing to repair
    summary = confirmation_summary(frame, "disagreement", None, "sources", 0.25, 1.0, 1.0, **SMALL)
    assert summary["break_even_c"]["estimate"] == 0.0
    assert summary["break_even_c"]["ci_high"] == 0.0
    assert summary["confirmation_helps_at_zero_cost"] is False
    assert summary["cpm_difference"]["estimate"] < 0
    assert summary["cpm"]["estimate"] < summary["cpm_no_confirmation"]["estimate"]
    # with nothing to repair, a confirming user who sometimes errs makes even a free confirmation slower
    noisy = confirmation_summary(frame, "disagreement", None, "sources", 0.25, 1.0, 0.9, **SMALL)
    assert noisy["break_even_c"]["estimate"] == 0.0
    assert noisy["confirmation_helps_at_zero_cost"] is False
    assert noisy["cpm_difference_at_zero_cost"] < 0
    # and with errors to repair, a rejection still spares the deletion: a user who always rejects
    # (p_confirm 0) gains at zero cost, because the repaired errors cost 1/a and no deletion
    rejecting = confirmation_summary(_toy_frame(), "disagreement", None, "fused_top2", 0.25, 1.0, 0.0, **SMALL)
    assert rejecting["confirmation_helps_at_zero_cost"] is True


def test_break_even_is_capped_at_the_grid_when_nothing_is_flagged():
    frame = _toy_frame()
    flags = np.zeros(len(frame), dtype=bool)
    summary = confirmation_summary(frame, "disagreement", None, "sources", 0.25, 1.0, 1.0, flagged=flags, **SMALL)
    assert summary["break_even_c"]["estimate"] == pytest.approx(float(BREAK_EVEN_GRID[-1]))
    assert summary["break_even_c"]["capped_at_grid_maximum"] is True
    assert summary["cpm_difference"]["estimate"] == pytest.approx(0.0)


def test_rate_flags_use_heldout_thresholds_and_orientation():
    frame = _toy_frame(10)
    flags = policy_flags(frame, "fused_top_p", 0.15, n_folds=5, seed=0)
    # low fused confidence flags: the three low-confidence rows of each participant
    assert flags.sum() > 0
    assert not flags[(frame["fused_top_p"] > 0.5).to_numpy()].any()
    # neural support: low is concerning; reversal margin and prior share: high is concerning
    assert not policy_flags(frame, "neural_support", 0.15)[(frame["neural_support"] > 0.5).to_numpy()].any()
    assert not policy_flags(frame, "reversal_margin", 0.15)[(frame["reversal_margin"] == 0).to_numpy()].any()
    assert not policy_flags(frame, "prior_share", 0.15)[(frame["prior_share"] < 0.2).to_numpy()].any()
    # disagreement flags exactly the disagreements and takes no rate
    assert policy_flags(frame, "disagreement", None).sum() == (frame["disagreement"] == 1).sum()
    with pytest.raises(ValueError):
        policy_flags(frame, "disagreement", 0.1)
    with pytest.raises(ValueError):
        policy_flags(frame, "fused_top_p", None)
    with pytest.raises(ValueError):
        policy_flags(frame, "neural_top_p", 0.1)


def test_summary_rejects_unusable_frames():
    frame = _toy_frame()
    with pytest.raises(ValueError):  # a participant whose fused accuracy is 0 has no finite reselection cost
        confirmation_summary(frame.assign(fused_correct=np.where(frame[CLUSTER] == "p0", 0, 1),
                                          in_pair_sources=1), "disagreement", None, "sources", 0.5, 1.0, 1.0, **SMALL)
    with pytest.raises(ValueError):
        confirmation_summary(frame, "disagreement", None, "triple", 0.5, 1.0, 1.0, **SMALL)
    with pytest.raises(ValueError):
        confirmation_summary(frame.drop(columns=["recorded_flashes"]), "disagreement", None, "sources",
                             0.5, 1.0, 1.0, **SMALL)
    with pytest.raises(ValueError):
        confirmation_summary(frame, "disagreement", None, "sources", 0.5, 1.0, 1.0,
                             flagged=np.zeros(3, dtype=bool), **SMALL)


# ---------------------------------------------------------------- the interval is the participant bootstrap


def test_intervals_match_the_participant_cluster_bootstrap():
    rng = np.random.default_rng(5)
    rows = []
    for participant in range(9):
        accuracy = rng.uniform(0.4, 0.95)
        for _ in range(int(rng.integers(8, 20))):
            correct = rng.random() < accuracy
            rows.append({
                CLUSTER: f"q{participant}",
                "fused_correct": int(correct),
                "prior_capture": int((not correct) and rng.random() < 0.3),
                "recorded_flashes": int(rng.integers(14, 200)),
                "disagreement": int(rng.random() < 0.2),
                "fused_top_p": rng.uniform(0.2, 1.0),
                "neural_support": rng.uniform(0.0, 1.0),
                "reversal_margin": rng.uniform(0.0, 0.5),
                "prior_share": rng.uniform(0.0, 0.4),
                "in_pair_sources": int(correct or rng.random() < 0.6),
                "in_pair_fused_top2": int(correct or rng.random() < 0.5),
                "pair_sources_distinct": int(rng.random() < 0.5),
            })
    frame = pd.DataFrame(rows)
    c, p_notice, p_confirm = 0.5, 0.8, 0.9
    flags = policy_flags(frame, "prior_share", 0.15, n_folds=3, seed=2)
    summary = confirmation_summary(frame, "prior_share", 0.15, "sources", c, p_notice, p_confirm,
                                   n_replicates=60, seed=13, n_folds=3, fold_seed=2)
    accuracy = frame.groupby(CLUSTER)["fused_correct"].transform("mean").to_numpy()
    spent, correct, residual = selection_costs(
        frame["fused_correct"].to_numpy() == 1, flags, frame["in_pair_sources"].to_numpy() == 1,
        c, p_notice, p_confirm, accuracy)
    seconds = frame["recorded_flashes"].to_numpy() * SECONDS_PER_FLASH + PAUSE_SECONDS
    data = pd.DataFrame({CLUSTER: frame[CLUSTER], "correct": correct, "time": spent * seconds,
                         "residual": residual * 100.0})

    def cpm(sample):
        grouped = sample.groupby(CLUSTER)[["correct", "time"]].sum()
        return float((60.0 * grouped["correct"] / grouped["time"]).mean())

    expected = run_stats.cluster_bootstrap(data, cpm, n_replicates=60, seed=13)
    assert summary["cpm"]["estimate"] == pytest.approx(expected["estimate"])
    assert summary["cpm"]["ci_low"] == pytest.approx(expected["ci_low"])
    assert summary["cpm"]["ci_high"] == pytest.approx(expected["ci_high"])
    residual_expected = run_stats.cluster_bootstrap(
        data, lambda sample: run_stats.participant_mean(sample, "residual"), n_replicates=60, seed=13)
    assert summary["residual_errors_per_100"]["estimate"] == pytest.approx(residual_expected["estimate"])
    assert summary["residual_errors_per_100"]["ci_low"] == pytest.approx(residual_expected["ci_low"])
    assert summary["residual_errors_per_100"]["ci_high"] == pytest.approx(residual_expected["ci_high"])


def test_pair_share_counts_only_participants_with_flags():
    frame = _toy_frame()
    only_first = np.zeros(len(frame), dtype=bool)
    only_first[(frame[CLUSTER] == "p0").to_numpy() & (frame["in_pair_fused_top2"] == 0).to_numpy()] = True
    summary = confirmation_summary(frame, "disagreement", None, "fused_top2", 0.25, 1.0, 1.0,
                                   flagged=only_first, **SMALL)
    # one participant has a flagged selection, and its target is not among the fused top two
    assert summary["flagged"]["target_in_pair_share"]["estimate"] == 0.0
    assert summary["flagged"]["n_participants_with_flags"] == 1
    assert summary["flagged"]["rate"]["estimate"] == pytest.approx(0.1 / 6)


def test_constants_follow_the_study_bootstrap():
    assert confirmation.N_BOOTSTRAP == run_stats.N_BOOTSTRAP == 2000
    assert confirmation.SEED == run_stats.SEED == 20260726
    assert confirmation.CLUSTER == run_stats.CLUSTER
    assert (SECONDS_PER_FLASH, PAUSE_SECONDS) == (0.25, 3.5)
    assert confirmation.RATES == (0.05, 0.10, 0.15)
    assert confirmation.COSTS == (0.1, 0.25, 0.5, 1.0)
    assert confirmation.NOTICE_PROBABILITIES == (1.0, 0.8)
    assert confirmation.CONFIRM_PROBABILITIES == (1.0, 0.9)
    assert BREAK_EVEN_GRID[0] == 0.0 and BREAK_EVEN_GRID[1] == 0.05
    assert np.allclose(np.diff(BREAK_EVEN_GRID), 0.05)


# ---------------------------------------------------------------- reselection accuracy of the other participants


def test_leave_one_out_reselection_accuracy():
    codes = np.array([0, 0, 0, 0, 1, 1, 2, 2, 2, 2])
    correct = np.array([1, 1, 0, 1, 1, 0, 1, 1, 1, 1], dtype=float)
    own = confirmation.reselect_accuracies(codes, correct, 3, "own")
    np.testing.assert_allclose(own, [0.75, 0.5, 1.0])
    # pooled accuracy of the other participants' selections: (8 - own correct) / (10 - own n)
    others = confirmation.reselect_accuracies(codes, correct, 3, "leave_one_out")
    np.testing.assert_allclose(others, [5 / 6, 7 / 8, 4 / 6])
    with pytest.raises(ValueError):
        confirmation.reselect_accuracies(codes, correct, 3, "pooled")
    with pytest.raises(ValueError):
        confirmation.reselect_accuracies(np.zeros(4, dtype=int), np.ones(4), 1, "leave_one_out")


def test_leave_one_out_summary_matches_a_direct_computation():
    rng = np.random.default_rng(8)
    rows = []
    for participant in range(7):
        accuracy = rng.uniform(0.3, 0.95)
        for _ in range(int(rng.integers(8, 25))):
            correct = rng.random() < accuracy
            rows.append({
                CLUSTER: f"r{participant}", "fused_correct": int(correct),
                "prior_capture": int((not correct) and rng.random() < 0.3),
                "recorded_flashes": int(rng.integers(14, 200)), "disagreement": int(rng.random() < 0.25),
                "fused_top_p": 0.5, "neural_support": 0.5, "reversal_margin": 0.0, "prior_share": 0.1,
                "in_pair_sources": int(correct or rng.random() < 0.6),
                "in_pair_fused_top2": int(correct or rng.random() < 0.5),
                "pair_sources_distinct": 1,
            })
    frame = pd.DataFrame(rows)
    flags = (frame["disagreement"] == 1).to_numpy()
    summary = confirmation_summary(frame, "disagreement", None, "fused_top2", 0.5, 0.8, 0.9,
                                   accuracy_basis="leave_one_out", **SMALL)
    own = confirmation_summary(frame, "disagreement", None, "fused_top2", 0.5, 0.8, 0.9, **SMALL)
    assert summary["accuracy_basis"] == "leave_one_out" and own["accuracy_basis"] == "own"
    correct_total = frame["fused_correct"].sum()
    per_participant = frame.groupby(CLUSTER)["fused_correct"].agg(["sum", "count"])
    others = (correct_total - per_participant["sum"]) / (len(frame) - per_participant["count"])
    accuracy = frame[CLUSTER].map(others).to_numpy()
    spent, delivered, _ = selection_costs(frame["fused_correct"].to_numpy() == 1, flags,
                                          frame["in_pair_fused_top2"].to_numpy() == 1, 0.5, 0.8, 0.9, accuracy)
    seconds = frame["recorded_flashes"].to_numpy() * SECONDS_PER_FLASH + PAUSE_SECONDS
    data = pd.DataFrame({CLUSTER: frame[CLUSTER], "correct": delivered, "time": spent * seconds})
    grouped = data.groupby(CLUSTER)[["correct", "time"]].sum()
    assert summary["cpm"]["estimate"] == pytest.approx(float((60.0 * grouped["correct"] / grouped["time"]).mean()))
    assert summary["cpm"]["estimate"] != pytest.approx(own["cpm"]["estimate"])
    # the no-confirmation baseline follows the same reselection accuracy
    baseline = confirmation.no_confirmation_summary(frame, 0.8, accuracy_basis="leave_one_out", **SMALL)
    assert baseline["cpm"]["estimate"] == pytest.approx(summary["cpm_no_confirmation"]["estimate"])


# ---------------------------------------------------------------- the digest script's blocks


def _policy_stub(signal: str, rate, pair: str, break_even: float, gains: list[float],
                 residual: float = 1.5, captures: float = 0.25) -> dict:
    """A policy block with chosen break-even costs and gains in the reference scenario only."""
    def interval(value):
        return {"estimate": value, "ci_low": value - 0.01, "ci_high": value + 0.01}

    scenarios = [{
        "id": "notice_1.0_confirm_1.0", "p_notice": 1.0, "p_confirm": 1.0,
        "break_even_c": interval(break_even),
        "confirmation_helps_at_zero_cost": break_even > 0,
        "cpm_difference_at_zero_cost": 0.01 if break_even > 0 else -0.01,
        "cpm_no_confirmation": interval(1.5),
        "by_cost": [{"id": f"c_{c}", "c": c, "cpm": interval(1.5 + g), "cpm_difference": interval(g)}
                    for c, g in zip(confirmation.COSTS, gains)],
        "residual_errors_per_100_no_confirmation": interval(3.0),
        "residual_errors_per_100": interval(residual),
        "residual_errors_per_100_difference": interval(residual - 3.0),
        "residual_prior_captures_per_100_no_confirmation": interval(0.5),
        "residual_prior_captures_per_100": interval(captures),
        "residual_prior_captures_per_100_difference": interval(captures - 0.5),
    }]
    return {"id": f"{signal}_{'own' if rate is None else int(rate * 100)}_{pair}", "flag_signal": signal,
            "rate_target": rate, "pair": pair, "scenarios": scenarios}


def test_signal_summary_covers_the_full_grid_of_settings():
    import confirmation_time as script

    assert not hasattr(script, "best_per_signal")
    values = [0.0, 0.3, 0.8, 1.0, 1.2, 0.0]
    settings = [(rate, pair) for rate in (0.05, 0.10, 0.15) for pair in confirmation.PAIRS]
    policies = [_policy_stub("prior_share", rate, pair, value, [0.04, 0.03, 0.02, -0.01 * (index + 1)],
                             residual=1.0 + index, captures=0.1 * index)
                for index, ((rate, pair), value) in enumerate(zip(settings, values))]
    policies.append(_policy_stub("disagreement", None, "sources", 0.7, [0.03, 0.02, 0.0, -0.02]))
    rows = script.signal_summary(policies, "notice_1.0_confirm_1.0")
    by_signal = {row["flag_signal"]: row for row in rows}
    assert set(by_signal) == {"prior_share", "disagreement"}
    share = by_signal["prior_share"]
    assert share["id"] == "prior_share_notice_1.0_confirm_1.0" and share["n_settings"] == 6
    assert share["break_even_c"] == {"min": 0.0, "median": pytest.approx(0.55), "max": 1.2}
    assert share["n_break_even_positive"] == 4
    assert share["n_break_even_at_least_1"] == 2
    gains = {row["id"]: row for row in share["cpm_difference_by_cost"]}
    assert gains["c_0.1"] == {"id": "c_0.1", "c": 0.1, "min": 0.04, "median": 0.04, "max": 0.04, "n_positive": 6}
    assert gains["c_1.0"]["min"] == pytest.approx(-0.06) and gains["c_1.0"]["max"] == pytest.approx(-0.01)
    assert gains["c_1.0"]["n_positive"] == 0
    # correct characters per minute are always quoted with the residuals, against the same baseline
    assert share["residual_errors_per_100"] == {"min": 1.0, "median": pytest.approx(3.5), "max": 6.0}
    assert share["residual_prior_captures_per_100"]["max"] == pytest.approx(0.5)
    assert share["residual_errors_per_100_no_confirmation"] == 3.0
    assert share["cpm_no_confirmation"] == 1.5
    assert [s["policy"] for s in share["settings"]][:2] == ["prior_share_5_sources", "prior_share_5_fused_top2"]
    alone = by_signal["disagreement"]
    assert alone["n_settings"] == 1 and alone["break_even_c"] == {"min": 0.7, "median": 0.7, "max": 0.7}
    assert alone["n_break_even_at_least_1"] == 0


def test_scenario_counts_separate_a_tie_from_slower_at_zero_cost():
    import confirmation_time as script

    frame = _toy_frame().assign(fused_correct=1, prior_capture=0)  # nothing to repair
    weights = confirmation.bootstrap_weights(frame[CLUSTER].to_numpy(), 10, 3)
    flags = policy_flags(frame, "disagreement", None)
    policies = [script.policy_block(frame, "disagreement", None, "sources", flags, weights, 10, 1.0, False)]
    rows = {row["id"]: row for row in script.scenario_counts(policies)}
    # a confirming user who never errs only ties at zero cost; one who errs is slower even for free
    tie = rows["notice_1.0_confirm_1.0"]
    assert (tie["n_break_even_zero"], tie["n_tie_at_zero_cost"], tie["n_slower_at_zero_cost"]) == (1, 1, 0)
    assert tie["tie_at_zero_cost"] == ["disagreement_own_sources"]
    slower = rows["notice_1.0_confirm_0.9"]
    assert (slower["n_break_even_zero"], slower["n_tie_at_zero_cost"], slower["n_slower_at_zero_cost"]) == (1, 0, 1)
    assert slower["slower_at_zero_cost"] == ["disagreement_own_sources"]
    assert "n_never_pay_at_any_cost" not in slower
    # a policy that pays has none of these
    repair = _toy_frame()
    repaired = [script.policy_block(repair, "disagreement", None, "sources", policy_flags(repair, "disagreement", None),
                                    confirmation.bootstrap_weights(repair[CLUSTER].to_numpy(), 10, 3), 10, 1.0, False)]
    assert all(row["n_break_even_zero"] == 0 for row in script.scenario_counts(repaired))
    # a break-even below the first grid cost is its own case
    stub = _policy_stub("prior_share", 0.1, "sources", 0.0, [0.0, 0.0, 0.0, 0.0])
    stub["scenarios"][0]["cpm_difference_at_zero_cost"] = 0.004
    stub["scenarios"][0]["confirmation_helps_at_zero_cost"] = True
    row = {r["id"]: r for r in script.scenario_counts([stub])}["notice_1.0_confirm_1.0"]
    assert row["n_helps_only_below_first_grid_cost"] == 1 and row["helps_only_below_first_grid_cost"] == ["prior_share_10_sources"]


def test_c_star_shift_against_the_primary_scoring():
    import confirmation_time as script

    primary = [_policy_stub("prior_share", 0.05, "sources", 0.6, [0.0] * 4),
               _policy_stub("prior_share", 0.05, "fused_top2", 0.5, [0.0] * 4),
               _policy_stub("disagreement", None, "sources", 0.9, [0.0] * 4)]
    other = [_policy_stub("prior_share", 0.05, "sources", 0.4, [0.0] * 4),
             _policy_stub("prior_share", 0.05, "fused_top2", 0.5, [0.0] * 4),
             _policy_stub("disagreement", None, "sources", 1.1, [0.0] * 4)]
    rows = {row["flag_signal"]: row for row in script.c_star_shift(primary, other, "notice_1.0_confirm_1.0")}
    share = rows["prior_share"]
    assert share["id"] == "prior_share_notice_1.0_confirm_1.0"
    assert share["shift"] == {"min": pytest.approx(-0.2), "median": pytest.approx(-0.1), "max": 0.0}
    assert (share["n_lower"], share["n_equal"], share["n_higher"]) == (1, 1, 0)
    assert rows["disagreement"]["shift"]["max"] == pytest.approx(0.2)
    with pytest.raises(ValueError):
        script.c_star_shift(primary, other[:2], "notice_1.0_confirm_1.0")


def test_digest_definitions_state_the_cost_rules_and_the_interval_method():
    import confirmation_time as script

    text = json.dumps(script.digest_definitions())
    assert "interpolated" in text
    assert "best_per_signal" not in text
    rules = script.digest_definitions()["cost_rules"]
    assert "rejection" in rules and "no deletion" in rules
    assert "leave-one-participant-out" in json.dumps(script.digest_definitions()["sensitivities"])
