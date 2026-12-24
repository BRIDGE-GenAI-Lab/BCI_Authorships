"""Closed-loop replay of warning policies on banked attempts (authorship/closed_loop.py)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "tests"))

from authorship import closed_loop as cl  # noqa: E402
from authorship import early_warning as ew  # noqa: E402
from authorship.replay import PriorCache, SelectionBank  # noqa: E402
from authorship.sequential import PartialTemperatures  # noqa: E402
from test_early_warning import THRESHOLDS, _prior, _records  # noqa: E402


# ---------------------------------------------------------------- the bank is the replay's attempts
def _bank_inputs():
    rng = np.random.default_rng(11)
    participants = ["S:A", "S:B", "S:C"]
    records = _records(participants, rng)
    messages = [("S:A", "m0", "HELLO THERE"), ("S:A", "m1", "NO"), ("S:B", "m0", "ITS RAIN"), ("S:C", "m0", "OK SO")]
    prefixes = {text[:i] for _, _, text in messages for i in range(len(text))}
    prior_rng = np.random.default_rng(12)
    lookup = {c: _prior(prior_rng, int(prior_rng.integers(36)), 0.5) for c in sorted(prefixes)}
    partial = PartialTemperatures([{0: 1.4, 1: 1.2, 2: 1.1}, {0: 1.3, 1: 1.25, 2: 1.0}],
                                  {"S:A": 0, "S:B": 1, "S:C": 0}, 18)
    prior_t = {"S:A": 1.5, "S:B": 2.0, "S:C": 0.8}
    thresholds = {p: THRESHOLDS for p in participants}

    def banks():
        return {p: SelectionBank(records, p, np.random.default_rng(0)) for p in participants}

    return messages, banks, PriorCache(None, lookup), thresholds, partial, prior_t


def test_a_policys_path_through_the_bank_is_its_own_closed_loop_replay():
    messages, banks, cache, thresholds, partial, prior_t = _bank_inputs()
    kwargs = dict(passes=(0, 1), max_attempts=4)
    bank = cl.banked_attempts(messages, banks(), cache, thresholds, partial, prior_t, **kwargs)
    table, references = ew.conversational_attempts(messages, banks(), cache, thresholds, partial, prior_t, **kwargs)
    key = cl.CHARACTER + ["attempt"]
    # P1: the bank's rows up to each character's first P1 success are the replay's attempts, row for row
    correct, flashes, _ = cl.policy_rows(bank, "P1")
    rows = bank[cl._path_rows(bank, correct)].reset_index(drop=True)
    ours = table.sort_values(key, kind="mergesort").reset_index(drop=True)
    assert rows[key].equals(ours[key])
    assert (rows["p1_flashes"].to_numpy() == ours["p1_flashes"].to_numpy()).all()
    assert (rows["p1_correct"].to_numpy() == ours["p1_correct"].to_numpy()).all()
    # P3v: its closed-loop attempts, which the bank also holds
    correct, flashes, _ = cl.policy_rows(bank, "P3v")
    rows = bank[cl._path_rows(bank, correct)].reset_index(drop=True)
    stored = references["P3v"].sort_values(key, kind="mergesort").reset_index(drop=True)
    assert rows[key].equals(stored[key])
    assert (rows["p3v_flashes"].to_numpy() == stored["n_flashes"].to_numpy()).all()
    assert (rows["p3v_correct"].to_numpy() == stored["correct"].to_numpy()).all()
    # a character with a retry exists, and the bank is no longer than the cap
    assert (bank["attempt"] > 1).any() and bank["attempt"].max() <= 4


def test_every_bank_character_ends_when_all_three_commits_were_right_or_at_the_cap():
    messages, banks, cache, thresholds, partial, prior_t = _bank_inputs()
    bank = cl.banked_attempts(messages, banks(), cache, thresholds, partial, prior_t, passes=(0,), max_attempts=4)
    last = bank.groupby(cl.CHARACTER, sort=False).tail(1)
    both = last["p1_correct"] & last["handoff_correct"] & last["p3v_correct"]
    assert (both | (last["attempt"] == 4)).all()
    earlier = bank.drop(last.index)
    assert not (earlier["p1_correct"] & earlier["handoff_correct"] & earlier["p3v_correct"]).any()


# ---------------------------------------------------------------- outcomes of a policy
def _tiny_bank():
    rows = []
    for position, flags in enumerate([(0, 0, 1), (1,), (0, 0)]):
        for attempt, ok in enumerate(flags, start=1):
            rows.append({"pass_index": 0, "participant": "S:A", "message_id": "m", "position": position,
                         "attempt": attempt, "p1_correct": bool(ok), "handoff_correct": bool(ok),
                         "p3v_correct": bool(ok), "p1_flashes": 10.0 + attempt, "handoff_flashes": 20.0 + attempt,
                         "p3v_flashes": 12.0})
    return pd.DataFrame(rows)


def test_character_outcomes_count_attempts_flashes_backspaces_and_cap_failures():
    bank = _tiny_bank()
    correct, flashes, _ = cl.policy_rows(bank, "P1")
    out = cl.character_outcomes(bank, correct, flashes)
    assert out["attempts"].tolist() == [3, 1, 2] and out["delivered_correct"].tolist() == [1, 1, 0]
    assert out["flashes"].tolist() == [11 + 12 + 13, 11, 11 + 12]
    # character 0: three selections and two backspaces after the two wrong attempts; character 2 is a cap failure,
    # corrected after its first wrong attempt only
    selection = lambda f: 3.5 + 0.25 * f  # noqa: E731
    assert out["seconds"].iloc[0] == pytest.approx(selection(11) + selection(12) + selection(13) + selection(11) + selection(12))
    assert out["seconds"].iloc[1] == pytest.approx(selection(11))
    assert out["seconds"].iloc[2] == pytest.approx(selection(11) + selection(12) + selection(11))


def test_participant_summary_rates():
    bank = _tiny_bank()
    out = cl.participant_summary(cl.character_outcomes(bank, *cl.policy_rows(bank, "P1")[:2]))
    row = out.loc["S:A"]
    assert row["delivered_accuracy"] == pytest.approx(2 / 3)
    assert row["accuracy_per_attempt"] == pytest.approx(2 / 6) and row["attempts_per_character"] == pytest.approx(2.0)
    assert row["exact_message_rate"] == 0.0


def test_a_warning_policy_with_no_threshold_is_language_prior_stopping_and_with_every_attempt_warned_is_the_hand_off():
    rng = np.random.default_rng(1)
    bank = _tiny_bank().assign(handoff_correct=lambda d: rng.integers(0, 2, len(d)).astype(bool))
    score = rng.uniform(-1, 1, len(bank))
    never = cl.policy_rows(bank, "warning", score, float("inf"))
    p1 = cl.policy_rows(bank, "P1")
    assert (never[0] == p1[0]).all() and (never[1] == p1[1]).all() and not never[2].any()
    always = cl.policy_rows(bank, "warning", score, -1.0)
    handoff = cl.policy_rows(bank, "P0")
    assert (always[0] == handoff[0]).all() and (always[1] == handoff[1]).all() and always[2].all()


# ---------------------------------------------------------------- a synthetic cohort for the fold machinery
def _synthetic(seed=0, n_participants=12):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_participants):
        participant = f"S:P{i:02d}"
        for message in range(3):
            for position in range(6):
                for attempt in range(1, 6):
                    p1, ho, p3 = (bool(rng.random() < q) for q in (0.75, 0.8, 0.8))
                    row = {"pass_index": 0, "participant": participant, "message_id": f"m{message}",
                           "position": position, "attempt": attempt, "p1_correct": p1, "handoff_correct": ho,
                           "p3v_correct": p3, "p1_flashes": float(rng.integers(8, 20)),
                           "handoff_flashes": float(rng.integers(12, 30)), "p3v_flashes": float(rng.integers(10, 25)),
                           "label": ew.label_of(p1, ho)}
                    for name in set(cl.LOCAL_COLUMNS["ncf"]):
                        row[name] = float(rng.normal())
                    # a feature that carries the label: harm attempts have a high value
                    row["fused_margin"] = float(rng.normal() + 2.0 * (row["label"] == ew.HARM))
                    rows.append(row)
                    if (p1 and ho and p3) or attempt == 5:
                        break
    return pd.DataFrame(rows)


def _folds(bank, n_folds=4):
    people = sorted(bank["participant"].unique())
    folds = {p: i % n_folds for i, p in enumerate(people)}
    return folds


def _inner(folds, k):
    train = [p for p in sorted(folds) if folds[p] != k]
    return {p: i % 5 for i, p in enumerate(train)}


def test_replay_fold_returns_the_held_out_participants_under_every_policy():
    bank = _synthetic()
    folds = _folds(bank)
    result = cl.replay_fold(bank, folds, 0, _inner(folds, 0))
    held = sorted(p for p in folds if folds[p] == 0)
    assert set(result["summaries"]) == {"P1", "P3v", "P0", "warning_baseline", "warning_ncf"}
    for summary in result["summaries"].values():
        assert sorted(summary.index) == held
    chosen = result["record"]["arms"]["baseline"]
    assert chosen["theta"] in cl.CANDIDATES and len(chosen["candidates"]) == len(cl.CANDIDATES)


def test_a_fold_never_sees_its_held_out_participants_labels():
    """Redraw every outcome of the held-out participants: models, thresholds and training candidates are unchanged."""
    bank = _synthetic(seed=3)
    folds = _folds(bank)
    inner = _inner(folds, 0)
    before = cl.replay_fold(bank, folds, 0, inner)["record"]
    held = bank["participant"].map(folds) == 0
    redrawn = bank.copy()
    rng = np.random.default_rng(99)
    for column in ("p1_correct", "handoff_correct", "p3v_correct"):
        redrawn.loc[held, column] = rng.random(int(held.sum())) < 0.5
    redrawn["label"] = [ew.label_of(a, b) for a, b in zip(redrawn["p1_correct"], redrawn["handoff_correct"])]
    after = cl.replay_fold(redrawn, folds, 0, inner)["record"]
    for arm in ("baseline", "ncf"):
        assert after["arms"][arm] == before["arms"][arm], arm


def test_positive_control_redrawing_the_training_participants_labels_moves_the_choice():
    bank = _synthetic(seed=3)
    folds = _folds(bank)
    inner = _inner(folds, 0)
    before = cl.replay_fold(bank, folds, 0, inner)["record"]["arms"]["baseline"]
    train = bank["participant"].map(folds) != 0
    redrawn = bank.copy()
    redrawn.loc[train, "label"] = np.random.default_rng(5).integers(0, 3, int(train.sum()))
    after = cl.replay_fold(redrawn, folds, 0, inner)["record"]["arms"]["baseline"]
    assert after["candidates"] != before["candidates"] or after["C"] != before["C"]


def test_the_threshold_search_keeps_to_the_flash_budget_and_reports_an_infeasible_one():
    bank = _synthetic(seed=2)
    score = np.random.default_rng(0).uniform(-0.3, 0.7, len(bank))
    people = sorted(bank["participant"].unique())
    tight = cl.choose_threshold(bank, score, people, budget_flashes=0.0)
    assert tight["feasible"] is False and tight["theta"] == float("inf") or tight["feasible"] is False
    loose = cl.choose_threshold(bank, score, people, budget_flashes=1e9)
    assert loose["feasible"] is True
    best = max(row["accuracy_per_attempt"] for row in loose["candidates"])
    assert loose["training_accuracy_per_attempt"] == pytest.approx(best)
    within = cl.choose_threshold(bank, score, people, budget_flashes=20.0)
    if within["feasible"]:
        assert within["training_flashes_per_attempt"] <= 20.0 + 1e-9
