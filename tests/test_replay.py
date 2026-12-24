"""Tests for the closed-loop replay of new text on recorded selections."""

from __future__ import annotations

import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from authorship.attribution import attribution_row, fuse
from authorship.calibration import apply_temperature
from authorship.flashes import pack_membership, posterior_path, unpack_membership
from authorship.grid import SYMBOLS, symbol_index
from authorship.sequential import calibrate_paths, fit_partial_temperatures, replay_selection
from authorship.replay import (
    POLICIES,
    Draw,
    PriorCache,
    SelectionBank,
    StoppingRule,
    replay_batch,
    swap_relabel_masks,
)

N = len(SYMBOLS)
CLUSTER = "study_participant_id"
# Unit temperatures, passed explicitly: replay_batch has no default temperature.
UNIT = {"neural_temperature": 1.0, "prior_temperature": 1.0}


# ---------------------------------------------------------------- synthetic flash records


def _flashes(rng: np.random.Generator, evidence_symbol: int, n_flashes: int = 36, signal: float = 3.0):
    """Checkerboard-like flashes: each lights 6 random symbols; the evidence symbol's flashes score high."""
    membership = np.zeros((n_flashes, N), dtype=int)
    for flash in range(n_flashes):
        membership[flash, rng.choice(N, size=6, replace=False)] = 1
    # make sure the evidence symbol is lit a few times
    membership[: n_flashes // 6, evidence_symbol] = 1
    scores = rng.normal(0.0, 0.3, n_flashes) + signal * membership[:, evidence_symbol]
    return scores, pack_membership(membership)


def _record(rng, participant, trial, target, condition="CB", evidence=None, n_flashes=36, signal=3.0):
    target_index = symbol_index(target)
    evidence_index = target_index if evidence is None else symbol_index(evidence)
    scores, masks = _flashes(rng, evidence_index, n_flashes, signal)
    use = np.ones(n_flashes, dtype=bool)
    return {
        "study": participant.split(":")[0],
        "participant_id": participant.split(":")[1],
        CLUSTER: participant,
        "session_id": "SE001",
        "condition": condition,
        "relative_path": f"{participant}/{condition}/file.edf",
        "trial_number": trial,
        "target_code": target_index + 1,
        "target_symbol": target,
        "archive_selected_symbol": target,
        "archive_correct": True,
        "n_flashes": n_flashes,
        "n_flashes_dropped": 0,
        "flash_scores": scores,
        "flash_masks": masks,
        "flash_onset_s": np.arange(n_flashes) * 0.25,
        "stimulus_code": np.arange(n_flashes),
        "sequence_index": np.arange(n_flashes) // 18,
        "artifact_free": use,
    }


def _records(specs, seed=0):
    """specs: list of (participant, target, condition, evidence) tuples."""
    rng = np.random.default_rng(seed)
    rows = [
        _record(rng, participant, trial, target, condition, evidence)
        for trial, (participant, target, condition, evidence) in enumerate(specs, start=1)
    ]
    return pd.DataFrame(rows)


def _draw_for(evidence: str, seed: int = 0, relabeled: bool = False) -> Draw:
    rng = np.random.default_rng(seed)
    scores, masks = _flashes(rng, symbol_index(evidence))
    return Draw(scores=scores, masks=masks, use=np.ones(len(scores), dtype=bool), relabeled=relabeled)


class ScriptedBank:
    """A bank that hands out prepared draws per requested symbol, in order."""

    def __init__(self, script: dict[str, list[str]]):
        self._script = {symbol: list(evidence) for symbol, evidence in script.items()}
        self.requests: list[int] = []

    def draw(self, symbol: int, exclude=()) -> Draw:
        self.requests.append(symbol)
        item = self._script[SYMBOLS[symbol]].pop(0)
        if isinstance(item, Draw):
            return item
        return _draw_for(item, seed=len(self.requests))


def _uniform_prior(contexts):
    return np.full((len(contexts), N), 1.0 / N)


class RecordingPrior:
    def __init__(self, fn=_uniform_prior):
        self.calls: list[list[str]] = []
        self._fn = fn

    def __call__(self, contexts):
        self.calls.append(list(contexts))
        return self._fn(contexts)


def _context_prior(contexts):
    """A non-uniform prior that depends on the context string."""
    rows = []
    for context in contexts:
        weights = np.ones(N)
        weights[(len(context) * 7) % N] += 4.0
        weights[symbol_index("E")] += 2.0
        rows.append(weights / weights.sum())
    return np.stack(rows)


# ---------------------------------------------------------------- single-swap relabel


def test_swap_relabel_moves_target_evidence():
    rng = np.random.default_rng(3)
    real, new = symbol_index("T"), symbol_index(" ")
    scores, masks = _flashes(rng, real)
    use = rng.random(len(scores)) > 0.1
    before = posterior_path(scores, unpack_membership(masks), use)
    swapped = swap_relabel_masks(masks, real, new)
    after = posterior_path(scores, unpack_membership(swapped), use)

    # the new target's posterior after the swap is the real target's before it, at every flash
    np.testing.assert_allclose(after[:, new], before[:, real], rtol=0, atol=1e-15)
    np.testing.assert_allclose(after[:, real], before[:, new], rtol=0, atol=1e-15)
    others = [i for i in range(N) if i not in (real, new)]
    np.testing.assert_allclose(after[:, others], before[:, others], rtol=0, atol=1e-15)

    # only the two bits move, the input is untouched, and swapping twice restores it
    before_bits = unpack_membership(masks)
    after_bits = unpack_membership(swapped)
    np.testing.assert_array_equal(after_bits[:, others], before_bits[:, others])
    np.testing.assert_array_equal(after_bits[:, new], before_bits[:, real])
    np.testing.assert_array_equal(after_bits[:, real], before_bits[:, new])
    np.testing.assert_array_equal(swap_relabel_masks(swapped, real, new), masks)
    np.testing.assert_array_equal(swap_relabel_masks(masks, real, real), masks)
    assert swapped.dtype == np.int64


def test_swap_relabel_handles_the_highest_bit():
    masks = np.array([1 << 35, 1, (1 << 35) | 1, 0], dtype=np.int64)
    swapped = swap_relabel_masks(masks, 0, 35)
    np.testing.assert_array_equal(swapped, np.array([1, 1 << 35, (1 << 35) | 1, 0], dtype=np.int64))


def test_swap_relabel_rejects_out_of_range_symbols():
    with pytest.raises(ValueError):
        swap_relabel_masks(np.array([1], dtype=np.int64), 0, N)


# ---------------------------------------------------------------- selection bank


def test_bank_prefers_same_symbol():
    records = _records(
        [
            ("StudyB:B_01", "A", "CB", None),
            ("StudyB:B_01", "A", "RC", None),
            ("StudyB:B_01", "B", "CB", None),
            ("StudyB:B_02", "A", "CB", None),  # another participant: never drawn for B_01
        ]
    )
    bank = SelectionBank(records, "StudyB:B_01", np.random.default_rng(0))
    own = records[records[CLUSTER] == "StudyB:B_01"]
    own_a = {int(t) for t in own.loc[own.target_symbol == "A", "trial_number"]}

    draws = [bank.draw(symbol_index("A")) for _ in range(6)]
    assert not any(draw.relabeled for draw in draws)
    trials = [draw.trial_number for draw in draws]
    assert set(trials) <= own_a
    # without replacement within a participant, refilled when exhausted
    assert set(trials[0:2]) == own_a
    assert set(trials[2:4]) == own_a
    assert set(trials[4:6]) == own_a
    # same-symbol draws keep the recorded masks and scores unchanged (RC included)
    for draw in draws:
        source = records[records.trial_number == draw.trial_number].iloc[0]
        np.testing.assert_array_equal(draw.masks, source.flash_masks)
        np.testing.assert_array_equal(draw.scores, source.flash_scores)
        assert draw.source_target == symbol_index("A")


def test_bank_relabel_excludes_rc():
    specs = [("StudyL:L_01", target, "RC", None) for target in "QRSTUVWXYZ"]
    specs += [("StudyL:L_01", "H", "CB", None), ("StudyL:L_01", "I", "CBCol", None)]
    records = _records(specs)
    bank = SelectionBank(records, "StudyL:L_01", np.random.default_rng(1))
    space = symbol_index(" ")
    draws = [bank.draw(space) for _ in range(8)]
    assert all(draw.relabeled for draw in draws)
    assert {draw.condition for draw in draws} <= {"CB", "CBCol"}
    assert {draw.trial_number for draw in draws[0:2]} == {11, 12}
    for draw in draws:
        source = records[records.trial_number == draw.trial_number].iloc[0]
        expected = swap_relabel_masks(np.asarray(source.flash_masks), draw.source_target, space)
        np.testing.assert_array_equal(draw.masks, expected)
        # the new target now holds the real target's evidence
        before = posterior_path(source.flash_scores, unpack_membership(source.flash_masks), source.artifact_free)[-1]
        after = posterior_path(draw.scores, unpack_membership(draw.masks), draw.use)[-1]
        assert after[space] == pytest.approx(before[draw.source_target], abs=1e-15)


def test_bank_without_checkerboard_selections_cannot_relabel():
    records = _records([("StudyL:L_02", "A", "RC", None), ("StudyL:L_02", "B", "RC", None)])
    bank = SelectionBank(records, "StudyL:L_02", np.random.default_rng(0))
    first = bank.draw(symbol_index("A"))
    assert not first.relabeled
    with pytest.raises(ValueError, match="relabel"):
        bank.draw(symbol_index("C"))
    # nothing to relabel: a reselection reuses the recording instead of failing
    again = bank.draw(symbol_index("A"), exclude=[first.source_index])
    assert not again.relabeled and again.source_index == first.source_index


def test_bank_is_deterministic_given_its_generator():
    records = _records([("StudyB:B_01", target, "CB", None) for target in "ABCABCAB"])
    first = SelectionBank(records, "StudyB:B_01", np.random.default_rng(5))
    second = SelectionBank(records.sample(frac=1.0, random_state=2), "StudyB:B_01", np.random.default_rng(5))
    requests = [symbol_index(s) for s in "AABZZCBA AZ"]
    assert [first.draw(s).trial_number for s in requests] == [second.draw(s).trial_number for s in requests]


def test_bank_reselection_skips_used_selections():
    records = _records(
        [
            ("StudyB:B_01", "V", "CB", None),
            ("StudyB:B_01", "W", "CB", None),
            ("StudyB:B_01", "W", "CB", None),
            ("StudyB:B_01", "X", "CB", None),
        ]
    )
    bank = SelectionBank(records, "StudyB:B_01", np.random.default_rng(0))
    v = symbol_index("V")
    first = bank.draw(v)
    assert not first.relabeled and first.source_target == v
    # the only V selection is used: the reselection is a relabel of another selection
    retry = bank.draw(v, exclude=[first.source_index])
    assert retry.relabeled and retry.source_index != first.source_index
    assert retry.source_target != v
    # with two W selections, excluding one gives the other, whatever the queue holds
    w = symbol_index("W")
    for _ in range(4):
        one = bank.draw(w)
        other = bank.draw(w, exclude=[one.source_index])
        assert not other.relabeled and other.source_index != one.source_index
    # nothing unused left: the exclusion is dropped rather than failing
    everything = list(range(4))
    assert bank.draw(v, exclude=everything).source_index in everything


def test_immediate_reselection_brings_new_evidence():
    participant = "StudyB:B_01"
    specs = [(participant, "V", "CB", "R")]  # the participant's only V selection points at R
    specs += [(participant, letter, "CB", None) for letter in "ABCDEFGH"]
    records = _records(specs)
    bank = SelectionBank(records, participant, np.random.default_rng(0))
    rows = replay_batch([(participant, "V")], {participant: bank}, _uniform_prior, "immediate", np.random.default_rng(0), **UNIT)
    assert list(rows["attempt"]) == [1, 2]
    assert list(rows["emitted"]) == ["R", "V"]
    assert list(rows["relabeled"]) == [False, True]
    assert rows["source_trial_number"].nunique() == 2


# ---------------------------------------------------------------- replay


def _letter_bank_records(participant, letters, wrong_evidence="Z"):
    """One correct and one wrong selection per letter, all checkerboard."""
    specs = []
    for letter in letters:
        specs.append((participant, letter, "CB", None))
        specs.append((participant, letter, "CB", wrong_evidence if letter != wrong_evidence else "Q"))
    return _records(specs)


def test_immediate_policy_keeps_context_correct():
    participant = "StudyB:B_01"
    records = _letter_bank_records(participant, "HELOWRD")
    messages = [(participant, "HELLO WORLD"), (participant, "OLD HERO"), (participant, "HELD")]
    bank = SelectionBank(records, participant, np.random.default_rng(0))
    rows = replay_batch(messages, {participant: bank}, _uniform_prior, "immediate", np.random.default_rng(0), **UNIT)

    assert rows["deleted"].any(), "the fixture should produce wrong emissions"
    # every emission was made with the correct prefix as context
    for row in rows.itertuples():
        text = dict(messages_by_id(messages))[row.message_id]
        assert row.context == text[: row.position]
        assert row.context_correct
    # every message is delivered exactly, wrong emissions are deleted and reselected
    for message_id, text in messages_by_id(messages):
        message = rows[rows.message_id == message_id]
        final = message[message["final"]].sort_values("position")
        assert "".join(final["emitted"]) == text
        assert final["correct"].all()
        assert (message.loc[message["deleted"], "correct"] == False).all()  # noqa: E712
        # a wrong emission costs two extra selections: itself and its deletion
        assert message["selections"].sum() == len(text) + 2 * int(message["deleted"].sum())
    assert set(rows.loc[rows["deleted"], "preceding_status"]) <= {"first", "correct", "corrected"}


def messages_by_id(messages):
    return [(str(index), text) for index, (_, text) in enumerate(messages)]


def test_none_policy_carries_errors_into_the_context():
    participant = "StudyB:B_01"
    records = _letter_bank_records(participant, "HELOWRD")
    messages = [(participant, "HELLO WORLD"), (participant, "OLD HERO")]
    bank = SelectionBank(records, participant, np.random.default_rng(0))
    rows = replay_batch(messages, {participant: bank}, _uniform_prior, "none", np.random.default_rng(0), **UNIT)
    assert not rows["deleted"].any()
    assert rows["final"].all()
    assert (~rows["correct"]).any()
    assert (~rows["context_correct"]).any()
    for message_id, text in messages_by_id(messages):
        message = rows[rows.message_id == message_id].sort_values("position")
        assert len(message) == len(text)
        emitted = "".join(message["emitted"])
        for row in message.itertuples():
            assert row.context == emitted[: row.position]
        assert message["selections"].sum() == len(text)


def test_context_includes_previous_words():
    participant = "StudyB:B_01"
    bank = ScriptedBank({"H": ["H"], "I": ["J"], " ": [" "], "Y": ["Y"], "O": ["O"], "U": ["U"]})
    prior = RecordingPrior()
    rows = replay_batch([(participant, "HI YOU")], {participant: bank}, prior, "none", np.random.default_rng(0), **UNIT)
    contexts = [call[0] for call in prior.calls]
    # the context is the system's own emitted text, across the word boundary and the space
    assert contexts == ["", "H", "HJ", "HJ ", "HJ Y", "HJ YO"]
    assert list(rows.sort_values("position")["context"]) == contexts


def test_replay_scores_each_step_in_one_call():
    participants = ["StudyB:B_01", "StudyB:B_02"]
    banks = {
        participants[0]: ScriptedBank({"A": ["A"], "B": ["B"], "C": ["C"]}),
        participants[1]: ScriptedBank({"X": ["X"], "Y": ["Y"]}),
    }
    prior = RecordingPrior()
    replay_batch(
        [(participants[0], "ABC"), (participants[1], "XY")], banks, prior, "none", np.random.default_rng(0), **UNIT
    )
    assert prior.calls == [["", ""], ["A", "X"], ["AB"]]


def test_error_propagation_labels():
    participant = "StudyB:B_01"

    none_rows = replay_batch(
        [(participant, "ABA")],
        {participant: ScriptedBank({"A": ["A", "A"], "B": ["C"]})},
        _uniform_prior,
        "none",
        np.random.default_rng(0),
        **UNIT,
    ).sort_values(["position", "attempt"])
    assert list(none_rows["preceding_status"]) == ["first", "correct", "uncorrected_error"]
    assert list(none_rows["emitted"]) == ["A", "C", "A"]
    assert list(none_rows["context"]) == ["", "A", "AC"]

    immediate_rows = replay_batch(
        [(participant, "ABA")],
        {participant: ScriptedBank({"A": ["A", "A"], "B": ["C", "B"]})},
        _uniform_prior,
        "immediate",
        np.random.default_rng(0),
        **UNIT,
    ).sort_values(["position", "attempt"])
    assert list(immediate_rows["position"]) == [0, 1, 1, 2]
    assert list(immediate_rows["attempt"]) == [1, 1, 2, 1]
    assert list(immediate_rows["emitted"]) == ["A", "C", "B", "A"]
    assert list(immediate_rows["deleted"]) == [False, True, False, False]
    assert list(immediate_rows["final"]) == [True, False, True, True]
    # the retry of a character keeps the status of the character before it
    assert list(immediate_rows["preceding_status"]) == ["first", "correct", "correct", "corrected"]
    assert list(immediate_rows["context"]) == ["", "A", "A", "AB"]


def test_correction_with_probability_uses_the_generator():
    participant = "StudyB:B_01"
    n_messages = 400
    script = {"A": ["A"] * n_messages, "B": ["C"] * (n_messages * 30)}
    messages = [(participant, "AB")] * n_messages

    def run(seed):
        return replay_batch(
            messages, {participant: ScriptedBank(script)}, _uniform_prior, "p0.8", np.random.default_rng(seed), **UNIT
        )

    rows = run(11)
    wrong = rows[~rows["correct"]]
    noticed = wrong["deleted"].mean()
    assert 0.75 < noticed < 0.85
    # an unnoticed error stays in the text
    finals = rows[rows["final"] & (rows["position"] == 1)]
    assert (~finals["correct"]).all()
    pd.testing.assert_frame_equal(rows, run(11))
    assert not rows.equals(run(12))


def test_policies_constant_and_unknown_policy_rejected():
    assert POLICIES == ("none", "immediate", "p0.8")
    with pytest.raises(ValueError):
        replay_batch([("p", "A")], {"p": ScriptedBank({"A": ["A"]})}, _uniform_prior, "later", np.random.default_rng(0), **UNIT)


def test_fixed_decision_matches_attribution_row():
    participant = "StudyF:F_01"
    specs = [(participant, letter, "Static", None) for letter in "THEQUICK"]
    specs += [(participant, letter, "Static", "Z") for letter in "THE"]
    records = _records(specs, seed=4)
    bank = SelectionBank(records, participant, np.random.default_rng(2))
    t_neural, t_prior = 1.7, 0.8
    rows = replay_batch(
        [(participant, "THE QUICK"), (participant, "QUIET THE")],
        {participant: bank},
        _context_prior,
        "none",
        np.random.default_rng(0),
        neural_temperature={participant: t_neural},
        prior_temperature=t_prior,
    )
    assert rows["relabeled"].any()
    for row in rows.itertuples():
        source = records[records.trial_number == row.source_trial_number].iloc[0]
        target = symbol_index(row.target)
        masks = np.asarray(source.flash_masks)
        if row.relabeled:
            masks = swap_relabel_masks(masks, symbol_index(source.target_symbol), target)
        neural = apply_temperature(
            posterior_path(source.flash_scores, unpack_membership(masks), source.artifact_free)[-1], t_neural
        )
        prior = apply_temperature(_context_prior([row.context])[0], t_prior)
        expected = attribution_row(neural, prior, fuse(neural, prior), target)
        assert row.emitted == expected["emitted_symbol"]
        assert row.neural_argmax == expected["neural_only_symbol"]
        assert row.phantom_agreement == expected["phantom_agreement"]
        assert row.prior_capture == expected["prior_capture"]
        assert row.ncf == pytest.approx(expected["ncf"], abs=1e-12)
        assert row.prior_share == pytest.approx(1.0 - expected["ncf"], abs=1e-12)
        assert row.p_prior_emitted == pytest.approx(expected["p_prior_emitted"], abs=1e-12)


def test_stopping_decision_matches_replay_selection():
    participants = [f"StudyF:F_0{k}" for k in range(1, 7)]
    specs = []
    for participant in participants:
        specs += [(participant, letter, "Static", None) for letter in "HELOWRD"]
        specs += [(participant, letter, "Static", "Z") for letter in "HO"]
    records = _records(specs, seed=9)
    paths = [
        posterior_path(r.flash_scores, unpack_membership(r.flash_masks), r.artifact_free)
        for r in records.itertuples()
    ]
    targets = records["target_symbol"].map(symbol_index).to_numpy()
    temperatures = fit_partial_temperatures(paths, targets, records[CLUSTER].to_numpy(), flashes_per_bin=18)
    rule = StoppingRule(rule="P2", tau=0.9, tau_n=0.3)
    participant = participants[0]
    bank = SelectionBank(records, participant, np.random.default_rng(3))
    rows = replay_batch(
        [(participant, "HELLO WORLD")],
        {participant: bank},
        _context_prior,
        "none",
        np.random.default_rng(0),
        neural_temperature=None,
        prior_temperature=1.2,
        stopping=rule,
        partial_temperatures=temperatures,
    )
    for row in rows.itertuples():
        source = records[records.trial_number == row.source_trial_number].iloc[0]
        target = symbol_index(row.target)
        masks = np.asarray(source.flash_masks)
        if row.relabeled:
            masks = swap_relabel_masks(masks, symbol_index(source.target_symbol), target)
        path = posterior_path(source.flash_scores, unpack_membership(masks), source.artifact_free)
        calibrated = calibrate_paths([path], np.array([participant]), temperatures)[0]
        prior = apply_temperature(_context_prior([row.context])[0], 1.2)
        commit = replay_selection(calibrated, prior, rule="P2", tau=0.9, tau_n=0.3)
        assert row.emitted == SYMBOLS[commit.emitted]
        assert row.n_flashes == commit.n_flashes
        assert row.capped == commit.capped
        assert row.prior_hastened == commit.prior_hastened
        assert row.ncf == pytest.approx(commit.ncf, abs=1e-12) or (np.isnan(row.ncf) and np.isnan(commit.ncf))


def test_stopping_needs_partial_temperatures():
    with pytest.raises(ValueError, match="partial"):
        replay_batch(
            [("p", "A")],
            {"p": ScriptedBank({"A": ["A"]})},
            _uniform_prior,
            "none",
            np.random.default_rng(0),
            stopping=StoppingRule(rule="P1", tau=0.9),
            **UNIT,
        )


def test_prior_cache_scores_each_context_once():
    prior = RecordingPrior(_context_prior)
    cache = PriorCache(prior)
    first = cache(["", "A", "", "AB"])
    second = cache(["AB", "ABC", "A"])
    assert prior.calls == [["", "A", "AB"], ["ABC"]]
    np.testing.assert_allclose(first[0], first[2])
    np.testing.assert_allclose(second[0], first[3])
    assert cache.n_scored == 4
    np.testing.assert_allclose(cache(["ABC"])[0], _context_prior(["ABC"])[0])
    assert len(prior.calls) == 2


def test_prior_cache_rejects_invalid_rows():
    cache = PriorCache(lambda contexts: np.full((len(contexts), N), 0.5))
    with pytest.raises(ValueError):
        cache(["A"])


# ---------------------------------------------------------------- the script


def _script():
    from scripts import free_composition

    return free_composition


def test_assign_until_each_participant_has_enough_characters():
    module = _script()
    pool = [(f"m{k}", "AB" * (1 + k % 5)) for k in range(200)]
    participants = ["p1", "p2", "p3"]
    assigned = module.assign_until(pool, participants, characters=40, seed=0)
    counts = {}
    used = [message_id for _, message_id, _ in assigned]
    assert len(used) == len(set(used)), "messages are drawn without replacement"
    for participant, _, text in assigned:
        counts[participant] = counts.get(participant, 0) + len(text)
    assert set(counts) == set(participants)
    assert all(40 <= count < 40 + 10 for count in counts.values())
    assert assigned == module.assign_until(pool, participants, characters=40, seed=0)


def test_seeds_differ_by_participant_target_set_policy_and_pass():
    module = _script()
    base = module.generator("StudyB:B_01", "conversational", "none", 0, "draws").random()
    for args in [
        ("StudyB:B_02", "conversational", "none", 0, "draws"),
        ("StudyB:B_01", "rare_names", "none", 0, "draws"),
        ("StudyB:B_01", "conversational", "immediate", 0, "draws"),
        ("StudyB:B_01", "conversational", "none", 1, "draws"),
        ("StudyB:B_01", "conversational", "none", 0, "correction"),
    ]:
        assert module.generator(*args).random() != base
    assert module.generator("StudyB:B_01", "conversational", "none", 0, "draws").random() == base


def test_participant_bootstrap_matches_the_study_bootstrap():
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from run_stats import cluster_bootstrap, participant_mean

    module = _script()
    values = pd.Series([0.1, 0.5, 0.3, 0.9, 0.2, 0.4], index=[f"p{k}" for k in range(6)])
    frame = values.rename("v").rename_axis(CLUSTER).reset_index()
    expected = cluster_bootstrap(frame, lambda data: participant_mean(data, "v"), n_replicates=300)
    result = module.participant_bootstrap(values, n_replicates=300)
    assert result["estimate"] == pytest.approx(expected["estimate"])
    assert result["ci_low"] == pytest.approx(expected["ci_low"])
    assert result["ci_high"] == pytest.approx(expected["ci_high"])
    assert result["n_participants"] == 6


def test_summaries_from_rows():
    module = _script()
    participant = "StudyB:B_01"
    rows = replay_batch(
        [(participant, "ABA"), (participant, "AB")],
        # lockstep: step 2 serves message 0 (wrong) then message 1; step 3 retries message 0
        {participant: ScriptedBank({"A": ["A", "A", "A"], "B": ["C", "B", "B"]})},
        _uniform_prior,
        "immediate",
        np.random.default_rng(0),
        **UNIT,
    )
    messages = module.message_table(rows.assign(pass_index=0))
    by_id = messages.set_index("message_id")
    assert bool(by_id.loc["0", "delivered_exactly"]) and bool(by_id.loc["1", "delivered_exactly"])
    assert by_id.loc["0", "selections"] == 3 + 2
    assert by_id.loc["1", "selections"] == 2


def test_script_end_to_end_on_synthetic_records(tmp_path):
    module = _script()
    participants = [f"StudyB:B_0{k}" for k in range(1, 7)]
    specs = []
    for participant in participants:
        specs += [(participant, letter, "CB", None) for letter in "HELOAT"]
        specs += [(participant, letter, "CB", "Z") for letter in "HE"]
        if participant not in ("StudyB:B_01", "StudyB:B_02"):
            specs += [(participant, letter, "CB", None) for letter in "HELOAT"]  # 14 recordings, not 8
    records = _records(specs, seed=1)
    flash_path = tmp_path / "flash_toy.parquet"
    records.to_parquet(flash_path)
    targets = {
        "conversational": [(f"c{k}", text) for k, text in enumerate(["HELLO", "AT THE HALL", "THE HAT", "OH", "LATE"] * 6)],
        "random_strings": [(f"r{k}", text) for k, text in enumerate(["QXZJVW", "PLMKOI", "AAAZZZ"] * 4)],
    }
    out_dir = tmp_path / "out"
    stopping = {"P1": {"tau": 0.9}, "P2": {"tau": 0.9, "tau_n": 0.3}, "P4": {"tau": 0.9, "kappa": 0.6}}
    config = module.RunConfig(
        decoders={"toy": flash_path},
        prior_name="toy_prior",
        temperatures={"neural": {"toy": 1.3}, "prior": {"toy_prior": 0.9}},
        target_sets=("conversational", "random_strings"),
        policies=("none", "immediate", "p0.8"),
        passes=2,
        characters_per_participant=12,
        stopping=stopping,
        static_cells=(("StudyB", "CB"),),
        out_dir=out_dir,
    )
    assert config.stopping_policies == ("immediate",)
    module.run(config, targets=targets, prior_batch_fn=_context_prior)
    files = sorted(path.name for path in out_dir.glob("rows__*.parquet"))
    # one file per cell and pass: primary cells (2 target sets x 3 policies) + secondary (P1, P2, P4)
    # under immediate correction only, for each of the 2 passes
    assert len(files) == (2 * 3 + 3) * 2
    assert all("__immediate__pass" in name for name in files if "__fixed__" not in name)
    assert sum(name.endswith("__pass01.parquet") for name in files) == 2 * 3 + 3
    # each cell records how many recordings every participant's bank holds
    expected_counts = {participant: (8 if participant in ("StudyB:B_01", "StudyB:B_02") else 14) for participant in participants}
    for name in files:
        assert module.read_settings(out_dir / name)["n_recorded_selections"] == expected_counts
    # resuming does no work and leaves the rows unchanged
    before = pd.read_parquet(out_dir / files[0])
    module.run(config, targets=targets, prior_batch_fn=lambda contexts: 1 / 0)
    pd.testing.assert_frame_equal(before, pd.read_parquet(out_dir / files[0]))
    # a resume with other settings is refused instead of mixing runs, also for a pass not yet written
    import dataclasses

    other = dataclasses.replace(
        config, passes=3, temperatures={"neural": {"toy": 1.3}, "prior": {"toy_prior": 0.8}}
    )
    with pytest.raises(SystemExit, match="other settings"):
        module.run(other, targets=targets, prior_batch_fn=_context_prior)
    assert not list(out_dir.glob("*__pass02.parquet"))

    digest_path = tmp_path / "digest.json"
    module.main(["digest", "--out-dir", str(out_dir), "--digest", str(digest_path), "--min-recorded-selections", "10"])
    digest = json.loads(digest_path.read_text())
    assert "code_sha" in digest
    # the digest records the software it ran under and the files that produced it, like the other digests
    assert digest["environment"]["python"] == platform.python_version()
    assert digest["environment"]["numpy"] == np.__version__ and digest["environment"]["pandas"] == pd.__version__
    assert digest["environment"]["machine"] == platform.machine()
    assert "node" not in digest["environment"]
    assert {"scripts/free_composition.py", "authorship/replay.py"} <= set(digest["code_files_sha256"])
    assert digest["code_dirty"] in (True, False, None)
    cell = digest["results"]["conversational"]["toy_prior"]["toy"]["none"]
    for key in (
        "prior_share",
        "phantom_agreement",
        "prior_capture",
        "accuracy",
        "accuracy_change_from_prior",
        "characters_blocked_at_cap",
    ):
        assert {"estimate", "ci_low", "ci_high"} <= set(cell["character"][key])
    for key in (
        "delivered_exactly",
        "any_prior_decided",
        "any_prior_capture",
        "any_blocked",
        "selections_per_message",
    ):
        assert key in cell["message"]
    assert "capture_after_uncorrected_minus_after_correct" in cell["error_propagation"]
    assert 0.0 <= cell["relabeled_share"]["pooled"] <= 1.0
    # the relabelled share of every participant, next to the recordings its bank holds
    by_participant = cell["relabeled_share"]["by_participant"]
    assert set(by_participant) == set(participants)
    for participant, entry in by_participant.items():
        assert entry["n_recorded_selections"] == expected_counts[participant]
        assert 0.0 <= entry["share"] <= 1.0 and entry["n_emissions"] > 0
    rows = pd.concat(
        [pd.read_parquet(path) for path in sorted(out_dir.glob("rows__conversational__toy_prior__toy__fixed__none__pass*.parquet"))],
        ignore_index=True,
    )
    assert sorted(rows["pass_index"].unique()) == [0, 1]
    assert digest["passes_used"]["fixed"]["toy_prior"]["toy"] == [0, 1]
    assert digest["passes_used"]["secondary"]["toy_prior"]["toy"] == [0, 1]

    # outcomes split by native recording versus single-swap relabel
    by_source = cell["character_by_source"]
    assert by_source["native"]["n_emissions"] + by_source["relabeled"]["n_emissions"] == len(rows)
    assert by_source["relabeled"]["n_emissions"] == int(rows["relabeled"].sum()) > 0
    for source, subset in (("native", rows[~rows["relabeled"]]), ("relabeled", rows[rows["relabeled"]])):
        assert by_source[source]["n_participants"] == subset["participant"].nunique()
        assert by_source[source]["accuracy"]["estimate"] == pytest.approx(
            subset.groupby("participant")["correct"].mean().mean()
        )
        assert by_source[source]["prior_capture"]["estimate"] == pytest.approx(
            subset.groupby("participant")["prior_capture"].mean().mean()
        )
        assert by_source[source]["prior_share"]["estimate"] == pytest.approx(
            subset.groupby("participant")["prior_share"].mean().mean()
        )
        assert {"estimate", "ci_low", "ci_high", "n_participants"} <= set(by_source[source]["phantom_agreement"])
    # uses per recorded selection within each pass (never pooled over passes), and per participant
    key = ["participant", "source_relative_path", "source_trial_number"]
    reuse = cell["recording_reuse"]
    assert "uses_max" not in reuse  # no pooled figure
    for pass_index in (0, 1):
        in_pass = rows[rows["pass_index"] == pass_index]
        uses = in_pass.groupby(key).size()
        entry = reuse["by_pass"][str(pass_index)]
        assert entry["uses_max"] == uses.max()
        assert entry["uses_median"] == pytest.approx(uses.median())
        assert entry["n_recordings_used"] == len(uses)
        assert entry["repeat_share"] == pytest.approx(1.0 - len(uses) / len(in_pass))
    one = rows[rows["participant"] == "StudyB:B_03"]
    per_pass = [one[one["pass_index"] == k].groupby(key).size() for k in (0, 1)]
    entry = reuse["by_participant"]["StudyB:B_03"]
    assert entry["uses_max"] == max(int(u.max()) for u in per_pass)
    assert entry["repeat_share"] == pytest.approx(
        np.mean([1.0 - len(u) / u.sum() for u in per_pass])
    )
    assert entry["n_recorded_selections"] == expected_counts["StudyB:B_03"]
    assert by_participant["StudyB:B_03"]["share"] == pytest.approx(
        rows.loc[rows["participant"] == "StudyB:B_03", "relabeled"].mean()
    )
    immediate = digest["results"]["conversational"]["toy_prior"]["toy"]["immediate"]
    assert immediate["message"]["delivered_exactly"]["estimate"] == pytest.approx(1.0)
    secondary = digest["secondary"]["toy_prior"]["toy"]["immediate"]
    assert set(digest["secondary"]["toy_prior"]["toy"]) == {"immediate"}
    # the secondary reports the source split, relabelled share and reuse per rule as well
    p1 = secondary["rules"]["P1"]
    assert {"native", "relabeled"} == set(p1["character_by_source"])
    assert 0.0 <= p1["relabeled_share"]["pooled"] <= 1.0
    assert "by_participant" in p1["relabeled_share"] and "by_pass" in p1["recording_reuse"]
    # which participants the secondary leaves out (static-collection recordings only)
    assert digest["secondary_scope"]["toy"]["excluded_participants"] == []
    assert "static-collection" in digest["secondary_scope"]["note"]
    assert set(secondary["rules"]) == {"P1", "P2", "P4"}
    assert {"P2_minus_P1", "P4_minus_P1"} <= set(secondary["contrasts"])
    assert digest["sample"]["conversational"]["n_participants"] == 6

    # sensitivity: participants whose bank holds fewer than 10 recordings are left out
    sensitivity = digest["sensitivity_min_selections"]
    assert sensitivity["min_recorded_selections"] == 10
    assert sensitivity["excluded_participants"]["fixed"]["toy"] == ["StudyB:B_01", "StudyB:B_02"]
    assert sensitivity["excluded_participants"]["secondary"]["toy"] == ["StudyB:B_01", "StudyB:B_02"]
    restricted = sensitivity["results"]["conversational"]["toy_prior"]["toy"]["none"]
    assert restricted["n_participants"] == 4
    assert set(restricted["relabeled_share"]["by_participant"]) == set(participants[2:])
    assert restricted["character"]["accuracy"]["n_participants"] == 4
    assert sensitivity["sample"]["conversational"]["n_participants"] == 4
    assert set(sensitivity["secondary"]["toy_prior"]["toy"]["immediate"]["rules"]) == {"P1", "P2", "P4"}
    kept = rows[~rows["participant"].isin(["StudyB:B_01", "StudyB:B_02"])]
    assert restricted["character"]["accuracy"]["estimate"] == pytest.approx(
        kept.groupby("participant")["correct"].mean().mean()
    )
    # the default threshold of 20 leaves every toy participant out of the sensitivity block
    module.write_digest(out_dir, tmp_path / "digest20.json")
    default = json.loads((tmp_path / "digest20.json").read_text())["sensitivity_min_selections"]
    assert default["min_recorded_selections"] == 20
    assert default["excluded_participants"]["fixed"]["toy"] == participants
    assert default["results"]["conversational"]["toy_prior"]["toy"]["none"] == {"n_participants": 0}
    assert default["secondary"]["toy_prior"]["toy"]["immediate"] == {"n_participants": 0}


def test_cli_requires_passes_and_runs_the_secondary_under_immediate_correction():
    module = _script()
    parser = module.build_parser()
    base = ["run", "--decoder", "toy=flash.parquet", "--prior", "ngram5_kn", "--out-dir", "out"]
    with pytest.raises(SystemExit):
        parser.parse_args(base)
    arguments = parser.parse_args(base + ["--passes", "1"])
    assert arguments.passes == 1
    assert arguments.stopping_policies == "immediate"
    digest_arguments = parser.parse_args(["digest", "--out-dir", "out", "--digest", "d.json"])
    assert digest_arguments.min_recorded_selections == 20


# ---------------------------------------------------------------- cap accounting, p0.8, independence


def _single_symbol_draw(symbol: str, score: float = 0.5, n_flashes: int = 4) -> Draw:
    """Weak evidence: every flash lights only ``symbol`` and scores ``score``; neural p is about 0.17."""
    membership = np.zeros((n_flashes, N), dtype=int)
    membership[:, symbol_index(symbol)] = 1
    return Draw(
        scores=np.full(n_flashes, score),
        masks=pack_membership(membership),
        use=np.ones(n_flashes, dtype=bool),
        relabeled=False,
    )


def _blocking_prior(blocked_context: str, favoured: str):
    """Near-certain on ``favoured`` after ``blocked_context`` (every other symbol 1e-10), uniform elsewhere."""

    def prior(contexts):
        rows = []
        for context in contexts:
            row = np.full(N, 1.0 / N)
            if context == blocked_context:
                row = np.full(N, 1e-10)
                row[symbol_index(favoured)] = 1.0 - 1e-10 * (N - 1)
            rows.append(row)
        return np.stack(rows)

    return prior


def test_blocking_prior_cap_accounting():
    module = _script()
    participant = "StudyB:B_01"
    cap = 4
    bank = ScriptedBank({"A": ["A"], "B": [_single_symbol_draw("B") for _ in range(cap)]})
    rows = replay_batch(
        [(participant, "AB")],
        {participant: bank},
        _blocking_prior("A", "C"),
        "immediate",
        np.random.default_rng(0),
        max_attempts=cap,
        **UNIT,
    )
    blocked = rows[rows["position"] == 1].sort_values("attempt")
    assert list(blocked["attempt"]) == list(range(1, cap + 1))
    assert list(blocked["emitted"]) == ["C"] * cap
    assert blocked["neural_correct"].all() and blocked["prior_capture"].all()
    assert list(blocked["deleted"]) == [True] * (cap - 1) + [False]
    assert list(blocked["final"]) == [False] * (cap - 1) + [True]
    assert list(blocked["correction_capped"]) == [False] * (cap - 1) + [True]
    # every wrong attempt before the cap costs itself and its deletion; the last one stays
    assert blocked["selections"].sum() == 2 * (cap - 1) + 1

    frame = rows.assign(pass_index=0)
    table = module.message_table(frame)
    assert table["n_blocked"].tolist() == [1]
    assert table["any_blocked"].tolist() == [True]
    assert table["delivered_exactly"].tolist() == [False]
    assert table["selections"].tolist() == [1 + 2 * (cap - 1) + 1]
    summary = module.summarize_cell(frame)
    assert summary["character"]["characters_blocked_at_cap"]["estimate"] == pytest.approx(0.5)
    assert summary["message"]["any_blocked"]["estimate"] == pytest.approx(1.0)
    assert summary["message"]["delivered_exactly"]["estimate"] == pytest.approx(0.0)
    assert summary["corrections_capped"] == 1


class FixedCoin:
    """Stands in for the generator: every correction decision draws ``value``."""

    def __init__(self, value: float):
        self.value = value

    def random(self) -> float:
        return self.value


def test_unnoticed_error_enters_the_context_under_p08():
    participant = "StudyB:B_01"
    script = {"A": ["A"], "B": ["D", "B"], "C": ["C"]}

    unnoticed = replay_batch(
        [(participant, "ABC")], {participant: ScriptedBank(script)}, _uniform_prior, "p0.8", FixedCoin(0.95), **UNIT
    ).sort_values(["position", "attempt"])
    assert list(unnoticed["emitted"]) == ["A", "D", "C"]
    assert not unnoticed["deleted"].any()
    assert list(unnoticed["context"]) == ["", "A", "AD"]
    assert list(unnoticed["context_correct"]) == [True, True, False]
    assert list(unnoticed["preceding_status"]) == ["first", "correct", "uncorrected_error"]

    noticed = replay_batch(
        [(participant, "ABC")], {participant: ScriptedBank(script)}, _uniform_prior, "p0.8", FixedCoin(0.05), **UNIT
    ).sort_values(["position", "attempt"])
    assert list(noticed["emitted"]) == ["A", "D", "B", "C"]
    assert list(noticed["deleted"]) == [False, True, False, False]
    assert list(noticed["context"]) == ["", "A", "A", "AB"]
    assert list(noticed["preceding_status"]) == ["first", "correct", "correct", "corrected"]


def test_participant_rows_do_not_depend_on_other_participants():
    first, second = "StudyB:B_01", "StudyB:B_02"
    records = pd.concat(
        [_letter_bank_records(first, "HELOWRD"), _letter_bank_records(second, "HOLDTE")], ignore_index=True
    )

    def own_rows(messages, message_ids):
        participants = sorted({participant for participant, _ in messages})
        banks = {participant: SelectionBank(records, participant, np.random.default_rng(7)) for participant in participants}
        coins = {participant: np.random.default_rng(11) for participant in participants}
        rows = replay_batch(
            messages, banks, _context_prior, "p0.8", coins, message_ids=message_ids, **UNIT
        )
        return (
            rows[rows["participant"] == first]
            .sort_values(["message_id", "position", "attempt"])
            .reset_index(drop=True)
        )

    alone = own_rows([(first, "HELLO WORLD"), (first, "OLD HERO")], ["m1", "m2"])
    mixed = own_rows(
        [(second, "HOLD"), (first, "HELLO WORLD"), (second, "THE DOOR HOLDS TOO"), (first, "OLD HERO")],
        ["x1", "m1", "x2", "m2"],
    )
    assert len(alone) >= len("HELLO WORLD") + len("OLD HERO")
    pd.testing.assert_frame_equal(alone, mixed)


def test_temperatures_have_no_default():
    bank = ScriptedBank({"A": ["A"]})
    with pytest.raises(TypeError):
        replay_batch([("p", "A")], {"p": bank}, _uniform_prior, "none", np.random.default_rng(0))
    with pytest.raises(TypeError):
        replay_batch([("p", "A")], {"p": bank}, _uniform_prior, "none", np.random.default_rng(0), prior_temperature=1.0)
    with pytest.raises(ValueError, match="neural temperature"):
        replay_batch(
            [("p", "A")],
            {"p": bank},
            _uniform_prior,
            "none",
            np.random.default_rng(0),
            neural_temperature=None,
            prior_temperature=1.0,
        )


def _toy_run_config(module, tmp_path, **changes):
    import dataclasses

    participants = [f"StudyB:B_0{k}" for k in range(1, 6)]
    specs = []
    for participant in participants:
        specs += [(participant, letter, "CB", None) for letter in "HELOAT"]
    tmp_path.mkdir(parents=True, exist_ok=True)
    flash_path = tmp_path / "flash_toy.parquet"
    _records(specs, seed=2).to_parquet(flash_path)
    targets = {"conversational": [(f"c{k}", text) for k, text in enumerate(["HELLO", "AT THE HALL", "THE HAT", "LATE"] * 5)]}
    config = module.RunConfig(
        decoders={"toy": flash_path},
        prior_name="toy_prior",
        temperatures={"neural": {"toy": 1.0}, "prior": {"toy_prior": 1.0}},
        out_dir=tmp_path / "out",
        passes=3,
        target_sets=("conversational",),
        policies=("none", "immediate"),
        characters_per_participant=10,
    )
    return dataclasses.replace(config, **changes), targets


def test_budget_stops_before_a_pass_that_would_not_fit_and_a_resume_continues(tmp_path):
    module = _script()
    config, targets = _toy_run_config(module, tmp_path, budget_hours=1e-9)
    module.run(config, targets=targets, prior_batch_fn=_context_prior)
    names = sorted(path.name for path in config.out_dir.glob("rows__*.parquet"))
    # pass 0 always runs, for every cell; pass 1 would exceed the budget
    assert names == [
        "rows__conversational__toy_prior__toy__fixed__immediate__pass00.parquet",
        "rows__conversational__toy_prior__toy__fixed__none__pass00.parquet",
    ]
    import dataclasses

    module.run(dataclasses.replace(config, budget_hours=None), targets=targets, prior_batch_fn=_context_prior)
    assert len(list(config.out_dir.glob("rows__*__pass0[0-2].parquet"))) == 2 * 3


def test_chunked_passes_equal_one_run_and_the_digest_uses_passes_finished_for_every_cell(tmp_path):
    import dataclasses

    module = _script()
    config, targets = _toy_run_config(module, tmp_path / "a", passes=2)
    module.run(config, targets=targets, prior_batch_fn=_context_prior)
    # the same passes written by two invocations (pass 0, then pass 1) are identical
    split = dataclasses.replace(config, out_dir=tmp_path / "b" / "out", passes=1)
    module.run(split, targets=targets, prior_batch_fn=_context_prior)
    module.run(dataclasses.replace(split, passes=2), targets=targets, prior_batch_fn=_context_prior)
    for path in sorted(config.out_dir.glob("rows__*.parquet")):
        pd.testing.assert_frame_equal(pd.read_parquet(path), pd.read_parquet(split.out_dir / path.name))

    # a pass missing for one cell is left out of every cell of that prior and decoder
    (config.out_dir / "rows__conversational__toy_prior__toy__fixed__none__pass01.parquet").unlink()
    digest = module.write_digest(config.out_dir, tmp_path / "digest.json", min_recorded_selections=0)
    assert digest["passes_used"]["fixed"]["toy_prior"]["toy"] == [0]
    cell = digest["cells"]["rows__conversational__toy_prior__toy__fixed__immediate"]
    assert cell["passes_used"] == [0] and cell["passes_written"] == [0, 1]
    assert digest["results"]["conversational"]["toy_prior"]["toy"]["immediate"]["n_passes"] == 1


# ---------------------------------------------------------------- secondary: neural fallback and nested choices


def test_neural_fallback_rule_emits_the_neural_argmax_at_the_cap():
    from authorship.sequential import PartialTemperatures

    participant = "StudyF:F_01"
    identity = PartialTemperatures([{0: 1.0}], {participant: 0}, flashes_per_bin=18)
    prior = _blocking_prior("", "C")  # near-certain on C for the first character

    def replay(rule):
        return replay_batch(
            [(participant, "B")],
            {participant: ScriptedBank({"B": [_single_symbol_draw("B")]})},
            prior,
            "none",
            np.random.default_rng(0),
            neural_temperature=None,
            prior_temperature=1.0,
            stopping=rule,
            partial_temperatures=identity,
        ).iloc[0]

    fused = replay(StoppingRule(rule="P2", tau=0.99, tau_n=0.5))
    fallback = replay(StoppingRule(rule="P2", tau=0.99, tau_n=0.5, cap_fallback="neural"))
    # the fused posterior reaches tau on C, but C has no neural support: the rule never commits
    assert fused["capped"] and fallback["capped"]
    assert (fused["decision"], fused["emitted"], fused["prior_capture"], fused["neural_fallback"]) == ("P2", "C", True, False)
    assert (fallback["decision"], fallback["emitted"], fallback["correct"]) == ("P2v", "B", True)
    assert fallback["neural_fallback"] and not fallback["prior_capture"] and not fallback["phantom_agreement"]
    draw = _single_symbol_draw("B")
    path = posterior_path(draw.scores, unpack_membership(draw.masks), draw.use)
    commit = replay_selection(path, prior([""])[0], rule="P2", tau=0.99, tau_n=0.5, cap_fallback="neural")
    assert SYMBOLS[commit.emitted] == fallback["emitted"]


def _toy_stopping_digest(path, participants, taus):
    """A dynamic-stopping digest shaped like the real one: nested choices and the calibration."""
    choices = {
        rule: {"by_participant": {p: {"fold": k % 5, "cell": 0, "tau": taus[p], **extra} for k, p in enumerate(participants)}}
        for rule, extra in {"P1": {}, "P2": {"tau_n": 0.3}, "P2v": {"tau_n": 0.3}}.items()
    }
    digest = {
        "code_sha": "toy",
        "nested": {"toy": {"toy_prior": {"choices_true_context": choices}}},
        "calibration": {
            "toy": {
                "flashes_per_bin": 18,
                "fold_temperatures_by_bin": [[1.0, 1.0, 1.0] for _ in range(5)],
                "fold_of_participant": {p: k % 5 for k, p in enumerate(participants)},
            }
        },
    }
    path.write_text(json.dumps(digest))
    return path


def test_secondary_reads_each_participants_nested_choice_from_the_digest(tmp_path):
    import dataclasses

    module = _script()
    participants = [f"StudyB:B_0{k}" for k in range(1, 6)]
    taus = {p: 0.99 for p in participants}
    taus["StudyB:B_01"] = 0.05  # commits at its first flash
    digest_path = _toy_stopping_digest(tmp_path / "dynamic_stopping_digest.json", participants, taus)
    config, targets = _toy_run_config(module, tmp_path, passes=1)
    config = dataclasses.replace(
        config,
        target_sets=(),
        static_cells=(("StudyB", "CB"),),
        stopping_digest=digest_path,
        stopping_rules=("P1", "P2", "P2v"),
    )
    module.run(config, targets=targets, prior_batch_fn=_context_prior)
    names = sorted(path.name for path in config.out_dir.glob("rows__*.parquet"))
    assert names == [
        f"rows__conversational__toy_prior__toy__{rule}__immediate__pass00.parquet" for rule in ("P1", "P2", "P2v")
    ]
    settings = module.read_settings(config.out_dir / names[2])
    rule_spec = settings["stopping_rule"]
    assert rule_spec["source"]["sha256"] == module.file_sha256(digest_path)
    assert str(digest_path.parent) not in json.dumps(rule_spec["source"])  # identity by SHA, not by path
    assert rule_spec["calibration"]["source"] == "dynamic-stopping digest"
    assert set(rule_spec["calibration"]) >= {"refit_folds_equal", "refit_max_abs_difference"}
    assert rule_spec["by_participant"]["StudyB:B_01"] == {"fold": 0, "cell": 0, "tau": 0.05, "tau_n": 0.3}
    assert "digest" in settings["neural_temperature"] and "fitted on static" not in settings["neural_temperature"]
    rows = pd.read_parquet(config.out_dir / names[0])
    assert (rows.loc[rows["participant"] == "StudyB:B_01", "n_flashes"] == 1).all()
    assert (rows.loc[rows["participant"] != "StudyB:B_01", "n_flashes"] > 1).all()
    assert set(pd.read_parquet(config.out_dir / names[2])["decision"]) == {"P2v"}

    digest = module.write_digest(config.out_dir, tmp_path / "digest.json", min_recorded_selections=0)
    secondary = digest["secondary"]["toy_prior"]["toy"]["immediate"]
    assert {"P2_minus_P1", "P2v_minus_P1", "P2v_minus_P2"} <= set(secondary["contrasts"])
    assert "neural_fallback" in secondary["rules"]["P2v"]

    # a participant of the replay without a nested choice is refused
    del taus["StudyB:B_05"]
    _toy_stopping_digest(digest_path, participants[:4], taus)
    with pytest.raises(SystemExit, match="no parameters"):
        module.run(dataclasses.replace(config, out_dir=tmp_path / "other"), targets=targets, prior_batch_fn=_context_prior)


# ---------------------------------------------------------------- neural fallback, reuse, scope


def _first_call_prior(favoured: str):
    """Near-certain on ``favoured`` on its first call only, uniform afterwards."""
    calls = {"n": 0}

    def prior(contexts):
        calls["n"] += 1
        rows = np.full((len(contexts), N), 1.0 / N)
        if calls["n"] == 1:
            rows[:] = 1e-10
            rows[:, symbol_index(favoured)] = 1.0 - 1e-10 * (N - 1)
        return rows

    return prior


def test_wrong_neural_fallback_enters_the_context_under_none_and_is_deleted_under_immediate():
    from authorship.sequential import PartialTemperatures

    participant = "StudyF:F_01"
    identity = PartialTemperatures([{0: 1.0}], {participant: 0}, flashes_per_bin=18)
    rule = StoppingRule(rule="P2", tau=0.99, tau_n=0.5, cap_fallback="neural")

    def replay(policy):
        # the first B draw is weak evidence for D; C, favoured by the prior, has no neural support
        bank = ScriptedBank({"B": [_single_symbol_draw("D"), "B"], "A": ["A"]})
        return replay_batch(
            [(participant, "BA")], {participant: bank}, _first_call_prior("C"), policy, np.random.default_rng(0),
            neural_temperature=None, prior_temperature=1.0, stopping=rule, partial_temperatures=identity,
        ).sort_values(["position", "attempt"]).reset_index(drop=True)

    none = replay("none")
    first = none.iloc[0]
    assert first["capped"] and first["neural_fallback"] and first["emitted"] == "D" and not first["correct"]
    # the prior had no part in a neural-fallback emission: no prior share, no NCF
    assert np.isnan(first["prior_share"]) and np.isnan(first["ncf"])
    assert not first["prior_capture"] and not first["phantom_agreement"]
    assert list(none["context"]) == ["", "D"]
    assert none.iloc[1]["preceding_status"] == "uncorrected_error"

    immediate = replay("immediate")
    assert list(immediate["emitted"]) == ["D", "B", "A"]
    assert list(immediate["deleted"]) == [True, False, False]
    assert list(immediate["context"]) == ["", "", "B"]
    assert immediate.iloc[0]["neural_fallback"] and not immediate.iloc[1]["neural_fallback"]

    # participant means skip the missing prior share, and the digest says how many rows it skipped
    module = _script()
    summary = module.summarize_stopping({"P2v": none.assign(pass_index=0)})
    assert summary["rules"]["P2v"]["n_prior_share_missing"] == 1
    assert summary["rules"]["P2v"]["prior_share"]["n_participants"] == 1
    assert "neural argmax" in module.DEFINITIONS["neural_fallback"]


def test_secondary_refuses_a_missing_rule_or_calibration_record(tmp_path):
    import dataclasses

    module = _script()
    participants = [f"StudyB:B_0{k}" for k in range(1, 6)]
    digest_path = _toy_stopping_digest(tmp_path / "dynamic_stopping_digest.json", participants, {p: 0.9 for p in participants})
    with pytest.raises(SystemExit, match="no nested choice"):
        module.stopping_from_digest(digest_path, "toy", "toy_prior", ("P1", "P3"))
    digest = json.loads(digest_path.read_text())
    del digest["calibration"]["toy"]
    digest_path.write_text(json.dumps(digest))
    config, targets = _toy_run_config(module, tmp_path, passes=1)
    config = dataclasses.replace(
        config, target_sets=(), static_cells=(("StudyB", "CB"),), stopping_digest=digest_path, stopping_rules=("P1",)
    )
    with pytest.raises(SystemExit, match="calibration"):
        module.run(config, targets=targets, prior_batch_fn=_context_prior)


def test_character_by_source_with_no_native_emissions():
    module = _script()
    participant = "StudyB:B_01"
    records = _records([(participant, letter, "CB", None) for letter in "XYZ"])
    bank = SelectionBank(records, participant, np.random.default_rng(0))
    rows = replay_batch([(participant, "ABAB")], {participant: bank}, _uniform_prior, "none", np.random.default_rng(0), **UNIT)
    assert rows["relabeled"].all()
    split = module.character_by_source(rows)
    assert split["native"]["n_emissions"] == 0 and split["native"]["n_participants"] == 0
    assert split["native"]["accuracy"]["estimate"] is None
    assert split["relabeled"]["n_emissions"] == 4


def test_budget_does_not_count_a_missing_duration_as_zero(tmp_path):
    import dataclasses

    module = _script()
    config, targets = _toy_run_config(module, tmp_path, passes=1)
    module.run(config, targets=targets, prior_batch_fn=_context_prior)
    for path in config.out_dir.glob("rows__*__pass00.parquet"):
        settings = module.read_settings(path)
        settings.pop("seconds")
        module._write_rows(path, pd.read_parquet(path), settings)
    module.run(dataclasses.replace(config, passes=3, budget_hours=100.0), targets=targets, prior_batch_fn=_context_prior)
    assert not list(config.out_dir.glob("rows__*__pass01.parquet"))
    # without a budget the missing duration does not matter
    module.run(dataclasses.replace(config, passes=2), targets=targets, prior_batch_fn=_context_prior)
    assert len(list(config.out_dir.glob("rows__*__pass01.parquet"))) == 2


def test_digest_max_passes_per_prior(tmp_path):
    module = _script()
    config, targets = _toy_run_config(module, tmp_path, passes=3)
    module.run(config, targets=targets, prior_batch_fn=_context_prior)
    capped = module.write_digest(config.out_dir, tmp_path / "d1.json", min_recorded_selections=0, max_passes={"toy_prior": 2})
    assert capped["passes_used"]["fixed"]["toy_prior"]["toy"] == [0, 1]
    assert capped["results"]["conversational"]["toy_prior"]["toy"]["none"]["n_passes"] == 2
    other = module.write_digest(config.out_dir, tmp_path / "d2.json", min_recorded_selections=0, max_passes={"other": 1})
    assert other["passes_used"]["fixed"]["toy_prior"]["toy"] == [0, 1, 2]
    arguments = module.build_parser().parse_args(
        ["digest", "--out-dir", "o", "--digest", "d.json", "--max-passes", "Qwen/Qwen2.5-32B=2"]
    )
    assert module._max_passes(arguments.max_passes) == {"Qwen/Qwen2.5-32B": 2}


def test_static_cells_come_from_the_validity_module():
    from authorship import validity

    assert _script().STATIC_CELLS is validity.STATIC_CELLS


# ---------------------------------------------------------------- interface rule: no space after a space


SPACE = symbol_index(" ")


def _space_after_space_prior(contexts):
    """Near-certain on a space after a space, the context prior elsewhere."""
    rows = _context_prior(contexts)
    for k, context in enumerate(contexts):
        if context.endswith(" "):
            rows[k] = 1e-6
            rows[k, SPACE] = 1.0 - 1e-6 * (N - 1)
    return rows


def _space_draw(signal: float = 3.0, seed: int = 1) -> Draw:
    scores, masks = _flashes(np.random.default_rng(seed), SPACE, signal=signal)
    return Draw(scores=scores, masks=masks, use=np.ones(len(scores), dtype=bool), relabeled=False)


def test_no_space_after_space_renormalises_the_tempered_prior_over_the_other_symbols():
    from authorship.replay import no_space_after_space

    raw = _context_prior(["AB "])[0]
    tempered = apply_temperature(raw, 2.0)
    ruled = no_space_after_space(tempered, "AB ")
    others = np.arange(N) != SPACE
    assert ruled[SPACE] == 0.0 and ruled.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(ruled[others], tempered[others] / tempered[others].sum())
    # the same as the raw prior renormalised over the other 35 symbols at the same temperature
    raw35 = np.where(others, raw, 0.0) / raw[others].sum()
    again = apply_temperature(raw35, 2.0)[others]
    np.testing.assert_allclose(ruled[others], again / again.sum())
    # a context that does not end in a space keeps its prior
    for context in ("AB", ""):
        np.testing.assert_array_equal(no_space_after_space(tempered, context), tempered)


@pytest.mark.parametrize("signal", [3.0, 20.0])
def test_prior_transform_never_emits_a_space_after_a_space(signal):
    from authorship.replay import no_space_after_space

    participant = "StudyB:B_01"

    def replay(transform):
        # the draw for C is evidence for a space; at signal 20 the neural posterior on the space is
        # 1 to machine precision, so only an exact zero in the fused posterior keeps it out
        bank = ScriptedBank({"A": ["A"], "B": ["B"], " ": [" "], "C": [_space_draw(signal)], "D": ["D"]})
        return replay_batch(
            [(participant, "AB CD")], {participant: bank}, _space_after_space_prior, "none", np.random.default_rng(0),
            neural_temperature=1.0, prior_temperature=1.3, prior_transform=transform,
        ).sort_values("position").reset_index(drop=True)

    plain, ruled = replay(None), replay(no_space_after_space)
    assert list(plain["emitted"])[:4] == ["A", "B", " ", " "]  # a double space without the rule
    assert ruled.loc[3, "emitted"] != " " and ruled.loc[3, "context"] == "AB "
    # the prior the row reports is the ruled one: no space, the rest renormalised
    raw = _space_after_space_prior(["AB "])[0]
    expected = no_space_after_space(apply_temperature(raw, 1.3), "AB ")
    assert ruled.loc[3, "p_prior_target"] == pytest.approx(expected[symbol_index("C")])
    assert ruled.loc[3, "p_fused_emitted"] <= 1.0 and ruled.loc[3, "prior_top_p"] == pytest.approx(expected.max())
    # emissions whose context does not end in a space are untouched
    pd.testing.assert_frame_equal(plain.iloc[:3], ruled.iloc[:3])
    # the next context carries the ruled emission
    assert ruled.loc[4, "context"] == "AB " + ruled.loc[3, "emitted"]


def test_prior_transform_is_for_the_fixed_decision_only():
    from authorship.replay import no_space_after_space
    from authorship.sequential import PartialTemperatures

    participant = "StudyF:F_01"
    with pytest.raises(ValueError, match="fixed"):
        replay_batch(
            [(participant, "A")], {participant: ScriptedBank({"A": ["A"]})}, _uniform_prior, "none",
            np.random.default_rng(0), neural_temperature=None, prior_temperature=1.0,
            stopping=StoppingRule(rule="P1", tau=0.9),
            partial_temperatures=PartialTemperatures([{0: 1.0}], {participant: 0}, flashes_per_bin=18),
            prior_transform=no_space_after_space,
        )


# ---------------------------------------------------------------- position split, double spaces, interface-rule sensitivity


def _position_classes(rows: pd.DataFrame) -> pd.Series:
    """Independent recomputation: the class of each emission's intended character in its message."""
    key = ["pass_index", "participant", "message_id"]
    targets = rows.drop_duplicates(key + ["position"]).set_index(key + ["position"])["target"]
    previous = [
        targets.get((p, who, message, position - 1)) if position > 0 else None
        for p, who, message, position in zip(rows["pass_index"], rows["participant"], rows["message_id"], rows["position"])
    ]
    classes = []
    for target, before in zip(rows["target"], previous):
        if target == " ":
            classes.append("space")
        elif before is None or before == " ":
            classes.append("word_start")
        else:
            classes.append("within_word")
    return pd.Series(classes, index=rows.index)


def _space_run(module, tmp_path, passes=2, policies=("none", "immediate")):
    """A toy replay whose prior proposes a second space after a space, against flat neural evidence."""
    config, targets = _toy_run_config(
        module, tmp_path, passes=passes, policies=policies,
        temperatures={"neural": {"toy": 6.0}, "prior": {"toy_prior": 1.0}},
    )
    module.run(config, targets=targets, prior_batch_fn=_space_after_space_prior)
    return config, targets


def _cell_rows(out_dir, policy, decision="fixed"):
    paths = sorted(Path(out_dir).glob(f"rows__conversational__toy_prior__toy__{decision}__{policy}__pass*.parquet"))
    return pd.concat([pd.read_parquet(path) for path in paths], ignore_index=True)


def _mean_of_means(frame, column):
    return frame.groupby("participant")[column].mean().mean()


def test_position_split_double_spaces_and_space_top_from_rows(tmp_path):
    module = _script()
    config, _ = _space_run(module, tmp_path)
    digest = module.write_digest(config.out_dir, tmp_path / "digest.json", min_recorded_selections=0)
    for policy in ("none", "immediate"):
        rows = _cell_rows(config.out_dir, policy)
        classes = _position_classes(rows)
        cell = digest["results"]["conversational"]["toy_prior"]["toy"][policy]
        split = cell["character_by_position"]
        assert set(split) == {"space", "word_start", "within_word", "not_word_start"}
        for name in ("space", "word_start", "within_word", "not_word_start"):
            subset = rows[classes != "word_start"] if name == "not_word_start" else rows[classes == name]
            entry = split[name]
            assert entry["n_emissions"] == len(subset)
            per = subset.groupby("participant")[["correct", "neural_correct", "prior_capture"]].mean()
            assert entry["accuracy"]["estimate"] == pytest.approx(per["correct"].mean())
            assert entry["neural_accuracy"]["estimate"] == pytest.approx(per["neural_correct"].mean())
            assert entry["accuracy_change_from_prior"]["estimate"] == pytest.approx((per["correct"] - per["neural_correct"]).mean())
            assert entry["prior_capture"]["estimate"] == pytest.approx(per["prior_capture"].mean())
            assert {"ci_low", "ci_high", "n_participants"} <= set(entry["accuracy_change_from_prior"])
            assert entry["n_capped"] == int(subset["correction_capped"].sum())
        # error propagation within each position: first attempts after a correct or an uncorrected character
        for name in ("space", "word_start", "within_word"):
            subset = rows[(classes == name) & (rows["attempt"] == 1) & rows["preceding_status"].isin(["correct", "uncorrected_error"])]
            table = subset.groupby(["participant", "preceding_status"])["prior_capture"].mean().unstack()
            propagation = split[name]["error_propagation"]["capture_after_uncorrected_minus_after_correct"]
            if {"correct", "uncorrected_error"} <= set(table.columns) and not table.dropna().empty:
                table = table.dropna()
                assert propagation["estimate"] == pytest.approx((table["uncorrected_error"] - table["correct"]).mean())
            else:
                assert propagation["estimate"] is None
        # double spaces and the prior's space-top rate after a space
        double = (rows["emitted"] == " ") & rows["context"].str.endswith(" ")
        spaces = cell["space_after_space"]
        assert spaces["n_double_space"] == int(double.sum())
        assert spaces["double_space_share"]["estimate"] == pytest.approx(double.groupby(rows["participant"]).mean().mean())
        after = rows[rows["context"].str.endswith(" ")]
        top = after["prior_argmax"] == " "
        assert spaces["n_after_space"] == len(after)
        assert spaces["prior_space_top_after_space"]["estimate"] == pytest.approx(top.groupby(after["participant"]).mean().mean())
        assert spaces["prior_space_top_after_space_pooled"] == pytest.approx(top.mean())
        # native against relabelled: neural accuracy and the change from the prior
        for source, subset in (("native", rows[~rows["relabeled"]]), ("relabeled", rows[rows["relabeled"]])):
            entry = cell["character_by_source"][source]
            per = subset.groupby("participant")[["correct", "neural_correct"]].mean()
            assert entry["neural_accuracy"]["estimate"] == pytest.approx(per["neural_correct"].mean())
            assert entry["accuracy_change_from_prior"]["estimate"] == pytest.approx((per["correct"] - per["neural_correct"]).mean())
    none = digest["results"]["conversational"]["toy_prior"]["toy"]["none"]
    # the toy prior captures word starts with a second space, as the reference prior does
    assert none["space_after_space"]["n_double_space"] > 0
    assert none["character_by_position"]["word_start"]["accuracy_change_from_prior"]["estimate"] < 0
    for key in ("character_by_position", "double_space_share", "prior_space_top_after_space", "secondary_contrasts",
                "backspace", "attempt_cap", "rule_parameters", "sensitivity_no_space_after_space"):
        assert key in digest["definitions"], key


def test_sample_reports_the_passes_of_every_prior(tmp_path):
    module = _script()
    config, targets = _toy_run_config(module, tmp_path, passes=3, policies=("none",))
    module.run(config, targets=targets, prior_batch_fn=_context_prior)
    import dataclasses

    other = dataclasses.replace(config, prior_name="a_prior", temperatures={"neural": {"toy": 1.0}, "prior": {"a_prior": 1.0}})
    module.run(dataclasses.replace(other, passes=2), targets=targets, prior_batch_fn=_context_prior)
    digest = module.write_digest(config.out_dir, tmp_path / "d.json", min_recorded_selections=0)
    # "a_prior" sorts first; the sample is not the first cell's pass count
    assert digest["sample"]["conversational"]["n_passes"] == {"a_prior": 2, "toy_prior": 3}
    assert digest["sample"]["conversational"]["n_participants"] == 5


def test_secondary_states_its_rule_parameters_and_source_split_change(tmp_path):
    import dataclasses

    module = _script()
    participants = [f"StudyB:B_0{k}" for k in range(1, 6)]
    taus = {p: 0.9 for p in participants}
    taus["StudyB:B_01"] = 0.7
    digest_path = _toy_stopping_digest(tmp_path / "dynamic_stopping_digest.json", participants, taus)
    config, targets = _toy_run_config(module, tmp_path, passes=1)
    config = dataclasses.replace(
        config, target_sets=(), static_cells=(("StudyB", "CB"),), stopping_digest=digest_path, stopping_rules=("P1", "P2v")
    )
    module.run(config, targets=targets, prior_batch_fn=_context_prior)
    digest = module.write_digest(config.out_dir, tmp_path / "digest.json", min_recorded_selections=0)
    secondary = digest["secondary"]["toy_prior"]["toy"]["immediate"]
    assert secondary["rule_parameters"]["P1"] == {"tau": {"0.7": 1, "0.9": 4}}
    assert secondary["rule_parameters"]["P2v"] == {"tau": {"0.7": 1, "0.9": 4}, "tau_n": {"0.3": 5}}
    rows = _cell_rows(config.out_dir, "immediate", decision="P1")
    for source, subset in (("native", rows[~rows["relabeled"]]), ("relabeled", rows[rows["relabeled"]])):
        entry = secondary["rules"]["P1"]["character_by_source"][source]
        if subset.empty:
            assert entry["neural_accuracy"]["estimate"] is None
            continue
        per = subset.groupby("participant")[["correct", "neural_correct"]].mean()
        assert entry["neural_accuracy"]["estimate"] == pytest.approx(per["neural_correct"].mean())
        assert entry["accuracy_change_from_prior"]["estimate"] == pytest.approx((per["correct"] - per["neural_correct"]).mean())


def _rule_inputs(module, config, targets, scorer=True):
    scorers = {"toy_prior": (lambda: (_space_after_space_prior, {}))} if scorer else {}
    return module.RuleSensitivityInputs(
        prior_caches={"toy_prior": [config.out_dir / "prior_cache__toy_prior.parquet"]},
        targets=targets,
        scorers=scorers,
    )


def test_no_space_after_space_sensitivity_closed_loop(tmp_path):
    module = _script()
    config, targets = _space_run(module, tmp_path)
    digest = module.write_digest(
        config.out_dir, tmp_path / "digest.json", min_recorded_selections=0, rule_inputs=_rule_inputs(module, config, targets)
    )
    block = digest["sensitivity_no_space_after_space"]
    assert block["target_set"] == "conversational" and block["policies"] == ["none", "immediate"]
    for policy in ("none", "immediate"):
        cell = block["toy_prior"]["toy"][policy]
        assert cell["reported"] == "closed_loop"
        closed = cell["closed_loop"]
        assert closed["available"] and closed["reproduces_stored_rows"]
        assert closed["n_rows_compared"] == len(_cell_rows(config.out_dir, policy))
        # the primary beside it is the stored cell
        primary = digest["results"]["conversational"]["toy_prior"]["toy"][policy]
        assert cell["primary"]["accuracy_change_from_prior"] == primary["character"]["accuracy_change_from_prior"]
        assert cell["primary"]["delivered_exactly"] == primary["message"]["delivered_exactly"]
        assert cell["primary"]["by_position"]["word_start"]["accuracy_change_from_prior"] == (
            primary["character_by_position"]["word_start"]["accuracy_change_from_prior"]
        )
        assert cell["primary"]["double_space_share"] == primary["space_after_space"]["double_space_share"]
        ruled = closed["summary"]
        assert ruled["n_double_space"] == 0 and ruled["double_space_share"]["estimate"] == 0.0
        for key in ("accuracy", "accuracy_change_from_prior", "delivered_exactly", "by_position", "selections_per_message"):
            assert key in ruled
        contrast = closed["rule_minus_primary"]
        assert contrast["word_start_accuracy_change_from_prior"]["estimate"] > 0
        assert contrast["double_space_share"]["estimate"] < 0
        assert cell["open_loop_stored_rows"]["reproduces_stored_values"]
        assert cell["open_loop_stored_rows"]["summary"]["n_double_space"] == 0
    # the closed loop reaches contexts the stored cache lacks; the CPU scorer supplies them
    assert block["toy_prior"]["toy"]["none"]["closed_loop"]["n_contexts_beyond_stored_cache"] > 0
    assert "open-loop" in digest["definitions"]["sensitivity_no_space_after_space"]


def test_no_space_after_space_open_loop_when_the_cache_lacks_a_context(tmp_path):
    module = _script()
    config, targets = _space_run(module, tmp_path, passes=1)
    digest = module.write_digest(
        config.out_dir, tmp_path / "digest.json", min_recorded_selections=0,
        rule_inputs=_rule_inputs(module, config, targets, scorer=False),
    )
    for policy in ("none", "immediate"):
        cell = digest["sensitivity_no_space_after_space"]["toy_prior"]["toy"][policy]
        assert cell["reported"] == "open_loop_stored_rows"
        assert not cell["closed_loop"]["available"] and "cache" in cell["closed_loop"]["reason"]
        opened = cell["open_loop_stored_rows"]
        assert opened["reproduces_stored_values"] and opened["max_abs_difference"] <= 1e-12
        assert opened["summary"]["n_double_space"] == 0
        assert opened["n_emissions_changed"] > 0
        assert 0.0 <= opened["share_after_a_changed_character"] <= 1.0
    none = digest["sensitivity_no_space_after_space"]["toy_prior"]["toy"]["none"]["open_loop_stored_rows"]
    rows = _cell_rows(config.out_dir, "none")
    # open loop under no correction: one emission per stored emission, each with its own stored context
    assert none["summary"]["n_emissions"] == len(rows)
    assert none["n_emissions_changed"] == int(((rows["emitted"] == " ") & rows["context"].str.endswith(" ")).sum())


def test_open_loop_refusion_of_closed_loop_rows_returns_them(tmp_path):
    """Under no correction each closed-loop row's context is its own, so re-fusing the closed-loop
    rows on their stored contexts must give them back: the two versions apply one rule."""
    from authorship.replay import no_space_after_space

    module = _script()
    config, targets = _space_run(module, tmp_path, passes=1, policies=("none",))
    settings = module.read_settings(next(config.out_dir.glob("rows__*__none__pass00.parquet")))
    records = module._read_records(config.decoders["toy"])
    assigned = module.assign("conversational", targets["conversational"], settings["participants"], settings["characters_per_participant"])
    closed = module._replay_cell(
        assigned=assigned, records=records, target_set="conversational", policy="none", pass_index=0,
        cache=PriorCache(_space_after_space_prior), neural_temperature=settings["neural_temperature"],
        prior_temperature=settings["prior_temperature"], max_attempts=settings["max_attempts"],
        prior_transform=no_space_after_space,
    )
    cache = {context: row for context, row in zip(closed["context"], _space_after_space_prior(list(closed["context"])))}
    refused = module.refuse_rows(
        closed, records, neural_temperature=settings["neural_temperature"],
        prior_temperature=settings["prior_temperature"], cache=cache, transform=no_space_after_space,
    )
    for column in module.REFUSED_COLUMNS:
        if pd.api.types.is_float_dtype(closed[column]):
            np.testing.assert_allclose(refused[column].to_numpy(float), closed[column].to_numpy(float), rtol=0, atol=1e-12)
        else:
            assert refused[column].tolist() == closed[column].tolist(), column


def test_no_space_after_space_refuses_rows_the_replay_does_not_reproduce(tmp_path):
    module = _script()
    config, targets = _space_run(module, tmp_path, passes=1, policies=("none",))
    path = next(config.out_dir.glob("rows__*__none__pass00.parquet"))
    settings = module.read_settings(path)
    rows = pd.read_parquet(path)
    rows.loc[0, "emitted"] = "Q" if rows.loc[0, "emitted"] != "Q" else "R"
    module._write_rows(path, rows, settings)
    with pytest.raises(SystemExit, match="reproduce"):
        module.write_digest(
            config.out_dir, tmp_path / "digest.json", min_recorded_selections=0, rule_inputs=_rule_inputs(module, config, targets)
        )


def test_digest_cli_reads_prior_caches_and_a_bare_max_passes(tmp_path):
    module = _script()
    parser = module.build_parser()
    arguments = parser.parse_args(
        ["digest", "--out-dir", "o", "--digest", "d.json", "--max-passes", "2",
         "--prior-cache", "Qwen/Qwen2.5-32B=a/c1.parquet", "--prior-cache", "Qwen/Qwen2.5-32B=b/c2.parquet",
         "--prior-cache", "ngram5_kn=a/c3.parquet", "--corpora", "corp"]
    )
    # a bare N applies to every prior
    assert module._max_passes(arguments.max_passes) == {"*": 2}
    assert module._prior_caches(arguments.prior_cache) == {
        "Qwen/Qwen2.5-32B": [Path("a/c1.parquet"), Path("b/c2.parquet")], "ngram5_kn": [Path("a/c3.parquet")]
    }
    assert arguments.corpora == Path("corp")
    config, targets = _toy_run_config(module, tmp_path, passes=3, policies=("none",))
    module.run(config, targets=targets, prior_batch_fn=_context_prior)
    digest = module.write_digest(config.out_dir, tmp_path / "d.json", min_recorded_selections=0, max_passes={"*": 1})
    assert digest["passes_used"]["fixed"]["toy_prior"]["toy"] == [0]
    assert "sensitivity_no_space_after_space" not in digest  # no prior cache given


def test_prior_cache_is_saved_before_the_rows_and_checkpointed_after_600_seconds(tmp_path, monkeypatch):
    import types

    module = _script()
    assert module.CACHE_CHECKPOINT_SECONDS == 600

    def run_with_clock(step, folder):
        config, targets = _toy_run_config(module, tmp_path / folder, passes=1, policies=("none",))
        cache_path = config.out_dir / "prior_cache__toy_prior.parquet"
        events = []
        real_save, real_write = module.save_prior_cache, module._write_rows

        def save(path, cache, meta):
            events.append("cache")
            real_save(path, cache, meta)

        def write(path, rows, settings):
            # every context of the rows is already in the saved cache when the rows are written
            assert set(rows["context"]) <= set(module.load_prior_cache(cache_path, config.prior_meta))
            events.append("rows")
            real_write(path, rows, settings)

        clock = {"t": 0.0}

        def now():
            clock["t"] += step
            return clock["t"]

        monkeypatch.setattr(module, "save_prior_cache", save)
        monkeypatch.setattr(module, "_write_rows", write)
        monkeypatch.setattr(module, "time", types.SimpleNamespace(time=now))
        module.run(config, targets=targets, prior_batch_fn=_context_prior)
        monkeypatch.undo()
        return events

    # a clock frozen in place: one save per cell, right before its rows
    assert run_with_clock(0.0, "frozen") == ["cache", "rows"]
    # a clock that passes 600 s between readings: the cache is also saved during the cell
    events = run_with_clock(700.0, "moving")
    assert events.count("rows") == 1 and events[-2:] == ["cache", "rows"]
    assert events.count("cache") > 2


def test_open_loop_counts_a_character_as_changed_only_when_its_delivered_symbol_changes():
    module = _script()
    participant = "StudyB:B_01"

    def row(position, attempt, target, emitted, context, final, capped=False):
        return {
            "pass_index": 0, "participant": participant, "message_id": "m", "position": position, "attempt": attempt,
            "target": target, "emitted": emitted, "correct": emitted == target, "context": context, "final": final,
            "deleted": not final, "selections": 1 if final else 2, "correction_capped": capped,
            "preceding_status": "first" if position == 0 else "correct",
        }

    # "A BC" typed under immediate correction: B's first attempt was a second space, its second B
    stored = pd.DataFrame([
        row(0, 1, "A", "A", "", True), row(1, 1, " ", " ", "A", True),
        row(2, 1, "B", " ", "A ", False), row(2, 2, "B", "B", "A ", True), row(3, 1, "C", "C", "A B", True),
    ])
    refused = stored.copy()
    refused.loc[2, ["emitted", "correct"]] = ["B", True]  # the rule turns the second space into B
    opened, counts = module.open_loop_rows(stored, refused, "immediate")
    assert counts["n_emissions_changed"] == 1
    # B is still delivered as B, one attempt earlier: no character is delivered differently
    assert counts["n_characters_delivered_differently"] == 0 and counts["n_emissions_after_a_changed_character"] == 0
    assert opened["attempt"].tolist() == [1, 1, 1, 1] and opened["final"].all()
    assert opened["selections"].sum() == 4 and opened.loc[3, "preceding_status"] == "correct"


# ---------------------------------------------------------------- word-boundary-aware reference prior (sensitivity)


def _word_boundary_prior_fn(contexts):
    """The toy prior under a word-boundary rule: after a space it favours letters and all but rules
    out a second space; every other context gets exactly the primary toy prior."""
    rows = _space_after_space_prior(contexts)
    for k, context in enumerate(contexts):
        if context.endswith(" "):
            weights = np.ones(N)
            weights[SPACE] = 1e-6
            weights[symbol_index("H")] += 5.0
            weights[symbol_index("T")] += 5.0
            rows[k] = weights / weights.sum()
    return rows


def _word_boundary_runs(module, tmp_path, **changes):
    """A primary toy replay (fixed cells and the secondary) and the same replay under the
    word-boundary prior, seeded with the primary's cache."""
    import dataclasses

    participants = [f"StudyB:B_0{k}" for k in range(1, 6)]
    digest_path = _toy_stopping_digest(tmp_path / "dynamic_stopping_digest.json", participants, {p: 0.9 for p in participants})
    primary, targets = _toy_run_config(
        module, tmp_path / "primary", passes=2, policies=("none", "immediate"),
        temperatures={"neural": {"toy": 6.0}, "prior": {"toy_prior": 1.0}}, prior_meta={"prior": "toy_prior"},
        static_cells=(("StudyB", "CB"),), stopping_digest=digest_path, stopping_rules=("P1", "P2v"),
    )
    module.run(primary, targets=targets, prior_batch_fn=_space_after_space_prior)
    aware = dataclasses.replace(
        primary,
        out_dir=tmp_path / "aware" / "out",
        prior_meta={"prior": "toy_prior", "word_boundary_aware": True},
        seed_prior_caches=(primary.out_dir / "prior_cache__toy_prior.parquet",),
        **changes,
    )
    asked = RecordingPrior(_word_boundary_prior_fn)
    module.run(aware, targets=targets, prior_batch_fn=asked)
    return primary, aware, targets, asked


def test_reference_prior_meta_names_the_word_boundary_rule_only_when_it_is_used():
    module = _script()
    plain = module.reference_prior_meta("Qwen/Qwen2.5-32B", "abc", "mps", "float16")
    # the default is the meta the stored caches and rows carry, unchanged
    assert plain == {"prior": "Qwen/Qwen2.5-32B", "checkpoint_revision": "abc", "device": "mps", "dtype": "float16"}
    assert module.reference_prior_meta("Qwen/Qwen2.5-32B", "abc", "mps", "float16", word_boundary_aware=True) == dict(
        plain, word_boundary_aware=True
    )


def test_seed_prior_cache_keeps_only_contexts_without_a_trailing_space(tmp_path):
    module = _script()
    base = {"prior": "toy_prior"}
    cache = PriorCache(_context_prior)
    cache(["", "H", "H ", "HE  ", "HE"])
    path = tmp_path / "a.parquet"
    module.save_prior_cache(path, cache, base)
    aware = dict(base, word_boundary_aware=True)
    seeded = module.seed_prior_cache([path], aware)
    assert sorted(seeded) == ["", "H", "HE"]
    for context, row in seeded.items():
        np.testing.assert_array_equal(row, cache.cache[context])
    # without the rule every context is reusable
    assert sorted(module.seed_prior_cache([path], base)) == sorted(cache.cache)
    with pytest.raises(SystemExit):
        module.seed_prior_cache([path], {"prior": "other", "word_boundary_aware": True})
    other = PriorCache(_uniform_prior)
    other(["H"])
    module.save_prior_cache(tmp_path / "b.parquet", other, base)
    with pytest.raises(SystemExit, match="disagree"):
        module.seed_prior_cache([path, tmp_path / "b.parquet"], aware)


def test_word_boundary_run_reuses_the_primary_cache_for_contexts_without_a_trailing_space(tmp_path):
    module = _script()
    primary, aware, _, asked = _word_boundary_runs(module, tmp_path)
    primary_cache = module.load_prior_cache(primary.out_dir / "prior_cache__toy_prior.parquet", primary.prior_meta)
    requested = {context for call in asked.calls for context in call}
    seeded = {context for context in primary_cache if not context.endswith(" ")}
    assert any(context.endswith(" ") for context in requested)
    assert not requested & seeded, "a context the primary scored without a trailing space is never rescored"
    stored = module.load_prior_cache(aware.out_dir / "prior_cache__toy_prior.parquet", aware.prior_meta)
    for context in seeded:
        np.testing.assert_array_equal(stored[context], primary_cache[context])
    for context, row in stored.items():
        np.testing.assert_array_equal(row, _word_boundary_prior_fn([context])[0])
    # the same cells, the same messages, the rule named in the settings
    names = sorted(path.name for path in aware.out_dir.glob("rows__*.parquet"))
    assert names == sorted(path.name for path in primary.out_dir.glob("rows__*.parquet"))
    for name in names:
        rule, plain = module.read_settings(aware.out_dir / name), module.read_settings(primary.out_dir / name)
        assert rule["prior_meta"] == {"prior": "toy_prior", "word_boundary_aware": True}
        assert rule["assignment_sha256"] == plain["assignment_sha256"]
    # until a message first meets a context ending in a space, the rule's rows are the primary's
    rule_rows, plain_rows = _cell_rows(aware.out_dir, "none"), _cell_rows(primary.out_dir, "none")
    key = ["pass_index", "participant", "message_id", "position"]
    merged = rule_rows.merge(plain_rows, on=key, suffixes=("", "_plain"))
    first_space = merged[merged["context"].str.endswith(" ")].groupby(key[:3])["position"].min().rename("_first")
    before = merged.join(first_space, on=key[:3])
    before = before[before["_first"].isna() | (before["position"] < before["_first"])]
    assert len(before) and (before["emitted"] == before["emitted_plain"]).all()
    assert (before["p_prior_target"] == before["p_prior_target_plain"]).all()


def test_check_unchanged_scoring_compares_contexts_without_a_trailing_space(tmp_path):
    module = _script()
    contexts = ["", "H", "HE", "HEL", "H ", "HE  ", "AT", "AT T"]
    reference = dict(zip(contexts, _context_prior(contexts)))
    report = module.check_unchanged_scoring(_context_prior, {"cache": reference}, n_per_reference=50, seed=0)
    entry = report["references"]["cache"]
    assert report["passed"] is True
    assert entry["n_compared"] == 6 and entry["n_identical"] == 6 and entry["max_abs_difference"] == 0.0
    assert entry["n_ending_in_space_not_sampled"] == 2
    assert not any(context.endswith(" ") for context in entry["contexts"])
    assert entry["top_symbol_agreement"] == 6

    def shifted(batch):
        rows = _context_prior(batch)
        for k, context in enumerate(batch):
            if context == "HEL":
                rows[k] = np.roll(rows[k], 1)
        return rows

    failed = module.check_unchanged_scoring(shifted, {"cache": reference}, n_per_reference=50, seed=0)
    assert failed["passed"] is False and failed["references"]["cache"]["n_identical"] == 5
    assert failed["references"]["cache"]["max_abs_difference"] > 0
    # a sample smaller than the reference is seeded and leaves out contexts ending in a space
    small = module.check_unchanged_scoring(_context_prior, {"cache": reference}, n_per_reference=3, seed=0)
    assert small["references"]["cache"]["n_compared"] == 3
    assert small == module.check_unchanged_scoring(_context_prior, {"cache": reference}, n_per_reference=3, seed=0)


def test_word_boundary_rule_is_for_the_reference_prior_only(tmp_path):
    module = _script()
    arguments = module.build_parser().parse_args(
        ["run", "--decoder", "toy=x.parquet", "--prior", "reference", "--word-boundary-aware", "--passes", "2",
         "--seed-prior-cache", "a.parquet", "--seed-prior-cache", "b.parquet", "--check-against", "a.parquet",
         "--check-sample", "50", "--out-dir", "o"]
    )
    assert arguments.word_boundary_aware is True
    assert arguments.seed_prior_cache == [Path("a.parquet"), Path("b.parquet")]
    assert arguments.check_against == [Path("a.parquet")] and arguments.check_sample == 50
    assert module.build_parser().parse_args(
        ["run", "--decoder", "toy=x.parquet", "--prior", "reference", "--passes", "2", "--out-dir", "o"]
    ).word_boundary_aware is False
    with pytest.raises(SystemExit, match="reference prior"):
        module.main(["run", "--decoder", "toy=x.parquet", "--prior", "ngram5_kn", "--word-boundary-aware",
                     "--passes", "1", "--t-neural", "1", "--t-prior", "1", "--out-dir", str(tmp_path / "o")])


def test_digest_word_boundary_block_mirrors_the_primary_and_contrasts_with_it(tmp_path):
    module = _script()
    primary, aware, targets, _ = _word_boundary_runs(module, tmp_path)
    (aware.out_dir / "unchanged_scoring_check.json").write_text(json.dumps({"passed": True, "references": {}}))
    rule_inputs = _rule_inputs(module, primary, targets)
    plain = module.write_digest(primary.out_dir, tmp_path / "plain.json", min_recorded_selections=0, rule_inputs=rule_inputs)
    extended = module.write_digest(
        primary.out_dir, tmp_path / "extended.json", min_recorded_selections=0, rule_inputs=rule_inputs,
        word_boundary_dir=aware.out_dir,
    )
    # every existing value is unchanged; the block is the only addition
    assert set(extended) == set(plain) | {"word_boundary_aware"}
    assert {k: v for k, v in extended.items() if k not in ("created", "word_boundary_aware")} == {
        k: v for k, v in plain.items() if k != "created"
    }
    block = extended["word_boundary_aware"]
    assert block["prior"] == "toy_prior" and block["unchanged_scoring_check"]["passed"] is True
    assert block["passes_used"] == {"fixed": {"toy_prior": {"toy": [0, 1]}}, "secondary": {"toy_prior": {"toy": [0, 1]}}}

    # the block mirrors the primary summaries, computed from the rule's rows
    rows, plain_rows = _cell_rows(aware.out_dir, "none"), _cell_rows(primary.out_dir, "none")
    cell = block["results"]["conversational"]["toy_prior"]["toy"]["none"]
    assert set(cell) == set(extended["results"]["conversational"]["toy_prior"]["toy"]["none"])
    assert cell["character"]["accuracy"]["estimate"] == pytest.approx(_mean_of_means(rows, "correct"))
    double = lambda frame: ((frame["emitted"] == " ") & frame["context"].str.endswith(" ")).astype(float)
    assert cell["space_after_space"]["n_double_space"] == int(double(rows).sum())
    assert int(double(plain_rows).sum()) > int(double(rows).sum())  # the toy rule removes double spaces
    assert set(block["secondary"]["toy_prior"]["toy"]["immediate"]["rules"]) == {"P1", "P2v"}
    assert block["sample"]["conversational"]["n_passes"] == {"toy_prior": 2}

    # contrasts: the rule minus the primary, paired by participant
    contrast = block["contrast_with_primary"]["results"]["conversational"]["toy_prior"]["toy"]["none"]
    by = lambda frame, values: values.groupby(frame["participant"]).mean()
    expected = (by(rows, rows["correct"].astype(float)) - by(plain_rows, plain_rows["correct"].astype(float))).mean()
    assert contrast["accuracy"]["estimate"] == pytest.approx(expected)
    assert contrast["double_space_share"]["estimate"] == pytest.approx(
        (by(rows, double(rows)) - by(plain_rows, double(plain_rows))).mean()
    )
    starts, plain_starts = rows[_position_classes(rows) == "word_start"], plain_rows[_position_classes(plain_rows) == "word_start"]
    change = lambda frame: by(frame, frame["correct"].astype(float)) - by(frame, frame["neural_correct"].astype(float))
    assert contrast["word_start_accuracy_change_from_prior"]["estimate"] == pytest.approx(
        (change(starts) - change(plain_starts)).mean()
    )
    messages, plain_messages = module.message_table(rows), module.message_table(plain_rows)
    assert contrast["delivered_exactly"]["estimate"] == pytest.approx(
        (by(messages, messages["delivered_exactly"].astype(float)) - by(plain_messages, plain_messages["delivered_exactly"].astype(float))).mean()
    )
    assert {"any_prior_decided", "prior_capture", "capture_after_uncorrected_minus_after_correct"} <= set(contrast)

    secondary = block["contrast_with_primary"]["secondary"]["toy_prior"]["toy"]["immediate"]
    rule_p1, plain_p1 = _cell_rows(aware.out_dir, "immediate", "P1"), _cell_rows(primary.out_dir, "immediate", "P1")
    assert secondary["rules"]["P1"]["accuracy"]["estimate"] == pytest.approx(
        (by(rule_p1, rule_p1["correct"].astype(float)) - by(plain_p1, plain_p1["correct"].astype(float))).mean()
    )
    rule_p2v, plain_p2v = _cell_rows(aware.out_dir, "immediate", "P2v"), _cell_rows(primary.out_dir, "immediate", "P2v")
    acc = lambda frame: by(frame, frame["correct"].astype(float))
    assert secondary["contrasts"]["P2v_minus_P1"]["accuracy"]["estimate"] == pytest.approx(
        ((acc(rule_p2v) - acc(rule_p1)) - (acc(plain_p2v) - acc(plain_p1))).mean()
    )
    # the contexts the rule scored, and its agreement with the primary caches elsewhere
    contexts = block["contexts"]
    assert contexts["n_distinct_ending_in_space"] == len({c for c in pd.concat(
        [pd.read_parquet(p, columns=["context"]) for p in aware.out_dir.glob("rows__*.parquet")])["context"] if c.endswith(" ")})
    assert contexts["not_ending_in_space_equal_to_primary_cache"] is True


def test_digest_refuses_word_boundary_cells_that_type_other_messages(tmp_path):
    module = _script()
    primary, aware, _, _ = _word_boundary_runs(module, tmp_path, characters_per_participant=14)
    with pytest.raises(SystemExit, match="other messages|other settings"):
        module.write_digest(primary.out_dir, tmp_path / "d.json", min_recorded_selections=0, word_boundary_dir=aware.out_dir)


# ---------------------------------------------------------------- neural-only stopping (P0) in the secondary


def _toy_p0_digest(path, participants, tau=0.9):
    """A dynamic-stopping digest with the neural-only rule P0 beside P1, P2v and P3v."""
    extras = {"P0": {}, "P1": {}, "P2v": {"tau_n": 0.3}, "P3v": {}}
    choices = {
        rule: {"by_participant": {p: {"fold": k % 5, "cell": 0, "tau": tau, **extra} for k, p in enumerate(participants)}}
        for rule, extra in extras.items()
    }
    digest = {
        "code_sha": "toy",
        "nested": {"toy": {"toy_prior": {"choices_true_context": choices}}},
        "calibration": {
            "toy": {
                "flashes_per_bin": 18,
                "fold_temperatures_by_bin": [[1.0, 1.0, 1.0] for _ in range(5)],
                "fold_of_participant": {p: k % 5 for k, p in enumerate(participants)},
            }
        },
    }
    path.write_text(json.dumps(digest))
    return path


def _p0_runs(module, tmp_path, passes=2, **neural_only_changes):
    """The secondary with P1, P2v and P3v on a context-dependent prior (``primary``), and P0 run neural-only
    (``neural``) with the primary's cache as the check prior."""
    import dataclasses

    participants = [f"StudyB:B_0{k}" for k in range(1, 6)]
    digest_path = _toy_p0_digest(tmp_path / "dynamic_stopping_digest.json", participants)
    config, targets = _toy_run_config(module, tmp_path / "primary", passes=passes)
    primary = dataclasses.replace(
        config, target_sets=(), static_cells=(("StudyB", "CB"),), stopping_digest=digest_path,
        stopping_rules=("P1", "P2v", "P3v"),
    )
    module.run(primary, targets=targets, prior_batch_fn=_context_prior)
    placeholder, meta = module.neural_only_prior_batch_fn("toy_prior")
    neural = dataclasses.replace(
        primary,
        out_dir=tmp_path / "neural" / "out",
        stopping_rules=("P0",),
        neural_only=True,
        prior_meta=meta,
        neural_only_check_caches=(primary.out_dir / "prior_cache__toy_prior.parquet",),
    )
    neural = dataclasses.replace(neural, **neural_only_changes)
    module.run(neural, targets=targets, prior_batch_fn=placeholder)
    return primary, neural, targets, placeholder


def test_neural_only_run_writes_p0_cells_without_scoring_a_context(tmp_path):
    import dataclasses

    module = _script()
    primary, neural, targets, placeholder = _p0_runs(module, tmp_path)
    names = sorted(path.name for path in neural.out_dir.glob("rows__*.parquet"))
    assert names == [f"rows__conversational__toy_prior__toy__P0__immediate__pass0{k}.parquet" for k in (0, 1)]
    # no prior cache is written for a placeholder prior
    assert not list(neural.out_dir.glob("prior_cache__*"))
    settings = module.read_settings(neural.out_dir / names[0])
    assert settings["prior_meta"]["neural_only"] and settings["prior_contexts_scored"] == 0
    assert settings["stopping_rule"]["by_participant"]["StudyB:B_01"] == {"fold": 0, "cell": 0, "tau": 0.9}
    # the placeholder is uniform
    assert np.array_equal(placeholder(["", "AB "]), np.full((2, N), 1.0 / N))

    rows = pd.concat([pd.read_parquet(neural.out_dir / name) for name in names], ignore_index=True)
    assert set(rows["decision"]) == {"P0"}
    assert not rows["phantom_agreement"].any() and not rows["prior_capture"].any()
    assert not rows["prior_hastened"].any() and not rows["neural_fallback"].any()
    assert (rows["emitted"] == rows["neural_argmax"]).all()
    assert np.allclose(rows["prior_top_p"], 1.0 / N)

    # P0 run in an ordinary run on the context-dependent prior gives the same rows, row for row
    ordinary = dataclasses.replace(
        primary, out_dir=tmp_path / "ordinary" / "out", stopping_rules=("P0",)
    )
    module.run(ordinary, targets=targets, prior_batch_fn=_context_prior)
    for name in names:
        pd.testing.assert_frame_equal(pd.read_parquet(neural.out_dir / name), pd.read_parquet(ordinary.out_dir / name), check_exact=True)

    # every pass was replayed again with the cached prior and found identical
    checks = json.loads((neural.out_dir / "neural_only_checks__toy_prior.json").read_text())
    assert set(checks["passes"]) == {name[: -len(".parquet")] for name in names}
    for entry in checks["passes"].values():
        assert entry["identical"] is True and entry["n_rows"] > 0
        assert entry["n_contexts_from_cache"] > 0
    assert checks["check_prior"]["caches"][0]["sha256"] == module.file_sha256(neural.neural_only_check_caches[0])


def test_neural_only_check_refuses_a_rule_that_reads_the_prior(tmp_path, monkeypatch):
    module = _script()
    original = module._rule

    def p0_reading_the_prior(name, parameters):
        rule = original(name, parameters)
        return rule._replace(rule="P1") if name == "P0" else rule

    monkeypatch.setattr(module, "_rule", p0_reading_the_prior)
    with pytest.raises(SystemExit, match="depend on the prior"):
        _p0_runs(module, tmp_path, passes=1)


def test_neural_only_run_refuses_fixed_cells_other_rules_and_missing_checks(tmp_path):
    import dataclasses

    module = _script()
    participants = [f"StudyB:B_0{k}" for k in range(1, 6)]
    digest_path = _toy_p0_digest(tmp_path / "dynamic_stopping_digest.json", participants)
    config, targets = _toy_run_config(module, tmp_path, passes=1)
    placeholder, meta = module.neural_only_prior_batch_fn("toy_prior")
    neural = dataclasses.replace(
        config, target_sets=(), static_cells=(("StudyB", "CB"),), stopping_digest=digest_path,
        stopping_rules=("P0",), neural_only=True, prior_meta=meta,
    )
    with pytest.raises(SystemExit, match="check"):
        module.run(neural, targets=targets, prior_batch_fn=placeholder)  # no check cache
    cache = tmp_path / "prior_cache__toy_prior.parquet"
    module.save_prior_cache(cache, module.PriorCache(_context_prior, initial={"": _context_prior([""])[0]}), {})
    neural = dataclasses.replace(neural, neural_only_check_caches=(cache,))
    with pytest.raises(SystemExit, match="P0"):
        module.run(dataclasses.replace(neural, stopping_rules=("P0", "P1")), targets=targets, prior_batch_fn=placeholder)
    with pytest.raises(SystemExit, match="fixed"):
        module.run(dataclasses.replace(neural, target_sets=("conversational",)), targets=targets, prior_batch_fn=placeholder)


def test_neural_only_run_reproduces_stored_secondary_passes_first(tmp_path):
    import dataclasses

    module = _script()
    stored = [f"rows__conversational__toy_prior__toy__{rule}__immediate__pass00.parquet" for rule in ("P1", "P3v")]
    primary, neural, targets, placeholder = _p0_runs(module, tmp_path, passes=1)
    module.run(
        dataclasses.replace(neural, out_dir=tmp_path / "again", reproduce_stored=tuple(primary.out_dir / name for name in stored)),
        targets=targets, prior_batch_fn=placeholder,
    )
    checks = json.loads((tmp_path / "again" / "neural_only_checks__toy_prior.json").read_text())
    for name in stored:
        entry = checks["reproduced_stored"][name]
        assert entry["identical"] is True and entry["n_rows"] == len(pd.read_parquet(primary.out_dir / name))
        assert entry["sha256"] == module.file_sha256(primary.out_dir / name)

    # a cache that does not hold the priors the stored rows were scored with is refused
    altered = tmp_path / "altered" / "prior_cache__toy_prior.parquet"
    altered.parent.mkdir()
    contexts = list(module.load_prior_cache(primary.out_dir / "prior_cache__toy_prior.parquet", {}))
    module.save_prior_cache(altered, module.PriorCache(_uniform_prior, initial=dict(zip(contexts, _uniform_prior(contexts)))), {})
    with pytest.raises(SystemExit, match="does not reproduce"):
        module.run(
            dataclasses.replace(
                neural, out_dir=tmp_path / "refused", neural_only_check_caches=(altered,),
                reproduce_stored=(primary.out_dir / stored[0],),
            ),
            targets=targets, prior_batch_fn=placeholder,
        )


def test_secondary_contrasts_against_neural_only_stopping(tmp_path):
    module = _script()
    primary, neural, _, _ = _p0_runs(module, tmp_path)
    before = module.write_digest(primary.out_dir, tmp_path / "before.json", min_recorded_selections=0)
    joined = tmp_path / "joined"
    joined.mkdir()
    for folder in (primary.out_dir, neural.out_dir):
        for path in folder.glob("rows__*.parquet"):
            (joined / path.name).symlink_to(path)
    after = module.write_digest(joined, tmp_path / "after.json", min_recorded_selections=0)

    # every value of the digest without P0 is unchanged
    def leaves(node, prefix=()):
        if isinstance(node, dict):
            for key, value in node.items():
                yield from leaves(value, prefix + (key,))
        elif isinstance(node, list):
            for index, value in enumerate(node):
                yield from leaves(value, prefix + (index,))
        else:
            yield prefix, node

    def at(node, path):
        for key in path:
            node = node[key]
        return node

    for path, value in leaves(before):
        if path in (("created",),):
            continue
        assert at(after, path) == value, path

    secondary = after["secondary"]["toy_prior"]["toy"]["immediate"]
    assert "P0" in secondary["rules"] and "P0" in secondary["rule_parameters"]
    assert {"P0_minus_P1", "P2v_minus_P0", "P3v_minus_P0"} <= set(secondary["contrasts"])
    assert not {"P1a_minus_P0", "P4v_minus_P0", "P1_minus_P0"} & set(secondary["contrasts"])
    rows = {rule: _cell_rows(folder, "immediate", rule) for folder, rules in ((neural.out_dir, ("P0",)), (primary.out_dir, ("P1", "P2v", "P3v"))) for rule in rules}
    per = {rule: frame.groupby("participant")["correct"].mean() for rule, frame in rows.items()}
    for name, (rule, base) in {"P0_minus_P1": ("P0", "P1"), "P2v_minus_P0": ("P2v", "P0"), "P3v_minus_P0": ("P3v", "P0")}.items():
        assert secondary["contrasts"][name]["accuracy"]["estimate"] == pytest.approx((per[rule] - per[base]).mean())
        flashes = {r: rows[r].groupby("participant")["n_flashes"].mean() for r in (rule, base)}
        assert secondary["contrasts"][name]["n_flashes"]["estimate"] == pytest.approx((flashes[rule] - flashes[base]).mean())
    assert secondary["rules"]["P0"]["prior_capture"]["estimate"] == 0.0
    assert secondary["rules"]["P0"]["phantom_agreement"]["estimate"] == 0.0
    assert "P0" in after["sensitivity_min_selections"]["secondary"]["toy_prior"]["toy"]["immediate"]["rules"]
    assert "neural-only" in after["definitions"]["secondary_contrasts"]


def test_cli_neural_only_never_loads_the_prior(tmp_path, monkeypatch):
    module = _script()

    def refuse(*args, **kwargs):
        raise AssertionError("the prior must not be loaded for a neural-only run")

    monkeypatch.setattr(module, "reference_prior_batch_fn", refuse)
    monkeypatch.setattr(module, "ngram_prior_batch_fn", refuse)
    seen = {}
    monkeypatch.setattr(module, "run", lambda config, targets, prior_batch_fn: seen.update(config=config, fn=prior_batch_fn))
    monkeypatch.setattr(module, "load_targets", lambda corpora, digits, sets: ({"conversational": []}, {}))
    temperatures = tmp_path / "t.json"
    temperatures.write_text(json.dumps({"neural": {"swlda8": 2.0}, "prior": {"Qwen/Qwen2.5-32B": 2.4}}))
    base = [
        "run", "--decoder", "swlda8=flash.parquet", "--prior", "reference", "--temperatures", str(temperatures),
        "--secondary-only", "--stopping-digest", "d.json", "--passes", "2", "--out-dir", str(tmp_path / "o"),
    ]
    module.main(base + ["--neural-only", "--stopping-rules", "P0", "--neural-only-check-cache", "c.parquet",
                        "--reproduce-stored", "s.parquet"])
    config = seen["config"]
    assert config.neural_only and config.prior_name == "Qwen/Qwen2.5-32B" and config.stopping_rules == ("P0",)
    assert config.prior_meta["neural_only"] and config.prior_meta["prior"] == "Qwen/Qwen2.5-32B"
    assert config.neural_only_check_caches == (Path("c.parquet"),) and config.reproduce_stored == (Path("s.parquet"),)
    assert np.array_equal(seen["fn"](["X"]), np.full((1, N), 1.0 / N))
    with pytest.raises(SystemExit, match="P0"):
        module.main(base + ["--neural-only", "--neural-only-check-cache", "c.parquet"])  # default rules
    with pytest.raises(SystemExit, match="secondary-only"):
        module.main([a for a in base if a != "--secondary-only"] + ["--neural-only", "--stopping-rules", "P0",
                                                                    "--neural-only-check-cache", "c.parquet"])


def _word_boundary_p0_runs(module, tmp_path):
    """The secondary (P1, P2v, P3v) under the toy prior, P0 neural-only under its label, and the
    same secondary under the word-boundary prior; the primary and P0 rows joined in one folder."""
    import dataclasses

    participants = [f"StudyB:B_0{k}" for k in range(1, 6)]
    digest_path = _toy_p0_digest(tmp_path / "dynamic_stopping_digest.json", participants)
    config, targets = _toy_run_config(module, tmp_path / "primary", passes=2, prior_meta={"prior": "toy_prior"})
    primary = dataclasses.replace(
        config, target_sets=(), static_cells=(("StudyB", "CB"),), stopping_digest=digest_path,
        stopping_rules=("P1", "P2v", "P3v"),
    )
    module.run(primary, targets=targets, prior_batch_fn=_space_after_space_prior)
    cache = primary.out_dir / "prior_cache__toy_prior.parquet"
    placeholder, meta = module.neural_only_prior_batch_fn("toy_prior")
    neural = dataclasses.replace(
        primary, out_dir=tmp_path / "neural" / "out", stopping_rules=("P0",), neural_only=True, prior_meta=meta,
        neural_only_check_caches=(cache,),
    )
    module.run(neural, targets=targets, prior_batch_fn=placeholder)
    aware = dataclasses.replace(
        primary, out_dir=tmp_path / "aware" / "out", prior_meta={"prior": "toy_prior", "word_boundary_aware": True},
        seed_prior_caches=(cache,),
    )
    module.run(aware, targets=targets, prior_batch_fn=_word_boundary_prior_fn)
    joined = tmp_path / "joined"
    joined.mkdir()
    for folder in (primary.out_dir, neural.out_dir):
        for path in folder.glob("rows__*.parquet"):
            (joined / path.name).symlink_to(path)
    return primary, neural, aware, joined


def test_word_boundary_block_takes_neural_only_stopping_from_the_primary(tmp_path):
    module = _script()
    primary, neural, aware, joined = _word_boundary_p0_runs(module, tmp_path)
    plain = module.write_digest(joined, tmp_path / "plain.json", min_recorded_selections=0)
    extended = module.write_digest(joined, tmp_path / "extended.json", min_recorded_selections=0, word_boundary_dir=aware.out_dir)
    assert {k: v for k, v in extended.items() if k not in ("created", "word_boundary_aware")} == {
        k: v for k, v in plain.items() if k != "created"
    }
    block = extended["word_boundary_aware"]
    secondary = block["secondary"]["toy_prior"]["toy"]["immediate"]
    # P0 reads no prior, so the word-boundary projection cannot change it: its primary cells stand in
    assert set(secondary["rules"]) == {"P0", "P1", "P2v", "P3v"}
    assert secondary["rules"]["P0"] == extended["secondary"]["toy_prior"]["toy"]["immediate"]["rules"]["P0"]
    assert {"P0_minus_P1", "P2v_minus_P0", "P3v_minus_P0"} <= set(secondary["contrasts"])
    stem = "rows__conversational__toy_prior__toy__P0__immediate"
    assert block["neural_only_from_primary"] == [stem]
    assert block["cells"][stem]["taken_from_primary"] is True
    # the difference of differences against P0 reduces to the rule's own change
    contrast = block["contrast_with_primary"]["secondary"]["toy_prior"]["toy"]["immediate"]
    assert "P0" not in contrast["rules"]
    acc = lambda frame: frame.groupby("participant")["correct"].mean()
    rule_p2v, plain_p2v = _cell_rows(aware.out_dir, "immediate", "P2v"), _cell_rows(primary.out_dir, "immediate", "P2v")
    assert contrast["contrasts"]["P2v_minus_P0"]["accuracy"]["estimate"] == pytest.approx((acc(rule_p2v) - acc(plain_p2v)).mean())
    assert contrast["contrasts"]["P2v_minus_P0"]["accuracy"] == contrast["rules"]["P2v"]["accuracy"]
