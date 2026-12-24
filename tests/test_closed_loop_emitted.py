"""Closed-loop replay with the emitted text as the language model's context (authorship/closed_loop_emitted.py)."""

import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "tests"))

from authorship import closed_loop as cl  # noqa: E402
from authorship import closed_loop_emitted as cle  # noqa: E402
from authorship import early_warning as ew  # noqa: E402
from authorship.flashes import unpack_membership  # noqa: E402
from authorship.grid import symbol_index  # noqa: E402
from authorship.replay import MissingContextError, PriorCache, SelectionBank  # noqa: E402
from authorship.sequential import PartialTemperatures  # noqa: E402
from test_closed_loop import _bank_inputs, _folds, _inner, _synthetic  # noqa: E402
from test_early_warning import THRESHOLDS, _prior, _records  # noqa: E402


class _Scorer:
    """A deterministic prior for any context; remembers every context it was asked for."""

    def __init__(self):
        self.asked = []

    def __call__(self, contexts):
        self.asked.extend(contexts)
        return np.stack([_prior(np.random.default_rng(zlib.crc32(c.encode())), zlib.crc32(c.encode()) % 36, 0.5)
                         for c in contexts])


class _Model:
    """A stand-in warning model: a fixed function of the attempt's features."""

    def score(self, x):
        x = np.asarray(x, dtype=float)
        return np.tanh(x.mean(axis=1))


def _easy_inputs(signal=1.6, weight=0.45):
    """The inputs of ``test_closed_loop._bank_inputs`` with stronger evidence and a prior that favours the next target
    character, so that a short retry cap leaves some messages clean and some with a wrong delivery."""
    rng = np.random.default_rng(11)
    participants = ["S:A", "S:B", "S:C"]
    records = _records(participants, rng)
    for row_index, row in records.iterrows():
        membership = unpack_membership(np.asarray(row["flash_masks"], dtype=np.int64))
        target = symbol_index(row["target_symbol"])
        records.at[row_index, "flash_scores"] = (np.asarray(row["flash_scores"]) - 0.5 * membership[:, target]
                                                 + signal * membership[:, target])
    messages = [("S:A", "m0", "HELLO THERE"), ("S:A", "m1", "NO"), ("S:B", "m0", "ITS RAIN"), ("S:C", "m0", "OK SO"),
                ("S:C", "m1", "AN ODD ONE"), ("S:B", "m1", "HE IS")]
    prior_rng = np.random.default_rng(12)
    lookup = {}
    for _, _, text in messages:
        for i in range(len(text)):
            lookup.setdefault(text[:i], _prior(prior_rng, symbol_index(text[i]), weight))
    partial = PartialTemperatures([{0: 1.4, 1: 1.2, 2: 1.1}, {0: 1.3, 1: 1.25, 2: 1.0}],
                                  {"S:A": 0, "S:B": 1, "S:C": 0}, 18)
    prior_t = {"S:A": 1.5, "S:B": 2.0, "S:C": 0.8}
    thresholds = {p: THRESHOLDS for p in participants}

    def banks():
        return {p: SelectionBank(records, p, np.random.default_rng(0)) for p in participants}

    return messages, banks, PriorCache(None, lookup), thresholds, partial, prior_t


def _setup(max_attempts, passes=(0,), easy=False):
    messages, banks, cache, thresholds, partial, prior_t = (_easy_inputs() if easy else _bank_inputs())
    scorer = _Scorer()
    emitted_cache = PriorCache(scorer, initial=cache.cache)
    bank = cl.banked_attempts(messages, banks(), cache, thresholds, partial, prior_t, passes=passes,
                              max_attempts=max_attempts, emitted_references=True)
    regenerate = cle.Regenerator(banks(), emitted_cache, thresholds, partial, prior_t)
    return messages, bank, regenerate, scorer, banks, thresholds, partial, prior_t, cache


def _same(a, b) -> bool:
    return (pd.isna(a) and pd.isna(b)) or a == b


def test_a_character_built_again_in_the_correct_prefix_is_the_bank_row_for_row():
    messages, bank, regenerate, *_ = _setup(max_attempts=4)
    checked = 0
    for participant, message_id, text in messages:
        for position, character in enumerate(text):
            rows = bank[(bank["participant"] == participant) & (bank["message_id"] == message_id)
                        & (bank["position"] == position)]
            used = []
            for _, expected in rows.iterrows():
                row, source = regenerate(0, participant, message_id, position, character, text[:position],
                                         int(expected["attempt"]), used)
                assert set(row) == set(bank.columns)
                assert all(_same(row[name], expected[name]) for name in bank.columns), (participant, position)
                used.append(source)
                checked += 1
    assert checked == len(bank) and (bank["attempt"] > 1).any()


def test_the_reference_symbols_the_bank_carries_agree_with_its_correct_flags():
    _, bank, *_ = _setup(max_attempts=4)
    for kind, column in (("p1", "p1_emitted"), ("handoff", "handoff_emitted"), ("p3v", "p3v_emitted")):
        assert ((bank[column] == bank["target"]) == bank[f"{kind}_correct"]).all(), kind


def test_without_the_option_the_bank_has_no_extra_column_and_its_other_values_are_unchanged():
    messages, banks, cache, thresholds, partial, prior_t = _bank_inputs()
    kwargs = dict(passes=(0,), max_attempts=3)
    plain = cl.banked_attempts(messages, banks(), cache, thresholds, partial, prior_t, **kwargs)
    extended = cl.banked_attempts(messages, banks(), cache, thresholds, partial, prior_t, emitted_references=True, **kwargs)
    assert "p3v_emitted" not in plain.columns and "p3v_emitted" in extended.columns
    assert plain.equals(extended[plain.columns])


def _warning_policy(held, kind="baseline"):
    model = _Model()
    score = model.score(cl.local_features(held, kind))
    return cle.Policy(f"warning_{kind}", "warning", kind, model, float(np.median(score))), {kind: score}


def _policies(held):
    warning, scores = _warning_policy(held)
    return [cle.Policy("P1", "P1"), cle.Policy("P3v", "P3v"), cle.Policy("P0", "P0"), warning], scores


def _bridge_summary(held, policy, scores):
    if policy.kind == "warning":
        return cl.summarize_policy(held, *cl.policy_rows(held, "warning", scores[policy.arm], policy.theta))
    return cl.summarize_policy(held, *cl.policy_rows(held, policy.kind))


def test_up_to_a_policys_first_wrong_delivery_its_path_is_its_bridge_path():
    messages, bank, regenerate, scorer, *_ = _setup(max_attempts=1, passes=(0, 1), easy=True)
    policies, scores = _policies(bank)
    groups = cle.bridge_groups(bank, scores)
    for policy in policies:
        walk, record = cle.replay_policy(policy, messages, groups, regenerate, 1, (0, 1))
        kept = record[record["first_wrong_delivery"].isna()]
        assert len(kept) and len(kept) < len(record), policy.name  # both kinds of message occur
        keys = set(zip(kept["pass_index"], kept["participant"], kept["message_id"]))
        in_kept = [(a, b, c) in keys for a, b, c in zip(walk["pass_index"], walk["participant"], walk["message_id"])]
        mine = walk[in_kept]
        rows = [(a, b, c) in keys for a, b, c in zip(bank["pass_index"], bank["participant"], bank["message_id"])]
        theirs = bank[rows].reset_index(drop=True)
        ours = cle.summarize_walk(mine.reset_index(drop=True))
        reference = _bridge_summary(theirs, policy, {arm: np.asarray(v)[rows] for arm, v in scores.items()})
        pd.testing.assert_frame_equal(ours, reference, check_exact=False, rtol=1e-12, atol=1e-12)
        # before its first wrong delivery a message's characters never left the correct prefix
        for _, r in record[record["first_wrong_delivery"].notna()].iterrows():
            cut = int(r["first_wrong_delivery"])
            sub = walk[(walk["pass_index"] == r["pass_index"]) & (walk["participant"] == r["participant"])
                       & (walk["message_id"] == r["message_id"])]
            assert sub[sub["position"] <= cut]["context_correct"].all()
            assert not sub[sub["position"] > cut]["context_correct"].any()


def test_a_wrong_delivery_enters_the_context_of_the_characters_after_it_and_only_those():
    messages, bank, regenerate, scorer, *_ = _setup(max_attempts=1, easy=True)
    policies, scores = _policies(bank)
    groups = cle.bridge_groups(bank, scores)
    seen_failure, delivered_prefixes, texts = False, set(), set()
    for policy in policies:
        walk, record = cle.replay_policy(policy, messages, groups, regenerate, 1, (0,))
        for _, r in record.iterrows():
            delivered, text, cut = r["delivered"], r["text"], r["first_wrong_delivery"]
            assert len(delivered) == len(text)
            texts.add(text)
            delivered_prefixes.update(delivered[:i] for i in range(len(text)))
            if pd.isna(cut):
                assert delivered == text
                continue
            seen_failure = True
            cut = int(cut)
            assert delivered[:cut] == text[:cut] and delivered[cut] != text[cut]
    assert seen_failure
    # every context the scorer was asked for is a delivered text of some policy, never the target text past a wrong symbol,
    # and some of them are not a prefix of any target text: the wrong symbol is in them
    asked = set(scorer.asked)
    assert asked and asked <= delivered_prefixes
    assert any(not any(text.startswith(c) for text in texts) for c in asked)


def test_a_context_the_cache_lacks_raises_and_is_never_filled_in_from_the_target():
    messages, banks, cache, thresholds, partial, prior_t = _bank_inputs()
    bank = cl.banked_attempts(messages, banks(), cache, thresholds, partial, prior_t, passes=(0,), max_attempts=1,
                              emitted_references=True)
    strict = cle.Regenerator(banks(), PriorCache(None, cache.cache), thresholds, partial, prior_t)
    policies, scores = _policies(bank)
    groups = cle.bridge_groups(bank, scores)
    with pytest.raises(MissingContextError):
        for policy in policies:
            cle.replay_policy(policy, messages, groups, strict, 1, (0,))


def test_a_policys_decision_is_its_emitted_symbol_and_flashes_in_the_bank_row():
    _, bank, *_ = _setup(max_attempts=4)
    policies, scores = _policies(bank)
    rows = bank.to_dict("records")
    for policy in policies:
        if policy.kind == "warning":
            correct, flashes, warned = cl.policy_rows(bank, "warning", scores[policy.arm], policy.theta)
        else:
            correct, flashes, warned = cl.policy_rows(bank, policy.kind)
        for i, row in enumerate(rows):
            score = float(scores[policy.arm][i]) if policy.kind == "warning" else None
            symbol, f, w = cle.decide(policy, row, score)
            assert (symbol == row["target"]) == correct[i] and f == flashes[i] and w == warned[i], (policy.name, i)


def test_a_warning_policy_that_never_warns_is_language_prior_stopping_in_the_emitted_replay_too():
    messages, bank, regenerate, scorer, *_ = _setup(max_attempts=1)
    policies, scores = _policies(bank)
    groups = cle.bridge_groups(bank, scores)
    never = cle.Policy("never", "warning", "baseline", _Model(), float("inf"))
    p1_walk, _ = cle.replay_policy(cle.Policy("P1", "P1"), messages, groups, regenerate, 1, (0,))
    walk, _ = cle.replay_policy(never, messages, groups, regenerate, 1, (0,))
    assert walk.drop(columns="warned").equals(p1_walk.drop(columns="warned")) and not walk["warned"].any()


def test_the_fitted_policies_a_fold_returns_ignore_the_held_out_participants_labels():
    bank = _synthetic(seed=3)
    folds = _folds(bank)
    inner = _inner(folds, 0)
    before = cl.replay_fold(bank, folds, 0, inner)["fitted"]
    held = bank["participant"].map(folds) == 0
    redrawn = bank.copy()
    rng = np.random.default_rng(99)
    for column in ("p1_correct", "handoff_correct", "p3v_correct"):
        redrawn.loc[held, column] = rng.random(int(held.sum())) < 0.5
    redrawn["label"] = [ew.label_of(a, b) for a, b in zip(redrawn["p1_correct"], redrawn["handoff_correct"])]
    after = cl.replay_fold(redrawn, folds, 0, inner)["fitted"]
    for arm in ("baseline", "ncf"):
        assert after[arm]["theta"] == before[arm]["theta"]
        assert np.array_equal(after[arm]["model"].coef, before[arm]["model"].coef)
        assert np.array_equal(after[arm]["model"].intercept, before[arm]["model"].intercept)


def test_positive_control_the_training_participants_labels_move_the_fitted_model():
    bank = _synthetic(seed=3)
    folds = _folds(bank)
    inner = _inner(folds, 0)
    before = cl.replay_fold(bank, folds, 0, inner)["fitted"]["baseline"]
    train = bank["participant"].map(folds) != 0
    redrawn = bank.copy()
    redrawn.loc[train, "label"] = np.random.default_rng(5).integers(0, 3, int(train.sum()))
    after = cl.replay_fold(redrawn, folds, 0, inner)["fitted"]["baseline"]
    assert not np.array_equal(after["model"].coef, before["model"].coef)


def test_policies_of_a_fold_come_in_the_order_of_the_replay():
    bank = _synthetic(seed=3)
    folds = _folds(bank)
    fitted = cl.replay_fold(bank, folds, 0, _inner(folds, 0))["fitted"]
    assert [p.name for p in cle.policies_of_fold(fitted)] == ["P1", "P3v", "warning_baseline", "warning_ncf", "P0"]

def test_an_attempt_in_a_new_context_records_what_the_correct_prefix_would_have_emitted():
    messages, bank, regenerate, scorer, *_ = _setup(max_attempts=1, easy=True)
    policies, scores = _policies(bank)
    groups = cle.bridge_groups(bank, scores)
    for policy in policies:
        walk, _ = cle.replay_policy(policy, messages, groups, regenerate, 1, (0,))
        new = walk[~walk["context_correct"]]
        assert len(new)
        # one attempt per character at a cap of one, and the bridge bank holds it
        assert new["bridge_symbol"].notna().all() and new["bridge_flashes"].notna().all()
        # in the correct prefix a policy's own symbol is what its bridge row says
        assert walk[walk["context_correct"]]["bridge_symbol"].isna().all()
