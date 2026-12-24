"""Tests of the replay's options: strict temperatures, keyed draws, continuing from the correct prefix
after a cap failure, and imperfect backspace. Every option has a default that leaves the replay as it
was, so the stored rows are reproduced."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from authorship.calibration import apply_temperature
from authorship.flashes import pack_membership
from authorship.grid import SYMBOLS, symbol_index
from authorship.replay import (
    EXTENSION_COLUMNS,
    ROW_COLUMNS,
    Draw,
    MissingContextError,
    PriorCache,
    SelectionBank,
    draw_key,
    replay_batch,
)

PROJECT = Path(__file__).resolve().parents[1]
N = len(SYMBOLS)
CLUSTER = "study_participant_id"
UNIT = {"neural_temperature": 1.0, "prior_temperature": 1.0}
KEY = ["participant", "message_id", "position", "attempt"]
SOURCE = ["source_relative_path", "source_trial_number", "relabeled"]


def _script():
    from scripts import free_composition

    return free_composition


# ---------------------------------------------------------------- synthetic records and priors


def _flashes(rng: np.random.Generator, evidence_symbol: int, n_flashes: int = 36, signal: float = 3.0):
    membership = np.zeros((n_flashes, N), dtype=int)
    for flash in range(n_flashes):
        membership[flash, rng.choice(N, size=6, replace=False)] = 1
    membership[: n_flashes // 6, evidence_symbol] = 1
    scores = rng.normal(0.0, 0.3, n_flashes) + signal * membership[:, evidence_symbol]
    return scores, pack_membership(membership)


def _records(specs, seed=0, signal=3.0):
    """specs: (participant, target, condition, evidence or None) tuples, one recorded selection each."""
    rng = np.random.default_rng(seed)
    rows = []
    for trial, (participant, target, condition, evidence) in enumerate(specs, start=1):
        scores, masks = _flashes(rng, symbol_index(target if evidence is None else evidence), signal=signal)
        rows.append(
            {
                "study": participant.split(":")[0],
                CLUSTER: participant,
                "condition": condition,
                "relative_path": f"{participant}/{condition}/file.edf",
                "trial_number": trial,
                "target_symbol": target,
                "flash_scores": scores,
                "flash_masks": masks,
                "artifact_free": np.ones(len(scores), dtype=bool),
            }
        )
    return pd.DataFrame(rows)


def _uniform_prior(contexts):
    return np.full((len(contexts), N), 1.0 / N)


def _context_prior(contexts):
    rows = []
    for context in contexts:
        weights = np.ones(N)
        weights[(len(context) * 7) % N] += 4.0
        weights[symbol_index("E")] += 2.0
        rows.append(weights / weights.sum())
    return np.stack(rows)


def _capturing_prior(position: int, favoured: str = "Q"):
    """Near-certain on ``favoured`` for every context of length ``position``, uniform elsewhere."""

    def prior(contexts):
        rows = []
        for context in contexts:
            row = np.full(N, 1.0 / N)
            if len(context) == position:
                row = np.full(N, 1e-9)
                row[symbol_index(favoured)] = 1.0 - 1e-9 * (N - 1)
            rows.append(row)
        return np.stack(rows)

    return prior


def _blocking_prior(blocked_context: str, favoured: str):
    """Near-certain on ``favoured`` after ``blocked_context``, uniform elsewhere."""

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


def _evidence_draw(evidence: str, seed: int) -> Draw:
    scores, masks = _flashes(np.random.default_rng(seed), symbol_index(evidence))
    return Draw(scores=scores, masks=masks, use=np.ones(len(scores), dtype=bool), relabeled=False)


def _weak_draw(symbol: str, n_flashes: int = 4) -> Draw:
    membership = np.zeros((n_flashes, N), dtype=int)
    membership[:, symbol_index(symbol)] = 1
    return Draw(scores=np.full(n_flashes, 0.5), masks=pack_membership(membership), use=np.ones(n_flashes, dtype=bool), relabeled=False)


class ScriptedBank:
    """Hands out prepared draws per requested symbol, in order."""

    def __init__(self, script):
        self._script = {symbol: list(items) for symbol, items in script.items()}
        self.n = 0

    def draw(self, symbol, exclude=()):
        self.n += 1
        item = self._script[SYMBOLS[symbol]].pop(0)
        return item if isinstance(item, Draw) else _evidence_draw(item, seed=self.n)


def _mixed_bank_records(participants_and_accuracy, letters="HELOWRDTA ", per_letter=10, seed=3, signal=3.0):
    """Per participant and letter, ``per_letter`` checkerboard selections of which a share (the
    participant's wanted accuracy) carries the letter's evidence and the rest evidence of ``Z``."""
    specs = []
    for participant, accuracy in participants_and_accuracy:
        right = int(round(accuracy * per_letter))
        for letter in letters:
            specs += [(participant, letter, "CB", None)] * right
            specs += [(participant, letter, "CB", "Z")] * (per_letter - right)
    return _records(specs, seed=seed, signal=signal)


# ---------------------------------------------------------------- 1. the defaults reproduce stored rows

REAL = {
    "flash": PROJECT / "output" / "intermediate" / "flash_swlda8.parquet",
    "digest": PROJECT / "results" / "digests" / "dynamic_stopping_digest.json",
    "corpora": PROJECT / "data" / "replay_corpora",
    "cells": PROJECT / "output" / "free_composition" / "cells",
    "secondary": PROJECT / "output" / "free_composition" / "cells_secondary",
    "temperatures": PROJECT / "output" / "free_composition" / "temperatures.json",
}
STORED_SECONDARY = "rows__conversational__ngram5_kn__swlda8__P1__immediate__pass00.parquet"
STORED_FIXED = "rows__conversational__ngram5_kn__swlda8__fixed__immediate__pass00.parquet"
NGRAM_CACHE = "prior_cache__ngram5_kn.parquet"
needs_stored_rows = pytest.mark.skipif(
    not all(path.exists() for path in REAL.values())
    or not (REAL["secondary"] / STORED_SECONDARY).exists()
    or not (REAL["cells"] / STORED_FIXED).exists(),
    reason="the stored 5-gram replay rows and their inputs are not in this checkout",
)


def _stored_cache(module, meta):
    return module._merged_cache([REAL["cells"] / NGRAM_CACHE, REAL["secondary"] / NGRAM_CACHE], meta)


@needs_stored_rows
def test_defaults_reproduce_stored_pass():
    module = _script()
    path = REAL["secondary"] / STORED_SECONDARY
    settings = module.read_settings(path)
    pooled = json.loads(REAL["temperatures"].read_text())["prior"]["ngram5_kn"]
    records = module._read_records(REAL["flash"])
    static = module._static(records, module.STATIC_CELLS)
    targets, _ = module.load_targets(REAL["corpora"], None, ["conversational"])
    everyone = sorted(records[CLUSTER].unique())
    assigned = [
        entry
        for entry in module.assign("conversational", targets["conversational"], everyone, settings["characters_per_participant"])
        if entry[0] in set(static[CLUSTER])
    ]
    spec, source, record = module.stopping_from_digest(REAL["digest"], "swlda8", "ngram5_kn", ["P1"])
    partial = module.partial_temperatures_from_record(record)
    calibration = {"source": "dynamic-stopping digest", **module._refit_comparison(partial, module._partial_temperatures(static))}
    specs = [
        dict(
            target_set="conversational", decoder="swlda8", decision="P1", policy="immediate", assigned=assigned,
            records=static, partial=partial, rule_spec=dict(spec["P1"], source=source, calibration=calibration),
        )
    ]
    result = module.reproduce_stored_pass(
        path, specs, _stored_cache(module, settings["prior_meta"]), settings["prior_meta"], "ngram5_kn", pooled,
        {"swlda8": module.file_sha256(REAL["flash"])},
    )
    assert result["identical"] is True and result["n_rows"] == len(pd.read_parquet(path))


@needs_stored_rows
def test_defaults_reproduce_a_stored_fixed_pass_with_every_column():
    module = _script()
    path = REAL["cells"] / STORED_FIXED
    settings = module.read_settings(path)
    stored = pd.read_parquet(path)
    records = module._read_records(REAL["flash"])
    targets, _ = module.load_targets(REAL["corpora"], None, ["conversational"])
    assigned = module.assign("conversational", targets["conversational"], settings["participants"], settings["characters_per_participant"])
    assert module._assignment_digest(assigned) == settings["assignment_sha256"]
    rows = module._replay_cell(
        assigned=assigned, records=records, target_set="conversational", policy=settings["policy"],
        pass_index=int(settings["pass_index"]), cache=module.CachedPrior(_stored_cache(module, settings["prior_meta"])),
        neural_temperature=settings["neural_temperature"], prior_temperature=settings["prior_temperature"],
        max_attempts=settings["max_attempts"],
        temperature_mode=None, draw_keying="stream", cap_context="emitted", backspace_success="always",
    )
    for column, value in (("policy", settings["policy"]), ("decoder", "swlda8"), ("prior", "ngram5_kn"), ("target_set", "conversational")):
        rows.insert(0, column, value)
    # the defaults add no column: the only one beyond the stored file is neural_fallback, which the
    # replay gained (always False for a fixed decision) after these primary rows were written
    assert list(rows.columns) == ["target_set", "prior", "decoder", "policy", "pass_index"] + list(ROW_COLUMNS)
    assert set(rows.columns) - set(stored.columns) == {"neural_fallback"} and not rows["neural_fallback"].any()
    pd.testing.assert_frame_equal(rows[list(stored.columns)], stored, check_exact=True)


def test_default_rows_have_the_stored_columns_only():
    participant = "StudyB:B_01"
    records = _mixed_bank_records([(participant, 0.8)], letters="HELO", per_letter=3)
    rows = replay_batch(
        [(participant, "HELLO")], {participant: SelectionBank(records, participant, np.random.default_rng(0))},
        _context_prior, "immediate", np.random.default_rng(1), **UNIT,
    )
    assert list(rows.columns) == list(ROW_COLUMNS)
    explicit = replay_batch(
        [(participant, "HELLO")], {participant: SelectionBank(records, participant, np.random.default_rng(0))},
        _context_prior, "immediate", np.random.default_rng(1), draw_keying="stream", cap_context="emitted",
        backspace_success="always", **UNIT,
    )
    pd.testing.assert_frame_equal(rows, explicit, check_exact=True)
    extended = replay_batch(
        [(participant, "HELLO")], {participant: SelectionBank(records, participant, np.random.default_rng(0))},
        _context_prior, "immediate", np.random.default_rng(1), temperature_mode="pooled", **UNIT,
    )
    assert list(extended.columns) == list(ROW_COLUMNS) + list(EXTENSION_COLUMNS)
    pd.testing.assert_frame_equal(extended[list(ROW_COLUMNS)], rows, check_exact=True)
    assert set(extended["temperature_mode"]) == {"pooled"} and extended["draw_key"].isna().all()
    assert (extended["backspace_failures"] == 0).all()


# ---------------------------------------------------------------- 2. keyed draws


def _keyed_runs(keying, prior_fn, policy="p0.8", messages=None, message_ids=None, seed=5):
    participants = ["StudyB:B_01", "StudyB:B_02"]
    records = _mixed_bank_records([(participants[0], 0.7), (participants[1], 0.6)], letters="HELOWRD ", per_letter=5, signal=1.0)
    if messages is None:
        texts = ["HELLO WORLD", "OLD HERO", "HELD", "WE HOLD", "ROLE", "DREW"]
        messages = [(participant, text) for participant in participants for text in texts]
        message_ids = [f"m{k}" for k in range(len(messages))]
    banks = {p: SelectionBank(records, p, np.random.default_rng(seed)) for p in participants}
    coins = {p: np.random.default_rng(seed + 1) for p in participants}
    return replay_batch(
        messages, banks, prior_fn, policy, coins, message_ids=message_ids, draw_keying=keying, pass_index=3,
        max_attempts=4, **UNIT,
    )


def _first_divergence(first: pd.DataFrame, second: pd.DataFrame) -> dict:
    """Per message, the first (position, attempt) at which the two runs emitted differently."""
    out = {}
    for key, rows in first.groupby(["participant", "message_id"]):
        other = second[(second["participant"] == key[0]) & (second["message_id"] == key[1])]
        a = rows.sort_values(["position", "attempt"])[["position", "attempt", "emitted"]].to_numpy().tolist()
        b = other.sort_values(["position", "attempt"])[["position", "attempt", "emitted"]].to_numpy().tolist()
        for k, (x, y) in enumerate(zip(a, b)):
            if x != y:
                out[key] = tuple(x[:2])
                break
    return out


def test_keyed_draws_identical_across_rules_until_divergence():
    # two decision rules on the same messages: the second prior captures every third character
    plain = _keyed_runs("keyed", _uniform_prior)
    captured = _keyed_runs("keyed", _capturing_prior(2))
    assert _first_divergence(plain, captured), "the fixture should make the rules diverge"
    assert captured.loc[captured["position"] == 2, "prior_capture"].sum() > 5, "the second rule should capture"
    common = plain.merge(captured, on=KEY, suffixes=("_a", "_b"))
    after = common[common["position"] > 2]
    assert len(after) > 20, "keys after the divergence should exist in both runs"
    # keyed: the same recording for the same (pass, participant, message, position, attempt), before and after
    for column in SOURCE:
        assert (common[f"{column}_a"] == common[f"{column}_b"]).all(), column
    expected = [draw_key(3, *values) for values in plain[KEY].itertuples(index=False)]
    assert plain["draw_key"].tolist() == expected
    # the correction decisions are keyed too: a wrong emission is noticed in both runs or in neither
    wrong_both = common[~common["correct_a"] & ~common["correct_b"] & (common["attempt"] < 4)]
    assert len(wrong_both) > 0
    assert (wrong_both["deleted_a"] == wrong_both["deleted_b"]).all()

    # a draw does not depend on which other messages are typed
    alone = _keyed_runs(
        "keyed", _uniform_prior, messages=[("StudyB:B_01", "OLD HERO")], message_ids=["m1"]
    )
    together = plain[(plain["participant"] == "StudyB:B_01") & (plain["message_id"] == "m1")]
    pd.testing.assert_frame_equal(
        alone[KEY + SOURCE].reset_index(drop=True), together[KEY + SOURCE].reset_index(drop=True)
    )

    # keyed: identical in loop order up to the first divergence as well
    first = _first_row_differing(plain, captured)
    assert first > 0

    # stream draws: the same until the rules diverge (in loop order), different after it
    plain_stream = _keyed_runs("stream", _uniform_prior)
    captured_stream = _keyed_runs("stream", _capturing_prior(2))
    first = _first_row_differing(plain_stream, captured_stream)
    assert first > 0
    pd.testing.assert_frame_equal(plain_stream[KEY + SOURCE].iloc[:first], captured_stream[KEY + SOURCE].iloc[:first])
    stream_common = plain_stream.iloc[first:].merge(captured_stream.iloc[first:], on=KEY, suffixes=("_a", "_b"))
    assert any((stream_common[f"{column}_a"] != stream_common[f"{column}_b"]).any() for column in SOURCE)


def _first_row_differing(first: pd.DataFrame, second: pd.DataFrame) -> int:
    """Index, in loop order, of the first emission whose key, recording or emitted symbol differs."""
    columns = KEY + SOURCE + ["emitted"]
    a, b = first[columns].reset_index(drop=True), second[columns].reset_index(drop=True)
    n = min(len(a), len(b))
    differs = (a.iloc[:n] != b.iloc[:n]).any(axis=1).to_numpy()
    return int(np.argmax(differs)) if differs.any() else n


def test_keyed_draws_need_the_pass_and_a_known_keying():
    participant = "StudyB:B_01"
    records = _mixed_bank_records([(participant, 1.0)], letters="AB", per_letter=2)
    bank = SelectionBank(records, participant, np.random.default_rng(0))
    with pytest.raises(ValueError, match="pass_index"):
        replay_batch([(participant, "AB")], {participant: bank}, _uniform_prior, "none", np.random.default_rng(0),
                     draw_keying="keyed", **UNIT)
    with pytest.raises(ValueError, match="draw_keying"):
        replay_batch([(participant, "AB")], {participant: bank}, _uniform_prior, "none", np.random.default_rng(0),
                     draw_keying="other", **UNIT)
    # the key names the pass, the participant, the message, the position and the attempt
    assert draw_key(1, "StudyB:B_01", "comm2:7", 4, 2) == "1|StudyB:B_01|comm2:7|4|2"


# ---------------------------------------------------------------- 3. after a cap failure: the correct prefix


def _cap_run(cap_context, cache_contexts, policy="immediate", coin=None, cap=4):
    participant = "StudyB:B_01"
    bank = ScriptedBank({"A": ["A"], "B": [_weak_draw("B") for _ in range(cap)], "D": ["D", "D"]})
    prior = _blocking_prior("A", "C")
    cache = PriorCache(None, initial={context: prior([context])[0] for context in cache_contexts})
    return replay_batch(
        [(participant, "ABD")], {participant: bank}, cache, policy, coin or np.random.default_rng(0),
        max_attempts=cap, cap_context=cap_context, **UNIT,
    ).sort_values(["position", "attempt"])


def test_correct_prefix_after_cap_needs_only_prefix_contexts():
    prefixes = ["", "A", "AB"]  # the correct prefixes of "ABD", and nothing else
    rows = _cap_run("correct_prefix", prefixes)
    capped = rows[rows["correction_capped"]]
    assert len(capped) == 1 and capped["position"].tolist() == [1]
    # the delivered character is still wrong ...
    final = rows[rows["final"]].sort_values("position")
    assert "".join(final["emitted"]) == "ACD"
    assert final["correct"].tolist() == [True, False, True]
    # ... but the language model continues from the correct prefix
    assert set(rows["context"]) <= set(prefixes)
    assert rows["context_correct"].all()
    assert rows.loc[rows["position"] == 2, "context"].tolist() == ["AB"]
    assert rows.loc[rows["position"] == 2, "preceding_status"].tolist() == ["uncorrected_error"]
    assert int(rows["correction_capped"].sum()) == 1
    assert list(rows.columns) == list(ROW_COLUMNS) + list(EXTENSION_COLUMNS)

    # only a cap failure is replaced: an error noticed in time is still deleted and reselected
    noticed = _cap_run("correct_prefix", prefixes, policy="p0.8", coin=FixedCoin(0.05))
    assert "".join(noticed.loc[noticed["final"], "emitted"]) == "ACD"


class FixedCoin:
    def __init__(self, value):
        self.value = value

    def random(self):
        return self.value


def test_missing_context_raises():
    # the stored behaviour keeps the wrong character in the context, which the cache does not hold
    with pytest.raises(MissingContextError, match=r"'AC'.*not in the prior cache"):
        _cap_run("emitted", ["", "A", "AB"])
    # an unnoticed error under p0.8 enters the context under either option: never scored silently
    with pytest.raises(MissingContextError, match="'AC'"):
        _cap_run("correct_prefix", ["", "A", "AB"], policy="p0.8", coin=FixedCoin(0.95))
    cache = PriorCache(None, initial={"": np.full(N, 1.0 / N)})
    with pytest.raises(MissingContextError) as raised:
        cache(["", "XY"])
    assert isinstance(raised.value, LookupError) and raised.value.context == "XY"
    with pytest.raises(ValueError, match="cap_context"):
        _cap_run("other", ["", "A", "AB"])


def test_run_without_a_scorer_refuses_a_missing_context(tmp_path):
    module = _script()
    config, targets = _toy_run_config(module, tmp_path, policies=("none",), passes=1)
    module.run(config, targets=targets, prior_batch_fn=_context_prior)
    cache_path = config.out_dir / "prior_cache__toy_prior.parquet"
    full = module.load_prior_cache(cache_path, {})
    # the same run on its own cache, without a scorer, needs nothing new
    again = dataclasses.replace(config, out_dir=tmp_path / "again", seed_prior_caches=(cache_path,))
    module.run(again, targets=targets, prior_batch_fn=None)
    name = "rows__conversational__toy_prior__toy__fixed__none__pass00.parquet"
    pd.testing.assert_frame_equal(pd.read_parquet(again.out_dir / name), pd.read_parquet(config.out_dir / name))
    # a cache that lacks one context the replay reaches stops the run with that context named
    dropped = sorted(context for context in full if context)[-1]
    partial = tmp_path / "partial" / "prior_cache__toy_prior.parquet"
    partial.parent.mkdir()
    module.save_prior_cache(partial, PriorCache(None, initial={c: r for c, r in full.items() if c != dropped}), {})
    with pytest.raises(MissingContextError, match="not in the prior cache"):
        module.run(dataclasses.replace(config, out_dir=tmp_path / "short", seed_prior_caches=(partial,)),
                   targets=targets, prior_batch_fn=None)


# ---------------------------------------------------------------- 4. imperfect backspace


def test_backspace_failure_rate_matches_participant_accuracy():
    participants = [("StudyB:B_01", 0.5), ("StudyB:B_02", 0.3)]
    records = _mixed_bank_records(participants, letters="HELOWRDTA", per_letter=10)
    words = ["HELLO", "WORLD", "TOLD", "ROAD", "HARD", "LATER", "DEAR", "WHAT"]
    messages, ids = [], []
    for participant, accuracy in participants:
        n_messages = 450 if accuracy > 0.4 else 200
        for k in range(n_messages):
            messages.append((participant, words[k % len(words)] + "A" + words[(3 * k + 1) % len(words)]))
            ids.append(f"{participant}:{k}")

    def replay(success, backspace_rng):
        banks = {p: SelectionBank(records, p, np.random.default_rng(11)) for p, _ in participants}
        return replay_batch(
            messages, banks, _uniform_prior, "immediate", np.random.default_rng(0), message_ids=ids,
            backspace_success=success, backspace_rng=backspace_rng, **UNIT,
        )

    always = replay("always", None)
    imperfect = replay("neural_accuracy", {p: np.random.default_rng(100 + k) for k, (p, _) in enumerate(participants)})
    # the failed backspaces change nothing but the selections: same draws, emissions and contexts
    same = [column for column in ROW_COLUMNS if column != "selections"]
    pd.testing.assert_frame_equal(imperfect[same], always[same], check_exact=True)
    deleted = imperfect["deleted"]
    assert (imperfect.loc[~deleted, "backspace_failures"] == 0).all()
    assert (imperfect["selections"] == np.where(deleted, 2 + imperfect["backspace_failures"], 1)).all()
    assert "backspace_failures" not in always  # the default writes the stored columns only

    for participant, _ in participants:
        own = imperfect[imperfect["participant"] == participant]
        accuracy = own["neural_correct"].mean()  # the participant's per-attempt neural-only accuracy
        n_deletions = int(own["deleted"].sum())
        n_failures = int(own["backspace_failures"].sum())
        attempts = n_deletions + n_failures  # every backspace attempt: the failures and one success each
        assert attempts >= 5000, attempts
        failure_rate = n_failures / attempts
        se = np.sqrt((1 - accuracy) * accuracy / attempts)
        assert abs(failure_rate - (1 - accuracy)) < 3 * se, (participant, failure_rate, 1 - accuracy, se)


def test_backspace_needs_its_generator_and_a_participant_that_can_succeed():
    participant = "StudyB:B_01"
    records = _mixed_bank_records([(participant, 0.0)], letters="AB", per_letter=2)  # every recording wrong
    bank = SelectionBank(records, participant, np.random.default_rng(0))
    with pytest.raises(ValueError, match="backspace_rng"):
        replay_batch([(participant, "AB")], {participant: bank}, _uniform_prior, "immediate", np.random.default_rng(0),
                     backspace_success="neural_accuracy", **UNIT)
    with pytest.raises(ValueError, match="neural-only accuracy"):
        replay_batch([(participant, "AB")], {participant: bank}, _uniform_prior, "immediate", np.random.default_rng(0),
                     backspace_success="neural_accuracy", backspace_rng=np.random.default_rng(1), max_attempts=3, **UNIT)


def test_keyed_backspace_draws_follow_the_attempt():
    first = _keyed_runs("keyed", _uniform_prior, policy="immediate")
    participants = ["StudyB:B_01", "StudyB:B_02"]
    records = _mixed_bank_records([(participants[0], 0.7), (participants[1], 0.6)], letters="HELOWRD ", per_letter=5, signal=1.0)
    texts = ["HELLO WORLD", "OLD HERO", "HELD", "WE HOLD", "ROLE", "DREW"]
    messages = [(participant, text) for participant in participants for text in texts]
    ids = [f"m{k}" for k in range(len(messages))]

    def keyed(seed):
        banks = {p: SelectionBank(records, p, np.random.default_rng(seed)) for p in participants}
        return replay_batch(messages, banks, _uniform_prior, "immediate", np.random.default_rng(seed), message_ids=ids,
                            draw_keying="keyed", pass_index=3, max_attempts=4, backspace_success="neural_accuracy", **UNIT)

    # keyed backspace outcomes depend on the key alone, not on the bank's or the correction stream's seed
    pd.testing.assert_frame_equal(keyed(5), keyed(17), check_exact=True)
    assert keyed(5)["backspace_failures"].sum() > 0
    pd.testing.assert_frame_equal(keyed(5)[KEY + SOURCE], first[KEY + SOURCE], check_exact=True)


# ---------------------------------------------------------------- 5. strict temperatures


def _toy_run_config(module, tmp_path, **changes):
    participants = [f"StudyB:B_0{k}" for k in range(1, 6)]
    specs = []
    for participant in participants:
        specs += [(participant, letter, "CB", None) for letter in "HELOAT "]
        specs += [(participant, letter, "CB", "Z") for letter in "HE"]
    tmp_path.mkdir(parents=True, exist_ok=True)
    flash_path = tmp_path / "flash_toy.parquet"
    _records(specs, seed=2).to_parquet(flash_path)
    targets = {"conversational": [(f"c{k}", text) for k, text in enumerate(["HELLO", "AT THE HALL", "THE HAT", "LATE"] * 5)]}
    config = module.RunConfig(
        decoders={"toy": flash_path},
        prior_name="toy_prior",
        temperatures={"neural": {"toy": {p: 1.0 + 0.1 * k for k, p in enumerate(participants)}}, "prior": {"toy_prior": 1.0}},
        out_dir=tmp_path / "out",
        passes=1,
        target_sets=("conversational",),
        policies=("none", "immediate"),
        characters_per_participant=10,
    )
    return dataclasses.replace(config, **changes), targets


OWN_PRIOR_T = {"StudyB:B_01": 0.5, "StudyB:B_02": 0.8, "StudyB:B_03": 1.3, "StudyB:B_04": 2.0, "StudyB:B_05": 3.0}


def _toy_digest(path, participants):
    choices = {"P1": {"by_participant": {p: {"fold": k % 5, "cell": 0, "tau": 0.9} for k, p in enumerate(participants)}}}
    path.write_text(json.dumps({
        "code_sha": "toy",
        "nested": {"toy": {"toy_prior": {"choices_true_context": choices}}},
        "calibration": {"toy": {
            "flashes_per_bin": 18,
            "fold_temperatures_by_bin": [[1.0, 1.0, 1.0] for _ in range(5)],
            "fold_of_participant": {p: k % 5 for k, p in enumerate(participants)},
        }},
    }))
    return path


def test_out_of_fold_mode_uses_own_fold_temperature(tmp_path):
    module = _script()
    digest = _toy_digest(tmp_path / "dynamic_stopping_digest.json", sorted(OWN_PRIOR_T))
    config, targets = _toy_run_config(module, tmp_path, stopping_digest=digest, stopping_rules=("P1",),
                                      static_cells=(("StudyB", "CB"),))
    temperatures = dict(config.temperatures, prior_out_of_fold={"toy_prior": OWN_PRIOR_T})
    strict = dataclasses.replace(config, temperatures=temperatures, temperature_mode="out_of_fold", out_dir=tmp_path / "strict")
    module.run(strict, targets=targets, prior_batch_fn=_context_prior)
    names = sorted(path.name for path in strict.out_dir.glob("rows__*.parquet"))
    assert len(names) == 3  # none, immediate and P1 under immediate correction
    for name in names:
        rows = pd.read_parquet(strict.out_dir / name)
        assert set(rows["temperature_mode"]) == {"out_of_fold"}
        # each emission's prior is the raw prior of its context at the participant's own temperature
        for row in rows.itertuples():
            expected = apply_temperature(_context_prior([row.context])[0], OWN_PRIOR_T[row.participant])
            assert row.p_prior_target == pytest.approx(float(expected[symbol_index(row.target)]), rel=0, abs=1e-15)
        settings = module.read_settings(strict.out_dir / name)
        assert settings["temperature_mode"] == "out_of_fold"
        assert settings["prior_temperature"] == OWN_PRIOR_T
        if settings["decision"] == "fixed":
            assert settings["neural_temperature"] == config.temperatures["neural"]["toy"]  # kept as it was
        assert settings["cap_failures"] == int(rows["correction_capped"].sum())

    # the pooled default writes the settings and columns it always wrote
    module.run(config, targets=targets, prior_batch_fn=_context_prior)
    for name in names:
        settings = module.read_settings(config.out_dir / name)
        assert not {"temperature_mode", "draw_keying", "cap_context", "backspace_success", "cap_failures"} & set(settings)
        assert list(pd.read_parquet(config.out_dir / name).columns)[5:] == list(ROW_COLUMNS)
        assert settings["prior_temperature"] == 1.0

    # refused: a participant without its own prior temperature, or a pooled neural temperature
    missing = dict(temperatures, prior_out_of_fold={"toy_prior": {p: t for p, t in OWN_PRIOR_T.items() if p != "StudyB:B_03"}})
    with pytest.raises(SystemExit, match="StudyB:B_03"):
        module.run(dataclasses.replace(strict, temperatures=missing, out_dir=tmp_path / "missing"),
                   targets=targets, prior_batch_fn=_context_prior)
    scalar = dict(temperatures, neural={"toy": 1.2})
    with pytest.raises(SystemExit, match="per participant"):
        module.run(dataclasses.replace(strict, temperatures=scalar, out_dir=tmp_path / "scalar"),
                   targets=targets, prior_batch_fn=_context_prior)
    with pytest.raises(SystemExit, match="temperature_mode"):
        module.run(dataclasses.replace(config, temperature_mode="other", out_dir=tmp_path / "other"),
                   targets=targets, prior_batch_fn=_context_prior)


def test_options_are_recorded_and_a_resume_with_other_options_is_refused(tmp_path):
    module = _script()
    config, targets = _toy_run_config(module, tmp_path, policies=("immediate",), max_attempts=3)
    options = dataclasses.replace(config, draw_keying="keyed", cap_context="correct_prefix", backspace_success="neural_accuracy")
    module.run(options, targets=targets, prior_batch_fn=_capturing_prior(1, "Q"))
    name = "rows__conversational__toy_prior__toy__fixed__immediate__pass00.parquet"
    rows = pd.read_parquet(options.out_dir / name)
    settings = module.read_settings(options.out_dir / name)
    assert {key: settings[key] for key in ("temperature_mode", "draw_keying", "cap_context", "backspace_success")} == {
        "temperature_mode": "pooled", "draw_keying": "keyed", "cap_context": "correct_prefix",
        "backspace_success": "neural_accuracy",
    }
    assert settings["cap_failures"] == int(rows["correction_capped"].sum()) > 0
    assert settings["backspace_failures"] == int(rows["backspace_failures"].sum())
    assert rows["context_correct"].all()  # caps continued from the correct prefix
    assert rows["draw_key"].str.startswith("0|").all()
    with pytest.raises(SystemExit, match="other settings"):
        module.run(dataclasses.replace(options, cap_context="emitted"), targets=targets, prior_batch_fn=_capturing_prior(1, "Q"))


def test_cli_passes_the_options_and_computes_out_of_fold_temperatures(tmp_path, monkeypatch):
    module = _script()
    seen = {}
    monkeypatch.setattr(module, "run", lambda config, targets, prior_batch_fn: seen.update(config=config))
    monkeypatch.setattr(module, "load_targets", lambda corpora, digits, sets: ({"conversational": []}, {}))
    monkeypatch.setattr(module, "ngram_prior_batch_fn", lambda: (_uniform_prior, {"prior": "ngram5_kn"}))
    calls = []

    def fake_record(prior_name, selections, priors, neural):
        calls.append((prior_name, dict(selections), priors))
        return {"prior": {"StudyB:B_01": 1.2}, "source": {"function": "fake"}}

    monkeypatch.setattr(module, "out_of_fold_temperature_record", fake_record)
    temperatures = tmp_path / "t.json"
    temperatures.write_text(json.dumps({"neural": {"swlda8": {"StudyB:B_01": 2.0}}, "prior": {"ngram5_kn": 1.16}}))
    base = ["run", "--decoder", "swlda8=flash.parquet", "--prior", "ngram5_kn", "--temperatures", str(temperatures),
            "--passes", "5", "--out-dir", str(tmp_path / "o")]
    module.main(base)
    config = seen["config"]
    assert (config.temperature_mode, config.draw_keying, config.cap_context, config.backspace_success) == (
        "pooled", "stream", "emitted", "always")
    assert not calls and "prior_out_of_fold" not in config.temperatures
    module.main(base + ["--temperature-mode", "out_of_fold", "--draw-keying", "keyed", "--cap-context", "correct_prefix",
                        "--backspace-success", "neural_accuracy", "--selections", "swlda8=sel.parquet", "--priors", "p.parquet"])
    config = seen["config"]
    assert (config.temperature_mode, config.draw_keying, config.cap_context, config.backspace_success) == (
        "out_of_fold", "keyed", "correct_prefix", "neural_accuracy")
    assert calls == [("ngram5_kn", {"swlda8": Path("sel.parquet")}, Path("p.parquet"))]
    assert config.temperatures["prior_out_of_fold"] == {"ngram5_kn": {"StudyB:B_01": 1.2}}
    assert config.temperatures["out_of_fold_source"] == {"ngram5_kn": {"function": "fake"}}


SELECTIONS = {
    "swlda8": PROJECT / "output" / "intermediate" / "selections_swlda8.parquet",
    "logistic": PROJECT / "output" / "intermediate" / "selections.parquet",
}
PRIORS = PROJECT / "output" / "intermediate" / "priors.parquet"


@pytest.mark.skipif(
    not all(path.exists() for path in (*SELECTIONS.values(), PRIORS, REAL["temperatures"])),
    reason="the stored selection tables are not in this checkout",
)
def test_out_of_fold_prior_temperatures_are_the_stored_t_lm_used():
    import sys

    sys.path.insert(0, str(PROJECT / "scripts"))
    from run_stats import primary_prior_frame

    from authorship.calibration import calibrated_fusion_frame

    module = _script()
    stored = json.loads(REAL["temperatures"].read_text())
    record = module.out_of_fold_temperature_record("ngram5_kn", SELECTIONS, PRIORS, stored["neural"])
    frame = calibrated_fusion_frame(
        primary_prior_frame(pd.read_parquet(SELECTIONS["swlda8"]), pd.read_parquet(PRIORS), "ngram5_kn"), CLUSTER
    )
    used = frame.groupby(CLUSTER)["t_lm_used"].agg(["min", "max"])
    assert (used["min"] == used["max"]).all()
    assert set(record["prior"]) == set(used.index) and len(record["prior"]) == 47
    assert max(abs(record["prior"][p] - used.loc[p, "min"]) for p in used.index) <= 1e-12
    assert len(set(round(value, 12) for value in record["prior"].values())) == 5  # one per fold
    # the replay keeps the stored neural temperatures, which are already out of fold
    assert all(value <= 1e-12 for value in record["source"]["neural_max_abs_difference"].values())
    assert record["source"]["selections"]["swlda8"]["sha256"] == module.file_sha256(SELECTIONS["swlda8"])
    assert str(PROJECT) not in json.dumps(record["source"])
    # neural temperatures that are not the out-of-fold ones are refused, not kept
    shifted = {decoder: dict(values) for decoder, values in stored["neural"].items()}
    shifted["logistic"]["StudyB:B_03"] += 1e-6
    with pytest.raises(SystemExit, match="not the out-of-fold"):
        module.out_of_fold_temperature_record("ngram5_kn", SELECTIONS, PRIORS, shifted)
