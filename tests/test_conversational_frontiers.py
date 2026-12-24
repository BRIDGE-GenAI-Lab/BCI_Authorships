"""Tests of the conversational stopping frontiers: each rule replayed over the threshold grid on keyed
draws under immediate correction, with the context continued from the correct prefix after a cap
failure; readouts interpolated on each rule's curve and never extrapolated; the threshold of the
minimum-seconds readout chosen on training participants only."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from authorship.flashes import pack_membership
from authorship.grid import SYMBOLS, symbol_index
from authorship.replay import MissingContextError, PriorCache, StoppingRule, replay_batch
from authorship.sequential import PartialTemperatures

N = len(SYMBOLS)
CLUSTER = "study_participant_id"
SOURCE = ["source_relative_path", "source_trial_number", "relabeled"]


def _cf():
    from scripts import conversational_frontiers

    return conversational_frontiers


# ---------------------------------------------------------------- synthetic cohort


def _flashes(rng, evidence_symbol: int, n_flashes: int = 36, signal: float = 1.0):
    membership = np.zeros((n_flashes, N), dtype=int)
    for flash in range(n_flashes):
        membership[flash, rng.choice(N, size=6, replace=False)] = 1
    membership[: n_flashes // 6, evidence_symbol] = 1
    scores = rng.normal(0.0, 0.6, n_flashes) + signal * membership[:, evidence_symbol]
    return scores, pack_membership(membership)


PARTICIPANTS = ("S:A1", "S:A2", "S:A3", "S:A4")
TEXTS = ("HELLO THERE", "I AM HERE", "HOW ARE YOU", "THANK YOU")


def _records(seed: int = 0, signal: float = 1.0) -> pd.DataFrame:
    """Each participant: two recordings of a few symbols and some checkerboard selections to relabel."""
    rng = np.random.default_rng(seed)
    rows = []
    trial = 0
    for participant in PARTICIPANTS:
        for symbol in "HELO TAIRWYUNK":
            for _ in range(2):
                trial += 1
                scores, masks = _flashes(rng, symbol_index(symbol), signal=signal)
                rows.append({"study": "S", CLUSTER: participant, "condition": "CB",
                             "relative_path": f"{participant}/CB/file.edf", "trial_number": trial,
                             "target_symbol": symbol, "flash_scores": scores, "flash_masks": masks,
                             "artifact_free": np.ones(len(scores), dtype=bool)})
    return pd.DataFrame(rows)


def _context_prior(contexts):
    """A prior that favours the true next character of the toy texts half the time and a wrong one
    otherwise, so rules differ and some characters are captured."""
    rows = []
    for context in contexts:
        weights = np.ones(N)
        weights[(len(context) * 7) % N] += 6.0
        weights[symbol_index("E")] += 3.0
        rows.append(weights / weights.sum())
    return np.stack(rows)


def _setup(signal: float = 0.7):
    cf = _cf()
    assigned = [(participant, f"m{k}", text) for k, participant in enumerate(PARTICIPANTS) for text in TEXTS[k % 2: k % 2 + 2]]
    assigned = [(participant, f"{message_id}_{i}", text) for i, (participant, message_id, text) in enumerate(assigned)]
    folds = {participant: k % 2 for k, participant in enumerate(PARTICIPANTS)}
    parameters = {
        "P0": {p: {"fold": folds[p], "tau": 0.8} for p in PARTICIPANTS},
        "P1": {p: {"fold": folds[p], "tau": 0.7} for p in PARTICIPANTS},
        "P3v": {p: {"fold": folds[p], "tau": 0.7} for p in PARTICIPANTS},
        "P2v": {p: {"fold": folds[p], "tau": 0.7, "tau_n": 0.1} for p in PARTICIPANTS},
        "P4v": {p: {"fold": folds[p], "tau": 0.6, "kappa": 0.5} for p in PARTICIPANTS},
        "P6v": {p: {"fold": folds[p], "tau": 0.7, "delta": 1.0} for p in PARTICIPANTS},
    }
    return cf.Setup(
        prior="toy", prior_meta={"prior": "toy"}, decoder="toy", records=_records(signal=signal), assigned=assigned,
        partial=PartialTemperatures([{0: 1.0}, {0: 1.0}], {p: folds[p] for p in PARTICIPANTS}, 18),
        prior_temperature={p: 1.0 for p in PARTICIPANTS}, parameters=parameters, folds=folds,
    )


def _prefix_cache(setup, prior_fn=_context_prior) -> PriorCache:
    """A cache that holds only the correct prefixes and cannot score anything else."""
    cf = _cf()
    prefixes = cf.correct_prefixes([text for _, _, text in setup.assigned])
    return PriorCache(None, initial=dict(zip(prefixes, prior_fn(prefixes))))


# ---------------------------------------------------------------- the four named tests


def test_interpolation_never_extrapolates():
    cf = _cf()
    flashes = np.array([30.0, 40.0, 50.0, 60.0])
    accuracy = np.array([0.60, 0.70, 0.75, 0.80])
    # inside the curve: linear between the bracketing thresholds
    value, status = cf.read_curve(flashes, accuracy, 45.0)
    assert status == "reached" and value == pytest.approx(0.725)
    # at a point of the curve, and at each end, the point itself
    assert cf.read_curve(flashes, accuracy, 40.0) == (0.70, "reached")
    assert cf.read_curve(flashes, accuracy, 30.0) == (0.60, "reached")
    assert cf.read_curve(flashes, accuracy, 60.0) == (0.80, "reached")
    # outside the curve: never extrapolated, whichever side
    below = cf.read_curve(flashes, accuracy, 29.999)
    above = cf.read_curve(flashes, accuracy, 60.001)
    assert np.isnan(below[0]) and below[1].startswith("not reached") and "below" in below[1]
    assert np.isnan(above[0]) and above[1].startswith("not reached") and "above" in above[1]
    # a curve that turns back is read at its first crossing in threshold order, never beyond its range
    bent = np.array([30.0, 50.0, 45.0, 60.0])
    assert cf.read_curve(bent, accuracy, 47.0)[0] == pytest.approx(0.60 + 0.10 * 17 / 20)
    assert np.isnan(cf.read_curve(bent, accuracy, 61.0)[0])
    # a missing curve point never brackets a target
    holed = np.array([30.0, np.nan, 50.0, 60.0])
    assert np.isnan(cf.read_curve(holed, accuracy, 35.0)[0])
    assert cf.read_curve(holed, accuracy, 55.0)[0] == pytest.approx(0.775)

    # a readout is reported only when at least 1900 of 2000 replicates reach the target
    rng = np.random.default_rng(1)
    replicates = rng.normal(0.7, 0.02, 2000)
    holes = replicates.copy()
    holes[:101] = np.nan  # 1899 reach
    block = cf.readout_block(0.7, holes)
    assert block["replicates_reaching"] == 1899 and block["bootstrap_replicates"] == 2000
    assert block["reported"] is False and block["estimate"] is None and block["ci_low"] is None
    holes[100] = 0.7  # 1900 reach
    block = cf.readout_block(0.7, holes)
    assert block["replicates_reaching"] == 1900 and block["reported"] is True
    finite = holes[np.isfinite(holes)]
    assert block["ci_low"] == pytest.approx(np.percentile(finite, 2.5))
    assert block["ci_high"] == pytest.approx(np.percentile(finite, 97.5))
    # a point estimate outside the curve is not reported, whatever the replicates do
    block = cf.readout_block(float("nan"), replicates, reach="not reached: above the curve's range")
    assert block["reported"] is False and block["estimate"] is None
    assert block["reach"] == "not reached: above the curve's range"

    # end to end: a rule whose curve never reaches P1's flash count is not read, in any replicate
    participants = [f"S:{k}" for k in range(8)]
    folds = {p: k % 2 for k, p in enumerate(participants)}
    taus = (0.5, 0.7, 0.9)

    def frame(flashes, accuracy):
        return pd.DataFrame({"flashes_per_attempt": flashes, "accuracy_per_attempt": accuracy,
                             "seconds_per_delivered_character": 10.0, "cap_failures": 0, "n_emissions": 10,
                             "n_characters": 10}, index=pd.Index(participants, name="participant"))

    rng = np.random.default_rng(3)
    noise = rng.normal(0.0, 0.5, len(participants))
    frontier = {
        "P1": {tau: frame(40 + 20 * k + noise, 0.6 + 0.1 * k) for k, tau in enumerate(taus)},
        "P0": {tau: frame(45 + 20 * k + noise, 0.65 + 0.1 * k) for k, tau in enumerate(taus)},
        "P3v": {tau: frame(70 + 5 * k + noise, 0.9) for k, tau in enumerate(taus)},  # always slower than P1 at 0.7
    }
    transferred = {"P1": {"correct_prefix": frontier["P1"][0.7]}, "P0": {"correct_prefix": frontier["P0"][0.7]},
                   "P3v": {"correct_prefix": frontier["P3v"][0.7]}}
    block = cf.prior_block(frontier, transferred, folds, n_replicates=200, min_reaching=190)
    unread = block["readouts"]["P3v"]["accuracy_at_P1_flashes"]
    assert unread["estimate"] is None and unread["replicates_reaching"] == 0 and unread["reported"] is False
    assert unread["reach"].startswith("not reached")
    # P1 read at its own flash count is P1's own transferred accuracy, in every replicate
    own = block["readouts"]["P1"]["accuracy_at_P1_flashes"]
    assert own["replicates_reaching"] == 200 and own["estimate"] == pytest.approx(0.7)
    # a contrast needs both readings: none here
    assert block["contrasts"]["P3v_minus_P1"]["accuracy_at_P1_flashes"]["replicates_reaching"] == 0


def test_same_draws_across_rules():
    cf = _cf()
    setup = _setup()
    cache = _prefix_cache(setup)
    cells = {}
    for rule, tau in (("P0", 0.6), ("P1", 0.9), ("P1", 0.5), ("P3v", 0.7), ("P2v", 0.95), ("P4v", 0.55), ("P6v", 0.8)):
        stopping = cf.frontier_stopping(setup.parameters, rule, tau)
        cells[(rule, tau)] = cf.replay_cell(setup, stopping, pass_index=3, cache=cache, max_attempts=6)
    # the rules really differ
    accuracy = {key: rows["correct"].mean() for key, rows in cells.items()}
    assert len({round(value, 6) for value in accuracy.values()}) > 3
    assert len({len(rows) for rows in cells.values()}) > 2
    # every attempt with the same key got the same recording under every rule and threshold
    reference = cells[("P0", 0.6)].set_index("draw_key")[SOURCE]
    compared = 0
    for key, rows in cells.items():
        indexed = rows.set_index("draw_key")[SOURCE]
        common = indexed.index.intersection(reference.index)
        assert len(common) > 0
        pd.testing.assert_frame_equal(indexed.loc[common], reference.loc[common])
        compared += len(common)
    assert compared > 100
    # every row's key is pass|participant|message|position|attempt
    rows = cells[("P1", 0.9)]
    assert (rows["draw_key"] == [f"3|{p}|{m}|{pos}|{a}" for p, m, pos, a in
                                  zip(rows["participant"], rows["message_id"], rows["position"], rows["attempt"])]).all()
    # the run-time check finds no disagreement here, and finds a planted one
    check = cf.same_draws_check(cells.values())
    assert check["n_keys_with_more_than_one_recording"] == 0 and check["n_keys"] >= len(reference)
    assert check["n_rows_compared"] == sum(len(rows) for rows in cells.values())
    planted = cells[("P1", 0.5)].copy()
    planted.loc[planted.index[0], "source_trial_number"] = -7
    bad = cf.same_draws_check([cells[("P0", 0.6)], planted])
    assert bad["n_keys_with_more_than_one_recording"] == 1
    with pytest.raises(SystemExit):
        cf.require_same_draws(bad)
    # another pass draws other recordings for the same character
    other = cf.replay_cell(setup, cf.frontier_stopping(setup.parameters, "P0", 0.6), pass_index=4, cache=cache, max_attempts=6)
    first = cells[("P0", 0.6)]
    assert not first[SOURCE].reset_index(drop=True).equals(other[SOURCE].reset_index(drop=True))


def test_min_seconds_tau_chosen_on_training_participants():
    cf = _cf()
    # five participants in three folds, three thresholds: seconds per delivered character
    seconds = np.array([
        [10.0, 12.0, 30.0, 11.0, 9.0, 20.0],
        [11.0, 10.0, 20.0, 10.0, 8.0, 10.0],
        [12.0, 11.0, 10.0, 12.0, 10.0, 30.0],
    ])
    folds = np.array([0, 0, 1, 1, 2, 2])
    weights = np.ones(6)
    choice = cf.choose_tau_by_fold(seconds, folds, weights)
    # fold 0 is chosen on participants 2..5 only: means 17.5, 12.0, 15.75 -> threshold 1
    assert choice[0] == int(np.argmin(seconds[:, 2:].mean(axis=1)))
    for fold in (0, 1, 2):
        training = folds != fold
        assert choice[fold] == int(np.argmin(seconds[:, training].mean(axis=1)))
    # a held-out participant's own seconds never enter its own fold's choice
    changed = seconds.copy()
    changed[:, 0] = [1.0, 1000.0, 1000.0]
    changed[:, 1] = [1.0, 1000.0, 1000.0]
    assert cf.choose_tau_by_fold(changed, folds, weights)[0] == choice[0]
    # nor under a bootstrap draw in which they appear several times
    drawn = np.array([3.0, 0.0, 1.0, 1.0, 0.0, 1.0])
    base = cf.choose_tau_by_fold(seconds, folds, drawn)
    assert cf.choose_tau_by_fold(changed, folds, drawn)[0] == base[0]
    # the reading takes each participant at its own fold's threshold, weighted by its draws
    value, chosen = cf.min_seconds_reading(seconds, folds, drawn)
    expected = sum(drawn[p] * seconds[chosen[folds[p]], p] for p in range(6)) / drawn.sum()
    assert value == pytest.approx(expected)
    # ties go to the lower threshold
    flat = np.ones((3, 6))
    assert all(index == 0 for index in cf.choose_tau_by_fold(flat, folds, weights).values())
    # a fold without any drawn participant needs no choice; one whose training set is empty is refused
    empty_fold = np.array([1.0, 1.0, 0.0, 0.0, 1.0, 1.0])
    assert 1 not in cf.choose_tau_by_fold(seconds, folds, empty_fold)
    only_fold_zero = np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    assert np.isnan(cf.min_seconds_reading(seconds, folds, only_fold_zero)[0])

    # end to end: the block's choices and readings are the brute-force ones
    participants = [f"S:{k}" for k in range(6)]
    taus = (0.5, 0.7, 0.9)

    def frame(row):
        return pd.DataFrame({"flashes_per_attempt": 40.0 + row, "accuracy_per_attempt": 0.7,
                             "seconds_per_delivered_character": seconds[row], "cap_failures": 0, "n_emissions": 5,
                             "n_characters": 5}, index=pd.Index(participants, name="participant"))

    frontier = {rule: {tau: frame(k) for k, tau in enumerate(taus)} for rule in ("P1", "P0")}
    transferred = {rule: {"correct_prefix": frontier[rule][0.7]} for rule in ("P1", "P0")}
    block = cf.prior_block(frontier, transferred, dict(zip(participants, folds.tolist())), n_replicates=50,
                           min_reaching=48)
    readout = block["readouts"]["P1"]["min_seconds_per_character"]
    point, chosen = cf.min_seconds_reading(seconds, folds, weights)
    assert readout["estimate"] == pytest.approx(point)
    assert readout["tau_by_fold"] == {str(fold): taus[index] for fold, index in chosen.items()}
    assert readout["replicates_reaching"] == 50


def test_cap_failures_counted():
    cf = _cf()
    setup = _setup(signal=0.3)

    def misleading(contexts):
        # near-certain on a wrong symbol after every context: a fused rule cannot type through it
        rows = []
        for context in contexts:
            row = np.full(N, 1e-9)
            row[symbol_index("Q")] = 1.0 - 1e-9 * (N - 1)
            rows.append(row)
        return np.stack(rows)

    cache = _prefix_cache(setup, misleading)
    stopping = cf.frontier_stopping(setup.parameters, "P1", 0.5)
    rows = cf.replay_cell(setup, stopping, pass_index=0, cache=cache, max_attempts=3)
    capped = rows[rows["correction_capped"]]
    assert len(capped) > 0
    # a capped character is delivered wrong after the last attempt, and the replay goes on from the
    # correct prefix: every context is a correct prefix (the cache holds nothing else)
    assert (capped["attempt"] == 3).all() and capped["final"].all() and not capped["correct"].any()
    assert rows["context_correct"].all()
    values = cf.participant_values(rows)
    assert int(values["cap_failures"].sum()) == len(capped)
    per_participant = capped.groupby("participant").size()
    for participant, count in per_participant.items():
        assert values.loc[participant, "cap_failures"] == count
    # every character is delivered exactly once
    assert int(values["n_characters"].sum()) == sum(len(text) for _, _, text in setup.assigned)
    # the curve counts them per threshold, summed over passes and participants
    other = cf.replay_cell(setup, stopping, pass_index=1, cache=cache, max_attempts=3)
    both = cf.participant_values(pd.concat([rows, other], ignore_index=True))
    point = cf.curve_point(0.5, both)
    assert point["cap_failures"] == len(capped) + int(other["correction_capped"].sum())
    assert point["tau"] == 0.5 and set(point) >= {"flashes_per_attempt", "accuracy_per_attempt",
                                                   "seconds_per_delivered_character", "cap_failures"}
    # under the emitted context a capped character's wrong symbol enters the context, which the
    # prefix-only cache does not hold: that replay refuses rather than scoring it
    with pytest.raises(MissingContextError):
        cf.replay_cell(setup, stopping, pass_index=0, cache=cache, max_attempts=3, cap_context="emitted")


# ---------------------------------------------------------------- further tests


def test_p6v_reaches_the_replay_with_its_delta():
    cf = _cf()
    setup = _setup()
    cache = _prefix_cache(setup)
    p1 = cf.replay_cell(setup, cf.frontier_stopping(setup.parameters, "P1", 0.7), pass_index=0, cache=cache)
    # P6 with an unbounded pull is P1
    loose = {p: StoppingRule(rule="P6", tau=0.7, delta=1e9) for p in PARTICIPANTS}
    p6 = cf.replay_cell(setup, loose, pass_index=0, cache=cache)
    pd.testing.assert_frame_equal(p6.drop(columns=["decision", "ncf", "prior_share"]),
                                  p1.drop(columns=["decision", "ncf", "prior_share"]))
    # a finite cap commits no earlier than P1 on the same recording and context
    small = json.loads(json.dumps(setup.parameters))
    for participant in small["P6v"]:
        small["P6v"][participant]["delta"] = 0.05
    tight = cf.replay_cell(setup, cf.frontier_stopping(small, "P6v", 0.7), pass_index=0, cache=cache)
    assert set(tight["decision"]) == {"P6v"}
    first = ["participant", "message_id", "position"]
    joined = tight[tight["attempt"] == 1].merge(p1[p1["attempt"] == 1], on=first, suffixes=("", "_p1"))
    assert len(joined) == sum(len(text) for _, _, text in setup.assigned)
    assert (joined["n_flashes"] >= joined["n_flashes_p1"]).all()
    assert (joined["n_flashes"] > joined["n_flashes_p1"]).any()
    # without its delta, P6 is refused by the engine
    with pytest.raises(ValueError, match="delta"):
        cf.replay_cell(setup, {p: StoppingRule(rule="P6", tau=0.7) for p in PARTICIPANTS}, pass_index=0, cache=cache)


def test_frontier_and_transferred_stopping_keep_the_second_parameter():
    cf = _cf()
    parameters = _setup().parameters
    for rule in cf.RULES:
        stopping = cf.frontier_stopping(parameters, rule, 0.95)
        for participant, chosen in parameters[rule].items():
            got = stopping[participant]
            assert got.tau == 0.95
            assert got.cap_fallback == ("neural" if rule.endswith("v") else "fused")
            assert got.rule == rule.rstrip("v")
            for name in ("tau_n", "kappa", "delta"):
                assert getattr(got, name) == chosen.get(name)
        transferred = cf.transferred_stopping(parameters, rule)
        assert all(transferred[p].tau == parameters[rule][p]["tau"] for p in parameters[rule])
    broken = json.loads(json.dumps(parameters))
    del broken["P4v"][PARTICIPANTS[0]]["kappa"]
    with pytest.raises(SystemExit, match="kappa"):
        cf.frontier_stopping(broken, "P4v", 0.7)


def _digests(participants, folds):
    rules = ("P0", "P1", "P2v", "P3v", "P4v")
    choice = {"P0": {"tau": 0.8}, "P1": {"tau": 0.7}, "P2v": {"tau": 0.7, "tau_n": 0.1},
              "P3v": {"tau": 0.6}, "P4v": {"tau": 0.7, "kappa": 0.5}}
    dynamic = {"nested": {"toy": {"prior": {"choices_true_context": {
        rule: {"by_participant": {p: {"fold": folds[p], "cell": 1, **choice[rule]} for p in participants},
               "by_fold": [{"fold": k, **choice[rule]} for k in range(2)]} for rule in rules}}}}}
    by_fold = {rule: {"by_fold": [{"fold": k, "cell": 1, **choice[rule]} for k in range(2)]} for rule in rules}
    by_fold["P6v"] = {"by_fold": [{"fold": 0, "cell": 9, "tau": 0.7, "delta": 1.0},
                                  {"fold": 1, "cell": 9, "tau": 0.6, "delta": 0.5}]}
    arms = {"arms": {"prior": {"folds": dict(folds), "choices_true_context": {"fixed_folds": by_fold}}}}
    return dynamic, arms


def test_rule_parameters_read_from_both_digests():
    cf = _cf()
    participants = list(PARTICIPANTS)
    folds = {p: k % 2 for k, p in enumerate(participants)}
    dynamic, arms = _digests(participants, folds)
    parameters, read_folds, check = cf.rule_parameters(dynamic, arms, "toy", "prior", participants)
    assert read_folds == folds
    assert parameters["P2v"][participants[0]]["tau_n"] == 0.1
    assert parameters["P6v"][participants[1]] == {"fold": 1, "tau": 0.6, "delta": 0.5}
    assert parameters["P6v"][participants[0]]["delta"] == 1.0
    assert check["stopping_arms_agrees_with_dynamic_stopping"] is True
    # the two digests must deal participants into the same folds
    moved = json.loads(json.dumps(arms))
    moved["arms"]["prior"]["folds"][participants[0]] = 1
    with pytest.raises(SystemExit, match="fold"):
        cf.rule_parameters(dynamic, moved, "toy", "prior", participants)
    # a participant of the replay without a nested choice is refused
    with pytest.raises(SystemExit):
        cf.rule_parameters(dynamic, arms, "toy", "prior", participants + ["S:Z9"])


def test_reference_prefix_cache_takes_space_endings_from_the_word_boundary_cache(tmp_path):
    cf = _cf()
    from scripts import free_composition as fc

    base = {"prior": "M", "checkpoint_revision": "r", "device": "mps", "dtype": "float16"}
    word_boundary = dict(base, word_boundary_aware=True)
    prefixes = ["", "H", "HI", "HI ", "HI T", "HI  "]

    def save(path, contexts, meta, value):
        cache = PriorCache(lambda batch: np.full((len(batch), N), 1.0 / N))
        cache.cache.update({context: np.eye(N)[value] * 0.5 + 0.5 / N for context in contexts})
        fc.save_prior_cache(path, cache, meta)

    # "HO  " has a first-character score only: as a prefix ending in a space it must still be refused
    save(tmp_path / "fc.parquet", ["", "H", "HI", "HI ", "HI T", "HO  "], base, 1)
    save(tmp_path / "fc_missing.parquet", ["HI  "], base, 2)
    save(tmp_path / "wb.parquet", ["HI ", "HI  "], word_boundary, 3)
    composite, report = cf.reference_prefix_cache(prefixes, [tmp_path / "fc.parquet", tmp_path / "fc_missing.parquet"],
                                                  tmp_path / "wb.parquet", word_boundary)
    assert set(composite) == set(prefixes)
    for context in prefixes:
        expected = 3 if context.endswith(" ") else 1
        assert int(np.argmax(composite[context])) == expected
    assert report["n_from_word_boundary_cache"] == 2 and report["n_missing"] == 0
    # a space-ending prefix that the word-boundary cache lacks is refused, never taken from the other projection
    with pytest.raises(SystemExit, match="HO  "):
        cf.reference_prefix_cache(prefixes + ["HO  "], [tmp_path / "fc.parquet"], tmp_path / "wb.parquet", word_boundary)


def test_adding_a_prior_leaves_the_other_prior_block_unchanged(tmp_path):
    cf = _cf()
    run = {"code_sha": "a" * 40, "environment": {"python": "3.9.6"}, "inputs_sha256": {"x.parquet": "1" * 64}}
    first = cf.merge_digest(None, "ngram5_kn", {"curves": {"P1": [{"tau": 0.5}]}, "readouts": {"P1": {}}}, run)
    path = tmp_path / "digest.json"
    cf.write_digest(path, first)
    stored = json.loads(path.read_text())
    later = dict(run, code_sha="b" * 40, inputs_sha256={"x.parquet": "1" * 64, "wb.parquet": "2" * 64})
    second = cf.merge_digest(stored, "Qwen/Qwen2.5-32B", {"curves": {"P1": [{"tau": 0.7}]}, "readouts": {"P1": {}}}, later)
    assert json.dumps(second["curves"]["ngram5_kn"], sort_keys=True) == json.dumps(stored["curves"]["ngram5_kn"], sort_keys=True)
    assert second["runs"]["ngram5_kn"] == stored["runs"]["ngram5_kn"]
    assert second["runs"]["Qwen/Qwen2.5-32B"]["code_sha"] == "b" * 40
    assert second["priors"] == ["Qwen/Qwen2.5-32B", "ngram5_kn"]
    assert second["inputs_sha256"]["wb.parquet"] == "2" * 64
    # a run that read another version of a shared input is refused
    clash = dict(later, inputs_sha256={"x.parquet": "9" * 64})
    with pytest.raises(SystemExit, match="x.parquet"):
        cf.merge_digest(stored, "Qwen/Qwen2.5-32B", {"curves": {}}, clash)
    # only a frontier digest is merged into
    with pytest.raises(SystemExit):
        cf.merge_digest({"description": "something else"}, "ngram5_kn", {"curves": {}}, run)


def test_bootstrap_weights_follow_the_participant_bootstrap():
    cf = _cf()
    from scripts import free_composition as fc

    values = pd.Series(np.random.default_rng(5).normal(size=11), index=[f"p{k}" for k in range(11)])
    weights = cf.bootstrap_weights(11, n_replicates=300)
    replicates = cf.replicate_means(weights, values.to_numpy())
    stored = fc.participant_bootstrap(values, n_replicates=300)
    assert np.percentile(replicates, 2.5) == pytest.approx(stored["ci_low"], abs=1e-12)
    assert np.percentile(replicates, 97.5) == pytest.approx(stored["ci_high"], abs=1e-12)
    assert (weights.sum(axis=1) == 11).all()


def test_transferred_rows_equal_the_frontier_rows_at_the_participants_threshold():
    cf = _cf()
    setup = _setup()
    cache = _prefix_cache(setup)
    transferred = cf.replay_cell(setup, cf.transferred_stopping(setup.parameters, "P4v"), pass_index=2, cache=cache)
    frontier = {tau: cf.replay_cell(setup, cf.frontier_stopping(setup.parameters, "P4v", tau), pass_index=2, cache=cache)
                for tau in (0.6, 0.7)}
    check = cf.transferred_equals_frontier(transferred, frontier, setup.parameters["P4v"])
    assert check["n_participants_compared"] == len(PARTICIPANTS) and check["n_identical"] == len(PARTICIPANTS)
    # a different second parameter on the frontier is not the transferred point
    changed = json.loads(json.dumps(setup.parameters))
    for p in changed["P4v"]:
        changed["P4v"][p]["kappa"] = 0.9
    other = {0.6: cf.replay_cell(setup, cf.frontier_stopping(changed, "P4v", 0.6), pass_index=2, cache=cache)}
    assert cf.transferred_equals_frontier(transferred, other, setup.parameters["P4v"])["n_identical"] < len(PARTICIPANTS)


def test_stream_reference_sets_keyed_levels_beside_the_stored_stream_cells():
    cf = _cf()
    from scripts import free_composition as fc

    setup = _setup()
    cache = _prefix_cache(setup)
    stopping = cf.transferred_stopping(setup.parameters, "P1")
    keyed = cf.participant_values(pd.concat([cf.replay_cell(setup, stopping, p, cache) for p in range(2)], ignore_index=True))
    rule = {p: StoppingRule(rule="P1", tau=0.7) for p in PARTICIPANTS}
    stream_rows = []
    for p in range(2):
        rows = fc._replay_cell(assigned=setup.assigned, records=setup.records, target_set="conversational",
                               policy="immediate", pass_index=p, cache=PriorCache(_context_prior),
                               neural_temperature=None, prior_temperature=1.0, max_attempts=20, stopping=rule,
                               partial_temperatures=setup.partial)
        stream_rows.append(rows)
    stream = cf.participant_values(pd.concat(stream_rows, ignore_index=True))
    block = cf.stream_reference_block(stream, {"correct_prefix": keyed}, sorted(PARTICIPANTS), n_replicates=100)
    assert block["stored_stream"]["accuracy_per_attempt"]["estimate"] == pytest.approx(stream["accuracy_per_attempt"].mean())
    difference = block["keyed_correct_prefix_minus_stored_stream"]["accuracy_per_attempt"]
    assert difference["estimate"] == pytest.approx((keyed["accuracy_per_attempt"] - stream["accuracy_per_attempt"]).mean())
    assert "unpaired by draw" in block["note"]
    # the keyed and stream draws are different recordings: this is a level, not a paired contrast
    assert not np.allclose(keyed["accuracy_per_attempt"], stream["accuracy_per_attempt"])


# ---------------------------------------------------------------- scoring outside the seed caches


def test_grid_floor_share_from_the_stored_replicate_choices():
    cf = _cf()
    readout = {"estimate": 27.9, "tau_by_fold": {"0": 0.5, "1": 0.5, "2": 0.55},
               "tau_choices_over_replicates": {"0": {"0.50": 90, "0.55": 10}, "1": {"0.50": 100}, "2": {"0.55": 60, "0.60": 40}}}
    fields = cf.grid_floor_fields(readout)
    assert fields["tau_at_grid_floor_share"] == pytest.approx(190 / 300)
    assert fields["tau_at_grid_floor_folds_point"] == 2 and fields["n_folds"] == 3
    assert fields["grid_floor"] == cf.TAU_GRID[0]
    # prior_block carries the fields: a rule whose seconds keep falling to the floor picks it everywhere
    participants = [f"S:{k}" for k in range(6)]
    folds = {p: k % 3 for k, p in enumerate(participants)}
    taus = (0.5, 0.7, 0.9)

    def frame(k, seconds):
        return pd.DataFrame({"flashes_per_attempt": 40.0 + 10 * k, "accuracy_per_attempt": 0.6 + 0.1 * k,
                             "seconds_per_delivered_character": seconds, "cap_failures": 0, "n_emissions": 5,
                             "n_characters": 5}, index=pd.Index(participants, name="participant"))

    frontier = {"P1": {tau: frame(k, 30.0 - 5 * k) for k, tau in enumerate(taus)},
                "P0": {tau: frame(k, 20.0 + 5 * k) for k, tau in enumerate(taus)}}
    transferred = {rule: {"correct_prefix": frontier[rule][0.7]} for rule in ("P1", "P0")}
    block = cf.prior_block(frontier, transferred, folds, n_replicates=50, min_reaching=48)
    p0 = block["readouts"]["P0"]["min_seconds_per_character"]
    p1 = block["readouts"]["P1"]["min_seconds_per_character"]
    assert p0["tau_at_grid_floor_share"] == 1.0 and p0["tau_at_grid_floor_folds_point"] == 3
    assert p1["tau_at_grid_floor_share"] == 0.0 and p1["tau_at_grid_floor_folds_point"] == 0
    # the stored digest is annotated from its own choices, and nothing else may change
    stored = cf.merge_digest(None, "ngram5_kn", block, {"code_sha": "a" * 40, "inputs_sha256": {}})
    for rule in ("P0", "P1"):
        for key in ("tau_at_grid_floor_share", "tau_at_grid_floor_folds_point", "n_folds", "grid_floor"):
            del stored["readouts"]["ngram5_kn"][rule]["min_seconds_per_character"][key]
    stored["definitions"] = {"draws": "an older text"}
    refreshed = cf.refresh_digest(stored, {"code_sha": "b" * 40})
    assert refreshed["readouts"]["ngram5_kn"]["P0"]["min_seconds_per_character"]["tau_at_grid_floor_share"] == 1.0
    assert refreshed["definitions"] == cf.DEFINITIONS and "grid_floor" in refreshed["definitions"]
    assert refreshed["annotations"][-1]["code_sha"] == "b" * 40
    cf.require_only_annotations(stored, refreshed)
    planted = json.loads(json.dumps(refreshed))
    planted["readouts"]["ngram5_kn"]["P0"]["min_seconds_per_character"]["estimate"] += 1e-9
    with pytest.raises(SystemExit, match="estimate"):
        cf.require_only_annotations(stored, planted)


def test_stream_reference_names_the_projection_of_each_side():
    cf = _cf()
    participants = sorted(PARTICIPANTS)

    def values(level):
        return pd.DataFrame({"flashes_per_attempt": 40.0, "accuracy_per_attempt": level,
                             "seconds_per_delivered_character": 30.0, "delivered_accuracy": 0.99, "cap_failures": 1,
                             "n_emissions": 10, "n_characters": 10}, index=pd.Index(participants, name="participant"))

    first = {"prior": "Qwen/Qwen2.5-32B", "checkpoint_revision": "r", "device": "mps", "dtype": "float16"}
    word_boundary = dict(first, word_boundary_aware=True)
    block = cf.stream_reference_block(values(0.70), {"emitted": values(0.75)}, participants, n_replicates=50,
                                      stored_meta=first, keyed_meta=word_boundary, stored_temperature=2.3988)
    assert block["stored_stream_projection"] == "first-character" and block["keyed_projection"] == "word-boundary"
    assert block["same_projection"] is False
    assert "first-character" in block["note"] and "word-boundary" in block["note"] and "pooled" in block["note"]
    assert "mixes the projection" in block["note"] and "5-gram" not in block["note"]
    assert block["stored_prior_temperature"] == 2.3988
    same = cf.stream_reference_block(values(0.70), {"emitted": values(0.75)}, participants, n_replicates=50,
                                     stored_meta=cf.NGRAM_META, keyed_meta=cf.NGRAM_META, stored_temperature=1.16)
    assert same["same_projection"] is True and same["keyed_projection"] == same["stored_stream_projection"]
    assert "character-level" in same["keyed_projection"] and "mixes the projection" not in same["note"]
    assert "unpaired by draw" in same["note"]


def test_reference_emitted_cache_scores_misses_with_the_projection_scorer(tmp_path, monkeypatch):
    cf = _cf()
    setup = _setup(signal=0.3)
    first = {"prior": "Qwen/Qwen2.5-32B", "checkpoint_revision": "r", "device": "mps", "dtype": "float16"}
    word_boundary = dict(first, word_boundary_aware=True)
    prefixes = cf.correct_prefixes([text for _, _, text in setup.assigned])

    def misleading(contexts):
        rows = []
        for context in contexts:
            row = np.full(N, 1e-9)
            row[symbol_index("Q")] = 1.0 - 1e-9 * (N - 1)
            rows.append(row)
        return np.stack(rows)

    prefix = dict(zip(prefixes, misleading(prefixes)))
    cf._save_cache(tmp_path / "fc.parquet", {"XQ": misleading(["x"])[0], "XQ ": misleading(["x"])[0]}, first)
    cf._save_cache(tmp_path / "wb.parquet", {"ZZ ": misleading(["x"])[0]}, word_boundary)
    calls = {"contexts": [], "arguments": None}

    def fake_reference(model, revision, device, dtype, word_boundary_aware=False):
        calls["arguments"] = (model, revision, device, dtype, word_boundary_aware)

        def score(contexts):
            calls["contexts"].extend(contexts)
            return misleading(contexts)

        return score, (word_boundary if word_boundary_aware else first)

    monkeypatch.setattr(cf.fc, "reference_prior_batch_fn", fake_reference)
    options = {"model": "Qwen/Qwen2.5-32B", "revision": "r", "device": "mps", "dtype": "float16"}
    cache, base = cf.emitted_cache("Qwen/Qwen2.5-32B", prefix, word_boundary,
                                   [tmp_path / "fc.parquet", tmp_path / "wb.parquet"], tmp_path / "own.parquet", options)
    assert calls["arguments"] == ("Qwen/Qwen2.5-32B", "r", "mps", "float16", True)
    # a first-character cache seeds only contexts that do not end in a space; a word-boundary cache seeds all
    assert "XQ" in cache.cache and "XQ " not in cache.cache and "ZZ " in cache.cache
    assert set(prefixes) <= base
    # closed loop: after a cap the wrong symbol enters the context, and only those misses are scored
    rows = cf.replay_cell(setup, cf.frontier_stopping(setup.parameters, "P1", 0.5), pass_index=0, cache=cache,
                          max_attempts=3, cap_context="emitted")
    assert rows["correction_capped"].sum() > 0 and len(calls["contexts"]) > 0
    assert not set(calls["contexts"]) & set(prefixes) and not set(calls["contexts"]) & {"XQ", "ZZ "}
    assert len(calls["contexts"]) == len(set(calls["contexts"]))
    # without the scorer's revision the reference prior is never scored on the CPU
    with pytest.raises(SystemExit, match="GPU"):
        cf.emitted_cache("Qwen/Qwen2.5-32B", prefix, word_boundary, [], tmp_path / "own.parquet", {})
    # a scorer whose meta is not the prefix cache's is refused
    with pytest.raises(SystemExit, match="meta"):
        cf.emitted_cache("Qwen/Qwen2.5-32B", prefix, dict(word_boundary, dtype="bfloat16"), [], tmp_path / "own.parquet", options)
    # a seed cache scored with another prior is refused
    cf._save_cache(tmp_path / "other.parquet", {"A": misleading(["x"])[0]}, dict(first, prior="other"))
    with pytest.raises(SystemExit, match="other.parquet"):
        cf.emitted_cache("Qwen/Qwen2.5-32B", prefix, word_boundary, [tmp_path / "other.parquet"], tmp_path / "own.parquet", options)
    # the command line carries the scorer's options
    parsed = cf.build_parser().parse_args(
        ["replay", "--prior", "Qwen/Qwen2.5-32B", "--temperatures", "t.json", "--out-dir", "o", "--passes", "2",
         "--prior-cache", "p", "--part", "transferred", "--context-modes", "emitted", "--revision", "abc"])
    assert (parsed.model, parsed.revision, parsed.device, parsed.dtype) == ("Qwen/Qwen2.5-32B", "abc", "mps", "float16")


# ---------------------------------------------------------------- both projections of the reference prior


def test_both_projections_of_the_reference_prior(tmp_path):
    cf = _cf()
    reference = "Qwen/Qwen2.5-32B"
    first = {"prior": reference, "checkpoint_revision": "r", "device": "mps", "dtype": "float16"}
    word_boundary = dict(first, word_boundary_aware=True)
    # the block keys Figure 7 reads
    assert cf.digest_key(reference, "word_boundary") == reference
    assert cf.digest_key(reference, "first_character") == "Qwen/Qwen2.5-32B (first-character)"
    assert cf.digest_key(cf.NGRAM_PRIOR, None) == cf.NGRAM_PRIOR
    assert cf.resolve_projection(reference, None) == "word_boundary"
    assert cf.resolve_projection(cf.NGRAM_PRIOR, None) is None
    with pytest.raises(SystemExit):
        cf.resolve_projection(cf.NGRAM_PRIOR, "first_character")
    assert cf.file_tag(reference, "first_character") != cf.file_tag(reference, "word_boundary")

    prefixes = ["", "H", "HI", "HI ", "HI T", "HI  "]
    rows = {context: np.eye(N)[k + 1] * 0.5 + 0.5 / N for k, context in enumerate(prefixes)}
    cf._save_cache(tmp_path / "fc.parquet", {c: rows[c] for c in prefixes[:5]}, first)
    cf._save_cache(tmp_path / "fc_missing.parquet", {"HI  ": rows["HI  "]}, first)
    cf._save_cache(tmp_path / "wb.parquet", {c: np.eye(N)[30] * 0.5 + 0.5 / N for c in ("HI ", "HI  ")}, word_boundary)
    fc_paths = [tmp_path / "fc.parquet", tmp_path / "fc_missing.parquet"]
    first_cache, meta, report = cf.first_character_prefix_cache(prefixes, fc_paths)
    assert meta == first and set(first_cache) == set(prefixes) and report["n_missing"] == 0
    wb_cache, _ = cf.reference_prefix_cache(prefixes, fc_paths, tmp_path / "wb.parquet", word_boundary)
    # a prefix that does not end in a space has one score under both projections; one that does differs
    for context in prefixes:
        same = np.array_equal(first_cache[context], wb_cache[context])
        assert same == (not context.endswith(" ")), context
    # the first-character block never takes a word-boundary cache, and a missing prefix is refused
    with pytest.raises(SystemExit, match="word-boundary"):
        cf.first_character_prefix_cache(prefixes, fc_paths + [tmp_path / "wb.parquet"])
    with pytest.raises(SystemExit, match="HI  "):
        cf.first_character_prefix_cache(prefixes, [tmp_path / "fc.parquet"])
    # a prefix cache must carry the projection the run names
    cf.require_projection(first, reference, "first_character")
    cf.require_projection(word_boundary, reference, "word_boundary")
    with pytest.raises(SystemExit, match="projection"):
        cf.require_projection(word_boundary, reference, "first_character")
    with pytest.raises(SystemExit, match="projection"):
        cf.require_projection(first, reference, "word_boundary")

    # the three blocks sit side by side; adding one leaves the others as they are
    run = {"code_sha": "a" * 40, "inputs_sha256": {"shared.parquet": "1" * 64}}
    digest = cf.merge_digest(None, cf.NGRAM_PRIOR, {"curves": {"P1": [{"tau": 0.5}]}}, run)
    assert set(digest["pending_priors"]) == {reference, "Qwen/Qwen2.5-32B (first-character)"}
    digest = cf.merge_digest(digest, cf.digest_key(reference, "word_boundary"), {"curves": {"P1": [{"tau": 0.6}]}}, run)
    before = json.dumps({k: v for k, v in digest["curves"].items()}, sort_keys=True)
    digest = cf.merge_digest(digest, cf.digest_key(reference, "first_character"), {"curves": {"P1": [{"tau": 0.7}]}}, run)
    assert json.dumps({k: v for k, v in digest["curves"].items() if k != "Qwen/Qwen2.5-32B (first-character)"},
                      sort_keys=True) == before
    assert digest["priors"] == ["Qwen/Qwen2.5-32B", "Qwen/Qwen2.5-32B (first-character)", "ngram5_kn"]
    assert digest["pending_priors"] == {}
    # the command line names the projection
    parsed = cf.build_parser().parse_args(["prescore", "--prior", reference, "--projection", "first_character",
                                           "--out-dir", "o", "--first-character-cache", "a"])
    assert parsed.projection == "first_character"


# ---------------------------------------------------------------- the frontier under the emitted context


def test_emitted_context_frontier_block(tmp_path):
    cf = _cf()
    # its own block key and cell folder; the correct-prefix ones stay where they are
    assert cf.digest_key(cf.NGRAM_PRIOR, None, "emitted") == "ngram5_kn (emitted context)"
    assert cf.digest_key(cf.NGRAM_PRIOR, None, "correct_prefix") == cf.NGRAM_PRIOR
    assert cf.digest_key("Qwen/Qwen2.5-32B", "first_character", "emitted") == "Qwen/Qwen2.5-32B (first-character) (emitted context)"
    assert cf.cell_path(tmp_path, "frontier", "P1", 0, tau=0.5) == tmp_path / "frontier" / "P1__tau0.50__pass00.parquet"
    assert cf.cell_path(tmp_path, "frontier", "P1", 0, tau=0.5, mode="correct_prefix") == tmp_path / "frontier" / "P1__tau0.50__pass00.parquet"
    assert cf.cell_path(tmp_path, "frontier", "P1", 0, tau=0.5, mode="emitted") == tmp_path / "frontier_emitted" / "P1__tau0.50__pass00.parquet"
    assert cf.parse_taus("0.50,0.97") == (0.50, 0.97)
    with pytest.raises(SystemExit):
        cf.parse_taus("0.52")

    # the emitted frontier on the synthetic cohort: misses scored on demand, the transferred emitted rows equal
    # the frontier rows at each participant's threshold, and the draws are the correct-prefix frontier's
    setup = _setup(signal=0.3)
    scored = []

    def scorer(contexts):
        scored.extend(contexts)
        return _context_prior(contexts)

    prefixes = cf.correct_prefixes([text for _, _, text in setup.assigned])
    cache = PriorCache(scorer, initial=dict(zip(prefixes, _context_prior(prefixes))))
    frontier = {tau: cf.replay_cell(setup, cf.frontier_stopping(setup.parameters, "P1", tau), 0, cache, cap_context="emitted",
                                    max_attempts=3) for tau in (0.6, 0.7)}
    transferred = cf.replay_cell(setup, cf.transferred_stopping(setup.parameters, "P1"), 0, cache, cap_context="emitted",
                                 max_attempts=3)
    assert len(scored) > 0 and not set(scored) & set(prefixes)
    check = cf.transferred_equals_frontier(transferred, frontier, setup.parameters["P1"])
    assert check["n_identical"] == check["n_participants_compared"] == len(PARTICIPANTS)
    correct = cf.replay_cell(setup, cf.frontier_stopping(setup.parameters, "P1", 0.6), 0, _prefix_cache(setup), max_attempts=3)
    assert cf.same_draws_check([correct, frontier[0.6], transferred])["n_keys_with_more_than_one_recording"] == 0

    # prior_block reads its targets from the transferred points of the block's own context
    participants = [f"S:{k}" for k in range(6)]
    folds = {p: k % 3 for k, p in enumerate(participants)}

    def frame(flashes, accuracy):
        return pd.DataFrame({"flashes_per_attempt": flashes, "accuracy_per_attempt": accuracy,
                             "seconds_per_delivered_character": 30.0, "cap_failures": 0, "n_emissions": 5,
                             "n_characters": 5}, index=pd.Index(participants, name="participant"))

    taus = (0.5, 0.7, 0.9)
    grid = {rule: {tau: frame(30.0 + 10 * k, 0.5 + 0.1 * k) for k, tau in enumerate(taus)} for rule in ("P1", "P0")}
    transferred_values = {rule: {"correct_prefix": frame(40.0, 0.6), "emitted": frame(35.0, 0.55)} for rule in ("P1", "P0")}
    block = cf.prior_block(grid, transferred_values, folds, n_replicates=50, min_reaching=48, target_mode="emitted")
    assert block["targets"]["P1_flashes_per_attempt"]["estimate"] == pytest.approx(35.0)
    assert block["targets"]["P0_accuracy_per_attempt"]["estimate"] == pytest.approx(0.55)
    default = cf.prior_block(grid, transferred_values, folds, n_replicates=50, min_reaching=48)
    assert default["targets"]["P1_flashes_per_attempt"]["estimate"] == pytest.approx(40.0)


def test_every_other_block_is_unchanged_by_a_merge():
    cf = _cf()
    run = {"code_sha": "a" * 40, "inputs_sha256": {"x.parquet": "1" * 64}}
    old = cf.merge_digest(None, cf.NGRAM_PRIOR, {"curves": {"P1": [{"tau": 0.5, "accuracy_per_attempt": 0.6}]},
                                                  "readouts": {"P1": {"a": {"estimate": 1.0}}}}, run)
    old["annotations"] = [{"code_sha": "c" * 40}]
    new = cf.merge_digest(old, "ngram5_kn (emitted context)", {"curves": {"P1": [{"tau": 0.5, "accuracy_per_attempt": 0.4}]},
                                                               "readouts": {"P1": {"a": {"estimate": 2.0}}}},
                          dict(run, code_sha="b" * 40, inputs_sha256={"x.parquet": "1" * 64, "y.parquet": "2" * 64}))
    cf.require_other_blocks_unchanged(old, new, "ngram5_kn (emitted context)")
    planted = json.loads(json.dumps(new))
    planted["curves"]["ngram5_kn"]["P1"][0]["accuracy_per_attempt"] = 0.61
    with pytest.raises(SystemExit, match="curves.ngram5_kn"):
        cf.require_other_blocks_unchanged(old, planted, "ngram5_kn (emitted context)")
    # replacing a block may drop that block's own inputs, never another block's
    replaced = cf.merge_digest(new, cf.NGRAM_PRIOR, {"curves": {"P1": [{"tau": 0.5, "accuracy_per_attempt": 0.6}]},
                                                      "readouts": {"P1": {"a": {"estimate": 1.0}}}},
                               dict(run, inputs_sha256={"z.parquet": "3" * 64}))
    cf.require_other_blocks_unchanged(new, replaced, cf.NGRAM_PRIOR)
    planted = json.loads(json.dumps(replaced))
    planted["inputs_sha256"].pop("y.parquet")
    with pytest.raises(SystemExit, match="y.parquet"):
        cf.require_other_blocks_unchanged(new, planted, cf.NGRAM_PRIOR)
    planted = json.loads(json.dumps(new))
    planted["annotations"] = []
    with pytest.raises(SystemExit, match="annotations"):
        cf.require_other_blocks_unchanged(old, planted, "ngram5_kn (emitted context)")


def test_merge_and_refresh_carry_the_top_level_provenance():
    cf = _cf()
    run = {"code_sha": "a" * 40, "code_dirty": None, "code_files_sha256": {"scripts/x.py": "1" * 64},
           "environment": {"python": "3.9.6"}, "inputs_sha256": {}}
    merged = cf.merge_digest(None, cf.NGRAM_PRIOR, {"curves": {"P1": []}}, run)
    for field in ("code_sha", "code_dirty", "code_files_sha256", "environment"):
        assert merged[field] == run[field], field
    assert merged["runs"][cf.NGRAM_PRIOR] == run
    later = dict(run, code_sha="b" * 40, code_files_sha256={"scripts/x.py": "2" * 64})
    merged2 = cf.merge_digest(merged, "ngram5_kn (emitted context)", {"curves": {"P1": []}}, later)
    assert merged2["code_sha"] == "b" * 40 and merged2["code_files_sha256"] == {"scripts/x.py": "2" * 64}
    assert merged2["runs"][cf.NGRAM_PRIOR] == run
    cf.require_other_blocks_unchanged(merged, merged2, "ngram5_kn (emitted context)")
    # a stored digest whose top level names a commit without its file hashes gets them from that run
    stored = json.loads(json.dumps(merged))
    del stored["code_files_sha256"], stored["code_dirty"]
    refreshed = cf.refresh_digest(stored, {"code_sha": "c" * 40})
    assert refreshed["code_files_sha256"] == run["code_files_sha256"] and refreshed["code_dirty"] is None
    assert refreshed["code_sha"] == "a" * 40 and refreshed["environment"] == run["environment"]
    # the annotation records the refresh's own commit, not the run's
    assert refreshed["annotations"][-1]["code_sha"] == "c" * 40
    cf.require_only_annotations(stored, refreshed)
    # the added fields must be that run's; a planted hash is refused
    planted = json.loads(json.dumps(refreshed))
    planted["code_files_sha256"] = {"scripts/x.py": "9" * 64}
    with pytest.raises(SystemExit, match="code_files_sha256"):
        cf.require_only_annotations(stored, planted)
    # a top-level commit that no run records is refused
    orphan = json.loads(json.dumps(stored))
    orphan["code_sha"] = "d" * 40
    with pytest.raises(SystemExit, match="no run"):
        cf.refresh_digest(orphan, {"code_sha": "c" * 40})


def test_the_run_inputs_name_the_caches_the_prefix_cache_came_from():
    cf = _cf()
    word_boundary = {"prescore": True, "word_boundary_cache": {"file": "g1/prior_cache_wb.parquet", "sha256": "1" * 64},
                     "first_character_caches": [{"file": "cells/prior_cache__Q.parquet", "sha256": "2" * 64},
                                                {"file": "g1/prior_cache_fc_missing.parquet", "sha256": "3" * 64}]}
    assert cf.prescore_inputs(word_boundary) == {"g1/prior_cache_wb.parquet": "1" * 64,
                                                 "cells/prior_cache__Q.parquet": "2" * 64,
                                                 "g1/prior_cache_fc_missing.parquet": "3" * 64}
    ngram = {"seed_caches": [{"file": "strict/prior_cache__ngram5_kn.parquet", "sha256": "4" * 64}],
             "compared_with": {"file": "f7/other.parquet", "sha256": "5" * 64}}
    assert cf.prescore_inputs(ngram) == {"strict/prior_cache__ngram5_kn.parquet": "4" * 64}
    assert cf.prescore_inputs({}) == {}
