"""Tests for scripts/stopping_arms.py: the stopping arms, nested choice on fixed folds and the arms digest."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))
import dynamic_stopping as ds  # noqa: E402
import stopping_arms as sa  # noqa: E402
import authorship.stopping_models as sm  # noqa: E402
from authorship.calibration import calibrated_fusion_frame  # noqa: E402
from authorship.flashes import posterior_path  # noqa: E402
from authorship.sequential import _fold_of_path, calibrate_paths, fit_partial_temperatures  # noqa: E402
from run_stats import CLUSTER, N_BOOTSTRAP  # noqa: E402

N = 36
ARMS_DIGEST = PROJECT / "results" / "digests" / "stopping_arms_digest.json"
DYNAMIC_STOPPING_DIGEST = PROJECT / "results" / "digests" / "dynamic_stopping_digest.json"


def _random_path(rng: np.random.Generator, n_flashes: int, target: int, signal: float = 0.8) -> np.ndarray:
    membership = (rng.random((n_flashes, N)) < 0.2).astype(float)
    scores = rng.normal(0.0, 1.0, n_flashes) + signal * membership[:, target]
    return posterior_path(scores, membership, np.ones(n_flashes, dtype=bool))


def _participant_arrays(rng: np.random.Generator, n_participants: int, n_cells: int) -> dict[str, np.ndarray]:
    """Participant x cell arrays with every measure cell_metrics reads."""
    correct = rng.random((n_participants, n_cells))
    flashes = np.sort(rng.uniform(10, 120, (n_participants, n_cells)), axis=1)
    out = {measure: rng.random((n_participants, n_cells)) * 0.1 for measure in ds._ARRAY_MEASURES}
    out.update({"correct": correct, "n_flashes": flashes, "n_selections": np.full((n_participants, n_cells), 10.0)})
    return out


# ---------------------------------------------------------------- endpoints and p values


def test_seconds_per_correct_character_nets_out_delete_and_reselect():
    # Each error costs a delete and a reselection, so a correct character takes seconds / (2p - 1).
    values = sa.seconds_per_correct_character(np.array([1.0, 0.9, 0.75, 0.5, 0.3, np.nan]), np.array([20.0] * 6))
    assert values[:3] == pytest.approx([20.0, 25.0, 40.0])
    # At or below 50% accuracy no character is ever net-correct: the time is unbounded. A missing accuracy
    # (a curve that does not reach a matched speed) stays missing.
    assert values[3] == np.inf and values[4] == np.inf and np.isnan(values[5])
    arrays = _participant_arrays(np.random.default_rng(1), 6, 3)
    metrics = sa.arm_metrics(arrays)
    expected = sa.seconds_per_correct_character(metrics["accuracy"], metrics["mean_seconds"])
    assert np.array_equal(metrics["seconds_per_correct_character"], expected, equal_nan=True)
    # 60 x log2(35) bits per correct character: the BCI-Utility of the same accuracy and seconds.
    defined = metrics["accuracy"] > 0.5
    assert np.allclose(60 * np.log2(35) / metrics["seconds_per_correct_character"][defined],
                       metrics["utility_bits_per_min"][defined])
    # Every error is LM-driven or one the EEG had not reached.
    assert np.allclose(metrics["eeg_not_reached_errors_per_100"] + metrics["lm_driven_errors_per_100"],
                       100 * (1 - metrics["accuracy"]))


def test_undefined_seconds_per_correct_character_rank_as_infinite_in_intervals():
    finite = np.linspace(30.0, 60.0, 40)
    # Without infinite replicates the interval is np.percentile's, as in dynamic_stopping.bootstrap_vector.
    plain = sa.ranked_interval(45.0, finite)
    assert plain["ci_low"] == np.percentile(finite, 2.5) and plain["ci_high"] == np.percentile(finite, 97.5)
    assert plain["replicates_ranked_infinite"] == 0
    # Replicates at or below 50% accuracy rank above every finite time instead of being dropped: dropping them
    # would pull the upper bound down to the slowest finite replicate.
    with_infinite = np.concatenate([finite, [np.inf, np.inf], [np.nan]])
    interval = sa.ranked_interval(45.0, with_infinite)
    assert interval["replicates_used"] == 42 and interval["replicates_ranked_infinite"] == 2
    assert interval["ci_high"] is None and interval["ci_high_infinite"] == "+inf"
    dropped = np.percentile(finite, 97.5)
    assert dropped < 60.0 and interval["ci_low"] == sa.ranked_percentile(with_infinite[:-1], 2.5)
    # One infinite replicate in 40 moves the upper bound towards it but keeps it finite when the 97.5th
    # percentile lies between two finite values.
    one = sa.ranked_interval(45.0, np.concatenate([finite[:39], [np.inf]]))
    assert one["ci_high"] is None or one["ci_high"] >= np.percentile(finite[:39], 97.5)
    assert sa.ranked_percentile(np.array([1.0, 2.0, 3.0, np.inf]), 50) == 2.5
    assert sa.ranked_percentile(np.array([1.0, 2.0, np.inf, np.inf]), 75) == np.inf
    assert sa.ranked_percentile(np.array([-np.inf, 1.0, 2.0, 3.0]), 10) == -np.inf
    # An infinite point estimate is null and marked; contrasts of two unbounded times stay missing.
    marked = sa.ranked_interval(np.inf, with_infinite)
    assert marked["estimate"] is None and marked["estimate_infinite"] == "+inf"
    with np.errstate(invalid="ignore"):
        assert np.isnan(np.inf - np.inf)


def test_two_sided_bootstrap_p_counts_replicates_on_both_sides_of_zero():
    draws = np.array([-1.0, 0.5, 1.0, 2.0, 3.0, 0.0, 4.0, 5.0, 6.0, 7.0])
    # Share <= 0 is 2/10, share >= 0 is 9/10: p = 2 x 0.2.
    assert sa.two_sided_bootstrap_p(draws) == pytest.approx(0.4)
    assert sa.two_sided_bootstrap_p(np.arange(1.0, 2001.0)) == pytest.approx(1.0 / 2001)
    assert sa.two_sided_bootstrap_p(np.zeros(5)) == 1.0
    assert sa.two_sided_bootstrap_p(np.array([np.nan, 1.0, -1.0, 2.0])) == pytest.approx(2.0 / 3.0)


# ---------------------------------------------------------------- nested choice on fixed folds


def test_nested_fixed_folds_equals_nested_core_when_nothing_depends_on_the_fold():
    rng = np.random.default_rng(2)
    labels = [f"P{i:02d}" for i in range(17)]
    arrays = _participant_arrays(rng, len(labels), 12)
    candidates = {"A": np.arange(0, 5), "B": np.arange(5, 12)}
    folds = ds._fold_assignment(labels, ds.N_FOLDS, ds.NESTED_SEED)
    chosen, records, metrics = ds._nested_core(arrays, arrays, labels, candidates, ds.N_FOLDS, ds.NESTED_SEED)
    versions = [arrays] * ds.N_FOLDS
    fixed_chosen, fixed_records, fixed_metrics = sa.nested_fixed_folds(versions, versions, folds, candidates)
    for rule in candidates:
        assert np.array_equal(chosen[rule], fixed_chosen[rule])
        assert [r["position"] for r in records[rule]] == [r["position"] for r in fixed_records[rule]]
        for name, value in metrics[rule].items():
            assert fixed_metrics[rule][name] == value or (np.isnan(value) and np.isnan(fixed_metrics[rule][name]))


def test_nested_fixed_folds_choose_and_read_each_fold_on_its_own_version():
    rng = np.random.default_rng(4)
    n, n_cells = 10, 3
    folds = np.arange(n) % 5
    versions = []
    for k in range(5):
        arrays = _participant_arrays(rng, n, n_cells)
        arrays["n_flashes"] = np.full((n, n_cells), 50.0)
        # Under version k the best cell on the training folds is cell k % 3, and held-out rows score 0.9 there.
        arrays["correct"] = np.full((n, n_cells), 0.6)
        arrays["correct"][folds != k, k % 3] = 0.95
        arrays["correct"][folds == k, k % 3] = 0.9
        versions.append(arrays)
    candidates = {"R": np.arange(n_cells)}
    chosen, records, metrics = sa.nested_fixed_folds(versions, versions, folds, candidates)
    assert [r["position"] for r in records["R"]] == [k % 3 for k in range(5)]
    assert np.array_equal(chosen["R"], folds % 3)
    assert metrics["R"]["accuracy"] == pytest.approx(0.9)
    # Bootstrap copies keep their participant's fold; a fold with no drawn participant is skipped.
    rows = np.array([0, 0, 1, 2, 3, 3, 3, 6, 7, 8])
    sub = [{m: v[rows] for m, v in arrays.items()} for arrays in versions]
    _, records_sub, _ = sa.nested_fixed_folds(sub, sub, folds[rows], candidates)
    assert [r["fold"] for r in records_sub["R"]] == sorted(set(folds[rows]))


# ---------------------------------------------------------------- model arms


def test_model_cell_outcomes_match_commit_flash():
    rng = np.random.default_rng(6)
    target = 9
    path = _random_path(rng, 30, target, signal=1.0)
    # One prior pulls hard towards another symbol, so a capped commit can disagree with the neural argmax.
    rival = np.full(N, 0.05 / (N - 1))
    rival[(target + 1) % N] = 0.95
    priors = np.stack([rng.dirichlet(np.full(N, 0.3)) for _ in range(2)] + [rival])
    signals = sm.flash_signals(path, priors)
    scores = rng.random((3, 30)) ** 2
    outcomes = sa.model_cell_outcomes(signals, scores, target)
    taus = np.asarray(sa.MODEL_TAU_GRID)
    assert len(taus) == 14 and taus[0] == 0.1 and (np.diff(taus) > 0).all()
    assert outcomes["n_flashes"].shape == (3, 2 * len(taus))
    eligible = signals["fused_top_p"] >= sm.DOMAIN_FUSED_TOP_P
    teeth = 0
    for k in range(3):
        for j, tau in enumerate(taus):
            for offset, fallback in ((0, "fused"), (len(taus), "neural")):
                commit = sm.commit_flash(scores[k], tau, 30, cap_fallback=fallback, eligible=eligible[k])
                row = commit.n_flashes - 1
                neural = int(signals["neural_argmax"][row])
                emitted = int(signals["fused_argmax"][k, row]) if commit.emits == "fused" else neural
                cell = offset + j
                assert outcomes["n_flashes"][k, cell] == commit.n_flashes
                assert outcomes["capped"][k, cell] == float(commit.capped)
                assert outcomes["correct"][k, cell] == float(emitted == target)
                assert outcomes["neural_correct"][k, cell] == float(neural == target)
                assert outcomes["reversal"][k, cell] == float(emitted != neural)
                assert outcomes["lm_driven_error"][k, cell] == float(emitted != target and neural == target)
                assert np.isnan(outcomes["prior_hastened"][k, cell])
                teeth += int(commit.capped and emitted != int(signals["fused_argmax"][k, row]))
                free = sm.commit_flash(scores[k], tau, 30, cap_fallback=fallback)
                held_back = free.n_flashes < commit.n_flashes or (commit.capped and not free.capped)
                assert outcomes["domain_delayed"][k, cell] == float(held_back)
    assert teeth > 0 and outcomes["domain_delayed"].any()


def test_mixed_training_gives_true_and_permuted_context_equal_weight():
    selections = np.array([0, 0, 0, 1, 1, 2])
    contexts = np.array([0, 3, 7, 0, 0, 5])
    groups, weights = sa.training_groups(selections, contexts, n_draws=20, mixed=True)
    assert len(set(groups)) == 5
    # The true context of a selection weighs 1 in total; each of the 20 permuted draws weighs 1/20.
    assert weights[groups[0]] == 1.0 and weights[groups[1]] == pytest.approx(1 / 20)
    true_groups, true_weights = sa.training_groups(selections[contexts == 0], contexts[contexts == 0], n_draws=20,
                                                   mixed=False)
    assert set(true_weights.values()) == {1.0} and len(set(true_groups)) == 2
    with pytest.raises(ValueError, match="true context"):
        sa.training_groups(selections, contexts, n_draws=20, mixed=False)


def test_participant_model_arrays_match_participant_table():
    rng = np.random.default_rng(12)
    groups = np.array(["S:a", "S:a", "S:b", "S:c", "S:c", "S:c"], dtype=object)
    n_cells = 4
    outcomes = {m: (rng.random((6, n_cells)) < 0.5).astype(float) for m in ds.OUTCOME_COLUMNS}
    outcomes["n_flashes"] = rng.integers(5, 60, (6, n_cells)).astype(float)
    outcomes["ncf"] = rng.random((6, n_cells))
    outcomes["ncf"][1, 2] = np.nan
    mine = sa.participant_model_arrays({**outcomes, "prior_hastened": np.full((6, n_cells), np.nan),
                                        "hastened_non_reversal": np.full((6, n_cells), np.nan)},
                                       groups, np.array(["S:a", "S:b", "S:c"], dtype=object))
    frame = pd.DataFrame({CLUSTER: np.repeat(groups, n_cells), "cell": np.tile(np.arange(n_cells), 6),
                          **{m: outcomes[m].ravel() for m in ds.OUTCOME_COLUMNS}})
    participants, _, reference = ds.participant_arrays(ds.participant_table(frame))
    assert list(participants) == ["S:a", "S:b", "S:c"]
    for measure in ds._ARRAY_MEASURES:
        if measure in sa.MODEL_UNDEFINED + ("non_reversal_share", "hastened_sum"):
            assert np.isnan(mine[measure]).all(), measure
        else:
            assert np.allclose(mine[measure], reference[measure], rtol=0, atol=1e-15, equal_nan=True), measure


def test_model_grid_variants_and_original_grid_candidates():
    grid = sa.model_grid(390)
    assert len(grid) == 2 * 4 * 14 and grid["cell"].tolist() == list(range(390, 390 + len(grid)))
    candidates = sa.model_candidates(grid)
    assert set(candidates) == set(sa.MODEL_RULES)
    for base in sa.MODEL_BASES:
        assert grid.iloc[candidates[base]]["tau"].tolist() == list(sa.MODEL_TAU_GRID)
        assert (grid.iloc[candidates[base]]["weighting"] == "unweighted").all()
        balanced = grid.iloc[candidates[base + "_balanced"]]
        assert (balanced["weighting"] == "balanced").all() and balanced["tau"].tolist() == list(sa.MODEL_TAU_GRID)
        # The original grid is the replayed rules', in the same order, read from the same balanced cells.
        original = grid.iloc[candidates[base + "_balanced_grid05"]]
        assert original["tau"].tolist() == list(ds.TAU_GRID)
        assert set(original.index) <= set(balanced.index)
    assert sa._grid05("P8v-P7v") == "P8v_balanced_grid05-P7v_balanced_grid05"
    assert sa._grid05("P4v-P3v") == "P4v-P3v" and sa._grid05("P7v-P3v") == "P7v_balanced_grid05-P3v"
    assert ds.TAU_GRID == (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.925, 0.95, 0.975, 0.99)


def test_delayed_at_choice_reads_each_participant_at_its_own_choice():
    delayed = np.array([[0.0, 0.5, 1.0], [0.2, 0.4, 0.6], [1.0, 0.0, 0.0], [0.3, 0.3, 0.3], [0.0, 0.0, 0.9]])
    chosen = {"P7v": np.array([12, 11, 10, 12, 12])}
    folds = np.array([0, 1, 2, 3, 4])
    out = sa.delayed_at_choice(delayed, chosen, ["P7v"], 10, folds)
    assert out["P7v"]["by_fold"] == [1.0, 0.4, 1.0, 0.3, 0.9]
    assert out["P7v"]["share"] == pytest.approx(np.mean([1.0, 0.4, 1.0, 0.3, 0.9]))


def _refit_fixture():
    rng = np.random.default_rng(14)
    participants = np.array([f"S:{i:02d}" for i in range(10)], dtype=object)
    groups = np.repeat(participants, 3)
    targets = rng.integers(0, N, len(groups))
    paths = [_random_path(rng, int(rng.integers(20, 40)), int(t), signal=1.2) for t in targets]
    stacks = np.stack([np.stack([rng.dirichlet(np.full(N, 0.3)) for _ in range(3)]) for _ in targets])
    folds = ds._fold_assignment(list(participants), ds.N_FOLDS, ds.NESTED_SEED)
    fold_of = {p: int(f) for p, f in zip(participants, folds)}
    return paths, stacks, targets, groups, participants, folds, fold_of


def test_refit_replicates_rebuild_the_main_fit_and_reading():
    paths, stacks, targets, groups, participants, folds, fold_of = _refit_fixture()
    rows = sa.training_rows(paths, stacks, targets, groups, mixed=False)
    models, _ = sa.fit_models(rows, fold_of, None)
    state = sa.refit_state(paths, stacks, targets, groups, participants, fold_of)
    # Fitted again on every participant once, the fold models are the main fit's, coefficient for coefficient.
    identity = sa.replicate_models(state, np.arange(len(participants)))
    for kind in sa.MODEL_KINDS:
        for k in range(ds.N_FOLDS):
            assert np.array_equal(identity[kind][k][-1].coef_, models[kind][k][-1].coef_)
            assert np.array_equal(identity[kind][k][0].mean_, models[kind][k][0].mean_)
    # With those models a bootstrap draw reads exactly what the main replay and the fixed-fold choice read.
    balanced, _ = sa.fit_models(rows, fold_of, "balanced")
    outcomes, _, _ = sa.model_replay(paths, stacks, targets, groups,
                                     {"true": {"unweighted": models, "balanced": balanced}}, fold_of)
    versions = {c: [sa.participant_model_arrays(outcomes["true"][k][c], groups, participants)
                    for k in range(ds.N_FOLDS)] for c in sa.CONTEXTS}
    grid = sa.model_grid(0)
    candidates = {arm: positions for arm, positions in sa.model_candidates(grid).items() if arm in ("P7v", "P8v")}
    for draw in (np.arange(10), np.array([0, 0, 1, 3, 3, 5, 6, 8, 9, 9]), np.array([2, 2, 2, 4, 7, 7, 1, 1, 6, 6])):
        select = [{m: v[draw] for m, v in arrays.items()} for arrays in versions["true"]]
        evaluate = [{m: v[draw] for m, v in arrays.items()} for arrays in versions["permuted"]]
        _, _, metrics = sa.nested_fixed_folds(select, evaluate, folds[draw], candidates)
        reading = sa.replicate_reading(state, draw, models)
        assert reading["P7v"] == metrics["P7v"]["accuracy"] and reading["P8v"] == metrics["P8v"]["accuracy"]
    # A draw refits only the folds it holds, on the drawn training participants (a copy counts twice).
    draw = np.array([0, 0, 1, 3, 3, 5, 6, 8, 9, 9])
    refitted = sa.replicate_models(state, draw)
    assert sorted(refitted["P7"]) == sorted(set(folds[draw].tolist()))
    some_fold = sorted(refitted["P7"])[0]
    assert not np.array_equal(refitted["P7"][some_fold][-1].coef_, models["P7"][some_fold][-1].coef_)


# ---------------------------------------------------------------- one partition for calibration and choice


def test_neural_temperatures_on_given_folds_reproduce_the_grouped_fit():
    rng = np.random.default_rng(8)
    groups = np.repeat([f"S:{i}" for i in range(7)], 4)
    targets = rng.integers(0, N, len(groups))
    paths = [_random_path(rng, int(rng.integers(20, 45)), int(t)) for t in targets]
    reference = fit_partial_temperatures(paths, targets, groups, flashes_per_bin=18, n_folds=5)
    fold_of = dict(zip(groups.tolist(), _fold_of_path(groups, 5).tolist()))
    mine = sa.neural_temperatures_on_folds(paths, targets, groups, fold_of, flashes_per_bin=18, n_folds=5)
    assert list(mine) == list(reference) and mine.fold_of == reference.fold_of
    calibrated = calibrate_paths(paths, groups, mine)
    assert all(np.array_equal(a, b) for a, b in zip(calibrated, calibrate_paths(paths, groups, reference)))
    # A different partition gives a different fit, and every participant keeps its given fold.
    other = {p: (f + 1) % 5 for p, f in fold_of.items()}
    moved = sa.neural_temperatures_on_folds(paths, targets, groups, other, flashes_per_bin=18, n_folds=5)
    assert moved.fold_of == other and list(moved) != list(reference)


def test_prior_temperatures_on_given_folds_reproduce_calibrated_fusion_frame():
    rng = np.random.default_rng(9)
    n = 60
    frame = pd.DataFrame({
        CLUSTER: np.repeat([f"S:{i}" for i in range(8)], [5, 6, 7, 8, 9, 7, 8, 10]),
        "p_neural": list(rng.dirichlet(np.full(N, 0.5), n)),
        "p_lm": list(rng.dirichlet(np.full(N, 0.2), n)),
        "target_index": rng.integers(0, N, n),
    })
    calibrated = calibrated_fusion_frame(frame, group_column=CLUSTER, n_folds=5, seed=0)
    from sklearn.model_selection import GroupKFold

    fold_of = {}
    for fold, (_, held) in enumerate(GroupKFold(n_splits=5).split(frame, groups=frame[CLUSTER])):
        fold_of.update({p: fold for p in frame[CLUSTER].iloc[held]})
    lm = np.stack(frame["p_lm"].to_numpy())
    temperatures = sa.prior_temperatures_on_folds(lm, frame["target_index"].to_numpy(), frame[CLUSTER].to_numpy(),
                                                  fold_of, n_folds=5)
    assert temperatures == [f["t_lm"] for f in calibrated.attrs["fold_temperatures"]]
    used = np.array([temperatures[fold_of[p]] for p in frame[CLUSTER]])
    assert np.array_equal(used, calibrated["t_lm_used"].to_numpy())
    # Participants outside the partition are training rows of every fold, never held out.
    partial = {p: f for p, f in fold_of.items() if p != "S:7"}
    with_outside = sa.prior_temperatures_on_folds(lm, frame["target_index"].to_numpy(), frame[CLUSTER].to_numpy(),
                                                  partial, n_folds=5)
    assert len(with_outside) == 5 and with_outside != temperatures


def test_fold_agreement_counts_participants_in_matching_folds():
    first = {"a": 0, "b": 0, "c": 1, "d": 2, "e": 2}
    # Fold labels are arbitrary: the best one-to-one matching of labels is used.
    second = {"a": 2, "b": 2, "c": 0, "d": 1, "e": 0}
    assert sa.fold_agreement(first, second) == 4
    assert sa.fold_agreement(first, first) == 5


# ---------------------------------------------------------------- the digest


def _arms_digest() -> dict:
    assert ARMS_DIGEST.exists(), "results/digests/stopping_arms_digest.json has not been written"
    return json.loads(ARMS_DIGEST.read_text())


def test_arms_reproduce_the_dynamic_stopping_cells():
    arms = _arms_digest()
    stored_stopping = json.loads(DYNAMIC_STOPPING_DIGEST.read_text())
    compared = 0
    for prior in ds.PRIORS:
        stored = stored_stopping["nested"]["swlda8"][prior]["scopes"]
        computed = arms["arms"][prior]["nested_dealt_folds"]
        for scope in ds.NESTED_SCOPES:
            for rule in ("P1", "P2v", "P3v", "P4v"):
                for metric in ds.NESTED_METRICS:
                    for key in ("estimate", "ci_low", "ci_high", "bootstrap_replicates", "replicates_used"):
                        assert computed[scope][rule][metric][key] == stored[scope][rule][metric][key], (
                            prior, scope, rule, metric, key)
                        compared += 1
        assert (arms["arms"][prior]["choices_true_context"]["dealt_folds"]["P4v"]
                == stored_stopping["nested"]["swlda8"][prior]["choices_true_context"]["P4v"])
    assert compared == 2 * 3 * 4 * len(ds.NESTED_METRICS) * 5
    # Fixed folds and dealt folds differ only in their intervals: every point estimate of a replayed rule agrees.
    for prior in ds.PRIORS:
        fixed, dealt = arms["arms"][prior]["nested"], arms["arms"][prior]["nested_dealt_folds"]
        for scope in ds.NESTED_SCOPES:
            for rule in sa.RULE_ARMS:
                for metric in ds.NESTED_METRICS:
                    assert fixed[scope][rule][metric]["estimate"] == dealt[scope][rule][metric]["estimate"]
    # The run's own comparison covers more than this test reads (every shared rule, contrast, choice, curve and
    # matched-speed reading), and found no difference at all.
    for prior in ds.PRIORS:
        check = arms["checks"][prior]["dynamic_stopping_reproduction"]
        assert check["n_differing"] == 0 and check["max_abs_difference"] == 0.0
        assert check["n_differing_p1_p2v_p3v_p4v"] == 0 and check["n_values_p1_p2v_p3v_p4v"] >= compared // 2
        assert check["n_values"] > check["n_values_p1_p2v_p3v_p4v"]


def test_arms_digest_reports_every_arm_and_the_headlines():
    arms = _arms_digest()
    assert arms["settings"] == {"replicates": N_BOOTSTRAP, "draws": 20, "participants": None}
    assert arms["complete_run"] is True
    for prior in ds.PRIORS:
        block = arms["arms"][prior]
        for scope in ds.NESTED_SCOPES:
            for arm in sa.ARMS:
                reading = block["nested"][scope][arm]
                for metric in ("accuracy", "lm_driven_errors_per_100", "seconds_per_correct_character",
                               "utility_bits_per_min", "mean_flashes"):
                    assert {"estimate", "ci_low", "ci_high", "replicates_used"} <= set(reading[metric])
        for context in ("true", "permuted"):
            for curve in ("P1", "P3v") + sa.MODEL_RULES:
                reading = block["matched"][context][curve]["45"]["accuracy"]
                assert {"replicates_used", "reliable"} <= set(reading)
    for question, (a, b) in (("Q2", ("P8v", "P7v")), ("Q3", ("P4v", "P3v"))):
        headline = arms["headlines"][question]
        assert headline["contrast"] == f"{a}-{b}" and headline["prior"] == "ngram5_kn"
        assert headline["scope"] == "true_choice_on_permuted" and headline["metric"] == "accuracy"
        assert {"estimate", "ci_low", "ci_high", "p_two_sided", "replicates_used", "holm_input"} <= set(headline)
        assert 1.0 / (N_BOOTSTRAP + 1) <= headline["p_two_sided"] <= 1.0
    # Q2 enters Holm with the p of the refit check, which fits the fold models again in every replicate.
    q2 = arms["headlines"]["Q2"]
    refit = q2["refit_check"]
    assert refit["n_replicates"] == sa.REFIT_REPLICATES == len(refit["replicate_values"])
    assert q2["holm_input"]["p_two_sided"] == refit["p_two_sided"] >= 1.0 / (sa.REFIT_REPLICATES + 1)
    assert refit["check_fixed_models_max_abs_difference"] == 0.0 and refit["check_identity_refit_minus_point"] == 0.0
    assert refit["spread_ratio_sd"] > 0 and refit["estimate"] == q2["estimate"]
    assert arms["headlines"]["Q3"]["holm_input"]["p_two_sided"] == arms["headlines"]["Q3"]["p_two_sided"]
    assert arms["design"]["model_tau_grid"] == list(sa.MODEL_TAU_GRID)
    for prior in ds.PRIORS:
        # The balanced model on the original grid is the earlier digest's P7 to P8v, value for value.
        earlier = arms["checks"][prior]["previous_digest_reproduced"]
        assert earlier["n_values"] > 0 and earlier["n_differing"] == 0
        assert set(arms["arms"][prior]["model_tau_interior"]) == {"main_true_context", "main_permuted_context",
                                                                  "mixed_true_context", "unified_true_context"}
        delayed = arms["arms"][prior]["domain_delayed_share_at_choice"]
        assert set(delayed) == {"main", "mixed", "unified"}
        assert len(delayed["unified"]["true"]["P7v_balanced"]["by_fold"]) == ds.N_FOLDS
    assert arms["checks"]["ngram5_kn"]["previous_q2_reproduced"] is True
    unified = arms["sensitivity_unified_partition"]["ngram5_kn"]["nested"]["true_choice_on_permuted"]
    assert set(sa.UNIFIED_ARMS) <= set(unified)
    mixed = arms["sensitivity_mixed_training"]["ngram5_kn"]["nested"]["true_choice_on_permuted"]
    assert set(sa.MODEL_RULES) <= set(mixed)
    assert set(arms["inputs_sha256"]) and arms["code_sha"] and arms["environment"]["numpy"]


def test_the_earlier_digest_is_recorded_beside_the_inputs_and_not_among_them(tmp_path):
    import hashlib

    earlier = tmp_path / "stopping_arms_digest.json"
    earlier.write_text('{"code_sha": "abc"}')
    other = tmp_path / "flash.parquet"
    other.write_bytes(b"flash records")
    hashes = sa.input_hashes([other])
    assert list(hashes.values()) == [hashlib.sha256(b"flash records").hexdigest()]
    record = sa.previous_digest_record(earlier, {"code_sha": "abc"})
    assert record == {"path": "stopping_arms_digest.json", "sha256": hashlib.sha256(earlier.read_bytes()).hexdigest(),
                      "code_sha": "abc"}
    assert sa.previous_digest_record(earlier, None) is None
    # inside the project the path is recorded relative to it
    inside = sa.PROJECT / "results" / "digests" / "stopping_arms_digest.json"
    assert sa.input_hashes([inside]).keys() == {"results/digests/stopping_arms_digest.json"}
