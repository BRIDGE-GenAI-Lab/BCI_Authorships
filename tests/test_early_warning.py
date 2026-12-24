"""Temporal NCF early warning (authorship/early_warning.py, scripts/ncf_early_warning.py).

Labels from the hand-off counterfactual partition the attempts; accuracy gain over language-prior stopping equals
harms averted minus benefits lost; the NCF and divergence arms add their columns to the whole baseline arm and
nothing else; every fold model is fitted without its test participants; the commit engine is the replay's; the
conversational attempts are the closed-loop replay's attempts under keyed draws and immediate correction."""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))

from authorship import early_warning as ew  # noqa: E402
from authorship import stopping_models as sm  # noqa: E402
from authorship.calibration import apply_temperature  # noqa: E402
from authorship.flashes import pack_membership, posterior_path  # noqa: E402
from authorship.grid import SYMBOLS, symbol_index  # noqa: E402
from authorship.replay import PriorCache, SelectionBank, StoppingRule, replay_batch  # noqa: E402
from authorship.sequential import PartialTemperatures, calibrate_paths, replay_selection  # noqa: E402

N = 36
THRESHOLDS = ew.Thresholds(p1=0.7, p0=0.8, p2v=0.7, p2v_tau_n=0.3, p3v=0.7)


# ---------------------------------------------------------------- synthetic evidence


def _rc_membership(n_sequences: int, rng) -> np.ndarray:
    """Row-column flashes on the 6 x 6 grid: 12 flashes per sequence, every symbol lit twice per sequence."""
    groups = [list(range(6 * r, 6 * r + 6)) for r in range(6)] + [list(range(c, N, 6)) for c in range(6)]
    flashes = []
    for _ in range(n_sequences):
        for g in rng.permutation(12):
            row = np.zeros(N)
            row[groups[g]] = 1.0
            flashes.append(row)
    return np.array(flashes)


def _path(target: int, rng, n_sequences: int = 6, strength: float = 0.7) -> np.ndarray:
    membership = _rc_membership(n_sequences, rng)
    scores = rng.normal(0.0, 1.0, len(membership)) + strength * membership[:, target]
    return posterior_path(scores, membership, np.ones(len(scores), dtype=bool))


def _prior(rng, peak=None, weight=0.6) -> np.ndarray:
    p = rng.dirichlet(np.full(N, 0.5))
    if peak is not None:
        p = (1.0 - weight) * p
        p[peak] += weight
    return p / p.sum()


def _units(seed=0, n_participants=6, per_participant=(8, 14), n_contexts=3):
    """Rows of a synthetic copy-spelling cohort: misleading, helpful and random priors on recorded paths."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_participants):
        participant = f"S:P{i}"
        for trial in range(int(rng.integers(*per_participant))):
            target = int(rng.integers(26))
            wrong = (target + 1 + int(rng.integers(25))) % 26
            path = _path(target, rng, strength=float(rng.uniform(0.3, 1.0)))
            priors = np.stack([_prior(rng, wrong, 0.85), _prior(rng, target, 0.7), _prior(rng)][:n_contexts])
            contexts = ["AB", "", "C "][:n_contexts]
            for row in ew.unit_rows(path, priors, target, THRESHOLDS, sequence_length=12, contexts=contexts):
                row.update(participant=participant, run=f"{participant}/run", trial=trial)
                rows.append(row)
    return ew.attempt_table(rows, history_group=["run", "context_index"], history_order=["trial"])


# ---------------------------------------------------------------- labels and the identity


def test_labels_partition_attempts():
    table = _units()
    assert len(table) > 0
    labels = table["label"].to_numpy()
    assert set(np.unique(labels)) <= {ew.HARM, ew.BENEFIT, ew.NEUTRAL}
    p1 = table["p1_correct"].to_numpy().astype(bool)
    handoff = table["handoff_correct"].to_numpy().astype(bool)
    harm, benefit = ~p1 & handoff, p1 & ~handoff
    neutral = ~harm & ~benefit
    assert ((harm.astype(int) + benefit.astype(int) + neutral.astype(int)) == 1).all()
    assert np.array_equal(labels == ew.HARM, harm)
    assert np.array_equal(labels == ew.BENEFIT, benefit)
    assert np.array_equal(labels == ew.NEUTRAL, neutral)
    assert harm.sum() > 0 and benefit.sum() > 0 and neutral.sum() > 0
    assert (table["label_name"] == np.array(ew.LABELS)[labels]).all()
    assert len(harm) == harm.sum() + benefit.sum() + neutral.sum()
    # the hand-off never commits before P1
    assert (table["handoff_flashes"] >= table["p1_flashes"]).all()


def _weights(table, multiplicity=None):
    participants = table["participant"].to_numpy()
    names, owner, counts = np.unique(participants, return_inverse=True, return_counts=True)
    m = np.ones(len(names)) if multiplicity is None else np.asarray([multiplicity[n] for n in names], dtype=float)
    return m[owner] / (counts[owner] * m.sum())


def test_accuracy_gain_equals_harms_averted_minus_benefits_lost():
    table = _units(seed=1)
    rng = np.random.default_rng(5)
    scores = np.round(rng.normal(size=len(table)), 1)  # ties on purpose
    multiplicity = {p: float(1 + k % 3) for k, p in enumerate(sorted(table["participant"].unique()))}
    w = _weights(table, multiplicity)
    p1 = table["p1_correct"].to_numpy(dtype=float)
    handoff = table["handoff_correct"].to_numpy(dtype=float)
    curve = ew.policy_curve(scores, p1, handoff, table["p1_flashes"].to_numpy(dtype=float),
                            table["handoff_flashes"].to_numpy(dtype=float), w)
    accuracy_p1 = float(np.sum(w * p1))
    harm = (p1 == 0) & (handoff == 1)
    benefit = (p1 == 1) & (handoff == 0)
    assert curve["accuracy"][0] == pytest.approx(accuracy_p1, abs=1e-15)
    for j, threshold in enumerate(curve["threshold"]):
        warned = scores >= threshold
        policy = np.where(warned, handoff, p1)
        accuracy = float(np.sum(w * policy))
        averted = float(np.sum(w * (warned & harm)))
        lost = float(np.sum(w * (warned & benefit)))
        assert curve["accuracy"][j] == pytest.approx(accuracy, abs=1e-12)
        assert curve["harms_averted"][j] == pytest.approx(averted, abs=1e-12)
        assert curve["benefits_lost"][j] == pytest.approx(lost, abs=1e-12)
        assert accuracy - accuracy_p1 == pytest.approx(averted - lost, abs=1e-12)
    assert (np.diff(curve["mean_flashes"]) >= 0).all()
    # between curve points the interpolated reading keeps the identity
    low, high = curve["mean_flashes"][0], curve["mean_flashes"][-1]
    assert high > low
    for target in np.linspace(low, high, 9):
        read = ew.read_curve(curve, target)
        assert read is not None
        assert read["mean_flashes"] == pytest.approx(target, abs=1e-9)
        assert read["accuracy"] - accuracy_p1 == pytest.approx(read["harms_averted"] - read["benefits_lost"], abs=1e-12)
    assert ew.read_curve(curve, low - 0.01) is None
    assert ew.read_curve(curve, high + 0.01) is None


def test_policy_curve_ends_are_p1_and_the_full_hand_off():
    table = _units(seed=2)
    w = _weights(table)
    p1 = table["p1_correct"].to_numpy(dtype=float)
    handoff = table["handoff_correct"].to_numpy(dtype=float)
    f1 = table["p1_flashes"].to_numpy(dtype=float)
    fh = table["handoff_flashes"].to_numpy(dtype=float)
    curve = ew.policy_curve(np.arange(len(table), dtype=float), p1, handoff, f1, fh, w)
    assert curve["accuracy"][0] == pytest.approx(np.sum(w * p1))
    assert curve["mean_flashes"][0] == pytest.approx(np.sum(w * f1))
    assert curve["accuracy"][-1] == pytest.approx(np.sum(w * handoff))
    assert curve["mean_flashes"][-1] == pytest.approx(np.sum(w * fh))
    assert curve["warned_share"][0] == 0.0 and curve["warned_share"][-1] == pytest.approx(1.0)


# ---------------------------------------------------------------- the three arms


def test_baseline_and_ncf_arms_share_all_baseline_columns():
    table = _units(seed=3)
    baseline = ew.ARM_COLUMNS["baseline"]
    assert baseline == ew.BASELINE_COLUMNS
    assert set(ew.TEN_SUMMARIES) <= set(baseline)
    assert ew.TEN_SUMMARIES == sm.FEATURES
    for arm in ("ncf", "divergence"):
        columns = ew.ARM_COLUMNS[arm]
        assert columns[: len(baseline)] == baseline
        x_arm = ew.features(table, arm)
        x_base = ew.features(table, "baseline")
        assert x_arm.shape == (len(table), len(columns))
        assert np.array_equal(x_arm[:, : len(baseline)], x_base)
    assert ew.ARM_COLUMNS["ncf"][len(baseline):] == ew.NCF_COLUMNS
    assert not any("prior_share" in c for c in baseline)
    assert all(c.startswith("prior_share") for c in ew.NCF_COLUMNS)
    assert len(set(ew.ARM_COLUMNS["ncf"])) == len(ew.ARM_COLUMNS["ncf"])


def test_divergence_terms_absent_from_ncf_arm():
    divergence = ("d_fused_reference_bits", "d_fused_prior_bits")
    assert ew.DIVERGENCE_COLUMNS == divergence
    for arm in ("baseline", "ncf"):
        assert not set(divergence) & set(ew.ARM_COLUMNS[arm])
        assert not any(c.startswith("d_fused") for c in ew.ARM_COLUMNS[arm])
    assert ew.ARM_COLUMNS["divergence"] == ew.BASELINE_COLUMNS + divergence
    assert not set(ew.NCF_COLUMNS) & set(ew.ARM_COLUMNS["divergence"])
    table = _units(seed=4)
    assert np.isfinite(table[list(divergence)].to_numpy(dtype=float)).all()


def test_features_refuse_missing_values():
    table = _units(seed=4)
    broken = table.copy()
    broken.loc[broken.index[0], "prior_share"] = np.nan
    with pytest.raises(ValueError):
        ew.features(broken, "ncf")
    with pytest.raises(ValueError):
        ew.features(table, "no_such_arm")


def test_missing_prior_share_is_coded_with_its_indicator_never_as_zero_alone():
    rng = np.random.default_rng(0)
    flat_path = np.full((24, N), 1.0 / N)  # no evidence at any flash
    priors = np.stack([np.full(N, 1.0 / N), _prior(rng, 3, 0.8)])
    rows = ew.unit_rows(flat_path, priors, 3, THRESHOLDS, sequence_length=12, contexts=["", "A"])
    table = ew.attempt_table([dict(r, participant="S:P0", run="r", trial=0) for r in rows],
                             history_group=["run", "context_index"], history_order=["trial"])
    flat = table[table["context_index"] == 0].iloc[0]
    assert np.isnan(flat["prior_share_at_commit"])
    assert flat["prior_share_missing"] == 1.0
    assert flat["prior_share"] == 0.0 and flat["prior_share_cumulative_mean"] == 0.0
    informative = table[table["context_index"] == 1].iloc[0]
    assert informative["prior_share_missing"] == 0.0
    assert np.isfinite(ew.features(table, "ncf")).all()


# ---------------------------------------------------------------- commit engine and features


def test_commit_engine_matches_replay_selection():
    rng = np.random.default_rng(7)
    for _ in range(40):
        target = int(rng.integers(N))
        path = _path(target, rng, n_sequences=int(rng.integers(2, 7)), strength=float(rng.uniform(0.2, 1.2)))
        priors = np.stack([_prior(rng, int(rng.integers(N)), float(rng.uniform(0.3, 0.9))) for _ in range(3)])
        rows = ew.unit_rows(path, priors, target, THRESHOLDS, sequence_length=12, contexts=["", "", ""])
        for k, row in enumerate(rows):
            p1 = replay_selection(path, priors[k], rule="P1", tau=THRESHOLDS.p1)
            assert row["p1_flashes"] == p1.n_flashes and row["p1_capped"] == p1.capped
            assert row["p1_emitted"] == SYMBOLS[p1.emitted] and row["p1_correct"] == (p1.emitted == target)
            t = p1.n_flashes
            rest = replay_selection(path[t - 1:], priors[k], rule="P0", tau=THRESHOLDS.p0)
            assert row["handoff_flashes"] == t - 1 + rest.n_flashes
            assert row["handoff_emitted"] == SYMBOLS[rest.emitted]
            assert row["handoff_capped"] == rest.capped
            p0 = replay_selection(path, priors[k], rule="P0", tau=THRESHOLDS.p0)
            p2v = replay_selection(path, priors[k], rule="P2", tau=THRESHOLDS.p2v, tau_n=THRESHOLDS.p2v_tau_n,
                                   cap_fallback="neural")
            p3v = replay_selection(path, priors[k], rule="P3", tau=THRESHOLDS.p3v, cap_fallback="neural")
            for name, commit in (("p0", p0), ("p2v", p2v), ("p3v", p3v)):
                assert row[f"{name}_flashes"] == commit.n_flashes
                assert row[f"{name}_correct"] == (commit.emitted == target)
            for i, tau in enumerate(ew.SWEEP_TAUS):
                p1_tau = replay_selection(path, priors[k], rule="P1", tau=tau)
                p2_tau = replay_selection(path, priors[k], rule="P2", tau=tau, tau_n=THRESHOLDS.p2v_tau_n,
                                          cap_fallback="neural")
                assert row[f"sweep_P1_{i}_flashes"] == p1_tau.n_flashes
                assert row[f"sweep_P1_{i}_correct"] == (p1_tau.emitted == target)
                assert row[f"sweep_P2v_{i}_flashes"] == p2_tau.n_flashes
                assert row[f"sweep_P2v_{i}_correct"] == (p2_tau.emitted == target)


def test_ten_summaries_are_the_stopping_models_features_at_the_commit():
    rng = np.random.default_rng(8)
    for _ in range(10):
        target = int(rng.integers(N))
        path = _path(target, rng)
        priors = np.stack([_prior(rng, int(rng.integers(N)), 0.6) for _ in range(2)])
        rows = ew.unit_rows(path, priors, target, THRESHOLDS, sequence_length=12, contexts=["", ""])
        signals = sm.flash_signals(path, priors)
        for k, row in enumerate(rows):
            expected = signals["features"][k, row["p1_flashes"] - 1, : len(sm.FEATURES)]
            got = np.array([row[name] for name in sm.FEATURES])
            assert np.array_equal(got, expected)


def test_temporal_helpers_by_hand():
    share = np.array([0.6, 0.4, 0.3, np.nan, 0.7, 0.45, 0.2])
    persistence, crossings, cumulative = ew.share_history(share, 6)
    assert crossings == 3 and persistence == 2
    assert cumulative == pytest.approx(np.mean([0.6, 0.4, 0.3, 0.7, 0.45, 0.2]))
    assert ew.share_history(np.array([0.4, np.nan, 0.3]), 2)[0] == 1  # a missing share ends the run
    assert ew.share_history(np.array([0.4, 0.3, 0.55]), 2)[0] == 0  # at or above one half: no run
    assert ew.share_history(np.array([0.4, 0.3, 0.2]), 2)[0] == 3
    persistence, crossings, cumulative = ew.share_history(np.array([np.nan, np.nan]), 1)
    assert persistence == 0 and crossings == 0 and np.isnan(cumulative)
    changes, since = ew.argmax_history(np.array([3, 3, 5, 5, 3, 7]), 5)
    assert changes == 3 and since == 0
    assert ew.argmax_history(np.array([3, 3, 5, 5, 3, 7]), 3) == (1, 1)
    assert ew.argmax_history(np.array([2, 2, 2]), 2) == (0, 2)
    values = np.array([[0.0, 1.0, 3.0, 6.0, 10.0]])
    assert ew.sequence_change(values, np.array([4]), 2)[0] == 10.0 - 3.0
    assert ew.sequence_change(values, np.array([1]), 2)[0] == 1.0 - 0.0
    assert ew.sequence_change(values, np.array([2]), 2)[0] == 3.0 - 0.0


def test_history_features_use_only_earlier_characters():
    table = _units(seed=9)
    for (run, context), block in table.groupby(["run", "context_index"]):
        block = block.sort_values("trial")
        top = block["fused_top_p"].to_numpy()
        means = block["fused_top_p_mean3"].to_numpy()
        flags = block["no_previous_character"].to_numpy()
        assert flags[0] == 1.0 and means[0] == 0.0
        for i in range(1, len(block)):
            assert flags[i] == 0.0
            assert means[i] == pytest.approx(np.mean(top[max(0, i - 3): i]), abs=1e-15)


def test_position_class_is_read_from_what_the_speller_knows():
    rng = np.random.default_rng(10)
    path = _path(symbol_index("A"), rng)
    space_prior = np.full(N, 0.001)
    space_prior[symbol_index(" ")] = 1.0
    space_prior /= space_prior.sum()
    priors = np.stack([_prior(rng), _prior(rng), space_prior])
    rows = ew.unit_rows(path, priors, symbol_index("A"), THRESHOLDS, sequence_length=12, contexts=["", "CA", "AB"])
    classes = [(r["position_space"], r["position_word_start"], r["position_within_word"]) for r in rows]
    assert all(sum(c) == 1.0 for c in classes)
    if rows[0]["p1_emitted"] != " ":
        assert classes[0] == (0.0, 1.0, 0.0)
    if rows[1]["p1_emitted"] != " ":
        assert classes[1] == (0.0, 0.0, 1.0)
    if rows[2]["p1_emitted"] == " ":
        assert classes[2] == (1.0, 0.0, 0.0)


# ---------------------------------------------------------------- models and folds


def _synthetic_prepared(seed=0, n_participants=15, rows_per=(30, 50)):
    """Five outer folds; every version holds every participant's attempts with version-specific noise."""
    rng = np.random.default_rng(seed)
    participants = [f"S:P{i:02d}" for i in range(n_participants)]
    folds = {p: i % 5 for i, p in enumerate(participants)}
    versions, references, inner = {}, {}, {}
    sizes = {p: int(rng.integers(*rows_per)) for p in participants}
    base = {}
    for p in participants:
        n = sizes[p]
        p1 = rng.random(n) < 0.7
        handoff = np.where(rng.random(n) < 0.8, p1, ~p1)
        flashes = rng.integers(10, 60, n).astype(float)
        base[p] = (p1, handoff, flashes)
    for k in range(5):
        frames = []
        for p in participants:
            p1, handoff, flashes = base[p]
            n = len(p1)
            frame = {"participant": [p] * n, "p1_correct": p1.astype(float), "handoff_correct": handoff.astype(float),
                     "p1_flashes": flashes, "handoff_flashes": flashes + rng.integers(0, 20, n)}
            label = np.where(~p1 & handoff, ew.HARM, np.where(p1 & ~handoff, ew.BENEFIT, ew.NEUTRAL))
            frame["label"] = label
            for c in ew.ALL_COLUMNS:
                frame[c] = rng.normal(size=n) + 0.8 * (label == ew.HARM) - 0.5 * (label == ew.BENEFIT)
            frames.append(pd.DataFrame(frame))
        versions[k] = pd.concat(frames, ignore_index=True)
        references[k] = {rule: pd.DataFrame({"participant": participants,
                                             "correct": rng.random(n_participants),
                                             "n_flashes": rng.uniform(15, 45, n_participants)})
                         for rule in ew.REFERENCE_RULES}
        train = [p for p in participants if folds[p] != k]
        inner[k] = {p: j % 5 for j, p in enumerate(train)}
    return ew.prepare(versions, references, folds, inner)


def test_models_fit_without_test_participants():
    prep = _synthetic_prepared()
    m = np.ones(len(prep.participants))
    models = ew.fit_fold_models(prep, "ncf", m)
    for k in range(5):
        # outer-test participants of fold k: their rows in version k, and every row of every other version, changed
        changed = _synthetic_prepared()
        version = changed.versions[k]
        test = np.flatnonzero(changed.folds == k)
        rng = np.random.default_rng(100 + k)
        for i in test:
            rows = slice(version.start[i], version.stop[i])
            version.X[rows] = rng.normal(size=version.X[rows].shape) * 5
            version.label[rows] = rng.integers(0, 3, version.stop[i] - version.start[i])
        for j in range(5):
            if j != k:
                changed.versions[j].X[:] = rng.normal(size=changed.versions[j].X.shape)
        refit = ew.fit_fold_models(changed, "ncf", m)
        assert refit[k].C == models[k].C
        assert np.array_equal(refit[k].coef, models[k].coef)
        assert np.array_equal(refit[k].intercept, models[k].intercept)
        # a training participant's row does move fold k's model
        moved = _synthetic_prepared()
        train = np.flatnonzero(moved.folds != k)[0]
        rows = slice(moved.versions[k].start[train], moved.versions[k].stop[train])
        moved.versions[k].X[rows] += 3.0
        assert not np.array_equal(ew.fit_fold_models(moved, "ncf", m)[k].coef, models[k].coef)
    records = ew.fit_records(models)
    assert all(r["n_test_participants_in_training"] == 0 for r in records.values())


def test_c_is_chosen_by_inner_participant_grouped_cv_the_same_way_for_both_arms():
    prep = _synthetic_prepared(seed=3)
    m = np.ones(len(prep.participants))
    for arm in ("baseline", "ncf"):
        models = ew.fit_fold_models(prep, arm, m)
        for k, model in models.items():
            assert model.C in ew.C_GRID
            assert set(model.losses) == set(ew.C_GRID)
            assert model.C == min(ew.C_GRID, key=lambda c: (model.losses[c], c))
            assert model.inner_folds_used == sorted(set(prep.versions[k].inner_fold[prep.folds != k].tolist()))
    # a participant's rows never sit in two inner folds
    for k, version in prep.versions.items():
        assert (version.inner_fold[prep.folds == k] == -1).all()
        assert (version.inner_fold[prep.folds != k] >= 0).all()


def test_logistic_fit_reaches_the_penalised_multinomial_optimum():
    import warnings

    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(31)
    n, d = 3000, 10
    y = rng.choice(3, n, p=[0.1, 0.1, 0.8])
    base = rng.normal(size=(n, 3))
    x = np.hstack([base, base @ rng.normal(size=(3, d - 3)) + 0.05 * rng.normal(size=(n, d - 3))])
    x += np.eye(3)[y] @ rng.normal(size=(3, d))
    w = rng.uniform(0.5, 2.0, n)
    for c in ew.C_GRID:
        model = ew.fit_warning_model(x, y, w, None, fixed_c=c)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tight = LogisticRegression(C=c, max_iter=100000, tol=1e-12).fit(
                (x - model.mean) / model.scale, y, sample_weight=w)
        assert np.abs(model.coef - tight.coef_).max() < 1e-5, c
        probabilities = model.probabilities(x)
        assert np.allclose(probabilities.sum(axis=1), 1.0)


def test_replicates_refit_every_fold_model_at_the_point_estimates_c(monkeypatch):
    import ncf_early_warning as script

    prep = _synthetic_prepared(seed=7)
    calls = []
    original = ew.evaluate

    def recording(*args, **kwargs):
        calls.append(kwargs.get("fixed_c"))
        return original(*args, **kwargs)

    monkeypatch.setattr(script.ew, "evaluate", recording)
    result = script.run_setting(prep, arms=("baseline", "ncf"), learner="logistic", n_refit=2, workers=1,
                                label="synthetic")
    point_c = ew.chosen_c(result["point"]["models"])
    assert calls[0] is None
    assert calls[1:] == [point_c, point_c]
    assert set(point_c) == {"baseline", "ncf"} and all(set(v) == set(range(5)) for v in point_c.values())
    calls.clear()
    script.run_setting(prep, arms=("baseline",), learner="boosting", n_refit=1, workers=1, label="synthetic")
    assert calls == [None, None]


def test_evaluate_reads_every_arm_at_the_p3v_flash_count_and_keeps_the_identity():
    prep = _synthetic_prepared(seed=4)
    m = np.ones(len(prep.participants))
    out = ew.evaluate(prep, m, arms=("baseline", "ncf", "divergence"))
    values = out["values"]
    target = values["target.mean_flashes"]
    p3v = np.mean([prep.versions[prep.folds[i]].references["P3v"][1][i] for i in range(len(prep.participants))])
    assert target == pytest.approx(p3v)
    for arm in ("baseline", "ncf", "divergence"):
        if np.isfinite(values[f"{arm}.accuracy"]):
            gain = values[f"{arm}.accuracy"] - values["P1.accuracy"]
            assert gain == pytest.approx(values[f"{arm}.harms_averted"] - values[f"{arm}.benefits_lost"], abs=1e-12)
    expected = values["ncf.accuracy"] - values["baseline.accuracy"]
    if np.isfinite(expected):
        assert values["ncf_minus_baseline.accuracy"] == pytest.approx(expected)
    counts = out["event_counts"]
    assert counts["harm"] + counts["benefit"] + counts["neutral"] == counts["attempts"]


def test_target_outside_a_curve_is_not_read():
    prep = _synthetic_prepared(seed=5)
    for version in prep.versions.values():
        version.references["P3v"] = (version.references["P3v"][0], np.full(len(prep.participants), 1e6))
    out = ew.evaluate(prep, np.ones(len(prep.participants)), arms=("baseline", "ncf"))
    assert np.isnan(out["values"]["ncf.accuracy"]) and np.isnan(out["values"]["ncf_minus_baseline.accuracy"])


def test_interval_block_counts_the_replicates_that_reach_the_target():
    block = ew.interval_block(0.5, [0.1, np.nan, 0.3, 0.2, np.nan], n_replicates=5)
    assert block["replicates_reaching"] == 3 and block["replicates"] == 5
    assert block["estimate"] == 0.5
    assert block["ci_low"] == pytest.approx(np.percentile([0.1, 0.3, 0.2], 2.5))
    assert block["reached_in_at_least_95_percent"] is False
    empty = ew.interval_block(float("nan"), [np.nan, np.nan], n_replicates=2)
    assert empty["estimate"] is None and empty["ci_low"] is None and empty["replicates_reaching"] == 0


def test_gradient_boosting_is_a_learner_of_the_same_folds():
    prep = _synthetic_prepared(seed=6, n_participants=10, rows_per=(20, 30))
    models = ew.fit_fold_models(prep, "baseline", np.ones(len(prep.participants)), learner="boosting")
    assert set(models) == set(range(5))
    assert all(model.learner == "boosting" and model.C is None for model in models.values())


# ---------------------------------------------------------------- conversational attempts


def _records(participants, rng, per=30):
    rows = []
    letters = "ABCDEHILNORST "
    for p in participants:
        for trial in range(per):
            symbol = letters[trial % len(letters)]
            target = symbol_index(symbol)
            membership = _rc_membership(int(rng.integers(2, 6)), rng)
            scores = rng.normal(0.0, 1.0, len(membership)) + 0.5 * membership[:, target]
            rows.append({"study_participant_id": p, "condition": "CB", "relative_path": f"{p}/run{trial // 10}",
                         "trial_number": trial, "target_symbol": symbol, "flash_scores": scores,
                         "flash_masks": pack_membership(membership.astype(int)),
                         "artifact_free": np.ones(len(scores), dtype=bool)})
    return pd.DataFrame(rows)


def test_conversational_attempts_are_the_replay_attempts_under_keyed_draws_and_immediate_correction():
    rng = np.random.default_rng(11)
    participants = ["S:A", "S:B", "S:C"]
    records = _records(participants, rng)
    messages = [("S:A", "m0", "HELLO THERE"), ("S:A", "m1", "NO"), ("S:B", "m0", "ITS RAIN"),
                ("S:C", "m0", "OK SO")]
    prefixes = {text[:i] for _, _, text in messages for i in range(len(text))}
    prior_rng = np.random.default_rng(12)
    lookup = {c: _prior(prior_rng, int(prior_rng.integers(N)), 0.5) for c in sorted(prefixes)}
    partial = PartialTemperatures([{0: 1.4, 1: 1.2, 2: 1.1}, {0: 1.3, 1: 1.25, 2: 1.0}],
                                  {"S:A": 0, "S:B": 1, "S:C": 0}, 18)
    prior_t = {"S:A": 1.5, "S:B": 2.0, "S:C": 0.8}
    thresholds = {p: THRESHOLDS for p in participants}
    max_attempts = 4

    def banks():
        return {p: SelectionBank(records, p, np.random.default_rng(0)) for p in participants}

    table, references = ew.conversational_attempts(
        messages, banks(), PriorCache(None, lookup), thresholds, partial, prior_t, passes=(0, 1),
        max_attempts=max_attempts)
    rules = {"P1": StoppingRule("P1", THRESHOLDS.p1), "P0": StoppingRule("P0", THRESHOLDS.p0),
             "P3v": StoppingRule("P3", THRESHOLDS.p3v, cap_fallback="neural"),
             "P2v": StoppingRule("P2", THRESHOLDS.p2v, tau_n=THRESHOLDS.p2v_tau_n, cap_fallback="neural")}
    for name, rule in rules.items():
        stored = []
        for pass_index in (0, 1):
            rows = replay_batch([(p, text) for p, _, text in messages], banks(), PriorCache(None, lookup),
                                "immediate", np.random.default_rng(0), neural_temperature=None,
                                prior_temperature=prior_t, message_ids=[m for _, m, _ in messages],
                                stopping=rule, partial_temperatures=partial, max_attempts=max_attempts,
                                temperature_mode="out_of_fold", draw_keying="keyed", pass_index=pass_index,
                                cap_context="correct_prefix")
            rows.insert(0, "pass_index", pass_index)
            stored.append(rows)
        stored = pd.concat(stored, ignore_index=True)
        key = ["pass_index", "participant", "message_id", "position", "attempt"]
        stored = stored.sort_values(key, kind="mergesort").reset_index(drop=True)
        if name == "P1":
            ours = table.sort_values(key, kind="mergesort").reset_index(drop=True)
            assert ours[key].equals(stored[key])
            assert (ours["p1_flashes"].to_numpy() == stored["n_flashes"].to_numpy()).all()
            assert (ours["p1_emitted"].to_numpy() == stored["emitted"].to_numpy()).all()
            assert (ours["p1_correct"].to_numpy().astype(bool) == stored["correct"].to_numpy()).all()
            assert (ours["context"].to_numpy() == stored["context"].to_numpy()).all()
            assert stored["context_correct"].all()
            assert (stored["attempt"] > 1).any() and stored["correction_capped"].any()
        else:
            ours = references[name].sort_values(key, kind="mergesort").reset_index(drop=True)
            assert ours[key].equals(stored[key])
            assert (ours["n_flashes"].to_numpy() == stored["n_flashes"].to_numpy()).all()
            assert (ours["correct"].to_numpy().astype(bool) == stored["correct"].to_numpy()).all()


def test_conversational_attempts_refuse_a_context_the_cache_lacks():
    from authorship.replay import MissingContextError

    rng = np.random.default_rng(13)
    records = _records(["S:A"], rng)
    partial = PartialTemperatures([{0: 1.2}], {"S:A": 0}, 18)
    with pytest.raises(MissingContextError):
        ew.conversational_attempts([("S:A", "m0", "AB")], {"S:A": SelectionBank(records, "S:A", rng)},
                                   PriorCache(None, {"": _prior(rng)}), {"S:A": THRESHOLDS}, partial,
                                   {"S:A": 1.0}, passes=(0,))


def test_prior_is_tempered_with_the_participants_own_temperature():
    rng = np.random.default_rng(14)
    records = _records(["S:A"], rng)
    partial = PartialTemperatures([{0: 1.2}], {"S:A": 0}, 18)
    raw = _prior(rng, 3, 0.5)
    table, _ = ew.conversational_attempts([("S:A", "m0", "D")], {"S:A": SelectionBank(records, "S:A", rng)},
                                          PriorCache(None, {"": raw}), {"S:A": THRESHOLDS}, partial,
                                          {"S:A": 2.5}, passes=(0,), max_attempts=1)
    assert table["prior_top_p"].iloc[0] == pytest.approx(apply_temperature(raw, 2.5).max())


# ---------------------------------------------------------------- the script's primary path, on synthetic data


def test_primary_readout_on_a_synthetic_conversational_cohort():
    import ncf_early_warning as script

    rng = np.random.default_rng(21)
    participants = [f"S{1 + i // 5}:P{i}" for i in range(10)]
    records = _records(participants, rng, per=20)
    texts = ["HI THERE", "NO IDEA", "OK", "IT IS", "AS SO"]
    messages = [(p, f"m{j}", texts[(i + j) % len(texts)]) for i, p in enumerate(participants) for j in range(2)]
    prefixes = {text[:i] for _, _, text in messages for i in range(len(text))}
    prior_rng = np.random.default_rng(22)
    cache = PriorCache(None, {c: _prior(prior_rng, int(prior_rng.integers(N)), 0.6) for c in sorted(prefixes)})
    frame = pd.DataFrame([{"study_participant_id": p, "target_index": int(t),
                           "p_lm": _prior(prior_rng, int(t), 0.3)}
                          for p in participants for t in prior_rng.integers(0, 26, 25)])
    common = dict(messages=messages, records=records, static_records=records, prior_cache=cache, prior_frame=frame,
                  cohort=set(participants), passes=(0, 1), max_attempts=3)
    folds = {p: i % 5 for i, p in enumerate(participants)}
    built = script.conversational_versions(folds, lambda k: {p: THRESHOLDS for p in participants}, **common)
    for k, calibration in enumerate(built["calibration"]):
        assert set(calibration["outer_test_participants"]) == {p for p, f in folds.items() if f == k}
        assert not set(built["inner"][k]) & set(calibration["outer_test_participants"])
    for k, table in built["versions"].items():
        refs = built["references"][k]
        for rule in ew.REFERENCE_RULES:
            # the comparators are committed on the recordings of P1's own attempts, row for row
            assert len(refs[rule]) == len(table)
            assert (refs[rule]["participant"].to_numpy() == table["participant"].to_numpy()).all()
            assert np.array_equal(refs[rule]["n_flashes"].to_numpy(),
                                  table[f"{rule.lower()}_flashes"].to_numpy(dtype=float))
            # the closed-loop rules' own attempts are kept apart, under their own label
            assert f"closed_loop_{rule}" in refs
    prep = ew.prepare(built["versions"], built["references"], folds, built["inner"])
    point = ew.evaluate(prep, np.ones(len(prep.participants)), arms=("baseline",))
    expected = np.mean([built["versions"][folds[p]].query("participant == @p")["p3v_flashes"].mean()
                        for p in prep.participants])
    assert point["values"]["target.mean_flashes"] == pytest.approx(expected, abs=1e-12)
    assert "closed_loop_P3v.mean_flashes" in point["values"]
    main = script.run_setting(prep, arms=ew.ARMS, learner="logistic", n_refit=3, workers=1, label="synthetic")
    boosting = script.run_setting(prep, arms=script.BOOSTING_ARMS, learner="boosting", n_refit=2, workers=1,
                                  label="synthetic boosting")
    studies = {p: int(p[1]) - 1 for p in participants}
    loso_built = script.conversational_versions(studies, lambda k: {p: THRESHOLDS for p in participants}, **common)
    loso_prep = ew.prepare(loso_built["versions"], loso_built["references"], studies, loso_built["inner"])
    loso = script.run_setting(loso_prep, arms=("baseline", "ncf"), learner="logistic", n_refit=2, workers=1,
                              label="synthetic loso")
    blocks = script.primary_blocks(main, prep, boosting, prep, loso, loso_prep)
    primary = blocks["primary"]
    assert primary["replicates"] == 3 and 0 <= primary["replicates_reaching"] <= 3
    assert {"estimate", "ci_low", "ci_high", "replicates_reaching"} <= set(primary)
    assert set(blocks["secondary"]) == set(script.SECONDARY_KEYS)
    assert set(blocks["secondary"]["gradient_boosting"]["arms"]) == set(script.BOOSTING_ARMS)
    counts = blocks["event_counts"]
    assert counts["attempts"] == counts["harm"] + counts["benefit"] + counts["neutral"]
    held_out = sum(int(prep.versions[int(prep.folds[i])].stop[i] - prep.versions[int(prep.folds[i])].start[i])
                   for i in range(len(prep.participants)))
    assert counts["attempts"] == held_out > 0
    assert main["identity_max_abs_difference"] is None or main["identity_max_abs_difference"] < 1e-12
    records_ = primary["setting"]["fold_models"]["ncf"]
    assert all(r["n_test_participants_in_training"] == 0 for r in records_.values())


REAL_CHOICES = PROJECT / "results" / "digests" / "dynamic_stopping_digest.json"
REAL_STRICT_CHOICES = PROJECT / "results" / "digests" / "dynamic_stopping_strict_digest.json"


def test_the_primary_takes_the_strict_digests_thresholds_and_copy_spelling_the_stored_ones():
    import ncf_early_warning as script

    assert script.CHOICES_DIGESTS["primary"].name == "dynamic_stopping_strict_digest.json"
    assert script.CHOICES_DIGESTS["copy_spelling"].name == "dynamic_stopping_digest.json"
    assert "strict" in script.DEFINITIONS["thresholds"]["primary"]


@pytest.mark.skipif(not REAL_CHOICES.exists() or not (PROJECT / "output" / "intermediate" / "selections.parquet").exists(),
                    reason="the stored digest and intermediate tables are not distributed with the repository")
def test_stored_choices_are_one_per_fold_and_on_the_nested_folds():
    import json

    import dynamic_stopping as ds
    import ncf_early_warning as script

    settings = {"draws": 20, "participants": None}
    _, groups = ds._targets_groups(ds.static_rows(settings))
    for path in (REAL_CHOICES, REAL_STRICT_CHOICES):
        digest = json.loads(path.read_text())
        for prior in script.PRIORS:
            choices = script.stored_choices(digest, prior)
            assert choices["folds"] == ds.outer_fold_map(groups)
            assert set(choices["by_fold"]) == set(range(5))
            for p, thresholds in choices["by_participant"].items():
                assert thresholds == choices["by_fold"][choices["folds"][p]]


# ---------------------------------------------------------------- the script's digest and wording


def test_digest_skeleton_holds_the_required_keys():
    import ncf_early_warning as script

    digest = script.digest_skeleton()
    assert digest["primary"] is None
    for key in ("harms_averted", "benefits_lost", "auroc", "divergence_arm", "gradient_boosting",
                "leave_one_study_out"):
        assert digest["secondary"][key] is None
    assert set(digest["secondary"]["copy_spelling"]) == {"true", "permuted"}
    for context in ("true", "permuted"):
        assert set(digest["secondary"]["copy_spelling"][context]) == {"Qwen/Qwen2.5-32B", "ngram5_kn"}
    assert "event_counts" in digest and "projection_used" in digest
    assert digest["projection_used"]["primary"] is None


def test_a_smoke_run_starts_from_the_skeleton_and_a_complete_run_keeps_only_an_early_warning_digest(tmp_path):
    import json

    import ncf_early_warning as script

    foreign = tmp_path / "foreign.json"
    foreign.write_text(json.dumps({"basis": "another digest", "by_decoder": {}}))
    assert script.starting_digest(False, foreign) == script.digest_skeleton()
    with pytest.raises(SystemExit):
        script.starting_digest(True, foreign)
    stored = tmp_path / "stored.json"
    kept = script.digest_skeleton()
    kept["primary"] = {"estimate": 0.01}
    stored.write_text(json.dumps(kept))
    assert script.starting_digest(True, stored)["primary"] == {"estimate": 0.01}
    assert script.starting_digest(True, tmp_path / "absent.json") == script.digest_skeleton()


def test_a_run_is_complete_only_with_every_replicate_count_and_the_whole_cohort():
    import ncf_early_warning as script

    full = dict(participants=None, refit=200, draws=20, priors=list(script.PRIORS), boosting=200, loso=200)
    assert script.complete_run("copy_spelling", **full)
    assert script.complete_run("primary", **full)
    assert not script.complete_run("primary", **{**full, "boosting": 2})
    assert not script.complete_run("primary", **{**full, "loso": 2})
    assert not script.complete_run("copy_spelling", **{**full, "participants": 8})
    assert not script.complete_run("copy_spelling", **{**full, "priors": ["ngram5_kn"]})
    assert not script.complete_run("primary", **{**full, "refit": 2})


def _prepared_from_units(seed=12, n_participants=10):
    table = _units(seed=seed, n_participants=n_participants)
    participants = sorted(table["participant"].unique())
    folds = {p: i % 5 for i, p in enumerate(participants)}
    inner = {k: {p: j % 5 for j, p in enumerate([q for q in participants if folds[q] != k])} for k in range(5)}
    references = {k: ew.references_from_table(table) for k in range(5)}
    return table, ew.prepare({k: table for k in range(5)}, references, folds, inner)


def test_simple_rules_are_read_at_the_target_speed_on_the_same_attempts():
    table, prep = _prepared_from_units()
    out = ew.evaluate(prep, np.ones(len(prep.participants)), arms=("baseline", "ncf"))
    v = out["values"]
    means = table.groupby("participant").mean(numeric_only=True).loc[list(prep.participants)]
    assert v["target.mean_flashes"] == pytest.approx(means["p3v_flashes"].mean(), abs=1e-12)
    target = v["target.mean_flashes"]
    readings = {}
    for rule in ew.SWEEP_RULES:
        flashes = np.array([means[f"sweep_{rule}_{i}_flashes"].mean() for i in range(len(ew.SWEEP_TAUS))])
        correct = np.array([means[f"sweep_{rule}_{i}_correct"].mean() for i in range(len(ew.SWEEP_TAUS))])
        assert (np.diff(flashes) >= 0).all()
        if flashes[0] <= target <= flashes[-1]:
            j = int(np.searchsorted(flashes, target, side="left"))
            if flashes[j] == target:
                expected = correct[j]
            else:
                weight = (target - flashes[j - 1]) / (flashes[j] - flashes[j - 1])
                expected = correct[j - 1] + weight * (correct[j] - correct[j - 1])
            assert v[f"{rule}_at_target.accuracy"] == pytest.approx(expected, abs=1e-12)
        else:
            assert np.isnan(v[f"{rule}_at_target.accuracy"])
        readings[rule] = v[f"{rule}_at_target.accuracy"]
    best = np.nanmax([readings["P1"], readings["P2v"], v["P3v.accuracy"]])
    assert v["best_rule_at_target.accuracy"] == pytest.approx(best)
    for arm in ("baseline", "ncf"):
        if np.isfinite(v[f"{arm}.accuracy"]):
            assert v[f"{arm}_minus_best_rule.accuracy"] == pytest.approx(v[f"{arm}.accuracy"] - best)
            assert v[f"{arm}_minus_P1_at_target.accuracy"] == pytest.approx(v[f"{arm}.accuracy"] - readings["P1"],
                                                                             nan_ok=True)


def test_rereading_reproduces_every_stored_value_or_refuses():
    import ncf_early_warning as script

    old = {"a": {"x": 0.25, "seconds": 3.0, "inner": [1, 2.5]}, "b": None}
    same = {"a": {"x": 0.25, "seconds": 9.0, "inner": [1, 2.5], "new": 7}, "b": None, "c": 1}
    assert script.stored_value_differences(old, same) == []
    assert script.stored_value_differences(old, {**same, "a": {**same["a"], "x": 0.2500001}}) == ["a.x"]
    assert script.stored_value_differences(old, {"a": {"seconds": 1, "inner": [1, 2.5]}, "b": None}) == ["a.x"]
    assert script.stored_value_differences(old, {**same, "a": {**same["a"], "inner": [1]}}) == ["a.inner"]


def test_definitions_say_what_the_replicates_did_not_choose_again():
    import ncf_early_warning as script

    text = script.DEFINITIONS["not_rechosen_within_replicates"]
    for word in ("C", "temperatures", "thresholds", "200"):
        assert word in text
    assert "best_simple_rule" in script.DEFINITIONS


def test_each_arms_full_threshold_sweep_is_kept_for_the_primary_without_changing_the_readout():
    import ncf_early_warning as script

    table, prep = _prepared_from_units(seed=13)
    ones = np.ones(len(prep.participants))
    plain = ew.evaluate(prep, ones, arms=("baseline", "ncf"))
    kept = ew.evaluate(prep, ones, arms=("baseline", "ncf"), keep_curves=True)
    assert plain["values"].keys() == kept["values"].keys()
    for name, value in plain["values"].items():
        assert value == kept["values"][name] or (np.isnan(value) and np.isnan(kept["values"][name])), name
    for arm in ("baseline", "ncf"):
        curve = kept["curves"][arm]
        assert set(curve) == {"threshold", "mean_flashes", "accuracy", "harms_averted", "benefits_lost", "warned_share"}
        n = len(curve["accuracy"])
        assert all(len(values) == n for values in curve.values()) and n >= 2
        assert np.isinf(curve["threshold"][0]) and (np.diff(curve["threshold"][1:]) < 0).all()
        assert (np.diff(curve["mean_flashes"]) >= 0).all()
        assert curve["accuracy"][0] == pytest.approx(kept["values"]["P1.accuracy"], abs=1e-15)
        assert curve["mean_flashes"][-1] == pytest.approx(kept["values"]["handoff_all.mean_flashes"], abs=1e-12)
        gain = np.asarray(curve["accuracy"]) - kept["values"]["P1.accuracy"]
        assert np.allclose(gain, np.asarray(curve["harms_averted"]) - np.asarray(curve["benefits_lost"]), atol=1e-12)
        read = ew.read_curve({k: np.asarray(v) for k, v in curve.items()}, kept["values"]["target.mean_flashes"])
        if read is not None:
            assert read["accuracy"] == kept["values"][f"{arm}.accuracy"]
    with_sweep = script.run_setting(prep, arms=("baseline", "ncf"), learner="logistic", n_refit=2, workers=1,
                                    label="synthetic", keep_curves=True)
    without = script.run_setting(prep, arms=("baseline", "ncf"), learner="logistic", n_refit=2, workers=1,
                                 label="synthetic")
    assert with_sweep["intervals"] == without["intervals"]
    block = script.setting_block(with_sweep, prep, ("baseline", "ncf"))
    assert "sweep" not in script.setting_block(without, prep, ("baseline", "ncf"))["arms"]["ncf"]
    sweep = block["arms"]["ncf"]["sweep"]
    assert sweep["held_out_participants"] == len(prep.participants)
    assert len(sweep["accuracy"]) == len(sweep["mean_flashes"]) == len(sweep["harms_averted"])
    assert sweep["threshold"][0] is None or np.isinf(sweep["threshold"][0])


def test_a_primary_rewrite_leaves_the_copy_spelling_blocks_as_stored():
    import ncf_early_warning as script

    digest = script.digest_skeleton()
    digest["secondary"]["copy_spelling"]["true"]["ngram5_kn"] = {"contrasts": {"ncf_minus_baseline": {"accuracy": {
        "estimate": -0.0009}}}}
    digest["event_counts"]["copy_spelling"]["true"]["ngram5_kn"] = {"harm": 200}
    snapshot = script.part_blocks(digest, "copy_spelling")
    assert script.other_part_differences(snapshot, digest, "copy_spelling") == []
    digest["primary"] = {"estimate": 0.01}
    assert script.other_part_differences(snapshot, digest, "copy_spelling") == []
    digest["event_counts"]["copy_spelling"]["true"]["ngram5_kn"]["harm"] = 201
    assert script.other_part_differences(snapshot, digest, "copy_spelling") != []


