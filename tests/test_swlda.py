"""Reconstruction of the source studies' online classifier: BCI2000 stepwise LDA (SWLDA)."""

import numpy as np
import pandas as pd
import pytest

from authorship.neural_posterior import accumulate_evidence
from authorship.paths import companion_root
from authorship.swlda import (
    BLOCK_SAMPLES,
    MAX_STEPS,
    N_BLOCKS,
    ONLINE_CHANNELS,
    P_ENTER,
    P_REMOVE,
    ScoreKDE,
    bci2000_features,
    fit_swlda_from_epochs,
    static_online_selection,
    step_statistics,
    stepwise_fit,
)

# ---------------------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------------------


def test_published_constants():
    assert ONLINE_CHANNELS == (
        "EEG_Fz", "EEG_Cz", "EEG_P3", "EEG_Pz", "EEG_P4", "EEG_PO7", "EEG_PO8", "EEG_Oz",
    )
    assert BLOCK_SAMPLES == 13 and N_BLOCKS == 15
    assert P_ENTER == 0.10 and P_REMOVE == 0.15 and MAX_STEPS == 60


def test_bci2000_features_block_means():
    samples = np.arange(205, dtype=float)
    epoch = np.stack([samples + 1000.0 * channel for channel in range(8)])[None]  # (1, 8, 205)
    features = bci2000_features(epoch)
    assert features.shape == (1, 8 * 15)
    for channel in range(8):
        for block in range(15):
            expected = samples[13 * block : 13 * block + 13].mean() + 1000.0 * channel
            assert features[0, channel * 15 + block] == pytest.approx(expected)
    # the 10 samples after the 15th block (195..204) never enter a feature
    changed = epoch.copy()
    changed[:, :, 195:] = -1e6
    np.testing.assert_array_equal(bci2000_features(changed), features)


def test_bci2000_features_reject_short_or_malformed_epochs():
    with pytest.raises(ValueError):
        bci2000_features(np.zeros((2, 8, 194)))
    with pytest.raises(ValueError):
        bci2000_features(np.zeros((8, 205)))


# ---------------------------------------------------------------------------------------
# Stepwise regression (MATLAB stepwisefit semantics, with an intercept)
# ---------------------------------------------------------------------------------------

PLANTED = (7, 52, 101)


def planted_problem(seed=11, n=3000, n_features=120):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, n_features))
    latent = X[:, PLANTED] @ np.array([1.0, -0.8, 0.6]) + rng.normal(scale=1.0, size=n)
    y = np.where(latent > np.quantile(latent, 5 / 6), 1.0, -1.0)
    return X, y


def test_step_statistics_match_ols_partial_f_tests():
    sm = pytest.importorskip("statsmodels.api")
    rng = np.random.default_rng(3)
    X = rng.normal(size=(400, 6))
    y = np.where(X[:, 0] - 0.5 * X[:, 2] + rng.normal(size=400) > 0.8, 1.0, -1.0)
    inmodel = np.array([True, False, True, False, False, False])

    statistics = step_statistics(X, y, inmodel)
    current = sm.OLS(y, sm.add_constant(X[:, inmodel])).fit()
    # terms in the model: the t-test of their coefficient in the current fit
    np.testing.assert_allclose(statistics.pvalues[inmodel], current.pvalues[1:], rtol=1e-8)
    np.testing.assert_allclose(statistics.coef[inmodel], current.params[1:], rtol=1e-10)
    assert statistics.intercept == pytest.approx(current.params[0], rel=1e-10)
    # terms outside the model: the partial F-test of adding that one term
    for term in np.flatnonzero(~inmodel):
        larger = inmodel.copy()
        larger[term] = True
        extended = sm.OLS(y, sm.add_constant(X[:, larger])).fit()
        _, p_partial_f, df_diff = extended.compare_f_test(current)
        assert df_diff == 1
        assert statistics.pvalues[term] == pytest.approx(p_partial_f, rel=1e-8)
        position = 1 + int(np.flatnonzero(larger).tolist().index(term))
        assert statistics.coef[term] == pytest.approx(extended.params[position], rel=1e-10)


def test_stepwise_recovers_planted_features():
    X, y = planted_problem()
    model = stepwise_fit(X, y)
    assert model.converged and model.n_steps < MAX_STEPS
    assert set(PLANTED) <= set(model.selected)
    # With p-enter 0.10 a null feature enters with probability close to 0.10, so about 12 of
    # the 117 null features are expected to enter (Binomial(117, 0.10): mean 11.7, SD 3.2).
    assert len(set(model.selected) - set(PLANTED)) <= 25
    assert list(model.selected) == sorted(model.selected)
    assert len(model.coef) == len(model.selected)


def test_stepwise_final_model_satisfies_the_entry_and_removal_rules():
    X, y = planted_problem()
    model = stepwise_fit(X, y)
    inmodel = np.zeros(X.shape[1], dtype=bool)
    inmodel[list(model.selected)] = True
    statistics = step_statistics(X, y, inmodel)
    assert statistics.pvalues[inmodel].max() <= 0.15
    assert statistics.pvalues[~inmodel].min() >= 0.10
    np.testing.assert_allclose(model.coef, statistics.coef[inmodel])
    assert model.intercept == pytest.approx(statistics.intercept)


def many_informative_problem(seed=13, n=3000, n_features=120, n_informative=90):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, n_features))
    latent = X[:, :n_informative] @ np.full(n_informative, 0.35) + rng.normal(size=n)
    return X, np.where(latent > np.quantile(latent, 5 / 6), 1.0, -1.0)


def test_stepwise_step_cap_stops_at_60_steps():
    X, y = many_informative_problem()
    unlimited = stepwise_fit(X, y, max_steps=None)
    assert unlimited.converged and unlimited.n_steps > MAX_STEPS  # this problem needs more steps
    capped = stepwise_fit(X, y)  # the default is the online classifier's cap
    assert capped.n_steps == MAX_STEPS == 60
    assert not capped.converged
    assert len(capped.selected) <= 60
    # the capped model is an ordinary least-squares fit of the terms it holds
    inmodel = np.zeros(X.shape[1], dtype=bool)
    inmodel[list(capped.selected)] = True
    statistics = step_statistics(X, y, inmodel)
    np.testing.assert_allclose(capped.coef, statistics.coef[inmodel])
    assert capped.intercept == pytest.approx(statistics.intercept)


def test_stepwise_has_no_feature_cap():
    with pytest.raises(TypeError):
        stepwise_fit(*planted_problem(), max_features=5)


def test_stepwise_pure_noise_selects_few():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(3000, 120))
    y = np.where(rng.random(3000) < 1 / 6, 1.0, -1.0)
    model = stepwise_fit(X, y)
    # Binomial(120, 0.10) has mean 12 and SD 3.3: chance entries only, far below 120.
    assert len(model.selected) <= 25


def test_stepwise_max_steps_stops_after_that_many_changes():
    X, y = planted_problem()
    assert stepwise_fit(X, y).n_steps > 3
    model = stepwise_fit(X, y, max_steps=3)
    assert model.n_steps == 3
    assert set(model.selected) == set(PLANTED)  # the three strongest terms enter first


def test_stepwise_cycle_stops_at_the_cap_and_raises_without_one(monkeypatch):
    """Feature 0 qualifies to enter when out and to leave when in: the selection alternates."""
    from authorship import swlda

    def alternating(X, y, inmodel):
        pvalues = np.ones(X.shape[1])
        pvalues[0] = 0.9 if inmodel[0] else 0.01
        return swlda.StepStatistics(coef=np.zeros(X.shape[1]), pvalues=pvalues, intercept=0.0)

    monkeypatch.setattr(swlda, "step_statistics", alternating)
    X, y = np.zeros((10, 3)), np.r_[np.ones(5), -np.ones(5)]
    model = stepwise_fit(X, y)
    assert model.n_steps == 60 and not model.converged and model.selected == ()
    with pytest.raises(ValueError, match="cycles"):
        stepwise_fit(X, y, max_steps=None)


def test_stepwise_decision_function_is_linear_score_plus_intercept():
    X, y = planted_problem()
    model = stepwise_fit(X, y)
    np.testing.assert_allclose(
        model.decision_function(X), X[:, list(model.selected)] @ model.coef + model.intercept
    )
    np.testing.assert_allclose(model.linear_score(X), model.decision_function(X) - model.intercept)


def test_stepwise_never_selects_a_constant_feature():
    X, y = planted_problem(n=600)
    X[:, 3] = 2.5
    model = stepwise_fit(X, y)
    assert 3 not in model.selected


# ---------------------------------------------------------------------------------------
# Kernel-density likelihoods
# ---------------------------------------------------------------------------------------


def test_kde_llr_monotone():
    rng = np.random.default_rng(8)
    kde = ScoreKDE(rng.normal(1.0, 1.0, 2000), rng.normal(0.0, 1.0, 2000))
    grid = np.linspace(-1.0, 2.0, 13)
    llr = kde.log_likelihood_ratio(grid)
    assert np.all(np.diff(llr) > 0)


def test_kde_llr_is_finite_far_from_the_data():
    rng = np.random.default_rng(9)
    kde = ScoreKDE(rng.normal(1.0, 0.1, 200), rng.normal(0.0, 0.1, 1000))
    llr = kde.log_likelihood_ratio(np.array([-1e4, 0.5, 1e4]))
    assert np.isfinite(llr).all()
    assert kde.log_likelihood_ratio(np.array([])).shape == (0,)


@pytest.mark.parametrize(
    "target, nontarget",
    [
        (np.array([1.0]), np.random.default_rng(1).normal(size=50)),  # too few target scores
        (np.full(20, 0.3), np.random.default_rng(1).normal(size=50)),  # zero variance
        (np.random.default_rng(1).normal(size=20), np.full(50, -0.2)),
        (np.array([1.0, np.nan, 0.5]), np.random.default_rng(1).normal(size=50)),
    ],
)
def test_kde_rejects_degenerate_scores(target, nontarget):
    with pytest.raises(ValueError):
        ScoreKDE(target, nontarget)


# ---------------------------------------------------------------------------------------
# Static online rule
# ---------------------------------------------------------------------------------------


def test_static_selection_picks_highest_mean():
    membership = np.zeros((6, 36))
    membership[0, [3, 7]] = 1
    membership[1, [7, 9]] = 1
    membership[2, [3, 9]] = 1
    membership[3, [3, 20]] = 1
    membership[4, [20, 9]] = 1
    membership[5, [7, 20]] = 1
    scores = np.array([2.0, 1.0, -1.0, 0.5, 0.0, 3.0])
    # means: 3 -> 0.5, 7 -> 2.0, 9 -> 0.0, 20 -> 1.1667; symbols never lit are not candidates
    assert static_online_selection(scores, membership) == 7
    assert static_online_selection(-np.abs(scores) - 1.0, membership) in (3, 7, 9, 20)


def test_static_selection_breaks_ties_to_the_lowest_index():
    membership = np.zeros((2, 36))
    membership[0, [30, 4]] = 1
    membership[1, [12]] = 1
    assert static_online_selection(np.array([1.0, 1.0]), membership) == 4


def test_static_selection_rejects_bad_input():
    with pytest.raises(ValueError):
        static_online_selection(np.array([1.0, np.nan]), np.ones((2, 36)))
    with pytest.raises(ValueError):
        static_online_selection(np.array([1.0]), np.ones((2, 36)))


# ---------------------------------------------------------------------------------------
# Session decoder on synthetic epochs
# ---------------------------------------------------------------------------------------

BUMP = slice(70, 130)


def synthetic_epochs(labels, seed, channels=8):
    rng = np.random.default_rng(seed)
    epochs = rng.normal(0.0, 10e-6, size=(len(labels), channels, 205))
    epochs[np.asarray(labels) == 1, 3:6, BUMP] += 6e-6
    return epochs


def synthetic_calibration(n_files=3, n_per_file=360, seed=21):
    labels = np.tile(np.r_[np.ones(n_per_file // 6), np.zeros(n_per_file - n_per_file // 6)], n_files)
    labels = labels.astype(int)
    groups = np.repeat([f"file{index}.edf" for index in range(n_files)], n_per_file)
    return synthetic_epochs(labels, seed), labels, groups


@pytest.fixture(scope="module")
def synthetic_decoder():
    epochs, labels, groups = synthetic_calibration()
    return fit_swlda_from_epochs(
        epochs, labels, groups, channels=ONLINE_CHANNELS, sampling_frequency=256.0
    )


def row_column_membership(n_sequences=5):
    flashes = []
    for _ in range(n_sequences):
        for row in range(6):
            mask = np.zeros(36)
            mask[row * 6 : row * 6 + 6] = 1
            flashes.append(mask)
        for column in range(6):
            mask = np.zeros(36)
            mask[column::6] = 1
            flashes.append(mask)
    return np.array(flashes)


def test_swlda_decoder_records_its_fit(synthetic_decoder):
    decoder = synthetic_decoder
    assert decoder.train_auc > 0.8
    assert decoder.n_target == 180 and decoder.n_nontarget == 900
    assert decoder.channels == ONLINE_CHANNELS
    assert decoder.sampling_frequency == 256.0
    assert decoder.kde_scores == "in_sample"
    assert 1 <= len(decoder.model.selected) <= 60


def test_swlda_raw_scores_are_weights_times_block_means(synthetic_decoder):
    epochs = synthetic_epochs(np.r_[np.ones(4), np.zeros(8)].astype(int), seed=4)
    features = bci2000_features(epochs * 1e6)  # BCI2000 works in microvolts
    np.testing.assert_allclose(
        synthetic_decoder.raw_scores(epochs), synthetic_decoder.model.linear_score(features)
    )


def test_swlda_score_epochs_is_the_kde_log_likelihood_ratio(synthetic_decoder):
    epochs = synthetic_epochs(np.r_[np.ones(4), np.zeros(8)].astype(int), seed=5)
    np.testing.assert_array_equal(
        synthetic_decoder.score_epochs(epochs),
        synthetic_decoder.kde.log_likelihood_ratio(synthetic_decoder.raw_scores(epochs)),
    )


def test_swlda_posterior_sums_to_one(synthetic_decoder):
    membership = row_column_membership()
    target = 14
    epochs = synthetic_epochs(membership[:, target].astype(int), seed=6)
    scores = synthetic_decoder.score_epochs(epochs)
    posterior = accumulate_evidence(membership, scores)
    assert posterior.shape == (36,)
    assert posterior.sum() == pytest.approx(1.0)
    assert int(np.argmax(posterior)) == target
    assert static_online_selection(synthetic_decoder.raw_scores(epochs), membership) == target


def test_swlda_out_of_fold_kde_is_available():
    epochs, labels, groups = synthetic_calibration()
    decoder = fit_swlda_from_epochs(
        epochs, labels, groups, channels=ONLINE_CHANNELS, sampling_frequency=256.0,
        kde_scores="out_of_fold",
    )
    assert decoder.kde_scores == "out_of_fold"
    llr = decoder.score_epochs(synthetic_epochs(np.r_[np.ones(3), np.zeros(3)].astype(int), seed=7))
    assert np.isfinite(llr).all()
    assert llr[:3].mean() > llr[3:].mean()


def test_swlda_fit_rejects_unusable_calibration():
    epochs, labels, groups = synthetic_calibration()
    few_targets = labels.copy()
    few_targets[few_targets == 1] = 0
    few_targets[:5] = 1
    with pytest.raises(ValueError, match="insufficient"):
        fit_swlda_from_epochs(epochs, few_targets, groups, channels=ONLINE_CHANNELS, sampling_frequency=256.0)
    with pytest.raises(ValueError, match="two calibration files"):
        fit_swlda_from_epochs(
            epochs, labels, np.full(len(labels), "one.edf"), channels=ONLINE_CHANNELS,
            sampling_frequency=256.0,
        )
    with pytest.raises(ValueError, match="kde"):
        fit_swlda_from_epochs(
            epochs, labels, groups, channels=ONLINE_CHANNELS, sampling_frequency=256.0,
            kde_scores="gaussian",
        )
    with pytest.raises(ValueError, match="channels"):
        fit_swlda_from_epochs(
            epochs, labels, groups, channels=ONLINE_CHANNELS[:4], sampling_frequency=256.0
        )


# ---------------------------------------------------------------------------------------
# Real calibration files (B_01 / SE001), skipped when the raw EEG archive is absent
# ---------------------------------------------------------------------------------------

SESSION_ROOT = companion_root() / "data" / "source_cache" / "bigP3BCI-data" / "StudyB" / "B_01" / "SE001"
TRAIN_PATHS = sorted(SESSION_ROOT.glob("Train/CB/*.edf")) if SESSION_ROOT.exists() else []
TRAIN_PATHS = [path for path in TRAIN_PATHS if not path.name.startswith("._")]
needs_session = pytest.mark.skipif(not TRAIN_PATHS, reason="B_01/SE001 raw EEG not available locally")


@needs_session
def test_calibration_epochs_are_raw_samples_from_each_phase2_onset():
    import mne
    from bigp3_als.features import select_calibration_events

    from authorship.neural_posterior import resolve_epoching
    from authorship.swlda import calibration_flash_epochs

    path = TRAIN_PATHS[0]
    spec = resolve_epoching("online", ONLINE_CHANNELS)
    epochs, labels, sampling_frequency = calibration_flash_epochs(path, spec)

    raw = mne.io.read_raw_edf(path, preload=False, verbose="ERROR")
    begin, stimulus_type, phase = raw.get_data(picks=["StimulusBegin", "StimulusType", "PhaseInSequence"])
    onsets, expected_labels = select_calibration_events(begin, phase, stimulus_type)
    keep = onsets + 205 <= raw.n_times
    assert sampling_frequency == pytest.approx(256.0, abs=1e-3)
    assert epochs.shape == (int(keep.sum()), 8, 205)
    np.testing.assert_array_equal(labels, expected_labels[keep])
    assert set(np.unique(labels)) == {0, 1}
    pz = raw.get_data(picks=["EEG_Pz"])[0]
    np.testing.assert_array_equal(epochs[:, ONLINE_CHANNELS.index("EEG_Pz"), 0], pz[onsets[keep]])
    np.testing.assert_array_equal(epochs[:, ONLINE_CHANNELS.index("EEG_Pz"), 204], pz[onsets[keep] + 204])


@needs_session
def test_swlda_session_decoder_on_real_calibration():
    from authorship.swlda import fit_swlda_session_decoder

    decoder = fit_swlda_session_decoder(TRAIN_PATHS)
    assert decoder.channels == ONLINE_CHANNELS
    assert 0.6 < decoder.train_auc <= 1.0
    assert 1 <= len(decoder.model.selected) <= 60
    assert decoder.model.n_steps <= 60
    assert decoder.n_target > 0 and decoder.n_nontarget > 5 * decoder.n_target - 1


# ---------------------------------------------------------------------------------------
# Helpers of scripts/build_flash_evidence.py for the SWLDA decoders
# ---------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def evidence_script():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    try:
        import build_flash_evidence
    except ModuleNotFoundError as error:  # skip only when the companion package is absent
        if not (error.name or "").startswith("bigp3_als"):
            raise
        pytest.skip(f"companion package not available: {error}")
    return build_flash_evidence


def _swlda_records(decoder, n_rows=3, conditions=("RC", "RC", "RC")):
    from authorship.flashes import pack_membership

    membership = row_column_membership(n_sequences=4)
    rows = []
    for trial, target, condition in zip(range(1, n_rows + 1), (14, 3, 27), conditions):
        epochs = synthetic_epochs(membership[:, target].astype(int), seed=40 + trial)
        rows.append(
            {
                "study": "StudyX",
                "participant_id": "X_01",
                "study_participant_id": "StudyX:X_01",
                "session_id": "SE001",
                "condition": condition,
                "relative_path": f"bigP3BCI-data/StudyX/X_01/SE001/Test/{condition}/f.edf",
                "trial_number": trial,
                "target_code": target + 1,
                "target_symbol": "OD1"[trial - 1],
                "archive_selected_symbol": "OD1"[trial - 1],
                "archive_correct": True,
                "n_flashes": len(membership),
                "n_flashes_dropped": 0,
                "flash_scores": decoder.raw_scores(epochs).tolist(),
                "flash_masks": pack_membership(membership).tolist(),
                "flash_onset_s": (np.arange(len(membership)) * 0.25).tolist(),
                "stimulus_code": list(range(len(membership))),
                "sequence_index": np.repeat(np.arange(4), 12).tolist(),
                "artifact_free": [True] * len(membership),
            }
        )
    return pd.DataFrame(rows), membership


def test_swlda_decoders_are_offered_by_the_script(evidence_script):
    assert {"swlda8", "swlda8_pooled", "swlda8_oof", "swlda16"} <= set(evidence_script.DECODERS)
    variants = evidence_script.SWLDA_VARIANTS
    assert variants["swlda8"] == (ONLINE_CHANNELS, True, "in_sample")
    assert variants["swlda8_pooled"] == (ONLINE_CHANNELS, False, "in_sample")
    assert variants["swlda8_oof"] == (ONLINE_CHANNELS, True, "out_of_fold")
    assert len(variants["swlda16"].channels) == 16
    assert variants["swlda16"].per_condition and variants["swlda16"].kde_scores == "in_sample"


@pytest.mark.parametrize(
    "decoder, kde_scores", [("swlda8", "in_sample"), ("swlda8_oof", "out_of_fold"), ("swlda16", "in_sample")]
)
def test_fit_decoder_passes_each_variants_channels_and_kde(evidence_script, monkeypatch, decoder, kde_scores):
    calls = []
    monkeypatch.setattr(
        evidence_script, "fit_swlda_session_decoder", lambda paths, **options: calls.append(options) or "fit"
    )
    assert evidence_script.fit_decoder(decoder, ["a.edf"]) == "fit"
    assert calls == [
        {"channels": evidence_script.SWLDA_VARIANTS[decoder].channels, "kde_scores": kde_scores}
    ]


def _session_files(conditions_train, conditions_test, session="SE001"):
    from pathlib import Path

    root = Path("/cache/bigP3BCI-data/StudyX/X_01") / session
    train = [root / "Train" / c / f"X_01_{session}_{c}_Train0{i}.edf" for c in conditions_train for i in (1, 2)]
    test = [root / "Test" / c / f"X_01_{session}_{c}_Test0{i}.edf" for c in conditions_test for i in (3, 4)]
    return train, test


def test_per_condition_calibration_uses_the_condition_files_when_they_exist(evidence_script):
    train, test = _session_files(["CB", "RC"], ["CB", "CBCol", "RC"])
    plan = evidence_script.calibration_assignments(train, False, test, per_condition=True)
    assert [assignment.conditions for assignment in plan] == [("CB",), ("CBCol",), ("RC",)]
    by_condition = {assignment.conditions[0]: assignment for assignment in plan}
    assert by_condition["CB"].scope == "condition"
    assert by_condition["CB"].train_paths == [path for path in train if path.parent.name == "CB"]
    assert by_condition["RC"].scope == "condition"
    assert by_condition["RC"].train_paths == [path for path in train if path.parent.name == "RC"]
    # no CBCol calibration in this session: fall back to all of the session's calibration files
    assert by_condition["CBCol"].scope == "session" and by_condition["CBCol"].train_paths == train
    for condition, assignment in by_condition.items():
        assert assignment.test_paths == [path for path in test if path.parent.name == condition]


def test_per_condition_calibration_falls_back_to_the_session_then_the_participant(evidence_script):
    """Conditions without their own calibration share one fit on the same files (Study F layout)."""
    train, test = _session_files(["CBCol"], ["Dyn", "DynBigram", "Static"])  # the Study F layout
    (shared,) = evidence_script.calibration_assignments(train, False, test, per_condition=True)
    assert shared.conditions == ("Dyn", "DynBigram", "Static")
    assert shared.scope == "session" and shared.train_paths == train and shared.test_paths == test
    pool, _ = _session_files(["CB"], [], session="SE002")  # no calibration in this session
    (fallback,) = evidence_script.calibration_assignments(pool, True, test, per_condition=True)
    assert fallback.conditions == ("Dyn", "DynBigram", "Static")
    assert fallback.scope == "participant" and fallback.train_paths == pool


def test_per_condition_calibration_groups_only_the_conditions_without_their_own_files(evidence_script):
    train, test = _session_files(["CB"], ["CB", "CBCol", "RC"])
    plan = evidence_script.calibration_assignments(train, False, test, per_condition=True)
    assert [(assignment.conditions, assignment.scope) for assignment in plan] == [
        (("CB",), "condition"),
        (("CBCol", "RC"), "session"),
    ]
    assert plan[1].train_paths == train
    assert plan[1].test_paths == [path for path in test if path.parent.name in ("CBCol", "RC")]


STUDY_F_SESSION = companion_root() / "data/source_cache/bigP3BCI-data/StudyF/F_03/SE001"
STUDY_L_SESSION = companion_root() / "data/source_cache/bigP3BCI-data/StudyL/L_01/SE001"


@pytest.mark.skipif(not (STUDY_F_SESSION.exists() and STUDY_L_SESSION.exists()), reason="raw EEG not available")
def test_swlda_plan_fits_study_f_once_per_session(evidence_script):
    sessions = {("StudyF", "F_03", "SE001"), ("StudyL", "L_01", "SE001")}
    for decoder in ("swlda8", "swlda8_oof", "swlda16"):
        tasks, skipped = evidence_script.plan_swlda_tasks(decoder, sessions)
        assert not skipped
        plan = sorted((key[0], assignment.conditions, assignment.scope) for key, assignment, _ in tasks)
        assert plan == [
            ("StudyF", ("Dyn", "DynBigram", "Static"), "session"),
            ("StudyL", ("CB",), "condition"),
            ("StudyL", ("CBCol",), "condition"),
            ("StudyL", ("RC",), "condition"),
        ]


def test_pooled_calibration_fits_one_classifier_per_session(evidence_script):
    train, test = _session_files(["CB", "RC"], ["CB", "CBCol", "RC"])
    (assignment,) = evidence_script.calibration_assignments(train, False, test, per_condition=False)
    assert assignment.conditions == ("CB", "CBCol", "RC")
    assert assignment.scope == "session" and assignment.train_paths == train
    assert assignment.test_paths == test
    (fallback,) = evidence_script.calibration_assignments(train, True, test, per_condition=False)
    assert fallback.scope == "participant"


def test_log_likelihood_ratio_columns_keep_the_raw_scores(evidence_script, synthetic_decoder):
    raw_records, _ = _swlda_records(synthetic_decoder)
    records = evidence_script.with_log_likelihood_ratios(raw_records, synthetic_decoder)
    assert list(records["flash_raw_scores"]) == list(raw_records["flash_scores"])
    for raw, llr in zip(records["flash_raw_scores"], records["flash_scores"]):
        np.testing.assert_array_equal(
            llr, synthetic_decoder.kde.log_likelihood_ratio(np.asarray(raw, dtype=float))
        )
    columns = list(records.columns)
    assert columns.index("flash_raw_scores") == columns.index("flash_scores") + 1


def test_swlda_selection_rows_carry_the_posterior_and_static_symbol(evidence_script, synthetic_decoder):
    from authorship.grid import SYMBOLS

    raw_records, membership = _swlda_records(synthetic_decoder)
    records = evidence_script.with_log_likelihood_ratios(raw_records, synthetic_decoder)
    rows = evidence_script.swlda_selection_rows(records)
    assert len(rows) == len(records)
    assert "flash_scores" not in rows.columns and "flash_masks" not in rows.columns
    for (_, row), (_, record) in zip(rows.iterrows(), records.iterrows()):
        posterior = np.asarray(row["p_neural"])
        np.testing.assert_allclose(
            posterior, accumulate_evidence(membership, np.asarray(record["flash_scores"]))
        )
        assert posterior.sum() == pytest.approx(1.0)
        index = static_online_selection(np.asarray(record["flash_raw_scores"]), membership)
        assert row["static_online_symbol"] == SYMBOLS[index]
    assert list(rows["static_online_symbol"]) == ["O", "D", "1"]


def test_swlda_key_check_requires_the_baseline_keys(evidence_script, synthetic_decoder):
    records, _ = _swlda_records(synthetic_decoder)
    baseline = records[["relative_path", "trial_number"]].copy()
    assert evidence_script.check_keys(records, baseline)["passed"]
    missing = evidence_script.check_keys(records.iloc[1:], baseline)
    assert not missing["passed"] and missing["n_missing_keys"] == 1
    extra = evidence_script.check_keys(records, baseline.iloc[1:])
    assert not extra["passed"] and extra["n_extra_keys"] == 1
    doubled = evidence_script.check_keys(pd.concat([records, records.iloc[:1]]), baseline)
    assert not doubled["passed"] and doubled["n_duplicate_keys"] == 1


BASELINE_COLUMNS = [
    "study", "participant_id", "study_participant_id", "session_id", "condition", "relative_path",
    "trial_number", "target_code", "target_symbol", "archive_selected_symbol", "archive_correct",
    "n_flashes", "n_flashes_dropped", "p_neural", "intended_phrase", "position_in_phrase",
    "context_prefix", "phrase_length", "phrase_is_numeric", "train_auc", "calibration_fallback",
]


def _two_condition_run(evidence_script, decoder):
    from authorship.context import add_context

    raw_records, _ = _swlda_records(decoder, conditions=("CB", "RC", "RC"))
    records = evidence_script.with_log_likelihood_ratios(raw_records, decoder)
    baseline = add_context(
        records[[c for c in BASELINE_COLUMNS[:13]]].assign(p_neural=[[1 / 36] * 36] * len(records))
    ).assign(train_auc=0.7, calibration_fallback=False)[BASELINE_COLUMNS]
    fits = []
    for condition, scope, auc in (("CB", "condition", 0.81), ("RC", "session", 0.92)):
        fits.append(
            {
                "session": "StudyX:X_01:SE001", "study": "StudyX", "participant_id": "X_01",
                "session_id": "SE001", "condition": condition, "fit": f"StudyX:X_01:SE001/{condition}",
                "calibration_scope": scope, "calibration_fallback": False, "n_calibration_files": 2,
                "calibration_files": ["a.edf", "b.edf"], "train_auc": auc, "n_selected_features": 9,
                "n_steps": 11, "stepwise_converged": True, "n_target": 30, "n_nontarget": 150,
            }
        )
    return records, baseline, fits


def test_swlda_selections_take_each_conditions_own_fit(evidence_script, synthetic_decoder):
    records, baseline, fits = _two_condition_run(evidence_script, synthetic_decoder)
    selections = evidence_script.build_swlda_selections(records, pd.DataFrame(fits), baseline)
    assert list(selections.columns) == BASELINE_COLUMNS + ["static_online_symbol"]
    assert list(selections["train_auc"]) == [0.81, 0.92, 0.92]
    assert list(selections["condition"]) == ["CB", "RC", "RC"]


def test_swlda_summary_records_the_calibration_scope(evidence_script, synthetic_decoder, tmp_path, monkeypatch):
    import json

    records, baseline, fits = _two_condition_run(evidence_script, synthetic_decoder)
    baseline.to_parquet(tmp_path / "selections.parquet", index=False)
    monkeypatch.setattr(evidence_script, "OUTPUT", tmp_path)
    evidence_script.finish_swlda("swlda8", records, fits, [], {("StudyX", "X_01", "SE001")})
    summary = json.loads((tmp_path / "swlda_summary_swlda8_subset.json").read_text())
    assert summary["calibration_scope_counts"] == {"condition": 1, "session": 1}
    assert [(row["condition"], row["calibration_scope"]) for row in summary["calibration"]] == [
        ("CB", "condition"),
        ("RC", "session"),
    ]
    assert summary["stepwise"] == {"p_enter": 0.10, "p_remove": 0.15, "max_steps": 60}
    assert summary["n_fits"] == 2 and summary["key_check"]["passed"]
    assert (tmp_path / "flash_swlda8_subset.parquet").exists()
    assert (tmp_path / "selections_swlda8_subset.parquet").exists()

    # a (session, condition) that could not be fitted leaves its keys missing: fail loudly
    with pytest.raises(SystemExit) as failure:
        evidence_script.finish_swlda("swlda8", records.iloc[1:], fits[1:], [], {("StudyX", "X_01", "SE001")})
    assert failure.value.code == 1
    assert (tmp_path / "flash_swlda8_subset.unverified.parquet").exists()
    assert not (tmp_path / "selections_swlda8_subset.parquet").exists()
    summary = json.loads((tmp_path / "swlda_summary_swlda8_subset.json").read_text())
    assert summary["key_check"]["n_missing_keys_by_session_condition"] == {"StudyX:X_01:SE001/CB": 1}


def test_swlda_summary_counts_a_shared_fit_once(evidence_script, synthetic_decoder, tmp_path, monkeypatch):
    import json

    records, baseline, fits = _two_condition_run(evidence_script, synthetic_decoder)
    shared = {"fit": "StudyX:X_01:SE001/CB+RC", "calibration_scope": "session", "train_auc": 0.6,
              "n_selected_features": 20, "n_steps": 60, "stepwise_converged": False}
    fits = [{**row, **shared} for row in fits]
    baseline.to_parquet(tmp_path / "selections.parquet", index=False)
    monkeypatch.setattr(evidence_script, "OUTPUT", tmp_path)
    evidence_script.finish_swlda("swlda8_oof", records, fits, [], {("StudyX", "X_01", "SE001")})
    summary = json.loads((tmp_path / "swlda_summary_swlda8_oof_subset.json").read_text())
    assert summary["n_fits"] == 1 and summary["n_session_conditions_fit"] == 2
    assert summary["n_fits_stopped_at_step_cap"] == 1 and summary["train_auc_median"] == 0.6
    assert summary["calibration_scope_counts"] == {"session": 2}
    assert summary["kde_scores"] == "out_of_fold"


def test_a_failed_selection_build_leaves_no_stale_table(evidence_script, synthetic_decoder, tmp_path, monkeypatch):
    records, baseline, fits = _two_condition_run(evidence_script, synthetic_decoder)
    baseline.to_parquet(tmp_path / "selections.parquet", index=False)
    stale = tmp_path / "selections_swlda8_subset.parquet"
    baseline.to_parquet(stale, index=False)
    monkeypatch.setattr(evidence_script, "OUTPUT", tmp_path)

    def failing_build(*args, **kwargs):
        raise SystemExit("SWLDA posteriors do not sum to one")

    monkeypatch.setattr(evidence_script, "build_swlda_selections", failing_build)
    with pytest.raises(SystemExit):
        evidence_script.finish_swlda("swlda8", records, fits, [], {("StudyX", "X_01", "SE001")})
    assert not stale.exists()


# ---------------------------------------------------------------------------------------
# A fit of the online channels that enters no feature is refitted on the shared channels
# ---------------------------------------------------------------------------------------


def test_a_fit_without_a_selected_feature_raises_the_dedicated_error():
    from authorship.swlda import NoFeatureSelected

    epochs, labels, groups = synthetic_calibration()
    with pytest.raises(NoFeatureSelected, match="selected no feature") as failure:
        fit_swlda_from_epochs(
            np.full_like(epochs, 1e-6), labels, groups, channels=ONLINE_CHANNELS, sampling_frequency=256.0
        )
    assert isinstance(failure.value, ValueError)


def _recording_fit(monkeypatch, evidence_script, outcomes):
    """Replace the SWLDA fit; outcomes maps a channel set to an exception or a value to return."""
    calls = []

    def fit(paths, **options):
        calls.append((list(paths), options))
        outcome = outcomes[tuple(options["channels"])]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(evidence_script, "fit_swlda_session_decoder", fit)
    return calls


@pytest.mark.parametrize(
    "decoder, kde_scores",
    [("swlda8", "in_sample"), ("swlda8_pooled", "in_sample"), ("swlda8_oof", "out_of_fold")],
)
def test_online_channel_fit_without_a_feature_is_refitted_on_the_shared_channels(
    evidence_script, monkeypatch, decoder, kde_scores
):
    from authorship.swlda import NoFeatureSelected

    shared = tuple(evidence_script.SHARED_EEG_CHANNELS)
    calls = _recording_fit(
        monkeypatch, evidence_script,
        {ONLINE_CHANNELS: NoFeatureSelected("stepwise regression selected no feature"), shared: "shared fit"},
    )
    fitted, channel_fallback = evidence_script.fit_decoder_with_channel_fallback(decoder, ["a.edf", "b.edf"])
    assert (fitted, channel_fallback) == ("shared fit", True)
    assert calls == [
        (["a.edf", "b.edf"], {"channels": ONLINE_CHANNELS, "kde_scores": kde_scores}),
        (["a.edf", "b.edf"], {"channels": shared, "kde_scores": kde_scores}),
    ]


def test_online_channel_fit_that_selects_features_is_not_refitted(evidence_script, monkeypatch):
    calls = _recording_fit(monkeypatch, evidence_script, {ONLINE_CHANNELS: "online fit"})
    assert evidence_script.fit_decoder_with_channel_fallback("swlda8", ["a.edf"]) == ("online fit", False)
    assert len(calls) == 1


def test_the_shared_channel_variant_has_no_fallback(evidence_script, monkeypatch):
    from authorship.swlda import NoFeatureSelected

    shared = tuple(evidence_script.SHARED_EEG_CHANNELS)
    calls = _recording_fit(monkeypatch, evidence_script, {shared: NoFeatureSelected("none")})
    with pytest.raises(NoFeatureSelected):
        evidence_script.fit_decoder_with_channel_fallback("swlda16", ["a.edf"])
    assert len(calls) == 1


def test_another_fit_error_still_raises_and_is_not_retried(evidence_script, monkeypatch):
    from authorship.swlda import NoFeatureSelected

    shared = tuple(evidence_script.SHARED_EEG_CHANNELS)
    calls = _recording_fit(
        monkeypatch, evidence_script, {ONLINE_CHANNELS: ValueError("insufficient calibration epochs: 3 target")}
    )
    with pytest.raises(ValueError, match="insufficient calibration epochs"):
        evidence_script.fit_decoder_with_channel_fallback("swlda8", ["a.edf"])
    assert len(calls) == 1

    # a refit that fails raises its own error
    calls = _recording_fit(
        monkeypatch, evidence_script,
        {ONLINE_CHANNELS: NoFeatureSelected("none"), shared: ValueError("at least two calibration files")},
    )
    with pytest.raises(ValueError, match="two calibration files"):
        evidence_script.fit_decoder_with_channel_fallback("swlda8", ["a.edf"])
    assert len(calls) == 2


def _stub_decoder(channels):
    from types import SimpleNamespace

    return SimpleNamespace(
        channels=tuple(channels), train_auc=0.8, n_target=30, n_nontarget=150,
        model=SimpleNamespace(selected=[1, 2, 3], n_steps=7, converged=True),
    )


def test_a_channel_fallback_is_recorded_in_the_fit_rows(evidence_script, monkeypatch):
    from pathlib import Path

    from authorship.swlda import NoFeatureSelected

    shared = tuple(evidence_script.SHARED_EEG_CHANNELS)
    monkeypatch.setattr(evidence_script, "swlda_flash_records", lambda *args: pd.DataFrame())
    assignment = evidence_script.CalibrationAssignment(
        ("CB", "RC"), [Path("/cache/X_01_SE001_CB_Train01.edf")], "session", []
    )
    key = ("StudyX", "X_01", "SE001")

    _recording_fit(
        monkeypatch, evidence_script,
        {ONLINE_CHANNELS: NoFeatureSelected("none"), shared: _stub_decoder(shared)},
    )
    fallback = evidence_script.run_swlda_task((key, assignment, "swlda8"))
    assert not fallback["skipped"]
    assert [(row["condition"], row["channel_fallback"], row["channels"]) for row in fallback["fits"]] == [
        ("CB", True, list(shared)), ("RC", True, list(shared)),
    ]

    _recording_fit(monkeypatch, evidence_script, {ONLINE_CHANNELS: _stub_decoder(ONLINE_CHANNELS)})
    online = evidence_script.run_swlda_task((key, assignment, "swlda8"))
    assert [(row["channel_fallback"], row["channels"]) for row in online["fits"]] == [
        (False, list(ONLINE_CHANNELS)), (False, list(ONLINE_CHANNELS)),
    ]

    # any other error leaves the assignment skipped, as before
    _recording_fit(monkeypatch, evidence_script, {ONLINE_CHANNELS: ValueError("insufficient calibration epochs")})
    failed = evidence_script.run_swlda_task((key, assignment, "swlda8"))
    assert failed["fits"] == [] and "insufficient" in failed["skipped"][0]["reason"]


def test_swlda_summary_counts_channel_fallback_fits(evidence_script, synthetic_decoder, tmp_path, monkeypatch):
    import json

    records, baseline, fits = _two_condition_run(evidence_script, synthetic_decoder)
    baseline.to_parquet(tmp_path / "selections.parquet", index=False)
    monkeypatch.setattr(evidence_script, "OUTPUT", tmp_path)
    sessions = {("StudyX", "X_01", "SE001")}
    shared = list(evidence_script.SHARED_EEG_CHANNELS)

    # fit rows that record no fallback count as none
    evidence_script.finish_swlda("swlda8", records, fits, [], sessions)
    summary = json.loads((tmp_path / "swlda_summary_swlda8_subset.json").read_text())
    assert summary["n_channel_fallback_fits"] == 0 and summary["channel_fallback_fits"] == []
    assert summary["channel_fallback_channels"] == shared

    fits = [
        {**row, "channel_fallback": row["condition"] == "RC",
         "channels": shared if row["condition"] == "RC" else list(ONLINE_CHANNELS)}
        for row in fits
    ]
    evidence_script.finish_swlda("swlda8", records, fits, [], sessions)
    summary = json.loads((tmp_path / "swlda_summary_swlda8_subset.json").read_text())
    assert summary["n_channel_fallback_fits"] == 1
    assert summary["channel_fallback_fits"] == ["StudyX:X_01:SE001/RC"]
    assert summary["key_check"]["passed"]
    assert {row["condition"]: (row["channel_fallback"], row["channels"]) for row in summary["calibration"]} == {
        "CB": (False, list(ONLINE_CHANNELS)), "RC": (True, shared),
    }

    no_fallback = [{**row, "channel_fallback": False} for row in fits]
    evidence_script.finish_swlda("swlda16", records, no_fallback, [], sessions)
    summary16 = json.loads((tmp_path / "swlda_summary_swlda16_subset.json").read_text())
    assert summary16["n_channel_fallback_fits"] == 0 and summary16["channel_fallback_channels"] is None
