"""Tests for the NCF identifiability digest: grouped cross-fitting, the counterexample, the path identity and
the absolute terms on the stored calibrated frames."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import ncf_identifiability as ni  # noqa: E402
import ncf_measurement  # noqa: E402
from authorship.measures import fuse_rows, signal_table  # noqa: E402
from authorship.source_shares import CONVENTIONAL_SUMMARIES, conventional_summaries, source_shares  # noqa: E402
from run_stats import CLUSTER, INTERMEDIATE, PRIMARY_PRIOR, participant_mean  # noqa: E402

MEASURE_DIGEST = Path(__file__).resolve().parents[1] / "results" / "digests" / "measure_comparison_digest.json"


def _synthetic(n_participants: int = 12, per: int = 25, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = n_participants * per
    features = pd.DataFrame(rng.normal(size=(n, 3)), columns=["a", "b", "c"])
    target = 0.6 * features["a"].to_numpy() + 0.2 * features["b"].to_numpy() ** 2 + 0.3 * rng.normal(size=n)
    groups = np.repeat([f"p{i:02d}" for i in range(n_participants)], per)
    return features.assign(**{CLUSTER: groups}), target


def test_explained_variance_uses_grouped_folds(monkeypatch):
    """Spy on the splitter, fit and predict: each model is fitted on exactly its fold's train rows, predicts exactly
    its fold's test rows, the train and test participants are disjoint, and every selection is predicted once."""
    frame, target = _synthetic()
    features = frame[["a", "b", "c"]]
    matrix = features.to_numpy(dtype=float)
    groups = frame[CLUSTER].to_numpy()
    folds, fits, predicts = [], [], []
    real_splitter, real_model = ni.GroupKFold, ni.HistGradientBoostingRegressor

    class SpyGroupKFold(real_splitter):
        def split(self, X, y=None, groups=None):
            for train, test in super().split(X, y, groups):
                folds.append((train.copy(), test.copy()))
                yield train, test

    class SpyModel:
        def __init__(self, **kwargs):
            self.model = real_model(**kwargs)
            self.fit_rows = None

        def fit(self, X, y):
            self.fit_rows = (np.array(X), np.array(y))
            fits.append(self.fit_rows)
            self.model.fit(X, y)
            return self

        def predict(self, X):
            out = self.model.predict(X)
            predicts.append((self.fit_rows, np.array(X), np.array(out)))
            return out

    monkeypatch.setattr(ni, "GroupKFold", SpyGroupKFold)
    monkeypatch.setattr(ni, "HistGradientBoostingRegressor", SpyModel)
    r2, predictions = ni.cross_fitted_r2(features, target, groups)
    assert len(folds) == len(fits) == len(predicts) == ni.N_FOLDS == 5
    for (train, test), fit, (model_fit, predicted_rows, predicted) in zip(folds, fits, predicts):
        assert set(groups[train]).isdisjoint(set(groups[test]))
        np.testing.assert_array_equal(fit[0], matrix[train])  # fitted on the train rows, and nothing else
        np.testing.assert_array_equal(fit[1], target[train])
        assert model_fit[0] is fit[0] and model_fit[1] is fit[1]  # the model that predicts is the one fitted here
        np.testing.assert_array_equal(predicted_rows, matrix[test])  # predicts the test rows, and nothing else
        np.testing.assert_array_equal(predictions[test], predicted)  # and those predictions are what is kept
    covered = np.sort(np.concatenate([test for _, test in folds]))
    np.testing.assert_array_equal(covered, np.arange(len(target)))  # every selection predicted once, out of fold
    assert np.isfinite(predictions).all()
    expected = 1.0 - np.sum((target - predictions) ** 2) / np.sum((target - target.mean()) ** 2)
    assert r2 == pytest.approx(expected, abs=1e-15)
    assert 0.2 < r2 < 1.0


def test_regressor_is_histogram_gradient_boosting_with_seed_zero(monkeypatch):
    frame, target = _synthetic()
    made = []
    real = ni.HistGradientBoostingRegressor

    def spy(**kwargs):
        made.append(kwargs)
        return real(**kwargs)

    monkeypatch.setattr(ni, "HistGradientBoostingRegressor", spy)
    ni.cross_fitted_r2(frame[["a", "b", "c"]], target, frame[CLUSTER].to_numpy())
    assert made == [{"random_state": 0}] * 5


def test_explained_variance_drops_and_counts_missing_ncf():
    frame, target = _synthetic()
    target = target.copy()
    target[[3, 40, 41]] = np.nan
    block = ni.explained_variance(frame.assign(ncf=target), features=["a", "b", "c"], n_replicates=20)
    assert block["n_selections_used"] == len(target) - 3
    assert block["n_ncf_missing_excluded"] == 3
    assert block["r2"]["estimate"] == pytest.approx(1.0 - block["share_not_explained"]["estimate"], abs=1e-15)
    assert block["r2"]["bootstrap_replicates"] == 20
    assert block["r2"]["ci_low"] <= block["r2"]["ci_high"]


def test_counterexample_block_matches_the_checked_values():
    block = ni.counterexample_block()
    assert block["A"]["ncf"] == pytest.approx(0.5517, abs=1e-4)
    assert block["B"]["ncf"] == pytest.approx(0.4483, abs=1e-4)
    assert set(block["A"]["conventional_summaries"]) == set(CONVENTIONAL_SUMMARIES)
    assert block["max_abs_difference_conventional_summaries"] <= 1e-12
    assert block["A"]["conventional_summaries"]["disagreement"] == 0
    for name in ("A", "B"):
        assert block[name]["path_identity_max_abs_error_nats"] <= 1e-12


def test_counterexample_b_is_a_with_the_sources_swapped_up_to_relabelling():
    """The relation the digest's swap note states, derived from the code: relabel the symbols so that A's prior
    becomes the neural weights; the neural weights then become B's prior, so (neural, B) is (neural, A) with the two
    sources exchanged, and NCF_B = 1 - NCF_A."""
    neural = ni._normalized(ni.COUNTEREXAMPLE["neural"])
    prior_a, prior_b = ni._normalized(ni.COUNTEREXAMPLE["A"]), ni._normalized(ni.COUNTEREXAMPLE["B"])
    relabel = np.array([list(prior_a).index(value) for value in neural])  # prior_a[relabel] == neural
    np.testing.assert_array_equal(prior_a[relabel], neural)
    np.testing.assert_array_equal(neural[relabel], prior_b)
    swapped_then_relabelled = source_shares(prior_a, neural, 1.0)  # neural term A, prior term n: sources exchanged
    direct = source_shares(neural, prior_b, 1.0)
    original = source_shares(neural, prior_a, 1.0)
    assert direct["ncf"][0] == pytest.approx(swapped_then_relabelled["ncf"][0], abs=1e-15)
    assert direct["ncf"][0] == pytest.approx(1.0 - original["ncf"][0], abs=1e-15)
    assert direct["d_fused_prior_bits"][0] == pytest.approx(original["d_fused_reference_bits"][0], abs=1e-15)
    assert direct["d_fused_reference_bits"][0] == pytest.approx(original["d_fused_prior_bits"][0], abs=1e-15)
    block = ni.counterexample_block()
    note = block["swap_note"]
    assert "B is A with the neural and prior terms swapped" in note and "relabelling of the symbols" in note
    assert "NCF_B = 1 - NCF_A" in note
    assert block["A"]["ncf"] + block["B"]["ncf"] == pytest.approx(1.0, abs=1e-15)


def test_explained_variance_method_says_the_interval_holds_the_models_fixed_and_pools_selections():
    method = ni.EXPLAINED_VARIANCE_METHOD
    assert "holds the fitted models fixed" in method
    assert "pools selections" in method
    assert "narrower than an interval that also refits the models" in method
    assert "not participant-weighted" in method


def test_path_identity_block():
    block = ni.path_identity_block()
    assert block["n_pairs"] == 100 and block["seed"] == 0 and block["n_symbols"] == 36
    assert block["max_abs_error_nats"] <= 1e-12
    assert block["smallest_probability"] > 1e-12


def test_properties_block_holds():
    block = ni.properties_block()
    assert block["beta_one_vs_attribution_row_max_abs_difference"] <= 1e-12
    assert block["beta_one_prior_share_bit_identical_to_measures"] is True
    assert max(block["uniform_prior_max_abs_prior_share"].values()) <= 1e-12
    assert max(block["uniform_neural_max_abs_ncf"].values()) <= 1e-12
    assert max(block["identical_sources_max_abs_ncf_minus_half"].values()) <= 1e-12
    assert block["swap_max_abs_ncf_sum_minus_one"] <= 1e-12
    assert all(block["both_flat_ncf_missing"].values())


def test_absolute_terms_block_on_synthetic_rows():
    rng = np.random.default_rng(3)
    neural = rng.dirichlet(np.full(36, 0.5), size=60)
    prior = rng.dirichlet(np.full(36, 0.5), size=60)
    groups = np.repeat(["a", "b", "c", "d", "e", "f"], 10)
    shares = source_shares(neural, prior)
    block = ni.absolute_terms(shares, groups, n_replicates=20)
    data = pd.DataFrame({CLUSTER: groups, "d": shares["d_fused_reference_bits"]})
    entry = block["d_fused_reference_bits"]
    assert entry["participant_weighted_mean"]["estimate"] == participant_mean(data, "d")
    assert entry["selection_median"] == float(np.median(shares["d_fused_reference_bits"]))
    assert entry["selection_iqr"] == [float(np.percentile(shares["d_fused_reference_bits"], 25)),
                                      float(np.percentile(shares["d_fused_reference_bits"], 75))]
    assert set(block) >= {"d_fused_reference_bits", "d_fused_prior_bits", "ncf", "prior_share", "n_ncf_missing"}


def _rows_36(seed: int = 5, n: int = 40):
    rng = np.random.default_rng(seed)
    neural = rng.dirichlet(np.full(36, 0.5), size=n)
    prior = rng.dirichlet(np.full(36, 0.5), size=n)
    fused = fuse_rows(neural, prior, 1.0)
    frame = signal_table(neural, prior, fused)  # what measure_comparison's calibrated frame carries
    summaries = conventional_summaries(neural, prior, fused)
    return neural, prior, fused, frame, summaries


def test_signal_table_columns_are_the_nine_conventional_summaries_that_are_not_fused_summaries():
    assert len(ni.SIGNAL_TABLE_COLUMNS) == 9
    assert ni.FUSED_SUMMARIES == ("fused_entropy_bits", "fused_margin")
    assert set(ni.SIGNAL_TABLE_COLUMNS) | set(ni.FUSED_SUMMARIES) == set(CONVENTIONAL_SUMMARIES)
    assert set(ni.SIGNAL_TABLE_COLUMNS).isdisjoint(ni.FUSED_SUMMARIES)
    neural, prior, fused, frame, _ = _rows_36()
    assert set(ni.SIGNAL_TABLE_COLUMNS) <= set(frame.columns)  # measures.signal_table carries all nine
    assert not set(ni.FUSED_SUMMARIES) & set(frame.columns)  # and neither fused entropy nor margin


def test_check_conventional_summaries_accepts_matching_rows_and_names_all_nine_columns():
    neural, prior, fused, frame, summaries = _rows_36()
    report = ni.check_conventional_summaries(frame, summaries, neural, prior, fused)
    assert report["conventional_summaries_bit_identical_to_signal_table"] == list(ni.SIGNAL_TABLE_COLUMNS)
    assert len(report["conventional_summaries_bit_identical_to_signal_table"]) == 9
    assert report["fused_posterior_bit_identical_to_measures_fuse_rows"] is True
    assert report["fused_summaries_bit_identical_to_ncf_measurement_fused_signals"] == list(ni.FUSED_SUMMARIES)
    expected = ncf_measurement.fused_signals(fuse_rows(neural, prior, 1.0))
    for column in ni.FUSED_SUMMARIES:
        np.testing.assert_array_equal(summaries[column].to_numpy(), expected[column].to_numpy())


@pytest.mark.parametrize("column", ["neural_top_p", "neural_entropy_bits", "neural_margin", "neural_support",
                                    "disagreement", "reversal_margin", "prior_top_p", "prior_entropy_bits",
                                    "fused_top_p"])
def test_check_conventional_summaries_stops_when_any_of_the_nine_columns_is_absent_or_differs(column):
    neural, prior, fused, frame, summaries = _rows_36()
    with pytest.raises(RuntimeError, match=column):
        ni.check_conventional_summaries(frame.drop(columns=[column]), summaries, neural, prior, fused)
    changed = frame.copy()
    changed[column] = changed[column].astype(float) + 1e-9
    with pytest.raises(RuntimeError, match=column):
        ni.check_conventional_summaries(changed, summaries, neural, prior, fused)


@pytest.mark.parametrize("column", ["fused_entropy_bits", "fused_margin"])
def test_check_conventional_summaries_stops_when_fused_entropy_or_margin_differs(column):
    neural, prior, fused, frame, summaries = _rows_36()
    changed = summaries.copy()
    changed.loc[3, column] += 1e-9
    with pytest.raises(RuntimeError, match=column):
        ni.check_conventional_summaries(frame, changed, neural, prior, fused)


def test_check_conventional_summaries_stops_when_the_fused_posterior_is_not_the_measures_one():
    neural, prior, fused, frame, summaries = _rows_36()
    other = fuse_rows(neural, prior, 2.0)  # a different fusion; its own signal table and summaries agree with it
    with pytest.raises(RuntimeError, match="fused posterior differs from measures.fuse_rows"):
        ni.check_conventional_summaries(
            signal_table(neural, prior, other), conventional_summaries(neural, prior, other), neural, prior, other)


REAL_DATA = pytest.mark.skipif(
    not (INTERMEDIATE / "selections_swlda8.parquet").exists() or not MEASURE_DIGEST.exists(),
    reason="real intermediates not present in this checkout",
)


@pytest.fixture(scope="module")
def real_frames():
    priors = pd.read_parquet(INTERMEDIATE / "priors.parquet")
    return {decoder: ni.calibrated_rows(decoder, priors) for decoder in ("swlda8", "logistic")}


@REAL_DATA
@pytest.mark.parametrize("decoder", ["swlda8", "logistic"])
def test_absolute_terms_reproduce_mean_prior_share(decoder, real_frames):
    """source_shares on the stored calibrated frames gives measure_comparison_digest's mean prior share exactly."""
    stored = json.loads(MEASURE_DIGEST.read_text())["system_copy_spelling"]
    row = next(r for r in stored if r["decoder"] == decoder and r["prior_model"] == PRIMARY_PRIOR and r["beta"] == 1.0)
    frame, neural, prior = real_frames[decoder]
    shares = source_shares(neural, prior, 1.0)
    data = pd.DataFrame({CLUSTER: frame[CLUSTER].to_numpy(), "prior_share": shares["prior_share"]})
    assert participant_mean(data, "prior_share") == row["mean_prior_share"], decoder
    assert int(np.isnan(shares["prior_share"]).sum()) == row["n_prior_share_missing"]
    check = ni.reproduction_check(decoder, frame, shares, stored)
    assert check["mean_prior_share_equal"] is True


@REAL_DATA
@pytest.mark.parametrize("decoder", ["swlda8", "logistic"])
def test_real_frames_carry_all_nine_signal_columns_and_fused_summaries_match_ncf_measurement(decoder, real_frames):
    frame, neural, prior = real_frames[decoder]
    assert len(ni.SIGNAL_TABLE_COLUMNS) == 9
    assert [c for c in ni.SIGNAL_TABLE_COLUMNS if c not in frame.columns] == []  # all nine present, none skipped
    shares = source_shares(neural, prior, 1.0)
    summaries = conventional_summaries(neural, prior, shares["fused"])
    for column in ni.SIGNAL_TABLE_COLUMNS:
        np.testing.assert_array_equal(summaries[column].to_numpy(), frame[column].to_numpy())
    fused = fuse_rows(neural, prior, 1.0)
    np.testing.assert_array_equal(shares["fused"], fused)
    expected = ncf_measurement.fused_signals(fused)
    for column in ni.FUSED_SUMMARIES:
        np.testing.assert_array_equal(summaries[column].to_numpy(), expected[column].to_numpy())
    report = ni.check_conventional_summaries(frame, summaries, neural, prior, shares["fused"])
    assert len(report["conventional_summaries_bit_identical_to_signal_table"]) == 9
    assert report["fused_summaries_bit_identical_to_ncf_measurement_fused_signals"] == list(ni.FUSED_SUMMARIES)


# ---------------------------------------------------------------- the stored digest


STORED_DIGEST = Path(__file__).resolve().parents[1] / "results" / "digests" / "ncf_identifiability_digest.json"


@pytest.mark.skipif(not STORED_DIGEST.exists(), reason="digest not yet written")
def test_stored_digest_records_the_summary_checks_the_swap_note_and_the_interval_note():
    digest = json.loads(STORED_DIGEST.read_text())
    for decoder in ("swlda8", "logistic"):
        checks = digest["checks"][decoder]
        assert checks["conventional_summaries_bit_identical_to_signal_table"] == list(ni.SIGNAL_TABLE_COLUMNS)
        assert len(checks["conventional_summaries_bit_identical_to_signal_table"]) == 9
        assert checks["fused_posterior_bit_identical_to_measures_fuse_rows"] is True
        assert checks["fused_summaries_bit_identical_to_ncf_measurement_fused_signals"] == list(ni.FUSED_SUMMARIES)
        assert checks["all_equal"] is True
    assert digest["counterexample"]["swap_note"] == ni.counterexample_block()["swap_note"]
    assert digest["methods"]["explained_variance"] == ni.EXPLAINED_VARIANCE_METHOD
    assert digest["code_files_sha256"]["authorship/source_shares.py"]
