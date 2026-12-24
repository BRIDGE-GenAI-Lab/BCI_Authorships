"""Tests for authorship/stopping_models.py: per-flash features, the learned commit model and its commit."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
import authorship.stopping_models as sm  # noqa: E402
from authorship.flashes import posterior_path  # noqa: E402
from authorship.measures import signal_table  # noqa: E402
from authorship.source_shares import conventional_summaries, source_shares  # noqa: E402

N = 36


def _random_path(rng: np.random.Generator, n_flashes: int, target: int, signal: float = 0.8) -> np.ndarray:
    membership = (rng.random((n_flashes, N)) < 0.2).astype(float)
    scores = rng.normal(0.0, 1.0, n_flashes) + signal * membership[:, target]
    return posterior_path(scores, membership, np.ones(n_flashes, dtype=bool))


def _prior_on(symbol: int, mass: float) -> np.ndarray:
    prior = np.full(N, (1.0 - mass) / (N - 1))
    prior[symbol] = mass
    return prior


def test_feature_names_follow_the_design():
    assert sm.FEATURES == ("fused_top_p", "fused_entropy_bits", "neural_top_p", "neural_entropy_bits",
                           "neural_support", "disagreement", "prior_support", "prior_top_p", "prior_entropy_bits",
                           "flash_index")
    assert sm.feature_names(with_ncf=False) == sm.FEATURES
    assert sm.feature_names(with_ncf=True) == sm.FEATURES + ("prior_share", "ncf_missing")


def test_flash_features_match_signal_table_at_last_flash():
    rng = np.random.default_rng(3)
    path = _random_path(rng, 40, target=5)
    prior = rng.dirichlet(np.full(N, 0.4))
    features = sm.flash_features(path, prior, with_ncf=True)
    assert features.shape == (40, 12)
    names = sm.feature_names(with_ncf=True)
    column = {name: features[:, j] for j, name in enumerate(names)}
    fused = source_shares(path, np.tile(prior, (40, 1)))["fused"]
    # Every flash, not only the last one, carries the run-time signals of the posterior in force there.
    for t in (39, 0, 17):
        table = signal_table(path[t], prior, fused[t])
        summary = conventional_summaries(path[t], prior, fused[t])
        for name in ("fused_top_p", "neural_top_p", "neural_entropy_bits", "neural_support", "disagreement",
                     "prior_top_p", "prior_entropy_bits", "prior_share"):
            assert column[name][t] == table[name].iloc[0], (name, t)
        assert column["fused_entropy_bits"][t] == summary["fused_entropy_bits"].iloc[0]
        floored = np.maximum(prior, 1e-12)
        assert column["prior_support"][t] == floored[int(np.argmax(fused[t]))]
        assert column["flash_index"][t] == t + 1
        assert column["ncf_missing"][t] == 0.0
    # Without NCF the first ten columns are the same.
    assert np.array_equal(sm.flash_features(path, prior, with_ncf=False), features[:, :10])


def test_flash_signals_stack_priors_and_match_one_prior_at_a_time():
    rng = np.random.default_rng(5)
    path = _random_path(rng, 25, target=11)
    priors = np.stack([rng.dirichlet(np.full(N, 0.3)) for _ in range(4)])
    signals = sm.flash_signals(path, priors)
    assert signals["features"].shape == (4, 25, 12)
    for k in range(4):
        single = sm.flash_features(path, priors[k], with_ncf=True)
        assert np.array_equal(signals["features"][k], single)
        shares = source_shares(path, np.tile(priors[k], (25, 1)))
        assert np.array_equal(signals["fused"][k], shares["fused"])
        assert np.array_equal(signals["fused_argmax"][k], shares["fused"].argmax(axis=1))
        assert np.array_equal(np.isnan(signals["ncf"][k]), np.isnan(shares["ncf"]))
    assert np.array_equal(signals["neural_argmax"], path.argmax(axis=1))


def test_commit_model_missing_ncf_indicator():
    # A flat neural row under a flat prior leaves both divergence terms at zero: NCF is undefined there.
    rng = np.random.default_rng(7)
    informative = _random_path(rng, 6, target=2, signal=1.5)
    path = np.vstack([np.full(N, 1.0 / N), informative])
    flat_prior = np.full(N, 1.0 / N)
    shares = source_shares(path, np.tile(flat_prior, (len(path), 1)))
    assert np.isnan(shares["prior_share"][0]) and np.isfinite(shares["prior_share"][1:]).all()
    features = sm.flash_features(path, flat_prior, with_ncf=True)
    share, missing = features[:, -2], features[:, -1]
    assert share[0] == 0.0 and missing[0] == 1.0
    assert np.array_equal(share[1:], shares["prior_share"][1:]) and (missing[1:] == 0.0).all()
    assert np.isfinite(features).all()
    signals = sm.flash_signals(path, flat_prior)
    assert int(signals["ncf_missing"].sum()) == 1 and np.isnan(signals["ncf"][0, 0])
    # A flat neural row under an informative prior is defined (NCF 0, prior share 1), not missing.
    informative_prior = _prior_on(3, 0.6)
    defined = sm.flash_features(path, informative_prior, with_ncf=True)
    assert defined[0, -1] == 0.0 and defined[0, -2] == pytest.approx(1.0)
    # The model never sees NaN: the coded rows fit and score, and a NaN feature is refused.
    stacked = np.vstack([features, defined])
    labels = np.array([0, 1, 1, 0, 1, 0, 1] * 2)
    groups = np.repeat([0, 1], len(path))
    model = sm.fit_commit_model(stacked, labels, groups)
    assert np.isfinite(sm.commit_probability(model, stacked)).all()
    broken = stacked.copy()
    broken[0, -2] = np.nan
    with pytest.raises(ValueError, match="finite"):
        sm.fit_commit_model(broken, labels, groups)
    with pytest.raises(ValueError, match="finite"):
        sm.commit_probability(model, broken)


def test_fit_commit_model_spec_and_equal_weight_per_group():
    rng = np.random.default_rng(11)
    features = rng.normal(size=(300, 3))
    labels = (features[:, 0] + rng.normal(size=300) > 0.3).astype(int)
    groups = np.repeat(np.arange(6), [10, 20, 30, 40, 80, 120])
    model = sm.fit_commit_model(features, labels, groups)
    scaler, classifier = model[0], model[-1]
    assert type(scaler).__name__ == "StandardScaler"
    assert type(classifier).__name__ == "LogisticRegression"
    # The primary model has no class weights, so it estimates P(fused argmax is the target | features).
    assert classifier.C == 1.0 and classifier.max_iter == 1000 and classifier.class_weight is None
    # Every group (a selection) carries the same total weight, whatever its number of rows.
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    counts = np.bincount(groups)
    for class_weight in (None, "balanced"):
        fitted = sm.fit_commit_model(features, labels, groups, class_weight=class_weight)
        assert fitted[-1].class_weight == class_weight
        reference = make_pipeline(StandardScaler(),
                                  LogisticRegression(C=1.0, max_iter=1000, class_weight=class_weight))
        reference.fit(features, labels, logisticregression__sample_weight=1.0 / counts[groups])
        assert np.allclose(fitted[-1].coef_, reference[-1].coef_, rtol=0, atol=1e-10)
        # Group weights scale a group's total weight; the default is 1 per group.
        weights = {g: (2.0 if g < 3 else 0.5) for g in range(6)}
        weighted = sm.fit_commit_model(features, labels, groups, group_weights=weights, class_weight=class_weight)
        reference.fit(features, labels,
                      logisticregression__sample_weight=np.array([weights[g] for g in groups]) / counts[groups])
        assert np.allclose(weighted[-1].coef_, reference[-1].coef_, rtol=0, atol=1e-10)
    # Unweighted, the mean predicted probability tracks the share of positive rows (one group, equal weights);
    # balanced weights pull it towards one half.
    one_group = np.zeros(300, dtype=int)
    unweighted = sm.commit_probability(sm.fit_commit_model(features, labels, one_group), features).mean()
    balanced = sm.commit_probability(sm.fit_commit_model(features, labels, one_group, class_weight="balanced"),
                                     features).mean()
    assert abs(unweighted - labels.mean()) < 0.01 and abs(balanced - 0.5) < abs(unweighted - 0.5)
    with pytest.raises(ValueError, match="both classes"):
        sm.fit_commit_model(features, np.ones(300, dtype=int), groups)
    with pytest.raises(ValueError, match="class_weight"):
        sm.fit_commit_model(features, labels, groups, class_weight="auto")


def test_commit_probability_matches_predict_proba_for_any_leading_shape():
    rng = np.random.default_rng(13)
    features = rng.normal(size=(200, 4))
    labels = (features[:, 1] > 0).astype(int)
    model = sm.fit_commit_model(features, labels, np.arange(200) // 10)
    probability = sm.commit_probability(model, features)
    assert np.abs(probability - model.predict_proba(features)[:, 1]).max() < 1e-12
    stacked = features.reshape(5, 40, 4)
    assert np.array_equal(sm.commit_probability(model, stacked), probability.reshape(5, 40))


def test_commit_flash_cap_fallback():
    scores = np.array([0.2, 0.55, 0.7, 0.95, 0.6])
    # The first flash whose score reaches tau commits and emits the fused argmax under either fallback.
    for fallback in ("fused", "neural"):
        commit = sm.commit_flash(scores, 0.7, 5, cap_fallback=fallback)
        assert commit == sm.ModelCommit(n_flashes=3, capped=False, emits="fused")
    assert sm.commit_flash(scores, 0.5, 5, cap_fallback="neural").n_flashes == 2
    # No flash reaches tau: a capped commit at the last flash, which emits the neural argmax under the twin.
    assert sm.commit_flash(scores, 0.99, 5, cap_fallback="fused") == sm.ModelCommit(5, True, "fused")
    assert sm.commit_flash(scores, 0.99, 5, cap_fallback="neural") == sm.ModelCommit(5, True, "neural")
    # A flash outside the model's domain cannot commit, whatever its score.
    eligible = np.array([True, True, False, True, True])
    assert sm.commit_flash(scores, 0.7, 5, cap_fallback="fused", eligible=eligible).n_flashes == 4
    assert sm.commit_flash(scores, 0.7, 5, cap_fallback="neural",
                           eligible=np.zeros(5, dtype=bool)) == sm.ModelCommit(5, True, "neural")
    # A commit reached at the last flash is not capped.
    last = sm.commit_flash(np.array([0.1, 0.1, 0.8]), 0.8, 3, cap_fallback="neural")
    assert last == sm.ModelCommit(3, False, "fused")
    with pytest.raises(ValueError, match="cap_fallback"):
        sm.commit_flash(scores, 0.7, 5, cap_fallback="prior")
    with pytest.raises(ValueError, match="n_flashes"):
        sm.commit_flash(scores, 0.7, 4, cap_fallback="fused")
    with pytest.raises(ValueError, match="tau"):
        sm.commit_flash(scores, float("nan"), 5, cap_fallback="fused")
    with pytest.raises(ValueError, match="finite"):
        sm.commit_flash(np.array([0.2, np.nan, 0.9]), 0.7, 3, cap_fallback="fused")


def test_first_commits_match_commit_flash():
    rng = np.random.default_rng(17)
    taus = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.925, 0.95, 0.975, 0.99])
    scores = rng.random((6, 30)) ** 0.3
    eligible = rng.random((6, 30)) < 0.7
    index, capped = sm.first_commits(scores, eligible, taus)
    assert index.shape == capped.shape == (6, len(taus))
    for k in range(6):
        for j, tau in enumerate(taus):
            commit = sm.commit_flash(scores[k], tau, 30, cap_fallback="fused", eligible=eligible[k])
            assert index[k, j] + 1 == commit.n_flashes and bool(capped[k, j]) == commit.capped
    # A higher threshold never commits earlier.
    assert (np.diff(index, axis=1) >= 0).all()


def test_commit_model_heldout_rows_unused(monkeypatch):
    rng = np.random.default_rng(19)
    participants_of_group = np.array(list("aabbccddeeffgghh"))
    groups = np.repeat(np.arange(16), 12)
    participants = participants_of_group[groups]
    features = rng.normal(size=(len(groups), 3))
    labels = (features[:, 0] + rng.normal(size=len(groups)) > 0).astype(int)
    fold_of = {p: i % 4 for i, p in enumerate(sorted(set(participants)))}
    seen = []
    original = sm.fit_commit_model

    def spy(x, y, g, **kwargs):
        seen.append((np.array(x, copy=True), np.array(g, copy=True)))
        return original(x, y, g, **kwargs)

    monkeypatch.setattr(sm, "fit_commit_model", spy)
    models = sm.fit_fold_models(features, labels, groups, participants, fold_of)
    assert sorted(models) == [0, 1, 2, 3] and len(seen) == 4
    for k, (x, g) in zip(sorted(models), seen):
        held = {p for p, f in fold_of.items() if f == k}
        assert not ({participants_of_group[i] for i in np.unique(g)} & held)
        expected = np.array([fold_of[p] != k for p in participants])
        # Every training row, and nothing else, reached the fit.
        assert np.array_equal(x, features[expected]) and np.array_equal(g, groups[expected])
    with pytest.raises(ValueError, match="fold"):
        sm.fit_fold_models(features, labels, groups, participants, {p: 0 for p in "abcdefg"})
