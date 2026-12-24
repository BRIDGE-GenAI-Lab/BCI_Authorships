"""Tests for the per-selection signals compared with the neural contribution fraction."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from authorship import measures  # noqa: E402
from authorship.attribution import attribution_row, fuse, log_odds_contribution, shapley_contribution  # noqa: E402
from authorship.flashes import pack_membership, posterior_path  # noqa: E402
from authorship.measures import (  # noqa: E402
    DISTANCE_KINDS,
    SIGNAL_NAMES,
    VARIANT_KINDS,
    bootstrap_cv_auroc,
    concentration,
    distance,
    gini,
    grouped_cv_auroc,
    prior_share_variant,
    prior_share_variants,
    replicate_draws,
    selection_signals,
    signal_table,
    split_sequence_posteriors,
    top_fraction_jaccard,
)
from run_stats import CLUSTER, cluster_bootstrap  # noqa: E402

N = 36
UNIFORM = np.full(N, 1.0 / N)


def _random_triples(n_rows: int, seed: int = 0, beta: float = 1.0):
    rng = np.random.default_rng(seed)
    neural = rng.dirichlet(np.full(N, 0.3), size=n_rows)
    prior = rng.dirichlet(np.full(N, 0.5), size=n_rows)
    fused = np.stack([fuse(n, p, beta=beta) for n, p in zip(neural, prior)])
    return neural, prior, fused


def _peaked(top_index: int, top: float, second_index: int | None = None, second: float = 0.0) -> np.ndarray:
    vector = np.zeros(N)
    vector[top_index] = top
    if second_index is not None:
        vector[second_index] = second
    rest = [i for i in range(N) if vector[i] == 0]
    vector[rest] = (1.0 - vector.sum()) / len(rest)
    return vector


# ---------------------------------------------------------------- prior-share variants


def test_kl_variant_equals_one_minus_ncf():
    neural, prior, fused = _random_triples(200, seed=1)
    expected = np.array([
        1.0 - attribution_row(n, p, f, 0)["ncf"] for n, p, f in zip(neural, prior, fused)
    ])
    scalar = np.array([prior_share_variant(f, n, p, "kl") for n, p, f in zip(neural, prior, fused)])
    assert np.array_equal(scalar, expected)
    vectorized = prior_share_variants(fused, neural, prior, "kl")
    np.testing.assert_allclose(vectorized, expected, rtol=0, atol=1e-12)
    signals = [selection_signals(n, p, f)["prior_share"] for n, p, f in zip(neural, prior, fused)]
    assert np.array_equal(np.array(signals), expected)


def test_kl_variant_is_nan_where_ncf_is_undefined():
    # Uninformative evidence and a uniform prior: both displacements are zero, NCF is NaN.
    assert np.isnan(attribution_row(UNIFORM, UNIFORM, UNIFORM, 0)["ncf"])
    assert np.isnan(prior_share_variant(UNIFORM, UNIFORM, UNIFORM, "kl"))
    assert np.isnan(prior_share_variants(UNIFORM[None], UNIFORM[None], UNIFORM[None], "kl")[0])
    # The distance variants are 0 there by definition.
    for kind in DISTANCE_KINDS:
        assert prior_share_variant(UNIFORM, UNIFORM, UNIFORM, kind) == 0.0
        assert prior_share_variants(UNIFORM[None], UNIFORM[None], UNIFORM[None], kind)[0] == 0.0


def test_variants_bounded_and_zero_for_uniform_prior():
    neural, prior, fused = _random_triples(150, seed=2)
    for kind in ("kl",) + DISTANCE_KINDS:
        values = prior_share_variants(fused, neural, prior, kind)
        assert np.isfinite(values).all()
        assert (values >= 0).all() and (values <= 1).all(), kind
    uniform = np.tile(UNIFORM, (len(neural), 1))
    fused_uniform = np.stack([fuse(n, UNIFORM) for n in neural])
    targets = np.arange(len(neural)) % N
    for kind in VARIANT_KINDS:
        values = prior_share_variants(fused_uniform, neural, uniform, kind, target_index=targets)
        np.testing.assert_allclose(values, 0.0, atol=1e-9, err_msg=kind)
        scalar = prior_share_variant(fused_uniform[0], neural[0], UNIFORM, kind, target_index=int(targets[0]))
        assert abs(scalar) <= 1e-9, kind


def test_logodds_and_shapley_follow_table_s14_formalisms():
    neural, prior, fused = _random_triples(60, seed=3)
    targets = np.arange(60) % N
    for row, (n, p, f) in enumerate(zip(neural, prior, fused)):
        k = int(targets[row])
        assert prior_share_variant(f, n, p, "logodds", target_index=k) == pytest.approx(
            log_odds_contribution(n, p, f, k), rel=1e-12)
        neural_shapley, prior_shapley = shapley_contribution(n, p, f, k)
        assert prior_share_variant(f, n, p, "shapley", target_index=k) == pytest.approx(
            prior_shapley / (neural_shapley + prior_shapley), rel=1e-12)
    for kind in ("logodds", "shapley"):
        scalar = np.array([prior_share_variant(f, n, p, kind, target_index=int(k))
                           for n, p, f, k in zip(neural, prior, fused, targets)])
        vectorized = prior_share_variants(fused, neural, prior, kind, target_index=targets)
        np.testing.assert_allclose(vectorized, scalar, rtol=1e-10, atol=1e-12)
    # Without a target index the emitted symbol (fused argmax) is used.
    k = int(fused[0].argmax())
    assert prior_share_variant(fused[0], neural[0], prior[0], "logodds") == pytest.approx(
        log_odds_contribution(neural[0], prior[0], fused[0], k), rel=1e-12)


def test_js_hellinger_tv_symmetric_distance_properties():
    rng = np.random.default_rng(4)
    a, b = rng.dirichlet(np.ones(N), size=2)
    first = np.zeros(N)
    first[0] = 1.0
    second = np.zeros(N)
    second[1] = 1.0
    for kind in DISTANCE_KINDS:
        assert distance(a, b, kind) == pytest.approx(distance(b, a, kind), rel=1e-12)
        assert distance(a, a, kind) == pytest.approx(0.0, abs=1e-12)
        assert 0.0 < distance(a, b, kind) <= 1.0
        # Disjoint supports are the maximum (1 bit for Jensen-Shannon, 1 for the others), up to
        # the 1e-12 probability floor (its square root, 1e-6, enters the Hellinger distance).
        assert distance(first, second, kind) == pytest.approx(1.0, abs=1e-5)
    # Hand-checked total variation and Hellinger values.
    half = np.zeros(N)
    half[:2] = 0.5
    assert distance(first, half, "tv") == pytest.approx(0.5)
    assert distance(first, half, "hellinger") == pytest.approx(np.sqrt(1.0 - np.sqrt(0.5)), abs=1e-5)
    with pytest.raises(ValueError):
        prior_share_variant(a, a, b, "cosine")


# ---------------------------------------------------------------- per-selection signals


def test_signals_disagreement_and_reversal_margin():
    neural = _peaked(0, 0.5, 1, 0.3)
    prior = _peaked(1, 0.9)
    fused = fuse(neural, prior)
    assert fused.argmax() == 1
    signals = selection_signals(neural, prior, fused)
    assert set(signals) == set(SIGNAL_NAMES)
    assert signals["disagreement"] == 1 and isinstance(signals["disagreement"], int)
    assert signals["neural_top_p"] == pytest.approx(0.5)
    assert signals["neural_support"] == pytest.approx(0.3)
    assert signals["reversal_margin"] == pytest.approx(0.2)
    assert signals["neural_margin"] == pytest.approx(0.2)
    assert signals["prior_top_p"] == pytest.approx(0.9)
    assert signals["fused_top_p"] == pytest.approx(fused.max())
    # No reversal: margin is 0 and support is the neural top probability.
    agreeing = selection_signals(neural, UNIFORM, fuse(neural, UNIFORM))
    assert agreeing["disagreement"] == 0
    assert agreeing["reversal_margin"] == 0.0
    assert agreeing["neural_support"] == pytest.approx(0.5)
    assert agreeing["prior_entropy_bits"] == pytest.approx(np.log2(N))
    assert agreeing["prior_share"] == pytest.approx(0.0, abs=1e-9)


def test_fuse_rows_matches_fuse_at_every_beta():
    neural, prior, _ = _random_triples(40, seed=6)
    for beta in (0.25, 0.5, 1.0, 2.0, 4.0):
        expected = np.stack([fuse(n, p, beta=beta) for n, p in zip(neural, prior)])
        np.testing.assert_allclose(measures.fuse_rows(neural, prior, beta), expected, rtol=0, atol=1e-15)


def test_signal_table_matches_scalar_signals():
    neural, prior, fused = _random_triples(80, seed=5)
    table = signal_table(neural, prior, fused)
    assert list(table.columns) == list(SIGNAL_NAMES)
    for row, (n, p, f) in enumerate(zip(neural, prior, fused)):
        scalar = selection_signals(n, p, f)
        for name in SIGNAL_NAMES:
            assert table[name].iloc[row] == pytest.approx(scalar[name], rel=1e-10, abs=1e-12), name
    assert table["disagreement"].dtype.kind == "i"


# ---------------------------------------------------------------- cross-validated discrimination


def _synthetic(n_participants: int = 40, per: int = 60, seed: int = 0):
    rng = np.random.default_rng(seed)
    groups = np.repeat([f"p{i:02d}" for i in range(n_participants)], per)
    offset = np.repeat(rng.normal(0, 0.5, n_participants), per)
    x1 = rng.normal(size=len(groups))
    x2 = 0.6 * x1 + rng.normal(scale=0.8, size=len(groups))
    x3 = rng.normal(size=len(groups))
    logit = -1.0 + 1.2 * x1 - 0.7 * x2 + offset
    outcome = (rng.random(len(groups)) < 1 / (1 + np.exp(-logit))).astype(int)
    features = pd.DataFrame({"x1": x1, "x2": x2, "x3": x3})
    return features, outcome, groups


def test_grouped_cv_auroc_folds_participant_disjoint(monkeypatch):
    features, outcome, groups = _synthetic()
    seen = []
    original = measures.StratifiedGroupKFold

    class Spy(original):
        def split(self, X, y=None, groups=None):
            for train, test in super().split(X, y, groups):
                seen.append((np.asarray(train), np.asarray(test)))
                yield train, test

    monkeypatch.setattr(measures, "StratifiedGroupKFold", Spy)
    value = grouped_cv_auroc(features, outcome, groups, n_folds=5, seed=0)
    assert 0.5 < value <= 1.0
    assert len(seen) == 5
    tested = np.concatenate([test for _, test in seen])
    assert np.array_equal(np.sort(tested), np.arange(len(outcome)))
    for train, test in seen:
        assert not set(groups[train]) & set(groups[test])


def test_grouped_cv_auroc_rejects_missing_features():
    features, outcome, groups = _synthetic(n_participants=10, per=20)
    features.loc[3, "x1"] = np.nan
    with pytest.raises(ValueError):
        grouped_cv_auroc(features, outcome, groups)


def test_duplicate_feature_adds_nothing():
    features, outcome, groups = _synthetic(seed=7)
    base = grouped_cv_auroc(features, outcome, groups, n_folds=5, seed=0)
    duplicated = features.assign(x1_copy=features["x1"])
    extended = grouped_cv_auroc(duplicated, outcome, groups, n_folds=5, seed=0)
    assert abs(extended - base) <= 0.002


# ---------------------------------------------------------------- bootstrap


def test_replicate_draws_match_cluster_bootstrap():
    frame = pd.DataFrame({CLUSTER: list("aabccdddee"), "v": np.arange(10, dtype=float)})
    recorded = []

    def statistic(data):
        recorded.append(tuple(data[CLUSTER].str.split("#").str[0].drop_duplicates(keep="first")))
        return float(data["v"].mean())

    cluster_bootstrap(frame, statistic, n_replicates=6, seed=11)
    clusters, draws = replicate_draws(frame[CLUSTER].to_numpy(), n_replicates=6, seed=11)
    assert list(clusters) == list(frame[CLUSTER].unique())
    for replicate in range(6):
        names = [clusters[i] for i in draws[replicate]]
        assert tuple(dict.fromkeys(names)) == recorded[replicate]


def test_bootstrap_cv_auroc_does_not_depend_on_worker_count():
    features, outcome, groups = _synthetic(n_participants=12, per=30, seed=3)
    frame = features.assign(outcome=outcome, **{CLUSTER: groups})
    kwargs = dict(base_features=["x1", "x2"], added_feature="x3", outcomes=["outcome"],
                  single_signals={"x1": 1, "x3": -1}, n_replicates=6, seed=5)
    serial = bootstrap_cv_auroc(frame, workers=1, **kwargs)
    parallel = bootstrap_cv_auroc(frame, workers=2, **kwargs)
    for key in serial["outcome"]:
        np.testing.assert_array_equal(serial["outcome"][key], parallel["outcome"][key])
    assert serial["outcome"]["delta"].shape == (6,)
    np.testing.assert_allclose(
        serial["outcome"]["delta"], serial["outcome"]["auroc_extended"] - serial["outcome"]["auroc_base"])


# ---------------------------------------------------------------- concentration and overlap


def test_concentration_gini_and_jaccard():
    equal = np.ones(100)
    assert concentration(equal, 0.10) == pytest.approx(0.10)
    assert gini(equal) == pytest.approx(0.0, abs=1e-12)
    single = np.zeros(100)
    single[7] = 3.0
    assert concentration(single, 0.10) == pytest.approx(1.0)
    assert gini(single) == pytest.approx(0.99)
    a = np.arange(100, dtype=float)
    assert top_fraction_jaccard(a, a, 0.10) == pytest.approx(1.0)
    assert top_fraction_jaccard(a, -a, 0.10) == pytest.approx(0.0)
    with_nan = a.copy()
    with_nan[99] = np.nan
    # Rows missing in either vector are left out of both top sets.
    assert top_fraction_jaccard(with_nan, a, 0.10) == pytest.approx(1.0)


# ---------------------------------------------------------------- split flashes


def test_split_sequence_posteriors_use_only_their_half():
    rng = np.random.default_rng(9)
    n_flashes = 72
    membership = np.zeros((n_flashes, N), dtype=int)
    for flash in range(n_flashes):
        membership[flash, rng.choice(N, size=6, replace=False)] = 1
    scores = rng.normal(size=n_flashes)
    sequence = np.repeat(np.arange(4), 18)
    usable = rng.random(n_flashes) > 0.1
    masks = pack_membership(membership)
    odd, even, n_odd, n_even = split_sequence_posteriors(scores, masks, sequence, usable)
    expected_odd = posterior_path(scores, membership, usable & (sequence % 2 == 1))[-1]
    expected_even = posterior_path(scores, membership, usable & (sequence % 2 == 0))[-1]
    np.testing.assert_allclose(odd, expected_odd, rtol=0, atol=1e-15)
    np.testing.assert_allclose(even, expected_even, rtol=0, atol=1e-15)
    assert n_odd == int((usable & (sequence % 2 == 1)).sum())
    assert n_even == int((usable & (sequence % 2 == 0)).sum())
    # A half with no usable flash returns None instead of a uniform posterior.
    odd, even, n_odd, _ = split_sequence_posteriors(scores[:18], masks[:18], sequence[:18], usable[:18])
    assert odd is None and n_odd == 0 and even is not None


# ---------------------------------------------------------------- fix round: folds, warnings, checks


def test_relabelled_duplicates_of_a_participant_share_one_fold(monkeypatch):
    features, outcome, groups = _synthetic(n_participants=12, per=30, seed=3)
    frame = features.assign(outcome=outcome, **{CLUSTER: groups})
    clusters, draws = replicate_draws(frame[CLUSTER].to_numpy(), n_replicates=8, seed=5)
    assert any(len(set(row)) < len(row) for row in draws), "no replicate drew a participant twice"
    # Direct: both copies of a participant drawn twice carry the same group label.
    codes = frame[CLUSTER].map({name: i for i, name in enumerate(clusters)}).to_numpy()
    blocks = [np.flatnonzero(codes == i) for i in range(len(clusters))]
    for drawn in draws:
        rows, labels = measures.replicate_rows_and_groups(blocks, drawn, codes)
        assert len(np.unique(labels)) == len(set(drawn))
        folds = measures.grouped_folds(outcome[rows], labels, 5, 0)
        fold_of = np.empty(len(rows), dtype=int)
        for index, (_, test) in enumerate(folds):
            fold_of[test] = index
        for participant in set(drawn):
            assert len(np.unique(fold_of[labels == participant])) == 1
    # Through the bootstrap: every split it makes sees one label per drawn participant.
    seen = []
    original = measures.StratifiedGroupKFold

    class Spy(original):
        def split(self, X, y=None, groups=None):
            seen.append(np.asarray(groups))
            yield from super().split(X, y, groups)

    monkeypatch.setattr(measures, "StratifiedGroupKFold", Spy)
    bootstrap_cv_auroc(frame, base_features=["x1", "x2"], added_feature="x3", outcomes=["outcome"],
                       single_signals={"x1": 1}, n_replicates=8, seed=5, workers=1)
    assert len(seen) == 8
    for labels, drawn in zip(seen, draws):
        assert len(np.unique(labels)) == len(set(drawn))


def test_only_matmul_warnings_are_silenced_and_fits_are_counted(monkeypatch):
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression

    features, outcome, groups = _synthetic(n_participants=10, per=30, seed=4)
    original_fit = LogisticRegression.fit

    def noisy_fit(self, X, y, *args, **kwargs):
        import warnings as w
        w.warn("divide by zero encountered in matmul", RuntimeWarning)
        w.warn("some other numerical problem", RuntimeWarning)
        return original_fit(self, X, y, *args, **kwargs)

    monkeypatch.setattr(LogisticRegression, "fit", noisy_fit)
    diagnostics = measures.new_fit_diagnostics()
    with pytest.warns(RuntimeWarning) as caught:
        measures.grouped_cv_predictions(features, outcome, groups, diagnostics=diagnostics,
                                        check_without_blas=True)
    messages = [str(record.message) for record in caught]
    assert not any("encountered in matmul" in message for message in messages)
    assert sum("some other numerical problem" in message for message in messages) == 5
    assert diagnostics["n_fits"] == 5 and diagnostics["n_fits_checked_without_blas"] == 5
    assert 0 < diagnostics["max_n_iter"] < measures.MAX_ITER
    assert diagnostics["n_convergence_warnings"] == 0
    assert diagnostics["max_abs_difference_vs_blas_free"] < 1e-12
    # A fit stopped early is counted as a convergence warning and still reported.
    monkeypatch.setattr(LogisticRegression, "fit", original_fit)
    monkeypatch.setattr(measures, "MAX_ITER", 1)
    stopped = measures.new_fit_diagnostics()
    with pytest.warns(ConvergenceWarning):
        measures.grouped_cv_predictions(features, outcome, groups, diagnostics=stopped)
    assert stopped["n_convergence_warnings"] == 5 and stopped["max_n_iter"] == 1


def test_bootstrap_merges_fit_diagnostics_across_workers():
    features, outcome, groups = _synthetic(n_participants=12, per=30, seed=3)
    frame = features.assign(outcome=outcome, **{CLUSTER: groups})
    kwargs = dict(base_features=["x1", "x2"], added_feature="x3", outcomes=["outcome"],
                  single_signals={"x1": 1}, n_replicates=6, seed=5, check_every=3)
    serial, parallel = measures.new_fit_diagnostics(), measures.new_fit_diagnostics()
    bootstrap_cv_auroc(frame, workers=1, diagnostics=serial, **kwargs)
    bootstrap_cv_auroc(frame, workers=2, diagnostics=parallel, **kwargs)
    assert serial == parallel
    assert serial["n_fits"] == 6 * 2 * 5
    assert serial["n_fits_checked_without_blas"] == 2 * 2 * 5  # replicates 0 and 3


def _stored_check_inputs():
    import measure_comparison as mc

    rng = np.random.default_rng(12)
    n_rows = 40
    raw_neural = rng.dirichlet(np.full(N, 0.3), size=n_rows)
    raw_prior = rng.dirichlet(np.full(N, 0.5), size=n_rows)
    targets = rng.integers(0, N, size=n_rows)
    reference = pd.DataFrame({CLUSTER: np.repeat(list("abcd"), 10), mc.ADDED: rng.random(n_rows),
                              "target_index": targets})
    system_rows = [{"decoder": "logistic", "prior_model": mc.PRIMARY_PRIOR, "beta": float(beta),
                    "mean_prior_share": 0.1 * (i + 1), "phantom_rate": 0.01 * i, "capture_rate": 0.02 * i}
                   for i, beta in enumerate(mc.BETA_GRID)]
    fused = measures.fuse_rows(raw_neural, raw_prior, 1.0)
    stats = {
        "sensitivity": {
            "fusion_exponent_calibrated": {
                str(row["beta"]): {"ncf": 1.0 - row["mean_prior_share"], "phantom_agreement": row["phantom_rate"],
                                   "prior_capture": row["capture_rate"]} for row in system_rows},
            "attribution_method_comparison": {
                "ncf_mean": float(np.nanmean(1.0 - prior_share_variants(fused, raw_neural, raw_prior, "kl"))),
                "log_odds_contribution_mean": float(np.nanmean(prior_share_variants(
                    fused, raw_neural, raw_prior, "logodds", target_index=targets))),
                "shapley_share_mean": float(np.nanmean(prior_share_variants(
                    fused, raw_neural, raw_prior, "shapley", target_index=targets))),
            },
        },
        "calibrated_primary_analysis": {"ncf": {"estimate": 1.0 - float(
            reference.groupby(CLUSTER)[mc.ADDED].mean().mean())}},
    }
    return mc, reference, {"raw_neural": raw_neural, "raw_prior": raw_prior}, system_rows, stats


def test_stored_digest_checks_raise_beyond_tolerance(tmp_path, monkeypatch):
    import json

    mc, reference, arrays, system_rows, stats = _stored_check_inputs()
    path = tmp_path / "stats_digest.json"
    path.write_text(json.dumps(stats))
    monkeypatch.setattr(mc, "STATS_DIGEST", path)
    checks = mc.stored_digest_checks(reference, arrays, system_rows)
    assert checks["logistic_reference_prior_beta_grid_max_abs_difference_vs_stats_digest"] <= 1e-12
    for mutate in (
        lambda s: s["sensitivity"]["fusion_exponent_calibrated"]["2.0"].update(prior_capture=0.04 + 1e-9),
        lambda s: s["sensitivity"]["attribution_method_comparison"].update(shapley_share_mean=0.5),
        lambda s: s["calibrated_primary_analysis"]["ncf"].update(estimate=0.1),
    ):
        broken = json.loads(json.dumps(stats))
        mutate(broken)
        path.write_text(json.dumps(broken))
        with pytest.raises(RuntimeError):
            mc.stored_digest_checks(reference, arrays, system_rows)


def test_system_rows_match_raises_on_any_difference(tmp_path):
    import json

    import measure_comparison as mc

    rows = [{"decoder": "logistic", "prior_model": "p", "beta": 1.0, "mean_prior_share": 0.0856442512900102}]
    path = tmp_path / "earlier.json"
    path.write_text(json.dumps({"code_sha": "abc", "system_copy_spelling": rows}))
    assert mc.system_rows_match([dict(rows[0])], path)["identical"] is True
    changed = [dict(rows[0], mean_prior_share=0.0856442512900103)]
    with pytest.raises(RuntimeError):
        mc.system_rows_match(changed, path)
