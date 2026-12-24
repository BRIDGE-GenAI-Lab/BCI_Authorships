"""Tests for the counterfactual test of NCF on unchanged decisions (wrong-context prior swaps)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from authorship.attribution import fuse  # noqa: E402
from authorship.calibration import apply_temperature  # noqa: E402
from authorship.measures import signal_table  # noqa: E402
import ncf_counterfactual as nc  # noqa: E402
from run_stats import CLUSTER, cluster_bootstrap  # noqa: E402

N = 36


def _dirichlet(rows: int, alpha: float, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).dirichlet(np.full(N, alpha), size=rows)


def _peaked(index: int, top: float) -> np.ndarray:
    row = np.full(N, (1.0 - top) / (N - 1))
    row[index] = top
    return row


# ---------------------------------------------------------------- counterfactual flips


def test_counterfactual_flips_match_scalar_fusion():
    neural = _dirichlet(30, 0.3, 1)
    priors = _dirichlet(12, 0.4, 2)
    t_lm = np.random.default_rng(3).choice([0.8, 2.3, 2.4], size=30)
    true_prior = np.stack([apply_temperature(priors[i % 12], t) for i, t in enumerate(t_lm)])
    emitted = np.array([fuse(n, p).argmax() for n, p in zip(neural, true_prior)])
    context = np.random.default_rng(4).integers(0, 12, size=(30, 7))
    flips = nc.counterfactual_flips(neural, emitted, t_lm, priors, context)
    assert flips.shape == (30, 7) and flips.dtype == bool
    for row in range(30):
        for draw in range(7):
            swapped = apply_temperature(priors[context[row, draw]], t_lm[row])
            assert flips[row, draw] == (int(fuse(neural[row], swapped).argmax()) != int(emitted[row]))


def test_flip_share_is_the_fraction_of_draws_that_change_the_emission():
    neural = np.stack([_peaked(0, 0.30), _peaked(0, 0.95)])
    emitted = np.array([0, 0])
    priors = np.stack([_peaked(0, 0.5), _peaked(7, 0.9), _peaked(7, 0.99)])
    context = np.array([[0, 1, 2, 0], [0, 1, 2, 0]])
    flips = nc.counterfactual_flips(neural, emitted, np.ones(2), priors, context)
    np.testing.assert_array_equal(flips, [[False, True, True, False], [False, False, True, False]])
    np.testing.assert_allclose(nc.flip_share(flips), [0.5, 0.25])


# ---------------------------------------------------------------- permutation draws


def _draws_long(prefixes: dict[int, list[str]]) -> pd.DataFrame:
    rows = []
    for row_id, values in prefixes.items():
        for draw, prefix in enumerate(values):
            rows.append({"selection_row_id": row_id, "permutation_index": draw,
                         "permuted_context_prefix": prefix})
    return pd.DataFrame(rows).sample(frac=1.0, random_state=0)


def test_draw_matrix_orders_rows_and_draws():
    draws = _draws_long({4: ["A", "B", "C"], 9: ["D", "E", "F"]})
    matrix = nc.draw_context_matrix(draws, row_ids=np.array([9, 4]), true_prefixes=np.array(["X", "Y"]))
    assert matrix.tolist() == [["D", "E", "F"], ["A", "B", "C"]]
    with pytest.raises(ValueError):
        nc.draw_context_matrix(draws, row_ids=np.array([9, 5]), true_prefixes=np.array(["X", "Y"]))


def test_permuted_context_equal_to_true_context_is_rejected():
    draws = _draws_long({4: ["A", "B", "C"], 9: ["D", "E", "F"]})
    with pytest.raises(AssertionError):
        nc.draw_context_matrix(draws, row_ids=np.array([4, 9]), true_prefixes=np.array(["X", "E"]))


# ---------------------------------------------------------------- the analysed set


def test_non_reversal_set_has_zero_disagreement_and_breaks_ties_low():
    tied = np.full(N, 0.4 / (N - 2))
    tied[[2, 5]] = 0.3
    toward_five = np.full(N, 0.5 / (N - 1))
    toward_five[5] = 0.5
    toward_two = np.full(N, 0.5 / (N - 1))
    toward_two[2] = 0.5
    neural = np.stack([tied, tied])
    prior = np.stack([toward_five, toward_two])
    fused = np.stack([fuse(n, p) for n, p in zip(neural, prior)])
    signals = signal_table(neural, prior, fused)
    # The tie in the neural posterior goes to index 2, so a prior favouring 5 is a reversal.
    assert signals["disagreement"].tolist() == [1, 0]
    keep = nc.non_reversal_mask(signals)
    assert keep.tolist() == [False, True]


def test_oriented_predictors_read_higher_as_more_dependent():
    signals = pd.DataFrame({"prior_share": [0.1, 0.4], "neural_top_p": [0.9, 0.5],
                            "neural_entropy_bits": [0.5, 2.0], "neural_margin": [0.8, 0.1]})
    oriented = nc.oriented_predictors(signals)
    assert list(oriented) == list(nc.PREDICTOR_SIGN)
    np.testing.assert_allclose(oriented["neural_top_p"], [-0.9, -0.5])
    np.testing.assert_allclose(oriented["neural_margin"], [-0.8, -0.1])
    np.testing.assert_allclose(oriented["prior_share"], [0.1, 0.4])
    assert all((oriented[name].diff().iloc[1] > 0) for name in oriented)


# ---------------------------------------------------------------- statistics and bootstrap


def _synthetic_frame(n_participants: int = 15, per: int = 20, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    latent = rng.normal(size=n_participants * per)
    share = np.clip(0.3 + 0.2 * latent + rng.normal(scale=0.15, size=len(latent)), 0, 1)
    flips = np.round(np.clip(0.2 + 0.25 * latent + rng.normal(scale=0.2, size=len(latent)), 0, 1) * 20) / 20
    return pd.DataFrame({
        CLUSTER: np.repeat([f"p{i}" for i in range(n_participants)], per),
        "prior_share": share,
        "neural_top_p": 1 - share + rng.normal(scale=0.1, size=len(share)),
        "neural_entropy_bits": share * 3 + rng.normal(scale=0.5, size=len(share)),
        "neural_margin": 0.8 - share + rng.normal(scale=0.2, size=len(share)),
        "flip_share": flips,
    })


def test_dependence_statistics_and_paired_differences():
    frame = _synthetic_frame()
    oriented = nc.oriented_predictors(frame)
    stats = nc.dependence_statistics(oriented, frame["flip_share"].to_numpy())
    for name, sign in nc.PREDICTOR_SIGN.items():
        assert stats[f"rho:{name}"] == pytest.approx(
            spearmanr(sign * frame[name], frame["flip_share"]).correlation, rel=1e-12)
        assert stats[f"auroc_any_flip:{name}"] == pytest.approx(
            roc_auc_score(frame["flip_share"] > 0, sign * frame[name]), rel=1e-12)
        assert stats[f"auroc_flip_share_at_least_half:{name}"] == pytest.approx(
            roc_auc_score(frame["flip_share"] >= 0.5, sign * frame[name]), rel=1e-12)
    for name in nc.PREDICTOR_SIGN:
        if name == "prior_share":
            continue
        for kind in ("rho", "auroc_any_flip", "auroc_flip_share_at_least_half"):
            assert stats[f"{kind}:prior_share_minus_{name}"] == pytest.approx(
                stats[f"{kind}:prior_share"] - stats[f"{kind}:{name}"], rel=1e-12, abs=1e-15)


def test_flip_share_of_exactly_half_counts_as_at_least_half():
    oriented = pd.DataFrame({name: [0.1, 0.2, 0.3, 0.4] for name in nc.PREDICTOR_SIGN})
    stats = nc.dependence_statistics(oriented, np.array([0.0, 0.25, 0.5, 0.75]))
    assert stats["auroc_flip_share_at_least_half:prior_share"] == 1.0
    assert stats["auroc_any_flip:prior_share"] == 1.0


def test_bootstrap_uses_cluster_bootstrap_draws():
    frame = _synthetic_frame(seed=2)
    oriented = nc.oriented_predictors(frame)
    draws = nc.bootstrap_dependence(oriented, frame["flip_share"].to_numpy(), frame[CLUSTER].to_numpy(),
                                    n_replicates=50, seed=17)

    def rho(data):
        return float(spearmanr(data["prior_share"], data["flip_share"]).correlation)

    reference = cluster_bootstrap(frame[[CLUSTER, "prior_share", "flip_share"]], rho, n_replicates=50, seed=17)
    np.testing.assert_allclose(draws["rho:prior_share"], reference["_draws"], rtol=0, atol=1e-12)
    summary = nc.interval(draws["rho:prior_share"], reference["estimate"])
    assert summary["ci_low"] == pytest.approx(reference["ci_low"], abs=1e-12)
    assert summary["ci_high"] == pytest.approx(reference["ci_high"], abs=1e-12)
