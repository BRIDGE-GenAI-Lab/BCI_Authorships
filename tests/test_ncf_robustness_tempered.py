"""Tests for the tempered robustness rows (Table S41): the prior share of every variant read against the neural
term as it enters the fusion, q = n^beta / sum(n^beta), beside the published untempered rows."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import measure_comparison  # noqa: E402
import ncf_robustness_tempered as nrt  # noqa: E402
from authorship.measures import TARGET_KINDS, VARIANT_KINDS, fuse_rows, prior_share_variants  # noqa: E402
from authorship.source_shares import source_shares, tempered_reference  # noqa: E402
from run_stats import BETA_GRID, CLUSTER, INTERMEDIATE  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]
MEASURE_DIGEST = PROJECT / "results" / "digests" / "measure_comparison_digest.json"
STORED_DIGEST = PROJECT / "results" / "digests" / "ncf_robustness_tempered_digest.json"


def _synthetic(n_participants: int = 10, per: int = 30, seed: int = 0) -> tuple[pd.DataFrame, dict]:
    """Calibrated and raw rows of 36 symbols with peaked neural posteriors, and the frame columns robustness reads."""
    rng = np.random.default_rng(seed)
    n = n_participants * per
    targets = rng.integers(0, 36, size=n)

    def rows(concentration, peak):
        draws = rng.dirichlet(np.full(36, concentration), size=n)
        draws[np.arange(n), targets] += peak * rng.random(n)
        return draws / draws.sum(axis=1, keepdims=True)

    arrays = {"raw_neural": rows(0.3, 2.0), "raw_prior": rows(0.5, 0.5),
              "calibrated_neural": rows(0.4, 1.5), "calibrated_prior": rows(0.6, 0.4)}
    fused = fuse_rows(arrays["calibrated_neural"], arrays["calibrated_prior"], 1.0)
    share = prior_share_variants(fused, arrays["calibrated_neural"], arrays["calibrated_prior"], "kl")
    frame = pd.DataFrame({CLUSTER: np.repeat([f"p{i:02d}" for i in range(n_participants)], per),
                          "target_index": targets, "prior_share": share})
    return frame, arrays


def _rows_by_key(block):
    return {(row["kind"], row["basis"], row["beta"]): row for row in block["variants"]}


def test_untempered_rows_are_the_published_robustness_block():
    frame, arrays = _synthetic()
    assert nrt.robustness_rows(frame, arrays, tempered=False) == measure_comparison.robustness(frame, arrays)


def test_tempered_rows_equal_the_published_rows_at_beta_1_and_differ_elsewhere():
    frame, arrays = _synthetic()
    published = _rows_by_key(measure_comparison.robustness(frame, arrays))
    tempered = _rows_by_key(nrt.robustness_rows(frame, arrays, tempered=True))
    assert set(tempered) == set(published) and len(tempered) == 8 * 2 * len(BETA_GRID)
    for key, row in tempered.items():
        if key[2] == 1.0:
            assert row == published[key], key
    assert any(tempered[key]["spearman_vs_reference"] != published[key]["spearman_vs_reference"]
               for key in tempered if key[2] != 1.0 and key[0] == "kl")


def test_tempered_kl_is_the_formal_definition():
    frame, arrays = _synthetic()
    neural, prior = arrays["calibrated_neural"], arrays["calibrated_prior"]
    for beta in BETA_GRID:
        fused = fuse_rows(neural, prior, beta)
        values = nrt.variant_values(fused, neural, prior, "kl", None, beta, tempered=True)
        assert np.array_equal(values, source_shares(neural, prior, beta)["prior_share"], equal_nan=True)


@pytest.mark.parametrize("kind", [kind for kind in VARIANT_KINDS if kind != "kl"])
def test_tempered_variants_read_the_tempered_reference(kind):
    frame, arrays = _synthetic()
    neural, prior = arrays["raw_neural"], arrays["raw_prior"]
    targets = frame["target_index"].to_numpy()
    for beta in (0.25, 2.0):
        fused = fuse_rows(neural, prior, beta)
        symbol = targets if kind in TARGET_KINDS else None
        expected = prior_share_variants(fused, tempered_reference(neural, beta), prior, kind, target_index=symbol)
        untempered = prior_share_variants(fused, neural, prior, kind, target_index=symbol)
        values = nrt.variant_values(fused, neural, prior, kind, symbol, beta, tempered=True)
        assert np.array_equal(values, expected, equal_nan=True)
        assert not np.array_equal(values, untempered, equal_nan=True)
        assert np.array_equal(nrt.variant_values(fused, neural, prior, kind, symbol, beta, tempered=False), untempered,
                              equal_nan=True)


def test_rows_equal_refuses_any_difference():
    frame, arrays = _synthetic()
    rows = nrt.robustness_rows(frame, arrays, tempered=False)["variants"]
    assert nrt.rows_equal(rows, json.loads(json.dumps(rows)))["equal"]
    changed = json.loads(json.dumps(rows))
    changed[5]["spearman_vs_reference"] += 1e-15
    result = nrt.rows_equal(rows, changed)
    assert not result["equal"] and result["n_differing"] == 1
    assert not nrt.rows_equal(rows, changed[:-1])["equal"]


REAL_DATA = pytest.mark.skipif(
    not (INTERMEDIATE / "selections_swlda8.parquet").exists() or not MEASURE_DIGEST.exists(),
    reason="real selections or the measure-comparison digest are not available",
)


@REAL_DATA
def test_untempered_rows_reproduce_the_stored_digest_on_real_data():
    import pandas as pd

    priors = pd.read_parquet(INTERMEDIATE / "priors.parquet")
    stored = json.loads(MEASURE_DIGEST.read_text())
    frame, arrays = measure_comparison.reference_frame(measure_comparison._load_selections("logistic"), priors)
    rows = nrt.robustness_rows(frame, arrays, tempered=False)
    assert nrt.rows_equal(rows["variants"], stored["robustness"]["variants"])["equal"]


@pytest.mark.skipif(not STORED_DIGEST.exists(), reason="digest not yet written")
def test_stored_digest_holds_tempered_rows_equal_to_the_published_rows_at_beta_1():
    digest = json.loads(STORED_DIGEST.read_text())
    measure = json.loads(MEASURE_DIGEST.read_text())
    published = {"logistic": measure["robustness"], digest["headline_decoder"]: measure["headline_block"]["robustness"]}
    assert set(digest["robustness_tempered"]) == {"logistic", "swlda8"}
    for decoder, block in digest["robustness_tempered"].items():
        checks = digest["checks"][decoder]
        assert checks["untempered_rows_reproduce_stored"] and checks["tempered_equals_untempered_at_beta_1"]
        assert checks["tempered_kl_bit_identical_to_source_shares"]
        stored = _rows_by_key(published[decoder])
        tempered = _rows_by_key(block)
        assert len(tempered) == 80
        for key, row in tempered.items():
            if key[2] == 1.0:
                assert row == stored[key], (decoder, key)
    assert digest["code_sha"] and digest["inputs_sha256"] and digest["environment"]["numpy"]
