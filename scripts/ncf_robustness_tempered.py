"""Robustness of the per-selection ranking to divergence, calibration and fusion exponent, with the tempered definition.

measure_comparison_digest's ``robustness`` block (Table S41) reads every prior-share variant at a fusion exponent
beta != 1 against the neural posterior n itself. The formal definition (authorship.source_shares, Note S1.28) reads
the neural source as it enters the fusion, the tempered reference q = n^beta / sum(n^beta), and the fused posterior
f = n^beta p / sum(n^beta p) is proportional to q p at every exponent. This script recomputes the same rows with q in
place of n: the Kullback-Leibler share is source_shares(n, p, beta)["prior_share"], and the Jensen-Shannon,
Hellinger, total-variation, log-odds and Shapley shares are measures.prior_share_variants(f, q, p, ...), the beta-1
formulas applied to (f, q, p). Every row has the untempered row's fields: Spearman correlation and top-decile Jaccard
overlap against the reference (Kullback-Leibler, calibrated, beta 1, which tempering leaves unchanged), concentration
and the rest. At beta = 1, q = n and every row equals the untempered one.

Checks (the run stops unless each holds): the untempered rows recomputed here equal the stored robustness block of
measure_comparison_digest.json exactly, field by field, which also shows that the calibrated frames are reproduced;
the tempered rows at beta 1 equal the stored rows exactly; the tempered Kullback-Leibler share equals source_shares
bit for bit at every exponent.

Basis: the reference prior (Qwen/Qwen2.5-32B), raw and held-out calibrated posteriors (measure_comparison's
reference_frame, participant-grouped 5 folds, seed 0), for the logistic decoder and the headline decoder (swlda8).
measure_comparison_digest.json is not rewritten.

Usage: OMP_NUM_THREADS=1 python scripts/ncf_robustness_tempered.py
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))

from authorship.measures import (  # noqa: E402
    TARGET_KINDS,
    VARIANT_KINDS,
    concentration,
    fuse_rows,
    gini,
    prior_share_variants,
    top_fraction_jaccard,
)
from authorship.source_shares import source_shares, tempered_reference  # noqa: E402
from decoder_validity import _clean, code_sha  # noqa: E402
from authorship.provenance import sha256_file  # noqa: E402
from measure_comparison import (  # noqa: E402
    ADDED,
    TOP_FRACTION,
    VALIDITY_DIGEST,
    _load_selections,
    _smallest_fraction_holding_half,
    reference_frame,
)
from run_stats import BETA_GRID, CLUSTER, INTERMEDIATE, OUTPUT, PRIMARY_PRIOR, participant_mean  # noqa: E402

DIGEST = OUTPUT / "ncf_robustness_tempered_digest.json"
MEASURE_DIGEST = PROJECT / "results" / "digests" / "measure_comparison_digest.json"
DECODERS = ("logistic", "swlda8")
HEADLINE = "swlda8"
CODE_FILES = ("scripts/ncf_robustness_tempered.py", "scripts/measure_comparison.py", "authorship/source_shares.py",
              "authorship/measures.py")
THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")

DEFINITIONS = {
    "tempered_reference": "q = n^beta / sum(n^beta), the neural term as it enters the fusion; q = n at beta 1",
    "fused": "f = n^beta p / sum(n^beta p), proportional to q p; the same fused posterior as the untempered rows",
    "tempered_variants": "the untempered variant formulas with q in place of n: Kullback-Leibler from "
                         "source_shares(n, p, beta); Jensen-Shannon, Hellinger, total variation, log-odds and Shapley "
                         "from measures.prior_share_variants(f, q, p); log-odds and Shapley at the intended symbol and "
                         "at the emitted symbol (fused argmax), as in the untempered rows",
    "reference": "kl, calibrated, beta 1 (prior_share = 1 - NCF), the same reference as the untempered rows; tempering "
                 "does not change it",
    "row_fields": "as measure_comparison_digest robustness rows: Spearman and top-decile Jaccard against the "
                  "reference, concentration of summed prior share in the top 10% of selections and Gini on values "
                  "clipped to [0, 1] (n_below_0 and n_above_1 count the clipped values), participant-weighted mean",
    "untempered_rows": "measure_comparison_digest robustness (logistic) and headline_block.robustness (swlda8) read "
                       "every variant at beta != 1 against n itself (untempered); they are unchanged",
}


def _log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def variant_values(fused: np.ndarray, neural: np.ndarray, prior: np.ndarray, kind: str, symbol, beta: float,
                   tempered: bool) -> np.ndarray:
    """Per-selection prior share of one variant; ``tempered`` reads the neural source as q = n^beta / sum(n^beta)."""
    if not tempered:
        return prior_share_variants(fused, neural, prior, kind, target_index=symbol)
    if kind == "kl":
        return source_shares(neural, prior, beta)["prior_share"]
    return prior_share_variants(fused, tempered_reference(neural, beta), prior, kind, target_index=symbol)


def robustness_rows(frame: pd.DataFrame, arrays: dict, tempered: bool) -> dict:
    """measure_comparison.robustness with the neural source read untempered (n) or tempered (q).

    Untempered, the block equals measure_comparison.robustness exactly (tested); the loop, the row fields and their
    order are the same, so the stored rows are reproduced field by field.
    """
    reference = frame[ADDED].to_numpy(dtype=float)
    targets = frame["target_index"].to_numpy(dtype=int)
    clusters = frame[CLUSTER].to_numpy()
    rows = []
    for basis in ("raw", "calibrated"):
        neural = arrays[f"{basis}_neural"]
        prior = arrays[f"{basis}_prior"]
        for beta in BETA_GRID:
            fused = fuse_rows(neural, prior, beta)
            emitted = fused.argmax(axis=1)
            readings = [(kind, kind, None, "whole distributions") for kind in VARIANT_KINDS
                        if kind not in TARGET_KINDS]
            for kind in TARGET_KINDS:
                readings.append((kind, kind, targets, "intended symbol (as Table S14)"))
                readings.append((f"{kind}_emitted", kind, emitted, "emitted symbol (fused argmax; label-free)"))
            for label, kind, symbol, evaluated_at in readings:
                values = variant_values(fused, neural, prior, kind, symbol, beta, tempered)
                if basis == "calibrated" and beta == 1.0 and kind == "kl":
                    finite = np.isfinite(values)
                    if not np.array_equal(finite, np.isfinite(reference)) or np.abs(
                            values[finite] - reference[finite]).max(initial=0.0) > 1e-12:
                        raise RuntimeError("calibrated KL at beta 1 does not reproduce the reference prior share")
                finite = np.isfinite(values)
                both = finite & np.isfinite(reference)
                bounded = np.clip(values[finite], 0.0, 1.0)
                weighted = pd.DataFrame({CLUSTER: clusters[finite], "value": values[finite]})
                rows.append({
                    "kind": label,
                    "evaluated_at": evaluated_at,
                    "basis": basis,
                    "beta": float(beta),
                    "n_finite": int(finite.sum()),
                    "n_missing": int((~finite).sum()),
                    "n_below_0": int((values[finite] < 0).sum()),
                    "n_above_1": int((values[finite] > 1).sum()),
                    "mean": float(values[finite].mean()),
                    "median": float(np.median(values[finite])),
                    "participant_mean": participant_mean(weighted, "value"),
                    "spearman_vs_reference": float(spearmanr(values[both], reference[both]).correlation),
                    "top_decile_jaccard_vs_reference": top_fraction_jaccard(values, reference, TOP_FRACTION),
                    "concentration_top_10_percent": concentration(bounded, TOP_FRACTION),
                    "gini": gini(bounded),
                    "smallest_fraction_of_selections_holding_half": _smallest_fraction_holding_half(bounded),
                    "min": float(values[finite].min()),
                    "max": float(values[finite].max()),
                })
    others = [row for row in rows if not (row["kind"] == "kl" and row["basis"] == "calibrated" and row["beta"] == 1.0)]
    block = {
        "reference": "kl, calibrated, beta 1 (prior_share = 1 - NCF)",
        "target_symbol_for_logodds_and_shapley": "logodds and shapley at the intended symbol, as in Table S14; "
                                                 "logodds_emitted and shapley_emitted at the emitted symbol "
                                                 "(fused argmax at that basis and beta)",
        "beta_construction": "both sources fixed, fused at each beta (as run_stats fusion_exponent grids)",
        "concentration_and_gini": "computed on values clipped to [0, 1]; n_below_0 and n_above_1 count the clipped values",
        "variants": rows,
        "summary_over_other_variants": {
            "spearman_min": float(min(r["spearman_vs_reference"] for r in others)),
            "spearman_max": float(max(r["spearman_vs_reference"] for r in others)),
            "jaccard_min": float(min(r["top_decile_jaccard_vs_reference"] for r in others)),
            "jaccard_max": float(max(r["top_decile_jaccard_vs_reference"] for r in others)),
            "concentration_min": float(min(r["concentration_top_10_percent"] for r in rows)),
            "concentration_max": float(max(r["concentration_top_10_percent"] for r in rows)),
            "smallest_fraction_holding_half_max": float(
                max(r["smallest_fraction_of_selections_holding_half"] for r in rows)),
        },
    }
    if tempered:
        block["neural_term"] = "tempered reference q = n^beta / sum(n^beta) in place of n (q = n at beta 1)"
    return block


def _canonical(value):
    """The value as the digests store it (cleaned, then through JSON)."""
    return json.loads(json.dumps(_clean(value), allow_nan=False))


def rows_equal(computed: list, stored: list) -> dict:
    """Field-by-field exact comparison of two lists of robustness rows, keyed by (kind, basis, beta)."""
    left = {(r["kind"], r["basis"], float(r["beta"])): r for r in _canonical(computed)}
    right = {(r["kind"], r["basis"], float(r["beta"])): r for r in _canonical(stored)}
    differing = sorted(
        f"{key}:{field}" for key in set(left) & set(right)
        for field in set(left[key]) | set(right[key]) if left[key].get(field) != right[key].get(field)
    )
    keys_equal = set(left) == set(right) and len(left) == len(computed) and len(right) == len(stored)
    return {"equal": bool(keys_equal and not differing), "n_rows_compared": len(set(left) & set(right)),
            "n_differing": len(differing), "differing": differing[:20], "keys_equal": bool(keys_equal)}


def decoder_block(decoder: str, priors: pd.DataFrame, stored_block: dict) -> tuple[dict, dict]:
    started = time.time()
    _log(f"{decoder}: reference frame")
    frame, arrays = reference_frame(_load_selections(decoder), priors)
    untempered = robustness_rows(frame, arrays, tempered=False)
    reproduced = rows_equal(untempered["variants"], stored_block["variants"])
    if not reproduced["equal"] or _canonical(untempered["summary_over_other_variants"]) != stored_block[
            "summary_over_other_variants"]:
        raise RuntimeError(f"{decoder}: the stored robustness rows are not reproduced exactly: {reproduced}")
    tempered = robustness_rows(frame, arrays, tempered=True)
    at_one = rows_equal([r for r in tempered["variants"] if r["beta"] == 1.0],
                        [r for r in untempered["variants"] if r["beta"] == 1.0])
    if not at_one["equal"]:
        raise RuntimeError(f"{decoder}: tempered rows differ from the untempered rows at beta 1: {at_one}")
    kl_identical = {}
    for basis in ("raw", "calibrated"):
        neural, prior = arrays[f"{basis}_neural"], arrays[f"{basis}_prior"]
        for beta in BETA_GRID:
            fused = fuse_rows(neural, prior, beta)
            through_variants = prior_share_variants(fused, tempered_reference(neural, beta), prior, "kl")
            kl_identical[f"{basis}_{beta}"] = bool(np.array_equal(
                through_variants, source_shares(neural, prior, beta)["prior_share"], equal_nan=True))
    if not all(kl_identical.values()):
        raise RuntimeError(f"{decoder}: tempered KL differs from source_shares: {kl_identical}")
    checks = {
        "untempered_rows_reproduce_stored": True,
        "untempered_rows_compared": reproduced["n_rows_compared"],
        "tempered_equals_untempered_at_beta_1": True,
        "tempered_rows_compared_at_beta_1": at_one["n_rows_compared"],
        "tempered_kl_bit_identical_to_source_shares": True,
        "tempered_kl_through_prior_share_variants_bit_identical": kl_identical,
        "n_selections": int(len(frame)),
        "n_participants": int(frame[CLUSTER].nunique()),
    }
    _log(f"{decoder}: done in {time.time() - started:.0f} s")
    return tempered, checks


def main() -> None:
    started = time.time()
    headline = json.loads(VALIDITY_DIGEST.read_text())["headline_decoder"]
    if headline != HEADLINE:
        raise RuntimeError(f"decoder_validity_digest names {headline} as headline, expected {HEADLINE}")
    measure = json.loads(MEASURE_DIGEST.read_text())
    stored = {"logistic": measure["robustness"], HEADLINE: measure["headline_block"]["robustness"]}
    priors = pd.read_parquet(INTERMEDIATE / "priors.parquet")
    blocks, checks = {}, {}
    for decoder in DECODERS:
        blocks[decoder], checks[decoder] = decoder_block(decoder, priors, stored[decoder])

    import scipy

    inputs = ("selections.parquet", f"selections_{HEADLINE}.parquet", "priors.parquet")
    digest = {
        "description": "Table S41 rows with the tempered definition: every prior-share variant read against the neural "
                       "term as it enters the fusion, at each fusion exponent, raw and calibrated, for both decoders",
        "code_sha": code_sha(),
        "code_files_sha256": {name: sha256_file(PROJECT / name) for name in CODE_FILES},
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                        "scipy": scipy.__version__, "machine": platform.machine(),
                        "threads": {name: os.environ.get(name) for name in THREAD_VARIABLES}},
        "inputs_sha256": {name: sha256_file(INTERMEDIATE / name) for name in inputs},
        "stored_digests_sha256": {MEASURE_DIGEST.name: sha256_file(MEASURE_DIGEST),
                                  VALIDITY_DIGEST.name: sha256_file(VALIDITY_DIGEST)},
        "basis": f"reference prior {PRIMARY_PRIOR}; raw posteriors and held-out per-source calibration "
                 "(participant-grouped 5 folds, seed 0); fusion exponents " + ", ".join(str(b) for b in BETA_GRID),
        "decoders": list(DECODERS),
        "headline_decoder": HEADLINE,
        "definitions": DEFINITIONS,
        "robustness_tempered": blocks,
        "checks": checks,
    }
    digest["seconds"] = round(time.time() - started, 1)
    DIGEST.parent.mkdir(parents=True, exist_ok=True)
    DIGEST.write_text(json.dumps(_clean(digest), indent=2, allow_nan=False) + "\n")
    _log(f"wrote {DIGEST} in {digest['seconds']} s")


if __name__ == "__main__":
    main()
