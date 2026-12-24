"""Reconstruction and calibration validity of the reconstructed neural posteriors.

Two blocks, both on the calibrated frame used everywhere else (reference prior Qwen/Qwen2.5-32B, held-out per-source
calibrated equal-weight fusion, participant-grouped 5 folds, seed 0, beta 1):

1. Calibration of each decoder's neural posterior against the target character, raw and after the held-out
   temperature scaling the analyses use, for all selections, the static collection and the dynamic collection.
   Quantities (selection-weighted, as Table S24 is; every selection counted once):
   - negative log probability of the target character (natural log, probability floored at 1e-12);
   - Brier score over all 36 classes, sum over classes of (probability - one-hot outcome)^2 per selection, 0 to 2;
   - mean maximum probability and top-label accuracy;
   - standard top-label expected calibration error: 10 equal-width bins on the posterior's own maximum
     probability, the last bin closed at 1.0, each bin's share of selections times |mean confidence - accuracy|.
   The scaled-minus-raw differences are computed on the same participant-cluster draws as the levels. A scaling
   changes no top choice except through ties created by the probability floor; their number is reported.
   Reliability bins (count, mean confidence, accuracy) are stored for the plot, with bins under 10 selections marked.
   Archived top choices cannot validate the probabilities themselves; they validate top choices only.

2. Exclusions on the same frame (no refit): the Study F online-bigram selections (whose archived decisions already
   used a bigram prior), the Study N dry-electrode selections, and the one session whose SWLDA fit fell back to 16
   channels (StudyN:N_04, SE001, Dry). For each, with the participants and selections retained: participant-weighted
   rescue, capture, wrong-to-wrong, total change, net gain, prior share, agreement with the archive, and neural,
   fused and archived accuracy, with fused-minus-neural and fused-minus-archived differences.

The run stops unless the unscaled and scaled posteriors are valid distributions on every row.

Usage (project root, pinned environment, BLAS threads 1):
    python scripts/reconstruction_validity.py [--replicates 2000] [--output output/reconstruction_validity_digest.json]
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))

from agreement_subsets import subset_frame  # noqa: E402
from authorship.provenance import (  # noqa: E402
    OVERRIDE_FLAG,
    code_provenance,
    environment,
    require_pinned_environment,
    sha256_file,
)
from authorship.validity import bootstrap_statistics  # noqa: E402
from decoder_validity import selections_path  # noqa: E402
from phantom_audit import DECODERS, _json_safe, load_selections  # noqa: E402
from revision_analyses import load_calibrated_primary  # noqa: E402
from run_stats import (  # noqa: E402
    CLUSTER,
    INTERMEDIATE,
    N_BOOTSTRAP,
    OUTPUT,
    PRIMARY_PRIOR,
    SEED,
    cluster_bootstrap,
    participant_mean,
)

DIGEST = OUTPUT / "reconstruction_validity_digest.json"
RESULTS_DIGEST = PROJECT / "results" / "digests" / "reconstruction_validity_digest.json"
PROBABILITY_FLOOR = 1e-12
N_BINS = 10
SPARSE_BIN = 10
COLLECTIONS = ("all", "static", "dynamic")
FALLBACK_SESSION = ("StudyN:N_04", "SE001", "Dry")

DEFINITIONS = {
    "nll": "mean over selections of -ln(max(probability of the target character, 1e-12))",
    "brier": "mean over selections of the sum over the 36 classes of (probability - one-hot outcome)^2, 0 to 2",
    "ece": "standard top-label expected calibration error: 10 equal-width bins on the maximum probability, last bin "
           "closed at 1.0; sum of bin share times |mean confidence - bin accuracy|",
    "mean_max_probability": "mean over selections of the posterior's maximum probability",
    "weighting": "selection-weighted: every selection counted once, as in Table S24",
    "raw": "the decoder's posterior before temperature scaling",
    "scaled": "the posterior after the held-out per-source temperature (participant-grouped 5 folds, seed 0)",
}


def _log(message: str) -> None:
    print(f"[reconstruction_validity] {message}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------- calibration


def ece(confidence: np.ndarray, correct: np.ndarray, n_bins: int = N_BINS) -> float:
    n = len(confidence)
    if n == 0:
        return float("nan")
    index = np.minimum((confidence * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        in_bin = index == b
        count = int(in_bin.sum())
        if count:
            total += (count / n) * abs(float(correct[in_bin].mean()) - float(confidence[in_bin].mean()))
    return float(total)


def posterior_rows(attribution: pd.DataFrame, collection: pd.Series) -> pd.DataFrame:
    """Per selection: the per-row terms of the raw and scaled posteriors (and the data for reliability bins)."""
    raw = np.stack(attribution["p_neural"].map(lambda v: np.asarray(v, dtype=float)).to_numpy())
    scaled = np.stack(attribution["p_neural_calibrated"].map(lambda v: np.asarray(v, dtype=float)).to_numpy())
    target = attribution["target_index"].to_numpy().astype(int)
    n = len(target)
    for name, matrix in (("raw", raw), ("scaled", scaled)):
        if not np.isfinite(matrix).all() or (matrix < 0).any() or not np.allclose(matrix.sum(axis=1), 1.0, atol=1e-6):
            raise ValueError(f"the {name} posterior is not a valid distribution on every row")
    one_hot = np.zeros_like(raw)
    one_hot[np.arange(n), target] = 1.0
    out = pd.DataFrame({CLUSTER: attribution[CLUSTER].to_numpy(), "collection": collection.to_numpy()})
    for name, matrix in (("raw", raw), ("scaled", scaled)):
        out[f"nll_{name}"] = -np.log(np.maximum(matrix[np.arange(n), target], PROBABILITY_FLOOR))
        out[f"brier_{name}"] = ((matrix - one_hot) ** 2).sum(axis=1)
        out[f"conf_{name}"] = matrix.max(axis=1)
        out[f"ok_{name}"] = (matrix.argmax(axis=1) == target).astype(int)
    out["top_changed"] = (raw.argmax(axis=1) != scaled.argmax(axis=1)).astype(int)
    return out


def _calibration_statistic(draw: pd.DataFrame) -> dict[str, float]:
    out = {}
    for name in ("raw", "scaled"):
        out[f"nll_{name}"] = float(draw[f"nll_{name}"].mean())
        out[f"brier_{name}"] = float(draw[f"brier_{name}"].mean())
        out[f"mean_max_probability_{name}"] = float(draw[f"conf_{name}"].mean())
        out[f"accuracy_{name}"] = float(draw[f"ok_{name}"].mean())
        out[f"ece_{name}"] = ece(draw[f"conf_{name}"].to_numpy(), draw[f"ok_{name}"].to_numpy().astype(float))
    for key in ("nll", "brier", "ece"):
        out[f"{key}_scaled_minus_raw"] = out[f"{key}_scaled"] - out[f"{key}_raw"]
    return out


def reliability(rows: pd.DataFrame, name: str) -> list[dict]:
    index = np.minimum((rows[f"conf_{name}"].to_numpy() * N_BINS).astype(int), N_BINS - 1)
    out = []
    for b in range(N_BINS):
        in_bin = index == b
        count = int(in_bin.sum())
        out.append({"bin": b, "lower": b / N_BINS, "upper": (b + 1) / N_BINS, "n": count,
                    "mean_confidence": float(rows[f"conf_{name}"].to_numpy()[in_bin].mean()) if count else None,
                    "accuracy": float(rows[f"ok_{name}"].to_numpy()[in_bin].mean()) if count else None,
                    "sparse": bool(0 < count < SPARSE_BIN)})
    return out


def calibration_block(rows: pd.DataFrame, n_replicates: int, seed: int) -> dict:
    keep = rows[[CLUSTER, *[c for c in rows.columns if c.split("_")[0] in ("nll", "brier", "conf", "ok")]]]
    boot = bootstrap_statistics(keep, _calibration_statistic, cluster_bootstrap=cluster_bootstrap,
                                n_replicates=n_replicates, seed=seed)
    return {"n_selections": int(len(rows)), "n_participants": int(rows[CLUSTER].nunique()),
            "n_top_choice_changed_by_scaling": int(rows["top_changed"].sum()),
            "estimates": {k: {kk: (None if not np.isfinite(vv) else float(vv)) if isinstance(vv, float) else vv
                              for kk, vv in v.items()} for k, v in boot.items()},
            "reliability": {"raw": reliability(rows, "raw"), "scaled": reliability(rows, "scaled")}}


def decoder_calibration(attribution: pd.DataFrame, selections: pd.DataFrame, n_replicates: int, seed: int) -> dict:
    from authorship.validity import collection_stratum
    collection = pd.Series([collection_stratum(s, c) for s, c in zip(selections["study"], selections["condition"])])
    rows = posterior_rows(attribution, collection)
    out = {}
    for name in COLLECTIONS:
        subset = rows if name == "all" else rows[rows["collection"] == name]
        started = time.time()
        out[name] = calibration_block(subset, n_replicates, seed)
        _log(f"calibration {name}: {len(subset)} selections ({time.time() - started:.0f} s)")
    return out


# ---------------------------------------------------------------- exclusions


def _exclusion_statistic(draw: pd.DataFrame) -> dict[str, float]:
    values = {name: participant_mean(draw, name) for name in (
        "rescue", "capture", "wrong_to_wrong", "changed", "net", "prior_share", "agree",
        "neural_correct", "fused_correct", "archived_correct")}
    values["fused_minus_neural"] = values["fused_correct"] - values["neural_correct"]
    values["fused_minus_archived"] = values["fused_correct"] - values["archived_correct"]
    return values


def exclusion_block(frame: pd.DataFrame, n_replicates: int, seed: int) -> dict:
    if len(frame) == 0:
        return {"n_selections": 0}
    keep = frame[[CLUSTER, "rescue", "capture", "wrong_to_wrong", "changed", "net", "prior_share", "agree",
                  "neural_correct", "fused_correct", "archived_correct"]]
    boot = bootstrap_statistics(keep, _exclusion_statistic, cluster_bootstrap=cluster_bootstrap,
                                n_replicates=n_replicates, seed=seed)
    percent = {}
    for name, block in boot.items():
        percent[name] = {k: (100.0 * v if k in ("estimate", "ci_low", "ci_high") and np.isfinite(v) else v)
                         for k, v in block.items()}
    return {"n_selections": int(len(frame)), "n_participants": int(frame[CLUSTER].nunique()),
            "n_sessions": int(frame.groupby([CLUSTER, "session_id"]).ngroups),
            "counts": {k: int(frame[k].sum()) for k in ("rescue", "capture", "wrong_to_wrong", "changed")},
            "percent_participant_weighted": percent}


def decoder_exclusions(frame: pd.DataFrame, selections: pd.DataFrame, n_replicates: int, seed: int) -> dict:
    study, condition = selections["study"].to_numpy(), selections["condition"].to_numpy()
    participant, session = frame[CLUSTER].to_numpy(), frame["session_id"].to_numpy()
    bigram = (study == "StudyF") & (condition == "DynBigram")
    dry = (study == "StudyN") & (condition == "Dry")
    fallback = (participant == FALLBACK_SESSION[0]) & (session == FALLBACK_SESSION[1]) & (condition == FALLBACK_SESSION[2])
    masks = {"none_excluded": np.zeros(len(frame), bool), "online_bigram_excluded": bigram,
             "dry_electrode_excluded": dry, "fallback_session_excluded": fallback}
    out = {"n_excluded_selections": {k: int(v.sum()) for k, v in masks.items()}}
    for name, mask in masks.items():
        started = time.time()
        out[name] = exclusion_block(frame[~mask].reset_index(drop=True), n_replicates, seed)
        _log(f"exclusion {name}: {int((~mask).sum())} selections kept ({time.time() - started:.0f} s)")
    out["fallback_session_alone"] = exclusion_block(frame[fallback].reset_index(drop=True), n_replicates, seed)
    return out


# ---------------------------------------------------------------- main


def build_digest(n_replicates: int, pinned, started: float) -> dict:
    inputs = ["selections.parquet", "selections_swlda8.parquet", "priors.parquet"]
    provenance = {
        **code_provenance(),
        "environment": {**environment(), "pinned": pinned},
        "inputs_sha256": {name: sha256_file(INTERMEDIATE / name) for name in inputs},
    }
    priors = pd.read_parquet(INTERMEDIATE / "priors.parquet")
    baseline = pd.read_parquet(selections_path("logistic"))
    by_decoder = {}
    for decoder in DECODERS:
        selections = load_selections(decoder, baseline)
        attribution = load_calibrated_primary(selections, priors, PRIMARY_PRIOR)
        frame = subset_frame(attribution, selections)
        by_decoder[decoder] = {
            "calibration": decoder_calibration(attribution, selections, n_replicates, SEED),
            "exclusions": decoder_exclusions(frame, selections, n_replicates, SEED),
        }
    return {
        "description": "Calibration of each decoder's neural posterior against the target character, raw and "
                       "held-out scaled (log loss, 36-class Brier, top-label ECE), and the rescue, capture, "
                       "agreement and accuracy results with the online-bigram, dry-electrode and 16-channel "
                       "fallback selections left out",
        **provenance,
        "basis": f"reference prior {PRIMARY_PRIOR}, held-out per-source calibrated equal-weight fusion "
                 "(participant-grouped 5 folds, seed 0, beta 1); exclusions applied to the calibrated frame, no refit",
        "bootstrap": {"replicates": n_replicates, "seed": SEED, "cluster": CLUSTER},
        "definitions": DEFINITIONS,
        "decoders": list(DECODERS), "collections": list(COLLECTIONS),
        "by_decoder": by_decoder,
        "seconds": round(time.time() - started, 1),
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--replicates", type=int, default=N_BOOTSTRAP)
    parser.add_argument("--output", type=Path, default=DIGEST)
    parser.add_argument(OVERRIDE_FLAG, dest="allow_unpinned", action="store_true")
    args = parser.parse_args(argv)
    started = time.time()
    pinned = require_pinned_environment(allow=args.allow_unpinned)
    digest = build_digest(args.replicates, pinned, started)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(_json_safe(digest), indent=2, allow_nan=False) + "\n")
    _log(f"wrote {args.output} in {digest['seconds']} s")
    if args.output.resolve() == DIGEST.resolve() and args.replicates == N_BOOTSTRAP:
        RESULTS_DIGEST.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.output, RESULTS_DIGEST)
        _log(f"copied to {RESULTS_DIGEST}")


if __name__ == "__main__":
    main()
