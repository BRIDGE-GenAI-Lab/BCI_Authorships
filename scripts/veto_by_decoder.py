"""The held-out veto of Table S34 (Note S1.19) for the logistic decoder and, as an exploratory repeat on the same grid, SWLDA.

On a flagged selection the neural decision replaces the fused one. The reversal-margin threshold of each of five
participant folds is chosen on the other four folds' participants only, from the grid 0, 0.05, 0.10, 0.20, 0.30, 0.50 plus a
"never veto" candidate that is always available (ties go to the larger threshold, so to fewer vetoes), and is applied to the
held-out fold. The code is ``revision_analyses.heldout_veto``, unchanged. For each decoder the digest holds the threshold of each
fold, the number of selections vetoed in the held-out folds, and veto accuracy, fused accuracy and their difference,
participant-weighted with participant-cluster bootstrap intervals (the thresholds are not chosen again within a replicate).

The logistic block must equal the ``heldout_veto`` block of revision_digest.json value for value, or the run stops.

``strict`` repeats the veto with every temperature that builds a participant's posterior fitted on the outer-training
participants only (``authorship.strict_calibration.nested_temperatures``): fold k's threshold is chosen on the other folds'
participants, whose posteriors take an inner cross-fit, and applied to fold k's participants, whose posteriors take the
temperature fitted on all training participants. The stored veto calibrated every participant on folds that could include the
held-out ones. With every participant in training the strict frame must equal the stored one; the run stops otherwise.

Usage (project root, pinned environment, BLAS threads 1):
    python scripts/veto_by_decoder.py [--output output/veto_by_decoder_digest.json]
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

from authorship.provenance import (  # noqa: E402
    OVERRIDE_FLAG,
    code_provenance,
    environment,
    require_pinned_environment,
    sha256_file,
)
from authorship.calibration import apply_temperature  # noqa: E402
from authorship.measures import fuse_rows  # noqa: E402
from authorship.strict_calibration import nested_temperatures  # noqa: E402
from decoder_validity import selections_path  # noqa: E402
from phantom_audit import _json_safe, load_selections  # noqa: E402
from revision_analyses import (  # noqa: E402
    MARGIN_GRID, _at_least, heldout_veto, heldout_veto_summary, load_calibrated_primary,
)
from run_stats import (  # noqa: E402
    CLUSTER, INTERMEDIATE, OUTPUT, PRIMARY_PRIOR, cluster_bootstrap, full_prior_frame, participant_mean, strip,
)

DIGEST = OUTPUT / "veto_by_decoder_digest.json"
RESULTS_DIGEST = PROJECT / "results" / "digests" / "veto_by_decoder_digest.json"
STORED = PROJECT / "results" / "digests" / "revision_digest.json"
DECODERS = ("logistic", "swlda8")


def _log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def _named(threshold: float):
    """The stored digest's spelling of a threshold: 'never' for the never-veto candidate."""
    return "never" if not np.isfinite(threshold) else float(threshold)


def veto_block(frame: pd.DataFrame) -> dict:
    """The stored summary plus the number of held-out selections on which the neural decision replaced the fused one."""
    summary = heldout_veto_summary(frame)
    vetoed = heldout_veto(frame)
    threshold = vetoed["veto_threshold"].to_numpy()
    replaced = (vetoed["reversal"].to_numpy() == 1) & (vetoed["reversal_margin"].to_numpy() >= threshold)
    per_fold = [_named(t) for t in summary["threshold_per_fold"]]
    return {**summary, "thresholds_by_fold": sorted({_named(t) for t in threshold}, key=lambda t: np.inf if t == "never" else t),
            "threshold_per_fold": per_fold, "n_selections": int(len(vetoed)), "n_participants": int(vetoed[CLUSTER].nunique()),
            "n_selections_replaced_by_the_neural_decision": int(replaced.sum()),
            "n_folds_choosing_never": int(sum(t == "never" for t in per_fold))}


def veto_folds(participants, n_folds: int = 5, seed: int = 0) -> dict:
    """{participant: veto fold}, the shuffle of ``revision_analyses.heldout_veto``."""
    rng = np.random.default_rng(seed)
    people = np.array(sorted(set(participants)))
    rng.shuffle(people)
    return {p: i % n_folds for i, p in enumerate(people)}


def _calibrated(column: pd.Series, participants, temperatures: dict) -> np.ndarray:
    return np.stack([apply_temperature(np.asarray(row), temperatures[p]) for row, p in zip(column.to_numpy(), participants)])


def strict_columns(raw: pd.DataFrame, train_participants) -> pd.DataFrame:
    """The columns the veto reads for every selection, calibrated with temperatures fitted on ``train_participants`` only.

    ``raw`` holds the uncalibrated ``p_neural`` and ``p_lm``, ``target_index`` and the participant. The reversal columns follow
    ``revision_analyses.add_reversal_columns``: a reversal is a selection whose fused argmax differs from the neural argmax, and
    its margin is the neural probability of its own choice minus that of the fused choice."""
    train = sorted(train_participants, key=str)
    t_neural = nested_temperatures(raw, "neural", train)
    t_prior = nested_temperatures(raw, "prior", train)
    people = raw[CLUSTER].tolist()
    neural = _calibrated(raw["p_neural"], people, t_neural)
    prior = _calibrated(raw["p_lm"], people, t_prior)
    fused = fuse_rows(neural, prior, 1.0)
    target = raw["target_index"].to_numpy(dtype=int)
    rows = np.arange(len(raw))
    neural_choice, fused_choice = neural.argmax(axis=1), fused.argmax(axis=1)
    reversal = neural_choice != fused_choice
    return pd.DataFrame({
        CLUSTER: raw[CLUSTER].to_numpy(), "reversal": reversal.astype(int),
        "reversal_margin": np.where(reversal, neural[rows, neural_choice] - neural[rows, fused_choice], 0.0),
        "neural_correct": (neural_choice == target).astype(int), "fused_correct": (fused_choice == target).astype(int),
    }, index=raw.index)


def _participant_accuracy(frame: pd.DataFrame, correct: np.ndarray) -> float:
    return float(frame.assign(_c=correct).groupby(CLUSTER)["_c"].mean().mean())


def strict_heldout_veto(raw: pd.DataFrame, grid=MARGIN_GRID, n_folds: int = 5, seed: int = 0) -> pd.DataFrame:
    """``revision_analyses.heldout_veto`` with every fold's temperatures fitted on that fold's training participants only.

    Fold k's threshold maximises participant-weighted accuracy over the grid plus never-veto on the other folds' participants,
    read in fold k's own version of the frame (ties to the larger threshold); it is applied to fold k's participants, read
    in the same version. Returns one row per selection with ``fold``, ``veto_threshold``, ``veto_correct`` and ``fused_correct``."""
    fold_of = veto_folds(raw[CLUSTER], n_folds, seed)
    folds = raw[CLUSTER].map(fold_of).to_numpy()
    candidates = sorted(set(grid) | {np.inf})
    out = pd.DataFrame({CLUSTER: raw[CLUSTER].to_numpy(), "fold": folds, "veto_threshold": np.nan,
                        "veto_correct": np.nan, "fused_correct": np.nan}, index=raw.index)
    for k in range(n_folds):
        train_people = [p for p, f in fold_of.items() if f != k]
        version = strict_columns(raw, train_people)
        train = folds != k
        reversal = version["reversal"].to_numpy() == 1
        margin = version["reversal_margin"].to_numpy()
        best, best_accuracy = np.inf, -1.0
        for threshold in candidates:
            flagged = reversal & _at_least(margin, threshold)
            candidate = np.where(flagged, version["neural_correct"].to_numpy(), version["fused_correct"].to_numpy())
            accuracy = _participant_accuracy(version[train], candidate[train])
            if accuracy > best_accuracy + 1e-12 or (abs(accuracy - best_accuracy) <= 1e-12 and threshold > best):
                best, best_accuracy = threshold, accuracy
        held = ~train
        flagged = reversal & _at_least(margin, best)
        out.loc[held, "veto_threshold"] = best
        out.loc[held, "veto_correct"] = np.where(flagged, version["neural_correct"], version["fused_correct"])[held]
        out.loc[held, "fused_correct"] = version["fused_correct"].to_numpy()[held]
    return out


def strict_block(raw: pd.DataFrame) -> dict:
    vetoed = strict_heldout_veto(raw)
    vetoed["veto_minus_fused"] = vetoed["veto_correct"] - vetoed["fused_correct"]
    per_fold = [_named(t) for t in vetoed.groupby("fold")["veto_threshold"].first().sort_index()]
    return {"threshold_per_fold": per_fold, "n_folds_choosing_never": int(sum(t == "never" for t in per_fold)),
            "veto_accuracy": strip(cluster_bootstrap(vetoed, lambda d: participant_mean(d, "veto_correct"))),
            "fused_accuracy": strip(cluster_bootstrap(vetoed, lambda d: participant_mean(d, "fused_correct"))),
            "difference": strip(cluster_bootstrap(vetoed, lambda d: participant_mean(d, "veto_minus_fused")))}


def strict_equals_stored(raw: pd.DataFrame, stored: pd.DataFrame) -> bool:
    """With every participant in training the strict columns are the stored calibrated frame's."""
    mine = strict_columns(raw, sorted(raw[CLUSTER].unique(), key=str))
    return bool(np.array_equal(mine["reversal"].to_numpy(), stored["reversal"].to_numpy())
                and np.array_equal(mine["neural_correct"].to_numpy(), stored["neural_correct"].to_numpy().astype(int))
                and np.array_equal(mine["fused_correct"].to_numpy(), stored["fused_correct"].to_numpy().astype(int))
                and np.allclose(mine["reversal_margin"].to_numpy(), stored["reversal_margin"].to_numpy(), atol=1e-12, rtol=0))


def same_values(stored, mine, path="") -> list[str]:
    """Every path at which two summaries differ (numbers compared exactly)."""
    if isinstance(stored, dict):
        return [p for key in stored for p in same_values(stored[key], mine.get(key), f"{path}.{key}")]
    if isinstance(stored, list):
        if not isinstance(mine, list) or len(stored) != len(mine):
            return [path]
        return [p for i, (a, b) in enumerate(zip(stored, mine)) for p in same_values(a, b, f"{path}[{i}]")]
    return [] if stored == mine else [path]


def build_digest(pinned, started: float) -> dict:
    provenance = {
        **code_provenance(),
        "environment": {**environment(), "pinned": pinned},
        "stored_digests_sha256": {STORED.name: sha256_file(STORED)},
        "inputs_sha256": {name: sha256_file(INTERMEDIATE / name) for name in ("selections.parquet", "priors.parquet")},
    }
    priors = pd.read_parquet(INTERMEDIATE / "priors.parquet")
    baseline = pd.read_parquet(selections_path("logistic"))
    stored = json.loads(STORED.read_text())["heldout_veto"]
    blocks = {}
    for decoder in DECODERS:
        selections = load_selections(decoder, baseline)
        frame = load_calibrated_primary(selections, priors, PRIMARY_PRIOR)
        blocks[decoder] = veto_block(frame)
        _log(f"{decoder}: thresholds {blocks[decoder]['threshold_per_fold']}")
        raw = full_prior_frame(selections, priors, PRIMARY_PRIOR)
        if not strict_equals_stored(raw, frame):
            raise RuntimeError(f"{decoder}: the strict columns with every participant in training differ from the stored frame")
        blocks[decoder]["strict"] = strict_block(raw)
        _log(f"{decoder}: strict thresholds {blocks[decoder]['strict']['threshold_per_fold']}")
    differences = same_values(stored, {k: v for k, v in blocks["logistic"].items() if k != "strict"})
    if differences:
        raise RuntimeError(f"the logistic veto differs from revision_digest.heldout_veto at {differences}")
    return {
        "description": "Held-out veto (the neural decision replaces the fused one on a flagged reversal) for the logistic decoder "
                       "(reproducing Table S34) and for SWLDA as an exploratory repeat on the same threshold grid",
        **provenance,
        "basis": f"reference prior {PRIMARY_PRIOR}, held-out per-source calibrated equal-weight fusion",
        "grid": list(MARGIN_GRID) + ["never"],
        "by_decoder": blocks,
        "checks": {"logistic_equals_revision_digest_heldout_veto": True,
                   "strict_columns_with_everyone_in_training_equal_the_stored_frame": True},
        "seconds": round(time.time() - started, 1),
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--output", type=Path, default=DIGEST)
    parser.add_argument(OVERRIDE_FLAG, dest="allow_unpinned", action="store_true")
    args = parser.parse_args(argv)
    started = time.time()
    pinned = require_pinned_environment(allow=args.allow_unpinned)
    digest = build_digest(pinned, started)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(_json_safe(digest), indent=2, allow_nan=False) + "\n")
    _log(f"wrote {args.output} in {digest['seconds']} s")
    if args.output.resolve() == DIGEST.resolve():
        RESULTS_DIGEST.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.output, RESULTS_DIGEST)
        _log(f"copied to {RESULTS_DIGEST}")


if __name__ == "__main__":
    main()
