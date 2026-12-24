"""The five decision classes against the archived online decision (Table 3, Note S1.33).

For every selection the reconstructed neural choice N, the fused choice F, the archived online symbol O and the
target character Y give one of the five classes of scripts/decision_changes.py. Each class is cross-tabulated against
what the archive did:

- archive_target:        O == Y (the online system was right)
- archive_neural_wrong:  O == N and N != Y (the online system made the reconstructed decoder's own error)
- archive_fused_wrong:   O == F and F != Y and O != N (the online system made the fused error)
- archive_other_wrong:   O wrong, and neither N nor F

These are overlaps with archived errors, not observed rescues of online selections. A rescue whose archived
decision was also wrong is "corroborated"; the participant-weighted rate of those per 100 selections and the
accuracy differences among the neural, fused and archived arms (paired within participant, identical draws) are
read from phantom_audit_digest and online_comparison_digest, which compute them on this same frame, and are
copied here with their paths so every number in the text has one source.

Counts only are computed here, so there is no resampling; each count carries the number of participants
contributing. The run stops unless the rescue and capture counts equal those of decision_changes_digest.

Usage (project root, pinned environment, BLAS threads 1):
    python scripts/event_audit.py [--output output/event_audit_digest.json]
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
from decision_changes import CLASSES, class_frame  # noqa: E402
from decoder_validity import selections_path  # noqa: E402
from phantom_audit import COLLECTIONS, DECODERS, _json_safe, calibrated_audit_frame, load_selections  # noqa: E402
from run_stats import CLUSTER, INTERMEDIATE, OUTPUT, PRIMARY_PRIOR  # noqa: E402

DIGEST = OUTPUT / "event_audit_digest.json"
RESULTS_DIGEST = PROJECT / "results" / "digests" / "event_audit_digest.json"
STORED = {name: PROJECT / "results" / "digests" / f"{name}.json"
          for name in ("decision_changes_digest", "phantom_audit_digest", "online_comparison_digest")}
ARCHIVE_CATEGORIES = ("archive_target", "archive_neural_wrong", "archive_fused_wrong", "archive_other_wrong")


def _log(message: str) -> None:
    print(f"[event_audit] {message}", file=sys.stderr, flush=True)


def archive_category(frame: pd.DataFrame) -> pd.Series:
    """One archive category per selection (they partition the selections that have an archived symbol)."""
    for column in ("target", "neural_choice", "fused_choice", "archive"):
        if frame[column].isna().any():
            raise ValueError(f"{column} has missing values; missing is not zero")
    target, neural = frame["target"].to_numpy(), frame["neural_choice"].to_numpy()
    fused, archive = frame["fused_choice"].to_numpy(), frame["archive"].to_numpy()
    category = np.full(len(frame), "archive_other_wrong", dtype=object)
    category[(archive == fused) & (fused != target)] = "archive_fused_wrong"
    category[(archive == neural) & (neural != target)] = "archive_neural_wrong"
    category[archive == target] = "archive_target"
    return pd.Series(category, index=frame.index)


def cross_tab(frame: pd.DataFrame) -> dict:
    slim = class_frame(frame)
    slim["archive_category"] = archive_category(frame).to_numpy()
    out = {"n_selections": int(len(slim)), "n_participants": int(slim[CLUSTER].nunique()), "classes": {}}
    for name in CLASSES:
        rows = slim[slim[name] == 1]
        entry = {"n": int(len(rows)), "n_participants": int(rows[CLUSTER].nunique()),
                 **{cat: int((rows["archive_category"] == cat).sum()) for cat in ARCHIVE_CATEGORIES}}
        entry["archive_wrong"] = entry["n"] - entry["archive_target"]
        out["classes"][name] = entry
    return out


def stored_references(phantom: dict, comparison: dict) -> dict:
    """The CI-bearing quantities read from the stored digests, with their paths."""
    return {
        "corroborated_phantom_path": "phantom_audit_digest.corroborated_phantom",
        "corroborated_phantom": phantom["corroborated_phantom"],
        "online_comparison_paired_path": "online_comparison_digest.paired",
        "online_comparison_paired": comparison["paired"],
        "online_comparison_accuracy_path": "online_comparison_digest.accuracy",
    }


def build_digest(pinned, started: float) -> dict:
    inputs = ["selections.parquet", "selections_swlda8.parquet", "priors.parquet"]
    provenance = {
        **code_provenance(),
        "environment": {**environment(), "pinned": pinned},
        "inputs_sha256": {name: sha256_file(INTERMEDIATE / name) for name in inputs},
        "stored_digests_sha256": {path.name: sha256_file(path) for path in STORED.values()},
    }
    stored = {name: json.loads(path.read_text()) for name, path in STORED.items()}
    priors = pd.read_parquet(INTERMEDIATE / "priors.parquet")
    baseline = pd.read_parquet(selections_path("logistic"))
    by_decoder, checks = {}, {}
    for decoder in DECODERS:
        selections = load_selections(decoder, baseline)
        frame = calibrated_audit_frame(decoder, priors, selections)
        by_decoder[decoder] = {}
        for collection in COLLECTIONS:
            subset = frame if collection == "all" else frame[frame["collection"] == collection]
            by_decoder[decoder][collection] = cross_tab(subset)
        for collection in COLLECTIONS:
            mine = by_decoder[decoder][collection]["classes"]
            theirs = stored["decision_changes_digest"]["by_decoder"][decoder][collection]["counts"]
            if any(mine[name]["n"] != theirs[name] for name in CLASSES):
                raise RuntimeError(f"{decoder} {collection}: class counts differ from decision_changes_digest")
        _log(f"{decoder}: cross-tabulated against the archive")
    checks["class_counts_equal_decision_changes_digest"] = True
    return {
        "description": "The five decision classes (unchanged correct, unchanged wrong, rescue, capture, "
                       "wrong-to-wrong) against the archived online decision, for all selections, the static "
                       "collection and the dynamic collection; counts and contributing participants",
        **provenance,
        "basis": f"reference prior {PRIMARY_PRIOR}, held-out per-source calibrated equal-weight fusion "
                 "(participant-grouped 5 folds, seed 0, beta 1)",
        "definitions": {"archive_target": "archived online symbol equals the target character",
                        "archive_neural_wrong": "archived symbol equals the reconstructed decoder's own wrong choice",
                        "archive_fused_wrong": "archived symbol equals the fused wrong choice and differs from the "
                                               "neural choice",
                        "archive_other_wrong": "archived symbol wrong and equal to neither choice",
                        "archive_wrong": "the three wrong categories together (overlap with an archived error)"},
        "decoders": list(DECODERS), "collections": list(COLLECTIONS),
        "by_decoder": by_decoder,
        "stored_references": stored_references(stored["phantom_audit_digest"], stored["online_comparison_digest"]),
        "checks": checks,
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
