"""Pool the logistic, xDAWN-Riemann and EEGNet decoders by averaging their per-flash scores.

Every decoder scores the same flashes of the same selections (flash tables from
scripts/build_flash_evidence.py, same artefact flags). The pooled score of a flash is the mean of
the three decoders' scores of that flash. Because a selection posterior is the normalised
exponential of the summed per-flash scores of the symbols a flash lit, the posterior built from
the mean scores equals the normalised geometric mean of the three decoders' posteriors.

Writes output/intermediate/flash_pool.parquet, selections_pool.parquet (row-aligned to
selections.parquet; train_auc is left missing because the pool has no single calibration AUC) and
pool_decoder_summary.json, which records the agreement of the pooled posteriors with the
normalised geometric mean of the three stored selection posteriors.

Usage: python scripts/build_pool_decoder.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from authorship.flashes import posterior_path, unpack_membership  # noqa: E402
from authorship.grid import symbol_index  # noqa: E402
from authorship.provenance import code_sha  # noqa: E402

OUTPUT = PROJECT / "output" / "intermediate"
MEMBERS = ("logistic", "xdawn_riemann", "eegnet")
KEY_COLUMNS = ["relative_path", "trial_number"]
# Columns that must be identical in every decoder's flash table: the same selections, the same
# flashes in the same order, the same artefact flags.
SHARED_COLUMNS = [
    "n_flashes", "n_flashes_dropped", "flash_masks", "flash_onset_s", "stimulus_code", "sequence_index",
    "artifact_free",
]
SCORE_COLUMN = "flash_scores"
AGREEMENT_TOLERANCE = 1e-9


def _same(first, second) -> bool:
    return np.array_equal(np.asarray(first), np.asarray(second))


def pool_flash_scores(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Per-flash mean of the decoders' scores, as one flash table.

    Each frame holds one row per selection with the list-valued flash columns of
    build_flash_evidence. Raises ValueError unless every frame has the same selections in the
    same order and the same flashes (membership, onset, stimulus code, sequence index) and
    artefact flags in every selection. The result is the first frame with flash_scores replaced
    by the mean score of each flash; the inputs are not changed.
    """
    if len(frames) < 2:
        raise ValueError("pooling needs at least two decoders' flash tables")
    reference = frames[0]
    for number, frame in enumerate(frames[1:], start=2):
        if len(frame) != len(reference):
            raise ValueError(
                f"decoder {number} has {len(frame)} selections, decoder 1 has {len(reference)}"
            )
        if list(map(tuple, frame[KEY_COLUMNS].itertuples(index=False))) != list(
            map(tuple, reference[KEY_COLUMNS].itertuples(index=False))
        ):
            raise ValueError(f"decoder {number} does not hold the same selections in the same order")
    for number, frame in enumerate(frames, start=1):
        for position in range(len(reference)):
            n_flashes = len(frame[SCORE_COLUMN].iloc[position])
            if n_flashes != len(frame["flash_masks"].iloc[position]):
                raise ValueError(
                    f"decoder {number}, selection {tuple(reference[KEY_COLUMNS].iloc[position])}: "
                    f"{n_flashes} scores for {len(frame['flash_masks'].iloc[position])} flashes"
                )
    for column in SHARED_COLUMNS:
        for number, frame in enumerate(frames[1:], start=2):
            for position in range(len(reference)):
                if not _same(frame[column].iloc[position], reference[column].iloc[position]):
                    raise ValueError(
                        f"{column} of decoder {number} differs from decoder 1 in selection "
                        f"{tuple(reference[KEY_COLUMNS].iloc[position])}"
                    )
    pooled = reference.copy()
    pooled[SCORE_COLUMN] = [
        np.mean([np.asarray(frame[SCORE_COLUMN].iloc[position], dtype=float) for frame in frames], axis=0).tolist()
        for position in range(len(reference))
    ]
    return pooled


def final_posteriors(flash_table: pd.DataFrame) -> np.ndarray:
    """Posterior over the 36 symbols after the last flash of every selection, shape (n, 36)."""
    return np.stack(
        [
            posterior_path(
                np.asarray(scores, dtype=float),
                unpack_membership(np.asarray(masks, dtype=np.int64)),
                np.asarray(flags, dtype=bool),
            )[-1]
            for scores, masks, flags in zip(
                flash_table[SCORE_COLUMN], flash_table["flash_masks"], flash_table["artifact_free"]
            )
        ]
    )


def normalised_geometric_mean(posteriors: list[np.ndarray]) -> np.ndarray:
    """Row-wise normalised geometric mean of equally shaped posterior matrices."""
    with np.errstate(divide="ignore"):
        log_mean = np.mean([np.log(matrix) for matrix in posteriors], axis=0)
    weights = np.exp(log_mean - log_mean.max(axis=1, keepdims=True))
    return weights / weights.sum(axis=1, keepdims=True)


def pool_selections(pooled: pd.DataFrame, baseline: pd.DataFrame) -> pd.DataFrame:
    """The baseline selection table with p_neural from the pooled flashes (train_auc missing)."""
    posteriors = final_posteriors(pooled)
    if not np.allclose(posteriors.sum(axis=1), 1.0):
        raise SystemExit("pooled posteriors do not sum to one")
    by_key = dict(zip(map(tuple, pooled[KEY_COLUMNS].itertuples(index=False)), posteriors))
    keys = list(map(tuple, baseline[KEY_COLUMNS].itertuples(index=False)))
    missing = [key for key in keys if key not in by_key]
    extra = set(by_key) - set(keys)
    if missing or extra or len(by_key) != len(baseline):
        raise SystemExit(
            f"pooled selections do not align with selections.parquet: {len(missing)} missing, {len(extra)} extra"
        )
    rows = baseline.copy()
    rows["p_neural"] = [by_key[key].tolist() for key in keys]
    rows["train_auc"] = np.nan
    return rows


def stored_selections(name: str) -> pd.DataFrame:
    return pd.read_parquet(OUTPUT / ("selections.parquet" if name == "logistic" else f"selections_{name}.parquet"))


def main() -> None:
    frames = [pd.read_parquet(OUTPUT / f"flash_{name}.parquet") for name in MEMBERS]
    pooled = pool_flash_scores(frames)
    baseline = stored_selections("logistic")
    selections = pool_selections(pooled, baseline)

    # The three stored selection tables are row-aligned to the baseline; the pooled posterior
    # must be their normalised geometric mean.
    stored = [stored_selections(name) for name in MEMBERS]
    for name, table in zip(MEMBERS, stored):
        if not table[KEY_COLUMNS].reset_index(drop=True).equals(baseline[KEY_COLUMNS].reset_index(drop=True)):
            raise SystemExit(f"selections of {name} are not row-aligned to selections.parquet")
        if not (table["calibration_fallback"].to_numpy() == baseline["calibration_fallback"].to_numpy()).all():
            raise SystemExit(f"calibration fallback of {name} differs from selections.parquet")
    geometric = normalised_geometric_mean([np.stack(table["p_neural"].to_numpy()) for table in stored])
    pooled_posterior = np.stack(selections["p_neural"].to_numpy())
    deviation = np.abs(pooled_posterior - geometric).max(axis=1)
    worst = int(np.argmax(deviation))
    check = {
        "reference": "normalised geometric mean of the three stored selection posteriors",
        "n_compared": int(len(selections)),
        "max_abs_difference": float(deviation[worst]),
        "worst_row": [selections["relative_path"].iloc[worst], int(selections["trial_number"].iloc[worst])],
        "tolerance": AGREEMENT_TOLERANCE,
        "passed": bool(deviation[worst] <= AGREEMENT_TOLERANCE),
    }

    pooled.to_parquet(OUTPUT / "flash_pool.parquet", index=False)
    selections.to_parquet(OUTPUT / "selections_pool.parquet", index=False)
    target = selections["target_symbol"].map(symbol_index).to_numpy()
    summary = {
        "decoder": "pool",
        "members": list(MEMBERS),
        "code_sha": code_sha(),
        "n_selections": int(len(pooled)),
        "n_flashes": int(pooled[SCORE_COLUMN].map(len).sum()),
        "offline_neural_accuracy": float((pooled_posterior.argmax(axis=1) == target).mean()),
        "agreement_with_geometric_mean": check,
    }
    (OUTPUT / "pool_decoder_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    if not check["passed"]:
        print("pooled posterior does not match the geometric mean of the stored posteriors", file=sys.stderr)
        raise SystemExit(1)
    print("pooled flash table written to flash_pool.parquet and selections_pool.parquet")


if __name__ == "__main__":
    main()
