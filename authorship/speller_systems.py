"""Spellers built from the recorded selections: six decoders, five amounts of EEG and every stored language model.

A speller is one decoder at one amount of EEG (stimulation sequences used) with one language model. Rows are the
selections of ``selections_swlda8.parquet``, in that order, for every decoder. The participants are divided into two
halves, alternately within each source study in order of participant identifier, so that anything learned in one half
(a temperature, a level, a map) can be read in the other.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from authorship.calibration import fit_temperature
from authorship.flashes import unpack_membership
from authorship.grid import symbol_index
from authorship.information_share import FLOOR

INTERMEDIATE = Path(__file__).resolve().parents[1] / "output" / "intermediate"
DECODERS = ("swlda8", "logistic", "swlda16", "pool", "xdawn_riemann", "eegnet")
AMOUNTS = (1, 2, 3, 5, 99)  # stimulation sequences used; 99 = all that were recorded
KEYS = ["relative_path", "trial_number"]


def halves(selections: pd.DataFrame) -> np.ndarray:
    """'A' or 'B' for every row."""
    ids = selections[["study", "study_participant_id"]].drop_duplicates().sort_values(["study", "study_participant_id"])
    half = np.where(ids.groupby("study").cumcount() % 2 == 0, "A", "B")
    return selections["study_participant_id"].map(dict(zip(ids["study_participant_id"], half))).to_numpy()


def normalised(logs):
    out = np.exp(logs - logs.max(-1, keepdims=True))
    return out / out.sum(-1, keepdims=True)


def scaled(rows, temperature):
    """Rows of probabilities at a temperature (one value, or one per row)."""
    t = np.asarray(temperature, float)
    return normalised(np.log(np.maximum(rows, FLOOR)) / (t[:, None] if t.ndim else t))


def held_out_temperature(rows, targets, groups, folds: int = 5) -> np.ndarray:
    """Temperature of every row, fitted on the other folds' participants."""
    out = np.zeros(len(rows))
    for train, test in GroupKFold(folds).split(rows, groups=groups):
        out[test] = fit_temperature(rows[train], targets[train])
    return out


def selections(decoder: str) -> pd.DataFrame:
    name = "selections.parquet" if decoder == "logistic" else f"selections_{decoder}.parquet"
    return pd.read_parquet(INTERMEDIATE / name)


def neural_posteriors(decoder: str, amounts=AMOUNTS) -> np.ndarray:
    """Uncalibrated neural posteriors (amounts, selections, 36) after the first sequences of every selection."""
    flash = pd.read_parquet(INTERMEDIATE / f"flash_{decoder}.parquet",
                            columns=[*KEYS, "flash_scores", "flash_masks", "artifact_free", "sequence_index"])
    order = pd.read_parquet(INTERMEDIATE / "selections_swlda8.parquet", columns=KEYS)
    if not (flash[KEYS].to_numpy() == order.to_numpy()).all():
        raise ValueError(f"{decoder}: flash rows are not in the order of the selections")
    out = np.empty((len(amounts), len(flash), 36))
    for i, row in enumerate(flash.itertuples(index=False)):
        member = unpack_membership(np.asarray(row.flash_masks, np.int64)).astype(float)
        scores = np.asarray(row.flash_scores, float)
        if not decoder.startswith("swlda"):
            scores = np.where(np.asarray(row.artifact_free, bool), scores, 0.0)
        _, sequence = np.unique(np.asarray(row.sequence_index), return_inverse=True)
        evidence = np.zeros((sequence.max() + 1, member.shape[1]))
        np.add.at(evidence, sequence, member * scores[:, None])
        evidence = evidence.cumsum(0)
        out[:, i] = evidence[np.minimum(amounts, len(evidence)) - 1]
    return normalised(out)


def stored_priors(models=None):
    """({model: (contexts, 36)}, {context: row}) from the scored priors; the uniform model is left out."""
    table = pd.read_parquet(INTERMEDIATE / "priors.parquet", columns=["prior_model", "context_prefix", "p_lm"])
    index = {c: i for i, c in enumerate(sorted(table["context_prefix"].unique()))}
    out = {}
    for model, rows in table[table["prior_model"] != "uniform"].groupby("prior_model"):
        if models is None or model in models:
            out[model] = np.full((len(index), 36), np.nan)
            out[model][rows["context_prefix"].map(index).to_numpy()] = np.stack(rows["p_lm"].map(np.asarray).to_numpy())
    return out, index


def swapped_contexts(index: dict, draws: int, n_rows: int) -> np.ndarray:
    """Row of the prior table for another trial's context, (selections, draws); -1 where none could be drawn."""
    table = pd.read_parquet(INTERMEDIATE / "permuted_context_selections_stratified.parquet")
    table = table[table["permutation_index"] < draws]
    out = np.full((n_rows, draws), -1)
    out[table["selection_row_id"].to_numpy(int), table["permutation_index"].to_numpy(int)] = (
        table["permuted_context_prefix"].map(index).to_numpy(int))
    return out


def target_indices(table: pd.DataFrame, column: str = "target_symbol") -> np.ndarray:
    return table[column].map(symbol_index).to_numpy(int)


def person_means(groups, mask=None):
    """(people, matrix) such that ``matrix @ values`` is each participant's mean over the rows of ``mask``."""
    people, code = np.unique(groups, return_inverse=True)
    hot = np.zeros((len(people), len(code)))
    hot[code, np.arange(len(code))] = 1.0 if mask is None else mask
    total = hot.sum(1, keepdims=True)
    return people, np.divide(hot, total, out=np.full_like(hot, np.nan), where=total > 0)


def interval(estimate, draws) -> dict:
    """An estimate with the 95% interval of its bootstrap draws, in the form used by the study's digests."""
    low, high = np.nanpercentile(np.asarray(draws, float), [2.5, 97.5])
    return {"estimate": float(estimate), "ci_low": float(low), "ci_high": float(high)}


def product(a, b):
    """``a @ b``. The macOS Accelerate library raises false floating-point warnings here, so they are silenced and the
    result is checked instead."""
    with np.errstate(all="ignore"):
        out = np.asarray(a, float) @ np.asarray(b, float)
    if not np.isfinite(out).all():
        raise FloatingPointError("a matrix product is not finite")
    return out
