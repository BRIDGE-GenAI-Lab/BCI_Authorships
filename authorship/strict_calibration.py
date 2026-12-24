"""Participant-held-out temperatures, one per participant, for each source.

``calibrated_fusion_frame`` already calibrates every selection on temperatures fitted on the other four
folds of a five-fold split grouped by participant. These helpers give the same temperatures per
participant, and a nested version for analyses that hold out a further set of participants:

* ``fold_of``: the fold each participant sits in, the split ``calibrated_fusion_frame`` uses;
* ``out_of_fold_temperatures``: each participant's temperature, fitted on the other four folds;
* ``nested_temperatures``: for a set of training participants, an inner split of those participants
  gives each of them a temperature fitted on the other inner folds, and every participant outside the
  training set gets the temperature fitted on all training participants. No value depends on a
  participant outside the training set.

``kind`` names the source: "neural" (the ``p_neural`` column) or "prior" (the ``p_lm`` column). The
objective and bounds are those of ``authorship.calibration.fit_temperature``.
"""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from authorship.calibration import fit_temperature

PARTICIPANT = "study_participant_id"
TARGET = "target_index"
N_FOLDS = 5
SOURCE_COLUMN = {"neural": "p_neural", "prior": "p_lm"}


def fold_of(participants: Sequence[str]) -> Dict[str, int]:
    """{participant: fold number}, the unshuffled ``GroupKFold(5)`` split ``calibrated_fusion_frame`` makes.

    ``participants`` holds one entry per selection, in the order of the rows: the split balances the
    number of selections per fold, so it depends on how many rows each participant has."""
    groups = np.asarray(list(participants))
    folds: Dict[str, int] = {}
    for number, (_, held_out) in enumerate(GroupKFold(n_splits=N_FOLDS).split(np.zeros((len(groups), 1)), groups=groups)):
        for participant in np.unique(groups[held_out]):
            folds[str(participant)] = number
    return folds


def _source_arrays(frame: pd.DataFrame, kind: str):
    if kind not in SOURCE_COLUMN:
        raise ValueError(f"kind must be one of {sorted(SOURCE_COLUMN)}, not {kind!r}")
    matrix = np.stack(frame[SOURCE_COLUMN[kind]].map(np.asarray).to_numpy()).astype(float)
    if not np.isfinite(matrix).all():
        raise ValueError(f"the {SOURCE_COLUMN[kind]} column holds non-finite values")
    return matrix, frame[TARGET].to_numpy(dtype=int)


def _temperatures_by_fold(
    matrix: np.ndarray, targets: np.ndarray, participants: np.ndarray, folds: Dict[str, int]
) -> Dict[str, float]:
    """Each participant's temperature, fitted on the rows of every other fold."""
    row_fold = np.array([folds[str(participant)] for participant in participants])
    fitted = {
        number: fit_temperature(matrix[row_fold != number], targets[row_fold != number])
        for number in sorted(set(folds.values()))
    }
    return {participant: fitted[number] for participant, number in folds.items()}


def out_of_fold_temperatures(frame: pd.DataFrame, kind: str) -> Dict[str, float]:
    """{participant: temperature fitted on the other four folds}; ``frame`` has one row per selection."""
    matrix, targets = _source_arrays(frame, kind)
    participants = frame[PARTICIPANT].to_numpy()
    return _temperatures_by_fold(matrix, targets, participants, fold_of(participants))


def nested_temperatures(frame: pd.DataFrame, kind: str, train_participants: Sequence[str]) -> Dict[str, float]:
    """{participant: temperature} for every participant in ``frame``, using training participants only.

    Each training participant gets the temperature fitted on the other inner folds of a ``GroupKFold(5)``
    over the training participants. Every other participant (the outer-test participants) gets the
    temperature fitted on all training participants."""
    matrix, targets = _source_arrays(frame, kind)
    participants = frame[PARTICIPANT].to_numpy()
    training = {str(participant) for participant in train_participants}
    present = {str(participant) for participant in participants}
    missing = sorted(training - present)
    if missing:
        raise ValueError(f"training participants not in the frame: {missing}")
    if len(training) < N_FOLDS:
        raise ValueError(f"need at least {N_FOLDS} training participants for the inner folds, got {len(training)}")
    in_training = np.array([str(participant) in training for participant in participants])
    train_matrix, train_targets, train_participants_by_row = (
        matrix[in_training], targets[in_training], participants[in_training]
    )
    temperatures = _temperatures_by_fold(
        train_matrix, train_targets, train_participants_by_row, fold_of(train_participants_by_row)
    )
    full = fit_temperature(train_matrix, train_targets)
    temperatures.update({participant: full for participant in present - training})
    return temperatures
