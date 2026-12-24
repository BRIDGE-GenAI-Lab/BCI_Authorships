"""The calibrated attribution frame of one outer fold, with strictly nested temperatures.

``scripts/run_stats.calibrated_attribution_frame`` calibrates every selection on temperatures fitted on the other four
folds of a participant-grouped split of the whole cohort, once. A selection of a training participant is then
calibrated on temperatures that include the participants an analysis later holds out. ``version_frame`` makes the frame
of one outer fold instead: the temperatures of every outer-training participant come from an inner cross-fit over the
training participants (``strict_calibration.nested_temperatures``), and every participant held out in the outer fold takes
the temperature fitted on all training participants. No value of the frame depends on a held-out participant's labels
through a temperature (a held-out participant's own rows carry their own labels in the outcome columns, as in the stored
frame). With nobody held out the frame is the stored one.

Columns: those ``calibrated_attribution_frame`` adds (calibrated posteriors, ``ncf``, ``fused_correct``,
``neural_correct``, ``prior_capture``, ``phantom_agreement``) and the temperatures each row was calibrated with.
"""

from __future__ import annotations

from typing import Dict, Iterable, Mapping

import numpy as np
import pandas as pd

from authorship.attribution import attribution_row, fuse
from authorship.calibration import apply_temperature
from authorship.strict_calibration import nested_temperatures

PARTICIPANT = "study_participant_id"
TARGET = "target_index"
SOURCES = ("neural", "prior")


def version_temperatures(frame: pd.DataFrame, held_out: Iterable[str]) -> Dict[str, Dict[str, float]]:
    """{source: {participant: temperature}} of the outer fold that holds ``held_out`` out.

    ``frame`` has one row per selection with ``p_neural``, ``p_lm``, ``target_index`` and ``study_participant_id``;
    every participant of the frame that is not held out trains."""
    present = {str(p) for p in frame[PARTICIPANT]}
    held = {str(p) for p in held_out}
    unknown = sorted(held - present)
    if unknown:
        raise ValueError(f"held-out participants not in the frame: {unknown}")
    train = sorted(present - held)
    return {source: nested_temperatures(frame, source, train) for source in SOURCES}


def rows_at_temperatures(column: pd.Series, participants, temperatures: Mapping[str, float]) -> np.ndarray:
    """Every row of ``column`` calibrated at its participant's temperature."""
    return np.stack([apply_temperature(np.asarray(row), temperatures[str(p)])
                     for row, p in zip(column.to_numpy(), participants)])


def version_frame(frame: pd.DataFrame, held_out: Iterable[str]) -> pd.DataFrame:
    """``calibrated_attribution_frame``'s columns for every row, under the outer fold that holds ``held_out`` out."""
    temperatures = version_temperatures(frame, held_out)
    participants = frame[PARTICIPANT].to_numpy()
    neural = rows_at_temperatures(frame["p_neural"], participants, temperatures["neural"])
    prior = rows_at_temperatures(frame["p_lm"], participants, temperatures["prior"])
    out = frame.copy()
    out["p_neural_calibrated"] = list(neural)
    out["p_lm_calibrated"] = list(prior)
    out["t_neural_used"] = [temperatures["neural"][str(p)] for p in participants]
    out["t_lm_used"] = [temperatures["prior"][str(p)] for p in participants]
    columns = {name: [] for name in ("ncf", "fused_correct", "neural_correct", "prior_capture", "phantom_agreement")}
    for n_row, p_row, target in zip(neural, prior, frame[TARGET].to_numpy(dtype=int)):
        result = attribution_row(n_row, p_row, fuse(n_row, p_row), int(target))
        for name in columns:
            columns[name].append(result[name])
    for name, values in columns.items():
        out[name] = values
    out.attrs["temperatures"] = temperatures
    return out
