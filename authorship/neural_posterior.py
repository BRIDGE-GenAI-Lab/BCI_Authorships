"""Turn Test-phase flashes into a 36-way neural posterior for every online selection.

Evidence accumulates additively in log space across the flashes of one selection. Flash
membership is read from the per-symbol EDF channels rather than from row and column
codes, because checkerboard conditions illuminate arbitrary symbol subsets and a
row-column reading would attribute evidence to the wrong symbols.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import mne
import numpy as np
import pandas as pd

from authorship.paths import companion_root

_COMPANION_SRC = companion_root() / "src"
if str(_COMPANION_SRC) not in sys.path:
    sys.path.insert(0, str(_COMPANION_SRC))

from bigp3_als.edf import SHARED_EEG_CHANNELS, parse_source_path  # noqa: E402
from bigp3_als.features import (  # noqa: E402
    ARTIFACT_THRESHOLD_UV,
    EPOCH_END_SECONDS,
    EPOCH_START_SECONDS,
    _bandpass,
)
from bigp3_als.trials import reconstruct_online_trials  # noqa: E402

from authorship.decoder import ParticipantDecoder
from authorship.flashes import pack_membership, sequence_index_from_membership
from authorship.grid import FLASH_CHANNELS, target_code_to_symbol

REQUIRED_STREAMS = (
    "PhaseInSequence",
    "CurrentTarget",
    "SelectedTarget",
    "DisplayResults",
    "FakeFeedback",
    "StimulusBegin",
)


def accumulate_evidence(flash_membership: np.ndarray, flash_scores: np.ndarray) -> np.ndarray:
    """Accumulate per-flash log-odds onto the symbols illuminated by each flash."""
    membership = np.asarray(flash_membership, dtype=float)
    scores = np.asarray(flash_scores, dtype=float)
    if membership.ndim != 2 or membership.shape[1] != len(FLASH_CHANNELS):
        raise ValueError("flash membership must be (n_flashes, 36)")
    if scores.ndim != 1 or len(scores) != len(membership):
        raise ValueError("flash scores must align with flash membership")
    log_evidence = membership.T @ scores
    log_evidence = log_evidence - log_evidence.max()
    weights = np.exp(log_evidence)
    total = weights.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("evidence accumulation produced a degenerate posterior")
    return weights / total


def phase2_window(phase: np.ndarray, phase3_start: int) -> tuple[int, int] | None:
    """Return the contiguous stimulation window immediately preceding a feedback phase."""
    values = np.rint(np.asarray(phase)).astype(int)
    preceding = phase3_start - 1
    if preceding < 0 or values[preceding] != 2:
        return None
    start = preceding
    while start > 0 and values[start - 1] == 2:
        start -= 1
    return start, phase3_start


ANALYSIS = "analysis"
ONLINE = "online"
ONLINE_START_SECONDS = 0.0


@dataclass(frozen=True)
class EpochingSpec:
    """How flash epochs are cut and cleaned before they reach a decoder."""

    name: str
    start_seconds: float
    end_seconds: float
    band_pass: bool
    baseline: bool
    artifact_rule: bool
    channels: tuple[str, ...]


def resolve_epoching(preprocessing: str, channels: tuple[str, ...] | None) -> EpochingSpec:
    """Return the epoching recipe for "analysis" (the logistic decoder's recipe) or "online".

    "analysis": 0.5 to 30 Hz zero-phase band-pass, -200 to 800 ms around the flash onset,
    pre-stimulus baseline, and a 150 uV flag on each epoch, over the shared channel set.
    "online": the raw recording, 0 to 800 ms after the onset, no baseline and no artefact
    rule, restricted to the requested channels (default: the shared channel set).
    """
    if preprocessing == ANALYSIS:
        if channels is not None:
            raise ValueError("the analysis preprocessing uses the shared channel set")
        return EpochingSpec(
            ANALYSIS,
            EPOCH_START_SECONDS,
            EPOCH_END_SECONDS,
            True,
            True,
            True,
            tuple(SHARED_EEG_CHANNELS),
        )
    if preprocessing == ONLINE:
        chosen = tuple(SHARED_EEG_CHANNELS) if channels is None else tuple(channels)
        if not chosen or len(set(chosen)) != len(chosen):
            raise ValueError("online channels must be a non-empty list without repeats")
        return EpochingSpec(ONLINE, ONLINE_START_SECONDS, EPOCH_END_SECONDS, False, False, False, chosen)
    raise ValueError(f"unknown preprocessing: {preprocessing!r}")


@dataclass(frozen=True)
class SelectionEpochs:
    """The flashes of one eligible online selection, cut as an EpochingSpec describes.

    window_onsets lists every flash onset of the selection (in samples); in_bounds marks the
    flashes whose epoch lies inside the recording. epochs, artifact_free and the in-bounds
    entries of the other per-flash arrays run in flash order.
    """

    source: object
    trial: object
    sampling_frequency: float
    window_onsets: np.ndarray
    in_bounds: np.ndarray
    epochs: np.ndarray
    artifact_free: np.ndarray
    membership: np.ndarray
    stimulus_codes: np.ndarray | None


def _stack_epochs(eeg: np.ndarray, onsets: np.ndarray, pre_samples: int, post_samples: int) -> np.ndarray:
    return np.stack([eeg[:, onset - pre_samples : onset + post_samples] for onset in onsets])


def _baseline_corrected(eeg: np.ndarray, onsets: np.ndarray, pre_samples: int, post_samples: int):
    epochs = _stack_epochs(eeg, onsets, pre_samples, post_samples)
    return epochs - epochs[:, :, :pre_samples].mean(axis=2, keepdims=True)


def iter_selection_epochs(
    edf_path: Path,
    relative_path: str,
    spec: EpochingSpec,
    *,
    with_stimulus_code: bool = False,
) -> Iterator[SelectionEpochs]:
    """Yield the epoched flashes of every eligible online selection of one recording.

    A selection is eligible when its stimulation window is recoverable and at least two of
    its flashes pass the 150 uV rule in the analysis pipeline (band-passed, baseline-corrected
    -200 to 800 ms epochs). That cohort rule applies to every spec, so all specs describe the
    same selections.
    """
    raw = mne.io.read_raw_edf(edf_path, preload=False, verbose="ERROR")
    required = set(REQUIRED_STREAMS) | set(FLASH_CHANNELS) | set(SHARED_EEG_CHANNELS) | set(spec.channels)
    if with_stimulus_code:
        required.add("StimulusCode")
    missing = sorted(required - set(raw.ch_names))
    if missing:
        raise ValueError(f"missing channels in {edf_path}: {', '.join(missing)}")
    sampling_frequency = float(raw.info["sfreq"])
    band_passed = _bandpass(raw.get_data(picks=list(SHARED_EEG_CHANNELS)), sampling_frequency)
    eeg = band_passed if spec.name == ANALYSIS else raw.get_data(picks=list(spec.channels))
    streams = {name: raw.get_data(picks=[name])[0] for name in REQUIRED_STREAMS}
    membership_all = np.rint(raw.get_data(picks=list(FLASH_CHANNELS))).astype(int)
    stimulus_code_all = (
        np.rint(raw.get_data(picks=["StimulusCode"])[0]).astype(int) if with_stimulus_code else None
    )
    phase = np.rint(streams["PhaseInSequence"]).astype(int)
    stimulus_begin = np.rint(streams["StimulusBegin"]).astype(int)
    rising = (stimulus_begin == 1) & np.r_[True, stimulus_begin[:-1] != 1]

    pre_samples = round(-EPOCH_START_SECONDS * sampling_frequency)
    post_samples = round(EPOCH_END_SECONDS * sampling_frequency)
    spec_pre = round(-spec.start_seconds * sampling_frequency)
    spec_post = round(spec.end_seconds * sampling_frequency)
    source = parse_source_path(relative_path)
    trials = reconstruct_online_trials(
        {name: streams[name] for name in REQUIRED_STREAMS if name != "StimulusBegin"}
    )

    for trial in trials:
        if not trial.eligible:
            continue
        window = phase2_window(phase, trial.phase3_sample)
        if window is None:
            continue
        start, end = window
        window_onsets = np.flatnonzero(rising[start:end]) + start
        usable = (window_onsets >= pre_samples) & (window_onsets + post_samples <= band_passed.shape[1])
        if not usable.any():
            continue
        epochs = _baseline_corrected(band_passed, window_onsets[usable], pre_samples, post_samples)
        analysis_free = np.max(np.abs(epochs), axis=(1, 2)) * 1e6 <= ARTIFACT_THRESHOLD_UV
        if analysis_free.sum() < 2:
            continue
        if spec.name == ANALYSIS:
            in_bounds, artifact_free = usable, analysis_free
        else:
            in_bounds = window_onsets + spec_post <= eeg.shape[1]
            if not in_bounds.any():
                continue
            epochs = _stack_epochs(eeg, window_onsets[in_bounds], spec_pre, spec_post)
            artifact_free = np.ones(len(epochs), dtype=bool)
        yield SelectionEpochs(
            source=source,
            trial=trial,
            sampling_frequency=sampling_frequency,
            window_onsets=window_onsets,
            in_bounds=in_bounds,
            epochs=epochs,
            artifact_free=artifact_free,
            membership=membership_all[:, window_onsets].T,
            stimulus_codes=None if stimulus_code_all is None else stimulus_code_all[window_onsets],
        )


def _selection_metadata(selection: SelectionEpochs, relative_path: str) -> dict[str, object]:
    source, trial = selection.source, selection.trial
    return {
        "study": source.study,
        "participant_id": source.participant_id,
        "study_participant_id": source.study_participant_id,
        "session_id": source.session_id,
        "condition": source.condition,
        "relative_path": relative_path,
        "trial_number": trial.trial_number,
        "target_code": trial.target,
        "target_symbol": target_code_to_symbol(int(trial.target)),
        "archive_selected_symbol": target_code_to_symbol(int(trial.selected)),
        "archive_correct": bool(trial.correct),
        "n_flashes": int(selection.artifact_free.sum()),
        "n_flashes_dropped": int((~selection.artifact_free).sum()),
    }


def build_selection_posteriors(
    edf_path: Path, relative_path: str, decoder: ParticipantDecoder
) -> pd.DataFrame:
    """Return one row per eligible online selection with its 36-way neural posterior."""
    rows: list[dict[str, object]] = []
    for selection in iter_selection_epochs(edf_path, relative_path, resolve_epoching(ANALYSIS, None)):
        clean = selection.artifact_free
        scores = decoder.score_epochs(selection.epochs[clean])
        if not np.isfinite(scores).all():
            raise ValueError(f"non-finite decoder scores in {relative_path}")
        membership = selection.membership[selection.in_bounds][clean].astype(float)
        posterior = accumulate_evidence(membership, scores)
        rows.append(
            {**_selection_metadata(selection, relative_path), "p_neural": posterior.astype(float)}
        )
    return pd.DataFrame(rows)


def _score_flashes(decoder, selection: SelectionEpochs, relative_path: str) -> np.ndarray:
    """Score every in-bounds flash; flashes outside the posterior are scored in a separate call.

    The artefact-free flashes are scored in one call, exactly as build_selection_posteriors
    does, so a posterior rebuilt from the records matches it to the last bit for decoders whose
    output depends on batch composition. A flagged flash that cannot be scored gets NaN; it is
    never read by the posterior.
    """
    clean = selection.artifact_free
    scores = np.full(len(clean), np.nan)
    scores[clean] = decoder.score_epochs(selection.epochs[clean])
    if not np.isfinite(scores[clean]).all():
        raise ValueError(f"non-finite decoder scores in {relative_path}")
    if (~clean).any():
        flagged_scores = np.asarray(decoder.score_epochs(selection.epochs[~clean]), dtype=float)
        scores[~clean] = np.where(np.isfinite(flagged_scores), flagged_scores, np.nan)
    return scores


def build_selection_flash_records(
    edf_path: Path,
    relative_path: str,
    decoder,
    preprocessing: str = ANALYSIS,
    channels: tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """Return one row per eligible online selection with the decoder evidence of every flash.

    The rows are those of build_selection_posteriors (same key and metadata columns) plus
    per-flash lists in flash order: the decoder score, the symbols lit (bitmask, bit i =
    symbol i), the onset in seconds from the selection's first flash, the stimulus code, the
    sequence index (a sequence lights every symbol twice) and whether the flash enters the
    posterior. Under "analysis" every in-bounds flash is scored and the flag marks the
    artefact-free ones; under "online" (raw EEG, 0 to 0.8 s, no baseline, no rule, the given
    channels) every flag is True.
    """
    spec = resolve_epoching(preprocessing, channels)
    rows: list[dict[str, object]] = []
    for selection in iter_selection_epochs(edf_path, relative_path, spec, with_stimulus_code=True):
        scores = _score_flashes(decoder, selection, relative_path)
        in_bounds = selection.in_bounds
        onsets = selection.window_onsets
        sequence = sequence_index_from_membership(selection.membership)[in_bounds]
        rows.append(
            {
                **_selection_metadata(selection, relative_path),
                "flash_scores": scores.tolist(),
                "flash_masks": pack_membership(selection.membership[in_bounds]).tolist(),
                "flash_onset_s": (
                    (onsets[in_bounds] - onsets[0]) / selection.sampling_frequency
                ).tolist(),
                "stimulus_code": selection.stimulus_codes[in_bounds].tolist(),
                "sequence_index": sequence.tolist(),
                "artifact_free": selection.artifact_free.tolist(),
            }
        )
    return pd.DataFrame(rows)
