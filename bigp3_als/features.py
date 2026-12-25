"""Events and epochs of the calibration phase of bigP3BCI recordings."""

from __future__ import annotations

from pathlib import Path

import mne
import numpy as np
from scipy.signal import butter, sosfiltfilt

from bigp3_als.edf import SHARED_EEG_CHANNELS


EPOCH_START_SECONDS = -0.2
EPOCH_END_SECONDS = 0.8
BANDPASS_HZ = (0.5, 30.0)
ARTIFACT_THRESHOLD_UV = 150.0
MIN_TARGET_EPOCHS = 10
MIN_NONTARGET_EPOCHS = 40


def select_calibration_events(
    stimulus_begin: np.ndarray, phase: np.ndarray, stimulus_type: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return phase-2 rising stimulus onsets and their target/non-target labels."""
    stimulus = np.rint(np.asarray(stimulus_begin)).astype(int)
    phase_values = np.rint(np.asarray(phase)).astype(int)
    labels = np.rint(np.asarray(stimulus_type)).astype(int)
    if not (len(stimulus) == len(phase_values) == len(labels)):
        raise ValueError("calibration state streams have unequal lengths")
    rising = (stimulus == 1) & np.r_[True, stimulus[:-1] != 1]
    samples = np.flatnonzero(rising & (phase_values == 2))
    event_labels = labels[samples]
    valid = np.isin(event_labels, [0, 1])
    return samples[valid], event_labels[valid]


DECIMATION_FACTOR = 4


def minimum_sampling_frequency(decimation_factor: int = DECIMATION_FACTOR) -> float:
    """Return the lowest sampling frequency at which decimation still spans the passband.

    Decimating by n leaves a Nyquist frequency of sampling_frequency / n / 2, which has to stay at
    or above the upper bandpass edge for the retained band to survive.
    """
    if decimation_factor < 1:
        raise ValueError("decimation factor must be at least 1")
    return 2.0 * BANDPASS_HZ[1] * decimation_factor


def _bandpass(data: np.ndarray, sampling_frequency: float) -> np.ndarray:
    sos = butter(4, list(BANDPASS_HZ), btype="bandpass", fs=sampling_frequency, output="sos")
    return sosfiltfilt(sos, data, axis=-1)


def _extract_file_epochs(edf_path: Path) -> tuple[np.ndarray, np.ndarray, float, int]:
    raw = mne.io.read_raw_edf(edf_path, preload=False, verbose="ERROR")
    required = set(SHARED_EEG_CHANNELS) | {"StimulusBegin", "StimulusType", "PhaseInSequence"}
    missing = sorted(required - set(raw.ch_names))
    if missing:
        raise ValueError(f"missing calibration channels in {edf_path}: {', '.join(missing)}")
    sampling_frequency = float(raw.info["sfreq"])
    required_rate = minimum_sampling_frequency()
    if sampling_frequency < required_rate:
        raise ValueError(
            f"sampling frequency {sampling_frequency:g} Hz in {edf_path} is below the "
            f"{required_rate:g} Hz required to decimate by {DECIMATION_FACTOR} without folding "
            f"the {BANDPASS_HZ[1]:g} Hz passband"
        )
    eeg = _bandpass(raw.get_data(picks=list(SHARED_EEG_CHANNELS)), sampling_frequency)
    stimulus_begin, stimulus_type, phase = raw.get_data(
        picks=["StimulusBegin", "StimulusType", "PhaseInSequence"]
    )
    samples, labels = select_calibration_events(stimulus_begin, phase, stimulus_type)
    pre_samples = round(-EPOCH_START_SECONDS * sampling_frequency)
    post_samples = round(EPOCH_END_SECONDS * sampling_frequency)
    valid = (samples >= pre_samples) & (samples + post_samples <= eeg.shape[1])
    samples, labels = samples[valid], labels[valid]
    epochs = np.stack([eeg[:, sample - pre_samples : sample + post_samples] for sample in samples])
    epochs = epochs - epochs[:, :, :pre_samples].mean(axis=2, keepdims=True)
    n_pre_artifact = int(len(labels))
    artifact_free = np.max(np.abs(epochs), axis=(1, 2)) * 1e6 <= ARTIFACT_THRESHOLD_UV
    return epochs[artifact_free], labels[artifact_free], sampling_frequency, n_pre_artifact
