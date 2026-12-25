"""Scores of the letters of every session's calibration phase, each by a decoder that never saw the letter's word.

A P300 session starts with a calibration phase: words that the user is told to copy, whose letters are therefore known. The
study's decoders are fitted on it. Here every decoder is fitted again with some of the words left out (one recording holds
one word; up to five folds, words alternating by file name) and scores the flashes of the words that were left out. The scores
show how certain the decoder is about letters it has not seen, with no letter of the test phase and nothing beyond the routine
setup, so a temperature can be fitted on them (``calibration_sources.py``).

Decoders, epochs and training flashes are those of the main analysis: one SWLDA classifier per session and condition
(``build_flash_evidence.calibration_assignments``), with score densities from the training flashes as online; one logistic, xDAWN
or EEGNet decoder per session on the flashes without an artefact. If SWLDA selects no feature on its eight channels, it is
fitted on the 16 shared ones. Sessions without a calibration phase of their own are left out. A letter counts if at least two of
its flashes have no artefact, the rule of the test phase.

Writes output/intermediate/calibration_<decoder>.parquet, one row per letter with the flash columns of
flash_<decoder>.parquet. ``pool`` averages the flash scores of logistic, xDAWN and EEGNet. Finished sessions are kept in
``--parts``, so that a run that was stopped goes on where it ended.
"""
from __future__ import annotations

import os

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_variable] = "1"  # as in the main decoders; workers inherit it

import argparse
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import mne
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
for entry in (PROJECT, PROJECT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from build_flash_evidence import calibration_assignments, plan_sessions  # noqa: E402
from build_analysis_frame import CACHE_ROOT, OUTPUT  # noqa: E402
from bigp3_als.edf import SHARED_EEG_CHANNELS, parse_source_path  # noqa: E402
from bigp3_als.features import (ARTIFACT_THRESHOLD_UV, EPOCH_END_SECONDS, EPOCH_START_SECONDS, _bandpass,  # noqa: E402
                                _extract_file_epochs)

from authorship.decoder import _build_model, _epoch_features  # noqa: E402
from authorship.flashes import pack_membership, sequence_index_from_membership  # noqa: E402
from authorship.grid import FLASH_CHANNELS, SYMBOLS, symbol_index, target_code_to_symbol  # noqa: E402
from authorship.neural_posterior import ONLINE, _baseline_corrected, _stack_epochs, resolve_epoching  # noqa: E402
from authorship.strong_decoders import _fit_model, resample_epochs  # noqa: E402
from authorship.swlda import (MICROVOLTS_PER_VOLT, ONLINE_CHANNELS, NoFeatureSelected, ScoreKDE, bci2000_features,  # noqa: E402
                              calibration_flash_epochs, stepwise_fit)

SHARED = tuple(SHARED_EEG_CHANNELS)
CHANNELS = {"swlda8": ONLINE_CHANNELS, "swlda16": SHARED}
MEMBERS = ("logistic", "xdawn_riemann", "eegnet")
DECODERS = (*CHANNELS, *MEMBERS)
FOLDS = 5


@dataclass
class Letter:
    file: str
    word: str
    position: int
    target: int
    epochs: np.ndarray
    member: np.ndarray
    onset: np.ndarray  # seconds from the letter's first flash
    sequence: np.ndarray
    artifact_free: np.ndarray


def phase2_runs(phase) -> list:
    """(first sample, first sample after) of every stretch of stimulation."""
    on = np.r_[False, np.rint(np.asarray(phase)).astype(int) == 2, False].astype(int)
    return list(zip(np.flatnonzero(np.diff(on) == 1).tolist(), np.flatnonzero(np.diff(on) == -1).tolist()))


def folds_of(files, k: int = FOLDS) -> dict:
    """Fold of every recording; one recording holds one word."""
    names = sorted(set(files))
    if len(names) < 2:
        raise ValueError("a word can only be left out if there is another one")
    return {name: i % min(k, len(names)) for i, name in enumerate(names)}


def letters_of(path: Path, decoder: str) -> list:
    """The letters of one calibration recording, cut as the decoder's test flashes are (SWLDA: raw, all shared channels)."""
    raw = mne.io.read_raw_edf(path, preload=False, verbose="ERROR")
    rate = float(raw.info["sfreq"])
    volts = raw.get_data(picks=list(SHARED))
    filtered = _bandpass(volts, rate)
    phase, begin, target = (np.rint(raw.get_data(picks=[n])[0]).astype(int) for n in ("PhaseInSequence", "StimulusBegin", "CurrentTarget"))
    member = np.rint(raw.get_data(picks=list(FLASH_CHANNELS))).astype(int)
    rising = (begin == 1) & np.r_[True, begin[:-1] != 1]
    before, after = round(-EPOCH_START_SECONDS * rate), round(EPOCH_END_SECONDS * rate)
    runs, found = phase2_runs(phase), []
    symbols = [target_code_to_symbol(int(target[a:b][target[a:b] != 0][-1])) for a, b in runs]
    for position, (a, b) in enumerate(runs):
        onsets = np.flatnonzero(rising[a:b]) + a
        usable = (onsets >= before) & (onsets + after <= filtered.shape[1])
        if not usable.any():
            continue
        epochs = _baseline_corrected(filtered, onsets[usable], before, after)
        clean = np.max(np.abs(epochs), axis=(1, 2)) * 1e6 <= ARTIFACT_THRESHOLD_UV
        if clean.sum() < 2:
            continue
        if decoder in CHANNELS:
            usable = onsets + after <= volts.shape[1]
            epochs, clean = _stack_epochs(volts, onsets[usable], 0, after), np.ones(int(usable.sum()), bool)
        lit = member[:, onsets].T
        found.append(Letter(path.name, "".join(symbols), position, symbol_index(symbols[position]), epochs, lit[usable], (onsets[usable] - onsets[0]) / rate,
                            sequence_index_from_membership(lit)[usable], clean))
    return found


def fitted(decoder: str, epochs, labels, groups, rate: float):
    """The study's decoder fitted on these calibration flashes: a function from epochs to flash scores."""
    if decoder in CHANNELS:
        def swlda(channels):
            at = [SHARED.index(c) for c in channels]
            features = lambda e: bci2000_features(e[:, at] * MICROVOLTS_PER_VOLT)  # noqa: E731
            x = features(epochs)
            model = stepwise_fit(x, np.where(labels == 1, 1.0, -1.0))
            if not model.selected:
                raise NoFeatureSelected("stepwise regression selected no feature")
            own = model.linear_score(x)
            density = ScoreKDE(own[labels == 1], own[labels == 0])
            return lambda e: density.log_likelihood_ratio(model.linear_score(features(e)))
        try:
            return swlda(CHANNELS[decoder])
        except NoFeatureSelected:
            return swlda(SHARED)
    if decoder == "logistic":
        model = _build_model("logistic").fit(_epoch_features(epochs), labels)
        return lambda e: model.decision_function(_epoch_features(e))
    model = _fit_model(decoder, resample_epochs(epochs, rate), labels, groups)
    return lambda e: model.decision_function(resample_epochs(e, rate))


def training_flashes(path: Path, decoder: str):
    """(epochs, labels, sampling rate) of one recording, the flashes that the main analysis fits its decoder on."""
    if decoder in CHANNELS:
        return calibration_flash_epochs(path, resolve_epoching(ONLINE, SHARED))
    epochs, labels, rate, _ = _extract_file_epochs(path)
    return epochs, labels.astype(int), rate


def left_out_scores(fit, letters, flashes, fold_of) -> list:
    """Scores of every letter's flashes (NaN with an artefact) by a decoder fitted on the words of the other folds.

    ``fit(epochs, labels, files)`` returns a function from epochs to scores; ``flashes`` is {file: (epochs, labels)}."""
    out = [np.full(len(x.artifact_free), np.nan) for x in letters]
    for fold in sorted({fold_of[x.file] for x in letters}):
        train = [f for f in sorted(flashes) if fold_of[f] != fold and len(flashes[f][1])]
        score = fit(np.concatenate([flashes[f][0] for f in train]), np.concatenate([flashes[f][1] for f in train]),
                    np.concatenate([np.full(len(flashes[f][1]), f) for f in train]))
        for x, own in zip(letters, out):
            if fold_of[x.file] == fold:
                own[x.artifact_free] = score(x.epochs[x.artifact_free])
    return out


def jobs(decoder: str) -> list:
    """(session, calibration files, conditions of the test phase that the fit serves); one job per fit of the main analysis."""
    out = []
    for key, train, borrowed, test in plan_sessions()[0]:
        if borrowed:
            continue
        if decoder in CHANNELS:
            out += [(key, a.train_paths, a.conditions) for a in calibration_assignments(train, False, test, True)]
        else:
            out.append((key, train, tuple(sorted({p.parent.name for p in test}))))
    return out


def run(job, decoder: str, part: Path) -> int:
    (key, files, conditions), rows = job, []
    flashes, rates = {}, []
    for path in files:
        epochs, labels, rate = training_flashes(path, decoder)
        flashes[path.name] = (epochs, labels)
        rates.append(rate)
    letters = [x for path in files for x in letters_of(path, decoder)]
    scores = left_out_scores(lambda e, y, g: fitted(decoder, e, y, g, float(np.mean(rates))), letters, flashes, folds_of(flashes))
    source = parse_source_path(files[0].relative_to(CACHE_ROOT).as_posix())
    for x, own in zip(letters, scores):
        rows.append({"study": key[0], "participant_id": key[1], "study_participant_id": source.study_participant_id, "session_id": key[2],
                     "conditions": "+".join(conditions), "file": x.file, "word": x.word, "position": x.position, "target_symbol": SYMBOLS[x.target],
                     "flash_scores": own.tolist(), "flash_masks": pack_membership(x.member).tolist(), "flash_onset_s": x.onset.tolist(),
                     "sequence_index": x.sequence.tolist(), "artifact_free": x.artifact_free.tolist()})
    unfinished = part.with_suffix(".unfinished")
    pd.DataFrame(rows).to_parquet(unfinished, index=False)
    unfinished.replace(part)
    return len(rows)


def pooled(frames) -> pd.DataFrame:
    """The mean of the decoders' scores of every flash."""
    first, same = frames[0], ["study_participant_id", "session_id", "file", "position"]
    for other in frames[1:]:
        if not other[same].equals(first[same]) or any(not np.array_equal(a, b) for a, b in zip(first["flash_masks"], other["flash_masks"])):
            raise ValueError("the decoders do not hold the same letters and flashes")
    out = first.copy()
    out["flash_scores"] = [np.mean([np.asarray(f["flash_scores"].iloc[i], float) for f in frames], 0).tolist() for i in range(len(first))]
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--decoder", required=True, choices=(*DECODERS, "pool"))
    parser.add_argument("--parts", type=Path, required=True, help="folder for finished sessions")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args(argv)
    started, target = time.time(), OUTPUT / f"calibration_{args.decoder}.parquet"
    if args.decoder == "pool":
        table = pooled([pd.read_parquet(OUTPUT / f"calibration_{m}.parquet") for m in MEMBERS])
    else:
        todo, folder = jobs(args.decoder), args.parts / args.decoder
        folder.mkdir(parents=True, exist_ok=True)
        parts = [folder / f"{i:03d}.parquet" for i in range(len(todo))]
        waiting = [i for i, p in enumerate(parts) if not p.exists()]
        with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as workers:
            running = {workers.submit(run, todo[i], args.decoder, parts[i]): i for i in waiting}
            for done, job in enumerate(as_completed(running), 1):
                job.result()
                if done % 10 == 0 or done == len(waiting):
                    print(f"  {args.decoder}: {done} of {len(waiting)} fits, {time.time() - started:.0f} s", flush=True)
        table = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    table.to_parquet(target, index=False)
    print(f"{args.decoder}: {len(table)} letters of {table['study_participant_id'].nunique()} people in {time.time() - started:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
