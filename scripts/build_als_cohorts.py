"""Per-letter neural evidence for two further ALS cohorts recorded by other laboratories.

Second cohort: BNCI Horizon 2020 dataset 008-2014 (Riccio et al. 2013), eight people with ALS, 35 letters each, ten
repetitions of row and column flashes, eight electrodes, licence CC BY-NC-ND 4.0. A shrinkage linear discriminant is
trained on six of a person's seven words and scores the seventh. Stored: cumulative evidence for the six rows and six
columns after every repetition.

Third cohort: OpenNeuro ds007720 (BCI-FIT, Peters et al., version 1.0.0; 1.0.1 holds the same recordings), five people with ALS, dry electrodes, copy
spelling with single characters over several visits, licence CC0. The same discriminant is trained on the person's own
calibration recordings of the same visit, or the latest earlier one, and scores the copy-spelling runs. Stored: evidence for the 28
keys at every selection with one identifiable target.

    build_als_cohorts.py --second <folder with A01.mat ... A08.mat> --third <folder of ds007720>

Needs scipy, scikit-learn and (third cohort) mne. The recordings are not redistributed here; the evidence files are written to
``output/als_cohorts``. Files and folders are read, never changed.
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

PROJECT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT / "output" / "als_cohorts"
GRID = ("ABCDEF", "GHIJKL", "MNOPQR", "STUVWX", "YZ1234", "56789 ")
KEYS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + ["<", "_"]
NOT_EEG = {"TRG", "X1", "X2", "X3", "A1", "A2"}
BINS = 16  # mean amplitude in 16 bins, 0 to 800 ms after each flash


def discriminant():
    return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")


def binned(signal, onsets, edges):
    """(flashes, bins * channels) from (samples, channels)."""
    return np.stack([np.concatenate([signal[o + a:o + b].mean(0) for a, b in zip(edges[:-1], edges[1:])]) for o in onsets])


def second_cohort(folder: Path) -> dict:
    from scipy.io import loadmat

    sos = butter(4, [0.1, 20], "bandpass", fs=256, output="sos")
    edges = np.round(np.linspace(0, 205, BINS + 1)).astype(int)
    out = {"person": [], "row": [], "column": [], "evidence": []}
    for i in range(1, 9):
        data = loadmat(folder / f"A0{i}.mat")["data"][0, 0]
        code = data["y_stim"].ravel()
        onsets = np.flatnonzero((code != 0) & (np.r_[0, code[:-1]] != code))
        x = binned(sosfiltfilt(sos, data["X"], axis=0), onsets, edges).reshape(35, 120, -1)
        code, target = code[onsets].reshape(35, 120), (data["y"].ravel()[onsets] == 2).reshape(35, 120)
        word = np.repeat(np.arange(7), 5)
        for w in range(7):
            train, test = word != w, word == w
            model = discriminant().fit(x[train].reshape(-1, x.shape[2]), target[train].ravel())
            for letter in np.flatnonzero(test):
                evidence = np.zeros((10, 12))
                evidence[np.arange(120) // 12, code[letter] - 1] = model.decision_function(x[letter])
                row, column = sorted(set(code[letter][target[letter]].tolist()))
                for key, value in (("person", f"A0{i}"), ("row", row - 1), ("column", column - 7),
                                   ("evidence", evidence.cumsum(0))):
                    out[key].append(value)
    return {k: np.array(v) for k, v in out.items()}


def run_key(path: Path):
    m = re.search(r"sub-(\w+?)_ses-(\d+)_task-(Matrix|RSVP)(Calibration|CopyPhrase)_run-(\d+)", path.name)
    return m.group(1), int(m.group(2)), m.group(3), m.group(4), int(m.group(5))


def read_run(events: Path):
    """Channels, features, letters, target flags and onsets of one run; None for a run with previews or switch input."""
    import mne

    rows = list(csv.DictReader(events.open(encoding="utf-8-sig"), delimiter="\t"))
    preview = any(r["trial_type"].startswith(("inquiry_preview", "bcipy_key")) for r in rows)
    letters = [r for r in rows if r["trial_type"] in KEYS]
    marks = [r for r in rows if r["trial_type"] in ("target", "nontarget")]
    if [r["onset"] for r in letters] != [r["onset"] for r in marks]:
        raise ValueError(f"{events.name}: letters and target marks do not match")
    raw = mne.io.read_raw_brainvision(str(events).replace("_events.tsv", "_eeg.vhdr"), preload=True, verbose="ERROR")
    channels = [c for c in raw.ch_names if c not in NOT_EEG and not c.upper().startswith("TRIG")]
    rate = raw.info["sfreq"]
    signal = sosfiltfilt(butter(4, [1, 20], "bandpass", fs=rate, output="sos"), raw.get_data(picks=channels) * 1e6, axis=1).T
    edges = np.round(np.linspace(0, int(0.8 * rate), BINS + 1)).astype(int)
    onsets = np.array([int(float(r["sample"])) for r in letters])
    keep = onsets + edges[-1] <= len(signal)
    return {"channels": channels, "x": binned(signal, onsets[keep], edges).astype(np.float32), "preview": preview,
            "letter": np.array([r["trial_type"] for r in letters])[keep],
            "target": np.array([r["trial_type"] == "target" for r in marks])[keep],
            "onset": np.array([float(r["onset"]) for r in letters])[keep]}


def shared_channels(run, channels):
    index = [run["channels"].index(c) for c in channels]
    return run["x"].reshape(len(run["x"]), BINS, -1)[:, :, index].reshape(len(run["x"]), -1)


def third_cohort(folder: Path) -> dict:
    out, skipped = {"person": [], "visit": [], "target": [], "evidence": []}, []
    for person in ("P1", "P2", "P3", "P4", "P5"):
        files = sorted((f for f in folder.glob(f"sub-{person}/ses-*/eeg/*_events.tsv") if not f.name.startswith("._")), key=run_key)
        cache = {}
        for path in (f for f in files if run_key(f)[3] == "CopyPhrase"):
            _, visit, layout, _, _ = run_key(path)
            calibration = [f for f in files if run_key(f)[2:4] == (layout, "Calibration") and run_key(f)[1] <= visit]
            latest = max((run_key(f)[1] for f in calibration), default=None)
            calibration = [f for f in calibration if run_key(f)[1] == latest]
            try:
                run = read_run(path)
                if run["preview"] or not calibration:
                    skipped.append((path.name, "previews or switch input" if run["preview"] else "no calibration recording"))
                    continue
                for f in calibration:
                    cache.setdefault(f, None)
                    cache[f] = cache[f] or read_run(f)
            except (ValueError, OSError) as error:
                skipped.append((path.name, str(error)[:120]))
                continue
            train = [cache[f] for f in calibration]
            channels = [c for c in run["channels"] if all(c in t["channels"] for t in train)]
            y = np.concatenate([t["target"] for t in train])
            model = discriminant().fit(np.vstack([shared_channels(t, channels) for t in train]), y)
            score = model.decision_function(shared_channels(run, channels)) - np.log(y.sum() / (~y).sum())
            # a new inquiry starts after a gap of more than 1 s, a new selection after a gap of more than 6 s
            t = run["onset"]
            inquiry = np.r_[0, np.cumsum(np.diff(t) > 1)]
            first, last = (np.array([f(t[inquiry == i]) for i in range(inquiry[-1] + 1)]) for f in (np.min, np.max))
            selection = np.r_[0, np.cumsum(first[1:] - last[:-1] > 6)][inquiry]
            for k in range(selection[-1] + 1):
                now = selection == k
                target = set(run["letter"][now & run["target"]])
                if len(target) == 1 and "<" not in target:
                    evidence = np.zeros(len(KEYS))
                    np.add.at(evidence, [KEYS.index(c) for c in run["letter"][now]], score[now])
                    for key, value in (("person", person), ("visit", visit), ("target", KEYS.index(target.pop())), ("evidence", evidence)):
                        out[key].append(value)
        print(f"{person}: {out['person'].count(person)} selections", flush=True)
    for name, reason in skipped:
        print(f"  left out {name}: {reason}")
    return {k: np.array(v) for k, v in out.items()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--second", type=Path)
    parser.add_argument("--third", type=Path)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, folder, build in (("second", args.second, second_cohort), ("third", args.third, third_cohort)):
        if folder is not None:
            data = build(folder)
            np.savez_compressed(args.output / f"{name}.npz", **data)
            print(f"{name} cohort: {len(data['person'])} selections from {len(set(data['person']))} people")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
