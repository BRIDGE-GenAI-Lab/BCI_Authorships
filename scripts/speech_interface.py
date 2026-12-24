"""What the language models of a speech interface changed, and how often one person with ALS found its sentences right.

Data: Card et al., N Engl J Med 2024;391:609-618, Dryad doi:10.5061/dryad.dncjsxm85 (CC0): one man with ALS and an
intracortical speech interface. In cued sentences the release holds the cue, the phonemes read by the decoder alone and the
sentence shown after the language models. A word counts as read when all of its phonemes are right, so words that sound
alike pass. Words that only the shown sentence has right were rescued by the language models; words that only the decoder
had right were overturned. In conversation the release holds the participant's own rating of every sentence, not its text.
Intervals resample days; there is one participant.

``--dataset FOLDER`` rebuilds the two tables in ``results/inputs/`` from ``t15_copyTask.pkl`` and ``t15_personalUse.pkl``.
"""
from __future__ import annotations

import argparse
import csv
import json
import pickle
import shutil
import sys
import time
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
for entry in (PROJECT, PROJECT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from authorship.provenance import code_provenance, environment, require_pinned_environment  # noqa: E402
from phantom_audit import _json_safe  # noqa: E402
from run_stats import N_BOOTSTRAP, SEED  # noqa: E402

NAME, INPUTS = "speech_interface_digest.json", PROJECT / "results" / "inputs"
CUED, HOME = INPUTS / "speech_cued_sentences.csv", INPUTS / "speech_home_ratings.csv"
SOURCE = "Card et al. 2024, Dryad doi:10.5061/dryad.dncjsxm85 (CC0)"
COUNTS = ("words", "alone", "shown", "rescued", "overturned", "sentence_alone", "sentence_shown")
RATINGS, PAUSE = ("correct", "mostly correct", "incorrect"), "SIL"
PLAIN = {(m, n) for m in ("numpy.core.multiarray", "numpy._core.multiarray") for n in ("_reconstruct", "scalar")} | {
    (m, "_frombuffer") for m in ("numpy.core.numeric", "numpy._core.numeric")} | {("numpy", "ndarray"), ("numpy", "dtype"), ("_codecs", "encode")}


class PlainData(pickle.Unpickler):
    """Reads arrays, numbers, text and containers; refuses every other object."""

    def find_class(self, module, name):
        if (module, name) not in PLAIN:
            raise pickle.UnpicklingError(f"{module}.{name} is not plain data")
        return super().find_class(module, name)


def load(path: Path):
    with Path(path).open("rb") as handle:
        return PlainData(handle).load()


def words(sounds) -> list:
    """Words of a phoneme sequence, split at the pauses."""
    out = [[]]
    for sound in sounds:
        if sound == PAUSE:
            out.append([])
        else:
            out[-1].append(str(sound))
    return [tuple(w) for w in out if w]


def matched(cue, read) -> tuple[np.ndarray, int]:
    """Which words of the cue are in the best alignment with the words read, and the number of errors in it."""
    n, m = len(cue), len(read)
    cost = np.zeros((n + 1, m + 1), int)
    cost[:, 0], cost[0] = range(n + 1), range(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost[i, j] = min(cost[i - 1, j - 1] + (cue[i - 1] != read[j - 1]), cost[i - 1, j] + 1, cost[i, j - 1] + 1)
    right, i, j = np.zeros(n, bool), n, m
    while i and j:
        if cue[i - 1] == read[j - 1] and cost[i, j] == cost[i - 1, j - 1]:
            right[i - 1], i, j = True, i - 1, j - 1
        elif cost[i, j] == cost[i - 1, j - 1] + 1:
            i, j = i - 1, j - 1
        elif cost[i, j] == cost[i - 1, j] + 1:
            i -= 1
        else:
            j -= 1
    return right, int(cost[n, m])


def compare(cue, alone, shown) -> dict:
    """Counts of right words for one sentence: decoder alone, as shown, rescued and overturned."""
    cue = words(cue)
    (a, wrong_a), (b, wrong_b) = matched(cue, words(alone)), matched(cue, words(shown))
    return dict(zip(COUNTS, (len(cue), int(a.sum()), int(b.sum()), int((b & ~a).sum()), int((a & ~b).sum()), int(not wrong_a), int(not wrong_b))))


def write(path, note, fields, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        handle.write(f"# {note} Source: {SOURCE}. Written by scripts/speech_interface.py.\n")
        out = csv.writer(handle, lineterminator="\n")
        out.writerow(fields)
        out.writerows(rows)


def rebuild(folder: Path) -> None:
    cued, home = load(folder / "t15_copyTask.pkl"), load(folder / "t15_personalUse.pkl")["trialized_info"]
    rows = []
    for i in range(len(cued["cue_sentence"])):
        found = compare(*(cued[k][i] for k in ("cue_sentence_phonemes", "decoded_phonemes_raw", "decoded_sentence_phonemes")))
        exact = str(cued["cue_sentence"][i]).split() == str(cued["decoded_sentence"][i]).split()
        rows.append((int(cued["post_implant_day"][i]), int(cued["vocab_size"][i]), *found.values(), int(exact)))
    write(CUED, "Words of each cued sentence read by the decoder alone and as shown.", ("day", "vocabulary", *COUNTS, "exact_text"), rows)
    counts = {}
    for day, rating, n in zip(home["post_implant_day"], home["correctness_rating"], home["num_words"]):
        if str(rating) in RATINGS and int(n) > 0:
            counts[int(day), str(rating)] = counts.get((int(day), str(rating)), 0) + 1
    write(HOME, "Sentences in conversation by the participant's own rating.", ("day", "rating", "sentences"), [(*k, v) for k, v in sorted(counts.items())])


def share(part, whole, rng, replicates) -> dict:
    """A share of all units with a 95% interval that resamples days."""
    drawn = rng.integers(0, len(part), (replicates, len(part)))
    values = part[drawn].sum(1) / whole[drawn].sum(1)
    return {"estimate": float(part.sum() / whole.sum()), "ci_low": float(np.percentile(values, 2.5)), "ci_high": float(np.percentile(values, 97.5))}


def read(path) -> list:
    with path.open() as handle:
        return list(csv.DictReader(line for line in handle if not line.startswith("#")))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dataset", type=Path, help="folder with the two files of the release; rebuilds the input tables")
    parser.add_argument("--replicates", type=int, default=N_BOOTSTRAP)
    parser.add_argument("--output", type=Path, default=PROJECT / "output" / NAME)
    parser.add_argument("--allow-unpinned", action="store_true")
    args = parser.parse_args(argv)
    started, pinned = time.time(), require_pinned_environment(allow=args.allow_unpinned)
    if args.dataset:
        rebuild(args.dataset)
    cued, home, rng = read(CUED), read(HOME), np.random.default_rng(SEED)
    results = {}
    for vocabulary in sorted({r["vocabulary"] for r in cued}, key=int, reverse=True):
        rows = [r for r in cued if r["vocabulary"] == vocabulary]
        days = sorted({r["day"] for r in rows}, key=int)
        total = {k: np.array([sum(int(r[k]) for r in rows if r["day"] == d) for d in days], float) for k in (*COUNTS, "exact_text")}
        n = np.array([sum(r["day"] == d for r in rows) for d in days], float)
        results[vocabulary] = {"sentences": len(rows), "days": len(days), "words": int(total["words"].sum()),
                               "overturned_words": int(total["overturned"].sum()), "rescued_words": int(total["rescued"].sum()),
                               **{f"{k}_words" if k in ("alone", "shown") else k: share(total[k], total["words"], rng, args.replicates) for k in COUNTS[1:5]},
                               **{k: share(total[k], n, rng, args.replicates) for k in ("sentence_alone", "sentence_shown", "exact_text")}}
    days = sorted({r["day"] for r in home}, key=int)
    rated = {k: np.array([sum(int(r["sentences"]) for r in home if r["day"] == d and r["rating"] == k) for d in days], float) for k in RATINGS}
    every = sum(rated.values())
    conversation = {"sentences": int(every.sum()), "days": len(days), **{k.replace(" ", "_"): share(v, every, rng, args.replicates) for k, v in rated.items()}}
    digest = {"description": __doc__, "source": SOURCE, "cued": results, "conversation": conversation, "replicates": args.replicates, "seed": SEED,
              "pinned_environment": pinned, **code_provenance(), "environment": environment()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(_json_safe(digest), indent=1, sort_keys=True) + "\n")
    if args.output == PROJECT / "output" / NAME:
        shutil.copyfile(args.output, PROJECT / "results" / "digests" / NAME)
    print(f"wrote {args.output} in {time.time() - started:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
