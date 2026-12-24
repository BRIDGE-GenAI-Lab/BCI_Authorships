"""What an error costs when people with ALS copy words online and must delete their errors.

Data: OpenNeuro ds007720 (CC0), five people with ALS who copied five-letter words with an EEG speller (matrix or
rapid serial presentation) over several visits. No language model is described: every selection starts from equal
probabilities. A wrong selection stayed in the text, and the participant then had to select the delete key before going on. A run
ended when the word was complete, after 10 selections, after five wrong ones in a row, or after 10 minutes. Ten runs fit the
third rule only if it counts the wrong letters standing at the end of the text, so it is read that way; from a right text the two
are the same. The release does not hold the selected symbols, but it marks the target of every flash, and the target tells what
the text looked like: a letter when it was right so far, the delete key when an error was in it.

``histories`` lists every sequence of right and wrong selections that fits the targets of a run and these rules. The targets often
fix how many selections of a run were right without fixing which, so every run adds the smallest and the largest number that its
histories allow. What lies between them is unknown; rates are given without it and with all of it right or all wrong. Compared are
letters selected while the text was right, the first attempt to delete an error and later attempts, also inside the same visit
and layout. Intervals resample the five participants, so they are coarse.

``--dataset FOLDER`` rebuilds ``results/inputs/copy_phrase_series.csv`` from the event files of the release.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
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
from authorship.speller_systems import interval  # noqa: E402
from phantom_audit import _json_safe  # noqa: E402
from run_stats import N_BOOTSTRAP, SEED  # noqa: E402

NAME, TABLE = "copy_phrase_digest.json", PROJECT / "results" / "inputs" / "copy_phrase_series.csv"
FIELDS = ("participant", "session", "layout", "run", "series", "target", "distinct_targets", "inquiries")
DELETE, SPACE, WORD, MOST, WRONG = "<", "_", 5, 10, 5
BETWEEN_INQUIRIES, LONGER = 1.0, 1.0  # seconds: a pause without a flash; between series it is about 2 s longer than the run's shortest pause
STATES = ("right so far", "after a deletion", "first deletion", "later deletion")
GROUPS = {**{s: (s,) for s in STATES}, "letter": STATES[:2], "deletion": STATES[2:]}
COMPLETE, FIVE, TEN, TIME = "word complete", "five wrong letters in the text", "10 selections", "time limit"


def series_of(onset, letters, is_target) -> list:
    """[(target, number of distinct targets, inquiries)] of the letter series in one recording."""
    onset, letters = np.asarray(onset, float), np.asarray(letters)
    gap = np.diff(onset)
    pauses = gap[gap > BETWEEN_INQUIRIES]
    between_series = pauses.min() + LONGER if len(pauses) else np.inf  # runs differ in speed, so each is split by its own pauses
    inquiry, series = (np.concatenate([[0], np.cumsum(gap > g)]) for g in (BETWEEN_INQUIRIES, between_series))
    out = []
    for k in range(series[-1] + 1):
        of = series == k
        targets = sorted(set(letters[of & is_target]))
        out.append(("|".join(targets), len(targets), len(set(inquiry[of]))))
    return out


def rebuild(folder: Path) -> None:
    """Write the table of letter series from the event files of the dataset."""
    rows, name = [], re.compile(r"sub-(\w+?)_ses-(\d+)_task-(Matrix|RSVP)CopyPhrase_run-(\d+)_events\.tsv")
    for path in sorted(folder.glob("sub-*/ses-*/eeg/sub-*CopyPhrase*_events.tsv")):
        person, session, layout, run = name.fullmatch(path.name).groups()
        with path.open(encoding="utf-8-sig") as handle:
            events = list(csv.DictReader(handle, delimiter="\t"))
        flashes = [e for e in events if re.fullmatch(r"[A-Z_<]", e["trial_type"])]
        marks = [e["trial_type"] == "target" for e in events if e["trial_type"] in ("target", "nontarget")]
        if len(marks) != len(flashes):
            raise ValueError(f"{path.name}: {len(flashes)} flashes and {len(marks)} marks")
        preview = any(e["trial_type"].startswith(("inquiry_preview", "bcipy_key")) for e in events)  # pauses for a key press hide the series
        found = [("", 0, 0)] if preview else series_of([e["onset"] for e in flashes], [e["trial_type"] for e in flashes], np.array(marks))
        rows += [(person, int(session), layout, int(run), k, *s) for k, s in enumerate(found)]
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    with TABLE.open("w", newline="") as handle:
        handle.write("# Letter series of the online copy-phrase runs in OpenNeuro ds007720 (CC0, doi:10.18112/openneuro.ds007720.v1.0.0), read from its event files "
                     "by scripts/copy_phrase_runs.py. A run with a preview before each inquiry has one row without a target.\n")
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(FIELDS)
        writer.writerows(sorted(rows))


def histories(targets) -> list:
    """Every (outcomes, letters typed, errors left, end) that fits the targets of one run; outcomes are True for a right selection.
    Histories that end the run by a rule are preferred to those that would need the time limit."""
    found, start = [], -1 if targets[0] == SPACE else 0

    def go(i, typed, errors, word, path):
        target = targets[i]
        if (target == DELETE) != (errors > 0) or (not errors and (word.get(typed, target) != target or (target == SPACE) != (typed == -1))):
            return
        word = word if errors else {**word, typed: target}
        options = [(True, typed, errors - 1), (False, typed, errors + 1)] if errors else [(True, typed + 1, 0), (False, typed, 1), (False, typed - 1, 0)]
        for right, now, left in options:  # with a right text, the last option is the delete key selected by mistake
            end = COMPLETE if now == WORD and not left else FIVE if left >= WRONG else TEN if i + 1 >= MOST else None
            if i == len(targets) - 1:
                found.append(((*path, right), now, left, end or TIME))
            elif not end:
                go(i + 1, now, left, word, (*path, right))

    go(0, start, 0, {}, ())  # the word to copy is the last of its phrase, so a space comes before it and none inside it
    ended = [f for f in found if f[3] != TIME]
    return ended or found


def read_run(targets) -> dict | None:
    """State of the text before every selection and its outcome (None where unknown); for every group of states the number of
    selections and the smallest and largest number of right ones; letters typed (smallest, largest) and how the run ended."""
    all_of = histories(targets)
    if not all_of:
        return None
    outcomes = [{h[0][i] for h in all_of} for i in range(len(targets))]
    state = []
    for i, t in enumerate(targets):
        after = i > 0 and targets[i - 1] == DELETE
        state.append(("later deletion" if after else "first deletion") if t == DELETE else "after a deletion" if after else "right so far")
    counts = {}
    for name, of in GROUPS.items():
        right = [sum(o for o, s in zip(h[0], state) if s in of) for h in all_of]
        counts[name] = (sum(s in of for s in state), min(right), max(right))
    letters = [max(h[1], 0) for h in all_of]
    return {"state": state, "outcome": [("right" if o.pop() else "wrong") if len(o) == 1 else None for o in outcomes], "counts": counts,
            "letters": (min(letters), max(letters)), "end": {h[3] for h in all_of}}


def tally(runs, group) -> dict:
    """Selections of one group of states over runs: right and wrong in every history, and unknown."""
    n, low, high = np.sum([r["counts"][group] for r in runs], 0) if len(runs) else (0, 0, 0)
    return {"selections": int(n), "right": int(low), "wrong": int(n - high), "unknown": int(high - low)}


def rate(t) -> float:
    known = t["right"] + t["wrong"]
    return t["right"] / known if known else float("nan")


def expected_selections(letter: float, deletion: float) -> float:
    """Selections per right letter when a wrong one must be deleted: accuracies for letters and for the delete key."""
    if letter >= 1:
        return 1.0
    if deletion <= 0.5:
        return float("inf")
    return (1 + (1 - letter) / (2 * deletion - 1)) / letter


def matched_difference(cells) -> float:
    """Accuracy of deletions minus letters, compared inside cells and averaged with Mantel-Haenszel weights.
    ``cells``: ((right, known) of deletions, (right, known) of letters) of every cell."""
    total = weight = 0.0
    for (d, nd), (k, nk) in cells:
        if nd and nk:
            w = nd * nk / (nd + nk)
            total, weight = total + w * (d / nd - k / nk), weight + w
    return total / weight if weight else float("nan")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dataset", type=Path, help="folder of OpenNeuro ds007720; rebuilds the table of letter series")
    parser.add_argument("--replicates", type=int, default=N_BOOTSTRAP)
    parser.add_argument("--output", type=Path, default=PROJECT / "output" / NAME)
    parser.add_argument("--allow-unpinned", action="store_true")
    args = parser.parse_args(argv)
    started, pinned = time.time(), require_pinned_environment(allow=args.allow_unpinned)
    if args.dataset:
        rebuild(args.dataset)
    with TABLE.open() as handle:
        rows = list(csv.DictReader(line for line in handle if not line.startswith("#")))
    runs = {}
    for r in rows:
        runs.setdefault((r["participant"], r["session"], r["layout"], r["run"]), []).append(r)
    clear = {k: [r["target"] for r in v] for k, v in runs.items() if all(r["distinct_targets"] == "1" for r in v)}
    read = {k: read_run(t) for k, t in clear.items()}
    used = {k: v for k, v in read.items() if v}
    people = np.unique([k[0] for k in used])
    of_person = {p: [v for k, v in used.items() if k[0] == p] for p in people}
    draws = np.random.default_rng(SEED).integers(0, len(people), (args.replicates, len(people)))
    groups = {}
    for name in GROUPS:
        whole, own = tally(list(used.values()), name), {p: tally(v, name) for p, v in of_person.items()}
        each = np.array([rate(own[p]) for p in people])
        groups[name] = {**whole, "pooled": rate(whole), "if_unknown_wrong": whole["right"] / whole["selections"], "if_unknown_right": (whole["right"] + whole["unknown"]) / whole["selections"],
                        "participants": {p: None if np.isnan(v) else float(v) for p, v in zip(people, each)}, "counts": {p: [t["right"], t["right"] + t["wrong"]] for p, t in own.items()},
                        "mean_of_participants": interval(np.nanmean(each), np.nanmean(each[draws], 1))}
    differences = {}
    for name, group in (("first_deletion_minus_letter", "first deletion"), ("any_deletion_minus_letter", "deletion")):
        cells = {}
        for k, v in used.items():
            cells.setdefault(k[:3], []).append(v)
        pairs = {k: tuple((t["right"], t["right"] + t["wrong"]) for t in (tally(v, group), tally(v, "letter"))) for k, v in cells.items()}
        own = np.array([rate(tally(of_person[p], group)) - rate(tally(of_person[p], "letter")) for p in people])
        inside = np.array([matched_difference([x for k, x in pairs.items() if k[0] == p]) for p in people])
        differences[name] = {"participants": dict(zip(people, own.tolist())), "mean_of_participants": interval(np.nanmean(own), np.nanmean(own[draws], 1)),
                             "same_visit_and_layout": dict(zip(people, inside.tolist())),
                             "same_visit_and_layout_mean": interval(np.nanmean(inside), np.nanmean(inside[draws], 1)),
                             "same_visit_and_layout_pooled": float(matched_difference(pairs.values()))}
    lengths = {}
    for t in clear.values():
        for k in re.findall(r"<+(?=[^<])", "".join(t)):
            lengths[str(len(k))] = lengths.get(str(len(k)), 0) + 1
    economy = {}
    for p in (*people, "all"):
        own = list(used.values()) if p == "all" else of_person[p]
        a, d = (rate(tally(own, g)) for g in ("letter", "deletion"))
        n, low, high = sum(len(v["state"]) for v in own), *(sum(v["letters"][i] for v in own) for i in (0, 1))
        economy[p] = {"runs": len(own), "words_complete": sum(v["end"] == {COMPLETE} for v in own), "selections": n, "letters": [low, high],
                      "selections_per_letter": [n / high if high else None, n / low if low else None], "expected_if_deletions_were_like_letters": expected_selections(a, a),
                      "letter_accuracy": a, "deletion_accuracy": d}
    digest = {"description": __doc__, "source": "OpenNeuro ds007720, CC0, doi:10.18112/openneuro.ds007720.v1.0.0", "participants": people.tolist(),
              "runs": {"all": len(runs), "one_target_in_every_series": len(clear), "explained": len(used)}, "series": len(rows), "selections": sum(len(v["state"]) for v in used.values()),
              "finished_deletions_by_attempts": lengths, "by_state": groups, "differences": differences, "economy": economy,
              "ended_with_five_wrong_letters": sum(v["end"] == {FIVE} for v in used.values()),
              "replicates": args.replicates, "seed": SEED, "pinned_environment": pinned, **code_provenance(), "environment": environment()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(_json_safe(digest), indent=1, sort_keys=True) + "\n")
    if args.output == PROJECT / "output" / NAME:
        shutil.copyfile(args.output, PROJECT / "results" / "digests" / NAME)
    print(f"wrote {args.output} in {time.time() - started:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
