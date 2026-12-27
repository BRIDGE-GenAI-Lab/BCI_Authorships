"""What was still understood in the decoded messages, as judged by one of the authors and by a language model.

Three everyday messages of each participant were decoded in three ways (``reader_kit.py``): the EEG alone, the usual fusion
letter by letter, and the whole message at a low weight. Every different text with an error was read once by each rater, in
random order and without saying how it had been made (``reader_workbooks.py``). First question: does it read like a normal
message? Second question, with the right message beside it: is the meaning kept? Messages without an error count as kept.
The two raters are counted separately, because one is a person and the other a language model.

    python scripts/message_reading.py        reads results/inputs/message_reading.csv, writes the digest
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
for entry in (PROJECT, PROJECT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from authorship.provenance import code_provenance, environment, require_pinned_environment  # noqa: E402
from reader_kit import ANSWERS, kappa, rates  # noqa: E402
from run_stats import N_BOOTSTRAP, SEED  # noqa: E402

RATERS = ("author", "language_model")
NAME, TABLE = "message_reading_digest", PROJECT / "results" / "inputs" / "message_reading.csv"


def read(table, replicates=N_BOOTSTRAP, seed=SEED) -> dict:
    """The rates of each rater per way of decoding, and how often the two gave the same answer to a text."""
    exact, texts = table["came_out"] == table["wanted"], ["wanted", "came_out"]
    out = {"people": table["person"].nunique(), "messages": table["message"].nunique(), "raters": {}, "agreement": {}}
    for rater in RATERS:
        rows = table[["person", "message", "way"]].assign(exact=exact)
        for name, allowed in ANSWERS.items():
            given = table[f"{rater}_{name}"]
            if not given[~exact].isin(allowed).all():
                raise ValueError(f"{rater}_{name}: every text with an error needs one of {', '.join(allowed)}")
            if (given[exact] != "").any():
                raise ValueError(f"{rater}_{name}: a message without an error has an answer")
            if (table[~exact].groupby(texts)[f"{rater}_{name}"].nunique() > 1).any():
                raise ValueError(f"{rater}_{name}: the same text has two answers")
            rows[name] = given.where(~exact, "yes")
        out["raters"][rater] = {"ways": rates(rows, replicates, seed)}
    read_once = table[~exact].drop_duplicates(texts)
    for name in ANSWERS:
        a, b = (read_once[f"{rater}_{name}"].to_numpy() for rater in RATERS)
        out["agreement"][name] = {"items": len(read_once), "same_answer": float(100 * np.mean(a == b)), "kappa": kappa(a, b)}
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--replicates", type=int, default=N_BOOTSTRAP)
    parser.add_argument("--output", type=Path, default=PROJECT / "output" / f"{NAME}.json")
    parser.add_argument("--allow-unpinned", action="store_true")
    args = parser.parse_args(argv)
    pinned = require_pinned_environment(allow=args.allow_unpinned)
    table = pd.read_csv(TABLE, keep_default_na=False, comment="#")
    digest = {**read(table, args.replicates), "replicates": args.replicates, "seed": SEED, "pinned_environment": pinned, **code_provenance(), "environment": environment()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(digest, indent=1, sort_keys=True) + "\n")
    if args.output == PROJECT / "output" / f"{NAME}.json":
        shutil.copyfile(args.output, PROJECT / "results" / "digests" / f"{NAME}.json")
    print(json.dumps({r: {w: round(v["kept"]["estimate"], 1) for w, v in d["ways"].items()} for r, d in digest["raters"].items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
