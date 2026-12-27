"""Sheets for people who judge whether decoded messages keep their meaning, and the rates their answers give.

The everyday messages of the simulation (47 participants, first draw of the recordings) are typed again in three ways: the
EEG alone, full-weight fusion letter by letter, and the whole message at the low weight chosen in the other participants.
Every reader gets one sheet with the message the person wanted to write beside the message that came out, in random order
and without saying how it was made. Nobody reads the same message twice, and every version goes to two readers.
Messages without an error need no reader and count as kept.

    python scripts/reader_kit.py                    writes output/reader_kit/reader_1.csv ... and key.csv
    python scripts/reader_kit.py --score FOLDER     reads the filled sheets and the key

Readers fill in ``meaning_kept`` (yes, partly, no) and ``reads_normally`` (yes, no). The key stays with the organiser.
Intervals resample participants.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
for entry in (PROJECT, PROJECT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from authorship.speller_systems import interval  # noqa: E402
from run_stats import CLUSTER, N_BOOTSTRAP, SEED  # noqa: E402

WAYS = ("eeg_alone", "usual_fusion", "whole_text")
ANSWERS = {"meaning_kept": ("yes", "partly", "no"), "reads_normally": ("yes", "no")}
SHEET, FOLDER = ("item", "wanted", "came_out", *ANSWERS), PROJECT / "output" / "reader_kit"


def decoded_messages() -> pd.DataFrame:
    """One row per everyday message: the text wanted and the text that came out in each way."""
    from authorship.free_text import decode_messages, type_messages
    from authorship.grid import SYMBOLS
    from authorship.message_cells import exchange, stored_cells
    from authorship.ngram_language import NgramLanguage
    from authorship.speller_systems import halves
    from hidden_message import ORDER, recorded, study_temperatures

    table, q = recorded("swlda8")
    cells, letters = stored_cells("everyday", (0,), table), np.array(list(SYMBOLS), dtype=object)
    neural = exchange(q[cells.rows], cells.row_targets, cells.targets)
    language, (_, temperature) = NgramLanguage().contexts(ORDER), study_temperatures()
    stored = json.loads((PROJECT / "results" / "digests" / "hidden_message_digest.json").read_text())
    weights = {h: v["fixed"] for h, v in stored["choosing_the_weight"]["swlda8"]["learned_in_the_other_half"].items()}
    half = dict(zip(table[CLUSTER], halves(table)))
    typed = np.zeros(len(neural), int)

    def keep(rows, values, emitted):
        typed[rows] = emitted[0, 0]

    type_messages(neural[None], cells.targets, cells.messages, cells.person_code, np.ones((1, len(neural)), bool), language, np.array([1.0]) / temperature, per_letter=keep)
    whole = {h: decode_messages(neural, cells.targets, cells.messages, language, w / temperature)["text"] for h, w in weights.items()}
    text = lambda symbols, m: "".join(letters[symbols[m]]).replace("_", " ")  # noqa: E731
    return pd.DataFrame([{"person": cells.people[m[0]], "message": i, "target": text(cells.targets, m), "eeg_alone": text(neural.argmax(1), m),
                          "usual_fusion": text(typed, m), "whole_text": text(whole[half[cells.people[m[0]]]], m)} for i, m in enumerate(cells.messages)])


def sheets(messages, readers, per_person, seed) -> tuple[dict, pd.DataFrame]:
    """({reader: empty sheet}, key). ``readers`` is a multiple of three, so that every reader sees each message in one version."""
    if readers % len(WAYS):
        raise ValueError("the number of readers must be a multiple of three")
    rng = np.random.default_rng(seed)
    chosen = pd.concat([g.iloc[rng.permutation(len(g))[:per_person]] for _, g in messages.groupby("person", sort=True)])
    chosen = chosen.iloc[rng.permutation(len(chosen))].reset_index(drop=True)
    pages, key = {}, []
    for reader in range(1, readers + 1):
        way = [WAYS[(k + reader) % len(WAYS)] for k in range(len(chosen))]
        came_out = [row[w] for w, (_, row) in zip(way, chosen.iterrows())]
        page = pd.DataFrame({"reader": reader, "person": chosen["person"], "message": chosen["message"], "way": way, "wanted": chosen["target"], "came_out": came_out})
        wrong = np.flatnonzero((page["wanted"] != page["came_out"]).to_numpy())
        page["item"] = 0  # 0: the message came out without an error
        page.loc[rng.permutation(wrong), "item"] = np.arange(1, len(wrong) + 1)
        key.append(page[["reader", "item", "person", "message", "way"]])
        pages[reader] = page[page["item"] > 0].sort_values("item").reindex(columns=SHEET).reset_index(drop=True)
    return pages, pd.concat(key, ignore_index=True)


def kappa(a, b) -> float:
    kinds = sorted(set(a) | set(b))
    chance = sum(np.mean(a == k) * np.mean(b == k) for k in kinds)
    return 1.0 if chance == 1 else float((np.mean(a == b) - chance) / (1 - chance))


def rates(rows, replicates, seed) -> dict:
    """Rates per way of typing, weighted equally over participants. ``rows``: person, message, way, exact (came out without an error), and the two answers."""
    kept, normal = rows["meaning_kept"], rows["reads_normally"] == "yes"
    rows = rows.assign(without_error=rows["exact"], kept=kept == "yes", partly_kept=kept == "partly", lost=kept == "no", fluent_and_wrong=(kept == "no") & normal)
    outcomes = ["without_error", "kept", "partly_kept", "lost", "fluent_and_wrong"]
    people = sorted(rows["person"].unique())
    draws = np.random.default_rng(seed).integers(0, len(people), (replicates, len(people)))
    rate = {w: 100.0 * rows[rows["way"] == w].groupby("person")[outcomes].mean().reindex(people) for w in WAYS}
    out = {}
    for w in WAYS:
        out[w] = {k: interval(rate[w][k].mean(), rate[w][k].to_numpy()[draws].mean(1)) for k in outcomes}
        for other in WAYS[:WAYS.index(w)]:
            for k in outcomes:
                d = (rate[w][k] - rate[other][k]).to_numpy()
                out[w][k][f"minus_{other}"] = interval(d.mean(), d[draws].mean(1))
    return out


def scores(pages, key, replicates, seed) -> dict:
    """The rates of the filled sheets, and agreement of the two readers of each version."""
    filled = pd.concat([page.assign(reader=reader) for reader, page in pages.items()], ignore_index=True)
    for name, allowed in ANSWERS.items():
        filled[name] = filled[name].astype(str).str.strip().str.lower()
        if not filled[name].isin(allowed).all():
            raise ValueError(f"{name}: every line needs one of {', '.join(allowed)}")
    rows = key.merge(filled[["reader", "item", *ANSWERS]], on=["reader", "item"], how="left")
    rows["exact"] = rows["item"] == 0
    rows.loc[rows["exact"], list(ANSWERS)] = ["yes", "yes"]
    if rows[list(ANSWERS)].isna().to_numpy().any():
        raise ValueError("the key names lines that no sheet holds")
    out = {"people": rows["person"].nunique(), "messages": int(rows["message"].nunique()), "readers": int(rows["reader"].nunique()), "ways": rates(rows, replicates, seed), "agreement": {}}
    for name in ANSWERS:
        pairs = rows[~rows["exact"]].groupby(["message", "way"])[name].apply(list)
        pairs = np.array([p for p in pairs if len(p) == 2])
        if len(pairs):
            out["agreement"][name] = {"items": len(pairs), "same_answer": float(100 * np.mean(pairs[:, 0] == pairs[:, 1])), "kappa": kappa(pairs[:, 0], pairs[:, 1])}
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--readers", type=int, default=6)
    parser.add_argument("--per-person", type=int, default=3, help="messages of each participant")
    parser.add_argument("--score", type=Path, help="folder with the filled sheets and key.csv")
    parser.add_argument("--output", type=Path, default=FOLDER)
    args = parser.parse_args(argv)
    if args.score:
        key = pd.read_csv(args.score / "key.csv")
        pages = {r: pd.read_csv(args.score / f"reader_{r}.csv", keep_default_na=False) for r in sorted(key["reader"].unique())}
        print(json.dumps(scores(pages, key, N_BOOTSTRAP, SEED), indent=1))
        return 0
    messages = decoded_messages()
    pages, key = sheets(messages, args.readers, args.per_person, SEED)
    args.output.mkdir(parents=True, exist_ok=True)
    for reader, page in pages.items():
        page.to_csv(args.output / f"reader_{reader}.csv", index=False)
    key.to_csv(args.output / "key.csv", index=False)
    exact = {w: round(100 * float((messages[w] == messages["target"]).groupby(messages["person"]).mean().mean()), 2) for w in WAYS}
    print(f"{len(messages)} messages typed, without an error (%): {exact}; lines per reader: {[len(p) for p in pages.values()]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
