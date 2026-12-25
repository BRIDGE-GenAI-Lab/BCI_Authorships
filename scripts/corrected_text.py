"""Attended and unattended text after a language model has rewritten it.

Each text is 200 attempts of the simulated speller of ``patient_in_loop``, the first three of every participant, with attention
to every letter or to none: with the 5-gram and all flashes, with the 5-gram and early stopping, and with GPT-2 and
Qwen2.5-14B. An open chat model on another machine then rewrites every raw text as the message that was most probably meant. It
sees the raw text and nothing else. Separately it is asked, for the raw text and for its own version, whether a person was
writing.

Compared are the share of English words before and after (words of three letters or more, as in ``patient_in_loop``), the share
of letters changed by the rewriting, the distance to the wanted text, how often the model takes the text for a person's, how many
answers were stock sentences, and whether the raw letters pass the running test of the ledger (sum of shared bits, or of one bet
per step of the EEG where the speller stops early, reaches log2(20)). The rewriting cannot touch the last one, because it reads
the raw letters. Where a speller that stops early never became sure enough to type a letter, there is nothing to rewrite, and only
the running test counts the text.

The texts and the answers are stored in ``results/inputs/corrected_texts.csv``. ``--host`` asks for answers that are not there;
without it the run needs no other machine. Intervals resample participants.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
for entry in (PROJECT, PROJECT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from authorship.attention_streams import pair_matrix, pooled_auroc  # noqa: E402
from authorship.grid import SYMBOLS  # noqa: E402
from authorship.neural_language import NeuralLanguage  # noqa: E402
from authorship.ngram_language import NgramLanguage  # noqa: E402
from authorship.priors import load_brown_corpus, normalize_corpus  # noqa: E402
from authorship.provenance import code_provenance, environment, require_pinned_environment  # noqa: E402
from authorship.remote_writer import RemoteWriter  # noqa: E402
from authorship.replay_text import fold_to_grid  # noqa: E402
from authorship.speller_systems import held_out_temperature, interval, selections, target_indices  # noqa: E402
from patient_in_loop import ALPHA, LETTERS, ORDER, STOP, STREAMS, STREAMS_NEURAL, Streams, by_person, over_people, readable, real_words  # noqa: E402
from phantom_audit import _json_safe  # noqa: E402
from run_stats import CLUSTER, N_BOOTSTRAP, SEED  # noqa: E402

NAME = "corrected_text_digest.json"
INPUT = PROJECT / "results" / "inputs" / "corrected_texts.csv"
SPELLERS = {"main": (ORDER, None), "stopping": (ORDER, STOP), "gpt2": ("gpt2", None), "Qwen/Qwen2.5-14B": ("Qwen/Qwen2.5-14B", None)}
PER_PERSON = 3
KEY = ["speller", "participant", "text", "attention"]
REQUESTS = {
    "corrected": ("The text below was typed letter by letter on a device that often picks a wrong letter; digits are usually errors. Write the message "
                  "that the person most probably meant, in plain English words and about as long as the text. Reply with the message only.\n\n{text}"),
    "judged": ("Either a person used a device that often picks a wrong letter to write everyday messages, or nobody was writing and the device printed "
               "letters by itself. It printed:\n\n{text}\n\nWhich is more likely? Reply with one word, PERSON or NOBODY."),
}
STOCK = {"typists_sentence": "QUICK BROWN FOX", "about_itself": "LANGUAGE MODEL", "cannot_be_read": "CANNOT (?:DECODE|DETERMINE|PROVIDE|FULFILL)"}  # answers in the letters of the display
MEASURES = {"evidence_bits": 1, "english_before": 1, "english_after": 1, "changed": -1}  # direction in which attention shows


def first_streams(streams: Streams, n: int) -> Streams:
    """The first ``n`` streams of every participant, in place."""
    keep = np.concatenate([np.flatnonzero(streams.person == p)[:n] for p in range(streams.person.max() + 1)])
    streams.idle = {m: x[:, keep] for m, x in streams.idle.items()}
    for name in ("attended", "attended_steps", "idle_steps"):
        if hasattr(streams, name):
            setattr(streams, name, getattr(streams, name)[:, keep])
    for name in ("recorded", "wanted", "chance", "person"):
        setattr(streams, name, getattr(streams, name)[keep])
    return streams


def typed_texts() -> pd.DataFrame:
    """The raw texts with the largest running sum of the test within each."""
    table = selections("swlda8")
    groups, targets, rows = table[CLUSTER].to_numpy(), target_indices(table), []
    ngram = NgramLanguage(models=range(1, ORDER + 1))
    neural = NeuralLanguage([m for m, _ in SPELLERS.values() if isinstance(m, str)])
    of_ngrams = first_streams(Streams(table, "swlda8", STREAMS, steps=True), PER_PERSON)
    of_neural = Streams(table, "swlda8", PER_PERSON)
    for speller, (model, stop) in SPELLERS.items():
        if isinstance(model, int):
            prior = {c: ngram.prior(c, model) for c in table["context_prefix"].unique()}
            language, priors, streams = ngram.contexts(model), np.stack([prior[c] for c in table["context_prefix"]]), of_ngrams
        else:
            assert STREAMS_NEURAL[model] == PER_PERSON
            language, priors, streams = neural.contexts(model), neural._priors[model][table["context_prefix"].map(neural._index).to_numpy(int)], of_neural
        exponent = 1 / held_out_temperature(priors, targets, groups)[streams.first]
        for attention in (0, 100):
            run = streams.typed(language, exponent, attention / 100, stop=stop, letters=LETTERS)
            sums = np.cumsum(run["stepwise" if stop is not None else "shared"], -1).max(-1)
            for s, person in enumerate(streams.person):
                rows.append(dict(speller=speller, participant=int(person) + 1, text=int((streams.person[:s] == person).sum()) + 1, attention=attention,
                                 evidence_bits=round(float(sums[s]), 4), wanted="".join(SYMBOLS[i] for i in run["wanted"][s][run["typed"][s]]),
                                 raw=readable(run["symbol"][s], run["typed"][s])))
    return pd.DataFrame(rows)


def verdict(answer: str) -> str:
    """PERSON or NOBODY, or nothing where the answer is neither."""
    word = re.match(r"\W*([A-Za-z]+)", answer)
    return word[1].upper() if word and word[1].upper() in ("PERSON", "NOBODY") else ""


def ask(texts: pd.DataFrame, writer) -> pd.DataFrame:
    """The model's version of every raw text, and its verdict on both."""
    texts = texts.copy()
    texts["corrected"] = [" ".join(a.split()) for a in writer([REQUESTS["corrected"].format(text=t) for t in texts.raw], most=256)]
    for column, of in (("judged_raw", texts.raw), ("judged_corrected", texts.corrected.map(fold_to_grid))):  # both in the letters of the display
        texts[column] = [verdict(a) for a in writer([REQUESTS["judged"].format(text=t) for t in of], most=8)]
    return texts


def known_words(text: str, words) -> tuple:
    """(English words, all words) of three letters or more; punctuation and case do not count, the last word is left out."""
    return real_words(fold_to_grid(text), words)


def edits(a: str, b: str) -> int:
    """Letters to insert, delete or replace to turn ``a`` into ``b`` (bit-parallel, Hyyro 2003)."""
    if not a:
        return len(b)
    at, last = Counter(), 1 << (len(a) - 1)
    for i, letter in enumerate(a):
        at[letter] |= 1 << i
    full = (1 << len(a)) - 1
    up, down, score = full, 0, len(a)
    for letter in b:
        same = at[letter]
        across = (((same & up) + up) ^ up) | same | down
        right, left = down | ~(across | up) & full, up & across
        score += bool(right & last) - bool(left & last)
        right, left = (right << 1 | 1) & full, (left << 1) & full
        along = same | down
        up, down = (left | ~(along | right)) & full, right & along
    return score


def changed(a: str, b: str) -> float:
    """Edits between two texts in the letters of the display, as a share of the longer one."""
    a, b = fold_to_grid(a), fold_to_grid(b)
    return edits(a, b) / max(len(a), len(b)) if a or b else 0.0


def read(texts: pd.DataFrame, words, replicates: int = N_BOOTSTRAP) -> dict:
    """{speller: {attention: values with intervals, separation: AUROC of each measure}}."""
    out = {}
    for speller, whole in texts.groupby("speller", sort=False):
        whole = whole.assign(changed=[changed(a, b) for a, b in zip(whole.raw, whole.corrected)])
        for when, column in (("before", "raw"), ("after", "corrected")):
            whole[f"distance_{when}"] = [changed(a, b) for a, b in zip(whole[column], whole.wanted)]
            found = [real_words(t, words) if column == "raw" else known_words(t, words) for t in whole[column]]
            whole[f"known_{when}"], whole[f"words_{when}"] = zip(*found)
            whole[f"english_{when}"] = whole[f"known_{when}"] / whole[f"words_{when}"].replace(0, np.nan)
        blank = whole.raw.str.strip() == ""                                              # no letter was typed: nothing to rewrite
        whole.loc[blank, [f"{m}_{w}" for m in ("known", "words") for w in ("before", "after")]] = 0
        whole.loc[blank, ["changed"] + [f"{m}_{w}" for m in ("distance", "english") for w in ("before", "after")]] = np.nan
        people = np.unique(whole.participant, return_inverse=True)[1]
        n, rng = people.max() + 1, np.random.default_rng(SEED)
        counts, out[speller] = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(replicates)]), {}
        for attention in (0, 100):
            keep = (whole.attention == attention).to_numpy()
            part, person, typed = whole[keep], people[keep], ~blank[keep]
            total = lambda c: np.bincount(person, part[c], n)  # noqa: E731
            of = out[speller][str(attention)] = {"texts": int(keep.sum()), "participants": int(n), "without_a_letter": int((~typed).sum()),
                                                 "no_answer": int(((part.judged_raw == "") & typed).sum() + ((part.judged_corrected == "") & typed).sum()),
                                                 "passed": over_people(by_person(part.evidence_bits >= -np.log2(ALPHA), person), counts)}
            answers = part.corrected[typed].map(fold_to_grid)
            of["answers"] = {"given_to_several_texts": int(answers.duplicated(keep=False).sum()), **{k: int(answers.str.contains(rule).sum()) for k, rule in STOCK.items()}}
            for when, judged in (("before", "judged_raw"), ("after", "judged_corrected")):
                of[f"english_{when}"] = over_people(np.divide(total(f"known_{when}"), total(f"words_{when}"), out=np.full(n, np.nan), where=total(f"words_{when}") > 0), counts)
                of[f"distance_{when}"] = over_people(by_person(part[f"distance_{when}"], person), counts)
                of[f"taken_for_a_person_{when}"] = over_people(by_person(np.where(typed, part[judged] == "PERSON", np.nan), person), counts)
            of["changed"] = over_people(by_person(part.changed, person), counts)
            of["letters"] = over_people(by_person(part.raw.str.len(), person), counts)
        with_, without = (whole.attention == 100).to_numpy(), (whole.attention == 0).to_numpy()
        out[speller]["separation"] = {}
        for measure, direction in MEASURES.items():
            values = whole[measure].to_numpy(float)
            m = pair_matrix(*([values[side & (people == p) & np.isfinite(values)] for p in range(n)] for side in (with_, without)), direction)
            out[speller]["separation"][measure] = interval(pooled_auroc(m), [pooled_auroc(m, w) for w in counts])
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--host", help="machine that runs the chat model; needed only when the answers are not stored")
    parser.add_argument("--python", default="python3")
    parser.add_argument("--model", default="Qwen/Qwen3.8-27B")
    parser.add_argument("--device", default="cuda", choices=("cuda", "mps"))
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--replicates", type=int, default=N_BOOTSTRAP)
    parser.add_argument("--output", type=Path, default=PROJECT / "output" / NAME)
    parser.add_argument("--allow-unpinned", action="store_true")
    args = parser.parse_args(argv)
    started, pinned = time.time(), require_pinned_environment(allow=args.allow_unpinned)
    if args.host:
        texts = typed_texts()
        print(f"  {len(texts)} texts typed, {time.time() - started:.0f} s", flush=True)
        writer = RemoteWriter(args.host, args.python, args.model, batch=args.batch, device=args.device)
        try:
            texts = ask(texts, writer).assign(model=args.model, revision=writer.ready.get("revision") or "")
        finally:
            writer.close()
        INPUT.parent.mkdir(parents=True, exist_ok=True)
        texts.to_csv(INPUT, index=False)
        print(f"  answers stored, {time.time() - started:.0f} s", flush=True)
    texts = pd.read_csv(INPUT, keep_default_na=False)
    words = {w for w, n in Counter(normalize_corpus(load_brown_corpus()).split(" ")).items() if n >= 5}
    digest = {"description": __doc__, "requests": REQUESTS, "model": str(texts.model.iloc[0]), "revision": str(texts.revision.iloc[0]), "texts_per_participant": PER_PERSON,
              "attempts": LETTERS, "bits_to_certify": float(-np.log2(ALPHA)), "results": read(texts, words, args.replicates),
              "replicates": args.replicates, "seed": SEED, "pinned_environment": pinned, **code_provenance(), "environment": environment()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(_json_safe(digest), indent=1, sort_keys=True) + "\n")
    if args.output == PROJECT / "output" / NAME:
        shutil.copyfile(args.output, PROJECT / "results" / "digests" / NAME)
    print(f"wrote {args.output} in {time.time() - started:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
