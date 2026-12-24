"""Messages the language model does not know, typed to the end with every error left in.

Each letter of a message has the EEG of one recorded selection. The language model reads only what the speller has put
out. Letter by letter, each symbol is final and becomes context; with whole-text decoding the most probable whole text is
returned at the end, so later letters can correct earlier ones. Four kinds of text are typed: everyday messages, names,
random strings and digits. The weight of the language model is the one with the most messages right, averaged over the
four kinds, in the other half of the participants.

The weights chosen on all participants are then applied, unchanged, to sentences written by a woman with ALS and to two
further ALS cohorts. In every setting the bits of the EEG and of the language model are read without the true text and
compared with those read with it. Further parts: how a user or an engineer can tell from about 20 unlabelled letters
that the language model does not fit what is being typed; whether a rule that needs no true text can choose the weight
better than one weight for everybody; the share of whole messages over 30 spellers; the study's stored runs with the reference language model; and
the archive's own live sessions with and without a language model.

Intervals resample participants.

With ``--neural`` the four kinds of text are typed again with neural language models that read the whole text, beside the
5-gram (SWLDA, first pass of the messages, a narrower search).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

PROJECT = Path(__file__).resolve().parents[1]
for entry in (PROJECT, PROJECT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from authorship.free_text import decode_messages, type_messages  # noqa: E402
from authorship.grid import SYMBOLS  # noqa: E402
from authorship.information_share import entropy_bits, summed_share  # noqa: E402
from authorship.message_cells import (KINDS, SecondCohort, ThirdCohort, exchange, new_cells, stored_cells,  # noqa: E402
                                      texts_of, typed_answers)
from authorship.message_outcomes import only_real_words, real_words, word_errors, words_right  # noqa: E402
from authorship.neural_language import NeuralLanguage  # noqa: E402
from authorship.ngram_language import NgramLanguage  # noqa: E402
from authorship.provenance import code_provenance, environment, require_pinned_environment  # noqa: E402
from authorship.speller_systems import (AMOUNTS, halves, held_out_temperature, interval, neural_posteriors,  # noqa: E402
                                        scaled, selections, target_indices)
from phantom_audit import _json_safe  # noqa: E402
from run_stats import CLUSTER, N_BOOTSTRAP, SEED  # noqa: E402

NAME, NAME_NEURAL = "hidden_message_digest", "hidden_message_neural_digest"
STUDY = PROJECT / "output" / "free_composition" / "temperatures.json"
STORED = PROJECT / "output" / "g2"
PASSES, ORDER, LOWER = (0, 1), 5, (1, 2)
WHOLE = (0.05, 0.1, 0.2, 0.3, 0.45, 0.7, 1.0)  # weights of the language model, whole-text decoding
LETTER = (0.05, 0.1, 0.2, 0.3, 0.45, 0.7, 1.0)  # the same weights, letter by letter
NEURAL = dict(whole=WHOLE[1:], letter=LETTER[1:], cover=0.98)  # texts kept: those holding 98% of the probability
SECOND_DOSES, SECOND_DOSES_WRITTEN = (2, 3, 5, 10), (3, 5)
SECONDS_PER_FLASH, SECONDS_BETWEEN = 0.25, 3.5  # Study F: stimulus onset asynchrony and pause between letters
SAMPLE_LETTERS, SAMPLES = 20, 10
SUMS = ("letters", "right", "harm", "words", "words_right", "word_errors", "messages", "exact", "wrong_real_words",
        "changed", "neural_bits", "prior_bits", "neural_true_bits", "prior_true_bits", "shared_bits", "own_letters", "own_right",
        "other_letters", "other_right")
OUTCOMES = {  # percentage: numerator, denominator (sums per participant)
    "letters": ("right", "letters"), "words": ("words_right", "words"), "word_error_rate": ("word_errors", "words"),
    "messages": ("exact", "messages"), "lost_letters": ("harm", "letters"),
    "wrong_but_real_words": ("wrong_real_words", "messages"), "changed_letters": ("changed", "letters")}
RECORDINGS = {  # letters right, apart for letters typed with a recording of the same symbol and of another one
    "letters_with_own_recording": ("own_right", "own_letters"), "letters_with_another_recording": ("other_right", "other_letters")}
_LETTERS = np.array(list(SYMBOLS), dtype=object)


def outcomes(cells, neural, language, temperature, words, whole=WHOLE, letter=LETTER, cover=1.0, **labels):
    """One row per message and way of typing it."""
    own, code = neural.argmax(1), cells.message_code
    target_text = ["".join(_LETTERS[cells.targets[m]]) for m in cells.messages]
    same, recorded_for_it = own == cells.targets, cells.row_targets == cells.targets
    base = pd.DataFrame({
        "person": [cells.people[m[0]] for m in cells.messages], "message": range(len(cells.messages)),
        "letters": [len(m) for m in cells.messages], "messages": 1, "words": [len(t.split(" ")) for t in target_text],
        "confidence": np.bincount(code, neural.max(1)), "neural_entropy": np.bincount(code, entropy_bits(neural)),
        "own_letters": np.bincount(code, recorded_for_it), "other_letters": np.bincount(code, ~recorded_for_it), **labels})
    out = []

    def add(way, weight, output, **more):
        text = ["".join(_LETTERS[output[m]]) for m in cells.messages]
        right = output == cells.targets
        exact = np.array([a == b for a, b in zip(text, target_text)])
        out.append(base.assign(
            way=way, weight=weight, right=np.bincount(code, right), harm=np.bincount(code, same & ~right),
            changed=np.bincount(code, output != own), exact=exact.astype(int), own_right=np.bincount(code, right & recorded_for_it),
            other_right=np.bincount(code, right & ~recorded_for_it),
            words_right=[words_right(a, b) for a, b in zip(target_text, text)],
            word_errors=[word_errors(a, b) for a, b in zip(target_text, text)],
            wrong_real_words=[int(not e and only_real_words(t, words)) for e, t in zip(exact, text)], **more))

    add("eeg_alone", 0.0, own)
    typed = np.zeros((len(letter), len(own)), int)
    bits = {k: np.zeros((len(letter), len(own))) for k in ("neural_bits", "prior_bits", "neural_true_bits", "prior_true_bits",
                                                         "shared_bits", "fused_entropy")}

    def keep(rows, values, emitted):
        typed[:, rows] = emitted[0]
        for k in bits:
            bits[k][:, rows] = values[k][0]

    type_messages(neural[None], cells.targets, cells.messages, cells.person_code, np.ones((1, len(own)), bool), language,
                  np.array(letter) / temperature, per_letter=keep)
    for i, w in enumerate(letter):
        add("letter_by_letter", w, typed[i], **{k: np.bincount(code, v[i]) for k, v in bits.items()})
    for w in whole:
        found = decode_messages(neural, cells.targets, cells.messages, language, w / temperature, cover=cover)
        add("whole_text", w, found["text"], **{k: found[k] for k in ("neural_bits", "prior_bits", "neural_true_bits",
                                                                      "prior_true_bits", "shared_bits", "probability", "text_prior_bits")})
    return pd.concat(out, ignore_index=True)


def study_temperatures():
    stored = json.loads(STUDY.read_text())
    return stored["neural"], stored["prior"]["ngram5_kn"]


def recorded(decoder):
    """Calibrated neural posteriors of the recorded selections, with the study's temperatures per participant."""
    table = selections(decoder)
    neural, _ = study_temperatures()
    return table, scaled(np.stack(table["p_neural"].map(np.asarray).to_numpy()), table[CLUSTER].map(neural[decoder]).to_numpy(float))


def first_cohort(decoder):
    """The four kinds of text and the written sentences, typed with one decoder by all participants."""
    table, q = recorded(decoder)
    language, (_, temperature) = NgramLanguage().contexts(ORDER), study_temperatures()
    words, half, out = real_words(typed_answers()), dict(zip(table[CLUSTER], halves(table))), []
    for kind in KINDS:
        cells = stored_cells(kind, PASSES, table)
        out.append(outcomes(cells, exchange(q[cells.rows], cells.row_targets, cells.targets), language, temperature, words,
                            setting=decoder, kind=kind))
        print(f"  {decoder} {kind} typed", flush=True)
    pool = np.flatnonzero((table["condition"] != "RC").to_numpy())
    cells = new_cells(sorted(half), typed_answers(), 10 ** 6, table[CLUSTER].to_numpy()[pool], target_indices(table)[pool],
                      np.random.default_rng(SEED))
    out.append(outcomes(cells, exchange(q[pool][cells.rows], cells.row_targets, cells.targets), language, temperature, words,
                        setting=decoder, kind="written", whole=(0.2, 0.3, 1.0)))
    return pd.concat(out, ignore_index=True).assign(half=lambda d: d["person"].map(half))


def neural_language_models(models, host=None, python="python3"):
    """The four kinds of text typed with the 5-gram, with lower orders and with every neural language model; temperatures by model."""
    table, q = recorded("swlda8")
    store, ngrams, (_, temperature), everyone = NeuralLanguage(models, host, python), NgramLanguage(), study_temperatures(), np.arange(len(table))
    orders = {"ngram5_kn": ORDER, **{f"ngram{n}_kn": n for n in LOWER}}
    temperatures = {"ngram5_kn": temperature, **{f"ngram{n}_kn": ngrams.temperature(n, table, everyone) for n in LOWER}, **{m: store.temperature(m, table, everyone) for m in models}}
    words, half, out = real_words(typed_answers()), dict(zip(table[CLUSTER], halves(table))), []
    for name, temperature in temperatures.items():
        language = ngrams.contexts(orders[name]) if name in orders else store.contexts(name)
        for kind in KINDS:
            cells = stored_cells(kind, PASSES[:1], table)
            out.append(outcomes(cells, exchange(q[cells.rows], cells.row_targets, cells.targets), language, temperature, words,
                                setting=name, kind=kind, **NEURAL))
        print(f"  {name} typed", flush=True)
    store.close()
    return pd.concat(out, ignore_index=True).assign(half=lambda d: d["person"].map(half)), temperatures


def further_cohorts():
    """Everyday and written text in the two further ALS cohorts."""
    words, (_, temperature), rng = real_words(typed_answers()), study_temperatures(), np.random.default_rng(SEED)
    everyday = texts_of(stored_cells("everyday", PASSES, selections("swlda8")))
    second, third, language, out = SecondCohort(), ThirdCohort(), NgramLanguage().contexts(ORDER), []
    for kind, texts, count, doses in (("everyday", everyday, 60, SECOND_DOSES), ("written", typed_answers(), 10 ** 6, SECOND_DOSES_WRITTEN)):
        cells = new_cells(second.people, texts, count, second.person, second.targets, rng, same_symbol=False)
        for k in doses:
            out.append(outcomes(cells, second.posteriors(cells, k), language, temperature, words, whole=(0.2, 0.3, 1.0),
                                setting=f"second|{k}", kind=kind))
    language = NgramLanguage(restrict=third.restricted).contexts(ORDER)
    for kind, texts, count in (("everyday", [t for t in everyday if not any(c.isdigit() for c in t)], 120),
                               ("written", typed_answers(only_letters=True), 10 ** 6)):
        cells = new_cells(third.people, texts, count, third.person, third.targets, rng, least=3)
        out.append(outcomes(cells, third.posteriors(cells), language, temperature, words, whole=(0.2, 0.3, 1.0),
                            setting="third", kind=kind))
    return pd.concat(out, ignore_index=True).assign(half="all")


def across_spellers(decoder):
    """Everyday messages typed with 15 spellers of one decoder (five amounts of EEG, three n-gram orders), full weight."""
    table, language, words, out = selections("swlda8"), NgramLanguage(), real_words(typed_answers()), []
    groups, targets, half = table[CLUSTER].to_numpy(), target_indices(table), dict(zip(table[CLUSTER], halves(table)))
    cells = stored_cells("everyday", PASSES[:1], table)
    calibrated = [scaled(raw, held_out_temperature(raw, targets, groups)) for raw in neural_posteriors(decoder)]
    for order in language.models:
        temperature, contexts = language.temperature(order, table, np.arange(len(table))), language.contexts(order)
        for amount, q in zip(AMOUNTS, calibrated):
            out.append(outcomes(cells, exchange(q[cells.rows], cells.row_targets, cells.targets), contexts, temperature, words,
                                whole=(1.0,), letter=(1.0,), setting=f"speller|{decoder}|{amount}|{order}", kind="everyday"))
    print(f"  15 spellers with {decoder} typed", flush=True)
    return pd.concat(out, ignore_index=True).assign(half=lambda d: d["person"].map(half))


class People:
    """Sums per participant for every way of typing, and participant-weighted percentages with intervals."""

    def __init__(self, messages, replicates, rng):
        self.sums = messages.groupby(["way", "weight", "person"])[list(SUMS)].sum()
        self.people = sorted(messages["person"].unique())
        self.draws = rng.integers(0, len(self.people), (replicates, len(self.people)))

    def rates(self, way, weight, outcome):
        top, bottom = {**OUTCOMES, **RECORDINGS}[outcome]
        s = self.sums.loc[way, weight].reindex(self.people)
        return 100.0 * (s[top] / s[bottom]).to_numpy()

    def summary(self, values):
        return interval(np.nanmean(values), np.nanmean(values[self.draws], 1))

    def bits(self, way, weight):
        """Bits per letter of each source, moved (no true text) and supplied (true text), and the model's share."""
        s = self.sums.loc[way, weight].reindex(self.people)
        b = {k: (s[k] / s["letters"]).to_numpy() for k in ("neural_bits", "prior_bits", "neural_true_bits", "prior_true_bits", "shared_bits")}
        share = {k: summed_share(b[f"prior{k}_bits"][self.draws].mean(1), b[f"neural{k}_bits"][self.draws].mean(1)) for k in ("", "_true")}
        point = {k: float(summed_share(b[f"prior{k}_bits"].mean(), b[f"neural{k}_bits"].mean())) for k in ("", "_true")}
        return {**{k: float(v.mean()) for k, v in b.items()}, "share": interval(point[""], share[""]),
                "share_with_true_text": interval(point["_true"], share["_true"]),
                "difference": interval(point[""] - point["_true"], share[""] - share["_true"])}


def ways(letter, whole):
    return {"eeg_alone": ("eeg_alone", 0.0), "usual_fusion": ("letter_by_letter", 1.0), "letter_by_letter": ("letter_by_letter", letter),
            "whole_text": ("whole_text", whole), "whole_text_full_weight": ("whole_text", 1.0)}


def compare(messages, chosen, replicates, rng):
    """Every outcome for every way of typing, with differences from the EEG alone and from the usual fusion."""
    p = People(messages, replicates, rng)
    out = {"people": len(p.people), "messages": int(messages.drop_duplicates(["person", "message"]).shape[0]),
           "letters": int(messages.drop_duplicates(["person", "message"])["letters"].sum()), "outcomes": {}, "bits": {}}
    for name, key in chosen.items():
        out["outcomes"][name] = {}
        for k in (*OUTCOMES, *RECORDINGS):
            v = p.rates(*key, k)
            entry = p.summary(v)
            for other in ("eeg_alone", "usual_fusion", "letter_by_letter"):
                if other != name:
                    entry[f"minus_{other}"] = p.summary(v - p.rates(*chosen[other], k))
            if k == "messages" and name != "eeg_alone":
                gain = v - p.rates(*chosen["eeg_alone"], k)
                entry["people_better"], entry["people_worse"] = int((gain > 0).sum()), int((gain < 0).sum())
            out["outcomes"][name][k] = entry
        if name != "eeg_alone":
            out["bits"][name] = p.bits(*key)
    return out


def score(messages, way):
    """Messages right (%), participant-weighted and averaged over the four kinds, by weight."""
    rate = messages[messages["way"] == way].groupby(["kind", "weight", "person"])[["exact", "messages"]].sum()
    return (100.0 * rate["exact"] / rate["messages"]).groupby(["kind", "weight"]).mean().unstack("kind")[list(KINDS)].mean(1)


def across_kinds(messages, by_half, replicates, rng):
    """The first cohort: outcomes by kind of text and averaged over kinds, each half at the weights chosen in the other."""
    four = messages[messages["kind"].isin(KINDS)]
    parts = []
    for h, w in by_half.items():
        rows = four[four["half"] == h]
        for name, (way, weight) in ways(w["letter_by_letter"], w["whole_text"]).items():
            parts.append(rows[(rows["way"] == way) & (rows["weight"] == weight)].assign(way=name, weight=0.0))
    chosen = pd.concat(parts)
    names = {n: (n, 0.0) for n in ways(0, 0)}
    out = {kind: compare(chosen[chosen["kind"] == kind], names, replicates, rng) for kind in KINDS}
    people = {kind: People(chosen[chosen["kind"] == kind], replicates, np.random.default_rng(SEED)) for kind in KINDS}
    halves_ = chosen.drop_duplicates("person").set_index("person")["half"].reindex(people["everyday"].people).to_numpy()
    average, first = {}, people["everyday"]
    for k in OUTCOMES:
        values = {n: np.mean([people[kind].rates(n, 0.0, k) for kind in KINDS], 0) for n in names}
        average[k] = {n: {**first.summary(v), **{f"minus_{o}": {**first.summary(v - values[o]), **{f"half_{h}": float((v - values[o])[halves_ == h].mean()) for h in "AB"}}
                                                for o in ("eeg_alone", "usual_fusion", "letter_by_letter") if o != n}} for n, v in values.items()}
    out["average_of_kinds"] = average
    return out


def best_weights(messages):
    """Average share of messages right by weight, and the weight with the most, in each half of the participants and in all."""
    four = messages[messages["kind"].isin(KINDS)]
    table = {h: {way: score(four[four["half"] == h] if h != "all" else four, way) for way in ("letter_by_letter", "whole_text")} for h in ("A", "B", "all")}
    best = {h: {way: float(s.idxmax()) for way, s in t.items()} for h, t in table.items()}
    average = {h: {w: {f"{k:g}": float(v) for k, v in s.items()} for w, s in t.items()} for h, t in table.items()}
    return best, {"weight_with_most_messages_right": best, "average_messages_right_by_weight": average, "by_weight": by_weight(messages)}


def choosing_the_weight(messages, replicates, rng):
    """Rules that choose the weight of the language model without the true text, against one weight for everybody.

    Whole-text decoding. The rule sees all messages of one kind typed by one participant, or one message at a time; one
    weight, or the level a rule aims at, is learned in one half of the participants and read in the other."""
    rows = messages[(messages["way"] == "whole_text") & messages["kind"].isin(KINDS)].sort_values(["kind", "person", "message", "weight"])
    weights = np.sort(rows["weight"].unique())
    first = rows.iloc[::len(weights)]
    group, _ = pd.factorize(first["kind"] + "|" + first["person"])
    owner = first.assign(group=group).drop_duplicates("group").set_index("group")[["kind", "person", "half"]]
    value = {k: rows[k].to_numpy(float).reshape(len(first), -1) for k in ("exact", "letters", "changed", "prior_bits", "neural_bits", "shared_bits", "probability")}
    total = {k: np.stack([np.bincount(group, column) for column in v.T], 1) for k, v in value.items()}
    count = np.bincount(group)
    levels = {"ncf_share": summed_share(total["prior_bits"], total["neural_bits"]), "model_bits": total["prior_bits"] / total["letters"],
              "disagreement": total["changed"] / total["letters"]}

    def rates(pick, by_message=False):
        """Messages right (%) of every participant, averaged over the kinds of text."""
        right = np.bincount(group, value["exact"][np.arange(len(group)), pick]) if by_message else total["exact"][np.arange(len(count)), pick]
        return owner.assign(rate=100.0 * right / count).pivot(index="person", columns="kind", values="rate").mean(1)

    def under(measure, level):
        allowed = measure <= level
        return np.where(allowed.any(1), len(weights) - 1 - allowed[:, ::-1].argmax(1), 0)

    half = owner.drop_duplicates("person").set_index("person")["half"]
    free = {"most_shared_bits_per_message": rates(value["shared_bits"].argmax(1), True), "most_certain_text": rates(value["probability"].argmax(1), True),
            "most_shared_bits": rates(total["shared_bits"].argmax(1))}
    fixed = [rates(np.full(len(count), j)) for j in range(len(weights))]
    found, chosen = {k: [] for k in ("fixed", *free, *levels)}, {}
    for learn, use in (("A", "B"), ("B", "A")):
        def of(r, h):
            return r[half.reindex(r.index) == h]
        best = int(np.argmax([of(r, learn).mean() for r in fixed]))
        chosen[use] = {"fixed": float(weights[best])}
        found["fixed"].append(of(fixed[best], use))
        for name, r in free.items():
            found[name].append(of(r, use))
        for name, measure in levels.items():
            tried = np.quantile(measure[(owner["half"] == learn).to_numpy()], np.linspace(0.02, 0.98, 25))
            level = max(tried, key=lambda v: of(rates(under(measure, v)), learn).mean())
            chosen[use][name] = float(level)
            found[name].append(of(rates(under(measure, level)), use))
    found = {k: pd.concat(v).sort_index() for k, v in found.items()}
    draws = rng.integers(0, len(half), (replicates, len(half)))
    out = {"learned_in_the_other_half": chosen, "messages": {}, "minus_fixed": {}}
    for name, r in found.items():
        v, d = r.to_numpy(), (r - found["fixed"]).to_numpy()
        out["messages"][name] = interval(v.mean(), v[draws].mean(1))
        if name != "fixed":
            out["minus_fixed"][name] = {**interval(d.mean(), d[draws].mean(1)), **{f"half_{h}": float(d[(half.reindex(r.index) == h).to_numpy()].mean()) for h in "AB"}}
    return out


def by_weight(messages):
    """Messages right and letters lost at every weight, by kind (all participants)."""
    rows = messages[messages["kind"].isin(KINDS)].groupby(["way", "kind", "weight", "person"])[list(SUMS)].sum()
    out = {}
    for (way, kind, weight), s in rows.groupby(["way", "kind", "weight"]):
        out.setdefault(way, {}).setdefault(kind, {})[f"{weight:g}"] = {
            k: float((100.0 * s[a] / s[b]).mean()) for k, (a, b) in OUTCOMES.items() if k in ("messages", "letters", "lost_letters")}
    return out


def probability_check(messages, weight):
    """Is the text's own probability honest? Everyday messages in fifths of their probability."""
    rows = messages[(messages["kind"] == "everyday") & (messages["way"] == "whole_text") & (messages["weight"] == weight)]
    fifth = pd.qcut(rows["probability"].rank(method="first"), 5, labels=False)
    return [{"said": float(100 * g["probability"].mean()), "right": float(100 * g["exact"].mean()), "messages": len(g)} for _, g in rows.groupby(fifth)]


def readings(messages, rng):
    """Measures of about 20 unlabelled letters of one person, ten samples per person and kind of text (weight 1).

    Bits, share, certainty and how probable the language model alone finds the returned text come from whole-text decoding;
    disagreement and posterior entropy, as the speller shows them, from the letter-by-letter output."""
    whole = messages[(messages["way"] == "whole_text") & (messages["weight"] == 1.0)].set_index(["kind", "person", "message"])
    letter = messages[(messages["way"] == "letter_by_letter") & (messages["weight"] == 1.0)].set_index(["kind", "person", "message"]).loc[whole.index]
    out = []
    for (kind, person), i in whole.groupby(["kind", "person"]).indices.items():
        a, b = whole.iloc[i], letter.iloc[i]
        for _ in range(SAMPLES):
            order = rng.permutation(len(a))
            order = order[:np.searchsorted(a["letters"].to_numpy()[order].cumsum(), SAMPLE_LETTERS) + 1]
            s, t = a.iloc[order].sum(numeric_only=True), b.iloc[order].sum(numeric_only=True)
            n = s["letters"]
            out.append((kind, person, n, s["shared_bits"] / n, summed_share(s["prior_bits"], s["neural_bits"]).item(), s["prior_bits"] / n,
                        np.log2(a["probability"].iloc[order]).sum() / n, s["text_prior_bits"] / n, s["changed"] / n, t["changed"] / n, t["fused_entropy"] / n,
                        s["confidence"] / n))
    return pd.DataFrame(out, columns=["kind", "person", "letters", "shared_bits", "ncf_share", "model_bits", "certainty_of_text", "probability_in_the_language_model",
                                      "disagreement_whole_text", "disagreement", "posterior_entropy", "neural_confidence"])


def area(x, y, wx, wy):
    """Weighted chance that a value of ``x`` exceeds one of ``y`` (ties count half)."""
    values, code = np.unique(np.r_[x, y], return_inverse=True)
    a, b = np.bincount(code[:len(x)], wx, len(values)), np.bincount(code[len(x):], wy, len(values))
    return float((a * (np.cumsum(b) - 0.5 * b)).sum() / (a.sum() * b.sum()))


def context_check(messages, replicates, rng):
    """Everyday text against text the language model does not fit, one threshold for all participants."""
    samples = readings(messages, rng)
    people = sorted(samples["person"].unique())
    code = samples["person"].map({p: i for i, p in enumerate(people)}).to_numpy()
    draws = [np.bincount(rng.integers(0, len(people), len(people)), minlength=len(people)).astype(float) for _ in range(replicates)]
    everyday = (samples["kind"] == "everyday").to_numpy()
    out = {"people": len(people), "samples": len(samples), "median_letters": float(samples["letters"].median()), "measures": {}, "shared_below_zero": {}}
    for m in samples.columns[3:]:
        out["measures"][m] = {}
        for kind in list(KINDS)[1:]:
            other = (samples["kind"] == kind).to_numpy()
            x, y = samples[m].to_numpy()[everyday], samples[m].to_numpy()[other]
            point = area(x, y, np.ones(len(x)), np.ones(len(y)))
            sign = 1.0 if point >= 0.5 else -1.0
            boot = [0.5 + sign * (area(x, y, w[code[everyday]], w[code[other]]) - 0.5) for w in draws]
            out["measures"][m][kind] = {"auc": interval(0.5 + sign * (point - 0.5), boot), "higher_in_everyday": sign > 0}
    for kind in KINDS:
        v = (samples["shared_bits"] < 0)[samples["kind"] == kind].groupby(samples["person"]).mean().to_numpy() * 100
        out["shared_below_zero"][kind] = interval(v.mean(), v[rng.integers(0, len(v), (replicates, len(v)))].mean(1))
    return out


def share_across_spellers(messages, replicates, rng):
    """The model's share of whole messages, without the true text against with it, over 30 spellers in each half."""
    out = {}
    for h in "AB":
        sums = messages[messages["half"] == h].groupby(["way", "setting", "person"])[[*SUMS, "confidence", "fused_entropy"]].sum()
        rate = {way: sums.loc[way].div(sums.loc[way]["letters"], axis=0) for way in ("whole_text", "letter_by_letter")}
        column = {k: rate[way][c].unstack("person").to_numpy() for k, way, c in (
            ("prior", "whole_text", "prior_bits"), ("neural", "whole_text", "neural_bits"), ("prior_true", "whole_text", "prior_true_bits"),
            ("neural_true", "whole_text", "neural_true_bits"), ("disagreement_whole_text", "whole_text", "changed"),
            ("disagreement", "letter_by_letter", "changed"), ("neural_confidence", "whole_text", "confidence"),
            ("posterior_entropy", "letter_by_letter", "fused_entropy"))}

        def read(people=None):
            m = {k: np.average(v, axis=1, weights=people) for k, v in column.items()}
            measures = {"ncf_share": summed_share(m["prior"], m["neural"]), "model_bits": m["prior"],
                        **{k: m[k] for k in ("disagreement_whole_text", "disagreement", "neural_confidence", "posterior_entropy")}}
            return summed_share(m["prior_true"], m["neural_true"]), measures
        true, measures = read()
        n = column["prior"].shape[1]
        draws = []
        for _ in range(replicates):
            t, b = read(np.bincount(rng.integers(0, n, n), minlength=n).astype(float))
            draws.append(np.mean(b["ncf_share"] - t))
        error = measures["ncf_share"] - true
        out[h] = {"spellers": len(true), "people": n, "true_share_range": [float(true.min()), float(true.max())],
                  "mean_error": float(np.abs(error).mean()), "largest_error": float(np.abs(error).max()), "mean_difference": interval(error.mean(), draws),
                  "rank": {k: float(spearmanr(v, true)[0]) for k, v in measures.items()},
                  "points": {"without_true_text": np.round(measures["ncf_share"], 5).tolist(), "with_true_text": np.round(true, 5).tolist()}}
    return out


def helps_or_hurts(messages, replicates, rng):
    """Usual fusion, all four kinds of text: does a measure of about 20 unlabelled letters tell whether the language model
    brings in more right letters than it costs?"""
    key = ["kind", "person", "message"]
    usual = messages[(messages["way"] == "letter_by_letter") & (messages["weight"] == 1.0)].set_index(key)
    alone = messages[messages["way"] == "eeg_alone"].set_index(key)["right"].reindex(usual.index).to_numpy()
    rows = usual.assign(net=usual["right"].to_numpy() - alone)
    out = []
    for (_, person), i in rows.groupby(["kind", "person"]).indices.items():
        a = rows.iloc[i]
        for _ in range(SAMPLES):
            order = rng.permutation(len(a))
            s = a.iloc[order[:np.searchsorted(a["letters"].to_numpy()[order].cumsum(), SAMPLE_LETTERS) + 1]].sum(numeric_only=True)
            out.append((person, s["net"], s["shared_bits"] / s["letters"], summed_share(s["prior_bits"], s["neural_bits"]).item(), s["prior_bits"] / s["letters"],
                        s["changed"] / s["letters"], s["fused_entropy"] / s["letters"], s["confidence"] / s["letters"]))
    samples = pd.DataFrame(out, columns=["person", "net", "shared_bits", "ncf_share", "model_bits", "disagreement", "posterior_entropy", "neural_confidence"])
    code, people = pd.factorize(samples["person"])
    helped, hurt = (samples["net"] > 0).to_numpy(), (samples["net"] < 0).to_numpy()
    draws = [np.bincount(rng.integers(0, len(people), len(people)), minlength=len(people)).astype(float) for _ in range(replicates)]
    measures = {}
    for m in samples.columns[2:]:
        x = samples[m].to_numpy()
        point = area(x[helped], x[hurt], np.ones(helped.sum()), np.ones(hurt.sum()))
        sign = 1.0 if point >= 0.5 else -1.0
        measures[m] = {"auc": interval(0.5 + sign * (point - 0.5), [0.5 + sign * (area(x[helped], x[hurt], w[code[helped]], w[code[hurt]]) - 0.5) for w in draws]),
                       "higher_when_helped": sign > 0}
    return {"samples": len(samples), "helped": float(100 * helped.mean()), "hurt": float(100 * hurt.mean()), "measures": measures}


def reference_model(replicates, rng):
    """The study's stored runs with the reference language model reading the speller's own output."""
    out = {}
    columns = ["participant", "message_id", "pass_index", "position", "correct", "neural_correct", "neural_displacement_bits", "prior_displacement_bits",
               "p_fused_target", "p_prior_target", "p_neural_target", "context_correct"]
    for policy in ("none", "immediate"):
        table = pd.concat([pd.read_parquet(STORED / f"rows__conversational__Qwen_Qwen2.5-32B__swlda8__fixed__{policy}__pass{p:02d}.parquet",
                                           columns=columns) for p in PASSES])
        log = np.log2(table[["p_fused_target", "p_prior_target", "p_neural_target"]].clip(lower=1e-12))
        values = pd.DataFrame({"neural": table["neural_displacement_bits"], "prior": table["prior_displacement_bits"],
                               "neural_true": log["p_fused_target"] - log["p_prior_target"], "prior_true": log["p_fused_target"] - log["p_neural_target"],
                               "right": 100.0 * table["correct"], "eeg_right": 100.0 * table["neural_correct"],
                               "after_error": 100.0 * ~table["context_correct"].astype(bool)}).groupby(table["participant"]).mean()
        draws = rng.integers(0, len(values), (replicates, len(values)))
        boot = {k: values[k].to_numpy()[draws].mean(1) for k in values}
        share, true = summed_share(values["prior"].mean(), values["neural"].mean()), summed_share(values["prior_true"].mean(), values["neural_true"].mean())
        b_share, b_true = summed_share(boot["prior"], boot["neural"]), summed_share(boot["prior_true"], boot["neural_true"])
        out[policy] = {"people": len(values), "letters": len(table), "share": interval(share, b_share), "share_with_true_text": interval(true, b_true),
                       "difference": interval(share - true, b_share - b_true),
                       **{k: interval(values[k].mean(), boot[k]) for k in ("right", "eeg_right", "after_error")},
                       "gain": interval((values["right"] - values["eeg_right"]).mean(), boot["right"] - boot["eeg_right"])}
    return out


def live_sessions(replicates, rng):
    """The archive's own live sessions of ten people with ALS: dynamic stopping with and without a letter-bigram model."""
    table = selections("swlda8")
    table = table[table["study"] == "StudyF"].sort_values(["relative_path", "trial_number"]).copy()
    table["right"] = 100.0 * table["archive_correct"].astype(float)
    table["seconds"] = table["n_flashes"] * SECONDS_PER_FLASH + SECONDS_BETWEEN
    by_file = table.groupby("relative_path")
    table["after_right"], table["previous"] = by_file["right"].shift(1), by_file["position_in_phrase"].shift(1)
    names = {"DynBigram": "with_model", "Dyn": "without_model", "Static": "fixed_length"}
    person = table.groupby([CLUSTER, "condition"])[["right", "seconds"]].mean().unstack().rename(columns=names)
    words = table.groupby([CLUSTER, "condition", "relative_path"])["right"].min().groupby([CLUSTER, "condition"]).mean().unstack().rename(columns=names)
    out = {"people": int(table[CLUSTER].nunique()), "letters": {names[k]: int(v) for k, v in table["condition"].value_counts().items()}}

    def contrast(v):
        v = v[np.isfinite(v)]
        return {**interval(v.mean(), v[rng.integers(0, len(v), (replicates, len(v)))].mean(1)), "people": len(v)}

    for name, wide in (("letters_right", person["right"]), ("seconds_per_letter", person["seconds"]), ("words_right", words)):
        out[name] = {**{c: float(wide[c].mean()) for c in names.values()}, "with_minus_without": contrast((wide["with_model"] - wide["without_model"]).to_numpy())}
    follow = table[table["after_right"].notna() & (table["position_in_phrase"] == table["previous"] + 1)]
    after = follow.groupby([CLUSTER, "condition", "after_right"])["right"].mean().unstack(["condition", "after_right"])
    change = {names[c]: (after[c][0.0] - after[c][100.0]).to_numpy() for c in ("DynBigram", "Dyn")}
    counts = follow.groupby(["condition", "after_right"]).size()
    out["next_letter_after_an_error"] = {
        **{f"{k}_error_minus_right": contrast(v) for k, v in change.items()},
        "with_minus_without": contrast(change["with_model"] - change["without_model"]),
        "letters_after_an_error": {names[c]: int(counts[c, 0.0]) for c in ("DynBigram", "Dyn")}}
    return out


def weakest_third(decoder):
    """The third of the participants with the fewest letters right from the EEG alone in the recorded copy-spelling."""
    table = selections(decoder)
    right = pd.Series(np.stack(table["p_neural"].map(np.asarray).to_numpy()).argmax(1) == target_indices(table)).groupby(table[CLUSTER].to_numpy()).mean()
    return sorted(right.sort_values(kind="stable").index[:round(len(right) / 3)])


def minus_ngram(messages, weights, replicates, rng):
    """Messages right with whole-text decoding: each neural language model minus the 5-gram, paired by participant."""
    rates = {}
    for name, by_half in weights.items():
        rows = messages[(messages["setting"] == name) & (messages["way"] == "whole_text")]
        rows = pd.concat([rows[(rows["half"] == h) & (rows["weight"] == w["whole_text"])] for h, w in by_half.items()])
        sums = rows.groupby(["kind", "person"])[["exact", "messages"]].sum()
        rates[name] = (100.0 * sums["exact"] / sums["messages"]).unstack("kind")[list(KINDS)].assign(average_of_kinds=lambda d: d.mean(1))
    draws, out = rng.integers(0, len(rates["ngram5_kn"]), (replicates, len(rates["ngram5_kn"]))), {}
    for name in [n for n in rates if n != "ngram5_kn"]:
        gain = rates[name] - rates["ngram5_kn"]
        out[name] = {k: interval(v.mean(), v.to_numpy()[draws].mean(1)) for k, v in gain.items()}
    return out


def carried_weights(messages, given, kept, own, replicates, rng):
    """Whole messages with language models for which no weight was learned: {model or "all": {rule: {kind: messages right}}}.

    ``given[model][rule][half]`` is the weight a rule set for the participants of a half, without their targets; the
    nearest weight on the grid is used. ``kept`` is the 5-gram's weight for whole messages and ``own`` the best one of the
    language model itself, both learned with known targets in the other half."""
    rows = messages[messages["way"].isin(["whole_text", "eeg_alone"])]
    grid = np.sort(rows.loc[rows["way"] == "whole_text", "weight"].unique())
    nearest = lambda w: float(grid[np.abs(np.log(grid) - np.log(w)).argmin()])  # noqa: E731
    sums = rows.groupby(["setting", "weight", "half", "person", "kind"])[["exact", "messages"]].sum()
    right = (100.0 * sums["exact"] / sums["messages"]).unstack("kind")[list(KINDS)].assign(average_of_kinds=lambda d: d.mean(1))
    used = {m: {"eeg_alone": {"A": 0.0, "B": 0.0}, "weight_of_the_5gram": kept, "own_best_weight": own[m],
                **{rule: {h: nearest(w) for h, w in by_half.items()} for rule, by_half in rules.items()}} for m, rules in given.items()}
    rates = {m: {rule: pd.concat([right.loc[m, w[h], h] for h in "AB"]).sort_index() for rule, w in by_rule.items()} for m, by_rule in used.items()}
    rates["all"] = {rule: sum(rates[m][rule] for m in given) / len(given) for rule in next(iter(used.values()))}
    people = rates["all"]["eeg_alone"].index
    draws, out = rng.integers(0, len(people), (replicates, len(people))), {}
    for m, by_rule in rates.items():
        assert all(r.index.equals(people) for r in by_rule.values())
        out[m] = {}
        for rule, r in by_rule.items():
            against = {name: r - by_rule[name] for name in ("eeg_alone", "weight_of_the_5gram", "ncf_share_fitted") if name != rule}
            out[m][rule] = {k: {**interval(r[k].mean(), r[k].to_numpy()[draws].mean(1)),
                                **{f"minus_{name}": interval(d[k].mean(), d[k].to_numpy()[draws].mean(1)) for name, d in against.items()}} for k in r}
    return {"weight_used": used, "messages": out}


def read_neural(everything, temperatures, replicates, rng, given=None):
    """The digest of the neural language models, with the 5-gram on the same messages and with the same search; ``given``: ``carried_weights``."""
    models, weights = {}, {}
    for name, temperature in temperatures.items():
        rows = everything[everything["setting"] == name]
        best, found = best_weights(rows)
        weights[name] = {"A": best["B"], "B": best["A"]}
        models[name] = {"language_temperature": temperature, **found, **across_kinds(rows, weights[name], replicates, rng)}
    whole = {m: {h: w["whole_text"] for h, w in by_half.items()} for m, by_half in weights.items()}
    carried = {} if given is None else {"weights_from_unlabelled_letters": carried_weights(everything, given, whole["ngram5_kn"], whole, replicates, np.random.default_rng(SEED))}
    return {"description": __doc__, "decoder": "swlda8", "search": NEURAL, "language_models": models,
            "minus_ngram5_kn": minus_ngram(everything, weights, replicates, rng), **carried}


def read_ngram(everything, replicates, rng, started):
    """The digest of the 5-gram: every cohort, kind of text and further part."""
    digest = {"description": __doc__, "weights": {"whole_text": WHOLE, "letter_by_letter": LETTER},
              "language_model": "ngram5_kn", "language_temperature": study_temperatures()[1],
              "first_cohort": {}, "written_text": {}, "weakest_third": {}, "further_cohorts": {}, "context_check": {}, "probability": {},
              "choosing_the_weight": {}, "helps_or_hurts": {}}
    all_weights = {}
    for decoder in ("swlda8", "logistic"):
        rows = everything[everything["setting"] == decoder]
        four = rows[rows["kind"].isin(KINDS)]
        best, weights = best_weights(rows)
        all_weights[decoder] = best["all"]
        used = {"A": best["B"], "B": best["A"]}
        digest["first_cohort"][decoder] = {**weights, **across_kinds(rows, used, replicates, rng)}
        weak = weakest_third(decoder)
        digest["weakest_third"][decoder] = across_kinds(rows[rows["person"].isin(weak)], used, replicates, rng)
        chosen = ways(best["all"]["letter_by_letter"], best["all"]["whole_text"])
        digest["written_text"][decoder] = compare(rows[rows["kind"] == "written"], chosen, replicates, rng)
        digest["context_check"][decoder] = context_check(four, replicates, rng)
        digest["helps_or_hurts"][decoder] = helps_or_hurts(four, replicates, rng)
        digest["choosing_the_weight"][decoder] = choosing_the_weight(four, replicates, np.random.default_rng(SEED))
        digest["probability"][decoder] = {f"{w:g}": probability_check(rows, w) for w in sorted({best["all"]["whole_text"], 1.0})}
        print(f"  {decoder} read, {time.time() - started:.0f} s", flush=True)
    chosen = ways(all_weights["swlda8"]["letter_by_letter"], all_weights["swlda8"]["whole_text"])
    for (setting, kind), rows in everything[everything["setting"].str.startswith(("second", "third"))].groupby(["setting", "kind"]):
        digest["further_cohorts"][f"{setting}|{kind}"] = compare(rows, chosen, replicates, rng)
    digest["share_across_spellers"] = share_across_spellers(everything[everything["setting"].str.startswith("speller|")], replicates, rng)
    digest["reference_model"] = reference_model(replicates, rng)
    digest["live_sessions"] = live_sessions(replicates, rng)
    return digest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--replicates", type=int, default=N_BOOTSTRAP)
    parser.add_argument("--neural", nargs="+", help="neural language models to run beside the 5-gram")
    parser.add_argument("--host", help="machine that answers texts not yet in output/neural_texts")
    parser.add_argument("--python", default="python3", help="python on that machine")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--messages", type=Path, help="one row per message and way of typing it")
    parser.add_argument("--reuse", action="store_true", help="read --messages instead of typing again")
    parser.add_argument("--allow-unpinned", action="store_true")
    args = parser.parse_args(argv)
    name, started = NAME_NEURAL if args.neural else NAME, time.time()
    output = args.output or PROJECT / "output" / f"{name}.json"
    stored = args.messages or PROJECT / "output" / f"{name}_messages.parquet"
    pinned, rng = require_pinned_environment(allow=args.allow_unpinned), np.random.default_rng(SEED)
    if args.neural:
        everything, temperatures = neural_language_models(args.neural, args.host, args.python)
    elif args.reuse:
        everything = pd.read_parquet(stored)
    else:
        with ProcessPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(first_cohort, "swlda8"), pool.submit(first_cohort, "logistic"), pool.submit(further_cohorts),
                    pool.submit(across_spellers, "swlda8"), pool.submit(across_spellers, "logistic")]
            everything = pd.concat([j.result() for j in jobs], ignore_index=True)
    if not args.reuse:
        stored.parent.mkdir(parents=True, exist_ok=True)
        everything.to_parquet(stored)
    print(f"{len(everything)} rows typed, {time.time() - started:.0f} s", flush=True)
    if args.neural:
        level = json.loads((PROJECT / "results" / "digests" / "share_level_neural_digest.json").read_text())
        digest = read_neural(everything, temperatures, args.replicates, rng, level["learned_with_ngrams_used_with_others"]["weights_of_the_recorded_speller"])
        digest["weights_set_by"] = {"share_level_neural_digest": level["code_sha"]}
    else:
        digest = read_ngram(everything, args.replicates, rng, started)
    digest.update({"replicates": args.replicates, "seed": SEED, "pinned_environment": pinned, **code_provenance(), "environment": environment()})
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(_json_safe(digest), indent=1, sort_keys=True) + "\n")
    if output == PROJECT / "output" / f"{name}.json":
        shutil.copyfile(output, PROJECT / "results" / "digests" / f"{name}.json")
    print(f"wrote {output} in {time.time() - started:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
