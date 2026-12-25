"""Forecast against count: how many EEG choices did the language model correct, how many did it overturn?

The archived contexts (the correct text so far) are read with six decoders, five amounts of EEG and 24 language models, 720
spellers. EEG and language model are calibrated in one half of the participants and read in the other. From the unlabelled
letters of that half, ``authorship.audit`` forecasts the share of letters in which the language model corrected the EEG's choice
(rescue) or overturned a right one (capture), and the difference of the two (net). With the targets, both are counted. The forecast
uses the calibration of the EEG that takes the number of recorded sequences into account (``authorship.eeg_confidence``); the speller
itself acts on the EEG with one temperature.

Beside it stand
  the same forecast with that one temperature (``audit_speller_eeg``);
  the two calibrated sources at face value, with no trust fitted;
  the posterior that the speller acts on, taken at face value;
  curves from disagreement, neural confidence, posterior entropy, the unique-model fraction and the unique model bits, a
  regression on the first three, and one on six measures (``authorship.changed_letters``, the form that came closest to the counts),
  fitted to the counts of the first half at the same weight. They are fitted twice: to the right contexts, and to the right
  contexts and other trials' contexts together. Values stay between 0 and the share of changed letters;
  the count itself in the first half: for the same speller after correct text (``same_speller_elsewhere``) and after the same kind of
  text as the letters that are read (``same_text_elsewhere``), and for the average speller.

Settings: every speller; the language model, the decoder or the amount of EEG left out of the fit; another trial's context in place
of the right one (20 exchanges); the 85 sessions in which the rebuilt classifier matched at least 90% of the archived choices, and
the other 30; EEG probabilities whose temperature is off by 25%, too sure of the EEG's choice or too unsure of it (the speller acts
on them too); all participants but those of Study B, most of whom copied the same four words; the average of the two sources in
place of their product; and two further ALS cohorts (everyday messages, the correct text so far, three n-gram orders), with curves
from the whole first cohort. In the third cohort a person's EEG temperature comes from the same person's other visits, as in the
rest of the study, and once more from the other four people. Every speller and the left-out settings are read at ten weights of the language model, other trials'
contexts at three, the rest at full weight.

Errors are absolute differences between forecast and count over the spellers, in shares of letters. Their intervals (full
weight) come from a jackknife over the participants of both halves, with every curve fitted again and temperatures kept (drawing
participants with replacement adds noise to an absolute error and moves its interval up); Student's t with Welch's degrees of
freedom allows for few participants.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.stats import t as student
from sklearn.isotonic import IsotonicRegression

PROJECT = Path(__file__).resolve().parents[1]
for entry in (PROJECT, PROJECT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from authorship import changed_letters  # noqa: E402
from authorship.audit import EXPONENTS, FACE_VALUE, GRID, SHARES, counted, letter_terms, over_people, powered, read  # noqa: E402
from authorship.audit_text import RECOVERY  # noqa: E402
from authorship.calibration import fit_temperature  # noqa: E402
from authorship.eeg_confidence import confident, fit_confidence  # noqa: E402
from authorship.information_share import FLOOR, bits_moved, entropy_bits, fuse, summed_share  # noqa: E402
from authorship.message_cells import COHORTS, THIRD_KEYS, SecondCohort, ThirdCohort, new_cells, normalised, stored_cells, texts_of  # noqa: E402
from authorship.ngram_language import NgramLanguage  # noqa: E402
from authorship.provenance import code_provenance, environment, require_pinned_environment  # noqa: E402
from authorship.speller_systems import (AMOUNTS, DECODERS, INTERMEDIATE, halves, neural_posteriors, person_means, product,  # noqa: E402
                                        scaled, selections, stored_priors, swapped_contexts, target_indices)
from information_account import (DRAWS, SECOND_MESSAGES, THIRD_MESSAGES, correct_prefixes, rank_correlation, squares)  # noqa: E402
from phantom_audit import _json_safe  # noqa: E402
from run_stats import CLUSTER, SEED  # noqa: E402
from share_level import WEIGHTS  # noqa: E402

NAME = "audit_archive_digest.json"
KINDS = ("rescue", "capture", "net")
COLUMNS = ("rescue", "capture", "changed", "neural_top", "fused_entropy", "prior_bits", "neural_bits", "stated_rescue", "stated_capture", "eeg_right",
           "shared_bits", "neural_entropy", "prior_entropy")
CURVES = {
    "disagreement": lambda m: m["changed"],
    "neural_confidence": lambda m: m["neural_top"],
    "posterior_entropy": lambda m: m["fused_entropy"],
    "unique_model_fraction": lambda m: summed_share(m["prior_bits"], m["neural_bits"]),
    "unique_model_bits": lambda m: m["prior_bits"],
}
NAMED, MISFIT = tuple(CURVES)[:3], "|misfit_seen"
# They learn nothing from the counts. Typed text has two forms of the forecast: following the text (``authorship.audit_text``), or with one
# trust for all letters. Contexts that are known to be right, or known to be another trial's, need one trust only.
FORECASTS = ("audit", "audit_speller_eeg", "audit_one_trust", "audit_one_trust_speller_eeg", "calibrated_sources")
FITTED = tuple(c + seen for seen in ("", MISFIT) for c in (*CURVES, "three_measures", "six_measures"))
READINGS = (*FORECASTS, "output_posterior", *FITTED, "same_speller_elsewhere", "same_text_elsewhere", "average_speller")
FULL = len(WEIGHTS) - 1  # position of weight 1
WRONG_AT = tuple(int(np.abs(WEIGHTS - w).argmin()) for w in (0.1, 0.3, 1.0))
CHANGED = {"well_matched_sessions": {"kept": True}, "other_sessions": {"kept": False}, "eeg_too_sure": {"warmth": 0.8}, "eeg_too_unsure": {"warmth": 1.25}}
LEFT_OUT = {"new_language_model": 2, "new_decoder": 0, "new_amount_of_eeg": 1}  # place in a speller's name
SAME_WORDS = "StudyB"
_SHARES = np.array(SHARES)


@dataclass
class Eeg:
    """The letters of one half: EEG posteriors of every decoder and amount [Q, letters, 36], calibrated elsewhere."""
    spellers: list
    rows: np.ndarray
    people: np.ndarray
    person: np.ndarray
    mean: np.ndarray  # [people, letters]; zeros for a person without letters
    targets: np.ndarray
    q: np.ndarray
    finer: np.ndarray


@lru_cache(maxsize=1)
def recorded_sequences() -> np.ndarray:
    """Stimulation sequences of every selection, in the order of the selections."""
    return pd.read_parquet(INTERMEDIATE / "flash_swlda8.parquet", columns=["sequence_index"])["sequence_index"].map(lambda s: len(np.unique(s))).to_numpy()


def temperatures(table, raw, priors, index, half) -> dict:
    """What calibration needs known targets for, fitted on one half: a temperature for every decoder and amount of EEG, the finer
    calibration of the same, and a temperature for every language model."""
    rows = np.flatnonzero(halves(table) == half)
    targets, context = target_indices(table)[rows], table["context_prefix"].map(index).to_numpy(int)[rows]
    return {"eeg": {k: fit_temperature(r[rows], targets) for k, r in raw.items()},
            "finer": {k: fit_confidence(r[rows], np.minimum(recorded_sequences()[rows], k[1]), targets) for k, r in raw.items()},
            "model": {m: fit_temperature(p[context], targets) for m, p in priors.items()}}


def eeg_of(table, raw, warm, half, kept=None, warmth: float = 1.0) -> Eeg:
    """The letters of one half with the EEG calibrated by ``warm``. ``kept`` marks the selections that count (default: all);
    ``warmth`` multiplies the EEG's temperature."""
    inside = halves(table) == half
    rows, groups = np.flatnonzero(inside if kept is None else inside & kept), table[CLUSTER].to_numpy()
    people = np.unique(groups[inside])
    person = np.searchsorted(people, groups[rows])
    n = np.bincount(person, minlength=len(people))
    mean = np.zeros((len(people), len(rows)))
    mean[person, np.arange(len(rows))] = 1 / n[person]
    q = np.stack([scaled(r[rows], warmth * warm["eeg"][k]) for k, r in raw.items()])
    finer = np.stack([confident(scaled(r[rows], warmth), np.minimum(recorded_sequences()[rows], k[1]), warm["finer"][k]) for k, r in raw.items()])
    return Eeg(list(raw), rows, people, person, mean, target_indices(table)[rows], q, finer)


def at_weight(p, weight):
    logs = np.log(np.maximum(p, FLOOR)) * weight
    out = np.exp(logs - logs.max(-1, keepdims=True))
    return out / out.sum(-1, keepdims=True)


def values_of(q, working, fused, targets, symbols: int = 36):
    """(measures [..., letters, COLUMNS], output, the EEG's own choice); ``symbols`` that the speller offers."""
    own, output = q.argmax(-1), fused.argmax(-1)
    neural, model = bits_moved(fused, q, working)
    changed = output != own
    at = lambda symbol: np.take_along_axis(fused, symbol[..., None], -1)[..., 0] * changed  # noqa: E731
    count = counted(q, output, targets)
    sources = np.log2(symbols * np.maximum((q * working).sum(-1), FLOOR)), entropy_bits(q), np.broadcast_to(entropy_bits(working), own.shape)
    return np.stack([count[..., 0], count[..., 1], changed, q.max(-1), entropy_bits(fused), model, neural, at(output), at(own), own == targets, *sources], -1).astype(float), output, own


def letters_read(q, p, fused, targets, keys=None, working=None):
    """(measures [letters, COLUMNS], terms [letters, GRID, 3]) of one speller; ``p`` is the prior at full weight, ``working`` the one
    that was fused (default: the same). ``keys`` are the symbols a speller offers, if not all."""
    keys = np.arange(q.shape[1]) if keys is None else keys
    values, output, own = values_of(q, p if working is None else working, fused, targets, len(keys))
    place = np.zeros(q.shape[1], int)
    place[keys] = np.arange(len(keys))
    return values, letter_terms(q[:, keys], powered(np.log2(np.maximum(p[:, keys], FLOOR))), place[output], place[own])


def mass_of(raised, q):
    """Sum of q r for every trust but the flat prior, [letters, Q, trusts], from the raised prior [letters, exponents, 36]."""
    met = np.stack([product_rows(raised, one) for one in q], 1)
    return (_SHARES * met[..., None] + (1 - _SHARES) / q.shape[-1]).reshape(*met.shape[:2], -1)


def product_rows(raised, one):
    return np.einsum("lax,lx->la", raised, one)


def chances(raised, mass, q, speller, letter, symbol):
    """Chance of a symbol given EEG and trusted prior, [changed letters, GRID]; the first trust is a flat prior."""
    r = (_SHARES * raised[letter, :, symbol][:, :, None] + (1 - _SHARES) / q.shape[-1]).reshape(len(letter), -1)
    alone = q[speller, letter, symbol][:, None]
    return np.concatenate([alone, alone * r / mass[letter, speller]], 1)


def read_spellers(eeg, contexts, priors, warm, weights, forecast=True, average=None, spread=False) -> dict:
    """Every decoder, amount and language model at every weight: ``measures`` [weight, speller, person, COLUMNS] and, with
    ``forecast``, ``terms`` and ``finer`` [weight, speller, person, GRID, 3], the latter with the finer EEG calibration.

    ``contexts`` [letters, exchanges] are rows of the prior table; several exchanges are averaged. ``average`` {(decoder, amount,
    model): temperature} fuses by the mean of the two sources in place of their product. ``spread`` adds the variance that the last
    weight's counts would have if every letter followed its chances, [speller, person, GRID, 3]."""
    n_q, n_p, letters = len(eeg.spellers), len(eeg.people), np.arange(len(eeg.rows))
    shape, share = (len(weights), n_q, len(priors), n_p), eeg.mean[eeg.person, letters]
    out = {"measures": np.zeros((*shape, len(COLUMNS)))}
    if forecast:
        out.update(terms=np.zeros((*shape, len(GRID), 3), np.float32), finer=np.zeros((*shape, len(GRID), 3), np.float32))
    if spread:
        out["spread"] = np.zeros((n_q, len(priors), n_p, len(GRID), 3))
    versions = (("terms", eeg.q), ("finer", eeg.finer)) if forecast else ()
    for m, (name, table) in enumerate(priors.items()):
        for c in contexts.T:
            p = scaled(table[c], warm["model"][name])
            if forecast:
                raised = powered(np.log2(np.maximum(p, FLOOR)))
                mass = {k: mass_of(raised, q) for k, q in versions}
                for k in mass:
                    bits = product(eeg.mean, np.log2(p.shape[1] * mass[k]).reshape(len(letters), -1)).reshape(n_p, n_q, -1)
                    out[k][:, :, m, :, 1:, 0] += bits.swapaxes(0, 1)[None]
            for w, weight in enumerate(weights):
                working = at_weight(p, weight)
                if average is None:
                    fused = fuse(eeg.q, working)
                else:
                    fused = np.stack([scaled(0.5 * (one + working), average[(*s, name)]) for s, one in zip(eeg.spellers, eeg.q)])
                values, output, own = values_of(eeg.q, working, fused, eeg.targets)
                out["measures"][w, :, m] += product(eeg.mean, values.swapaxes(0, 1).reshape(len(letters), -1)).reshape(n_p, n_q, -1).swapaxes(0, 1)
                if not forecast:
                    continue
                s, l = np.nonzero(output != own)
                add = csr_matrix((share[l], (s * n_p + eeg.person[l], np.arange(len(l)))), shape=(n_q * n_p, len(l)))
                for k, q in versions:
                    found = [chances(raised, mass[k], q, s, l, symbol[s, l]) for symbol in (output, own)]
                    for column, g in enumerate(found, 1):
                        out[k][w, :, m, :, :, column] += (add @ g).reshape(n_q, n_p, -1)
                    if spread and k == "finer" and w == len(weights) - 1:
                        square = csr_matrix((share[l] ** 2, (s * n_p + eeg.person[l], np.arange(len(l)))), shape=(n_q * n_p, len(l)))
                        r, h = found
                        for column, v in enumerate((r * (1 - r), h * (1 - h), r + h - (r - h) ** 2)):
                            out["spread"][:, m, :, :, column] += (square @ v).reshape(n_q, n_p, -1)
    without = eeg.mean.sum(1) == 0
    for k, x in out.items():
        x /= contexts.shape[1]
        x[(slice(None),) * (2 if k == "spread" else 3) + (without,)] = np.nan
        flat = x.reshape(-1, *x.shape[2:]) if k == "spread" else x.reshape(x.shape[0], -1, *x.shape[3:])
        out[k] = flat
    return {**out, "names": [(*s, m) for s in eeg.spellers for m in priors], "people": list(eeg.people), "letters": len(letters)}


def average_temperatures(eeg, contexts, priors, warm) -> dict:
    """Temperature of the averaged posterior of every speller on the letters it is fitted with."""
    out = {}
    for name, table in priors.items():
        p = scaled(table[contexts[:, 0]], warm["model"][name])
        out.update({(*s, name): fit_temperature(0.5 * (q + p), eeg.targets) for s, q in zip(eeg.spellers, eeg.q)})
    return out


def stated_and_observed(eeg, contexts, priors, warm, position) -> dict:
    """Among the changed letters of all spellers at full weight, by tenths of the stated chance: (letters, sum of the stated
    chances, letters for which it was so), for rescues and captures. ``position`` holds each speller's trust; first exchange only."""
    out, at = {k: np.zeros((3, 10)) for k in KINDS[:2]}, position.reshape(len(eeg.spellers), len(priors))
    for m, (name, table) in enumerate(priors.items()):
        p = scaled(table[contexts[:, 0]], warm["model"][name])
        raised = powered(np.log2(np.maximum(p, FLOOR)))
        mass, output, own = mass_of(raised, eeg.finer), fuse(eeg.q, p).argmax(-1), eeg.q.argmax(-1)
        s, l = np.nonzero(output != own)
        for kind, symbol in (("rescue", output), ("capture", own)):
            g = chances(raised, mass, eeg.finer, s, l, symbol[s, l])[np.arange(len(l)), at[s, m]]
            place = np.minimum((10 * g).astype(int), 9)
            out[kind] += np.stack([np.bincount(place, w, 10) for w in (np.ones(len(l)), g, symbol[s, l] == eeg.targets[l])])
    return out


def perfect_error(data, position) -> dict:
    """The mean error that is left if every letter follows the forecast's chances: mean of a normal deviate's absolute value."""
    of = np.take_along_axis(data["spread"], position[:, None, None, None], 2)[:, :, 0]
    n = np.isfinite(of[..., 0]).sum(1)
    return {kind: float(np.sqrt(2 / np.pi * np.nansum(of[..., i], 1) / n ** 2).mean()) for i, kind in enumerate(KINDS)}


def of_persons(data, w: int) -> np.ndarray:
    """Chances of rescues and captures of every person under the trust of everybody, [speller, person, 2]."""
    if "follows_common" in data:
        return data["follows_common"][w]
    position = averages(data, w)["audit"]["position"]
    return np.take_along_axis(data[versions_of(data)["audit"]][w].astype(float), position[:, None, None, None], 2)[:, :, 0, 1:]


def by_eeg_accuracy(data, w: int) -> dict:
    """Forecast minus count in the thirds of the people with the least, middling and most accurate EEG, mean over the spellers."""
    values, own = data["measures"][w], of_persons(data, w)
    accuracy, sums = values[..., COLUMNS.index("eeg_right")], {k: [] for k in (*KINDS, "eeg_right")}
    for s in range(len(values)):
        order = [i for i in np.argsort(accuracy[s], kind="stable") if np.isfinite(accuracy[s, i])]
        for part in np.array_split(order, 3):
            r, c = (own[s, part, i] - values[s, part, COLUMNS.index(k)] for i, k in enumerate(KINDS[:2]))
            for k, x in (("rescue", r), ("capture", c), ("net", r - c), ("eeg_right", accuracy[s, part])):
                sums[k].append(x.mean())
    return {k: np.reshape(v, (-1, 3)).mean(0).tolist() for k, v in sums.items()}


class OtherPeoplesTemperature(ThirdCohort):
    """The third cohort with every person's EEG temperature from the other four people instead of the same person's other visits."""

    def __init__(self) -> None:
        super().__init__()
        rows = normalised(np.load(COHORTS / "third.npz")["evidence"][:, [i for i in range(28) if i != 26]])  # 26 is the delete key
        within, temperature = np.array([THIRD_KEYS.index(t) for t in self.targets]), np.ones(len(rows))
        for person in self.people:
            mine = self.person == person
            temperature[mine] = fit_temperature(rows[~mine], within[~mine])
        self.recorded[:, THIRD_KEYS] = scaled(rows, temperature)


def further_cohorts() -> dict:
    """The second and third cohort with the correct text so far as context, as in ``information_account.further_spellers``; the third once
    more with temperatures from other people."""
    table, language, rng = selections("swlda8"), NgramLanguage(), np.random.default_rng(SEED)
    everyday = texts_of(stored_cells("everyday", (0, 1), table))
    second, third = SecondCohort(), ThirdCohort()
    cells = {"second_cohort": new_cells(second.people, everyday, SECOND_MESSAGES, second.person, second.targets, rng, same_symbol=False),
             "third_cohort": new_cells(third.people, [t for t in everyday if not any(c.isdigit() for c in t)], THIRD_MESSAGES, third.person, third.targets, rng, least=3)}
    cells["third_cohort_others"] = cells["third_cohort"]
    neural = {"second_cohort": {k: second.posteriors(cells["second_cohort"], k) for k in second.amounts}, "third_cohort": {"all": third.posteriors(cells["third_cohort"])},
              "third_cohort_others": {"all": OtherPeoplesTemperature().posteriors(cells["third_cohort"])}}
    temperature, out = {n: language.temperature(n, table, np.arange(len(table))) for n in language.models}, {}
    for cohort, c in cells.items():
        texts, place = np.unique(correct_prefixes(c), return_inverse=True)
        fewer = cohort != "second_cohort"
        keys, mean, measures, terms = (np.array(sorted(THIRD_KEYS)) if fewer else None), person_means(c.people)[1], [], []
        for n in language.models:
            rows = np.stack([(third.restricted if fewer else np.asarray)(language.prior(t, n)) for t in texts])
            p = scaled(rows, temperature[n])
            if keys is not None:  # the floor of ``scaled`` leaves a trace on keys that do not exist
                p = np.stack([third.restricted(r) for r in p])
            for q in neural[cohort].values():
                a, b = letters_read(q, p[place], fuse(q, p[place]), c.targets, keys)
                measures.append(product(mean, a))
                terms.append(product(mean, b.reshape(len(b), -1)).reshape(len(mean), len(GRID), 3))
        out[cohort] = {"measures": np.array(measures)[None], "terms": np.array(terms)[None], "letters": len(c.targets), "people": list(np.unique(c.people))}
    return out


# ---- forecasts, curves and their errors

def versions_of(data) -> dict:
    """{name: key of the terms} of the forecasts with one trust for all letters. Where the forecast also follows the text, that form is
    called ``audit``; where there is one calibration of the EEG only, that one is the main one."""
    name = "audit_one_trust" if "follows" in data else "audit"
    return {name: "finer", f"{name}_speller_eeg": "terms"} if "finer" in data else {name: "terms"} if "terms" in data else {}


def averages(data, k: int, people=None) -> dict:
    """Means over the participants at one weight: {column: [spellers]} and, where there are terms, the forecasts without targets.
    ``people`` says how much each participant counts."""
    values = data["measures"][k]
    people = np.ones(values.shape[1]) if people is None else np.asarray(people, float)
    ok = np.isfinite(values[..., 0]) * people
    out = dict(zip(COLUMNS, (np.einsum("spc,sp->sc", np.nan_to_num(values), ok) / ok.sum(1)[:, None]).T))
    for name, key in versions_of(data).items():
        out[name] = read(over_people(data[key][k], people).astype(float))
    if "terms" in data:
        terms = over_people(data["terms"][k], people).astype(float)
        out["calibrated_sources"] = {"rescue": terms[:, FACE_VALUE, 1], "capture": terms[:, FACE_VALUE, 2]}
    if "follows" in data:
        crowd = np.flatnonzero((data["crowds"] == people).all(1))
        if not len(crowd):
            raise ValueError("no forecast was made for these participants together")
        for label in ("", "_speller_eeg"):
            if f"follows{label}" in data:
                found = data[f"follows{label}"][k][:, crowd[0]]
                out[f"audit{label}"] = {"rescue": found[:, 0], "capture": found[:, 1], "trusts": data[f"follows_fit{label}"][k]}
    return out


def pooled(several) -> dict:
    """The measures of several sets of spellers, one after the other."""
    return {c: np.concatenate([m[c] for m in several]) for c in COLUMNS}


def truth(m, kind):
    return m["rescue"] - m["capture"] if kind == "net" else m[kind]


def curve(x_from, y_from, x_to):
    """A monotone map, rising or falling as the fitting spellers show."""
    varies = np.ptp(x_from) > 0 and np.ptp(y_from) > 0
    sign = (np.sign(rank_correlation(x_from, y_from)) if varies else 0.0) or 1.0
    return IsotonicRegression(out_of_bounds="clip").fit(sign * x_from, y_from).predict(sign * x_to)


def forecasts(fit, b, kind: str, groups=None) -> dict:
    """{reading: [spellers]} for the spellers of ``b``. ``fit`` holds the averages that curves are fitted to, the same together with
    misfitting text, or None, and, if there are any, those of the same spellers in the fitting participants on the text of ``b``.
    ``groups``, a label per speller, leaves every group out of the fit that reads it."""
    a, seen, same = (*fit, None)[:3]
    n, low = len(b["changed"]), -b["changed"] if kind == "net" else 0.0
    out = {r: truth(b[r], kind) for r in FORECASTS if r in b}
    out["output_posterior"] = truth({k: b[f"stated_{k}"] for k in ("rescue", "capture")}, kind)
    together = lambda m: np.column_stack([CURVES[c](m) for c in NAMED])  # noqa: E731
    only = lambda m, rows: {k: m[k][rows] for k in (*KINDS[:2], *changed_letters.SIX) if k in m}  # noqa: E731
    for label, source in (("", a), (MISFIT, seen)):
        if source is None:
            continue
        y = truth(source, kind)
        of = None if groups is None else np.tile(groups, len(y) // len(groups))
        parts = [(np.ones(len(y), bool), np.ones(n, bool))] if groups is None else [(of != g, groups == g) for g in np.unique(groups)]
        fits = {**{c: lambda f, r, c=c: curve(CURVES[c](source)[f], y[f], CURVES[c](b)[r]) for c in CURVES},
                "three_measures": lambda f, r: squares(together(source)[f], y[f], together(b)[r]),
                "six_measures": lambda f, r: truth(changed_letters.read(changed_letters.fitted(*[only(source, f)] * 2), only(b, r)), kind)}
        for name, one in fits.items():
            found = np.empty(n)
            for f, r in parts:
                found[r] = one(f, r)
            out[name + label] = np.clip(found, low, b["changed"])
        if label == "":
            out["average_speller"] = np.empty(n)
            for f, r in parts:
                out["average_speller"][r] = y[f].mean()
            if groups is None and len(y) == n:
                out["same_speller_elsewhere"] = y
    if same is not None and groups is None:
        out["same_text_elsewhere"] = truth(same, kind)
    return out


def accuracy(forecast, count) -> dict:
    error = np.abs(forecast - count)
    return {"mean_error": float(error.mean()), "median_error": float(np.median(error)), "largest_error": float(error.max()),
            "mean_difference": float((forecast - count).mean()), "rank": rank_correlation(forecast, count)}


def net_losses(forecast, count) -> dict:
    """Spellers whose language model leaves fewer letters right than the EEG alone, and those for which a forecast says so."""
    lost, said = count < 0, forecast < 0
    return {"counted": int(lost.sum()), "found": int((lost & said).sum()), "called_wrongly": int((said & ~lost).sum()), "spellers": len(count)}


def compared(pairs, groups=None) -> dict:
    """Accuracy of every reading for (fit, read) averages, pooled over the pairs."""
    out = {}
    for kind in KINDS:
        found, count = [forecasts(fit, b, kind, groups) for fit, b in pairs], [truth(b, kind) for _, b in pairs]
        every = np.concatenate(count)
        out[kind] = {"counted": {"mean": float(every.mean()), "lowest": float(every.min()), "highest": float(every.max())},
                     "readings": {r: {**accuracy(np.concatenate([f[r] for f in found]), every),
                                      "mean_error_by_half": [float(np.abs(f[r] - c).mean()) for f, c in zip(found, count)],
                                      **({"net_losses": net_losses(np.concatenate([f[r] for f in found]), every)} if kind == "net" else {})} for r in found[0]}}
    return out


def jackknife(point: float, left_out: dict, least: float = -np.inf) -> dict:
    """95% interval of a value from its values with one participant left out, {group of participants: [values]}: Student's t with Welch's
    degrees of freedom. ``least`` is the smallest value there can be."""
    n = np.array([len(v) for v in left_out.values()])
    variance = np.array([(len(v) - 1) / len(v) * ((np.array(v) - np.mean(v)) ** 2).sum() for v in left_out.values()])
    total = variance.sum()
    half = student.ppf(0.975, total ** 2 / (variance ** 2 / (n - 1)).sum()) * np.sqrt(total) if total > 0 else 0.0
    return {"estimate": float(point), "ci_low": float(max(point - half, least)), "ci_high": float(point + half)}


def with_intervals(build, people: dict, groups=None) -> dict:
    """``compared`` with intervals. ``build(weights)`` returns the pairs for {group: how much each participant counts}; ``people``
    holds the weights of everybody, and each of them with a weight is left out once."""
    out, left = compared(build(people), groups), {}
    for g, w in people.items():
        left[g] = []
        for i in np.flatnonzero(w):
            one = {**people, g: np.where(np.arange(len(w)) == i, 0.0, w)}
            left[g].append({kind: {r: v["mean_error"] for r, v in of["readings"].items()} for kind, of in compared(build(one), groups).items()})
    for kind, of in out.items():
        base = of["readings"]["audit"]["mean_error"]
        for r, entry in of["readings"].items():
            entry["mean_error_interval"] = jackknife(entry["mean_error"], {g: [d[kind][r] for d in v] for g, v in left.items()}, least=0.0)
            if r != "audit":
                entry["error_minus_audit"] = jackknife(entry["mean_error"] - base, {g: [d[kind][r] - d[kind]["audit"] for d in v] for g, v in left.items()})
    return out


# ---- the work

@lru_cache(maxsize=1)
def recordings():
    table = selections("swlda8")
    priors, index = stored_priors()
    return table, {(d, a): rows for d in DECODERS for a, rows in zip(AMOUNTS, neural_posteriors(d))}, priors, index


def well_matched(table) -> np.ndarray:
    """Selections of the sessions in which the rebuilt classifier made at least 90% of the archived choices."""
    _, code = np.unique((table[CLUSTER] + "|" + table["session_id"].astype(str)).to_numpy(), return_inverse=True)
    same = neural_posteriors("swlda8", AMOUNTS[-1:])[0].argmax(1) == target_indices(table, "archive_selected_symbol")
    return (10 * np.bincount(code, same) >= 9 * np.bincount(code))[code]


def summarised(data, weights, detail=False) -> dict:
    """What the comparison needs: the last weight in full, the averages at every weight."""
    last = len(weights) - 1
    out = {**{k: data[k][last:] for k in ("measures", "terms", "finer") if k in data}, "names": data["names"], "people": data["people"], "letters": data["letters"],
           "by_weight": {f"{w:g}": averages(data, i) for i, w in enumerate(weights)}}
    return {**out, "eeg_accuracy": by_eeg_accuracy(data, last)} if detail else out


def prepared(job) -> dict:
    """One kind of data with everything calibrated in half ``h``; runs in a process of its own."""
    what, h = job
    table, raw, priors, index = recordings()
    warm, other = temperatures(table, raw, priors, index, h), "BA"["AB".index(h)]
    own, exchanged = table["context_prefix"].map(index).to_numpy(int)[:, None], swapped_contexts(index, DRAWS, len(table))
    usable, few = (exchanged >= 0).all(1), WEIGHTS[list(WRONG_AT)]
    if what in ("learn", "learn_wrong"):
        eeg = eeg_of(table, raw, warm, h, usable if what == "learn_wrong" else None)
        weights = few if what == "learn_wrong" else WEIGHTS
        return summarised(read_spellers(eeg, (exchanged if what == "learn_wrong" else own)[eeg.rows], priors, warm, weights, forecast=False), weights)
    if what == "averaging":
        fit, use = (eeg_of(table, raw, warm, x) for x in (h, other))
        t = average_temperatures(fit, own[fit.rows], priors, warm)
        return {k: summarised(read_spellers(e, own[e.rows], priors, warm, WEIGHTS[FULL:], forecast=k == "read", average=t), WEIGHTS[FULL:]) for k, e in (("learn", fit), ("read", use))}
    change = dict(CHANGED.get(what, {}))
    if "kept" in change:
        change["kept"] = well_matched(table) == change["kept"]
    if what == "wrong_context":
        change["kept"] = usable
    eeg = eeg_of(table, raw, warm, other, **change)
    contexts = (exchanged if what == "wrong_context" else own)[eeg.rows]
    weights = WEIGHTS if what == "right_context" else few if what == "wrong_context" else WEIGHTS[FULL:]
    data = read_spellers(eeg, contexts, priors, warm, weights, spread=what != "wrong_context")
    out, m = summarised(data, weights, detail=True), averages(data, len(weights) - 1)
    out["stated_and_observed"] = {k: v.tolist() for k, v in stated_and_observed(eeg, contexts, priors, warm, m["audit"]["position"]).items()}
    if "spread" in data:
        out["perfect_error"] = perfect_error(data, m["audit"]["position"])
    return out


def trust_given(read_) -> dict:
    """The trust that the unlabelled letters support, over the spellers: exponent, share, and how often there is none; where the forecast
    follows the text, that after right text, the one after an error, and the recovery."""
    def of(positions):
        pairs = np.array([GRID[int(i)] for i in positions])
        none = pairs[:, 0] == 0
        return {"none": float(none.mean()), "median_exponent": float(np.median(pairs[:, 0])), "median_share": float(np.median(np.where(none, 0.0, pairs[:, 1])))}
    if "trusts" not in read_[0]["audit"]:
        return of(np.concatenate([m["audit"]["position"] for m in read_]))
    right, wrong, recovery = np.concatenate([m["audit"]["trusts"] for m in read_]).astype(int).T
    return {**of(right), "after_an_error": of(wrong), "median_recovery": float(np.median(RECOVERY[recovery]))}


def points_of(read_) -> dict:
    return {kind: {"forecast": np.round(np.concatenate([truth(m["audit"], kind) for m in read_]), 5).tolist(),
                   "counted": np.round(np.concatenate([truth(m, kind) for m in read_]), 5).tolist()} for kind in KINDS}


def setting(job):
    """One setting at full weight with intervals; runs in a process of its own. ``same``: the spellers of ``use`` in the fitting
    participants, with the same kind of text."""
    name, learn, wrong, same, use, people, groups = job
    if len(use) == 2:  # both directions within the first cohort

        def build(w):
            pairs = []
            for i, (h, other) in enumerate(("AB", "BA")):
                a = averages(learn[i], 0, w[h])
                seen = None if wrong is None else pooled([a, averages(wrong[i], 0, w[h])])
                pairs.append(((a, seen, None if same is None else averages(same[i], 0, w[h])), averages(use[i], 0, w[other])))
            return pairs
    else:  # a further cohort, read with curves from the whole first one

        def build(w):
            both = np.concatenate([w["A"], w["B"]])
            a = averages({"measures": np.concatenate([d["measures"] for d in learn], 2)}, 0, both)
            seen = None if wrong is None else pooled([a, averages({"measures": np.concatenate([d["measures"] for d in wrong], 2)}, 0, both)])
            return [((a, seen), averages(use[0], 0, w["cohort"]))]
    return name, with_intervals(build, people, groups)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output", type=Path, default=PROJECT / "output" / NAME)
    parser.add_argument("--allow-unpinned", action="store_true")
    args = parser.parse_args(argv)
    started, pinned = time.time(), require_pinned_environment(allow=args.allow_unpinned)
    wanted = [(what, h) for what in ("right_context", "wrong_context", "learn_wrong", "learn", "averaging", *CHANGED) for h in "AB"]
    with ProcessPoolExecutor(2) as pool:
        ready = dict(zip(wanted, pool.map(prepared, wanted)))
        print(f"all spellers read, {time.time() - started:.0f} s", flush=True)
        further, names = further_cohorts(), ready["right_context", "A"]["names"]
        slim = lambda d: {k: d[k] for k in ("measures", "terms", "finer") if k in d}  # noqa: E731
        learn, wrong = ([slim(ready[what, h]) for h in "AB"] for what in ("learn", "learn_wrong"))
        people = {h: np.ones(learn[i]["measures"].shape[2]) for i, h in enumerate("AB")}
        elsewhere = {h: np.array([0.0 if p.startswith(SAME_WORDS) else 1.0 for p in ready["learn", h]["people"]]) for h in "AB"}
        groups = {s: np.array([str(n[i]) for n in names]) for s, i in LEFT_OUT.items()}
        use = {what: [slim(ready[what, h]) for h in "AB"] for what in ("right_context", "wrong_context", *CHANGED)}
        averaged = {k: [slim(ready["averaging", h][k]) for h in "AB"] for k in ("learn", "read")}
        jobs = [("other_people", learn, wrong, learn, use["right_context"], people, None), *((s, learn, wrong, None, use["right_context"], people, g) for s, g in groups.items()),
                ("wrong_context", learn, wrong, wrong, use["wrong_context"], people, None), *((s, learn, wrong, learn, use[s], people, None) for s in CHANGED),
                ("without_study_b", learn, wrong, learn, use["right_context"], elsewhere, None), ("wrong_context_without_study_b", learn, wrong, wrong, use["wrong_context"], elsewhere, None),
                ("averaging|fitted_on_averaging", averaged["learn"], None, averaged["learn"], averaged["read"], people, None),
                ("averaging|carried_from_the_product", learn, wrong, averaged["learn"], averaged["read"], people, None),
                *((c, learn, wrong, None, [slim(d)], {**people, "cohort": np.ones(d["measures"].shape[2])}, None) for c, d in further.items())]
        full = dict(pool.map(setting, jobs))
    print(f"compared at full weight, {time.time() - started:.0f} s", flush=True)

    every, at = {}, lambda what, w: [ready[what, h]["by_weight"].get(f"{w:g}") for h in "AB"]
    for w in WEIGHTS:
        a, x = at("learn", w), at("learn_wrong", w)
        fit = [(m, None if n is None else pooled([m, n])) for m, n in zip(a, x)]
        for s, what, g in (("other_people", "right_context", None), ("wrong_context", "wrong_context", None), *((s, "right_context", g) for s, g in groups.items())):
            b = at(what, w)
            if b[0] is not None:
                every.setdefault(s, {})[f"{w:g}"] = compared(list(zip(fit, b)), g)
    read_ = {**{s: at(s, 1.0) for s in ("right_context", "wrong_context", *CHANGED)}, **{c: [averages(d, 0)] for c, d in further.items()}}
    digest = {"description": __doc__, "spellers_per_half": len(names), "spellers": ["|".join(map(str, n)) for n in names], "weights": WEIGHTS.tolist(),
              "readings": READINGS, "grid": GRID, "exponents": EXPONENTS, "shares": SHARES,
              "participants": {**{h: len(p) for h, p in people.items()}, **{f"{h}_without_study_b": int(p.sum()) for h, p in elsewhere.items()}, **{c: len(d["people"]) for c, d in further.items()}},
              "letters": {**{s: [ready[s, h]["letters"] for h in "BA"] for s in ("right_context", "wrong_context", *CHANGED)}, **{c: d["letters"] for c, d in further.items()}},
              "full_weight": full, "every_weight": every, "points": {s: points_of(m) for s, m in read_.items()}, "trust": {s: trust_given(m) for s, m in read_.items()},
              "perfect_error": {s: {f"read_in_{o}": ready[s, h]["perfect_error"] for h, o in ("AB", "BA")} for s in ("right_context", *CHANGED)},
              "by_eeg_accuracy": {s: {f"read_in_{o}": ready[s, h]["eeg_accuracy"] for h, o in ("AB", "BA")} for s in ("right_context", "wrong_context")},
              "stated_and_observed": {s: {k: np.sum([ready[s, h]["stated_and_observed"][k] for h in "AB"], 0).tolist() for k in KINDS[:2]} for s in ("right_context", "wrong_context", *CHANGED)},
              "eeg_calibration": {h: {"|".join(map(str, k)): v for k, v in temperatures(*recordings(), h)["finer"].items()} for h in "AB"},
              "seed": SEED, "pinned_environment": pinned, **code_provenance(), "environment": environment()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(_json_safe(digest), indent=1, sort_keys=True) + "\n")
    if args.output == PROJECT / "output" / NAME:
        shutil.copyfile(args.output, PROJECT / "results" / "digests" / NAME)
    print(f"wrote {args.output} in {time.time() - started:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
