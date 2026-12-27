"""The forecast of overturned letters as a rule for the language model's weight.

``share_level.py`` and ``label_free_weight.py`` compare rules that set one weight per speller from unlabelled letters. Seven more stand
beside them here, in the same settings and with the same letters:

  ``audit``: going up from the smallest weight, the first one at which the letters that the forecast of ``audit_typed.py`` expects to be
     lost reach the accepted share (1, 2 or 3%); the largest weight where they never do. The forecast is made at every weight from the
     letters typed at that weight, and nothing is learned from the counts of others;
  ``audit_one_trust``: the same with one trust in the language model for all letters;
  ``six_measures``: the first weight, going up, at which the letters that the regression on six measures (``authorship.changed_letters``)
     expects to be lost reach the accepted share; it is learned from the counts of other participants with everyday text at every weight, and once more
     (``six_measures|misfit_seen``) with the other kinds of text added, the one that is read left out;
  ``most_forecast_gain``: the weight at which the forecast gains the most letters, corrected minus overturned, whatever it loses;
  ``capped``: the smaller of the weights that the NCF curve and the neural-confidence curve give;
  ``tuned_or_smallest``: one tuned weight for all spellers, and the smallest weight where mean shared bits at the tuned weight are
     below zero.

Settings: n-gram spellers of the first cohort, two further ALS cohorts, four language models that had no part in the learning; names,
random strings and digit strings with the weight kept from everyday text and with a weight set from that text's own unlabelled
letters. Rules that accept the same loss do not lose the same number of letters. Every rule with a target is therefore also read at
32 accepted losses: ``gain_at_equal_loss`` where the actual mean loss is 2%, ``loss_at_equal_gain`` where the mean gain is that of
one tuned weight at 2%.

One person at a time: the weight comes from a participant's first 25, 50, 100 or 200 letters, or from all letters that set a weight, and
gain and loss are counted in the participant's other messages; ``apart`` counts only letters whose recordings had no part in the
weight. ``above_5_percent`` is the share of person-speller pairs that lose more than 5% of letters.

By amount of EEG: gain, loss and accuracy after 1, 2, 3, 5 and all sequences, and the seconds of flashing that the EEG alone would
need more to be as accurate.

Input: output/intermediate/audit_typed_<group>_<half>.npz from ``audit_typed.py``. The gains of the rules of
``share_level.py`` must equal those stored there. Intervals resample participants in the group that a rule is learned from and in the group that uses it; for one
person at a time they resample participants and keep the rules as learned.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
for entry in (PROJECT, PROJECT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from audit_archive import MISFIT  # noqa: E402
from audit_typed import APART, EVERY, FIRST, SETTING, TEXTS, audited, misfit_for, participants_drawn  # noqa: E402
from authorship import changed_letters  # noqa: E402
from authorship.audit import BITS, CAPTURE, RESCUE, over_people, read, trusted  # noqa: E402
from authorship.free_text import MEASURES  # noqa: E402
from authorship.level_control import fit_level, picks, weighted  # noqa: E402
from authorship.message_cells import THIRD_KEYS, SecondCohort, ThirdCohort, new_cells, stored_cells, texts_of  # noqa: E402
from authorship.ngram_language import ORDERS, NgramLanguage  # noqa: E402
from authorship.provenance import code_provenance, environment, require_pinned_environment  # noqa: E402
from authorship.speller_systems import AMOUNTS, interval, selections  # noqa: E402
from authorship.spelling_time import seconds_after, seconds_to_reach  # noqa: E402
from label_free_weight import LABEL_FREE, RULES as OLD, SHARED, as_in_main, best_and_shortfall, reading  # noqa: E402
from message_divisions import EQUAL, SWEEP  # noqa: E402
from phantom_audit import _json_safe  # noqa: E402
from run_stats import CLUSTER, INTERMEDIATE, N_BOOTSTRAP, SEED  # noqa: E402
from share_level import (AIMS, NAME as MAIN, NAME_NEURAL as MAIN_NEURAL, NEW_ORDERS, OTHER_TEXTS, OWN, PASSES, WEIGHTS,  # noqa: E402
                         WEIGHTS_NEURAL, letter_sets, positions, resampled, rules)
from share_level_one_person import CURVE, LIMIT, MODELS  # noqa: E402

NAME = "audit_weight_digest.json"
AUDITS, MOST, SIX = ("audit", "audit_one_trust"), "most_forecast_gain", ("six_measures", f"six_measures{MISFIT}")
RULES = (*OLD, *AUDITS, *SIX, MOST, "capped", "tuned_or_smallest")
WITHOUT_TARGET = (LABEL_FREE, "usual_fusion", MOST)  # no accepted loss to vary
FOUR = ("first_cohort", "second_cohort", "third_cohort", "unseen_models")
PERCENT = [f"{round(100 * a)}%" for a in AIMS]
SETS = {"25": FIRST[0], "50": FIRST[1], "100": FIRST[2], "200": FIRST[3], "all": SETTING}


# ---- rules

def forecast(terms, people=None) -> np.ndarray:
    """Forecast shares of corrected and overturned letters [speller, weight, 2] with one trust for all letters, from the mean terms
    [speller, weight, participant, GRID, 3]."""
    of = read(over_people(terms, people).astype(float))
    return np.stack([of["rescue"], of["capture"]], -1)


def drawn_forecast(terms, draws, block: int = 250) -> np.ndarray:
    """``forecast`` for many draws of participants [draw, participant] at once: [draw, speller, weight, 2]."""
    s, w, people, grid, _ = terms.shape
    ok = np.isfinite(terms[..., 0, 0])
    flat = {i: np.nan_to_num(terms[..., i]).transpose(0, 1, 3, 2).reshape(-1, people).astype(np.float32) for i in (BITS, RESCUE, CAPTURE)}
    out = np.empty((len(draws), s, w, 2))
    for start in range(0, len(draws), block):
        d = np.asarray(draws[start:start + block], np.float32)
        n = np.einsum("swp,rp->rsw", ok, d)[..., None]
        with np.errstate(all="ignore"):
            mean = {i: (x @ d.T).T.reshape(len(d), s, w, grid) / n for i, x in flat.items()}
        position = trusted(mean[BITS])[..., None]
        out[start:start + block] = np.concatenate([np.take_along_axis(mean[i], position, -1) for i in (RESCUE, CAPTURE)], -1)
    return out


def told(found, k: int, keep=slice(None), alone: bool = False) -> dict:
    """What the forecasts say from the letters of set ``k``, {rule: [speller, weight, 2]}, or with every participant ``alone``
    {rule: [speller, weight, participant, 2]}; ``found`` is the output of ``audit_typed.audited``."""
    i = list(found["read_sets"]).index(k)
    terms = found["finer" if "finer" in found else "terms"][keep, :, i]
    if not alone:
        return {"audit": found["follows"][keep, :, i, 0], "audit_one_trust": forecast(terms)}
    one = read(np.nan_to_num(terms).astype(float))
    return {"audit": found["follows_alone"][keep, :, i], "audit_one_trust": np.stack([one["rescue"], one["capture"]], -1)}


def six_of(rows, people=None, k: int = SETTING) -> dict:
    """What the regression on six measures reads in the letters of set ``k``, [speller, typed weight] each, and the counts that it learns."""
    mean = weighted(rows[:, :, k], people)
    return {name: mean[..., MEASURES.index(of)] for name, of in (*((m, m) for m in changed_letters.SIX), ("rescue", "rescue"), ("capture", "harm"))}


def learned_rules(of: dict, people=None) -> dict:
    """{text that is read: {"main" or "sweep": what every rule has learned}} from ``of`` {text: rates of the participants that set the rules}.
    Only the second regression depends on the text: it has seen every kind except the one that is read."""
    c, seen = read_rules(of["everyday"], None, people), {k: six_of(rows, people, EVERY[k]) for k, rows in of.items()}
    base = {name: rules(c, aims) for name, aims in (("main", AIMS), ("sweep", SWEEP))}

    def fit(kinds):
        together = {m: np.concatenate([seen[k][m] for k in kinds]) for m in seen["everyday"]}
        return changed_letters.fitted(together, together)
    alone = fit(TEXTS[:1])
    return {k: {name: {**b, SIX[0]: alone, SIX[1]: fit((TEXTS[0], *misfit_for(k)))} for name, b in base.items()} for k in of}


def read_rules(rows, said=None, people=None, weights=WEIGHTS, sets=(0, 1), also=None, others=None) -> dict:
    """``label_free_weight.reading`` with mean shared bits at every weight and the forecasts ``said`` {rule: [speller, typed weight, 2]}."""
    c = reading(rows, people, weights, sets, also, others)
    log, fine = np.log(weights), np.log(c["weight"])
    step = np.stack([np.interp(fine, log, e) for e in np.eye(len(log))])
    c["shared"] = weighted(rows[:, :, sets[0]], people)[..., SHARED] @ step
    c["six"], c["step"] = six_of(rows, people, sets[0]), step
    for name, x in (said or {}).items():
        c["dial"][name] = np.maximum.accumulate(x[..., 1] @ step, 1)
    if "audit" in (said or {}):
        c["forecast_gain"] = (said["audit"][..., 0] - said["audit"][..., 1]) @ step
    return c


def chosen(c, rule: str, learned, aims) -> np.ndarray:
    """Grid position of the weight that each speller gets at every accepted loss, [speller, aims]."""
    if rule in (LABEL_FREE, MOST):
        return np.repeat((c["largest"] if rule == LABEL_FREE else c["forecast_gain"].argmax(1))[:, None], len(aims), 1)
    if rule == "usual_fusion":
        return np.full((len(c["harm"]), len(aims)), np.abs(np.log(c["weight"])).argmin())
    if rule in AUDITS:
        return picks(c["dial"][rule], aims)
    if rule in SIX:
        return picks(np.maximum.accumulate(changed_letters.read(learned[rule], c["six"])["capture"] @ c["step"], 1), aims)
    if rule == "capped":
        return np.minimum(chosen(c, CURVE, learned, aims), chosen(c, "confidence_fitted", learned, aims))
    if rule == "tuned_or_smallest":
        j = chosen(c, "fixed_weight", learned, aims)
        return np.where(np.take_along_axis(c["shared"], j, 1) < 0, 0, j)
    return positions(c, rule, learned[rule])


def available(pairs, names):
    """The rules that can be read: those of the forecast only where there is one."""
    return [r for r in names if all(r in c["dial"] if r in AUDITS else r != MOST or "forecast_gain" in c for c, _ in pairs)]


def won_and_lost(pairs, rule, aims, which="main") -> tuple:
    """(loss, gain) [speller, aims] of the pooled spellers of (curves, {sweep name: learned rules}) pairs."""
    parts = [(c, chosen(c, rule, l[which], aims)) for c, l in pairs]
    return tuple(np.concatenate([np.take_along_axis(c[k], j, 1) for c, j in parts]) for k in ("harm", "gain"))


def at_level(level: float, x, y) -> float:
    """``y`` where ``x``, which grows from one entry to the next, passes a level; NaN if it never does."""
    return float(np.interp(level, np.maximum.accumulate(x), y, left=np.nan, right=np.nan))


def outcomes(pairs, names=RULES, by_amount: bool = True) -> dict:
    """Per rule over the pooled spellers: gain, loss and largest loss at the three accepted losses; gain at an actual loss of 2%; loss at
    the gain that one tuned weight has at 2%; ``by_amount``: gain, loss and the EEG's own accuracy (accepted loss 2%) for every amount of
    EEG, of spellers that go amount by amount."""
    two = AIMS.index(0.02)
    out, tuned = {}, won_and_lost(pairs, "fixed_weight", AIMS)[1].mean(0)[two]
    of_amounts = lambda x: x.reshape(-1, len(AMOUNTS)).mean(0).tolist()  # noqa: E731
    for rule in available(pairs, names):
        lost, won = won_and_lost(pairs, rule, AIMS)
        out[rule] = {"gain": won.mean(0).tolist(), "loss": lost.mean(0).tolist(), "worst_loss": lost.max(0).tolist()}
        if by_amount:
            out[rule].update(gain_by_amount=of_amounts(won[:, two]), loss_by_amount=of_amounts(lost[:, two]))
        if rule not in WITHOUT_TARGET and rule != OWN:
            lost, won = (x.mean(0) for x in won_and_lost(pairs, rule, SWEEP, "sweep"))
            out[rule].update(gain_at_equal_loss=at_level(EQUAL, lost, won), loss_at_equal_gain=at_level(tuned, won, lost))
    if by_amount:
        out["eeg_alone"] = {"accuracy_by_amount": of_amounts(np.concatenate([c["eeg_correct"][:, 0] for c, _ in pairs]))}
    return out


# ---- one person at a time

def of_each_person(rows, said, learned, k: int, count: int, aims, weights, names) -> dict:
    """{rule: (loss, gain) [2, participant, speller, aims]} when each participant's letters of set ``k`` set the weight and those of
    set ``count`` are counted. ``learned`` belongs to ``aims``, ``said`` {rule: [speller, weight, participant, 2]} to set ``k``."""
    found = {rule: np.full((2, rows.shape[3], len(rows), len(aims)), np.nan) for rule in names}
    for p in range(rows.shape[3]):
        if np.isfinite(rows[:, :, [k, count], p, 0]).all():
            c = read_rules(rows[:, :, :, p:p + 1], {r: v[:, :, p] for r, v in said.items()}, None, weights, (k, count))
            for rule in names:
                j = chosen(c, rule, learned, aims)
                found[rule][:, p] = np.take_along_axis(c["harm"], j, 1), np.take_along_axis(c["gain"], j, 1)
    return found


def person_summary(found, at: int, replicates: int) -> dict:
    """``found`` {rule: [2, participant, speller, accepted losses]}: at the accepted loss number ``at`` the share of person-speller pairs that
    lose more than 5% of letters, mean loss and gain, and their differences from the NCF curve and from one tuned weight; and that share
    where the mean gain is the one of the tuned weight. Every participant weighs the same."""
    complete = np.isfinite(found[CURVE]).all((0, 2, 3))
    n = int(complete.sum())
    draws, of = np.random.default_rng(SEED).integers(0, n, (replicates, n)), {}
    for rule, v in found.items():
        lost, won = v[:, complete]
        of[rule] = {"above_5_percent": (lost > LIMIT).mean(1), "loss": lost.mean(1), "gain": won.mean(1)}  # [participant, accepted losses]
    out, tuned = {}, of["fixed_weight"]["gain"][:, at]
    for rule, people in of.items():
        out[rule] = {k: interval(x[:, at].mean(), x[draws, at].mean(1)) for k, x in people.items()}
        for other, label in ((CURVE, "ncf_curve"), ("fixed_weight", "tuned_weight")):
            if rule != other:
                out[rule].update({f"{k}_minus_{label}": interval((x - of[other][k])[:, at].mean(), (x - of[other][k])[draws, at].mean(1)) for k, x in people.items()})
        if rule not in WITHOUT_TARGET:
            point = at_level(tuned.mean(), people["gain"].mean(0), people["above_5_percent"].mean(0))
            again = np.array([at_level(tuned[d].mean(), people["gain"][d].mean(0), people["above_5_percent"][d].mean(0)) for d in draws])
            again = again[np.isfinite(again)]
            out[rule]["above_5_percent_at_equal_gain"] = {**interval(point, again), "share_of_draws": len(again) / len(draws)} if np.isfinite(point) and len(again) else None
    return {"participants": n, "pairs": n * found[CURVE].shape[2], "rules": out}


# ---- the letters

@lru_cache(maxsize=1)
def typed_letters() -> dict:
    """{(group, half): {"learn|text" or "apply|text": what ``audit_typed.py`` stored}}."""
    out, needed = {}, ("rates", "letters", "read_sets", "finer", "follows", "follows_alone", "follows_draws")
    for g in ("ngram", "low", *MODELS):
        for h in "AB":
            with np.load(INTERMEDIATE / f"audit_typed_{g.replace('/', '_')}_{h}.npz") as f:
                of = out.setdefault((g, h), {})
                for k in f.files:
                    use, what = k.rsplit("|", 1)
                    if what in needed:
                        of.setdefault(use, {})[what] = f[k]
    return out


def further_letters(sizes, replicates: int, drawn) -> dict:
    """The two further cohorts with the letters that ``share_level.py`` drew for them, {cohort: (rates, forecasts)}; ``drawn`` are draws of
    the second cohort's participants, whose forecasts are kept as ``follows_draws``. In the third, every person with every n-gram order is
    a speller."""
    table, language = selections("swlda8"), NgramLanguage()
    rng = as_in_main(np.random.default_rng(SEED), sizes, sizes[0] + sizes[1], replicates)
    temperatures = {n: language.temperature(n, table, np.arange(len(table))) for n in ORDERS}
    texts, second, third = texts_of(stored_cells("everyday", PASSES, table)), SecondCohort(), ThirdCohort()
    cells = new_cells(second.people, texts, 90, second.person, second.targets, rng, same_symbol=False)
    found = audited(np.stack([second.posteriors(cells, k) for k in second.amounts]), cells, letter_sets(cells, rng), language, temperatures, read_sets=(0,), draws=drawn, draw_set=0)
    out = {"second_cohort": (found["rates"], found)}
    cells = new_cells(third.people, [t for t in texts if not any(ch.isdigit() for ch in t)], 150, third.person, third.targets, rng, least=3)
    found = audited(third.posteriors(cells)[None], cells, letter_sets(cells, rng), NgramLanguage(third.restricted), temperatures, keys=np.array(sorted(THIRD_KEYS)), read_sets=(0,))
    r = found["rates"].transpose(3, 0, 1, 2, 4)
    said = {rule: x.transpose(2, 0, 1, 3).reshape(-1, x.shape[1], 2) for rule, x in told(found, 0, alone=True).items()}
    out["third_cohort"] = (r.reshape(-1, *r.shape[2:4], 1, r.shape[4]), said)
    return out


def new_models(letters) -> dict:
    """{model: (group, positions of its spellers)}: spellers go decoder by decoder, within it model by model."""
    amounts, decoders = len(AMOUNTS), len(letters["low", "A"]["apply|everyday"]["rates"]) // len(AMOUNTS) // len(NEW_ORDERS)
    out = {f"ngram{n}_kn": ("low", np.concatenate([np.arange(amounts) + amounts * (len(NEW_ORDERS) * d + i) for d in range(decoders)])) for i, n in enumerate(NEW_ORDERS)}
    return {**out, **{m: (m, slice(None)) for m in MODELS}}


@lru_cache(maxsize=1)
def prepared(replicates: int) -> tuple:
    """(typed letters, further cohorts, draws of participants for every group)."""
    letters, rng = typed_letters(), np.random.default_rng([SEED, 5])
    sizes = {(use, h): letters["ngram", h][f"{use}|everyday"]["rates"].shape[3] for use in ("learn", "apply") for h in "AB"}
    draws = {(use, h): participants_drawn(use, h, n)[:replicates] for (use, h), n in sizes.items()}
    draws["second_cohort"] = np.stack([resampled(len(SecondCohort().people), rng) for _ in range(replicates)])
    further = further_letters(list(sizes.values()), json.loads((PROJECT / "results" / "digests" / MAIN).read_text())["replicates"], draws["second_cohort"])
    people = len(further["third_cohort"][0]) // len(ORDERS)
    draws["third_cohort"] = rng.integers(0, people, (replicates, people))
    return letters, further, draws


# ---- every setting

def one_trust(replicates: int, start: int, stop: int) -> dict:
    """Forecasts with one trust for a range of draws: {group of spellers and letters: [draw, speller, weight, 2]}."""
    letters, further, draws = prepared(replicates)
    out = {"second_cohort": drawn_forecast(further["second_cohort"][1]["terms"][:, :, 0], draws["second_cohort"][start:stop])}
    for (group, h), x in letters.items():
        for kind in ("everyday", *OTHER_TEXTS) if group == "ngram" else ("everyday",):
            of = x[f"apply|{kind}"]
            i = list(of["read_sets"]).index(SETTING if kind == "everyday" else 1)
            out[group, h, kind] = drawn_forecast(of["finer"][:, :, i], draws["apply", h][start:stop])
    return out


def every_setting(replicates: int, r=None, single=None, start: int = 0) -> dict:
    """Outcomes in every setting: with everybody once (``r`` None), or for draw ``r`` with the forecasts ``single`` of ``one_trust`` from
    ``start``."""
    letters, further, draws = prepared(replicates)

    def drawn(key):
        return None if r is None else draws[key][r]

    def said(key, found, k, keep=slice(None)):
        return told(found, k, keep) if r is None else {"audit": found["follows_draws"][keep, :, r], "audit_one_trust": single[key][r - start][keep]}

    def user(h, kind="everyday", group="ngram", keep=slice(None), weights=WEIGHTS, sets=(0, 1), **more):
        x, people = letters[group, h][f"apply|{kind}"], drawn(("apply", h))
        return read_rules(x["rates"][keep], said((group, h, kind), x, sets[0], keep), people, weights, sets, **more)

    learn = {h: {k: letters["ngram", h][f"learn|{k}"]["rates"] for k in TEXTS} for h in "AB"}
    of_text = {h: learned_rules(learn[h], drawn(("learn", h))) for h in "AB"}
    everybody = learned_rules({k: np.concatenate([learn[h][k] for h in "AB"], 3) for k in TEXTS}, None if r is None else np.concatenate([drawn(("learn", h)) for h in "AB"]))["everyday"]
    learned = {h: x["everyday"] for h, x in of_text.items()}
    out = {"first_cohort": outcomes([(user(h), learned[h]) for h in "AB"])}
    rows, found = further["second_cohort"]
    out["second_cohort"] = outcomes([(read_rules(rows, said("second_cohort", found, 0), drawn("second_cohort")), everybody)])
    rows, each = further["third_cohort"]
    keep = slice(None) if r is None else (drawn("third_cohort")[:, None] * len(ORDERS) + np.arange(len(ORDERS))).ravel()
    out["third_cohort"] = outcomes([(read_rules(rows[keep], {rule: x[keep] for rule, x in each.items()}), everybody)], by_amount=False)
    pairs = {}
    for m, (group, keep) in new_models(letters).items():
        own = {h: fit_level(reading(letters[group, h]["learn|everyday"]["rates"][keep], drawn(("learn", h)), WEIGHTS_NEURAL), "fixed_weight", AIMS) for h in "AB"}
        pairs[m] = [(user(h, group=group, keep=keep, weights=WEIGHTS_NEURAL), {**learned[h], "main": {**learned[h]["main"], OWN: own[h]}}) for h in "AB"]
        out[f"unseen_models|{m}"] = outcomes(pairs[m], (*RULES, OWN))
    out["unseen_models"] = outcomes([p for of in pairs.values() for p in of], (*RULES, OWN))
    for kind in OTHER_TEXTS:
        also = {h: letters["ngram", h][f"apply|{kind}"]["rates"] for h in "AB"}
        out[f"{kind}|weight_kept"] = outcomes([(user(h, also=also[h], others=drawn(("apply", h))), of_text[h][kind]) for h in "AB"])
        out[f"{kind}|own_letters"] = outcomes([(user(h, kind, sets=(1, 2)), of_text[h][kind]) for h in "AB"])
    return out


def range_of_draws(job) -> list:
    replicates, start, stop = job
    single = one_trust(replicates, start, stop)
    return [every_setting(replicates, r, single, start) for r in range(start, stop)]


def persons_of(job) -> tuple:
    """One group of spellers with weights from one set of each participant's letters; runs in a process of its own."""
    name, label, apart, replicates = job
    letters, _, draws = prepared(replicates)
    models = new_models(letters)
    groups = {"ngram_orders": [("ngram", slice(None))], "unseen_models": list(models.values())}.get(name) or [models[name.split("|")[1]]]
    new, names = name != "ngram_orders", (*RULES, *((OWN,) if name != "ngram_orders" else ()))
    k, halves_ = SETS[label], []
    for h in "AB":
        learned = learned_rules({k: letters["ngram", h][f"learn|{k}"]["rates"] for k in TEXTS})["everyday"]["sweep"]
        parts = []
        for group, keep in groups:
            weights = WEIGHTS_NEURAL if new else WEIGHTS
            own = {OWN: fit_level(reading(letters[group, h]["learn|everyday"]["rates"][keep], None, weights), "fixed_weight", SWEEP)} if new else {}
            x = letters[group, h]["apply|everyday"]
            parts.append(of_each_person(x["rates"][keep], told(x, k, keep, alone=True), {**learned, **own}, k, APART[list(SETS).index(label)] if apart else 1, SWEEP, weights, names))
        halves_.append({rule: np.concatenate([p[rule] for p in parts], 2) for rule in names})
    found = {rule: np.concatenate([x[rule] for x in halves_], 1) for rule in names}
    return (name, "apart" if apart else "all_counted", label), person_summary(found, SWEEP.index(0.02), replicates)


def check(found, stored, setting) -> None:
    """Gains of the rules of share_level.py must be those stored there."""
    for rule in OLD:
        for a, label in enumerate(PERCENT):
            if rule in stored and not np.isclose(found[rule]["gain"][a], stored[rule][label]["gain"]["estimate"], atol=1e-9, rtol=0):
                raise ValueError(f"{setting}, {rule}, {label}: {found[rule]['gain'][a]} is not {stored[rule][label]['gain']['estimate']}")


def with_intervals(point, draws) -> dict:
    """The outcomes of one setting with intervals, and their differences from the NCF curve and from one tuned weight."""
    out = {}
    for rule, of in point.items():
        out[rule] = {}
        for k, v in of.items():
            again = np.array([d[rule][k] for d in draws], float)
            if k == "worst_loss":
                out[rule][k] = dict(zip(PERCENT, v))
                continue
            labels = PERCENT if k in ("gain", "loss") else [str(a) for a in AMOUNTS] if k.endswith("by_amount") else None
            entries = {}
            for i, label in enumerate(labels or [None]):
                x, y = (v[i], again[:, i]) if labels else (v, again)
                entry = interval(x, y[np.isfinite(y)]) if np.isfinite(x) else None
                for other, name in ((CURVE, "ncf_curve"), ("fixed_weight", "tuned_weight")):
                    if entry and rule not in (other, "eeg_alone") and k in point[other]:
                        a, b = (point[other][k][i], np.array([d[other][k][i] for d in draws])) if labels else (point[other][k], np.array([d[other][k] for d in draws]))
                        ok = np.isfinite(y) & np.isfinite(b)
                        entry[f"minus_{name}"] = interval(x - a, (y - b)[ok]) if np.isfinite(a) else None
                entries[label] = entry
            out[rule][k] = entries if labels else entries[None]
    return out


def seconds_more(outcome, seconds) -> dict:
    """Seconds of flashing per letter that the EEG alone needs beyond each amount of EEG to be as accurate as with the language model."""
    alone = np.array(outcome["eeg_alone"]["accuracy_by_amount"])
    return {rule: [seconds_to_reach(a + g, seconds, alone) - s for a, g, s in zip(alone, of["gain_by_amount"], seconds)] for rule, of in outcome.items() if "gain_by_amount" in of}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--replicates", type=int, default=N_BOOTSTRAP)
    parser.add_argument("--output", type=Path, default=PROJECT / "output" / NAME)
    parser.add_argument("--allow-unpinned", action="store_true")
    args = parser.parse_args(argv)
    started, pinned = time.time(), require_pinned_environment(allow=args.allow_unpinned)
    digests = PROJECT / "results" / "digests"
    main_digest, neural_digest = (json.loads((digests / n).read_text()) for n in (MAIN, MAIN_NEURAL))
    point = every_setting(args.replicates)
    check(point["first_cohort"], main_digest["results"]["everyday"], "first cohort")
    check(point["second_cohort"], main_digest["further_cohorts"]["second"]["rules"], "second cohort")
    check(point["third_cohort"], main_digest["further_cohorts"]["third"]["rules"], "third cohort")
    check(point["unseen_models"], neural_digest["learned_with_ngrams_used_with_others"]["results"]["all"], "unseen models")
    for kind in OTHER_TEXTS:
        check(point[f"{kind}|weight_kept"], main_digest["results"][kind], kind)
    print(f"rules of share_level.py as stored, {time.time() - started:.0f} s", flush=True)
    models = [f"unseen_models|{m}" for m in new_models(typed_letters())]
    jobs = [(name, label, apart, args.replicates) for name in ("ngram_orders", "unseen_models", *models) for label in SETS for apart in (False, True) if not (apart and label == "all")]
    step = -(-args.replicates // 8)
    with ProcessPoolExecutor(2) as pool:
        persons = {}
        for (name, counted, label), of in pool.map(persons_of, jobs):
            persons.setdefault(name, {}).setdefault(counted, {})[label] = of
        print(f"one person at a time, {time.time() - started:.0f} s", flush=True)
        draws = [d for part in pool.map(range_of_draws, [(args.replicates, s, min(s + step, args.replicates)) for s in range(0, args.replicates, step)]) for d in part]
    print(f"{len(draws)} draws, {time.time() - started:.0f} s", flush=True)

    table = pd.read_parquet(INTERMEDIATE / "flash_swlda8.parquet", columns=[CLUSTER, "flash_onset_s", "sequence_index"])
    seconds = seconds_after(table["flash_onset_s"], table["sequence_index"], table[CLUSTER].to_numpy(), AMOUNTS)
    time_of = {}
    for s in ("first_cohort", "unseen_models"):
        of, again = seconds_more(point[s], seconds.mean(0)), [seconds_more(d[s], seconds.mean(0)) for d in draws]
        time_of[s] = {}
        for rule, v in of.items():
            x = np.array([a[rule] for a in again])
            time_of[s][rule] = {str(a): ({**interval(v[i], x[np.isfinite(x[:, i]), i]), "share_of_draws": float(np.isfinite(x[:, i]).mean())} if np.isfinite(v[i]) else None) for i, a in enumerate(AMOUNTS)}
    listed = lambda key: {s: {r: [of[key]] for r, of in point[s].items() if key in of} for s in FOUR}  # noqa: E731
    in_all = [r for r in RULES if all(r in point[s] for s in FOUR)]
    alike = listed("gain_at_equal_loss")
    shared_rules = [r for r in in_all if all(r in alike[s] and np.isfinite(alike[s][r][0]) for s in FOUR)]
    digest = {"description": __doc__, "aims": AIMS, "rules": RULES, "rules_of_share_level": OLD, "weights": {"ngram": WEIGHTS.tolist(), "neural": WEIGHTS_NEURAL.tolist()},
              "settings": {s: with_intervals(of, [d[s] for d in draws]) for s, of in point.items()},
              "shortfall": {"all_rules": best_and_shortfall({s: {r: point[s][r]["gain"] for r in in_all} for s in FOUR}), "rules_of_share_level": best_and_shortfall({s: {r: point[s][r]["gain"] for r in OLD} for s in FOUR}),
                            "at_equal_loss": best_and_shortfall({s: {r: alike[s][r] for r in shared_rules} for s in FOUR})},
              "one_person_at_a_time": persons, "limit": LIMIT, "equal_loss": EQUAL,
              "seconds_of_flashing": {"by_amount": dict(zip(map(str, AMOUNTS), seconds.mean(0).tolist())), "participants": len(seconds), "eeg_alone_needs_more": time_of},
              "replicates": args.replicates, "seed": SEED, "pinned_environment": pinned, **code_provenance(), "environment": environment()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(_json_safe(digest), indent=1, sort_keys=True) + "\n")
    if args.output == PROJECT / "output" / NAME:
        shutil.copyfile(args.output, digests / NAME)
    print(f"wrote {args.output} in {time.time() - started:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
