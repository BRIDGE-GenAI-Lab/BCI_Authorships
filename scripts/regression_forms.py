"""How close to the counts can a reading come that learns from known counts? Many forms, learned and read as in ``audit_typed.py``.

The forecast of corrected and overturned letters needs no letter with a known target. Beside it stand readings that were learned from
the counts of other participants, and how close those come depends on their form. Here 26 forms are learned from the same measures: linear
functions of three to six measures, with their squares or without, of the letters corrected (or overturned) themselves or of their share
of the changed letters, every speller counting alike or as much as it has changed letters; and boosted trees on three and on six measures.
The forecast reads the EEG with a finer calibration than the one temperature that the speller uses. Every form is therefore learned from
measures of either kind, 52 readings in all, and the forecast is also read with the speller's own (``audit_speller_eeg``). Each is learned once from everyday text and once with misfitting text as well (first names, random strings, digit strings, never the kind
that is read), and read in the other participants, averaged over them and one person at a time. ``closest`` names the form with the
smallest mean error over the five kinds of typed text, chosen by these very errors and for every number anew, which favours it.
``one_person`` sets the forecast for one person with one speller beside the regression of the tables, the closest of all readings and the
counts of other people who typed the same kind of text: mean errors over the five kinds of text, with participants resampled.

Reads the letters stored by ``audit_typed.py`` (typed text, language model at full weight) and its digest, and the measures with the finer
EEG calibration stored by ``same_eeg.py``.
"""
from __future__ import annotations

import argparse
import itertools
import json
import shutil
import sys
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

PROJECT = Path(__file__).resolve().parents[1]
for entry in (PROJECT, PROJECT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from audit_typed import EVERY, FROM_RATES, FULL, MODELS, misfit_for  # noqa: E402
from authorship.changed_letters import KINDS, SIX  # noqa: E402
from authorship.free_text import MEASURES  # noqa: E402
from authorship.provenance import code_provenance, environment, require_pinned_environment  # noqa: E402
from authorship.speller_systems import interval  # noqa: E402
from phantom_audit import _json_safe  # noqa: E402
from run_stats import INTERMEDIATE, N_BOOTSTRAP, SEED  # noqa: E402

NAME = "regression_forms_digest.json"
SETTINGS = {"everyday": "other_people", "unseen": "unseen_models", "names": "names|ngram", "random": "random|ngram", "digits": "digits|ngram"}  # as ``audit_typed.py`` calls them
LEVELS = ("averages", "one_person_at_a_time")
LEARN = ("text_that_fits", "misfit_seen")
FORECASTS = {"audit": "follows_alone", "audit_speller_eeg": "follows_alone_speller_eeg"}  # as ``audit_typed.py`` stores them for one person
BESIDE = (*FORECASTS, "same_text_elsewhere")


class Form(NamedTuple):
    measures: tuple
    squares: bool = False
    target: str = "share"  # of the changed letters, or "letters"
    weighted: bool = True
    trees: bool = False
    finer: bool = False  # measures read with the finer EEG calibration


SETS = {"three measures": SIX[:3], "four measures": SIX[:4], "five measures": (*SIX[:3], *SIX[4:]), "six measures": SIX}
FORMS = {f"{name}{', squares' if squares else ''}, {'share' if share else 'letters'}{', weighted' if weighted else ''}": Form(measures, squares, "share" if share else "letters", weighted)
         for (name, measures), squares, (share, weighted) in itertools.product(SETS.items(), (False, True), ((False, False), (True, False), (True, True)))}
FORMS.update({f"{name}, boosted trees": Form(SETS[name], trees=True) for name in ("three measures", "six measures")})
FORMS.update({f"{name}, finer EEG": form._replace(finer=True) for name, form in FORMS.items()})
USED = "six measures, share, weighted"  # the regression of the tables


def learned(form: Form, a: dict, b: dict) -> dict:
    """{"rescue", "capture"} of the rows of ``b``, in shares of all letters, learned from the rows of ``a``."""
    some = a["changed"] > 0
    rows = some if form.target == "share" else np.ones(len(some), bool)
    x, z = (np.column_stack([m[f"{k}|finer" if form.finer else k] for k in form.measures]) for m in (a, b))
    centre, spread = x[rows].mean(0), x[rows].std(0)
    spread = np.where(spread > 0, spread, 1.0)
    out = {}
    for kind in KINDS:
        y = a[kind][rows] / (a["changed"][rows] if form.target == "share" else 1.0)
        if form.trees:
            model = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=min(40, max(5, rows.sum() // 20)), random_state=0)
            found = model.fit(x[rows], y, sample_weight=a["changed"][rows]).predict(z)
        else:
            design = [np.column_stack([np.ones(len(m)), m, *([m ** 2] if form.squares else [])]) for m in ((x[rows] - centre) / spread, (z - centre) / spread)]
            weight = np.sqrt(a["changed"][rows]) if form.weighted else np.ones(rows.sum())
            found = design[1] @ np.linalg.lstsq(design[0] * weight[:, None], y * weight, rcond=None)[0]
        out[kind] = np.clip(found, 0, 1) * b["changed"] if form.target == "share" else np.clip(found, 0, b["changed"])
    return out


def rows_of(group: str, half: str, use: str, text: str) -> tuple:
    """(spellers averaged over participants, pairs of a speller and a participant) of one text at full weight: {measure: values}, with "|finer"
    behind the name where the EEG has the finer calibration. A pair also has its ``person`` and, where the participants are read, the
    ``FORECASTS`` of corrected and overturned letters from this person's letters alone. Nothing is learned from the language models beside
    the n-grams: in the half that learns, their letters are only counted, and have no measures with the finer calibration."""
    name = f"{group.replace('/', '_')}_{half}.npz"
    with np.load(INTERMEDIATE / f"audit_typed_{name}") as kept, np.load(INTERMEDIATE / f"same_eeg_{name}") as same:
        rates, letters = kept[f"{use}|{text}|rates"][:, FULL[group], EVERY[text]], kept[f"{use}|{text}|letters"][EVERY[text]]
        finer = same[f"{use}|{text}|measures"] if use == "apply" or group == "ngram" else None
        alone = {r: kept[f"{use}|{text}|{k}"][:, FULL[group], list(kept[f"{use}|{text}|read_sets"]).index(EVERY[text])] for r, k in FORECASTS.items()} if use == "apply" else {}
    of = {k: rates[..., MEASURES.index(FROM_RATES[k])] for k in (*KINDS, *SIX)}
    if finer is not None:
        of.update({f"{k}|finer": finer[..., i] if k != "changed" else of[k] for i, k in enumerate(SIX)})  # which letters are changed does not depend on the reading
    typed = np.isfinite(of["rescue"])
    pairs = {**{k: v[typed] for k, v in of.items()}, "letters": np.broadcast_to(letters, typed.shape)[typed], "person": np.nonzero(typed)[1]}
    return {k: np.nanmean(v, 1) for k, v in of.items()}, {**pairs, **{r: x[typed].astype(float) for r, x in alone.items()}}


def stacked(several) -> dict:
    return {k: np.concatenate([d[k] for d in several]) for k in several[0]}


def everything() -> dict:
    """{(half, use, text): (averages, single people)}; the participants of half "A" as fitting ones are "learn", the others "apply"."""
    out = {(h, use, text): rows_of("ngram", h, use, text) for h in "AB" for use in ("learn", "apply") for text in EVERY}
    for h in "AB":
        for use in ("learn", "apply"):
            out[h, use, "unseen"] = tuple(map(stacked, zip(*(rows_of(g, h, use, "everyday") for g in ("low", *MODELS)))))
    return out


def errors(form: Form, rows: dict, text: str, seen: bool, level: int) -> dict:
    """Mean absolute errors of one form for one kind of text, pooled over both halves."""
    kind_read = "everyday" if text == "unseen" else text
    missed = {k: [] for k in (*KINDS, "net")}
    for h in "AB":
        a = stacked([rows[h, "learn", k][level] for k in ("everyday", *(misfit_for(kind_read) if seen else ()))])
        b = rows[h, "apply", text][level]
        found = learned(form, a, b)
        off = {k: found[k] - b[k] for k in KINDS}
        for k, x in {**off, "net": off["rescue"] - off["capture"]}.items():
            missed[k].append(np.abs(x))
    return {k: float(np.concatenate(v).mean()) for k, v in missed.items()}


def pairs_beside(rows: dict, kind: str, closest: tuple) -> dict:
    """{text: [(person, {reading: absolute error}) of each half]} for one person with one speller; ``closest`` (form, how it was learned) is
    read as well."""
    out, form = {}, FORMS[USED]
    of = lambda x: x[kind] if kind in KINDS else x["rescue"] - x["capture"]  # noqa: E731
    for text in SETTINGS:
        kind_read, out[text] = "everyday" if text == "unseen" else text, []
        for h in "AB":
            b, there = rows[h, "apply", text][1], rows[h, "learn", text][0]
            people = b["person"].max() + 1
            assert len(b["changed"]) == people * len(there["changed"])  # every person typed with every speller
            fit = [rows[h, "learn", k][1] for k in ("everyday", *misfit_for(kind_read))]
            read = {**{r: dict(zip(KINDS, b[r].T)) for r in FORECASTS}, "six_measures": learned(form, fit[0], b), "six_measures|misfit_seen": learned(form, stacked(fit), b),
                    "same_text_elsewhere": {k: np.repeat(there[k], people) for k in KINDS}, "closest": learned(FORMS[closest[0]], stacked(fit) if closest[1] == "misfit_seen" else fit[0], b)}
            out[text].append((b["person"], {r: np.abs(of(x) - of(b)) for r, x in read.items()}))
    return out


def resampled_errors(parts: dict, people: list, replicates: int) -> dict:
    """Mean error of every reading over the texts of ``parts`` and its difference from that of the forecast, with the finer EEG calibration
    and with the speller's own; ``people`` counts those of each half. A person that is drawn comes with all pairs and all texts."""
    rng = np.random.default_rng(SEED)
    draws = np.concatenate([rng.integers(0, n, (replicates, n)) + s for n, s in zip(people, np.r_[0, np.cumsum(people)[:-1]])], 1)
    every = np.concatenate([np.arange(sum(people))[None], draws])  # the first row counts everybody once
    readings, mean = list(next(iter(parts.values()))[0][1]), {}
    for r in readings:
        by_text = []
        for halves in parts.values():
            total, number = (np.concatenate([np.bincount(person, w(errors[r]), n) for (person, errors), n in zip(halves, people)]) for w in (lambda e: e, np.ones_like))
            by_text.append(total[every].sum(1) / number[every].sum(1))
        mean[r] = np.mean(by_text, 0)
    minus = {"audit": "error_minus_forecast", "audit_speller_eeg": "error_minus_forecast_speller_eeg"}
    return {r: {"mean_error": interval(m[0], m[1:]), **{label: interval(m[0] - mean[f][0], (m - mean[f])[1:]) for f, label in minus.items() if f != r}} for r, m in mean.items()}


def beside(typed: dict) -> dict:
    """Mean error over the five settings of the forecast, with either EEG calibration, and of the counts in other people on the same kind of text."""
    value = lambda x: x["estimate"] if isinstance(x, dict) else x  # noqa: E731
    return {level: {r: {k: float(np.mean([value(typed[s][level][k]["readings"][r]["mean_error"]) for s in SETTINGS.values()])) for k in (*KINDS, "net")} for r in BESIDE} for level in LEVELS}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--replicates", type=int, default=N_BOOTSTRAP)
    parser.add_argument("--output", type=Path, default=PROJECT / "output" / NAME)
    parser.add_argument("--allow-unpinned", action="store_true")
    args = parser.parse_args(argv)
    started, pinned, rows = time.time(), require_pinned_environment(allow=args.allow_unpinned), everything()
    found = {name: {learn: {level: {text: errors(form, rows, text, learn == "misfit_seen", i) for text in SETTINGS} for i, level in enumerate(LEVELS)} for learn in LEARN} for name, form in FORMS.items()}
    closest = {}
    for level, learn, kind in itertools.product(LEVELS, LEARN, (*KINDS, "net")):
        mean = {name: float(np.mean([of[learn][level][s][kind] for s in SETTINGS])) for name, of in found.items()}
        best = min(mean, key=mean.get)
        closest.setdefault(level, {}).setdefault(learn, {})[kind] = {"form": best, "mean_error": mean[best], "used": mean[USED], "by_setting": {s: found[best][learn][level][s][kind] for s in SETTINGS}}
    people = [rows[h, "apply", "everyday"][1]["person"].max() + 1 for h in "AB"]
    one = {}
    for kind in (*KINDS, "net"):
        learn = min(LEARN, key=lambda l: closest["one_person_at_a_time"][l][kind]["mean_error"])
        best = (closest["one_person_at_a_time"][learn][kind]["form"], learn)
        one[kind] = resampled_errors(pairs_beside(rows, kind, best), people, args.replicates)
        one[kind]["closest"].update(form=best[0], learned=best[1])
    typed = json.loads((PROJECT / "results" / "digests" / "audit_typed_digest.json").read_text())
    digest = {"description": __doc__, "settings": SETTINGS, "forms": found, "number_of_forms": len(FORMS), "used": USED, "closest": closest, "one_person": one, "participants": sum(people), "beside": beside(typed["full_weight"]),
              "pinned_environment": pinned, **code_provenance(), "environment": environment()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(_json_safe(digest), indent=1, sort_keys=True) + "\n")
    if args.output == PROJECT / "output" / NAME:
        shutil.copyfile(args.output, PROJECT / "results" / "digests" / NAME)
    print(f"wrote {args.output} in {time.time() - started:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
