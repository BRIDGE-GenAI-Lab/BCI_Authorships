"""How near the letters that a rule loses come to the loss that it was told to accept.

``audit_weight.py`` compares rules that set the language model's weight from unlabelled letters when 1, 2 or 3% of letters may be turned
from right to wrong. Here the letters lost in fact are set beside the accepted loss over seven settings: everyday messages of the first
cohort, of two further ALS cohorts and of four language models that had no part in the learning; names, random strings and digit strings,
each with a weight from its own unlabelled letters. For every rule with an accepted loss: the mean and the largest distance between
letters lost and accepted loss over the seven settings, whatever its sign, and how much smaller or larger the forecast's distance is
(``forecast_minus``); ``all`` is the mean over the three accepted losses. The rules with a curve or a regression, and the one tuned
weight, were learned on everyday messages typed with n-grams, so the mean is also given for the settings with such text (the three
cohorts, ``learned_text``) and for the others (``other_text_or_model``).

Three versions: ``all_spellers``; ``without_development_spellers``, without the ten spellers with whose everyday messages the form of the
forecast was worked out (SWLDA, 3-grams and 5-grams, participants of split B), in all four settings in which they type;
``speller_eeg``, in which the forecast reads the EEG with the speller's own temperature like every other rule (``same_eeg.py``; the two
further cohorts have one EEG calibration only).

Intervals resample participants with the draws of ``audit_weight.py``, whose letters lost, with their intervals, must be found again.
A distance has no sign, so the scatter between draws makes small distances larger: this works against the rule that lies nearest.

Beside it, with everybody once: the most letters that one speller lost in any setting; the accuracy gain where the forecast loses 2% of
letters, with either EEG calibration; the share of counted letters whose recorded selection also stands among the letters that set the
weight (messages are divided by their text, and a recorded selection returns in several messages); and, for everyday messages of the
first cohort, the letters lost with a weight from the first 25 to 200 letters of every participant, by all counted letters and by those
from other recordings than the letters that set the weight.
Input: output/intermediate/audit_typed_<group>_<half>.npz and same_eeg_<group>_<half>.npz.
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

PROJECT = Path(__file__).resolve().parents[1]
for entry in (PROJECT, PROJECT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from audit_typed import APART, COUNTING, FIRST, GROUPS, MODELS, SETTING, TEXTS  # noqa: E402
from audit_weight import AIMS, EQUAL, MAIN, NAME as WEIGHT, PERCENT, RULES, SWEEP, WITHOUT_TARGET, at_level, chosen, learned_rules, one_trust, prepared, read_rules, told  # noqa: E402
from authorship.level_control import picks  # noqa: E402
from authorship.message_cells import SecondCohort, ThirdCohort, new_cells, stored_cells, texts_of  # noqa: E402
from authorship.ngram_language import ORDERS  # noqa: E402
from authorship.provenance import code_provenance, environment, require_pinned_environment  # noqa: E402
from authorship.speller_systems import interval, selections  # noqa: E402
from label_free_weight import as_in_main  # noqa: E402
from phantom_audit import _json_safe  # noqa: E402
from run_stats import N_BOOTSTRAP, SEED  # noqa: E402
from same_eeg import SETS, letters as with_both_calibrations  # noqa: E402
from share_level import LETTERS, OTHER_TEXTS, PASSES, PASSES_NEURAL, letter_sets  # noqa: E402

NAME = "limit_on_harm_digest.json"
FORECAST, SPELLER_EEG = "audit", "audit_speller_eeg"
OF = tuple(r for r in RULES if r not in WITHOUT_TARGET)  # rules with an accepted loss
# setting: (groups of spellers, text) of the first cohort's EEG
TYPED = {"first_cohort": (("ngram",), "everyday"), "unseen_models": (("low", *MODELS), "everyday"), **{f"{k}|own_letters": (("ngram",), k) for k in OTHER_TEXTS}}
FURTHER = ("second_cohort", "third_cohort")
SETTINGS = ("first_cohort", *FURTHER, "unseen_models", *(f"{k}|own_letters" for k in OTHER_TEXTS))
KIND = {"learned_text": (0, 1, 2), "other_text_or_model": (3, 4, 5, 6)}  # positions of the settings with the text on which the other rules were learned
DEVELOPMENT = {"A": (0, 1, 2, 3, 4, 10, 11, 12, 13, 14)}  # among the n-gram spellers calibrated in split A, whose messages split B typed
VERSIONS = ("all_spellers", "without_development_spellers", "speller_eeg")


def lost_by(c, rule: str, learned) -> np.ndarray:
    """Letters lost by every speller [speller, accepted losses] with the weight that a rule gives it."""
    j = picks(c["dial"][rule], AIMS) if rule == SPELLER_EEG else chosen(c, rule, learned, AIMS)
    return np.take_along_axis(c["harm"], j, 1)


def curves_of(replicates: int, r=None, single=None, start: int = 0) -> dict:
    """{setting: [(curves of some of its spellers, learned rules, which of them are development spellers)]} with everybody once, or for draw
    ``r`` with the forecasts ``single`` of ``audit_weight.one_trust`` from ``start``."""
    letters, further, draws = prepared(replicates)
    drawn = {k: None if r is None else d[r] for k, d in draws.items()}

    def said(key, found, k) -> dict:
        return told(found, k) if r is None else {FORECAST: found["follows_draws"][:, :, r], "audit_one_trust": single[key][r - start]}

    def learned_from(halves):
        people = None if r is None else np.concatenate([drawn["learn", h] for h in halves])
        return learned_rules({k: np.concatenate([letters["ngram", h][f"learn|{k}"]["rates"] for h in halves], 3) for k in TEXTS}, people)

    of_half, everybody = {h: learned_from(h) for h in "AB"}, learned_from("AB")["everyday"]["main"]
    parts = {s: [] for s in SETTINGS}  # (curves, learned rules, development spellers)
    for s, (groups, kind) in TYPED.items():
        for g in groups:
            for h in "AB":
                x, own = letters[g, h][f"apply|{kind}"], with_both_calibrations()[g, h][kind]["speller_eeg"]
                forecasts = {**said((g, h, kind), x, SETS[kind][0]), SPELLER_EEG: own[0] if r is None else own[1][:, :, r]}
                c = read_rules(x["rates"], forecasts, drawn["apply", h], GROUPS[g][2], SETS[kind])
                parts[s].append((c, of_half[h][kind]["main"], np.isin(np.arange(len(c["harm"])), DEVELOPMENT.get(h, ()) if g == "ngram" else ())))
    rows, found = further["second_cohort"]
    parts["second_cohort"].append((read_rules(rows, said("second_cohort", found, 0), drawn["second_cohort"]), everybody, np.zeros(len(rows), bool)))
    rows, each = further["third_cohort"]  # every person with every n-gram order is a speller
    keep = np.arange(len(rows)) if r is None else (drawn["third_cohort"][:, None] * len(ORDERS) + np.arange(len(ORDERS))).ravel()
    parts["third_cohort"].append((read_rules(rows[keep], {rule: x[keep] for rule, x in each.items()}), everybody, np.zeros(len(keep), bool)))
    return parts


def letters_lost(parts) -> dict:
    """{setting: {"lost": {rule: [speller, accepted losses]}, "development": [speller]}} from the output of ``curves_of``."""
    out = {}
    for s, of in parts.items():
        lost = {rule: np.concatenate([lost_by(c, rule, l) for c, l, _ in of]) for rule in (*OF, *((SPELLER_EEG,) if s in TYPED else ()))}
        out[s] = {"lost": {SPELLER_EEG: lost[FORECAST], **lost}, "development": np.concatenate([d for *_, d in of])}
    return out


def by_version(parts) -> dict:
    """{version: {rule: mean letters lost [setting, accepted losses]}} from the output of ``letters_lost``."""
    names = [rule for rule in next(iter(parts.values()))["lost"] if rule != SPELLER_EEG]
    everybody = {rule: np.stack([of["lost"][rule].mean(0) for of in parts.values()]) for rule in (*names, SPELLER_EEG)}
    rest = {rule: np.stack([of["lost"][rule][~of["development"]].mean(0) for of in parts.values()]) for rule in names}
    own = everybody.pop(SPELLER_EEG)
    return dict(zip(VERSIONS, (everybody, rest, {**everybody, FORECAST: own})))


def distances(lost, aims=AIMS, kinds=None) -> dict:
    """Mean and largest distance over the settings between the letters lost [setting, accepted losses] and the accepted losses, and the mean
    over each of ``kinds`` {name: positions of settings}."""
    gap = np.abs(np.asarray(lost, float) - np.asarray(aims))
    return {"mean_distance": gap.mean(0).tolist(), "largest_distance": gap.max(0).tolist(), **{f"mean_distance_{k}": gap[list(at)].mean(0).tolist() for k, at in (kinds or {}).items()}}


def most_lost(parts, labels=PERCENT) -> dict:
    """{rule: {accepted loss: the largest share of letters that one speller lost in any setting}} from the output of ``letters_lost``."""
    return {rule: dict(zip(labels, np.max([of["lost"][rule].max(0) for of in parts.values()], 0).tolist())) for rule in next(iter(parts.values()))["lost"]}


def at_equal_loss(parts) -> dict:
    """{setting: {forecast with either EEG calibration: accuracy gain where it loses 2% of letters}} from the output of ``curves_of``."""
    out = {}
    for s, of in parts.items():
        out[s] = {}
        for rule in (FORECAST, SPELLER_EEG):
            at = [(c, picks(c["dial"][rule if rule in c["dial"] else FORECAST], SWEEP)) for c, *_ in of]
            lost, won = (np.concatenate([np.take_along_axis(c[k], j, 1) for c, j in at]).mean(0) for k in ("harm", "gain"))
            out[s][rule] = at_level(EQUAL, lost, won)
    return out


def recordings_shared(cells, sets) -> float:
    """Share of the counted letters whose recorded selection also stands among the letters that set the weight, mean over participants."""
    of = []
    for person in sorted(set(cells.people)):
        mine = cells.people == person
        of.append(np.isin(cells.rows[mine & sets[1]], cells.rows[mine & sets[0]]).mean())
    return float(np.mean(of))


def shared_recordings(replicates: int) -> dict:
    """{setting: ``recordings_shared``}, with the letters assembled and divided as in ``audit_typed.py`` and ``audit_weight.py``."""
    table, out = selections("swlda8"), {}
    for passes, names in ((PASSES, {"everyday": "first_cohort", **{k: f"{k}|own_letters" for k in OTHER_TEXTS}}), (PASSES_NEURAL, {"everyday": "unseen_models"})):
        rng = np.random.default_rng(SEED)
        for kind, setting in names.items():
            cells = stored_cells(kind, passes, table)
            out[setting] = recordings_shared(cells, letter_sets(cells, rng))
    sizes = [prepared(replicates)[0]["ngram", h][f"{use}|everyday"]["rates"].shape[3] for use in ("learn", "apply") for h in "AB"]
    rng = as_in_main(np.random.default_rng(SEED), sizes, sizes[0] + sizes[1], json.loads((PROJECT / "results" / "digests" / MAIN).read_text())["replicates"])
    texts, second, third = texts_of(stored_cells("everyday", PASSES, table)), SecondCohort(), ThirdCohort()
    cells = new_cells(second.people, texts, 90, second.person, second.targets, rng, same_symbol=False)
    out["second_cohort"] = recordings_shared(cells, letter_sets(cells, rng))
    cells = new_cells(third.people, [t for t in texts if not any(ch.isdigit() for ch in t)], 150, third.person, third.targets, rng, least=3)
    out["third_cohort"] = recordings_shared(cells, letter_sets(cells, rng))
    return out


def from_first_letters(replicates: int) -> dict:
    """{setting: {letters of every participant that set the weight: {"all_counted" or "other_recordings": {"letters": number of counted
    letters, "lost": {rule: {accepted loss: letters lost}}}}}} for everyday messages of the first cohort; "half": all letters that set a weight."""
    letters, out = prepared(replicates)[0], {}
    of_half = {h: learned_rules({k: letters["ngram", h][f"learn|{k}"]["rates"] for k in TEXTS})["everyday"]["main"] for h in "AB"}
    for s in ("first_cohort", "unseen_models"):
        out[s] = {}
        for label, read, apart in (*zip(map(str, LETTERS), FIRST, APART), ("half", SETTING, None)):
            out[s][label] = {}
            for view, count in (("all_counted", COUNTING), *((("other_recordings", apart),) if apart else ())):
                parts = []
                for g in TYPED[s][0]:
                    for h in "AB":
                        x = letters[g, h]["apply|everyday"]
                        parts.append((read_rules(x["rates"], told(x, read), None, GROUPS[g][2], (read, count)), of_half[h]))
                number = sum(int(np.nansum(letters[TYPED[s][0][0], h]["apply|everyday"]["letters"][count])) for h in "AB")
                lost = {rule: np.concatenate([lost_by(c, rule, l) for c, l in parts]).mean(0).tolist() for rule in OF}
                out[s][label][view] = {"letters": number, "lost": {rule: dict(zip(PERCENT, v)) for rule, v in lost.items()}}
    return out


def with_intervals(point, draws, aims=AIMS, kinds=None) -> dict:
    """{version: {rule: distances at each accepted loss and over all, with intervals, and the forecast's minus them}}."""
    labels, out = [*(f"{round(100 * a)}%" for a in aims), "all"], {}

    def read(lost) -> dict:
        return {k: np.array([*v, np.mean(v)]) for k, v in distances(lost, aims, kinds).items()}
    for version, of in point.items():
        here = {rule: read(lost) for rule, lost in of.items()}
        again = {rule: [read(d[version][rule]) for d in draws] for rule in of}
        out[version] = {}
        for rule in of:
            entry = {k: {a: interval(here[rule][k][i], [d[k][i] for d in again[rule]]) for i, a in enumerate(labels)} for k in here[rule]}
            if rule != FORECAST:
                entry["forecast_minus"] = {k: {a: interval(here[FORECAST][k][i] - here[rule][k][i], [f[k][i] - d[k][i] for f, d in zip(again[FORECAST], again[rule])])
                                               for i, a in enumerate(labels)} for k in here[rule]}
            out[version][rule] = entry
    return out


def range_of_draws(job) -> list:
    replicates, start, stop = job
    single = one_trust(replicates, start, stop)
    return [by_version(letters_lost(curves_of(replicates, r, single, start))) for r in range(start, stop)]


def check(lost, stored, intervals: bool = True) -> None:
    """The letters lost in every setting must be those of ``audit_weight.py``."""
    for s, of in lost.items():
        for rule, at in of.items():
            for aim, found in at.items():
                for part in ("estimate", "ci_low", "ci_high") if intervals else ("estimate",):
                    if not np.isclose(found[part], stored[s][rule]["loss"][aim][part], atol=1e-9, rtol=0):
                        raise ValueError(f"{s}, {rule}, {aim}, {part}: {found[part]} is not {stored[s][rule]['loss'][aim][part]}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--replicates", type=int, default=N_BOOTSTRAP)
    parser.add_argument("--output", type=Path, default=PROJECT / "output" / NAME)
    parser.add_argument("--allow-unpinned", action="store_true")
    args = parser.parse_args(argv)
    started, pinned = time.time(), require_pinned_environment(allow=args.allow_unpinned)
    stored = json.loads((PROJECT / "results" / "digests" / WEIGHT).read_text())
    curves = curves_of(args.replicates)
    parts = letters_lost(curves)
    point, equal, first = by_version(parts), at_equal_loss(curves), from_first_letters(args.replicates)
    for s, of in equal.items():
        if not np.isclose(of[FORECAST], stored["settings"][s][FORECAST]["gain_at_equal_loss"]["estimate"], atol=1e-9, rtol=0):
            raise ValueError(f"{s}: the gain at an equal loss is not that of audit_weight.py")
    returning = shared_recordings(args.replicates)
    print(f"everybody once, {time.time() - started:.0f} s", flush=True)
    step = -(-args.replicates // 8)
    with ProcessPoolExecutor(2) as pool:
        draws = [d for part in pool.map(range_of_draws, [(args.replicates, s, min(s + step, args.replicates)) for s in range(0, args.replicates, step)]) for d in part]
    everybody = "all_spellers"
    lost = {s: {rule: {a: interval(point[everybody][rule][i, j], [d[everybody][rule][i, j] for d in draws]) for j, a in enumerate(PERCENT)} for rule in OF}
            for i, s in enumerate(SETTINGS)}
    check(lost, stored["settings"], args.replicates == stored["replicates"])
    digest = {"description": __doc__, "settings": list(SETTINGS), "rules": list(OF), "lost": lost, "versions": with_intervals(point, draws, kinds=KIND),
              "most_lost_by_one_speller": most_lost(parts), "gain_at_equal_loss": equal, "counted_letters_from_recordings_that_set_the_weight": returning, "weights_from_first_letters": first,
              "spellers": {everybody: {s: len(of["development"]) for s, of in parts.items()}, VERSIONS[1]: {s: int((~of["development"]).sum()) for s, of in parts.items()}},
              "aims": AIMS, "replicates": args.replicates, "seed": SEED, "pinned_environment": pinned, **code_provenance(), "environment": environment()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(_json_safe(digest), indent=1, sort_keys=True) + "\n")
    if args.output == PROJECT / "output" / NAME:
        shutil.copyfile(args.output, PROJECT / "results" / "digests" / NAME)
    print(f"wrote {args.output} in {time.time() - started:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
