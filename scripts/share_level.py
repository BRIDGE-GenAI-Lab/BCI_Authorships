"""One level of the language model's share for every speller: how even are the errors the language model causes?

The message is hidden, each output letter becomes context and nothing is corrected. A speller is a decoder, an amount of
EEG and an n-gram order (90 in each half of the participants; ``speller_systems``). Everything is learned in one half:
the temperatures and, for each dial, the level at which letters lost to the language model (EEG alone right, output wrong)
average 1, 2 or 3% of all letters. In the other half each speller's weight is set from everyday letters without their
targets, so that the dial reaches that level, and the loss is counted on other messages; the weight is then kept for names,
random strings and digits. Both directions are run and pooled.

Dials: share of the bits moved by the language model (NCF is one minus this share), its two near relatives, bits of
the language model, entropy drop, disagreement, posterior entropy and one fixed weight. Beside them: the usual fusion, in which
the language model has its full weight and nothing is learned; a weight predicted by a
regression fitted in the learning half from neural confidence (which does not change with the weight, so only such a curve can
use it), from disagreement, posterior entropy or the share, each in the usual fusion, and from the first three together
without and with the share; and a weight set with the true letters.

The levels from all 47 participants are then applied to two further ALS cohorts. Intervals resample participants in the
group that sets the level and in the group that uses it.

With ``--neural`` the same analysis is run with neural language models that read the whole text typed so far (two decoders,
five amounts of EEG and each named model; one pass; no further cohorts). What was learned with the n-gram orders in one half
is then used in the other with language models that had no part in the learning: letter frequencies, a 2-gram and the neural
models. Beside those rules stands one weight learned with the new language model itself.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
for entry in (PROJECT, PROJECT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from authorship.calibration import fit_temperature  # noqa: E402
from authorship.free_text import MEASURES, type_messages  # noqa: E402
from authorship.level_control import DIALS, curves, fit_level, outcome, picks, rates, weighted  # noqa: E402
from authorship.message_cells import SecondCohort, ThirdCohort, exchange, new_cells, stored_cells, texts_of  # noqa: E402
from authorship.neural_language import NeuralLanguage  # noqa: E402
from authorship.ngram_language import ORDERS, NgramLanguage  # noqa: E402
from authorship.provenance import code_provenance, environment, require_pinned_environment  # noqa: E402
from authorship.speller_systems import (AMOUNTS, DECODERS, halves, interval, neural_posteriors, scaled,  # noqa: E402
                                        selections, target_indices)
from phantom_audit import _json_safe  # noqa: E402
from run_stats import CLUSTER, N_BOOTSTRAP, SEED  # noqa: E402

NAME, NAME_NEURAL = "share_level_digest.json", "share_level_neural_digest.json"
WEIGHTS = np.array([0.03, 0.06, 0.1, 0.15, 0.2, 0.3, 0.4, 0.55, 0.75, 1.0])
WEIGHTS_NEURAL = np.array([0.1, 0.2, 0.3, 0.45, 0.65, 1.0, 1.5, 2.3])  # weight 1 is the temperature fitted on copied words
AIMS = (0.01, 0.02, 0.03)
PASSES, PASSES_NEURAL = (0, 1), (0,)
LETTERS = (25, 50, 100, 200)
POOLING = (25, 50, 100, 200, 400)
OTHER_TEXTS = ("names", "random", "digits")
FEATURES = ("neural_top", "changed", "fused_entropy", "ncf_share")
FITTED = {rule: [0, *(1 + FEATURES.index(f) for f in used), *(1 + len(FEATURES) + FEATURES.index(f) for f in used)]  # columns of ``features``
          for rule, used in {"confidence_fitted": FEATURES[:1], "disagreement_fitted": FEATURES[1:2], "posterior_entropy_fitted": FEATURES[2:3],
                             "ncf_share_fitted": FEATURES[3:], "three_measures_fitted": FEATURES[:3], "four_measures_fitted": FEATURES}.items()}
RIVALS = (*FITTED, "true_letters", "usual_fusion")
OWN = "own_fixed_weight"  # one weight for all spellers, learned with the new language model itself
NEW_ORDERS = (1, 2)


def letter_sets(cells, rng):
    """[letters used to set the weight, letters used to count the loss, first 25, 50, 100, 200 letters of each person].
    Messages are divided by their text: every draw of a message falls on the same side."""
    sets, by_text = np.zeros((2 + len(LETTERS), len(cells.targets)), bool), {}
    for m in cells.messages:
        by_text.setdefault(cells.people[m[0]], {}).setdefault(tuple(cells.targets[m]), []).append(m)
    for person in sorted(by_text):
        texts = list(by_text[person].values())
        order = [texts[i] for i in rng.permutation(len(texts))]
        setting, counting = order[:len(order) // 2], order[len(order) // 2:]
        read = np.concatenate([m[d] for d in range(max(map(len, setting))) for m in setting if d < len(m)])  # first draws first
        sets[0][read] = sets[1][np.concatenate([d for m in counting for d in m])] = True
        for k, n in enumerate(LETTERS):
            sets[2 + k][read[:n]] = True
    return sets


def typed(neural, cells, sets, language, temperatures, weights=WEIGHTS):
    """Rates per letter [speller, weight, set, participant, measure]; ``neural`` is (amounts, letters, 36)."""
    out = [type_messages(neural, cells.targets, cells.messages, cells.person_code, sets, language.contexts(n), weights / t)
           for n, t in temperatures.items()]
    return rates(np.concatenate(out))


def first_cohort(table, language, decoders, weights=WEIGHTS, passes=PASSES, kinds=("everyday", *OTHER_TEXTS), divide_all=False):
    """Rates of every speller with temperatures from each half, for everyday text and the other texts. ``divide_all`` adds two
    sets to those of every other text, which holds all its letters: letters that set a weight and letters that count."""
    member, groups, targets = halves(table), table[CLUSTER].to_numpy(), target_indices(table)
    cells = {k: stored_cells(k, passes, table) for k in kinds}
    rng = np.random.default_rng(SEED)
    sets = {k: letter_sets(c, rng) if k == "everyday" else np.ones((1, len(c.targets)), bool) for k, c in cells.items()}
    if divide_all:
        sets.update({k: np.vstack([sets[k], letter_sets(c, rng)[:2]]) for k, c in cells.items() if k != "everyday"})
    people = {h: sorted(set(groups[member == h])) for h in "AB"}
    temperatures = {h: {n: language.temperature(n, table, np.flatnonzero(member == h)) for n in language.models} for h in "AB"}
    out, names = {}, [f"{d}|{a}|{n}" for d in decoders for n in language.models for a in AMOUNTS]
    for decoder in decoders:
        raw = neural_posteriors(decoder)
        for h, other in ("AB", "BA"):
            own = member == h
            q = np.stack([scaled(rows, fit_temperature(rows[own], targets[own])) for rows in raw])
            for kind, everyone in cells.items():
                for use, who in ((("learn", h), ("apply", other)) if kind == "everyday" else (("apply", other),)):
                    c = everyone.of(people[who])
                    neural = exchange(q[:, c.rows], c.row_targets, c.targets)
                    keep = np.isin(everyone.people, people[who])
                    out.setdefault((h, use, kind), []).append(typed(neural, c, sets[kind][:, keep], language, temperatures[h], weights))
        print(f"  {decoder} typed", flush=True)
    return {k: np.concatenate(v) for k, v in out.items()}, names, temperatures


def read_curves(everyday, people=None, also=None, others=None, weights=WEIGHTS):
    """Curves of the spellers; ``also`` gives the rates in which the outcome is counted (default: the second set)."""
    return curves_with_features(weighted(everyday[:, :, 0], people), weighted(everyday[:, :, 1], people) if also is None
                                else weighted(also[:, :, 0], others), weights)


def curves_with_features(read, scored, weights=WEIGHTS):
    c = curves(read, scored, weights)
    full = dict(zip(MEASURES, np.moveaxis(read[:, np.abs(np.log(weights)).argmin()], -1, 0)))  # the usual fusion, weight 1
    full["ncf_share"] = DIALS["ncf_share"](full)
    x = np.column_stack([full[f] for f in FEATURES])
    c["features"] = np.column_stack([np.ones(len(x)), x, x ** 2])
    return c


def rules(learner, aims=AIMS):
    """What the learning group fixes: a level per dial and aim, and maps from measures of the usual fusion to the weight."""
    log = np.log(learner["weight"])
    out = {d: fit_level(learner, d, aims) for d in DIALS}
    needed = np.stack([log[picks(np.maximum.accumulate(learner["harm"], 1), [a])[:, 0]] for a in aims], 1)
    out.update({rule: np.linalg.lstsq(learner["features"][:, columns], needed, rcond=None)[0] for rule, columns in FITTED.items()})
    out.update(true_letters=np.array(aims), usual_fusion=None)
    return out


def positions(user, rule, learned):
    """Grid position of the weight each speller gets, [speller, aim]."""
    if rule == "true_letters":
        return picks(user["read_harm"], learned)
    if rule == "usual_fusion":
        return np.full((len(user["harm"]), len(AIMS)), np.abs(np.log(user["weight"])).argmin())
    if rule in FITTED:
        log = np.log(user["weight"])
        return np.abs((user["features"][:, FITTED[rule]] @ learned)[:, :, None] - log[None, None]).argmin(2)
    return picks(user["dial"]["fixed_weight" if rule == OWN else rule], learned)


def table_of(pairs, names=(*DIALS, *RIVALS)):
    """Spread over spellers for (user curves, rules) pairs whose spellers are pooled: {rule: {aim: outcome}}."""
    pooled = {k: np.concatenate([c[k] for c, _ in pairs]) for k in ("harm", "gain", "eeg_correct")}
    return {rule: [outcome(pooled, np.concatenate([positions(c, rule, l[rule]) for c, l in pairs])[:, a], AIMS[a]) for a in range(len(AIMS))]
            for rule in names}


def losses(pairs, aim=0.02):
    """Loss of every speller at one aim, {rule: [spellers]}."""
    a = AIMS.index(aim)
    return {rule: [round(float(v), 5) for c, l in pairs for v in c["harm"][np.arange(len(c["harm"])), positions(c, rule, l[rule])[:, a]]]
            for rule in (*DIALS, *RIVALS)}


def with_intervals(point, draws, kept=("sd", "worst", "gain", "mean", "sd_of_right", "distance")):
    """Each value and its differences from one level of the NCF share and from the curve that reads it, with intervals; for
    the curve from the three simpler measures and NCF also its differences from the same curve without NCF. The spread and
    the largest loss grow with every resampling, so their intervals are given for the differences only."""
    out = {}
    for rule, by_aim in point.items():
        bases = {"ncf": "ncf_share", "ncf_curve": "ncf_share_fitted", **({"three_measures": "three_measures_fitted"} if rule == "four_measures_fitted" else {})}
        out[rule] = {}
        for a, aim in enumerate(AIMS):
            entry = {k: float(v) for k, v in by_aim[a].items()}
            for k in kept:
                x = np.array([d[rule][a][k] for d in draws])
                if k in ("gain", "mean"):
                    entry[k] = interval(by_aim[a][k], x)
                for label, base in bases.items():
                    if rule != base:
                        entry[f"{k}_minus_{label}"] = interval(by_aim[a][k] - point[base][a][k], x - np.array([d[base][a][k] for d in draws]))
            out[rule][f"{round(100 * aim)}%"] = entry
    return out


def resampled(n, rng):
    return np.bincount(rng.integers(0, n, n), minlength=n).astype(float)


def by_participant(rows, learner, learned, letters=LETTERS, weights=WEIGHTS):
    """Each participant sets their own weight from their first letters; loss is counted in their other messages.

    Beside the dials, five rules use letters with known targets: counting the lost letters among the participant's own;
    adding to them the learners' curve for the same speller, or for the average speller, as if it were ``POOLING``
    more letters; and the weight tuned for the same speller on the learners. The aim is 2%. Returns {letters: {rule:
    (loss, gain)}}, each (participants, spellers)."""
    aim, a = 0.02, AIMS.index(0.02)
    others = np.maximum.accumulate(learner["harm"], 1)
    same = others if len(others) == len(rows) else None  # another laboratory's spellers have no twin among the learners
    sources = {"average_speller": others.mean(0)[None], **({"same_speller": same} if same is not None else {})}
    out = {}
    for label, k in (*((str(n), 2 + i) for i, n in enumerate(letters)), ("all", 0)):
        found = {}
        for p in range(rows.shape[3]):
            read, scored = rows[:, :, k, p], rows[:, :, 1, p]
            if not (np.isfinite(read[..., 0]).all() and np.isfinite(scored[..., 0]).all()):
                continue
            c, i = curves_with_features(read, scored, weights), np.arange(len(rows))
            at = {rule: positions(c, rule, learned[rule])[:, a] for rule in (*DIALS, *RIVALS)}
            for name, prior in sources.items():
                for m in POOLING:
                    own = int(label) if label != "all" else 200
                    at[f"true_letters_and_{name}|{m}"] = picks((own * c["read_harm"] + m * np.broadcast_to(prior, c["read_harm"].shape)) / (own + m), [aim])[:, 0]
            if same is not None:
                at["tuned_on_others"] = picks(same, [aim])[:, 0]
            for rule, j in at.items():
                found.setdefault(rule, []).append((c["harm"][i, j], c["gain"][i, j]))
        out[label] = {rule: tuple(np.stack(x) for x in zip(*v)) for rule, v in found.items()}
    return out


def pooled_people(results, replicates, rng):
    """Loss over all participant-by-speller pairs, with intervals from resampling participants; ``results`` is a list of
    ``by_participant`` outputs. For the pooled rules the best strength at each number of letters is shown as well."""
    out = {}
    for label in results[0]:
        loss = {rule: np.concatenate([r[label][rule][0] for r in results]) for rule in results[0][label]}
        gain = {rule: np.concatenate([r[label][rule][1] for r in results]) for rule in results[0][label]}
        above = {rule: (v > 0.05).mean(1) for rule, v in loss.items()}  # per participant, over spellers
        for name in ("average_speller", "same_speller"):
            tried = [r for r in above if r.startswith(f"true_letters_and_{name}|")]
            if tried:
                best = min(tried, key=lambda r: above[r].mean())
                for d in (loss, gain, above):
                    d[f"best_true_letters_and_{name}"] = d[best]
        n = len(next(iter(above.values())))
        draws = rng.integers(0, n, (replicates, n))
        base = above["ncf_share"]
        out[label] = {rule: {
            "participants": n, "pairs": int(v.size), "above_5_percent": interval(above[rule].mean(), above[rule][draws].mean(1)),
            "above_5_percent_minus_ncf": interval((above[rule] - base).mean(), (above[rule] - base)[draws].mean(1)),
            "mean": float(v.mean()), "sd": float(v.std()), "gain": float(gain[rule].mean())} for rule, v in loss.items()}
    return out


def further_cohorts(language_all, temperatures, texts, rng):
    """Rates of 15 spellers in each further cohort (five amounts or five people, three orders)."""
    second, third = SecondCohort(), ThirdCohort()
    cells = new_cells(second.people, texts, 90, second.person, second.targets, rng, same_symbol=False)
    q = np.stack([second.posteriors(cells, k) for k in second.amounts])
    out = {"second": typed(q, cells, letter_sets(cells, rng), language_all, temperatures)}
    letters_only = [t for t in texts if not any(ch.isdigit() for ch in t)]
    cells = new_cells(third.people, letters_only, 150, third.person, third.targets, rng, least=3)
    restricted = NgramLanguage(third.restricted)
    both = typed(third.posteriors(cells)[None], cells, letter_sets(cells, rng), restricted, temperatures)
    out["third"] = both.transpose(3, 0, 1, 2, 4).reshape(-1, *both.shape[1:3], 1, both.shape[4])  # one speller per person and order
    return out


def further_results(table, language, everyone, learned_all, replicates, rng):
    """The levels learned from all participants of the first cohort, applied to the two further cohorts."""
    temperatures = {n: language.temperature(n, table, np.arange(len(table))) for n in ORDERS}
    further, cohorts = further_cohorts(language, temperatures, texts_of(stored_cells("everyday", PASSES, table)), rng), {}
    for name, rows in further.items():
        size, boot = rows.shape[3], []
        for _ in range(replicates):
            l = rules(read_curves(everyone, resampled(everyone.shape[3], rng)))
            if size > 1:
                boot.append(table_of([(read_curves(rows, resampled(size, rng)), l)]))
            else:  # one speller per person and order: resample the people as groups of spellers
                own = (rng.integers(0, 5, 5)[:, None] * len(ORDERS) + np.arange(len(ORDERS))).ravel()
                boot.append(table_of([(read_curves(rows[own]), l)]))
        full = read_curves(rows)
        alone = rows if size > 1 else rows.reshape(5, len(ORDERS), *rows.shape[1:3], rows.shape[4]).transpose(1, 2, 3, 0, 4)
        cohorts[name] = {"own_weight_per_participant": pooled_people([by_participant(alone, read_curves(everyone), learned_all)], replicates, rng),
                         "spellers": len(rows), "usual_fusion": {k: float(v) for k, v in outcome(full, np.full(len(rows), -1)).items()},
                         "rules": with_intervals(table_of([(full, learned_all)]), boot), "losses_at_2_percent": losses([(full, learned_all)])}
    return cohorts


def with_own_weight(learned, learners):
    """Rules by half, and beside them one weight learned with each new language model: {model: {half: rules}}."""
    return {m: {h: {**learned[h], OWN: fit_level(c, "fixed_weight", AIMS)} for h, c in by_half.items()} for m, by_half in learners.items()}


def used_elsewhere(learned, users):
    """Rules learned with some language models, used by spellers that have others: {model or "all": table_of}."""
    groups = {**{m: [m] for m in users}, "all": list(users)}
    return {g: table_of([(users[m][h], learned[m][h]) for m in models for h in "AB"], (*DIALS, *RIVALS, OWN)) for g, models in groups.items()}


def weights_given(learned, users, aim=0.02):
    """Weight that each rule gives a language model at one aim, geometric mean over spellers: {model: {rule: weight}}."""
    a = AIMS.index(aim)
    logs = lambda user, rule, l: np.log(user["weight"])[positions(user, rule, l[rule])[:, a]]  # noqa: E731
    return {m: {rule: float(np.exp(np.concatenate([logs(u, rule, learned[m][h]) for h, u in by_half.items()]).mean()))
                for rule in (*DIALS, *RIVALS, OWN)} for m, by_half in users.items()}


def weights_of_one(learned, users, spellers, aim=0.02):
    """The same for one speller, by the half of the participants that uses the weight: {model: {rule: {half: weight}}}."""
    a = AIMS.index(aim)
    return {m: {rule: {{"A": "B", "B": "A"}[h]: float(u["weight"][positions(u, rule, learned[m][h][rule])[spellers[m], a]]) for h, u in by_half.items()}
                for rule in (*DIALS, *RIVALS, OWN)} for m, by_half in users.items()}


def other_language_models(table, data, names, models, decoders, replicates, rng):
    """Everything learned with the n-gram orders in one half (six decoders), used in the other half with other language models."""
    source, _, _ = first_cohort(table, NgramLanguage(), DECODERS, kinds=("everyday",))
    low, low_names, _ = first_cohort(table, NgramLanguage(models=NEW_ORDERS), decoders, WEIGHTS_NEURAL, PASSES_NEURAL, kinds=("everyday",))
    rows = {f"ngram{n}_kn": (low, low_names, n) for n in NEW_ORDERS} | {m: (data, names, m) for m in models}

    def spellers(use, people=None):
        return {label: {h: read_curves(d[h, use, "everyday"][[x.endswith(f"|{m}") for x in of]], people and people[h], weights=WEIGHTS_NEURAL) for h in "AB"}
                for label, (d, of, m) in rows.items()}

    def learned(people=None):
        by_half = {h: rules(read_curves(source[h, "learn", "everyday"], people and people[h])) for h in "AB"}
        return with_own_weight(by_half, spellers("learn", people))

    sizes = {h: source[h, "learn", "everyday"].shape[3] for h in "AB"}
    fixed, everyone = learned(), spellers("apply")
    recorded = {label: [x for x in of if x.endswith(f"|{m}")].index(f"swlda8|{AMOUNTS[-1]}|{m}") for label, (_, of, m) in rows.items()}  # all flashes
    point = used_elsewhere(fixed, everyone)
    draws = []
    for _ in range(replicates):
        resample = {h: resampled(sizes[h], rng) for h in "AB"}
        draws.append(used_elsewhere(learned(resample), spellers("apply", {h: resampled(sizes[other], rng) for h, other in ("AB", "BA")})))
    return {"spellers": {g: 2 * len(decoders) * len(AMOUNTS) * (len(rows) if g == "all" else 1) for g in point},
            "weights_at_2_percent": weights_given(fixed, everyone), "weights_of_the_recorded_speller": weights_of_one(fixed, everyone, recorded),
            "results": {g: with_intervals(point[g], [x[g] for x in draws]) for g in point}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--replicates", type=int, default=N_BOOTSTRAP)
    parser.add_argument("--decoders", nargs="+")
    parser.add_argument("--neural", nargs="+", help="neural language models in place of the n-gram orders")
    parser.add_argument("--host", help="machine that answers texts not yet in output/neural_texts")
    parser.add_argument("--python", default="python3", help="python on that machine")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--allow-unpinned", action="store_true")
    args = parser.parse_args(argv)
    name = NAME_NEURAL if args.neural else NAME
    args.output = args.output or PROJECT / "output" / name
    decoders = args.decoders or (DECODERS[:2] if args.neural else DECODERS)
    weights, passes = (WEIGHTS_NEURAL, PASSES_NEURAL) if args.neural else (WEIGHTS, PASSES)
    started, pinned = time.time(), require_pinned_environment(allow=args.allow_unpinned)
    table, rng = selections("swlda8"), np.random.default_rng(SEED)
    language = NeuralLanguage(args.neural, args.host, args.python) if args.neural else NgramLanguage()
    data, names, temperatures = first_cohort(table, language, decoders, weights, passes)
    if args.neural:
        language.close()
    print(f"{len(names)} spellers per half typed, {time.time() - started:.0f} s", flush=True)
    read = partial(read_curves, weights=weights)

    def learn(h, people=None):
        return rules(read(data[h, "learn", "everyday"], people))

    learned = {h: learn(h) for h in "AB"}
    kinds = ("everyday", *OTHER_TEXTS)

    def users(kind, people=None, other=None):
        return {h: read(data[h, "apply", "everyday"], people and people[h],
                               None if kind == "everyday" else data[h, "apply", kind], other and other[h]) for h in "AB"}

    point = {k: table_of([(users(k)[h], learned[h]) for h in "AB"]) for k in kinds}
    each = {h: table_of([(users("everyday")[h], learned[h])]) for h in "AB"}
    usual = {}
    for k in kinds:
        c = [users(k)[h] for h in "AB"]
        pooled = {m: np.concatenate([x[m] for x in c]) for m in ("harm", "gain", "eeg_correct")}
        full = np.full(len(pooled["harm"]), np.abs(np.log(c[0]["weight"])).argmin())  # weight 1
        usual[k] = {**outcome(pooled, full), "eeg_correct": pooled["eeg_correct"][:, 0].mean()}

    draws = {k: [] for k in kinds}
    for _ in range(args.replicates):
        l = {h: learn(h, resampled(data[h, "learn", "everyday"].shape[3], rng)) for h in "AB"}
        w = {h: resampled(data[h, "apply", "everyday"].shape[3], rng) for h in "AB"}
        for k in kinds:
            c = users(k, w, w)
            draws[k].append(table_of([(c[h], l[h]) for h in "AB"]))
    print(f"intervals done, {time.time() - started:.0f} s", flush=True)

    learners = {h: read(data[h, "learn", "everyday"]) for h in "AB"}
    persons = pooled_people([by_participant(data[h, "apply", "everyday"], learners[h], learned[h], weights=weights) for h in "AB"], args.replicates, rng)

    amount = np.array([n.split("|")[1] for n in names] * 2)
    c = [users("everyday")[h] for h in "AB"]
    at = np.concatenate([positions(x, "ncf_share", learned[h]["ncf_share"]) for x, h in zip(c, "AB")])[:, AIMS.index(0.02)]
    harm, right = (np.concatenate([x[k] for x in c])[np.arange(len(at)), at] for k in ("harm", "eeg_correct"))
    among_right = {str(a): float((harm / right)[amount == str(a)].mean()) for a in AMOUNTS}

    everyone = np.concatenate([data[h, "learn", "everyday"] for h in "AB"], axis=3)  # each half with its own temperatures
    learned_all = rules(read(everyone))
    cohorts = {} if args.neural else further_results(table, language, everyone, learned_all, args.replicates, rng)
    elsewhere = other_language_models(table, data, names, language.models, decoders, args.replicates, rng) if args.neural else {}
    each_model = {}  # the level learned and used with one language model at a time
    if args.neural:
        for n in language.models:
            of = np.array([x.endswith(f"|{n}") for x in names])
            c = {(h, use): read(data[h, use, "everyday"][of]) for h in "AB" for use in ("learn", "apply")}
            t = table_of([(c[h, "apply"], rules(c[h, "learn"])) for h in "AB"])
            each_model[n] = {r: [{"aim": aim, **{k: float(v) for k, v in x.items()}} for aim, x in zip(AIMS, rows)] for r, rows in t.items()}
    digest = {
        "description": __doc__, "spellers_per_half": len(names), "spellers": names, "weights": weights.tolist(), "passes": passes, "aims": AIMS,
        "participants": {h: int(data[h, "learn", "everyday"].shape[3]) for h in "AB"}, "language_models": list(language.models), "level_per_language_model": each_model,
        "learned_with_ngrams_used_with_others": elsewhere,
        "language_temperatures": temperatures, "usual_fusion": usual,
        "levels": {h: {d: learned[h][d].tolist() for d in DIALS} for h in "AB"},
        "levels_all": {d: learned_all[d].tolist() for d in DIALS},
        "fixed_weight_levels": {h: np.exp(learned[h]["fixed_weight"]).tolist() for h in "AB"},
        "results": {k: with_intervals(point[k], draws[k]) for k in kinds},
        "losses_at_2_percent": losses([(users("everyday")[h], learned[h]) for h in "AB"]),
        "each_direction": {f"level_from_{h}": {r: [{k: float(v) for k, v in x.items()} for x in rows] for r, rows in t.items()}
                           for h, t in each.items()},
        "own_weight_per_participant": persons, "loss_among_letters_the_eeg_had_right": among_right, "further_cohorts": cohorts,
        "replicates": args.replicates, "seed": SEED, "pinned_environment": pinned, **code_provenance(), "environment": environment()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(_json_safe(digest), indent=1, sort_keys=True) + "\n")
    if args.output == PROJECT / "output" / name:
        shutil.copyfile(args.output, PROJECT / "results" / "digests" / name)
    print(f"wrote {args.output} in {time.time() - started:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
