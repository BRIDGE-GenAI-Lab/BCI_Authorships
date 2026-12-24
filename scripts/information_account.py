"""What each source supplied, read without the target, in 720 spellers per half of the participants.

A speller is one of six decoders, one of five amounts of EEG and one of 24 language models (``speller_systems``). In
each half of the participants, with temperatures fitted on other participants, four questions are asked.

1. Does the share of the average bits read without the target equal the share computed with it? Other measures and
   other divergences are read on the same spellers, also with temperatures from the other half only, with one temperature
   for all settings of a source, with no temperatures, and with the EEG weight halved or doubled. Does the reading need fusion with equal weights, or hold for
   other ways to fuse the two sources (``authorship.fusion_rules``)? Can other measures, one by one or
   together, be turned into the share instead, by a map that is fitted with known targets in one half and read in the other,
   and does such a map carry over to a language model, decoder or amount of EEG that it was not fitted on, or from this
   cohort to two further ALS cohorts (everyday messages, the correct text so far as context, three n-gram orders)? How far off
   is the simplest alternative, the share measured with known targets in the other half's participants for the same speller?
   And how well is one participant read, from all of their unlabelled letters or the first few?
2. Read in ordinary use, does a measure foretell how many correct EEG choices are overturned once the language model
   reads another trial's context? A monotone map is fitted in one half and read in the other.
3. Do 20 unlabelled letters of one participant show that the language model is reading another trial's context?
4. For the study's main systems and all participants: bits supplied by the EEG only, by the language model only and by
   either source, with and without the target, and the mean of per-letter shares for comparison.

Intervals resample participants; temperatures are not refitted.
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
from scipy.stats import rankdata
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.isotonic import IsotonicRegression

PROJECT = Path(__file__).resolve().parents[1]
for entry in (PROJECT, PROJECT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from authorship.calibration import fit_temperature  # noqa: E402
from authorship.fusion_rules import RULES, fused_by  # noqa: E402
from authorship.grid import SYMBOLS  # noqa: E402
from authorship.information_share import (FLOOR, OTHER_DISTANCES, bits_moved, bits_supplied, entropy_bits,  # noqa: E402
                                          fuse, shared_bits, summed_share, three_entropy_share)
from authorship.message_cells import SecondCohort, ThirdCohort, new_cells, stored_cells, texts_of  # noqa: E402
from authorship.ngram_language import NgramLanguage  # noqa: E402
from authorship.provenance import code_provenance, environment, require_pinned_environment  # noqa: E402
from authorship.speller_systems import (AMOUNTS, DECODERS, halves, held_out_temperature, interval, neural_posteriors,  # noqa: E402
                                        person_means, product, scaled, selections, stored_priors, swapped_contexts,
                                        target_indices)
from phantom_audit import _json_safe  # noqa: E402
from run_stats import CLUSTER, N_BOOTSTRAP, PRIMARY_PRIOR, SEED  # noqa: E402

NAME = "information_account_digest.json"
DRAWS, LETTERS, REPEATS = 20, 20, 10
FEW, NOISE = (10, 20, 40), 10  # first letters of one participant; sets of targets drawn from the fused posterior
SECOND_MESSAGES, THIRD_MESSAGES = 60, 120  # everyday messages per person in the two further cohorts
BASE = ("neural_bits", "prior_bits", "neural_true", "prior_true", "shared", "letter_share", "changed", "neural_top",
        "fused_entropy", "neural_entropy", "prior_entropy", "correct", "neural_correct")
WRONG = ("overturned", "prior_bits_wrong", "prior_true_wrong", "shared_wrong")
PAIRS = tuple(f"{side}_{name}" for name in OTHER_DISTANCES for side in ("neural", "prior"))
VARIANTS = ("other_half", "one_temperature", "none", "eeg_half", "eeg_double")
VARIANT_BASE = (*BASE[:4], "changed", "neural_top", "fused_entropy")
COLUMNS = (BASE + WRONG + PAIRS + tuple(f"{v}_{b}" for v in VARIANTS for b in VARIANT_BASE)
           + tuple(f"first_{n}_{b}" for n in FEW for b in BASE[:2]))
MEASURES = {  # measure: value from the averaged columns
    "ncf_share": lambda m: summed_share(m["prior_bits"], m["neural_bits"]),
    "mean_letter_share": lambda m: m["letter_share"],
    "three_entropy_share": lambda m: three_entropy_share(m["neural_entropy"], m["prior_entropy"], m["fused_entropy"]),
    "model_bits": lambda m: m["prior_bits"],
    "entropy_drop": lambda m: m["neural_entropy"] - m["fused_entropy"],
    "disagreement": lambda m: m["changed"],
    "neural_confidence": lambda m: m["neural_top"],
    "posterior_entropy": lambda m: m["fused_entropy"],
    "prior_entropy": lambda m: m["prior_entropy"],
}
NAMED = ("disagreement", "neural_confidence", "posterior_entropy")
TOGETHER = {"three_named_measures": NAMED, "neural_confidence_and_posterior_entropy": NAMED[1:]}
CARRIED = (*NAMED, "model_bits", "three_entropy_share")  # curves read in the two further cohorts
CHECKS = ("shared_bits", "ncf_share", "model_bits", "disagreement", "posterior_entropy", "neural_confidence",
          "entropy_drop", "three_entropy_share")


def variant_values(q, p, targets):
    """Values of ``VARIANT_BASE`` for every letter."""
    f = fuse(q, p)
    return (*bits_moved(f, q, p), *bits_supplied(f, q, p, targets), f.argmax(1) != q.argmax(1), q.max(1), entropy_bits(f))


def letter_values(q, p, targets):
    """Values of one speller for every letter, in the order of ``BASE + PAIRS``."""
    f = fuse(q, p)
    moved, supplied = bits_moved(f, q, p), bits_supplied(f, q, p, targets)
    total = moved[0] + moved[1]
    own = q.argmax(1)
    values = [*moved, *supplied, shared_bits(q, p), np.where(total > 0, moved[1] / np.maximum(total, FLOOR), np.nan),
              f.argmax(1) != own, q.max(1), entropy_bits(f), entropy_bits(q), entropy_bits(p), f.argmax(1) == targets,
              own == targets]
    for distance in OTHER_DISTANCES.values():
        values += [distance(f, p), distance(f, q)]
    return np.array(values, float), f


def sample_readings(q, p, draws):
    """The checks of question 3 averaged over each sample of letters."""
    f = fuse(q, p)
    (neural, prior), hq, hp, hf = bits_moved(f, q, p), entropy_bits(q), entropy_bits(p), entropy_bits(f)
    mean = {k: v[draws].mean(1) for k, v in dict(n=neural, u=prior, hq=hq, hp=hp, hf=hf, s=shared_bits(q, p), top=q.max(1),
                                                 d=(f.argmax(1) != q.argmax(1)).astype(float)).items()}
    return np.array([mean["s"], summed_share(mean["u"], mean["n"]), mean["u"], mean["d"], mean["hf"], mean["top"],
                     mean["hq"] - mean["hf"], three_entropy_share(mean["hq"], mean["hp"], mean["hf"])])


def separation(right, wrong):
    """Chance that a sample with the right context reads higher than one with a wrong context, in the better direction."""
    rank = rankdata(np.r_[right, wrong])[:len(right)]
    auc = (rank.sum() - len(right) * (len(right) + 1) / 2) / (len(right) * len(wrong))
    return max(auc, 1 - auc)


def read_half(posteriors, priors, index, table, half, member):
    """Participant means [speller, participant, column] and the readings of question 3."""
    rows, other = np.flatnonzero(member == half), np.flatnonzero(member != half)
    groups, targets, all_targets = table[CLUSTER].to_numpy()[rows], target_indices(table)[rows], target_indices(table)
    context = table["context_prefix"].map(index).to_numpy(int)
    swapped = swapped_contexts(index, DRAWS, len(table))[rows]
    drawable = (swapped >= 0).all(1)
    people, mean = person_means(groups)
    _, mean_swapped = person_means(groups, drawable)
    rng, draws = np.random.default_rng(SEED), []
    for person in people:
        own = np.flatnonzero((groups == person) & drawable)
        draws += [rng.choice(own, LETTERS, replace=False) for _ in range(REPEATS)] if len(own) >= LETTERS else []
    draws, n = np.array(draws), len(rows)
    place = pd.Series(groups).groupby(groups).cumcount().to_numpy()
    early = [person_means(groups, place < few)[1] for few in FEW]
    chance, drawn = np.random.default_rng(SEED).random((NOISE, n, 1)), []
    language = {}
    t_neural = fit_temperature(np.concatenate([r[other] for r in posteriors.values()]), np.tile(all_targets[other], len(posteriors)))
    t_language = fit_temperature(np.concatenate([r[context[other]] for r in priors.values()]), np.tile(all_targets[other], len(priors)))
    for name, all_rows in priors.items():
        t = held_out_temperature(all_rows[context[rows]], targets, groups)
        language[name] = (scaled(all_rows[context[rows]], t), scaled(all_rows[context[rows]], fit_temperature(
            all_rows[context[other]], all_targets[other])), scaled(all_rows[context[rows]], t_language), all_rows[context[rows]],
            np.stack([scaled(all_rows[np.maximum(swapped[:, j], 0)], t) for j in range(DRAWS)]))
    values, names, right, wrong = [], [], [], []
    for (decoder, amount), everyone in posteriors.items():
        raw = everyone[rows]
        q = scaled(raw, held_out_temperature(raw, targets, groups))
        q_other = scaled(raw, fit_temperature(everyone[other], all_targets[other]))
        q_one = scaled(raw, t_neural)
        q_half, q_double = scaled(q, 2.0), scaled(q, 0.5)
        own_right = q.argmax(1) == targets
        for name, (p, p_other, p_one, p_raw, p_swapped) in language.items():
            letter, _ = letter_values(q, p, targets)
            f = fuse(q, p_swapped[0])
            overturned = own_right & ((q[None] * p_swapped).argmax(2) != targets)
            swap = np.array([overturned.mean(0), bits_moved(f, q, p_swapped[0])[1],
                             bits_supplied(f, q, p_swapped[0], targets)[1], shared_bits(q, p_swapped[0])])
            swap[:, ~drawable] = 0.0
            more = [variant_values(*pair, targets) for pair in ((q_other, p_other), (q_one, p_one), (raw, p_raw), (q_half, p), (q_double, p))]
            values.append(np.concatenate([product(letter[:len(BASE)], mean.T), product(swap, np.nan_to_num(mean_swapped).T),
                                          product(letter[len(BASE):], mean.T), product(np.array(more, float).reshape(-1, n), mean.T),
                                          *(product(letter[:2], e.T) for e in early)]).T)
            f = fuse(q, p)
            drawn.append([product(np.array(bits_supplied(f, q, p, t)), mean.T) for t in (f.cumsum(1) > chance).argmax(2)])
            right.append(sample_readings(q, p, draws))
            wrong.append(sample_readings(q, p_swapped[0], draws))
            names.append((decoder, amount, name))
    values = np.array(values)
    values[:, ~np.isfinite(mean_swapped).all(1), len(BASE):len(BASE) + len(WRONG)] = np.nan
    return {"values": values, "names": names, "people": people, "right": np.array(right), "wrong": np.array(wrong), "drawn": np.array(drawn),
            "letters": n, "drawable": int(drawable.sum()), "sampled_people": len(draws) // REPEATS}


def averaged(values, weights=None, columns=COLUMNS):
    """{column: (spellers,)}: participant-weighted means; people without a value in a column are left out of it."""
    w = np.ones(values.shape[1]) if weights is None else weights
    ok = np.isfinite(values)
    total = np.einsum("spc,p->sc", ok, w)
    out = np.einsum("spc,p->sc", np.where(ok, values, 0.0), w) / total
    return dict(zip(columns, out.T))


def rank_correlation(a, b):
    """Spearman correlation; NaN when a measure is constant."""
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def share_accuracy(result, replicates):
    """Question 1 in one half."""
    m = averaged(result["values"])
    true = summed_share(m["prior_true"], m["neural_true"])
    shares = {"kl": MEASURES["ncf_share"](m), "three_entropies": MEASURES["three_entropy_share"](m),
              "mean_letter_share": m["letter_share"], **{k: summed_share(m[f"prior_{k}"], m[f"neural_{k}"]) for k in OTHER_DISTANCES}}
    out = {"spellers": len(true), "true_share_range": [float(true.min()), float(true.max())],
           "mean_error": {k: float(np.abs(v - true).mean()) for k, v in shares.items()},
           "largest_error": {k: float(np.abs(v - true).max()) for k, v in shares.items()},
           "variants": {}}
    for v in VARIANTS:
        own = summed_share(m[f"{v}_prior_true"], m[f"{v}_neural_true"])
        error = np.abs(summed_share(m[f"{v}_prior_bits"], m[f"{v}_neural_bits"]) - own)
        out["variants"][v] = {"mean_error": float(error.mean()), "median_error": float(np.median(error)),
                              "largest_error": float(error.max())}
    rng, people = np.random.default_rng(SEED), result["values"].shape[1]
    draws = []
    for _ in range(replicates):
        b = averaged(result["values"], np.bincount(rng.integers(0, people, people), minlength=people).astype(float))
        t = summed_share(b["prior_true"], b["neural_true"])
        draws.append([(MEASURES["ncf_share"](b) - t).mean(), *(rank_correlation(f(b), t) for f in MEASURES.values()),
                      np.abs(MEASURES["ncf_share"](b) - t).mean()])
    draws = np.array(draws)
    out["mean_error_interval"] = interval(out["mean_error"]["kl"], draws[:, -1])
    draws = draws[:, :-1]
    out["mean_difference"] = interval((shares["kl"] - true).mean(), draws[:, 0])
    out["rank"] = {k: rank_correlation(f(m), true) for k, f in MEASURES.items()}
    strength = np.abs(draws[:, 1:])  # how closely each measure orders the spellers, whatever its direction
    ncf = list(MEASURES).index("ncf_share")
    out["ncf_rank_minus"] = {k: interval(out["rank"]["ncf_share"] - abs(out["rank"][k]), strength[:, ncf] - strength[:, i])
                             for i, k in enumerate(MEASURES) if i != ncf}
    out["points"] = {"without_target": np.round(shares["kl"], 5).tolist(), "with_target": np.round(true, 5).tolist()}
    decoder = np.array([f"{d}|{a}" for d, a, _ in result["names"]])
    model = np.array([p for *_, p in result["names"]])
    out["median_rank_when"] = {
        label: {k: float(np.median([rank_correlation(f(m)[keys == u], true[keys == u]) for u in np.unique(keys)]))
                for k, f in MEASURES.items()} for label, keys in (("only_the_model_varies", decoder), ("only_the_eeg_varies", model))}
    return out


def monotone_error(x_from, y_from, x_to, y_to):
    sign = np.sign(rank_correlation(x_from, y_from)) or 1.0
    fitted = IsotonicRegression(out_of_bounds="clip").fit(sign * x_from, y_from).predict(sign * x_to)
    return np.abs(fitted - y_to)


def boosted_error(a, y_from, b, y_to, use):
    """Mean error of several measures together, with a regression fitted in one half and read in the other."""
    x, z = (np.column_stack([MEASURES[k](m) for k in use]) for m in (a, b))
    model = GradientBoostingRegressor(random_state=0, n_estimators=300, max_depth=3, learning_rate=0.05)
    return float(np.abs(model.fit(x, y_from).predict(z) - y_to).mean())


def squares(x_from, y_from, x_to):
    """Prediction from each measure and its square, fitted by least squares in one half and read in the other."""
    centre, spread = x_from.mean(0), x_from.std(0)

    def design(x):
        z = (x - centre) / spread
        return np.column_stack([np.ones(len(z)), z, z ** 2])
    return product(design(x_to), np.linalg.lstsq(design(x_from), y_from, rcond=None)[0][:, None])[:, 0]


def together(m, use, variant=None):
    """The measures of ``use`` side by side, in ordinary use or in one variant of the fusion."""
    column = dict(zip(NAMED, VARIANT_BASE[4:]))
    return np.column_stack([MEASURES[k](m) if variant is None else m[f"{variant}_{column[k]}"] for k in use])


def not_fitted_on(a, y_from, b, y_to, names, use):
    """Mean error of ``use`` together when the setting read (language model, decoder, amount of EEG) was left out of the fit."""
    out = {}
    for i, kind in enumerate(("decoder", "amount_of_eeg", "language_model")):
        key, error = np.array([str(n[i]) for n in names]), np.zeros(len(names))
        for one in np.unique(key):
            left = key == one
            error[left] = np.abs(squares(together(a, use)[~left], y_from[~left], together(b, use)[left]) - y_to[left])
        out[kind] = {"mean_error": float(error.mean()), "largest_mean_error_of_one": float(max(error[key == k].mean() for k in np.unique(key)))}
    return out


def resampled(result, rng):
    """The averages of one half with its participants drawn again."""
    people = result["values"].shape[1]
    return averaged(result["values"], np.bincount(rng.integers(0, people, people), minlength=people).astype(float))


def turned_into_the_share(source, target, replicates):
    """Question 1, other measures: a monotone map from each to the share with the target, fitted in one half, read in the other.

    ``read_directly`` is the share without the target as it stands, with no map; ``measured_in_the_other_half`` is the share
    measured with known targets in the fitting half for the same speller. ``together`` holds regressions on several
    measures and their squares; ``variants`` repeats the reading and the regression with other temperatures or weights."""
    def errors(a, b):
        ya, yb = (summed_share(m["prior_true"], m["neural_true"]) for m in (a, b))
        return {"read_directly": np.abs(MEASURES["ncf_share"](b) - yb), "measured_in_the_other_half": np.abs(ya - yb),
                **{k: monotone_error(f(a), ya, f(b), yb) for k, f in MEASURES.items()}}, ya, yb
    a, b = averaged(source["values"]), averaged(target["values"])
    own, ya, yb = errors(a, b)
    joint = {k: np.abs(squares(together(a, use), ya, together(b, use)) - yb) for k, use in TOGETHER.items()}
    rng, draws = np.random.default_rng(SEED), {k: [] for k in (*own, *joint)}
    for _ in range(replicates):
        ra, rb = resampled(source, rng), resampled(target, rng)
        e, ta, tb = errors(ra, rb)
        for k, v in e.items():
            draws[k].append(v.mean())
        for k, use in TOGETHER.items():
            draws[k].append(np.abs(squares(together(ra, use), ta, together(rb, use)) - tb).mean())
    direct = np.array(draws["read_directly"])
    variants = {}
    for v in VARIANTS:
        va, vb = (summed_share(m[f"{v}_prior_true"], m[f"{v}_neural_true"]) for m in (a, b))
        variants[v] = {"read_directly": float(np.abs(summed_share(b[f"{v}_prior_bits"], b[f"{v}_neural_bits"]) - vb).mean()),
                       **{k: float(np.abs(squares(together(a, use, v), va, together(b, use, v)) - vb).mean()) for k, use in TOGETHER.items()}}
    out = {k: {"mean_error": float(e.mean()), "largest_error": float(e.max()),
               **({} if k == "read_directly" else {"error_minus_direct": interval(e.mean() - own["read_directly"].mean(), np.array(draws[k]) - direct)})}
           for k, e in own.items()}
    return {"measures": out, "three_named_measures": boosted_error(a, ya, b, yb, NAMED), "variants": variants,
            "together": {k: {"mean_error": float(e.mean()), "largest_error": float(e.max()),
                             "error_minus_direct": interval(e.mean() - own["read_directly"].mean(), np.array(draws[k]) - direct),
                             "not_fitted_on": not_fitted_on(a, ya, b, yb, target["names"], TOGETHER[k])} for k, e in joint.items()}}


def one_participant(source, target, replicates):
    """Question 1 for one participant at a time: mean distance from the share measured with the targets of all their letters.

    A measured share outside 0 to 1, which a source that misleads in a few letters can cause, is set to the nearer limit.
    Read without targets: the share from all of the participant's letters or from the first ``FEW``. Read with other
    participants' known targets: the share measured in the other half for the same speller; and maps from the participant's
    own simpler measures, fitted over the participants and spellers of that half. ``expected_from_chance`` is the distance
    that would remain if the reading were exact and the participant's targets were drawn from the fused posterior.
    Intervals resample the participants who are read."""
    a, b = (dict(zip(COLUMNS, np.moveaxis(r["values"], -1, 0))) for r in (source, target))  # [speller, participant]
    ya, yb = (np.clip(summed_share(m["prior_true"], m["neural_true"]), 0, 1) for m in (a, b))
    flat_a, flat_b = ({k: v.ravel() for k, v in m.items()} for m in (a, b))
    group = averaged(source["values"])
    guess = {"read_directly": MEASURES["ncf_share"](b), **{f"first_{n}_letters": summed_share(b[f"first_{n}_prior_bits"], b[f"first_{n}_neural_bits"]) for n in FEW},
             "measured_in_the_other_half": np.broadcast_to(summed_share(group["prior_true"], group["neural_true"])[:, None], yb.shape)}
    for k in NAMED:
        x, z = MEASURES[k](flat_a), MEASURES[k](flat_b)
        sign = np.sign(rank_correlation(x, ya.ravel())) or 1.0
        guess[k] = IsotonicRegression(out_of_bounds="clip").fit(sign * x, ya.ravel()).predict(sign * z).reshape(yb.shape)
    for k, use in TOGETHER.items():
        guess[k] = np.clip(squares(together(flat_a, use), ya.ravel(), together(flat_b, use)), 0, 1).reshape(yb.shape)
    error = {k: np.abs(v - yb) for k, v in guess.items()}
    neural, prior = target["drawn"][:, :, 0], target["drawn"][:, :, 1]  # [speller, set of drawn targets, participant]
    chance = np.abs(np.clip(summed_share(prior, neural), 0, 1) - guess["read_directly"][:, None]).mean(1)
    main_one = target["names"].index(("swlda8", max(AMOUNTS), PRIMARY_PRIOR))
    n = yb.shape[1]
    draws = np.random.default_rng(SEED).integers(0, n, (replicates, n))

    def summary(v):
        return interval(v.mean(), v[draws].mean(1))
    out = {"participants": n, "expected_from_chance": float(chance.mean()), "measures": {}, "main_speller": {
        "expected_from_chance": float(chance[main_one].mean()), "measured_share_range": [float(yb[main_one].min()), float(yb[main_one].max())],
        "measures": {k: summary(e[main_one]) for k, e in error.items()}}}
    for k, e in error.items():
        by_person = e.mean(0)
        out["measures"][k] = {"mean_error": summary(by_person), **({} if k == "read_directly" else {"error_minus_direct": summary(by_person - error["read_directly"].mean(0))})}
    return out


def correct_prefixes(cells):
    """The correct text before every letter of its message."""
    letters, out = np.array(list(SYMBOLS), dtype=object), np.empty(len(cells.targets), object)
    for m in cells.messages:
        text = "".join(letters[cells.targets[m]])
        out[m] = [text[:i] for i in range(len(m))]
    return out.astype(str)


def further_spellers():
    """Participant means [speller, participant, ``BASE``] in the two further ALS cohorts. The temperatures of the EEG come
    from other people (second) or other visits (third), those of the language models from the first cohort."""
    table, language, rng = selections("swlda8"), NgramLanguage(), np.random.default_rng(SEED)
    everyday = texts_of(stored_cells("everyday", (0, 1), table))
    second, third = SecondCohort(), ThirdCohort()
    cells = {"second": new_cells(second.people, everyday, SECOND_MESSAGES, second.person, second.targets, rng, same_symbol=False),
             "third": new_cells(third.people, [t for t in everyday if not any(c.isdigit() for c in t)], THIRD_MESSAGES, third.person,
                                third.targets, rng, least=3)}
    neural = {"second": {k: second.posteriors(cells["second"], k) for k in second.amounts}, "third": {"all": third.posteriors(cells["third"])}}
    temperature = {order: language.temperature(order, table, np.arange(len(table))) for order in language.models}
    out = {}
    for cohort, c in cells.items():
        texts, place = np.unique(correct_prefixes(c), return_inverse=True)
        _, mean = person_means(c.people)
        values, names = [], []
        for order in language.models:
            rows = np.stack([(third.restricted if cohort == "third" else np.asarray)(language.prior(t, order)) for t in texts])
            p = scaled(rows, temperature[order])[place]
            for amount, q in neural[cohort].items():
                values.append(product(letter_values(q, p, c.targets)[0][:len(BASE)], mean.T).T)
                names.append((amount, order))
        out[cohort] = {"values": np.array(values), "names": names, "letters": len(c.targets)}
    return out


def carried_to_other_cohorts(read, further, replicates):
    """Maps learned on all participants of the first cohort, read unchanged in the two further cohorts; the share without
    the target is read as it stands. Participants of both cohorts are resampled."""
    source = np.concatenate([read[h]["values"] for h in "AB"], axis=1)

    def errors(a, b):
        ya, yb = (summed_share(m["prior_true"], m["neural_true"]) for m in (a, b))
        return {"read_directly": np.abs(MEASURES["ncf_share"](b) - yb), **{k: monotone_error(MEASURES[k](a), ya, MEASURES[k](b), yb) for k in CARRIED},
                **{k: np.abs(squares(together(a, use), ya, together(b, use)) - yb) for k, use in TOGETHER.items()}}, yb

    out, weight = {}, lambda n, rng: np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
    for cohort, f in further.items():
        own, true = errors(averaged(source), averaged(f["values"], columns=BASE))
        rng, draws = np.random.default_rng(SEED), {k: [] for k in own}
        for _ in range(replicates):
            a = averaged(source, weight(source.shape[1], rng))
            for k, e in errors(a, averaged(f["values"], weight(f["values"].shape[1], rng), BASE))[0].items():
                draws[k].append(e.mean())
        out[cohort] = {
            "spellers": len(true), "participants": f["values"].shape[1], "letters": f["letters"], "true_share_range": [float(true.min()), float(true.max())],
            "measures": {k: {"mean_error": float(e.mean()), "largest_error": float(e.max()), **({} if k == "read_directly" else {
                "error_minus_direct": interval(e.mean() - own["read_directly"].mean(), np.array(draws[k]) - np.array(draws["read_directly"]))})}
                for k, e in own.items()}}
    return out


def other_fusion_rules(half):
    """Error of the share read without the target in one half when the two sources are fused in another way. The sources
    keep their own held-out temperatures; the reference is the ablation with known targets for the same fused posterior."""
    table = selections("swlda8")
    rows = np.flatnonzero(halves(table) == half)
    targets, groups = target_indices(table)[rows], table[CLUSTER].to_numpy()[rows]
    priors, index = stored_priors()
    context = table["context_prefix"].map(index).to_numpy(int)[rows]
    language = [scaled(r[context], held_out_temperature(r[context], targets, groups)) for r in priors.values()]
    _, mean = person_means(groups)
    values = {rule: [] for rule in RULES}
    for decoder in DECODERS:
        for raw in neural_posteriors(decoder):
            q = scaled(raw[rows], held_out_temperature(raw[rows], targets, groups))
            for p in language:
                for rule in RULES:
                    f = fused_by(rule, q, p, targets, groups)
                    four = np.array([*bits_moved(f, q, p), *bits_supplied(f, q, p, targets), f.argmax(1) == targets], float)
                    values[rule].append(product(four, mean.T).mean(1))
    out = {}
    for rule, v in values.items():
        neural, prior, neural_true, prior_true, correct = np.array(v).T
        true = summed_share(prior_true, neural_true)
        error = np.abs(summed_share(prior, neural) - true)
        out[rule] = {"mean_error": float(error.mean()), "median_error": float(np.median(error)), "largest_error": float(error.max()),
                     "true_share_range": [float(true.min()), float(true.max())], "accuracy": float(correct.mean())}
    return out


def foretelling(source, target, replicates):
    """Question 2: map from a measure in ordinary use to the overturned choices, fitted in one half, read in the other."""
    a, b = averaged(source["values"]), averaged(target["values"])
    out = {"overturned_mean": float(b["overturned"].mean()), "overturned_largest": float(b["overturned"].max()), "measures": {}}
    for k, f in MEASURES.items():
        error = monotone_error(f(a), a["overturned"], f(b), b["overturned"])
        out["measures"][k] = {"rank": rank_correlation(f(b), b["overturned"]), "mean_error": float(error.mean()),
                              "largest_error": float(error.max())}
    for label, use in (("three_named_measures", NAMED), ("three_named_measures_and_ncf", (*NAMED, "ncf_share"))):
        x, z = (np.column_stack([MEASURES[k](m) for k in use]) for m in (a, b))
        model = GradientBoostingRegressor(random_state=0, n_estimators=300, max_depth=3, learning_rate=0.05)
        out[label] = float(np.abs(model.fit(x, a["overturned"]).predict(z) - b["overturned"]).mean())
    joint = {k: float(np.abs(squares(together(a, use), a["overturned"], together(b, use)) - b["overturned"]).mean()) for k, use in TOGETHER.items()}
    rng, draws = np.random.default_rng(SEED), {k: [] for k in (*MEASURES, *TOGETHER)}
    for _ in range(replicates):
        a, b = (averaged(r["values"], np.bincount(rng.integers(0, r["values"].shape[1], r["values"].shape[1]),
                                                  minlength=r["values"].shape[1]).astype(float)) for r in (source, target))
        for k, f in MEASURES.items():
            draws[k].append(monotone_error(f(a), a["overturned"], f(b), b["overturned"]).mean())
        for k, use in TOGETHER.items():
            draws[k].append(np.abs(squares(together(a, use), a["overturned"], together(b, use)) - b["overturned"]).mean())
    ncf = out["measures"]["ncf_share"]["mean_error"]
    out["together"] = {k: {"mean_error": e, "error_minus_ncf": interval(e - ncf, np.array(draws[k]) - np.array(draws["ncf_share"]))} for k, e in joint.items()}
    for k in MEASURES:
        out["measures"][k]["error_minus_ncf"] = interval(out["measures"][k]["mean_error"] - out["measures"]["ncf_share"]["mean_error"],
                                                         np.array(draws[k]) - np.array(draws["ncf_share"]))
    return out


def context_check(result):
    """Question 3 in one half."""
    right, wrong = result["right"], result["wrong"]
    out = {"people": result["sampled_people"], "letters": LETTERS, "samples_per_person": REPEATS, "measures": {}}
    full = np.array([a == max(AMOUNTS) for _, a, _ in result["names"]])
    for i, k in enumerate(CHECKS):
        own = np.array([separation(r[i], w[i]) for r, w in zip(right, wrong)])
        out["measures"][k] = {"median": float(np.median(own)), "p10": float(np.percentile(own, 10)),
                              "p90": float(np.percentile(own, 90)), "median_all_eeg": float(np.median(own[full])),
                              "one_threshold_for_all": separation(right[:, i].ravel(), wrong[:, i].ravel())}
    out["shared_below_zero"] = {"right_context": float((right[:, 0] < 0).mean()), "wrong_context": float((wrong[:, 0] < 0).mean())}
    m = averaged(result["values"])
    out["model_bits_wrong_context"] = {"without_target": float(m["prior_bits_wrong"].mean()),
                                       "with_target": float(m["prior_true_wrong"].mean())}
    return out


def main_systems(posteriors, priors, index, table, replicates):
    """Question 4: all participants, all recorded EEG."""
    groups, targets = table[CLUSTER].to_numpy(), target_indices(table)
    context = table["context_prefix"].map(index).to_numpy(int)
    people, mean = person_means(groups)
    rng = np.random.default_rng(SEED)
    weights = np.stack([np.ones(len(people)), *(np.bincount(rng.integers(0, len(people), len(people)), minlength=len(people))
                                                for _ in range(replicates))]).astype(float)
    out = {}
    for decoder in ("swlda8", "logistic"):
        raw = posteriors[decoder, max(AMOUNTS)]
        q = scaled(raw, held_out_temperature(raw, targets, groups))
        for model in (PRIMARY_PRIOR, "ngram5_kn"):
            p = priors[model][context]
            letter, _ = letter_values(q, scaled(p, held_out_temperature(p, targets, groups)), targets)
            by_person = product(letter[:len(BASE)], mean.T)
            b = dict(zip(BASE, (product(weights, by_person.T) / weights.sum(1, keepdims=True)).T))
            values = {"share_without_target": summed_share(b["prior_bits"], b["neural_bits"]),
                      "share_with_target": summed_share(b["prior_true"], b["neural_true"]), "mean_letter_share": b["letter_share"],
                      "eeg_only": b["neural_bits"], "eeg_only_with_target": b["neural_true"], "model_only": b["prior_bits"],
                      "model_only_with_target": b["prior_true"], "either": b["shared"],
                      "total": b["neural_bits"] + b["prior_bits"] + b["shared"],
                      "total_with_target": b["neural_true"] + b["prior_true"] + b["shared"]}
            values["share_difference"] = values["share_without_target"] - values["share_with_target"]
            out[f"{decoder}|{model}"] = {k: interval(v[0], v[1:]) for k, v in values.items()}
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--replicates", type=int, default=N_BOOTSTRAP)
    parser.add_argument("--output", type=Path, default=PROJECT / "output" / NAME)
    parser.add_argument("--allow-unpinned", action="store_true")
    args = parser.parse_args(argv)
    started, pinned = time.time(), require_pinned_environment(allow=args.allow_unpinned)
    table = selections("swlda8")
    member = halves(table)
    priors, index = stored_priors()
    posteriors = {(d, a): rows for d in DECODERS for a, rows in zip(AMOUNTS, neural_posteriors(d))}
    print(f"loaded {len(posteriors) * len(priors)} spellers, {time.time() - started:.0f} s", flush=True)
    read = {h: read_half(posteriors, priors, index, table, h, member) for h in "AB"}
    print(f"read both halves, {time.time() - started:.0f} s", flush=True)
    with ProcessPoolExecutor(2) as pool:
        rules = dict(zip("AB", pool.map(other_fusion_rules, "AB")))
    print(f"other fusion rules, {time.time() - started:.0f} s", flush=True)
    digest = {
        "description": __doc__, "spellers": len(posteriors) * len(priors), "models": sorted(priors), "decoders": DECODERS,
        "amounts_of_eeg": AMOUNTS, "halves": {h: {"participants": len(r["people"]), "letters": r["letters"],
                                                  "letters_with_another_context": r["drawable"]} for h, r in read.items()},
        "share": {h: share_accuracy(r, args.replicates) for h, r in read.items()},
        "other_fusion_rules": rules,
        "turned_into_the_share": {f"{a}_to_{b}": turned_into_the_share(read[a], read[b], args.replicates) for a, b in ("AB", "BA")},
        "one_participant": {f"{a}_to_{b}": one_participant(read[a], read[b], args.replicates) for a, b in ("AB", "BA")},
        "carried_to_other_cohorts": carried_to_other_cohorts(read, further_spellers(), args.replicates),
        "foretelling": {f"{a}_to_{b}": foretelling(read[a], read[b], args.replicates) for a, b in ("AB", "BA")},
        "context_check": {h: context_check(r) for h, r in read.items()},
        "main_systems": main_systems(posteriors, priors, index, table, args.replicates),
        "replicates": args.replicates, "seed": SEED, "pinned_environment": pinned, **code_provenance(),
        "environment": environment()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(_json_safe(digest), indent=1, sort_keys=True) + "\n")
    if args.output.name == NAME and args.output.parent == PROJECT / "output":
        shutil.copyfile(args.output, PROJECT / "results" / "digests" / NAME)
    print(f"wrote {args.output} in {time.time() - started:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
