"""The language model's influence measured on the archived online choices, without a rebuilt decoder (Table S71, Note S1.42).

The neural evidence is the symbol the online system selected and how reliable the system was in that session and
condition (``archived_choice``); no EEG and no reconstruction is read. The language prior, its held-out temperature and
the equal-weight fusion are those of the main analysis. Every measure is computed again with the reconstructed
classifier (SWLDA) on the same selections, and the two are compared within participants. A bare choice carries less
than a posterior, so the choices of SWLDA are also read in the way the archived ones are (``swlda8_choices``): this
comparison differs only in who made the choice. ``only_the_choices`` gives, for six rebuilt decoders, what reading the
choices in place of the posterior changes by itself.

Groups: static collection (one fixed number of flashes, online choices without a language model), its sessions with
at least 90% and under 90% agreement between a reconstructed decoder and the archive (SWLDA, and the logistic decoder),
and dynamic stopping. The choices of the online bigram condition were made with a language model and take no part, neither
in the groups nor in the reliabilities. Agreement is that of a session over all its conditions, as in Tables S55 and S63.

Measures (participant-weighted): prior share, 1 minus NCF averaged over selections; the share of the averaged bits,
read without the target and with it; and what the prior did to the choices. Variants: reliability per participant,
errors placed in the row and column of the target as often as the other participants' errors were, a held-out
temperature on the choices' posterior, and every other language prior. Intervals resample participants; within a
replicate all measures, groups and decoders use the same draw.

A bare choice does not say how often the prior would rescue or overturn it. ``rates_at_archived_accuracy`` therefore reads
those rates at the accuracy of the archived choices from their curve over 30 rebuilt spellers (six decoders, five
amounts of EEG), and tells how far such a curve falls from a decoder that took no part in it.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

PROJECT = Path(__file__).resolve().parents[1]
for entry in (PROJECT, PROJECT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from authorship.archived_choice import choice_posterior, neighbour_share, read_at_accuracy, reliability  # noqa: E402
from authorship.evidence_matching import group_curves  # noqa: E402
from authorship.information_share import bits_moved, bits_supplied, fuse, summed_share  # noqa: E402
from authorship.provenance import code_provenance, environment, require_pinned_environment  # noqa: E402
from authorship.speller_systems import (AMOUNTS, DECODERS, held_out_temperature, interval, neural_posteriors, person_means,  # noqa: E402
                                        product, scaled, selections, stored_priors, target_indices)
from phantom_audit import _json_safe  # noqa: E402
from run_stats import CLUSTER, N_BOOTSTRAP, PRIMARY_PRIOR, SEED  # noqa: E402

NAME = "archived_choice_digest"
DYNAMIC, ONLINE_MODEL = ("Dyn", "Wet", "Dry"), "DynBigram"
DRY = "Dry"  # the recordings of Study N with dry electrodes
RATES = ("own_correct", "fused_correct", "gain", "rescue", "capture", "changed", "prior_share")
BITS = ("neural", "prior", "neural_true", "prior_true")
SHARES = ("prior_share", "share", "share_with_target")
LIKE_FOR_LIKE = ("own_correct", *SHARES)
AT_ACCURACY = ("rescue", "capture", "prior_share")
MEMBERS = ("logistic", "xdawn_riemann", "eegnet")  # of the pooled decoder
RELATED = {"pool": MEMBERS, **{m: ("pool",) for m in MEMBERS}, "swlda8": ("swlda16",), "swlda16": ("swlda8",)}


def row_values(neural, prior, targets):
    """What fusion does to every selection: rates, prior share and the four bits."""
    fused = fuse(neural, prior)
    own, out = neural.argmax(1), fused.argmax(1)
    (by_neural, by_prior), (true_neural, true_prior) = bits_moved(fused, neural, prior), bits_supplied(fused, neural, prior, targets)
    a, b = own == targets, out == targets
    return {"own_correct": a, "fused_correct": b, "gain": b.astype(float) - a, "rescue": b & ~a, "capture": a & ~b, "changed": own != out,
            "prior_share": by_prior / (by_prior + by_neural), "neural": by_neural, "prior": by_prior,
            "neural_true": true_neural, "prior_true": true_prior}


def group_means(values, groups, mask, weights):
    """Every measure of one group of selections, as an array: the estimate first, then one value per replicate."""
    _, matrix = person_means(groups, mask)
    empty = ~np.isfinite(matrix).all(1)
    columns = np.column_stack([np.asarray(values[k], float) for k in (*RATES, *BITS)])
    means = product(np.where(empty[:, None], 0.0, matrix), columns)
    means[empty] = np.nan
    curves = dict(zip((*RATES, *BITS), group_curves(means, weights).T))
    out = {k: 100.0 * curves[k] for k in RATES}
    return {**out, "share": 100.0 * summed_share(curves["prior"], curves["neural"]),
            "share_with_target": 100.0 * summed_share(curves["prior_true"], curves["neural_true"])}


def summarised(curves):
    return {k: interval(v[0], v[1:]) for k, v in curves.items()}


def minus(a, b, keys=SHARES):
    return {k: interval((a[k] - b[k])[0], (a[k] - b[k])[1:]) for k in keys}


def by_person(values, groups, mask):
    """Prior share of every participant with selections in the group."""
    return pd.Series(100.0 * np.asarray(values["prior_share"])[mask]).groupby(groups[mask]).mean()


def rank_agreement(a, b, rng, replicates):
    """Rank correlation over participants, resampled by participant."""
    a, b = a.to_numpy(), b.to_numpy()
    draws = rng.integers(0, len(a), (replicates, len(a)))
    return {**interval(spearmanr(a, b)[0], [spearmanr(a[d], b[d])[0] for d in draws]), "participants": len(a),
            "mean_absolute_difference": float(np.abs(a - b).mean())}


def only_the_choices(posterior, choices):
    """Prior share from the choices of a decoder, from its posterior, and their difference: {decoder: group means} each."""
    out = {d: {"posterior": interval(posterior[d][0], posterior[d][1:]), "choices": interval(choices[d][0], choices[d][1:]),
               "choices_minus_posterior": interval((choices[d] - posterior[d])[0], (choices[d] - posterior[d])[1:])} for d in choices}
    mean = np.mean([choices[d] - posterior[d] for d in choices], 0)
    return {**out, "mean_of_the_decoders": interval(mean[0], mean[1:])}


def rates_at_archived_accuracy(rebuilt, main_decoder, online):
    """``rebuilt``: {(decoder, amount): group means}; ``main_decoder`` and ``online`` are read on the same draws."""
    decoder = np.array([d for d, _ in rebuilt])
    accuracy = np.stack([c["own_correct"] for c in rebuilt.values()])
    out = {"archived_accuracy": interval(online[0], online[1:]), "settings": len(rebuilt), "decoders": len(set(decoder)),
           "accuracy_of_the_settings": {"smallest": float(accuracy[:, 0].min()), "largest": float(accuracy[:, 0].max())}, "rates": {}}
    for k in AT_ACCURACY:
        rate = np.stack([c[k] for c in rebuilt.values()])
        r = read_at_accuracy(accuracy, rate, decoder, online, RELATED)
        gap = main_decoder[k] - r["read"]
        out["rates"][k] = {"read": interval(r["read"][0], r["read"][1:]), "swlda8": interval(main_decoder[k][0], main_decoder[k][1:]),
                           "swlda8_minus": interval(gap[0], gap[1:]), "left_out": r["left_out"], "left_out_with_related": r["left_out_with_related"],
                           "smallest": float(rate[:, 0].min()), "largest": float(rate[:, 0].max()),
                           "curve": np.polyfit(accuracy[:, 0], rate[:, 0], 2).tolist()}
    out["points"] = [{"decoder": d, "amount": int(a), "accuracy": float(c["own_correct"][0]), **{k: float(c[k][0]) for k in AT_ACCURACY}}
                     for (d, a), c in rebuilt.items()]
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--replicates", type=int, default=N_BOOTSTRAP)
    parser.add_argument("--output", type=Path, default=PROJECT / "output" / f"{NAME}.json")
    parser.add_argument("--allow-unpinned", action="store_true")
    args = parser.parse_args(argv)
    started, pinned, rng = time.time(), require_pinned_environment(allow=args.allow_unpinned), np.random.default_rng(SEED)

    table = selections("swlda8")
    people, targets = table[CLUSTER].to_numpy(), target_indices(table)
    archived, condition = target_indices(table, "archive_selected_symbol"), table["condition"].to_numpy()
    session = (table[CLUSTER] + "|" + table["session_id"].astype(str)).to_numpy()
    right, no_model = archived == targets, condition != ONLINE_MODEL
    priors, index = stored_priors()
    context = table["context_prefix"].map(index).to_numpy(int)

    def calibrated(rows):
        return scaled(rows, held_out_temperature(rows, targets, people))
    raw = {d: np.stack(selections(d)["p_neural"].map(np.asarray).to_numpy()) for d in ("swlda8", "logistic")}
    agreement = {d: pd.Series(q.argmax(1) == archived).groupby(session).agg(["sum", "size"]) for d, q in raw.items()}
    high = {d: pd.Series(session).map(10 * a["sum"] >= 9 * a["size"]).to_numpy(bool) for d, a in agreement.items()}

    unit = np.char.add(np.char.add(session.astype(str), "|"), condition.astype(str))
    a = reliability(right, unit, people, no_model)
    near = neighbour_share(archived, targets, people, no_model)
    evidence = {"swlda8": calibrated(raw["swlda8"]), "archived": choice_posterior(archived, a),
                "archived_by_participant": choice_posterior(archived, reliability(right, people, people, no_model)),
                "archived_with_neighbours": choice_posterior(archived, a, near),
                "logistic": calibrated(raw["logistic"])}
    evidence["archived_calibrated"] = calibrated(evidence["archived"])

    def from_choices(rows):
        """A decoder's own choices, read in the way the archived ones are."""
        own = rows.argmax(1)
        return choice_posterior(own, reliability(own == targets, unit, people, no_model))
    evidence["swlda8_choices"] = from_choices(raw["swlda8"])
    prior = calibrated(priors[PRIMARY_PRIOR][context])
    values = {k: row_values(q, prior, targets) for k, q in evidence.items()}

    dynamic = np.isin(condition, DYNAMIC)
    static = ~dynamic & no_model
    groups = {"static": static, "static_high": static & high["swlda8"], "static_low": static & ~high["swlda8"],
              "static_high_logistic": static & high["logistic"], "static_low_logistic": static & ~high["logistic"],
              "dynamic": dynamic, "without_online_model": no_model, **{f"condition_{c}": condition == c for c in np.unique(condition[no_model])},
              "without_online_model_or_dry_electrodes": no_model & (condition != DRY)}
    n = len(np.unique(people))
    weights = np.vstack([np.ones(n), np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(args.replicates)])])

    curves = {g: {k: group_means(v, people, mask, weights) for k, v in values.items()} for g, mask in groups.items()}
    result = {"groups": {}, "low_minus_high": {}}
    rebuilt = {g: {} for g in ("without_online_model", "static", "static_high", "static_low")}
    bare = {g: {} for g in (*rebuilt, "dynamic")}
    whole = {g: {} for g in bare}
    for d in DECODERS:
        for amount, rows in zip(AMOUNTS, neural_posteriors(d)):
            if amount == max(AMOUNTS):
                for held, q in ((bare, from_choices(rows)), (whole, calibrated(rows))):
                    of = row_values(q, prior, targets)
                    for g in held:
                        held[g][d] = group_means(of, people, groups[g], weights)["prior_share"]
            read = row_values(calibrated(rows), prior, targets)
            for g, by_speller in rebuilt.items():
                by_speller[d, amount] = group_means(read, people, groups[g], weights)
    choices = {**values["archived"], "own_correct": right}
    result["at_archived_accuracy"] = {g: rates_at_archived_accuracy(c, curves[g]["swlda8"], group_means(choices, people, groups[g], weights)["own_correct"])
                                      for g, c in rebuilt.items()}
    result["only_the_choices"] = {g: only_the_choices(whole[g], c) for g, c in bare.items()}
    for g, mask in groups.items():
        online = group_means({**values["archived"], "own_correct": right}, people, mask, weights)["own_correct"]
        result["groups"][g] = {
            "selections": int(mask.sum()), "participants": int(len(set(people[mask]))), "archived_accuracy": interval(online[0], online[1:]),
            "evidence": {k: summarised(c) for k, c in curves[g].items()},
            "swlda8_minus": {k: minus(curves[g]["swlda8"], curves[g][k]) for k in values if k.startswith("archived")},
            "swlda8_choices_minus_archived": minus(curves[g]["swlda8_choices"], {**curves[g]["archived"], "own_correct": online}, LIKE_FOR_LIKE)}
    for name, (low, top) in {"swlda8": ("static_low", "static_high"), "logistic": ("static_low_logistic", "static_high_logistic")}.items():
        gap = {k: {m: curves[low][k][m] - curves[top][k][m] for m in SHARES} for k in values}
        result["low_minus_high"][name] = {
            "evidence": {k: summarised(v) for k, v in gap.items()},
            "swlda8_minus": {k: minus(gap["swlda8"], gap[k]) for k in values if k.startswith("archived")},
            "swlda8_choices_minus_archived": minus(gap["swlda8_choices"], gap["archived"])}
    result["participants"] = {g: rank_agreement(by_person(values["swlda8"], people, groups[g]), by_person(values["archived"], people, groups[g]), rng, args.replicates)
                              for g in ("static", "without_online_model")}
    result["participants_choices"] = {g: rank_agreement(by_person(values["swlda8_choices"], people, groups[g]), by_person(values["archived"], people, groups[g]), rng, args.replicates)
                                      for g in ("static", "without_online_model")}
    result["archived_share_and_accuracy"] = {
        g: float(spearmanr(by_person(values["archived"], people, groups[g]), pd.Series(right[groups[g]].astype(float)).groupby(people[groups[g]]).mean())[0])
        for g in ("static", "without_online_model")}

    one, per_prior = weights[:1], {}
    for model, rows in priors.items():
        p = calibrated(rows[context])
        read = {k: group_means(row_values(evidence[k], p, targets), people, static, one) for k in ("swlda8", "archived", "swlda8_choices")}
        per_prior[model] = {k: {m: float(v[m][0]) for m in SHARES} for k, v in read.items()}
    result["priors"] = {"values": per_prior, "n": len(per_prior)}
    for m in SHARES:
        x, y = (np.array([v[k][m] for v in per_prior.values()]) for k in ("swlda8", "archived"))
        result["priors"][m] = {"rank": float(spearmanr(x, y)[0]), "mean_absolute_difference": float(np.abs(x - y).mean()),
                               "largest_difference": float(np.abs(x - y).max())}
    x, y = (np.array([v[k]["prior_share"] for v in per_prior.values()]) for k in ("swlda8_choices", "archived"))
    result["priors"]["prior_share_from_choices"] = {"rank": float(spearmanr(x, y)[0]), "mean_absolute_difference": float(np.abs(x - y).mean()),
                                                    "largest_difference": float(np.abs(x - y).max())}
    wrong = no_model & ~right
    digest = {"description": __doc__, "prior": PRIMARY_PRIOR, "result": result,
              "reliability": {"mean": float(a[no_model].mean()), "accuracy": float(right[no_model].mean()), "neighbour_share_of_errors": float(near[wrong].mean()),
                              "neighbour_share_by_chance": 10 / 35,
                              "log_loss": {k: float(-np.log(q[np.arange(len(q)), targets])[no_model].mean()) for k, q in evidence.items()}},
              "bootstrap": {"replicates": args.replicates, "seed": SEED, "cluster": CLUSTER}, "pinned_environment": pinned,
              **code_provenance(), "environment": environment()}
    args.output.write_text(json.dumps(_json_safe(digest), indent=1, sort_keys=True, allow_nan=False) + "\n")
    if args.output.resolve() == (PROJECT / "output" / f"{NAME}.json").resolve() and args.replicates == N_BOOTSTRAP:
        shutil.copyfile(args.output, PROJECT / "results" / "digests" / f"{NAME}.json")
    print(f"wrote {args.output} in {time.time() - started:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
