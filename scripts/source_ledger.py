"""The three lines of the information ledger in 720 spellers per half of the participants (``authorship.ledger``).

1. Agreement in bits. Each line read without the target is set against the same line from ablation with known targets: bias,
   limits of agreement and largest error over the spellers. Shared bits are the same with and without the target.
2. Self-check. Unique bits can be read without the target in two ways, as a divergence and as a difference of entropies. The
   two agree when the sources state the chances they have. Does the gap between them show, still without targets, how far the
   pooled share is from ablation? Six ways to scale the two sources and five other fusion rules
   (``authorship.fusion_rules``) give small and large errors. A cut-off is learned in one half and read in the other.
3. Equal accuracy. Among spellers whose accuracy lies within one percentage point, how far apart is the part of the unique
   information that the language model supplied, and does it go with the correct EEG choices lost when the language model
   reads another trial's context? The same without the n-gram models, among neural language models only.
4. The lines of example spellers for all participants, with the recorded context and with another trial's (mean of 200
   exchanges), on the letters whose context can be exchanged; and how far the lines are from ablation in single participants.

Spellers, halves, temperatures and participants are those of ``information_account``; intervals resample participants.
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

from authorship.calibration import fit_temperature  # noqa: E402
from authorship.fusion_rules import RULES, fused_by  # noqa: E402
from authorship.information_share import bits_moved, bits_supplied, entropy_bits, fuse, shared_bits, summed_share, three_entropy_share  # noqa: E402
from authorship.provenance import code_provenance, environment, require_pinned_environment  # noqa: E402
from authorship.speller_systems import (AMOUNTS, DECODERS, halves, held_out_temperature, interval, neural_posteriors,  # noqa: E402
                                        person_means, product, scaled, selections, stored_priors, swapped_contexts, target_indices)
from information_account import averaged, rank_correlation, read_half  # noqa: E402
from phantom_audit import _json_safe  # noqa: E402
from run_stats import CLUSTER, N_BOOTSTRAP, PRIMARY_PRIOR, SEED  # noqa: E402

NAME = "source_ledger_digest.json"
COLUMNS = ("unique_neural", "unique_model", "shared", "neural_true", "model_true", "entropy_neural", "entropy_model", "entropy_fused", "correct")
SCALINGS = ("held_out", "other_half", "one_temperature", "none", "eeg_half", "eeg_double")
CONDITIONS = (*SCALINGS, *(f"rule_{r}" for r in RULES))
CHECKS = ("unique_model", "unique_neural", "shares")  # which gap is read: bits of one line, or the two forms of the pooled share
SMALL, LARGE, BAND, FEWEST, EXCHANGES = 0.02, 0.05, 0.01, 10, 200
NEURAL_ONLY = "neural_language_models_only"
EXAMPLES = {"all_flashes": (99, PRIMARY_PRIOR), "one_sequence": (1, PRIMARY_PRIOR), "all_flashes_5gram": (99, "ngram5_kn"), "one_sequence_5gram": (1, "ngram5_kn")}


def lines_of(neural, prior, targets, fused=None):
    """``COLUMNS`` for every letter; ``fused`` is given when the sources were not fused by their product."""
    f = fuse(neural, prior) if fused is None else fused
    return np.array([*bits_moved(f, neural, prior), shared_bits(neural, prior), *bits_supplied(f, neural, prior, targets),
                     entropy_bits(neural), entropy_bits(prior), entropy_bits(f), f.argmax(-1) == targets], float)


def self_check_gaps(m) -> dict:
    """Divergence form minus entropy form of both unique lines (bits) and of the pooled share, without targets."""
    model, neural = m["entropy_neural"] - m["entropy_fused"], m["entropy_model"] - m["entropy_fused"]
    return {"unique_model": m["unique_model"] - model, "unique_neural": m["unique_neural"] - neural,
            "shares": summed_share(m["unique_model"], m["unique_neural"])
            - three_entropy_share(m["entropy_neural"], m["entropy_model"], m["entropy_fused"])}


def share_error(m):
    """Distance of the pooled share read without targets from the one that ablation gives."""
    return np.abs(summed_share(m["unique_model"], m["unique_neural"]) - summed_share(m["model_true"], m["neural_true"]))


def agreement(read, measured) -> dict:
    d = np.asarray(read, float) - np.asarray(measured, float)
    sd = d.std(ddof=1)
    return {"bias": float(d.mean()), "sd": float(sd), "limits": [float(d.mean() - 1.96 * sd), float(d.mean() + 1.96 * sd)],
            "largest": float(np.abs(d).max()), "mean_absolute": float(np.abs(d).mean()),
            "range": [float(np.min(measured)), float(np.max(measured))], "rank": rank_correlation(read, measured)}


def cut_between(gap, error, low=SMALL, high=LARGE) -> float:
    """The gap that best divides errors below ``low`` from errors above ``high`` (balanced accuracy; midway between values)."""
    small, large = np.sort(gap[error < low]), np.sort(gap[error > high])
    values = np.unique(np.concatenate([small, large]))
    cuts = (values[1:] + values[:-1]) / 2
    balanced = np.searchsorted(small, cuts) / len(small) + 1 - np.searchsorted(large, cuts) / len(large)
    best = np.flatnonzero(balanced == balanced.max())
    return float(cuts[best[len(best) // 2]])


def read_cut(gap, error, cut, low=SMALL, high=LARGE) -> dict:
    small, large = gap[error < low], gap[error > high]
    return {"small_errors": len(small), "small_errors_below": int((small < cut).sum()),
            "large_errors": len(large), "large_errors_above": int((large >= cut).sum())}


def accuracy_bands(accuracy, share, lost=None, width=BAND) -> list:
    """For every speller, the spellers at most ``width`` more accurate: range of ``share`` and its rank with ``lost``."""
    order = np.argsort(accuracy, kind="stable")
    a, s = accuracy[order], share[order]
    ends = np.searchsorted(a, a + width, "right")
    out = []
    for i, end in enumerate(ends):
        while a[end - 1] - a[i] > width:  # rounding of a + width
            end -= 1
        band = {"spellers": int(end - i), "accuracy": [float(a[i]), float(a[end - 1])], "range": float(np.ptp(s[i:end])),
                "lowest": int(order[i + s[i:end].argmin()]), "highest": int(order[i + s[i:end].argmax()])}
        if lost is not None and end - i >= FEWEST:
            band["rank_with_loss"] = rank_correlation(s[i:end], lost[order][i:end])
        out.append(band)
    return out


def read_conditions(half):
    """Participant means [condition, speller, participant, ``COLUMNS``] in one half."""
    table = selections("swlda8")
    member, all_targets = halves(table), target_indices(table)
    rows, other = np.flatnonzero(member == half), np.flatnonzero(member != half)
    targets, groups = all_targets[rows], table[CLUSTER].to_numpy()[rows]
    priors, index = stored_priors()
    context = table["context_prefix"].map(index).to_numpy(int)
    _, mean = person_means(groups)
    posteriors = {d: neural_posteriors(d) for d in DECODERS}
    everyone = np.concatenate([r for rows_ in posteriors.values() for r in rows_[:, other]])
    t_neural = fit_temperature(everyone, np.tile(all_targets[other], len(DECODERS) * len(AMOUNTS)))
    t_model = fit_temperature(np.concatenate([r[context[other]] for r in priors.values()]), np.tile(all_targets[other], len(priors)))
    language = []
    for r in priors.values():
        own, others = r[context[rows]], r[context[other]]
        language.append((scaled(own, held_out_temperature(own, targets, groups)), scaled(own, fit_temperature(others, all_targets[other])),
                         scaled(own, t_model), own))
    out = [[] for _ in CONDITIONS]
    for decoder in DECODERS:
        for raw in posteriors[decoder]:
            own = raw[rows]
            q = scaled(own, held_out_temperature(own, targets, groups))
            neural = (q, scaled(own, fit_temperature(raw[other], all_targets[other])), scaled(own, t_neural), own)
            half_q, double_q = scaled(q, 2.0), scaled(q, 0.5)
            for p in language:
                pairs = [*zip(neural, p), (half_q, p[0]), (double_q, p[0])]
                found = [lines_of(a, b, targets) for a, b in pairs]
                found += [lines_of(q, p[0], targets, fused_by(rule, q, p[0], targets, groups)) for rule in RULES]
                for k, x in enumerate(found):
                    out[k].append(product(x, mean.T).T)
    return np.array(out)


def in_columns(values, weights=None) -> dict:
    """{column: [condition, speller]}, participant-weighted."""
    w = np.ones(values.shape[2]) if weights is None else weights
    return dict(zip(COLUMNS, np.moveaxis(np.einsum("kspc,p->ksc", values, w) / w.sum(), -1, 0)))


def resample(n, rng):
    return np.bincount(rng.integers(0, n, n), minlength=n).astype(float)


def self_check(read, replicates) -> dict:
    """Question 2, both halves."""
    means = {h: in_columns(v) for h, v in read.items()}
    error, gaps = ({h: f(m) for h, m in means.items()} for f in (share_error, self_check_gaps))
    out = {"spellers": int(error["A"].size), "small": SMALL, "large": LARGE, "conditions": {}, "rank": {}, "cut": {}, "points": {}}
    for k, name in enumerate(CONDITIONS):
        out["conditions"][name] = {h: {"mean_error": float(error[h][k].mean()), "largest_error": float(error[h][k].max()),
                                       "mean_gap": {c: float(np.abs(gaps[h][c][k]).mean()) for c in CHECKS},
                                       "signed_gap": {c: float(gaps[h][c][k].mean()) for c in CHECKS},
                                       "rank": {c: rank_correlation(np.abs(gaps[h][c][k]), error[h][k]) for c in CHECKS}} for h in "AB"}
    use = {"all": np.arange(len(CONDITIONS)), "scalings": np.arange(len(SCALINGS))}
    draws = {(h, u, c): [] for h in "AB" for u in use for c in CHECKS}
    for h in "AB":
        rng = np.random.default_rng(SEED)
        for _ in range(replicates):
            m = in_columns(read[h], resample(read[h].shape[2], rng))
            e, g = share_error(m), self_check_gaps(m)
            for u, keep in use.items():
                for c in CHECKS:
                    draws[h, u, c].append(rank_correlation(np.abs(g[c][keep]).ravel(), e[keep].ravel()))
    for u, keep in use.items():
        out["rank"][u] = {c: {h: interval(rank_correlation(np.abs(gaps[h][c][keep]).ravel(), error[h][keep].ravel()), draws[h, u, c]) for h in "AB"} for c in CHECKS}
        out["cut"][u] = {}
        for c in CHECKS:
            flat = {h: (np.abs(gaps[h][c][keep]).ravel(), error[h][keep].ravel()) for h in "AB"}
            cuts = {h: cut_between(*flat[h]) for h in "AB"}
            out["cut"][u][c] = {f"{a}_to_{b}": {"cut": cuts[a], **read_cut(*flat[b], cuts[a])} for a, b in ("AB", "BA")}
    for a, b in ("AB", "BA"):  # the same reading, condition by condition
        cut = out["cut"]["all"]["unique_model"][f"{a}_to_{b}"]["cut"]
        for k, name in enumerate(CONDITIONS):
            out["conditions"][name][b]["flagged"] = read_cut(np.abs(gaps[b]["unique_model"][k]).ravel(), error[b][k].ravel(), cut)
    out["points"] = {h: {name: {"gap": np.round(np.abs(gaps[h]["unique_model"][k]), 5).tolist(), "error": np.round(error[h][k], 5).tolist()}
                         for k, name in enumerate(CONDITIONS)} for h in "AB"}
    return out


def agreement_in_bits(result, replicates) -> dict:
    """Question 1 in one half."""
    def lines(m):
        both = m["shared"]
        return {"unique_neural": (m["neural_bits"], m["neural_true"]), "unique_model": (m["prior_bits"], m["prior_true"]),
                "total": (m["neural_bits"] + m["prior_bits"] + both, m["neural_true"] + m["prior_true"] + both),
                "unique_model_fraction": tuple(summed_share(m[f"prior_{k}"], m[f"neural_{k}"]) for k in ("bits", "true"))}
    m = averaged(result["values"])
    own, rng, people = lines(m), np.random.default_rng(SEED), result["values"].shape[1]
    draws = {k: [] for k in own}
    for _ in range(replicates):
        for k, (read, measured) in lines(averaged(result["values"], resample(people, rng))).items():
            d = read - measured
            draws[k].append((d.mean(), np.abs(d).max(), np.abs(d).mean()))
    out = {}
    for k, (read, measured) in own.items():
        found, x = agreement(read, measured), np.array(draws[k]).T
        out[k] = {**found, **{f"{name}_interval": interval(found[name], v) for name, v in zip(("bias", "largest", "mean_absolute"), x)},
                  "points": {"without_target": np.round(read, 4).tolist(), "with_target": np.round(measured, 4).tolist()}}
    out["shared"] = {"range": [float(m["shared"].min()), float(m["shared"].max())], "spellers_below_zero": int((m["shared"] < 0).sum())}
    return out


def equal_accuracy(m, names) -> dict:
    """Question 3 in one half: ``m`` holds one value per speller, ``names`` its decoder, amount of EEG and language model."""
    share, read = summed_share(m["prior_true"], m["neural_true"]), summed_share(m["prior_bits"], m["neural_bits"])
    label = lambda i: dict(zip(("decoder", "amount", "model"), (str(x) for x in names[i])), accuracy=float(m["correct"][i]),  # noqa: E731
                           neural_accuracy=float(m["neural_correct"][i]), fraction=float(share[i]), fraction_without_target=float(read[i]),
                           overturned=float(m["overturned"][i]), fused_entropy=float(m["fused_entropy"][i]))

    def bands_of(s, rows):
        bands = [b for b in accuracy_bands(m["correct"][rows], s[rows], m["overturned"][rows]) if b["spellers"] >= FEWEST]
        widest, ranks = max(bands, key=lambda b: b["range"]), np.array([b["rank_with_loss"] for b in bands])
        return {"bands": len(bands), "widest_range": widest["range"], "median_range": float(np.median([b["range"] for b in bands])),
                "bands_wider_than_20_points": float(np.mean([b["range"] >= 0.2 for b in bands])),
                "median_rank_with_loss": float(np.median(ranks)), "lowest_rank_with_loss": float(ranks.min()), "share_of_bands_with_positive_rank": float((ranks > 0).mean()),
                "widest": {**{k: widest[k] for k in ("spellers", "accuracy")}, "lowest": label(rows[widest["lowest"]]), "highest": label(rows[widest["highest"]])}}

    everyone, neural = np.arange(len(share)), np.array([i for i, x in enumerate(names) if not str(x[2]).startswith("ngram")])
    out = {"accuracy_and_loss_rank": rank_correlation(m["correct"], m["overturned"])}
    for name, s in (("with_target", share), ("without_target", read)):
        out[name] = {**bands_of(s, everyone), NEURAL_ONLY: bands_of(s, neural)}
    out["points"] = {k: np.round(v, 5).tolist() for k, v in dict(accuracy=m["correct"], fraction=share, fraction_without_target=read, overturned=m["overturned"]).items()}
    return out


def example_spellers(replicates) -> dict:
    """Question 4: SWLDA, all participants, temperatures from the other participants' folds."""
    table = selections("swlda8")
    groups, targets = table[CLUSTER].to_numpy(), target_indices(table)
    priors, index = stored_priors({m for _, m in EXAMPLES.values()})
    context, swapped = table["context_prefix"].map(index).to_numpy(int), swapped_contexts(index, EXCHANGES, len(table)).T
    can = (swapped >= 0).all(0)  # the first letter of a phrase has no context that could be exchanged
    posteriors, out = dict(zip(AMOUNTS, neural_posteriors("swlda8"))), {}
    for name, (amount, model) in EXAMPLES.items():
        q = scaled(posteriors[amount], held_out_temperature(posteriors[amount], targets, groups))
        t = held_out_temperature(priors[model][context], targets, groups)
        own = lines_of(q, scaled(priors[model][context], t), targets)
        others = np.mean([lines_of(q[can], scaled(priors[model][c[can]], t[can]), targets[can]) for c in swapped], 0)
        out[name] = {"amount": amount, "model": model}
        for which, letters, keep in (("recorded_context", own, np.ones(len(table), bool)), ("same_letters", own[:, can], can), ("another_trials_context", others, can)):
            people, mean = person_means(groups[keep])
            by_person = product(letters, mean.T)  # [column, participant]
            draws = np.random.default_rng(SEED).integers(0, len(people), (replicates, len(people)))
            row = {c: interval(v.mean(), v[draws].mean(1)) for c, v in zip(COLUMNS, by_person)}
            lines = dict(zip(COLUMNS, by_person))
            total, true = lines["unique_neural"] + lines["unique_model"] + lines["shared"], lines["neural_true"] + lines["model_true"] + lines["shared"]
            share = lambda i, a="unique_model", b="unique_neural": summed_share(lines[a][i].mean(-1), lines[b][i].mean(-1))  # noqa: E731
            everyone = np.arange(len(people))
            out[name][which] = {
                "participants": len(people), "letters": int(keep.sum()), **row, "total": interval(total.mean(), total[draws].mean(1)), "total_true": interval(true.mean(), true[draws].mean(1)),
                "unique_model_fraction": interval(share(everyone), share(draws)), "fraction_true": interval(share(everyone, "model_true", "neural_true"), share(draws, "model_true", "neural_true")),
                "single_participants": {k: {a: v for a, v in agreement(lines[k], lines[f"{k.split('_')[1]}_true"]).items() if a in ("bias", "sd", "limits", "largest", "rank")}
                                        for k in ("unique_neural", "unique_model")}}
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
    with ProcessPoolExecutor(2) as pool:
        checks = pool.map(read_conditions, "AB")
        priors, index = stored_priors()
        posteriors = {(d, a): rows for d in DECODERS for a, rows in zip(AMOUNTS, neural_posteriors(d))}
        read = {h: read_half(posteriors, priors, index, table, h, member) for h in "AB"}
        conditions = dict(zip("AB", checks))
    print(f"read {len(posteriors) * len(priors)} spellers, {time.time() - started:.0f} s", flush=True)
    digest = {
        "description": __doc__, "spellers": len(posteriors) * len(priors), "conditions": CONDITIONS,
        "halves": {h: {"participants": len(r["people"]), "letters": r["letters"]} for h, r in read.items()},
        "agreement": {h: agreement_in_bits(r, args.replicates) for h, r in read.items()},
        "self_check": self_check(conditions, args.replicates),
        "equal_accuracy": {h: equal_accuracy(averaged(r["values"]), r["names"]) for h, r in read.items()},
        "examples": example_spellers(args.replicates),
        "replicates": args.replicates, "seed": SEED, "pinned_environment": pinned, **code_provenance(), "environment": environment()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(_json_safe(digest), indent=1, sort_keys=True) + "\n")
    if args.output == PROJECT / "output" / NAME:
        shutil.copyfile(args.output, PROJECT / "results" / "digests" / NAME)
    print(f"wrote {args.output} in {time.time() - started:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
