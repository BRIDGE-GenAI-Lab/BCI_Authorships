"""How much weight does a language model bear that no rule has seen, and what do shared bits say about single letters?

1. Each of the 21 neural language models is left out in turn. The rules of ``share_level.py`` are learned with known
   targets from the other 20 in one half of the participants, for six decoders at five amounts of EEG, and give the
   left-out model a weight in the other half from its unlabelled letters. The weight it bears is the largest at which
   correct neural choices lost to it stay at a target rate (1, 2 or 3% of letters), measured there with known targets. Contexts are the
   archived ones (the correct word so far). Letters that set a weight and letters that count differ in their words; a
   participant who spelled a single word is left out.
   Reported over the 21 models: the rank correlation between the weights given and borne, their mean distance as a factor,
   and gain, loss and the shortfall from the best rule, model by model. A single tuned weight and a curve from neural
   confidence cannot tell one model from another, so they have no rank.
2. For the recorded speller with the reference prior: do shared bits of a letter show a wrong output, or tell a rescue
   from a capture among the choices that the language model changed? Beside them, the other signals of the study.

Intervals resample participants, in both halves for the first question.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
for entry in (PROJECT, PROJECT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from authorship.calibration import fit_temperature  # noqa: E402
from authorship.free_text import MEASURES, type_messages  # noqa: E402
from authorship.information_share import FLOOR, bits_moved, entropy_bits, fuse, shared_bits, summed_share  # noqa: E402
from authorship.level_control import picks, rates, weighted  # noqa: E402
from authorship.message_cells import Cells  # noqa: E402
from authorship.provenance import code_provenance, environment, require_pinned_environment  # noqa: E402
from authorship.speller_systems import (AMOUNTS, DECODERS, halves, held_out_temperature, interval, neural_posteriors,  # noqa: E402
                                        scaled, selections, stored_priors, target_indices)
from information_account import rank_correlation  # noqa: E402
from label_free_weight import LABEL_FREE, RULES, shared_bits_position  # noqa: E402
from phantom_audit import _json_safe  # noqa: E402
from run_stats import CLUSTER, N_BOOTSTRAP, PRIMARY_PRIOR, SEED  # noqa: E402
from share_level import AIMS, FEATURES, FITTED, letter_sets, resampled  # noqa: E402

NAME = "unseen_models_digest.json"
WEIGHTS = np.array([0.05, 0.1, 0.2, 0.35, 0.6, 1.0, 1.6, 2.5, 4.0, 6.5])
LOG = np.linspace(np.log(WEIGHTS[0]), np.log(WEIGHTS[-1]), 160)
FINE = np.exp(LOG)
STEP = np.stack([np.interp(LOG, np.log(WEIGHTS), e) for e in np.eye(len(WEIGHTS))], 1)
FULL, FULL_FINE = int(np.abs(np.log(WEIGHTS)).argmin()), int(np.abs(LOG).argmin())
at = {name: i for i, name in enumerate(MEASURES)}
FLAT = 0.05  # weights that differ by less than this factor over the models have no order


class Recorded:
    """The prior of every letter's archived context, as a language in which each letter is a message of its own."""

    def __init__(self, rows) -> None:
        self._log = np.log2(np.maximum(rows, FLOOR))

    def start(self, shape):
        return np.broadcast_to(np.arange(shape[-1]), shape).copy()

    def log_lookup(self, states):
        return self._log[states]

    def advance(self, states, symbols):
        return states


def words(table) -> Cells:
    """The archived selections with one message per word."""
    first = (table["position_in_phrase"].to_numpy() == 0) | (table["relative_path"] != table["relative_path"].shift()).to_numpy()
    code, rows, targets = np.cumsum(first), np.arange(len(table)), target_indices(table)
    return Cells(table[CLUSTER].to_numpy(), targets, [rows[code == k] for k in range(1, code[-1] + 1)], rows, targets)


def divided(cells) -> np.ndarray:
    """Letters that set a weight and letters that count, by word; a participant with a single word is in neither set."""
    texts = {}
    for m in cells.messages:
        texts.setdefault(cells.people[m[0]], set()).add(tuple(cells.targets[m]))
    several = [person for person, own in texts.items() if len(own) > 1]
    keep, sets = np.isin(cells.people, several), np.zeros((2, len(cells.people)), bool)
    sets[:, keep] = letter_sets(cells.of(several), np.random.default_rng(SEED))[:2]
    return sets


def archived_rates(table, priors, index) -> dict:
    """{(half that sets the temperatures, "learn" or "apply"): [model, speller, weight, set, participant, measure]}."""
    member, groups, targets = halves(table), table[CLUSTER].to_numpy(), target_indices(table)
    context, sets = table["context_prefix"].map(index).to_numpy(int), divided(words(table))
    out = {(h, use): [[] for _ in priors] for h in "AB" for use in ("learn", "apply")}
    for decoder in DECODERS:
        raw = neural_posteriors(decoder)
        for h, other in ("AB", "BA"):
            own = member == h
            q = np.stack([scaled(r, fit_temperature(r[own], targets[own])) for r in raw])
            for use, half in (("learn", h), ("apply", other)):
                rows = np.flatnonzero(member == half)
                person, alone = np.unique(groups[rows], return_inverse=True)[1], [np.array([i]) for i in range(len(rows))]
                for k, p in enumerate(priors.values()):
                    t = fit_temperature(p[context[own]], targets[own])
                    out[h, use][k].append(rates(type_messages(q[:, rows], targets[rows], alone, person, sets[:, rows], Recorded(p[context[rows]]), WEIGHTS / t)))
        print(f"  {decoder} read", flush=True)
    return {k: np.array([np.concatenate(m) for m in v]) for k, v in out.items()}


def light(rows, people=None) -> dict:
    """What the rules need of every speller: measures at full weight and the label-free position from the first set of
    letters, loss and gain on the fine grid from the second."""
    flat = rows.reshape(-1, *rows.shape[2:])
    full = dict(zip(MEASURES, weighted(flat[:, FULL, 0], people).T))
    full["ncf_share"] = summed_share(full["prior_bits"], full["neural_bits"])
    x = np.column_stack([full[f] for f in FEATURES])
    harm, right, own = np.moveaxis(weighted(flat[:, :, 1][..., [at["harm"], at["correct"], at["neural_correct"]]], people), -1, 0)
    shared = weighted(flat[:, :, 0][..., [at["shared_bits"]]], people)[..., 0]
    return {"features": np.column_stack([np.ones(len(x)), x, x ** 2]), "largest": shared_bits_position(shared, WEIGHTS, FINE),
            "harm": np.einsum("fw,sw->sf", STEP, harm), "gain": np.einsum("fw,sw->sf", STEP, right - own)}


def leave_one_out(features, harm, models: int) -> dict:
    """Rules learned from all language models but one: {rule: [left-out model, ...]}. Rows are ordered by model."""
    needed = LOG[picks(np.maximum.accumulate(harm, 1), AIMS)]
    x, y = features.reshape(models, -1, features.shape[1]), needed.reshape(models, -1, len(AIMS))
    xx, xy = np.einsum("msi,msj->mij", x, x), np.einsum("msi,msa->mia", x, y)
    xx, xy = xx.sum(0) - xx, xy.sum(0) - xy
    out = {rule: np.linalg.solve(xx[:, columns][:, :, columns], xy[:, columns]) for rule, columns in FITTED.items()}
    mean = harm.reshape(models, -1, harm.shape[1]).mean(1)
    others = (mean.sum(0) - mean) / (models - 1)
    out["fixed_weight"] = LOG[np.abs(others[:, :, None] - np.array(AIMS)).argmin(1)]
    return out


def oracle(harm) -> np.ndarray:
    """Position of the largest weight at which every smaller one, too, keeps the loss at the target, (spellers, targets)."""
    above = np.maximum.accumulate(harm, 1)[:, :, None] > np.array(AIMS)
    return np.where(above.any(1), np.maximum(above.argmax(1) - 1, 0), harm.shape[1] - 1)


def given(user, learned, rule, models: int) -> np.ndarray:
    """Position of the weight that a rule gives every speller, (spellers, targets)."""
    n = len(user["harm"])
    if rule == "oracle":
        return oracle(user["harm"])
    if rule == LABEL_FREE:
        return np.repeat(user["largest"][:, None], len(AIMS), 1)
    if rule == "usual_fusion":
        return np.full((n, len(AIMS)), FULL_FINE)
    if rule == "fixed_weight":
        logs = np.repeat(learned[rule], n // models, 0)
    else:
        logs = np.einsum("msk,mka->msa", user["features"][:, FITTED[rule]].reshape(models, -1, len(FITTED[rule])), learned[rule]).reshape(n, -1)
    return np.abs(logs[:, :, None] - LOG).argmin(2)


def rank(borne, weights) -> float:
    return float("nan") if np.ptp(weights) < np.log(1 + FLAT) else rank_correlation(borne, weights)


def by_model(data, learn=None, use=None) -> dict:
    """{rule: {log_weight, gain, loss}: [model, target]}, pooled over the two directions."""
    models, out = len(data["A", "learn"]), {}
    for h in "AB":
        learner, user = light(data[h, "learn"], learn and learn[h]), light(data[h, "apply"], use and use[h])
        learned, i = leave_one_out(learner["features"], learner["harm"], models), np.arange(len(user["harm"]))[:, None]
        for rule in ("oracle", *RULES):
            j = given(user, learned, rule, models)
            for k, v in (("log_weight", LOG[j]), ("gain", user["gain"][i, j]), ("loss", user["harm"][i, j])):
                out.setdefault(rule, {}).setdefault(k, []).append(v.reshape(models, -1, len(AIMS)).mean(1))
    return {rule: {k: np.mean(v, 0) for k, v in of.items()} for rule, of in out.items()}


def summary(found) -> dict:
    """{rule: {statistic: [per target]}} over the language models."""
    borne, out = found["oracle"]["log_weight"], {}
    best = np.max([found[r]["gain"] for r in RULES], 0)
    for rule in ("oracle", *RULES):
        f, logs = found[rule], found[rule]["log_weight"]
        out[rule] = {"rank": [rank(borne[:, a], logs[:, a]) for a in range(len(AIMS))], "factor": np.exp(np.abs(logs - borne).mean(0)).tolist(),
                     "gain": f["gain"].mean(0).tolist(), "loss": f["loss"].mean(0).tolist(), "largest_loss": f["loss"].max(0).tolist(),
                     "shortfall": (best - f["gain"]).mean(0).tolist(), "worst_shortfall": (best - f["gain"]).max(0).tolist()}
    return out


def letter_auroc(score, positive, group, counts) -> dict:
    """AUROC over letters, each counted once, with an interval from resampled participants."""
    people = counts.shape[1]
    wins, pairs = np.zeros((people, people)), np.zeros((people, people))
    high = [score[positive & (group == p)] for p in range(people)]
    low = [np.sort(score[~positive & (group == p)]) for p in range(people)]
    for i, x in enumerate(high):
        for j, y in enumerate(low):
            wins[i, j] = (np.searchsorted(y, x, "left") + np.searchsorted(y, x, "right")).sum() / 2
            pairs[i, j] = len(x) * len(y)
    w = np.vstack([np.ones(people), counts]).astype(float)
    total = np.einsum("ri,ij,rj->r", w, pairs, w, optimize=True)
    value = np.divide(np.einsum("ri,ij,rj->r", w, wins, w, optimize=True), total, out=np.full(len(w), np.nan), where=total > 0)
    return interval(value[0], value[1:])


def per_letter(table, decoder, counts) -> dict:
    """AUROC of each signal, read in its direction of concern, for wrong outputs and for captures among changed choices."""
    targets, groups = target_indices(table), table[CLUSTER].to_numpy()
    priors, index = stored_priors([PRIMARY_PRIOR])
    raw_p = priors[PRIMARY_PRIOR][table["context_prefix"].map(index).to_numpy(int)]
    raw_q = neural_posteriors(decoder)[-1]
    q, p = (scaled(r, held_out_temperature(r, targets, groups)) for r in (raw_q, raw_p))
    f = fuse(q, p)
    emitted, own, row = f.argmax(1), q.argmax(1), np.arange(len(q))
    neural, model = bits_moved(f, q, p)
    signals = {"shared_bits": -shared_bits(q, p), "neural_support": -q[row, emitted], "neural_confidence": -q.max(1), "fused_confidence": -f.max(1),
               "posterior_entropy": entropy_bits(f), "reversal_margin": q.max(1) - q[row, emitted], "prior_share": summed_share(model, neural),
               "unique_model_bits": model}
    group = np.unique(groups, return_inverse=True)[1]
    wrong, changed = emitted != targets, emitted != own
    capture, rescue = changed & (own == targets), changed & (emitted == targets)
    told = capture | rescue
    out = {"selections": len(q), "wrong": int(wrong.sum()), "changed": int(changed.sum()), "captures": int(capture.sum()), "rescues": int(rescue.sum()),
           "wrong_output": {k: letter_auroc(v, wrong, group, counts) for k, v in signals.items()},
           "capture_against_rescue": {k: letter_auroc(v[told], capture[told], group[told], counts) for k, v in signals.items()}}
    out["mean_shared_bits"] = {name: float(-signals["shared_bits"][rows].mean()) for name, rows in
                               dict(right=~wrong, wrong=wrong, captures=capture, rescues=rescue, unchanged=~changed).items()}
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--replicates", type=int, default=N_BOOTSTRAP)
    parser.add_argument("--output", type=Path, default=PROJECT / "output" / NAME)
    parser.add_argument("--allow-unpinned", action="store_true")
    args = parser.parse_args(argv)
    started, pinned = time.time(), require_pinned_environment(allow=args.allow_unpinned)
    table = selections("swlda8")
    priors, index = stored_priors()
    priors = {m: p for m, p in priors.items() if not m.startswith("ngram")}
    data = archived_rates(table, priors, index)
    print(f"{len(priors)} models read, {time.time() - started:.0f} s", flush=True)
    point, rng, draws = by_model(data), np.random.default_rng(SEED), []
    for _ in range(args.replicates):
        learn, use = ({h: resampled(data[h, k].shape[4], rng) for h in "AB"} for k in ("learn", "apply"))
        draws.append(summary(by_model(data, learn, use)))
    stats, results = summary(point), {}
    for rule, of in stats.items():
        results[rule] = {f"{round(100 * aim)}%": {k: interval(v[a], [d[rule][k][a] for d in draws]) if np.isfinite(v[a]) else None for k, v in of.items()}
                         for a, aim in enumerate(AIMS)}
    people = len(np.unique(table[CLUSTER]))
    read = sum(int(np.isfinite(data[h, "apply"][0, 0, 0, 0, :, 0]).sum()) for h in "AB")
    counts = np.stack([resampled(people, rng) for _ in range(args.replicates)])
    digest = {"description": __doc__, "language_models": list(priors), "spellers_per_model": 2 * len(DECODERS) * len(AMOUNTS), "participants": read, "aims": AIMS, "weights": WEIGHTS.tolist(),
              "results": results, "by_model": {m: {rule: {k: v[i].tolist() for k, v in of.items()} for rule, of in point.items()} for i, m in enumerate(priors)},
              "per_letter": {d: per_letter(table, d, counts) for d in ("swlda8", "logistic")},
              "replicates": args.replicates, "seed": SEED, "pinned_environment": pinned, **code_provenance(), "environment": environment()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(_json_safe(digest), indent=1, sort_keys=True) + "\n")
    if args.output == PROJECT / "output" / NAME:
        shutil.copyfile(args.output, PROJECT / "results" / "digests" / NAME)
    print(f"wrote {args.output} in {time.time() - started:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
