"""The forecast and the readings beside it, each with the EEG calibration of the other.

In ``audit_typed.py`` the forecast reads the EEG with the finer calibration of ``authorship.eeg_confidence``. The speller has one
temperature per decoder and amount of EEG, and so have all measures that the other readings learn from. Here the letters of
``audit_typed.py`` are typed once more, by the same spellers with the same halves, temperatures and weights, and read the other way round:

  the six measures of ``authorship.changed_letters`` at full weight with the finer EEG calibration, for every speller and participant;
  ``regression_forms.py`` learns every form of reading from them as well;
  a weight of the language model from a forecast that reads the EEG with the speller's own temperature, by the rule ``audit`` of
  ``audit_weight.py`` (the first weight, going up, at which the letters expected to be lost reach the accepted share): ``speller_eeg`` beside
  ``finer``, which must be the rule stored by ``audit_weight.py``, and their difference ``minus_finer``.

The two further ALS cohorts have one EEG calibration only and are left out. The letters typed here must be those of
``audit_typed.py``, whose output/intermediate/audit_typed_<group>_<half>.npz are read; what is read here is kept in
output/intermediate/same_eeg_<group>_<half>.npz. Intervals resample the participants who type, the same draws as in ``audit_weight.py``.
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

PROJECT = Path(__file__).resolve().parents[1]
for entry in (PROJECT, PROJECT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from audit_typed import EVERY, FULL, GROUPS, MODELS, SETTING, audited, finer_eeg, language_of, participants_drawn  # noqa: E402
from audit_weight import AIMS, NAME as WEIGHT, PERCENT, chosen, read_rules  # noqa: E402
from authorship.audit import Listener  # noqa: E402
from authorship.calibration import fit_temperature  # noqa: E402
from authorship.changed_letters import SIX  # noqa: E402
from authorship.free_text import type_messages  # noqa: E402
from authorship.information_share import FLOOR  # noqa: E402
from authorship.message_cells import exchange, stored_cells  # noqa: E402
from authorship.provenance import code_provenance, environment, require_pinned_environment  # noqa: E402
from authorship.speller_systems import AMOUNTS, halves, interval, neural_posteriors, scaled, selections, target_indices  # noqa: E402
from phantom_audit import _json_safe  # noqa: E402
from run_stats import CLUSTER, INTERMEDIATE, N_BOOTSTRAP, SEED  # noqa: E402
from share_level import OTHER_TEXTS, WEIGHTS, letter_sets  # noqa: E402

NAME = "same_eeg_digest.json"
# (groups of spellers, text whose unlabelled letters set the weight, text whose letters are counted)
SETTINGS = {"first_cohort": (("ngram",), "everyday", "everyday"), "unseen_models": (("low", *MODELS), "everyday", "everyday"),
            **{f"{k}|own_letters": (("ngram",), k, k) for k in OTHER_TEXTS}, **{f"{k}|weight_kept": (("ngram",), "everyday", k) for k in OTHER_TEXTS}}
SETS = {k: (SETTING, 1) if k == "everyday" else (1, 2) for k in EVERY}  # letters that set the weight, letters that count
VERSIONS = ("speller_eeg", "finer")


def under(q, log_prior) -> dict:
    """What the EEG posterior ``q`` says about a letter whose prior has the base-2 logarithms ``log_prior``, up to a constant."""
    p = np.exp2(log_prior - log_prior.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    fused = q * p
    met = fused.sum(-1, keepdims=True)
    fused /= met
    bits = lambda x: -(x * np.log2(np.maximum(x, FLOOR))).sum(-1)  # noqa: E731
    return {"neural_top": q.max(-1), "neural_entropy": bits(q), "fused_entropy": bits(fused), "shared_bits": np.log2(q.shape[-1] * met[..., 0])}


def measures(neural, other, cells, language, temperatures, weight) -> np.ndarray:
    """The measures ``SIX`` per letter, [speller, participant, measure], of all messages that spellers with the EEG posteriors ``neural`` type
    at one ``weight``, read with the EEG posteriors ``other``."""
    code, out = cells.person_code, []
    neural, other, people = np.asarray(neural, float), np.asarray(other, float), code.max() + 1
    for name, t in temperatures.items():
        heard, sums = Listener(language.contexts(name)), np.zeros((len(neural), people, len(SIX)))

        def hear(rows, values, emitted, heard=heard, sums=sums, t=t):
            of = {**{k: values[k] for k in ("changed", "prior_entropy")}, **under(other[:, None, rows], heard.rows * weight / t)}
            whose = np.zeros((len(rows), people))
            whose[np.arange(len(rows)), code[rows]] = 1
            sums[:] += np.einsum("snm,np->spm", np.stack([np.broadcast_to(of[k], emitted.shape)[:, 0] for k in SIX], -1), whose, optimize=True)
        type_messages(neural, cells.targets, cells.messages, code, np.ones((1, len(code)), bool), heard, np.array([weight / t]), per_letter=hear)
        out.append(sums / np.bincount(code, minlength=people)[:, None])
    return np.concatenate(out)


def one_half(job) -> dict:
    """One decoder and the language models of one group, calibrated in half ``h``, as in ``audit_typed.typed_half``: {(use, text): what is
    read}. Runs in a process of its own."""
    group, decoder, h = job
    weights, passes = GROUPS[group][2:4]
    kinds, table, language = tuple(EVERY) if group == "ngram" else ("everyday",), selections("swlda8"), language_of(group)
    member, people, targets = halves(table), table[CLUSTER].to_numpy(), target_indices(table)
    cells, rng = {k: stored_cells(k, passes, table) for k in kinds}, np.random.default_rng(SEED)
    setting = {k: letter_sets(c, rng)[SETTING] for k, c in cells.items()}  # everyday text first: the random division of the main analysis
    own, raw, out = member == h, neural_posteriors(decoder), {}
    temperatures = {n: language.temperature(n, table, np.flatnonzero(own)) for n in language.models}
    q = np.stack([scaled(rows, fit_temperature(rows[own], targets[own])) for rows in raw])
    fine = np.stack([finer_eeg(rows, a, own, targets)[0] for rows, a in zip(raw, AMOUNTS)])
    for use, kind in (*(("learn", k) for k in kinds if group == "ngram"), *(("apply", k) for k in kinds)):
        names = set(people[own if use == "learn" else ~own])
        c, keep = cells[kind].of(names), np.isin(cells[kind].people, list(names))
        neural, finer = (exchange(x[:, c.rows], c.row_targets, c.targets) for x in (q, fine))
        out[use, kind] = {"measures": measures(neural, finer, c, language, temperatures, weights[FULL[group]])}
        if use == "apply":
            found = audited(neural, c, setting[kind][keep][None], language, temperatures, weights, read_sets=(0,), draws=participants_drawn("apply", h, len(names)), draw_set=0, full=FULL[group])
            out[use, kind].update(rates=found["rates"][:, :, 0], follows=found["follows"][:, :, 0, 0], follows_draws=found["follows_draws"])
    return out


def read_at(parts) -> tuple:
    """(loss, gain) [speller, accepted losses] at the first weight, going up, at which the letters expected to be lost reach the accepted share. ``parts``
    lists (rates, forecast [speller, weight, 2], how much every participant counts, typed weights, (set of letters that sets the weight, set
    that counts), further arguments of ``audit_weight.read_rules``)."""
    found = []
    for rates, told, people, weights, sets, more in parts:
        c = read_rules(rates, {"audit": told}, people, weights, sets, **more)
        j = chosen(c, "audit", {}, AIMS)
        found.append([np.take_along_axis(c[k], j, 1) for k in ("harm", "gain")])
    return tuple(np.concatenate(x) for x in zip(*found))


@lru_cache(maxsize=1)
def letters() -> dict:
    """{(group, half): {text: rates, and {version: (forecast of everybody, forecasts of the draws)}}}."""
    out = {}
    for g in GROUPS:
        for h in "AB":
            name = f"{g.replace('/', '_')}_{h}.npz"
            with np.load(INTERMEDIATE / f"audit_typed_{name}") as main, np.load(INTERMEDIATE / f"same_eeg_{name}") as here:
                for kind in EVERY if g == "ngram" else ("everyday",):
                    i = list(main[f"apply|{kind}|read_sets"]).index(SETS[kind][0])
                    out.setdefault((g, h), {})[kind] = {
                        "rates": main[f"apply|{kind}|rates"], "finer": (main[f"apply|{kind}|follows"][:, :, i, 0], main[f"apply|{kind}|follows_draws"]),
                        "speller_eeg": (here[f"apply|{kind}|follows"], here[f"apply|{kind}|follows_draws"])}
    return out


@lru_cache(maxsize=2)
def draws_of(h: str) -> np.ndarray:
    return participants_drawn("apply", h, letters()["ngram", h]["everyday"]["rates"].shape[3])


def outcomes(r=None) -> dict:
    """{setting: {version: {"loss", "gain": means over the spellers at the accepted losses}}} with everybody once, or for draw ``r``."""
    data, out = letters(), {}
    drawn = {h: None if r is None else draws_of(h)[r] for h in "AB"}
    for name, (groups, read, counted) in SETTINGS.items():
        out[name] = {}
        for version in VERSIONS:
            parts = []
            for g in groups:
                for h in "AB":
                    of, people = data[g, h][read], drawn[h]
                    told = of[version][0] if r is None else of[version][1][:, :, r]
                    more = {} if counted == read else {"also": data[g, h][counted]["rates"], "others": people}
                    parts.append((of["rates"], told, people, GROUPS[g][2], SETS[read], more))
            lost, won = read_at(parts)
            out[name][version] = {"loss": lost.mean(0).tolist(), "gain": won.mean(0).tolist()}
    return out


def range_of_draws(job) -> list:
    return [outcomes(r) for r in range(*job)]


def with_intervals(point, draws) -> dict:
    """Loss and gain with both EEG calibrations and their difference, with intervals."""
    out = {}
    for s, of in point.items():
        out[s] = {v: {} for v in (*VERSIONS, "minus_finer")}
        for what in ("gain", "loss"):
            x = {v: (np.array(of[v][what]), np.array([d[s][v][what] for d in draws])) for v in VERSIONS}
            x["minus_finer"] = tuple(a - b for a, b in zip(x["speller_eeg"], x["finer"]))
            for v, (value, again) in x.items():
                out[s][v][what] = {label: interval(value[i], again[:, i]) for i, label in enumerate(PERCENT)}
    return out


def check(point, stored) -> None:
    """With the finer calibration the rule must be the one of ``audit_weight.py``."""
    for s, of in point.items():
        for what in ("gain", "loss"):
            there = [stored[s]["audit"][what][label]["estimate"] for label in PERCENT]
            if not np.allclose(of["finer"][what], there, atol=1e-6, rtol=0):
                raise ValueError(f"{s}, {what}: {of['finer'][what]} is not {there}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--replicates", type=int, default=N_BOOTSTRAP)
    parser.add_argument("--output", type=Path, default=PROJECT / "output" / NAME)
    parser.add_argument("--allow-unpinned", action="store_true")
    args = parser.parse_args(argv)
    started, pinned = time.time(), require_pinned_environment(allow=args.allow_unpinned)
    jobs, ready = [(g, d, h) for g, of in GROUPS.items() for h in "AB" for d in of[1]], {}
    with ProcessPoolExecutor(2) as pool:
        for job, found in zip(jobs, pool.map(one_half, jobs)):
            ready[job] = found
            print(f"  {' '.join(job)} typed, {time.time() - started:.0f} s", flush=True)
    for g, (_, decoders, *_) in GROUPS.items():
        for h in "AB":
            name, kept = f"{g.replace('/', '_')}_{h}.npz", {}
            with np.load(INTERMEDIATE / f"audit_typed_{name}") as main_:
                for use, kind in ready[g, decoders[0], h]:
                    of = {k: np.concatenate([ready[g, d, h][use, kind][k] for d in decoders]) for k in ready[g, decoders[0], h][use, kind]}
                    if use == "apply" and not np.allclose(of.pop("rates"), main_[f"apply|{kind}|rates"][:, :, SETS[kind][0]], atol=1e-12, equal_nan=True):
                        raise ValueError(f"{g}, half {h}, {kind}: these are not the letters of audit_typed.py")
                    kept.update({f"{use}|{kind}|{k}": v for k, v in of.items()})
            np.savez(INTERMEDIATE / f"same_eeg_{name}", **kept)
    del ready
    print(f"everything typed, {time.time() - started:.0f} s", flush=True)

    point = outcomes()
    check(point, json.loads((PROJECT / "results" / "digests" / WEIGHT).read_text())["settings"])
    step = -(-args.replicates // 8)
    with ProcessPoolExecutor(2) as pool:
        draws = [d for part in pool.map(range_of_draws, [(s, min(s + step, args.replicates)) for s in range(0, args.replicates, step)]) for d in part]
    digest = {"description": __doc__, "settings": with_intervals(point, draws), "aims": AIMS, "weights": WEIGHTS.tolist(), "replicates": args.replicates, "seed": SEED,
              "pinned_environment": pinned, **code_provenance(), "environment": environment()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(_json_safe(digest), indent=1, sort_keys=True) + "\n")
    if args.output == PROJECT / "output" / NAME:
        shutil.copyfile(args.output, PROJECT / "results" / "digests" / NAME)
    print(f"wrote {args.output} in {time.time() - started:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
