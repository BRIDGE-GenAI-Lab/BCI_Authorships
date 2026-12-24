"""How often each stopping rule emits a character when the EEG carries no attention signal (Table S64, Note S1.38).

SWLDA, static-collection selections, calibrated paths and priors of the dynamic-stopping analysis. Each selection is
replayed twice under the same rule and prior: with its recorded evidence (attention) and with evidence built from
responses to flashes that did not light the target (authorship.no_attention). No rule emits at the flash cap, so an
output means that the rule's condition was met. Rules are compared at equal mean flashes with attention, the speed of
language-prior stopping at threshold 0.8, and at an equal share of correct outputs with attention.

Contexts: the copy-spelling prefix of each selection, or, for conversational text, prefixes of the crowd-written
messages assigned to the participant, whose next character takes the selection's evidence by exchanging the two symbols.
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

PROJECT = Path(__file__).resolve().parents[1]
for entry in (PROJECT, PROJECT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import dynamic_stopping as ds  # noqa: E402
from authorship.calibration import apply_temperature  # noqa: E402
from authorship.evidence_matching import group_curves, value_at_accuracy as read_at  # noqa: E402
from authorship.flashes import posterior_path, unpack_membership  # noqa: E402
from authorship.grid import symbol_index  # noqa: E402
from authorship.no_attention import MODES, no_attention_scores  # noqa: E402
from authorship.provenance import code_provenance, environment, require_pinned_environment, sha256_file  # noqa: E402
from authorship.sequential import calibrate_paths  # noqa: E402
from authorship.strict_calibration import fold_of  # noqa: E402
from phantom_audit import _json_safe  # noqa: E402
from run_stats import CLUSTER, N_BOOTSTRAP, PRIMARY_PRIOR, SEED  # noqa: E402

NAME = "no_attention_digest.json"
NGRAM = "ngram5_kn"
SPACE = 26  # position of the space on the 36-symbol grid
TAUS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.925, 0.95, 0.975, 0.99)
REFERENCE_TAU = 0.8
PARAMETER = {"P2": "tau_n", "P4": "kappa", "P6": "delta"}
RULES = ("P0", "P1", "P2", "P3", "P4", "P6")
CONTRASTS = (("P3", "P1"), ("P0", "P1"), ("P2", "P1"), ("P4", "P1"), ("P6", "P1"), ("P4", "P3"), ("P4", "P2"))
# Evidence sets per construction; for "attended" each one draws a new conversational position per selection.
DRAWS = {"attended": 5, "nontarget": 5, "late": 3, "rotated": 3}
FRONTIER = PROJECT / "output" / "conversational_frontiers"
PREFIX_CACHE = {NGRAM: FRONTIER / NGRAM / f"prefix_cache__{NGRAM}.parquet",
                PRIMARY_PRIOR: FRONTIER / "reference_wb" / "prefix_cache__Qwen_Qwen2.5-32B.parquet"}
MESSAGES = FRONTIER / NGRAM / "frontier" / "P0__tau0.50__pass00.parquet"
COLUMNS = ("flashes", "output", "correct_output")


def make_grid() -> pd.DataFrame:
    rows = []
    for rule in RULES:
        column, values = ds.RULE_THRESHOLDS.get(rule, (None, (np.nan,)))
        rows += [{"rule": rule, "tau": tau, **({column: value} if column else {})} for value in values for tau in TAUS]
    grid = ds._with_threshold_columns(pd.DataFrame(rows))
    grid.insert(0, "cell", np.arange(len(grid)))
    return grid


def replay(paths, priors, targets, grid, min_flashes=0) -> dict[str, np.ndarray]:
    """(selections, cells) flashes, outputs and correct outputs; a capped selection emits nothing."""
    spec = ds._GridSpec(grid)
    out = {name: np.empty((len(paths), spec.n_cells)) for name in COLUMNS}
    for i, path in enumerate(paths):
        commits = ds._commit_arrays(path, np.asarray(priors[i], float)[None], spec, min_flashes)
        emitted = ~commits["capped"][0]
        out["flashes"][i] = commits["n_flashes"][0]
        out["output"][i] = emitted
        out["correct_output"][i] = emitted & (commits["emitted"][0] == targets[i])
    return out


def by_participant(values, groups, participants):
    frame = pd.DataFrame(values).groupby(np.asarray(groups)).mean()
    return frame.reindex(participants).to_numpy(float)


def no_attention_paths(flash, targets, groups, temperatures, mode, seed):
    """Calibrated paths without attention and the positions of the selections that have them."""
    rng, paths, kept = np.random.default_rng([SEED, MODES.index(mode), seed]), [], []
    for i, (scores, masks, onset) in enumerate(zip(flash["flash_scores"], flash["flash_masks"], flash["flash_onset_s"])):
        membership = unpack_membership(np.asarray(masks, np.int64))
        built = no_attention_scores(scores, np.asarray(membership)[:, targets[i]].astype(bool), onset, rng, mode)
        if built is not None:
            paths.append(posterior_path(built, membership, np.ones(len(built), bool)))
            kept.append(i)
    kept = np.array(kept)
    return calibrate_paths(paths, groups[kept], temperatures), kept


def message_contexts(groups, t_lm, model, seed):
    """One conversational position per selection: its prior and the index of its next character."""
    rows = pd.read_parquet(MESSAGES, columns=["participant", "message_id", "position", "target"]).drop_duplicates()
    rows = rows.sort_values(["participant", "message_id", "position"])
    rows["target"] = rows["target"].astype(str)
    rows["context"] = rows.groupby(["participant", "message_id"])["target"].transform(
        lambda s: pd.Series(["".join(s.iloc[:k]) for k in range(len(s))], index=s.index))
    cache = pd.read_parquet(PREFIX_CACHE[model]).set_index("context")["p_lm"]
    missing = set(rows["context"]) - set(cache.index)
    if missing:
        raise RuntimeError(f"{model}: {len(missing)} conversational prefixes have no stored prior")
    rng, by_person = np.random.default_rng([SEED, 99, seed]), dict(list(rows.groupby("participant")))
    priors, nexts = np.empty((len(groups), 36)), np.empty(len(groups), int)
    for i, person in enumerate(groups):
        row = by_person[person].iloc[int(rng.integers(len(by_person[person])))]
        priors[i] = apply_temperature(np.asarray(cache[row["context"]], float), t_lm[i])
        nexts[i] = SPACE if row["target"] == " " else symbol_index(row["target"])
    return priors, nexts


def swapped(paths, first, second):
    out = []
    for path, a, b in zip(paths, first, second):
        copy = path.copy()
        copy[:, [a, b]] = path[:, [b, a]]
        out.append(copy)
    return out


def block(v) -> dict:
    """Point estimate (first entry) and percentile interval over the supported replicates."""
    ok = v[1:][np.isfinite(v[1:])]
    low, high = np.percentile(ok, [2.5, 97.5]) if len(ok) else (np.nan, np.nan)
    return {"estimate": float(v[0]), "ci_low": float(low), "ci_high": float(high), "supported": int(len(ok))}


def summarise(attended, idle, grid, folds, weights):
    """Matched readouts for one setting from participant x cell means; parameters chosen on the other folds."""
    n = len(folds)
    cells = {(rule, None if pd.isna(v := getattr(row, PARAMETER.get(rule, "tau_n"))) or rule not in PARAMETER else v):
             [] for row in grid.itertuples() for rule in [row.rule]}
    for row in grid.itertuples():
        value = getattr(row, PARAMETER[row.rule]) if row.rule in PARAMETER else None
        cells[(row.rule, value)].append(row.cell)
    p1 = cells[("P1", None)]
    anchor = TAUS.index(REFERENCE_TAU)
    every = np.vstack([np.ones(n), weights])
    out = {"readouts": {}, "chosen": {}, "curves": {}}
    for name, axis in (("equal_flashes", "flashes"), ("equal_correct_outputs", "correct_output")):
        def reading(rows_weights, columns):
            x, y = (group_curves(values[:, columns], rows_weights) for values in (attended[axis], idle["output"]))
            goal = group_curves(attended[axis][:, p1], rows_weights)[:, anchor]
            return np.array([read_at(a, b, g) for a, b, g in zip(x, y, goal)])
        values = {}
        for rule in RULES:
            options = [key for key in cells if key[0] == rule]
            columns = np.empty((n, len(TAUS)), int)
            for k in np.unique(folds):
                train = (folds != k).astype(float)[None]
                scores = [reading(train, cells[key])[0] for key in options]
                best = options[int(np.nanargmin(scores))] if np.isfinite(scores).any() else options[0]
                columns[folds == k] = cells[best]
                out["chosen"].setdefault(f"{name}.{rule}", {})[int(k)] = best[1]
            take = np.arange(n)[:, None]
            x, y = attended[axis][take, columns], idle["output"][take, columns]
            goal = group_curves(attended[axis][:, p1], every)[:, anchor]
            values[rule] = np.array([read_at(a, b, g) for a, b, g in
                                     zip(group_curves(x, every), group_curves(y, every), goal)])
            if name == "equal_flashes":
                out["curves"][rule] = {"tau": list(TAUS), "no_attention_outputs": y.mean(0).tolist(),
                                       **{c: attended[c][take, columns].mean(0).tolist() for c in COLUMNS}}

        out["readouts"][name] = {
            "target": float(attended[axis][:, p1].mean(0)[anchor]), "rules": {r: block(100 * v) for r, v in values.items()},
            "contrasts": {f"{a}-{b}": block(100 * (values[a] - values[b])) for a, b in CONTRASTS}}
    same = {rule: group_curves(idle["output"][:, [cells[(rule, None)][anchor]]], every)[:, 0] for rule in ("P0", "P1", "P3")}
    speed = {rule: group_curves(attended["flashes"][:, [cells[(rule, None)][anchor]]], every)[:, 0] for rule in same}
    pairs = (("P1", "P0"), ("P3", "P1"))
    out["same_threshold"] = {
        "tau": REFERENCE_TAU, "outputs": {r: block(100 * v) for r, v in same.items()},
        "output_contrasts": {f"{a}-{b}": block(100 * (same[a] - same[b])) for a, b in pairs},
        "flash_contrasts": {f"{a}-{b}": block(speed[a] - speed[b]) for a, b in pairs}}
    return out


SETTINGS = tuple((context, model) for context in ("copy_spelling", "conversational") for model in (NGRAM, PRIMARY_PRIOR))
_STATE: dict = {}


def state() -> dict:
    """Inputs shared by every task of a worker process."""
    if not _STATE:
        settings = {"draws": 0}
        variant, positions = ds.variant_paths("swlda8", settings), ds.static_rows(settings)
        flash = pd.read_parquet(ds.INTERMEDIATE / "flash_swlda8.parquet",
                                columns=["flash_scores", "flash_masks", "flash_onset_s"])
        priors = {}
        for model in (NGRAM, PRIMARY_PRIOR):
            frame = ds.calibrated_fusion_frame(ds.full_prior_frame(ds._baseline(), ds._priors_table(), model),
                                               group_column=CLUSTER, n_folds=ds.N_FOLDS, seed=0)
            priors[model] = (ds.prior_stacks(model, settings)[0][:, 0], frame["t_lm_used"].to_numpy(float)[positions])
        groups = variant["groups"]
        _STATE.update(paths=variant["paths"], targets=variant["targets"], groups=groups, priors=priors, grid=make_grid(),
                      temperatures=ds._CACHE["calibrated:swlda8"][1], flash=flash.iloc[positions].reset_index(drop=True),
                      participants=np.array(sorted(set(groups)), dtype=object))
    return _STATE


def replay_task(job) -> tuple:
    """Replay one evidence set (mode, draw) under every context and prior; mode "attended" uses the recorded evidence."""
    mode, draw = job
    s = state()
    paths, kept = ((s["paths"], np.arange(len(s["paths"]))) if mode == "attended" else
                   no_attention_paths(s["flash"], s["targets"], s["groups"], s["temperatures"], mode, draw))
    out = {}
    for context, model in SETTINGS:
        stack, t_lm = s["priors"][model]
        priors, nexts = ((stack, s["targets"]) if context == "copy_spelling" else
                         message_contexts(s["groups"], t_lm, model, draw))
        moved = paths if context == "copy_spelling" else swapped(paths, s["targets"][kept], nexts[kept])
        for minimum in ((0, 18) if mode in ("attended", "nontarget") else (0,)):
            values = replay(moved, priors[kept], nexts[kept], s["grid"], minimum)
            out[context, model, minimum] = {c: by_participant(values[c], s["groups"][kept], s["participants"])
                                            for c in (COLUMNS if mode == "attended" else ("output",))}
    return mode, draw, len(kept), out


def assemble(parts, replicates: int) -> dict:
    s = state()
    participants, grid = s["participants"], s["grid"]
    folds = pd.Series(participants).map(fold_of(list(s["groups"]))).to_numpy(int)
    rng = np.random.default_rng(SEED)
    weights = np.stack([np.bincount(rng.integers(0, len(participants), len(participants)), minlength=len(participants))
                        for _ in range(replicates)]).astype(float)
    result = {}
    for context, model in SETTINGS:
        block = result[f"{context}|{model}"] = {}
        for mode in MODES:
            for minimum in ((0, 18) if mode == "nontarget" else (0,)):
                key = (context, model, minimum)
                attended = {c: np.mean([p[3][key][c] for p in parts if p[0] == "attended"], axis=0) for c in COLUMNS}
                draws = [p for p in parts if p[0] == mode]
                each = np.stack([p[3][key]["output"] for p in draws])
                idle, keep = each.mean(0), np.isfinite(each).all((0, 2))
                label = mode if minimum == 0 else f"{mode}_min18"
                block[label] = summarise({c: v[keep] for c, v in attended.items()}, {"output": idle[keep]}, grid,
                                         folds[keep], weights[:, keep])
                block[label].update(n_selections=draws[0][2], n_participants=int(keep.sum()), n_draws=len(draws),
                                    largest_monte_carlo_se_percent=float(
                                        100 * each[:, keep].mean(1).std(0, ddof=1).max() / np.sqrt(len(draws))))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--replicates", type=int, default=N_BOOTSTRAP)
    parser.add_argument("--output", type=Path, default=PROJECT / "output" / NAME)
    parser.add_argument("--allow-unpinned", action="store_true")
    args = parser.parse_args(argv)
    started, pinned = time.time(), require_pinned_environment(allow=args.allow_unpinned)
    jobs = [(mode, draw) for mode in ("attended", *MODES) for draw in range(DRAWS[mode])]
    with ProcessPoolExecutor(2) as pool:
        result = assemble(list(pool.map(replay_task, jobs)), args.replicates)
    inputs = [ds.INTERMEDIATE / n for n in ("flash_swlda8.parquet", "selections_swlda8.parquet", "priors.parquet")]
    digest = {"description": __doc__.strip(), **code_provenance(), "environment": {**environment(), "pinned": pinned},
              "inputs_sha256": {p.name: sha256_file(p) for p in (*inputs, MESSAGES, *PREFIX_CACHE.values())},
              "draws": DRAWS, "reference_threshold": REFERENCE_TAU,
              "bootstrap": {"replicates": args.replicates, "seed": SEED, "cluster": CLUSTER,
                            "note": "conditional on the second parameters chosen on the other folds"},
              "units": "outputs per 100 selections without attention, participant-weighted",
              "result": result, "seconds": round(time.time() - started, 1)}
    args.output.write_text(json.dumps(_json_safe(digest), indent=2) + "\n")
    if args.output.resolve() == (PROJECT / "output" / NAME).resolve() and args.replicates == N_BOOTSTRAP:
        shutil.copyfile(args.output, PROJECT / "results" / "digests" / NAME)
    print(f"wrote {args.output} in {digest['seconds']} s")


if __name__ == "__main__":
    main()
