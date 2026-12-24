"""Does the closed-loop gain of the warning policy need the neural evidence kept apart? (Table S65, Note S1.35)

The replay of Table S60 with three further policies, each fitted or tuned on the training participants under the same
flash budget as the warning policy:

* ``warning_fused_only``: the same warning model and hand-off, reading only the fused posterior;
* ``threshold_tuned``: language-prior stopping with its threshold chosen again on a fine grid, with no warning;
* ``warning_source_blind``: the fused-only warning model, but a warned attempt waits for language-prior stopping at a higher
  threshold than the fold's own instead of being handed to neural-only stopping, so nothing in the policy reads the neural posterior.

Every warning policy is also compared with language-prior stopping at equal speed: one threshold for everyone, read by
linear interpolation along the fine grid where its mean flashes per attempt equal the policy's, in every replicate.

``--fold k`` builds one outer fold (the slow part) and stores its participants' summaries; ``--combine`` checks every
fold against Tables S51 and S60 and writes the digest.
"""
from __future__ import annotations

import argparse
import json
import pickle
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
for entry in (PROJECT, PROJECT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import closed_loop_warning as clw  # noqa: E402
import dynamic_stopping as ds  # noqa: E402
import ncf_early_warning as nel  # noqa: E402
from authorship import closed_loop as cl  # noqa: E402
from authorship import early_warning as ew  # noqa: E402
from authorship.evidence_matching import value_at_accuracy  # noqa: E402
from authorship.provenance import code_provenance, environment, require_pinned_environment, sha256_file  # noqa: E402
from phantom_audit import _json_safe  # noqa: E402
from run_stats import CLUSTER, INTERMEDIATE, N_BOOTSTRAP, PRIMARY_PRIOR, SEED, full_prior_frame  # noqa: E402

NAME = "source_separation_digest.json"
PARTS = PROJECT / "output" / "source_separation"
STORED_REPLAY = PROJECT / "results" / "digests" / "closed_loop_warning_digest.json"
WORD_BOUNDARY = PROJECT / "output" / "g1" / "prior_cache_wb.parquet"
FIRST_CHARACTER = [PROJECT / "output" / p for p in (
    "free_composition/cells/prior_cache__Qwen_Qwen2.5-32B.parquet",
    "free_composition/cells_secondary/prior_cache__Qwen_Qwen2.5-32B.parquet", "g1/prior_cache_fc_missing.parquet")]
TAUS = tuple(round(0.70 + 0.01 * i, 2) for i in range(30))
SWEEP = {f"sweep_P1_{i}": tau for i, tau in enumerate(TAUS)}
POLICIES = ("P1", "P3v", "P0", "warning_baseline", "warning_fused_only", "threshold_tuned",
            "warning_source_blind")
CONTRASTS = (("warning_baseline", "P1"), ("warning_baseline", "warning_fused_only"), ("warning_baseline", "threshold_tuned"),
             ("warning_fused_only", "P1"), ("threshold_tuned", "P1"), ("warning_source_blind", "P1"),
             ("warning_baseline", "warning_source_blind"), ("warning_fused_only", "warning_source_blind"))
EQUAL_SPEED = ("warning_baseline", "warning_fused_only", "warning_source_blind")


def choose_tuned(bank: pd.DataFrame, train, budget: float) -> dict:
    """The threshold with the highest training accuracy per attempt within the flash budget (ties: fewer flashes)."""
    sub = bank[bank["participant"].isin(set(train)).to_numpy()].reset_index(drop=True)
    table = []
    for name, tau in SWEEP.items():
        per = cl._participant_means(sub[f"{name}_flashes"].to_numpy(float), sub[f"{name}_correct"].to_numpy(bool), sub)
        table.append({"name": name, "tau": tau, "accuracy": float(per["accuracy"].mean()),
                      "flashes": float(per["flashes"].mean())})
    feasible = [r for r in table if r["flashes"] <= budget + 1e-12]
    best = max(feasible, key=lambda r: (r["accuracy"], -r["flashes"])) if feasible else min(table, key=lambda r: r["flashes"])
    return {**best, "feasible": bool(feasible), "budget_flashes_per_attempt": budget, "candidates": table}


def waiting_bank(bank: pd.DataFrame, name: str) -> pd.DataFrame:
    """The bank with the hand-off replaced by language-prior stopping at a higher threshold, and its labels."""
    out = bank.copy()
    out["handoff_correct"], out["handoff_flashes"] = bank[f"{name}_correct"], bank[f"{name}_flashes"]
    out["label"] = [ew.label_of(bool(a), bool(b)) for a, b in zip(out["p1_correct"], out["handoff_correct"])]
    return out


def source_blind(bank: pd.DataFrame, inner, train, budget: float, own_tau: float):
    """The waiting threshold and warning threshold with the highest training accuracy within the budget."""
    best = None
    for name, tau in SWEEP.items():
        if tau <= own_tau + 1e-9:
            continue
        changed = waiting_bank(bank, name)
        model, inner_models = cl.fit_models(changed, inner, train, "fused_only")
        choice = cl.choose_threshold(changed, cl.out_of_fold_scores(changed, inner_models, inner, train, "fused_only"),
                                     train, budget)
        key = (choice["feasible"], choice["training_accuracy_per_attempt"], -choice["training_flashes_per_attempt"])
        if best is None or key > best[0]:
            best = (key, name, tau, model, choice)
    return best[1:]


def run_fold(k: int) -> None:
    from authorship.replay import PriorCache
    from authorship.validity import STATIC_CELLS
    from free_composition import CHARACTERS_PER_PARTICIPANT, _read_records, _static, assign, load_targets
    started = time.time()
    records = _read_records(INTERMEDIATE / f"flash_{nel.VARIANT}.parquet")
    static = _static(records, STATIC_CELLS)
    people = sorted(static[CLUSTER].unique())
    targets, _ = load_targets(PROJECT / "data" / "replay_corpora", None, ["conversational"])
    messages = [m for m in assign("conversational", targets["conversational"], sorted(records[CLUSTER].unique()),
                                  CHARACTERS_PER_PARTICIPANT) if m[0] in set(people)]
    lookup, _ = nel.prior_lookup("word_boundary", FIRST_CHARACTER, WORD_BOUNDARY)
    choices = nel.stored_choices(json.loads(nel.CHOICES_DIGESTS["primary"].read_text()), PRIMARY_PRIOR)
    frame = full_prior_frame(ds._baseline(), ds._priors_table(), PRIMARY_PRIOR)
    folds = choices["folds"]
    ew.SWEEP_TAUS = TAUS  # only the sweep columns read it
    built = clw.bank_versions(folds, lambda j: {p: choices["by_fold"][j] for p in people}, messages=messages, records=records,
                              static_records=static, prior_cache=PriorCache(None, lookup), prior_frame=frame,
                              cohort=set(frame[CLUSTER]), passes=nel.PASSES, max_attempts=20, only_folds=[k],
                              sweep=tuple(SWEEP))
    bank = built["versions"][k]
    replayed = cl.replay_fold(bank, folds, k, built["inner"][k], arms=("baseline", "fused_only"))
    held = bank[bank["participant"].map(folds).to_numpy() == k].reset_index(drop=True)
    budget = replayed["record"]["arms"]["baseline"]["budget_flashes_per_attempt"]
    choice = choose_tuned(bank, [p for p in people if folds[p] != k], budget)
    summaries = replayed["summaries"]
    summaries["threshold_tuned"] = cl.summarize_policy(
        held, held[f"{choice['name']}_correct"].to_numpy(bool), held[f"{choice['name']}_flashes"].to_numpy(float),
        np.zeros(len(held), bool))
    name, wait_tau, model, waited = source_blind(bank, built["inner"][k], [p for p in people if folds[p] != k], budget,
                                                 choices["by_fold"][k].p1)
    changed = waiting_bank(held, name)
    summaries["warning_source_blind"] = cl.summarize_policy(
        changed, *cl.policy_rows(changed, "warning", model.score(cl.local_features(changed, "fused_only")), waited["theta"]))
    path = held[cl._path_rows(held, held["p1_correct"])]
    counts = {"attempts": len(path), "harm": int((path["label"] == ew.HARM).sum()),
              "benefit": int((path["label"] == ew.BENEFIT).sum())}
    zero = np.zeros(len(held), bool)
    curve = {tau: cl.summarize_policy(held, held[f"{name}_correct"].to_numpy(bool), held[f"{name}_flashes"].to_numpy(float), zero)
             for name, tau in SWEEP.items()}
    PARTS.mkdir(parents=True, exist_ok=True)
    with open(PARTS / f"fold{k}.pkl", "wb") as handle:
        pickle.dump({"summaries": summaries, "record": replayed["record"], "curve": curve, "raised": choice,
                     "source_blind": {"wait_tau": wait_tau, **waited}, "counts": counts,
                     "code": code_provenance()}, handle)
    print(f"fold {k} done in {time.time() - started:.0f} s", flush=True)


def equal_speed(summaries: dict, curve: dict, replicates: int) -> dict:
    """Each warning policy minus language-prior stopping where the latter's mean flashes equal the policy's."""
    metrics = ("accuracy_per_attempt", "seconds_per_character")
    flashes = np.column_stack([curve[t]["flashes_per_attempt"].to_numpy(float) for t in curve])
    values = {m: np.column_stack([curve[t][m].to_numpy(float) for t in curve]) for m in metrics}
    n, rng, out = len(flashes), np.random.default_rng(SEED), {}
    draws = [np.arange(n)] + [rng.choice(n, size=n, replace=True) for _ in range(replicates)]
    for policy in EQUAL_SPEED:
        table = summaries[policy]
        gaps = {m: [] for m in metrics}
        for index in draws:
            x, target = flashes[index].mean(axis=0), table["flashes_per_attempt"].to_numpy(float)[index].mean()
            for m in metrics:
                at = value_at_accuracy(x, values[m][index].mean(axis=0), target)
                gaps[m].append(table[m].to_numpy(float)[index].mean() - at)
        out[policy] = {}
        for m in metrics:
            v = np.asarray(gaps[m][1:], float)
            v = v[np.isfinite(v)]
            out[policy][m] = {"estimate": float(gaps[m][0]), "ci_low": float(np.percentile(v, 2.5)),
                              "ci_high": float(np.percentile(v, 97.5)), "supported": int(len(v))}
    return out


def combine(replicates: int, output: Path) -> None:
    started, pinned = time.time(), require_pinned_environment()
    parts = [pickle.loads((PARTS / f"fold{k}.pkl").read_bytes()) for k in range(5)]
    shas = {p["code"]["code_sha"] for p in parts}
    if len(shas) != 1 or any(p["code"]["code_dirty"] for p in parts):
        raise SystemExit(f"the folds come from different or uncommitted code: {shas}")
    summaries = {name: pd.concat([p["summaries"][name] for p in parts]).sort_index() for name in POLICIES}
    curve = {tau: pd.concat([p["curve"][tau] for p in parts]).sort_index() for tau in SWEEP.values()}
    if any(list(curve[tau].index) != list(summaries["P1"].index) for tau in curve):
        raise SystemExit("the threshold curve and the policies hold different participants")
    counts = {key: sum(p["counts"][key] for p in parts) for key in ("attempts", "harm", "benefit")}
    stored = json.loads(STORED_REPLAY.read_text())
    if counts != {key: stored["checks"][key] for key in counts}:
        raise SystemExit(f"P1's path does not reproduce Table S51: {counts}")
    columns = {f"{p}.{m}": summaries[p][m].to_numpy(float) for p in POLICIES for m in clw.METRICS}
    columns.update({f"{a}-{b}.{m}": summaries[a][m].to_numpy(float) - summaries[b][m].to_numpy(float)
                    for a, b in CONTRASTS for m in clw.METRICS})
    blocks, results = clw.paired_bootstrap(columns, replicates), {"policies": {}, "contrasts": {}}
    for name, block in blocks.items():
        head, metric = name.split(".", 1)
        results["contrasts" if "-" in head else "policies"].setdefault(head, {})[metric] = block
    spread = {}
    for a, b in CONTRASTS:
        for metric in ("flashes_per_attempt", "seconds_per_character"):
            values = (summaries[a][metric] - summaries[b][metric]).to_numpy(float)
            others = np.delete(values, np.argmax(np.abs(values - values.mean())))
            spread.setdefault(f"{a}-{b}", {})[metric] = {
                "median": float(np.median(values)), "n_lower": int((values < 0).sum()), "n_higher": int((values > 0).sum()),
                "n_equal": int((values == 0).sum()), "mean_without_the_most_extreme_participant": float(others.mean())}
    gaps = {f"{p}.{m}": abs(results["policies"][p][m]["estimate"] - stored["results"]["policies"][p][m]["estimate"])
            for p in ("P1", "P3v", "P0", "warning_baseline") for m in clw.METRICS}
    if max(gaps.values()) > 1e-9:
        raise SystemExit(f"the shared policies differ from Table S60: {max(gaps, key=gaps.get)} {max(gaps.values())}")
    digest = {"description": __doc__.strip(), **parts[0]["code"], "environment": {**environment(), "pinned": pinned},
              "inputs_sha256": {p.name: sha256_file(p) for p in (INTERMEDIATE / f"flash_{nel.VARIANT}.parquet",
                                                                 INTERMEDIATE / "priors.parquet", WORD_BOUNDARY)},
              "stored_digest_sha256": sha256_file(STORED_REPLAY), "fused_only_features": list(cl.FUSED_ONLY),
              "threshold_tuned_candidates": sorted(SWEEP.values()),
              "bootstrap": {"replicates": replicates, "seed": SEED, "note": "conditional on the fitted policies"},
              "checks": {**counts, "largest_difference_from_table_s60": max(gaps.values())},
              "results": results, "equal_speed": equal_speed(summaries, curve, replicates),
              "threshold_curve": [{"tau": t, "accuracy_per_attempt": float(c["accuracy_per_attempt"].mean()),
                                   "flashes_per_attempt": float(c["flashes_per_attempt"].mean())} for t, c in curve.items()],
              "across_participants": spread, "combined_by": code_provenance()["code_sha"], "fold_choices": [{"fold": k, **p["record"], "threshold_tuned": p["raised"],
                                                    "source_blind": p["source_blind"]}
                                                   for k, p in enumerate(parts)],
              "seconds": round(time.time() - started, 1)}
    output.write_text(json.dumps(_json_safe(digest), indent=1, allow_nan=False) + "\n")
    shutil.copyfile(output, PROJECT / "results" / "digests" / NAME)
    print(f"wrote {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--fold", type=int, choices=range(5), action="append", default=[])
    parser.add_argument("--combine", action="store_true")
    parser.add_argument("--replicates", type=int, default=N_BOOTSTRAP)
    arguments = parser.parse_args()
    for fold in arguments.fold:
        run_fold(fold)
    if arguments.combine:
        combine(arguments.replicates, PROJECT / "output" / NAME)
