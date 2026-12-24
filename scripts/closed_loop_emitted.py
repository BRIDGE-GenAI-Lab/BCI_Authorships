"""Closed-loop replay of the warning policies with the emitted text as the language model's context after a cap failure.

``closed_loop_warning.py`` (Table S60) continues from the correct prefix after a character that failed at the retry cap. Here
every policy keeps its own delivered text, so a character delivered wrong is in the context of the characters that follow it
in the same message (``authorship.closed_loop_emitted``). The bridge replay is rebuilt first, and its models and thresholds
are those the bridge replay fitted on each fold's training participants; the held-out participants' paths are then replayed
under every policy with that policy's own delivered text. Nothing is refitted on emitted contexts.

A context the prior cache does not hold is an error. ``--score-missing`` scores them with the reference prior (Qwen2.5-32B at
the revision of the word-boundary cache, on the device of the cache's meta) and saves them to ``--emitted-cache``; a later run
with that file and no ``--score-missing`` replays from the file alone.

The run stops unless the bridge replay reproduces the stored ``closed_loop_warning_digest`` (the fold choices and every
participant-weighted policy value), which ties the emitted variant to Table S60 (word-boundary projection only).

Usage (project root, pinned environment, BLAS threads 1), with the caches of closed_loop_warning.py:
    python scripts/closed_loop_emitted.py --word-boundary-cache output/g1/prior_cache_wb.parquet \\
        --first-character-cache output/free_composition/cells/prior_cache__Qwen_Qwen2.5-32B.parquet \\
        --first-character-cache output/free_composition/cells_secondary/prior_cache__Qwen_Qwen2.5-32B.parquet \\
        --first-character-cache output/g1/prior_cache_fc_missing.parquet \\
        --emitted-cache output/closed_loop_emitted/prior_cache__emitted.parquet [--score-missing] [--output ...]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))

import closed_loop_warning as clw  # noqa: E402
import dynamic_stopping as ds  # noqa: E402
import ncf_early_warning as nel  # noqa: E402
from authorship import closed_loop as cl  # noqa: E402
from authorship import closed_loop_emitted as cle  # noqa: E402
from authorship.provenance import (  # noqa: E402
    OVERRIDE_FLAG,
    code_provenance,
    environment,
    require_pinned_environment,
    sha256_file,
)
from phantom_audit import _json_safe  # noqa: E402
from run_stats import CLUSTER, INTERMEDIATE, OUTPUT, PRIMARY_PRIOR, N_BOOTSTRAP, full_prior_frame  # noqa: E402

DIGEST = OUTPUT / "closed_loop_emitted_digest.json"
STORED_BRIDGE = PROJECT / "results" / "digests" / "closed_loop_warning_digest.json"
EMITTED_CACHE = OUTPUT / "closed_loop_emitted" / "prior_cache__emitted.parquet"
POLICIES = clw.POLICIES
DELTA_COLUMNS = clw.METRICS + ("warning_rate",)
SAVE_EVERY = 20
TOLERANCE = 1e-9


def _log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


class EmittedPriors:
    """The prior cache of the emitted replay: the bridge cache's contexts, the contexts scored earlier (``path``), and when
    ``scorer`` is given a scorer for every other context. New scores are saved to ``path`` as they accumulate."""

    def __init__(self, base: dict, meta: dict, path: "Path | None", scorer=None):
        from authorship.replay import PriorCache

        import free_composition as fc

        self.fc, self.meta = fc, meta
        self.path = Path(path) if path else None
        self.base = set(base)
        self.saved = fc.load_prior_cache(self.path, meta) if self.path and self.path.exists() else {}
        overlap = {c for c in self.saved if c in self.base}
        if overlap:
            raise SystemExit(f"{self.path.name} holds {len(overlap)} contexts of the bridge caches")
        self.cache = PriorCache(scorer, initial={**base, **self.saved})
        self.requested: set = set()
        self._saved_at = len(self.saved)

    def __call__(self, contexts):
        self.requested.update(str(c) for c in contexts)
        rows = self.cache(contexts)
        if self.path and self.n_new - self._saved_at >= SAVE_EVERY:
            self.save()
        return rows

    @property
    def n_new(self) -> int:
        return len(self.cache.cache) - len(self.base)

    def save(self) -> None:
        new = {c: row for c, row in self.cache.cache.items() if c not in self.base}
        if not new or not self.path:
            return
        holder = type(self.cache)(None)
        holder.cache.update(new)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fc.save_prior_cache(self.path, holder, self.meta)
        self._saved_at = len(new)


def check_against_stored(results: dict, records: list, stored: dict) -> dict:
    """The bridge replay of this run against the stored closed-loop digest: fold choices and participant-weighted values."""
    theirs = {r["fold"]: r for r in stored["fold_choices"]}
    for record in records:
        for arm, entry in record["arms"].items():
            other = theirs[record["fold"]]["arms"][arm]
            ours, stored_theta = float(entry["theta"]), other["theta"]
            same = (stored_theta is None and not np.isfinite(ours)) or (
                stored_theta is not None and abs(ours - float(stored_theta)) <= TOLERANCE)
            if not same:
                raise SystemExit(f"fold {record['fold']} {arm}: threshold {ours} differs from the stored {stored_theta}")
    worst = 0.0
    for policy, metrics in stored["results"]["policies"].items():
        for metric, block in metrics.items():
            ours = results["policies"][policy][metric]["estimate"]
            worst = max(worst, abs(ours - block["estimate"]))
    if worst > TOLERANCE:
        raise SystemExit(f"the bridge replay differs from the stored closed-loop digest by {worst:.3g}")
    return {"bridge_equals_stored_closed_loop_digest": True, "largest_difference": worst,
            "stored_digest": STORED_BRIDGE.name, "stored_digest_sha256": sha256_file(STORED_BRIDGE)}


def delta_tables(emitted: dict, bridge: dict) -> dict:
    """{policy: per-participant table of emitted minus bridge}, on the columns ``closed_loop_warning.summarize`` reads."""
    out = {}
    for policy in POLICIES:
        columns = [c for c in DELTA_COLUMNS if c in emitted[policy] and c in bridge[policy]]
        out[policy] = emitted[policy][columns] - bridge[policy][columns]
    return out


def cap_failures(summaries: dict) -> dict:
    return {policy: int(round(float(((1 - s["delivered_accuracy"]) * s["characters"]).sum())))
            for policy, s in summaries.items()}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--output", type=Path, default=DIGEST)
    parser.add_argument("--projection", choices=nel.PROJECTIONS, default="word_boundary")
    parser.add_argument("--records", type=Path, default=INTERMEDIATE / f"flash_{nel.VARIANT}.parquet")
    parser.add_argument("--corpora", type=Path, default=PROJECT / "data" / "replay_corpora")
    parser.add_argument("--first-character-cache", type=Path, action="append", default=[])
    parser.add_argument("--word-boundary-cache", type=Path, default=None)
    parser.add_argument("--prior", choices=("reference", "ngram"), default="reference",
                        help="the reference prior (Qwen2.5-32B) or the character 5-gram (scored on the CPU; no emitted cache)")
    parser.add_argument("--emitted-cache", type=Path, default=None,
                        help=f"the saved scores of the emitted contexts of the reference prior (default {EMITTED_CACHE})")
    parser.add_argument("--score-missing", action="store_true",
                        help="score the contexts no cache holds with the reference prior (a GPU session)")
    parser.add_argument("--model", default=PRIMARY_PRIOR)
    parser.add_argument("--revision", default=None, help="default: the checkpoint revision of the prefix cache's meta")
    parser.add_argument("--device", default=None, help="default: the device of the prefix cache's meta")
    parser.add_argument("--dtype", default=None, help="default: the dtype of the prefix cache's meta")
    parser.add_argument("--max-attempts", type=int, default=20)
    parser.add_argument("--replicates", type=int, default=N_BOOTSTRAP)
    parser.add_argument(OVERRIDE_FLAG, dest="allow_unpinned", action="store_true")
    args = parser.parse_args(argv)
    pinned = require_pinned_environment(allow=args.allow_unpinned)
    threads = {name: os.environ.get(name) for name in ds.BLAS_VARIABLES}
    if any(value != "1" for value in threads.values()):
        raise SystemExit(f"set every BLAS thread variable to 1 before running: {threads}")
    started = time.time()
    import free_composition as fc
    from free_composition import CHARACTERS_PER_PARTICIPANT, _read_records, _static, assign, load_targets

    from authorship.replay import PriorCache
    from authorship.validity import STATIC_CELLS

    choices_path = nel.CHOICES_DIGESTS["primary"]
    choices_digest = json.loads(choices_path.read_text())
    stored_warning = json.loads(clw.STORED_WARNING.read_text())
    provenance = {**code_provenance(), "environment": {**environment(), "pinned": pinned}, "blas_threads": threads,
                  "inputs_sha256": {p.name: sha256_file(p) for p in (INTERMEDIATE / "selections.parquet", args.records,
                                                                     INTERMEDIATE / "priors.parquet")},
                  "stored_digests_sha256": {clw.STORED_WARNING.name: sha256_file(clw.STORED_WARNING),
                                            STORED_BRIDGE.name: sha256_file(STORED_BRIDGE)},
                  "choices_digest": {"file": choices_path.name, "sha256": sha256_file(choices_path)}}
    records = _read_records(args.records)
    static_records = _static(records, STATIC_CELLS)
    static_participants = sorted(static_records[CLUSTER].unique())
    targets, corpus_inputs = load_targets(args.corpora, None, ["conversational"])
    corpus_inputs = clw.relative_inputs(corpus_inputs)
    everyone = sorted(records[CLUSTER].unique())
    assigned = assign("conversational", targets["conversational"], everyone, CHARACTERS_PER_PARTICIPANT)
    messages = [m for m in assigned if m[0] in set(static_participants)]
    reference = args.prior == "reference"
    prior_name = PRIMARY_PRIOR if reference else ds.KN_PRIOR
    scorer = None
    if reference:
        lookup, sources = nel.prior_lookup(args.projection, args.first_character_cache, args.word_boundary_cache)
        if args.projection == "word_boundary":
            prior_meta = sources["word_boundary"]["prior_meta"]
        else:
            metas = [entry["prior_meta"] for entry in sources["first_character"]]
            if any(m != metas[0] for m in metas):
                raise SystemExit(f"the first-character caches were scored differently: {metas}")
            prior_meta = metas[0]
        bridge_cache = PriorCache(None, lookup)
    else:
        scorer, prior_meta = fc.ngram_prior_batch_fn()
        lookup, sources = {}, {"ngram": prior_meta}
        bridge_cache = PriorCache(scorer)
    emitted_path = args.emitted_cache
    if reference and emitted_path is None:
        emitted_path = EMITTED_CACHE if args.projection == "word_boundary" else EMITTED_CACHE.with_name(
            "prior_cache__emitted_first_character.parquet")
    choices = nel.stored_choices(choices_digest, prior_name)
    if set(choices["folds"]) != set(static_participants):
        raise SystemExit("the stored choices and the static-collection participants differ")
    prior_frame = full_prior_frame(ds._baseline(), ds._priors_table(), prior_name)
    cohort = set(prior_frame[CLUSTER].tolist())
    folds = choices["folds"]
    thresholds_of_fold = lambda k: {p: choices["by_fold"][k] for p in static_participants}  # noqa: E731

    if reference and args.score_missing:
        scorer, meta = fc.reference_prior_batch_fn(
            args.model, args.revision or prior_meta["checkpoint_revision"], args.device or prior_meta["device"],
            args.dtype or prior_meta["dtype"], word_boundary_aware=bool(prior_meta.get(fc.WORD_BOUNDARY_KEY)))
        if meta != prior_meta:
            raise SystemExit(f"the scorer's meta {meta} is not the prefix cache's {prior_meta}")
    built = clw.bank_versions(folds, thresholds_of_fold, messages=messages, records=records, static_records=static_records,
                              prior_cache=bridge_cache, prior_frame=prior_frame, cohort=cohort, passes=nel.PASSES,
                              max_attempts=args.max_attempts, emitted_references=True)
    check = (clw.check_against_table_s51(built["versions"], folds, stored_warning)
             if reference and args.projection == "word_boundary" else {})
    if check:
        _log("the bank's attempts on P1's path reproduce the counts of Table S51")
    priors = EmittedPriors(dict(bridge_cache.cache), prior_meta, emitted_path, scorer)

    bridge_parts: dict = {p: [] for p in POLICIES}
    emitted_parts: dict = {p: [] for p in POLICIES}
    fold_records = []
    divergence = {p: {"messages": 0, "messages_with_a_wrong_delivery": 0, "characters_in_a_new_context": 0,
                      "attempts_in_a_new_context": 0, "attempts_compared_with_the_bridge": 0,
                      "attempts_with_a_different_symbol": 0, "attempts_with_different_flashes": 0} for p in POLICIES}
    people = sorted(folds)
    try:
        for k in sorted(built["versions"]):
            bank = built["versions"][k]
            result = cl.replay_fold(bank, folds, k, built["inner"][k])
            for policy, summary in result["summaries"].items():
                bridge_parts[policy].append(summary)
            fold_records.append(result["record"])
            test = [p for p in people if folds[p] == k]
            held = bank[bank["participant"].isin(set(test)).to_numpy()].reset_index(drop=True)
            scores = {arm: result["fitted"][arm]["model"].score(cl.local_features(held, arm)) for arm in result["fitted"]}
            groups = cle.bridge_groups(held, scores)
            calibration = built["calibration"][k]
            regenerate = cle.Regenerator({p: built["banks"][p] for p in test}, priors, thresholds_of_fold(k),
                                         calibration["partial"], calibration["prior_temperature"])
            messages_k = [m for m in messages if m[0] in set(test)]
            for policy in cle.policies_of_fold(result["fitted"]):
                walk, record = cle.replay_policy(policy, messages_k, groups, regenerate, args.max_attempts, nel.PASSES)
                emitted_parts[policy.name].append(cle.summarize_walk(walk))
                d = divergence[policy.name]
                d["messages"] += int(len(record))
                d["messages_with_a_wrong_delivery"] += int(record["first_wrong_delivery"].notna().sum())
                d["characters_in_a_new_context"] += int((~walk.groupby(cl.CHARACTER)["context_correct"].first()).sum())
                new = walk[~walk["context_correct"]]
                known = new[new["bridge_symbol"].notna()]
                d["attempts_in_a_new_context"] += int(len(new))
                d["attempts_compared_with_the_bridge"] += int(len(known))
                d["attempts_with_a_different_symbol"] += int((known["symbol"] != known["bridge_symbol"]).sum())
                d["attempts_with_different_flashes"] += int((known["flashes"] != known["bridge_flashes"]).sum())
            _log(f"fold {k} replayed with the emitted text: {priors.n_new} contexts beyond the bridge caches, "
                 f"{priors.cache.n_scored} scored in this run")
    finally:
        priors.save()
    bridge = {p: pd.concat(parts).sort_index() for p, parts in bridge_parts.items()}
    emitted = {p: pd.concat(parts).sort_index() for p, parts in emitted_parts.items()}
    index = list(bridge["P1"].index)
    if any(list(s.index) != index for s in (*bridge.values(), *emitted.values())):
        raise SystemExit("the policies' participants differ")
    bridge_results = clw.summarize(bridge, args.replicates)
    stored_check = {}
    if reference and args.projection == "word_boundary":
        stored_check = check_against_stored(bridge_results, fold_records, json.loads(STORED_BRIDGE.read_text()))
        _log("the bridge replay reproduces the stored closed-loop digest")
    emitted_results = clw.summarize(emitted, args.replicates)
    change_results = clw.summarize(delta_tables(emitted, bridge), args.replicates)
    unchanged = {}
    for policy in POLICIES:
        a, b = emitted[policy][list(clw.METRICS)], bridge[policy][list(clw.METRICS)]
        same = ((a - b).abs() <= TOLERANCE).all(axis=1)
        unchanged[policy] = {"participants_unchanged": int(same.sum()), "participants": int(len(same))}
    digest = {
        "description": "Closed-loop replay with the emitted text as the language model's context after a cap failure: "
                       "language-prior stopping, the agreement accelerator with the neural fallback, neural-only "
                       "stopping, a conventional warning policy and the same policy with NCF features, in simulated "
                       "conversational spelling (the prior and projection are in setting; SWLDA, immediate correction, "
                       "keyed draws)",
        **provenance,
        "setting": {"prior": prior_name, "projection": args.projection if reference else None, "passes": list(nel.PASSES), "max_attempts": args.max_attempts,
                    "n_participants": len(index), "n_messages": len(messages), "bootstrap_replicates": args.replicates,
                    "context_after_a_cap_failure": "the emitted text: the symbol the policy emitted in its last attempt "
                                                   "stays in the language model's context for the rest of the message",
                    "models_and_thresholds": "those of the bridge replay (fitted on each fold's training participants); "
                                             "nothing is refitted on emitted contexts",
                    "corpus_inputs": corpus_inputs, "prior_caches": sources, "prior_meta": prior_meta},
        "definitions": {
            "emitted": "the replay with the emitted text as context after a cap failure",
            "bridge": "the replay of Table S60, with the correct prefix as context after a cap failure",
            "change": "per participant, emitted minus bridge, then the participant-weighted mean and the participant-cluster "
                      "bootstrap (the draws of run_stats.cluster_bootstrap); a contrast's change is the emitted contrast "
                      "minus the bridge contrast",
            "metrics": "as closed_loop_warning_digest",
        },
        "results": {"emitted": emitted_results, "bridge": bridge_results, "emitted_minus_bridge": change_results},
        "cap_failures_characters": {"emitted": cap_failures(emitted), "bridge": cap_failures(bridge)},
        "divergence": {**divergence, "participants_with_identical_values": unchanged},
        "emitted_contexts": {
            "requested": len(priors.requested), "beyond_the_bridge_caches": priors.n_new,
            "scored_in_this_run": int(priors.cache.n_scored), "from_the_saved_cache": len(priors.saved),
            "saved_cache": emitted_path.name if emitted_path else None,
            "saved_cache_sha256": sha256_file(emitted_path) if emitted_path and emitted_path.exists() else None},
        "fold_choices": fold_records,
        "checks": {**check, **stored_check},
        "seconds": round(time.time() - started, 1),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(_json_safe(digest), indent=1, allow_nan=False) + "\n")
    _log(f"wrote {args.output} ({digest['seconds']} s)")


if __name__ == "__main__":
    main()
