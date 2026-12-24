"""Closed-loop replay of the warning policies in simulated conversational spelling (Note S1.35, Table S60).

Table S51 reads each warning policy on the attempts of language-prior stopping. Here every policy runs the conversational
replay on its own: the same 39 static-collection participants, 541 messages and two passes, the reference prior (Qwen2.5-32B)
with the word-boundary projection, SWLDA, immediate correction, keyed draws and the original retry cap of 20 attempts, each
participant's own out-of-fold prior temperature, and the context continued from the correct prefix after a character that
failed at the cap. Policies:

* language-prior stopping (P1) and the agreement accelerator with the neural fallback (P3v), at each fold's nested thresholds;
* the neural-only commit (P0), as a reference;
* a conventional warning policy: P1 hands an attempt to the neural-only commit when the score of a warning model reaches a
  threshold; the model uses the conventional features of the attempt;
* the same policy with the NCF features added.

Warning models see only what is known inside the attempt (``authorship.closed_loop.HISTORY_COLUMNS`` are left out). For each
outer fold the model is fitted on the training participants' attempts on P1's path, its threshold is chosen on those
participants' replays with out-of-fold scores (the highest participant-mean accuracy per attempt among the candidates whose mean
flashes per attempt stay within the training accelerator's, never warning included; ties go to fewer flashes, then fewer warnings),
and the fixed policy is replayed on the fold's participants. Intervals are 2,000 participant-cluster bootstrap resamples of the
held-out participants' results, conditional on the fitted policies (run_stats's draws).

The run stops unless the attempts on P1's path of the held-out participants reproduce the attempt, harm and benefit counts of
ncf_early_warning_digest (overall and per participant), which ties this replay to Table S51.

Usage (project root, pinned environment, BLAS threads 1), with the same caches as ncf_early_warning.py --part primary:
    python scripts/closed_loop_warning.py --word-boundary-cache output/g1/prior_cache_wb.parquet \\
        --first-character-cache output/free_composition/cells/prior_cache__Qwen_Qwen2.5-32B.parquet \\
        --first-character-cache output/free_composition/cells_secondary/prior_cache__Qwen_Qwen2.5-32B.parquet \\
        --first-character-cache output/g1/prior_cache_fc_missing.parquet [--output output/closed_loop_warning_digest.json]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))

import dynamic_stopping as ds  # noqa: E402
import ncf_early_warning as nel  # noqa: E402
from authorship import closed_loop as cl  # noqa: E402
from authorship import early_warning as ew  # noqa: E402
from authorship.provenance import (  # noqa: E402
    OVERRIDE_FLAG,
    code_provenance,
    environment,
    require_pinned_environment,
    sha256_file,
)
from authorship.sequential import fit_partial_temperatures  # noqa: E402
from authorship.strict_calibration import nested_temperatures  # noqa: E402
from phantom_audit import _json_safe  # noqa: E402
from run_stats import CLUSTER, INTERMEDIATE, OUTPUT, PRIMARY_PRIOR, SEED, N_BOOTSTRAP, full_prior_frame  # noqa: E402

DIGEST = OUTPUT / "closed_loop_warning_digest.json"
RESULTS_DIGEST = PROJECT / "results" / "digests" / "closed_loop_warning_digest.json"
STORED_WARNING = PROJECT / "results" / "digests" / "ncf_early_warning_digest.json"
POLICIES = ("P1", "P3v", "warning_baseline", "warning_ncf", "P0")
METRICS = ("delivered_accuracy", "accuracy_per_attempt", "flashes_per_attempt", "seconds_per_character",
           "attempts_per_character", "exact_message_rate")
CONTRASTS = (("P3v", "P1"), ("warning_baseline", "P1"), ("warning_ncf", "P1"), ("warning_ncf", "warning_baseline"),
             ("warning_baseline", "P3v"), ("warning_ncf", "P3v"))


def _log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def bank_versions(partition: dict, thresholds_of_fold, *, messages, records, static_records, prior_cache, prior_frame,
                  cohort, passes, max_attempts, emitted_references: bool = False, only_folds=None,
                  sweep=()) -> dict:
    """The bank of attempts of every participant under each outer fold's nested calibration (``conversational_versions``
    with ``closed_loop.banked_attempts``). Also returned, per fold, the calibration the bank used ("calibration": the
    partial-flash temperatures and each participant's prior temperature) and the participants' selection banks."""
    from authorship.flashes import posterior_path, unpack_membership
    from authorship.grid import symbol_index
    from authorship.replay import SelectionBank

    raw = [posterior_path(s, unpack_membership(np.asarray(m, dtype=np.int64)), np.asarray(u, dtype=bool))
           for s, m, u in zip(static_records["flash_scores"], static_records["flash_masks"],
                              static_records["artifact_free"])]
    targets = static_records["target_symbol"].map(symbol_index).to_numpy()
    groups = static_records[CLUSTER].to_numpy()
    participants = sorted(partition)
    banks = {p: SelectionBank(records, p, np.random.default_rng(0)) for p in participants}
    versions, inner, calibration, started = {}, {}, {}, time.time()
    for k in sorted(set(partition.values()) if only_folds is None else set(only_folds)):
        test = {p for p, f in partition.items() if f == k}
        train = sorted(set(participants) - test)
        partial = fit_partial_temperatures(raw, targets, groups, flashes_per_bin=ds.FLASHES_PER_BIN, n_folds=nel.N_FOLDS,
                                           train_participants=train)
        outer = len(partial) - 1
        if {p for p, f in partial.fold_of.items() if f == outer} != test:
            raise SystemExit("an outer-test participant was fitted in the neural temperatures")
        prior_t = nested_temperatures(prior_frame, "prior", sorted(cohort - test))
        versions[k] = cl.banked_attempts([m for m in messages if m[0] in partition], banks, prior_cache,
                                         thresholds_of_fold(k), partial, {p: prior_t[p] for p in participants},
                                         passes=passes, max_attempts=max_attempts, emitted_references=emitted_references, sweep=sweep)
        calibration[k] = {"partial": partial, "prior_temperature": {p: prior_t[p] for p in participants}}
        inner[k] = {str(p): int(f) for p, f in partial.fold_of.items() if f < outer}
        _log(f"fold {k}: bank of {len(versions[k])} attempts ({time.time() - started:.0f} s)")
    return {"versions": versions, "inner": inner, "calibration": calibration, "banks": banks}


def check_against_table_s51(banks: dict, folds: dict, stored: dict) -> dict:
    """The attempts on P1's path of every participant, under its own fold's calibration, against the stored counts."""
    rows = []
    for k, bank in banks.items():
        correct, _, _ = cl.policy_rows(bank, "P1")
        path = bank[cl._path_rows(bank, correct)]
        rows.append(path[path["participant"].map(folds) == k])
    held = pd.concat(rows)
    counts = held.groupby("participant")["label"].agg(attempts="size", harm=lambda s: int((s == ew.HARM).sum()),
                                                     benefit=lambda s: int((s == ew.BENEFIT).sum()))
    expected = stored["event_counts"]["primary"]
    total = {"attempts": int(counts["attempts"].sum()), "harm": int(counts["harm"].sum()),
             "benefit": int(counts["benefit"].sum())}
    if total != {key: expected[key] for key in total}:
        raise SystemExit(f"the bank's P1 path does not reproduce Table S51's counts: {total} against "
                         f"{ {key: expected[key] for key in total} }")
    for participant, row in counts.iterrows():
        theirs = expected["by_participant"][participant]
        if (int(row["attempts"]), int(row["harm"]), int(row["benefit"])) != (theirs["attempts"], theirs["harm"],
                                                                            theirs["benefit"]):
            raise SystemExit(f"{participant}: the bank's P1 path differs from Table S51's counts")
    return {"p1_path_counts_equal_stored_event_counts": True, **total,
            "participants_compared": int(len(counts))}


def relative_inputs(inputs: dict) -> dict:
    """The corpus inputs of ``free_composition.load_targets`` with each path made relative to the project, so a digest holds no
    machine-specific directory (a path outside the project keeps its file name only)."""
    out = {}
    for name, entry in inputs.items():
        entry = dict(entry)
        if "path" in entry:
            path = Path(entry["path"])
            try:
                entry["path"] = str(path.relative_to(PROJECT))
            except ValueError:
                entry["path"] = path.name
        out[name] = entry
    return out


def paired_bootstrap(columns: dict, n_replicates: int = N_BOOTSTRAP, seed: int = SEED) -> dict:
    """Participant-cluster bootstrap of the mean of each column (one value per participant), on the same draws for every
    column: the draws of ``run_stats.cluster_bootstrap`` on a frame of one row per participant."""
    names = list(columns)
    matrix = np.column_stack([np.asarray(columns[name], dtype=float) for name in names])
    n = len(matrix)
    rng = np.random.default_rng(seed)
    estimates = np.empty((n_replicates, len(names)))
    for r in range(n_replicates):
        estimates[r] = matrix[rng.choice(n, size=n, replace=True)].mean(axis=0)
    out = {}
    for j, name in enumerate(names):
        finite = estimates[np.isfinite(estimates[:, j]), j]
        out[name] = {"estimate": float(np.nanmean(matrix[:, j])), "ci_low": float(np.percentile(finite, 2.5)),
                     "ci_high": float(np.percentile(finite, 97.5)), "bootstrap_replicates": int(len(finite))}
    return out


def summarize(summaries: dict, n_replicates: int) -> dict:
    """Policy means and paired contrasts, participant-weighted, with bootstrap intervals."""
    columns = {}
    for policy in POLICIES:
        table = summaries[policy]
        for metric in METRICS:
            columns[f"{policy}.{metric}"] = table[metric].to_numpy(float)
        if "warning_rate" in table:
            columns[f"{policy}.warning_rate"] = table["warning_rate"].to_numpy(float)
    for a, b in CONTRASTS:
        for metric in METRICS:
            columns[f"{a}-{b}.{metric}"] = summaries[a][metric].to_numpy(float) - summaries[b][metric].to_numpy(float)
    blocks = paired_bootstrap(columns, n_replicates)
    out = {"policies": {p: {} for p in POLICIES}, "contrasts": {f"{a}-{b}": {} for a, b in CONTRASTS}}
    for name, block in blocks.items():
        head, metric = name.split(".", 1)
        (out["contrasts"] if "-" in head else out["policies"])[head][metric] = block
    return out


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--output", type=Path, default=DIGEST)
    parser.add_argument("--projection", choices=nel.PROJECTIONS, default="word_boundary")
    parser.add_argument("--records", type=Path, default=INTERMEDIATE / f"flash_{nel.VARIANT}.parquet")
    parser.add_argument("--corpora", type=Path, default=PROJECT / "data" / "replay_corpora")
    parser.add_argument("--first-character-cache", type=Path, action="append", default=[])
    parser.add_argument("--word-boundary-cache", type=Path, default=None)
    parser.add_argument("--max-attempts", type=int, default=20)
    parser.add_argument("--replicates", type=int, default=N_BOOTSTRAP)
    parser.add_argument("--participants", type=int, default=None, help="not supported: the full cohort is replayed")
    parser.add_argument(OVERRIDE_FLAG, dest="allow_unpinned", action="store_true")
    args = parser.parse_args(argv)
    pinned = require_pinned_environment(allow=args.allow_unpinned)
    threads = {name: os.environ.get(name) for name in ds.BLAS_VARIABLES}
    if any(value != "1" for value in threads.values()):
        raise SystemExit(f"set every BLAS thread variable to 1 before running: {threads}")
    started = time.time()
    from free_composition import CHARACTERS_PER_PARTICIPANT, _assignment_digest, _read_records, _static, assign, load_targets

    from authorship.replay import PriorCache
    from authorship.validity import STATIC_CELLS

    choices_path = nel.CHOICES_DIGESTS["primary"]
    choices_digest = json.loads(choices_path.read_text())
    stored = json.loads(STORED_WARNING.read_text())
    provenance = {**code_provenance(), "environment": {**environment(), "pinned": pinned}, "blas_threads": threads,
                  "inputs_sha256": {p.name: sha256_file(p) for p in (INTERMEDIATE / "selections.parquet", args.records,
                                                                     INTERMEDIATE / "priors.parquet")},
                  "stored_digests_sha256": {STORED_WARNING.name: sha256_file(STORED_WARNING)},
                  "choices_digest": {"file": choices_path.name, "sha256": sha256_file(choices_path)}}
    records = _read_records(args.records)
    static_records = _static(records, STATIC_CELLS)
    static_participants = sorted(static_records[CLUSTER].unique())
    targets, corpus_inputs = load_targets(args.corpora, None, ["conversational"])
    corpus_inputs = relative_inputs(corpus_inputs)
    everyone = sorted(records[CLUSTER].unique())
    assigned = assign("conversational", targets["conversational"], everyone, CHARACTERS_PER_PARTICIPANT)
    messages = [m for m in assigned if m[0] in set(static_participants)]
    lookup, sources = nel.prior_lookup(args.projection, args.first_character_cache, args.word_boundary_cache)
    cache = PriorCache(None, lookup)
    choices = nel.stored_choices(choices_digest, PRIMARY_PRIOR)
    if set(choices["folds"]) != set(static_participants):
        raise SystemExit("the stored choices and the static-collection participants differ")
    prior_frame = full_prior_frame(ds._baseline(), ds._priors_table(), PRIMARY_PRIOR)
    cohort = set(prior_frame[CLUSTER].tolist())
    folds = choices["folds"]
    built = bank_versions(folds, lambda k: {p: choices["by_fold"][k] for p in static_participants}, messages=messages,
                          records=records, static_records=static_records, prior_cache=cache, prior_frame=prior_frame,
                          cohort=cohort, passes=nel.PASSES, max_attempts=args.max_attempts)
    check = check_against_table_s51(built["versions"], folds, stored)
    _log("the bank's attempts on P1's path reproduce the counts of Table S51")
    per_policy: dict = {p: [] for p in POLICIES}
    fold_records = []
    for k in sorted(built["versions"]):
        result = cl.replay_fold(built["versions"][k], folds, k, built["inner"][k])
        for policy, summary in result["summaries"].items():
            per_policy[policy].append(summary)
        fold_records.append(result["record"])
        _log(f"fold {k} replayed: " + ", ".join(
            f"{arm} theta {result['record']['arms'][arm]['theta']}" for arm in result["record"]["arms"]))
    summaries = {policy: pd.concat(parts).sort_index() for policy, parts in per_policy.items()}
    people = list(summaries["P1"].index)
    if any(list(s.index) != people for s in summaries.values()):
        raise SystemExit("the policies' participants differ")
    results = summarize(summaries, args.replicates)
    cap_failures = {policy: int(round(float(((1 - s["delivered_accuracy"]) * s["characters"]).sum())))
                    for policy, s in summaries.items()}
    digest = {
        "description": "Closed-loop replay of language-prior stopping, the agreement accelerator with the neural fallback, "
                       "a conventional warning policy and the same policy with NCF features in simulated conversational "
                       "spelling (reference prior, word-boundary projection, SWLDA, immediate correction, keyed draws)",
        **provenance,
        "setting": {"projection": args.projection, "passes": list(nel.PASSES), "max_attempts": args.max_attempts,
                    "n_participants": len(people), "n_messages": len(messages),
                    "n_characters_per_participant_and_pass": {p: int(summaries["P1"].loc[p, "characters"]) // len(nel.PASSES)
                                                              for p in people},
                    "context_after_a_cap_failure": "the correct prefix (bridge setting)",
                    "bootstrap_replicates": args.replicates, "corpus_inputs": corpus_inputs, "prior_caches": sources},
        "definitions": {
            "delivered_accuracy": "share of characters delivered as the target character after the attempts the policy made "
                                  "(a character still wrong at the cap is delivered wrong)",
            "accuracy_per_attempt": "characters delivered right divided by attempts",
            "flashes_per_attempt": "flashes of all attempts divided by attempts",
            "seconds_per_character": "per character, the pause of 3.5 s plus 0.25 s per flash for every attempt and for every "
                                     "backspace selection (one after each wrong attempt that is followed by another, as long "
                                     "as the attempt it corrects)",
            "exact_message_rate": "share of messages (a message of one pass) delivered without a wrong character",
            "warning_rate": "warned attempts divided by attempts on the policy's path",
            "weighting": "each statistic is a mean over participants of the participant's own ratio; passes pool within a participant",
            "warning_features": "the features of early_warning without the means over the previous three attempts "
                                f"({', '.join(cl.HISTORY_COLUMNS)}), which depend on a policy's own earlier path",
            "threshold_rule": "highest participant-mean accuracy per attempt among the candidates "
                              f"{list(cl.CANDIDATES)} whose participant-mean flashes per attempt do not exceed the training "
                              "participants' own under the agreement accelerator; ties to fewer flashes, then fewer warned attempts",
            "training_attempts": "the training participants' attempts on language-prior stopping's own path, as Table S51",
        },
        "results": results,
        "cap_failures_characters": cap_failures,
        "fold_choices": fold_records,
        "checks": check,
        "seconds": round(time.time() - started, 1),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(_json_safe(digest), indent=1, allow_nan=False) + "\n")
    _log(f"wrote {args.output} ({digest['seconds']} s)")
    if args.output.resolve() == DIGEST.resolve():
        shutil.copyfile(args.output, RESULTS_DIGEST)
        _log(f"copied to {RESULTS_DIGEST}")


if __name__ == "__main__":
    main()
