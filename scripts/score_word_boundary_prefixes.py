"""Word-boundary-aware reference prior for every correct conversational prefix that ends in a space.

The conversational messages of the closed-loop replay (the same assignment of messages to the
participants of the flash records) are expanded into every prefix the speller's text passes through
when every character is right (``text[:i]`` for each position i). Each distinct prefix that ends in a
space is scored with ``priors.word_boundary_prior`` (Qwen2.5-32B at the pinned revision, float16 on
the GPU, the prefix-locked scorer with one trailing space removed and space-led tokens projected),
written in the prior-cache format of the replay (``free_composition.save_prior_cache``) with the
prior meta naming the rule, checkpointed every 600 s and resumable. Every correct prefix, ending in a
space or not, is also looked up in the replay's first-character prior caches; the ones they lack are
listed and scored, in the same session from the same loaded model, under the first-character
projection (the replay's standard scorer, ``TransformerPrior.first_character_prior``) into
``prior_cache_fc_missing.parquet`` with the standard prior meta. A prefix that does not end in a space
has one value under both projections (the word-boundary-aware scorer passes it to the same
prefix-locked call), so those scores serve both and are not scored twice. A JSON report and a ``DONE``
marker are written last.

Example (GPU host, staged code folder, pinned environment, BLAS threads 1; RUN is the run folder and PY the
interpreter of the pinned environment):

    caffeinate -ims nice -n 19 $PY scripts/score_word_boundary_prefixes.py \\
        --decoder-records output/intermediate/flash_swlda8.parquet --corpora data/replay_corpora \\
        --expect-assignment-sha256 5704eef7a09a5c5cb06b9710f743bd96d9637a6e762e83bc38534eeaa57a7dfc \\
        --primary-cache $RUN/out/fc/cells/prior_cache__Qwen_Qwen2.5-32B.parquet \\
        --primary-cache $RUN/out/fc/cells_secondary/prior_cache__Qwen_Qwen2.5-32B.parquet \\
        --revision 1818d35814b8319459f4bd55ed1ac8709630f003 --out-dir $RUN/out/g1
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))

from authorship.provenance import head_commit, sha256_file  # noqa: E402
from authorship.replay import CLUSTER, PriorCache  # noqa: E402
from free_composition import (  # noqa: E402
    CHARACTERS_PER_PARTICIPANT,
    _assignment_digest,
    assign,
    load_prior_cache,
    load_targets,
    now_eastern,
    reference_prior_meta,
    save_prior_cache,
)

TARGET_SET = "conversational"
CACHE_NAME = "prior_cache_wb.parquet"
MISSING_CACHE_NAME = "prior_cache_fc_missing.parquet"
CHECKPOINT_SECONDS = 600


def correct_prefixes(texts: Sequence[str]) -> List[str]:
    """Distinct prefixes ``text[:i]`` (i < len(text)) of every text, in first-seen order: the contexts
    the prior sees when every character so far was typed right."""
    seen: Dict[str, None] = {}
    for text in texts:
        for position in range(len(text)):
            seen.setdefault(text[:position], None)
    return list(seen)


def ending_in_space(prefixes: Sequence[str]) -> List[str]:
    return [prefix for prefix in prefixes if prefix.endswith(" ")]


def missing_from(prefixes: Sequence[str], cache) -> dict:
    """The prefixes a first-character cache lacks, split by whether they end in a space."""
    missing = [prefix for prefix in prefixes if prefix not in cache]
    spaced = sum(prefix.endswith(" ") for prefix in missing)
    return {
        "n": len(missing),
        "n_ending_in_space": int(spaced),
        "n_not_ending_in_space": int(len(missing) - spaced),
        "contexts": missing,
    }


def score_into_cache(
    contexts: Sequence[str],
    prior_fn: Callable,
    path: Path,
    meta: dict,
    checkpoint_seconds: float = CHECKPOINT_SECONDS,
    clock: Callable[[], float] = time.time,
) -> int:
    """Score the contexts ``path`` does not hold yet, one at a time, saving the cache every
    ``checkpoint_seconds`` and at the end; returns how many were scored now. A stored cache scored
    with another prior meta is refused (``load_prior_cache``)."""
    path = Path(path)
    cache = PriorCache(lambda batch: np.asarray(prior_fn(batch), dtype=float), initial=load_prior_cache(path, meta))
    todo = [context for context in dict.fromkeys(contexts) if context not in cache.cache]
    last = clock()
    for context in todo:
        cache([context])
        if clock() - last > checkpoint_seconds:
            save_prior_cache(path, cache, meta)
            last = clock()
    save_prior_cache(path, cache, meta)
    return len(todo)


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--decoder-records", type=Path, required=True, help="flash records naming the replay's participants")
    parser.add_argument("--corpora", type=Path, default=PROJECT / "data" / "replay_corpora")
    parser.add_argument("--characters-per-participant", type=int, default=CHARACTERS_PER_PARTICIPANT)
    parser.add_argument("--expect-assignment-sha256", help="refuse unless the rebuilt assignment has this SHA-256")
    parser.add_argument("--primary-cache", type=Path, action="append", default=[], help="first-character prior caches")
    parser.add_argument("--model", default="Qwen/Qwen2.5-32B")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--out-dir", type=Path, required=True)
    arguments = parser.parse_args(argv)
    started = time.time()
    started_eastern = now_eastern()

    targets, inputs = load_targets(arguments.corpora, None, [TARGET_SET])
    participants = sorted(pd.read_parquet(arguments.decoder_records, columns=[CLUSTER])[CLUSTER].unique())
    assigned = assign(TARGET_SET, targets[TARGET_SET], participants, arguments.characters_per_participant)
    assignment_sha = _assignment_digest(assigned)
    if arguments.expect_assignment_sha256 and assignment_sha != arguments.expect_assignment_sha256:
        raise SystemExit(f"the rebuilt assignment has SHA-256 {assignment_sha}, not {arguments.expect_assignment_sha256}")
    texts = [text for _, _, text in assigned]
    prefixes = correct_prefixes(texts)
    spaced = ending_in_space(prefixes)

    primary_meta = {"prior": arguments.model, "checkpoint_revision": arguments.revision,
                    "device": arguments.device, "dtype": arguments.dtype}
    primary: Dict[str, np.ndarray] = {}
    for path in arguments.primary_cache:
        primary.update(load_prior_cache(path, primary_meta))
    misses = missing_from(prefixes, primary)
    print(f"[{now_eastern()}] {len(texts)} messages, {len(prefixes)} correct prefixes, {len(spaced)} ending in a space; "
          f"{misses['n']} not in the first-character caches", flush=True)

    out_dir = arguments.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    loaded = time.time()
    from remote.score_contexts import resolve_snapshot

    from authorship.priors import TransformerPrior

    folder, commit = resolve_snapshot(arguments.model, arguments.revision)
    if commit != arguments.revision:
        raise SystemExit(f"{arguments.model}@{arguments.revision} resolves to {commit}")
    scorer = TransformerPrior(folder, device=arguments.device, dtype=arguments.dtype, word_boundary_aware=True)
    meta = reference_prior_meta(arguments.model, commit, arguments.device, arguments.dtype, True)
    standard_meta = reference_prior_meta(arguments.model, commit, arguments.device, arguments.dtype)
    if standard_meta != primary_meta:
        raise SystemExit(f"standard meta {standard_meta} differs from the first-character caches' {primary_meta}")
    load_seconds = time.time() - loaded
    print(f"[{now_eastern()}] model ready in {load_seconds:.0f} s", flush=True)
    scoring = time.time()
    scored = score_into_cache(spaced, scorer.priors, out_dir / CACHE_NAME, meta)
    score_seconds = time.time() - scoring
    stored = load_prior_cache(out_dir / CACHE_NAME, meta)
    if set(spaced) - set(stored):
        raise SystemExit("the cache lacks prefixes it should hold")
    print(f"[{now_eastern()}] word-boundary: {scored} contexts in {score_seconds:.0f} s", flush=True)
    scoring = time.time()
    first_character = lambda batch: np.stack([scorer.first_character_prior(context) for context in batch])  # noqa: E731
    scored_missing = score_into_cache(misses["contexts"], first_character, out_dir / MISSING_CACHE_NAME, standard_meta)
    missing_seconds = time.time() - scoring
    stored_missing = load_prior_cache(out_dir / MISSING_CACHE_NAME, standard_meta)
    if set(misses["contexts"]) - set(stored_missing):
        raise SystemExit("the first-character cache of the missing prefixes lacks some of them")
    print(f"[{now_eastern()}] first-character, missing prefixes: {scored_missing} contexts in {missing_seconds:.0f} s", flush=True)
    report = {
        "code_sha": head_commit(),
        "started": started_eastern,
        "finished": now_eastern(),
        "prior_meta": meta,
        "target_set": TARGET_SET,
        "assignment_sha256": assignment_sha,
        "n_participants": len(participants),
        "n_messages": len(texts),
        "n_distinct_messages": len(set(texts)),
        "n_correct_prefixes": len(prefixes),
        "n_ending_in_space": len(spaced),
        "n_ending_in_two_or_more_spaces": sum(prefix.endswith("  ") for prefix in spaced),
        "n_scored_this_run": scored,
        "n_in_cache": len(stored),
        "load_seconds": round(load_seconds, 1),
        "score_seconds_this_run": round(score_seconds, 1),
        "seconds_per_context_this_run": round(score_seconds / scored, 3) if scored else None,
        "first_character_missing": {
            "cache": {"file": MISSING_CACHE_NAME, "sha256": sha256_file(out_dir / MISSING_CACHE_NAME)},
            "prior_meta": standard_meta,
            "n_contexts": len(misses["contexts"]),
            "n_ending_in_space": misses["n_ending_in_space"],
            "n_not_ending_in_space": misses["n_not_ending_in_space"],
            "n_scored_this_run": scored_missing,
            "score_seconds_this_run": round(missing_seconds, 1),
            "scorer": "TransformerPrior.first_character_prior: prefix_locked_prior on the context as it stands",
            "not_ending_in_space_serve_both_projections": (
                "the word-boundary-aware scorer passes a context that does not end in a space to the same "
                "prefix-locked call (20/20 bitwise identical in the smoke check), so these scores are the "
                "word-boundary-aware prior too and were not scored twice"
            ),
        },
        "wall_seconds": round(time.time() - started, 1),
        "first_character_caches": [{"file": path.name, "folder": path.parent.name, "sha256": sha256_file(path)}
                                   for path in arguments.primary_cache],
        "missing_from_first_character_caches": misses,
        "inputs": inputs,
        "cache": {"file": CACHE_NAME, "sha256": sha256_file(out_dir / CACHE_NAME)},
    }
    (out_dir / "g1_report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    (out_dir / "DONE_G1").write_text(report["finished"] + "\n", encoding="utf-8")
    print(f"[{now_eastern()}] scored {scored} contexts in {score_seconds:.0f} s; DONE_G1 written", flush=True)


if __name__ == "__main__":
    main()
