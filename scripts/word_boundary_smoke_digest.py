"""Digest of the word-boundary smoke check of the reference prior, built from stored outputs only.

The smoke check (``scripts/remote/word_boundary_smoke.py``, run once on the GPU host with
Qwen2.5-32B in float16 on the GPU) scored, under the word-boundary-aware projection
(``priors.word_boundary_prior``), 40 conversational contexts ending in a space and 20 contexts not
ending in a space, sampled with a seeded generator from the stored closed-loop replay (its prior
cache and its rows), and checked the tokenizer. Its output holds the summary counts, the tokenizer
checks, the comparison of the 20 contexts with the cache and the top three symbols of 8 of the 40
contexts; it does not hold the boundary-aware prior of each context, and this script never runs the
model.

This script rebuilds the same samples from the same stored files (same generator, seed and order),
checks that they reproduce what the smoke output recorded about them (the 8 contexts and targets it
printed and every count it computed from the stored priors), and writes, per context, the rank of
the space, the rank of the target and the target's probability under the replay's own (prefix-locked)
scoring, read from the stored cache. The boundary-aware values per context are missing unless the
smoke output stored them (top three symbols of 8 contexts).

Example (GPU host, staged code folder, pinned environment; RUN is the run folder):

    python scripts/word_boundary_smoke_digest.py \\
        --smoke-json $RUN/out/fcw/smoke_wb.json --smoke-script $RUN/out/fcw/smoke_wb.py \\
        --cache $RUN/out/fc/cells/prior_cache__Qwen_Qwen2.5-32B.parquet \\
        --cache $RUN/out/fc/cells_secondary/prior_cache__Qwen_Qwen2.5-32B.parquet \\
        --rows $RUN/out/fc/cells/rows__conversational__Qwen_Qwen2.5-32B__swlda8__fixed__none__pass00.parquet \\
        --smoke-code-sha 97ff884a89e6bcf5922173c9440fad596b714d89 --digest output/word_boundary_smoke_digest.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))

from authorship.grid import SYMBOLS, symbol_index  # noqa: E402
from authorship.provenance import code_provenance, environment, sha256_file  # noqa: E402

SMOKE_SEED = 1
N_TOKENIZER_SAMPLE = 500
N_NOT_ENDING_IN_SPACE = 20
N_ENDING_IN_SPACE = 40
SPACE = symbol_index(" ")
MODEL = "Qwen/Qwen2.5-32B"
REVISION = "1818d35814b8319459f4bd55ed1ac8709630f003"

DEFINITIONS = {
    "smoke_check": (
        "a check of the word-boundary-aware projection on a sample of contexts, not the closed-loop replay: the "
        "contexts and the speller's emissions are those of the stored replay under the primary projection, and "
        "nothing downstream of the prior (fusion, emissions, accuracy) was recomputed"
    ),
    "primary": "the replay's own prefix-locked scoring of the context as it stands (trailing space included), read from the stored prior cache",
    "word_boundary_aware": (
        "the context scored without its one trailing space, only tokens beginning with a space projected onto the "
        "character after it, the bare space token read one token ahead, renormalised over the 36 symbols"
    ),
    "rank": "1 + the number of symbols with a higher probability (ties share a rank)",
    "target_probability": "raw prior probability of the intended character, before the held-out prior temperature (which leaves ranks unchanged)",
    "after_space_sample": (
        "40 distinct contexts drawn without replacement (numpy default_rng(1), after the draws of the tokenizer and "
        "unchanged-scoring samples) from the contexts ending in a space whose text equals the message prefix "
        "(context_correct), first occurrence of each context, in the rows of the conversational targets under no "
        "correction, pass 0, reference prior with the headline decoder"
    ),
    "not_ending_in_space_sample": (
        "20 contexts drawn without replacement (the same generator, after the 500 contexts of the tokenizer check) "
        "from the sorted contexts not ending in a space of the merged stored prior caches; each was scored afresh "
        "by the word-boundary-aware scorer and compared with the cache"
    ),
    "tokenizer_check": (
        "for 500 contexts drawn first from the same sorted list, and k = 1, 2, 3 trailing spaces: the encoding of "
        "context + k spaces + word starts with the encoding of context + (k - 1) spaces, followed by a token "
        "beginning with a space and the word's first letter (words hello, the, x), or by the bare space token and "
        "the digit (word 5); counts of 500"
    ),
    "per_context_word_boundary_aware": (
        "the smoke output stored no boundary-aware prior per context: target_probability, target_rank and "
        "space_rank are missing (null); top3_stored holds the three most probable symbols for the 8 contexts it "
        "printed, null for the others"
    ),
}


def rank(vector: np.ndarray, index: int) -> int:
    """1 + the number of symbols with a strictly higher probability than ``index``."""
    vector = np.asarray(vector, dtype=float)
    return int((vector > vector[int(index)]).sum()) + 1


def smoke_samples(cache: Dict[str, np.ndarray], rows: pd.DataFrame, seed: int = SMOKE_SEED) -> Tuple[List[str], List[str], pd.DataFrame]:
    """The smoke check's three samples, drawn in its order from one generator: the tokenizer
    contexts, the contexts not ending in a space and the (context, target) pairs ending in a space."""
    plain = sorted(context for context in cache if not context.endswith(" "))
    rng = np.random.default_rng(seed)
    tokenizer_sample = [plain[int(k)] for k in rng.choice(len(plain), size=N_TOKENIZER_SAMPLE, replace=False)]
    unchanged = [plain[int(k)] for k in rng.choice(len(plain), size=N_NOT_ENDING_IN_SPACE, replace=False)]
    pairs = rows[rows["context"].str.endswith(" ") & rows["context_correct"]].drop_duplicates("context")
    pairs = pairs.iloc[rng.choice(len(pairs), size=N_ENDING_IN_SPACE, replace=False)]
    return tokenizer_sample, unchanged, pairs


def _refuse(what: str) -> None:
    raise SystemExit(f"the rebuilt sample does not reproduce the stored smoke output: {what}")


def build(smoke: dict, cache: Dict[str, np.ndarray], rows: pd.DataFrame) -> dict:
    """The digest body from the stored smoke output, the stored prior cache and the stored rows."""
    _, unchanged, pairs = smoke_samples(cache, rows)
    after = smoke["after_space"]
    if int(after["n"]) != len(pairs):
        _refuse(f"{after['n']} contexts stored, {len(pairs)} rebuilt")
    contexts = pairs["context"].tolist()
    targets = pairs["target"].tolist()
    examples = after.get("examples") or []
    for k, example in enumerate(examples):
        if example["context"] != contexts[k][-30:] or example["target"] != targets[k]:
            _refuse(f"context {k} is {contexts[k][-30:]!r}/{targets[k]!r}, stored {example['context']!r}/{example['target']!r}")
        if example.get("primary_top") is not None and example["primary_top"] != SYMBOLS[int(np.argmax(cache[contexts[k]]))]:
            _refuse(f"context {k}: top symbol under the primary scoring")
    primary = np.stack([np.asarray(cache[context], dtype=float) for context in contexts])
    target_index = np.array([symbol_index(target) for target in targets])
    target_probability = primary[np.arange(len(targets)), target_index]
    recomputed = {
        "space_top_primary": int((primary.argmax(axis=1) == SPACE).sum()),
        "target_top_primary": int((primary.argmax(axis=1) == target_index).sum()),
        "median_target_probability_primary": float(np.median(target_probability)),
    }
    for key, value in recomputed.items():
        if after[key] != value:
            _refuse(f"{key} is {value}, stored {after[key]}")

    per_context = []
    for k, (context, target) in enumerate(zip(contexts, targets)):
        vector = primary[k]
        stored_top3 = examples[k]["word_boundary_top3"] if k < len(examples) else None
        per_context.append(
            {
                "context": context,
                "target": target,
                "primary": {
                    "space_rank": rank(vector, SPACE),
                    "target_rank": rank(vector, symbol_index(target)),
                    "target_probability": float(vector[symbol_index(target)]),
                    "top_symbol": SYMBOLS[int(np.argmax(vector))],
                },
                "word_boundary_aware": {
                    "space_rank": None,
                    "target_rank": None,
                    "target_probability": None,
                    "top3_stored": list(stored_top3) if stored_top3 is not None else None,
                },
            }
        )
    plain = smoke["plain"]
    return {
        "definitions": DEFINITIONS,
        "summary": {
            "space_ranked_first": {"n": len(contexts), "primary": after["space_top_primary"], "word_boundary_aware": after["space_top_word_boundary"]},
            "target_ranked_first": {"n": len(contexts), "primary": after["target_top_primary"], "word_boundary_aware": after["target_top_word_boundary"]},
            "median_target_probability": {
                "n": len(contexts),
                "primary": after["median_target_probability_primary"],
                "word_boundary_aware": after["median_target_probability_word_boundary"],
            },
            "median_space_probability_word_boundary_aware": after.get("space_mass_word_boundary_median"),
            "not_ending_in_space_identical": {"n": int(plain["n"]), "identical": int(plain["identical"]), "max_abs_difference": plain["max_abs_difference"]},
        },
        "after_space": {
            "n": len(contexts),
            "contexts": per_context,
            "row_sums_word_boundary_aware": after.get("sums"),
            "seconds_per_context": after.get("seconds_per_context"),
        },
        "not_ending_in_space": {
            "n": int(plain["n"]),
            "n_identical": int(plain["identical"]),
            "max_abs_difference": plain["max_abs_difference"],
            "seconds_per_context": plain.get("seconds_per_context"),
            "contexts": unchanged,
        },
        "tokenizer": {
            **smoke.get("tokenizer", {}),
            "canonical_next_token_checks_of_500": smoke.get("canonical_next_token_checks_of_500"),
        },
        "values_from_stored_outputs": True,
    }


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--smoke-json", type=Path, required=True)
    parser.add_argument("--smoke-script", type=Path, required=True)
    parser.add_argument("--cache", type=Path, action="append", required=True, help="stored prior caches, in the smoke's order")
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--smoke-code-sha", required=True, help="commit of the staged code the smoke ran with")
    parser.add_argument("--digest", type=Path, required=True)
    arguments = parser.parse_args(argv)

    from free_composition import load_prior_cache, now_eastern, reference_prior_meta

    meta = reference_prior_meta(MODEL, REVISION, "mps", "float16")
    cache: Dict[str, np.ndarray] = {}
    for path in arguments.cache:
        cache.update(load_prior_cache(path, meta))
    rows = pd.read_parquet(arguments.rows, columns=["context", "target", "context_correct"])
    smoke = json.loads(arguments.smoke_json.read_text(encoding="utf-8"))
    committed = PROJECT / "scripts" / "remote" / "word_boundary_smoke.py"
    if sha256_file(arguments.smoke_script) != sha256_file(committed):
        raise SystemExit(f"{arguments.smoke_script} is not the committed {committed.name}")
    body = build(smoke, cache, rows)

    from importlib import metadata

    digest = {
        **code_provenance(),
        "environment": environment(),
        "created": now_eastern(),
        "model": {"name": MODEL, "revision": REVISION, "device": "mps", "dtype": "float16"},
        "smoke_run": {
            "script": "scripts/remote/word_boundary_smoke.py",
            "script_sha256": sha256_file(arguments.smoke_script),
            "staged_code_sha": arguments.smoke_code_sha,
            "output_sha256": sha256_file(arguments.smoke_json),
            "ran_eastern": "2026-12-13 21:53 to about 22:03 EST",
            "environment": "the pinned environment of this digest's build",
            "torch": metadata.version("torch"),
            "transformers": metadata.version("transformers"),
        },
        "inputs": {
            "prior_caches": [{"file": path.name, "folder": path.parent.name, "sha256": sha256_file(path)} for path in arguments.cache],
            "rows": {"file": arguments.rows.name, "sha256": sha256_file(arguments.rows)},
        },
        **body,
    }
    arguments.digest.parent.mkdir(parents=True, exist_ok=True)
    arguments.digest.write_text(json.dumps(_jsonable(digest), indent=1, allow_nan=False) + "\n", encoding="utf-8")
    print(f"wrote {arguments.digest}")


if __name__ == "__main__":
    main()
