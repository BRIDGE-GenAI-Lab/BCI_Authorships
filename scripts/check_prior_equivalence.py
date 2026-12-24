"""Check that the reference language-model prior scored on the GPU host matches the stored
priors table.

Two steps, both cheap, both run from the staged folder on the GPU host:

1. ``sample``: draw 200 of the distinct contexts stored for the model (seed 0) and write them
   as a JSON list, the input of ``scripts/remote/score_contexts.py``.
2. ``compare``: read one or more scored files (output of ``score_contexts.py``) and compare
   them with the stored ``p_lm`` rows of the same contexts. The metrics are those of the
   precision statement in the supplement (Note S1.3): agreement of the top-ranked symbol,
   mean absolute difference across the alphabet, and mean divergence in bits, plus the maximum
   absolute difference of any single symbol. The scored contexts must be exactly the sample
   and every scored row must sum to 1. ``--primary-dtype`` (default float16, the precision used
   for scoring new contexts) selects which scored file is reported as ``primary_run``; the
   comparison stops if no scored file has that dtype. Results go to
   ``output/prior_equivalence.json``.

Usage:

    python scripts/check_prior_equivalence.py sample --out out/contexts_equivalence.json
    python scripts/check_prior_equivalence.py compare --scored out/scored_float16.parquet \
        [--scored out/scored_bfloat16.parquet ...] --primary-dtype float16 \
        --out output/prior_equivalence.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from authorship.grid import SYMBOLS  # noqa: E402

MODEL = "Qwen/Qwen2.5-32B"
STORED = PROJECT / "output" / "intermediate" / "priors.parquet"
OUTPUT = PROJECT / "output" / "prior_equivalence.json"
SAMPLE_SIZE = 200
SAMPLE_SEED = 0
KL_FLOOR = 1e-12
SUM_TOLERANCE = 1e-5
PRIMARY_DTYPE = "float16"


def _stored_rows(stored: pd.DataFrame, model: str) -> pd.DataFrame:
    rows = stored[stored["prior_model"] == model]
    if rows.empty:
        raise ValueError(f"no stored rows for {model}")
    if rows["context_prefix"].duplicated().any():
        raise ValueError(f"stored contexts for {model} are not distinct")
    return rows


def sample_contexts(
    stored: pd.DataFrame, model: str = MODEL, n: int = SAMPLE_SIZE, seed: int = SAMPLE_SEED
) -> List[str]:
    """``n`` of the model's distinct stored contexts, drawn without replacement.

    The contexts are sorted first, so the draw depends only on the set of contexts and the
    seed, not on the row order of the table.
    """
    contexts = sorted(_stored_rows(stored, model)["context_prefix"].tolist())
    if n > len(contexts):
        raise ValueError(f"{n} contexts requested; only {len(contexts)} stored for {model}")
    rng = np.random.default_rng(seed)
    return [contexts[int(i)] for i in rng.choice(len(contexts), size=n, replace=False)]


def wilson_interval(successes: int, n: int, z: float = 1.959964) -> Tuple[float, float]:
    """Wilson 95% interval for a proportion."""
    if n <= 0:
        raise ValueError("n must be positive")
    p = successes / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def _matrix(frame: pd.DataFrame) -> np.ndarray:
    matrix = np.stack(frame["p_lm"].map(np.asarray).to_numpy()).astype(float)
    if matrix.shape[1] != len(SYMBOLS):
        raise ValueError(f"expected {len(SYMBOLS)} symbols, found {matrix.shape[1]}")
    if not np.isfinite(matrix).all():
        raise ValueError("non-finite prior values; a missing value is not agreement")
    return matrix


def compare_scored(stored: pd.DataFrame, scored: pd.DataFrame, model: str = MODEL) -> dict:
    """Compare freshly scored priors with the stored rows of the same contexts."""
    stored_rows = _stored_rows(stored, model).set_index("context_prefix")
    scored_rows = scored.drop_duplicates("context_prefix").set_index("context_prefix")
    missing = [c for c in scored_rows.index if c not in stored_rows.index]
    if missing:
        raise ValueError(f"{len(missing)} scored contexts are not in the stored table: {missing[:3]!r}")
    contexts = list(scored_rows.index)
    old = _matrix(stored_rows.loc[contexts])
    new = _matrix(scored_rows.loc[contexts])
    if not np.allclose(new.sum(axis=1), 1.0, atol=SUM_TOLERANCE):
        raise ValueError("scored rows do not sum to 1")

    absolute = np.abs(old - new)
    old_top, new_top = old.argmax(axis=1), new.argmax(axis=1)
    agree = old_top == new_top
    kl_bits = (
        old * (np.log2(np.maximum(old, KL_FLOOR)) - np.log2(np.maximum(new, KL_FLOOR)))
    ).sum(axis=1)
    low, high = wilson_interval(int(agree.sum()), len(contexts))

    disagreements = []
    for position in np.flatnonzero(~agree):
        ordered = np.sort(old[position])[::-1]
        disagreements.append(
            {
                "context": contexts[position],
                "stored_top": SYMBOLS[int(old_top[position])],
                "scored_top": SYMBOLS[int(new_top[position])],
                "stored_p_top": float(ordered[0]),
                "stored_top_two_gap": float(ordered[0] - ordered[1]),
                "stored_p_of_scored_top": float(old[position, new_top[position]]),
                "scored_p_of_scored_top": float(new[position, new_top[position]]),
                "max_abs_diff_in_context": float(absolute[position].max()),
            }
        )
    return {
        "n_contexts": len(contexts),
        "top_symbol_agreement": float(agree.mean()),
        "top_symbol_agreement_ci95": [low, high],
        "top_symbol_disagreements": int((~agree).sum()),
        "mean_abs_diff": float(absolute.mean()),
        "max_abs_diff": float(absolute.max()),
        "p99_abs_diff": float(np.quantile(absolute, 0.99)),
        "mean_l1": float(absolute.sum(axis=1).mean()),
        "mean_kl_bits": float(kl_bits.mean()),
        "max_kl_bits": float(kl_bits.max()),
        "disagreements": disagreements,
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


REQUIRED_METADATA = ("dtype", "device", "resolved_commit")


def _scored_metadata(path: Path) -> dict:
    """The ``score_contexts`` metadata of a scored file; a clear error if it has none."""
    import pyarrow.parquet as pq

    raw = (pq.read_schema(path).metadata or {}).get(b"score_contexts")
    if not raw:
        raise ValueError(
            f"{path}: no 'score_contexts' metadata; the file was not written by "
            "scripts/remote/score_contexts.py"
        )
    metadata = json.loads(raw)
    missing = [key for key in REQUIRED_METADATA if not metadata.get(key)]
    if missing:
        raise ValueError(f"{path}: 'score_contexts' metadata lacks {', '.join(missing)}")
    return metadata


def _code_commit(root: Path) -> str:
    """The commit of the code that ran: ``STAGED_SHA`` where the code was staged, otherwise
    the checkout's HEAD."""
    marker = root / "STAGED_SHA"
    if marker.exists():
        return marker.read_text().strip()
    try:
        head = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
        return head.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def command_sample(arguments: argparse.Namespace) -> None:
    stored = pd.read_parquet(arguments.stored, columns=["prior_model", "context_prefix"])
    contexts = sample_contexts(stored, arguments.model, arguments.n, arguments.seed)
    arguments.out.parent.mkdir(parents=True, exist_ok=True)
    arguments.out.write_text(json.dumps(contexts), encoding="utf-8")
    print(f"wrote {len(contexts)} contexts to {arguments.out}")


def _check_sample(scored: pd.DataFrame, expected: set, path: Path) -> None:
    """The scored contexts must be exactly the sampled set, each scored once."""
    contexts = scored["context_prefix"].tolist()
    if len(contexts) != len(set(contexts)):
        raise ValueError(f"{path}: a context is scored more than once")
    if set(contexts) != expected:
        raise ValueError(
            f"{path}: scored contexts are not the sample "
            f"({len(set(contexts) - expected)} extra, {len(expected - set(contexts))} missing)"
        )


def command_compare(arguments: argparse.Namespace) -> None:
    stored = pd.read_parquet(arguments.stored)
    stored_rows = _stored_rows(stored, arguments.model)
    expected = set(sample_contexts(stored, arguments.model, arguments.n, arguments.seed))
    runs = []
    for path in arguments.scored:
        metadata = _scored_metadata(path)
        scored = pd.read_parquet(path)
        if set(scored["prior_model"]) != {arguments.model}:
            raise ValueError(f"{path}: scored model differs from {arguments.model}")
        _check_sample(scored, expected, path)
        result = compare_scored(stored, scored, arguments.model)
        runs.append(
            {
                "scored_file": Path(path).name,
                "scored_file_sha256": _sha256(path),
                "dtype": metadata["dtype"],
                "device": metadata["device"],
                "resolved_commit": metadata["resolved_commit"],
                "requested_revision": metadata.get("requested_revision"),
                "environment": metadata.get("environment"),
                "scored_at_eastern": metadata.get("scored_at_eastern"),
                "score_seconds": metadata.get("score_seconds"),
                **result,
            }
        )
    primary = [run for run in runs if run["dtype"] == arguments.primary_dtype]
    if len(primary) != 1:
        raise ValueError(
            f"expected exactly one scored file with dtype {arguments.primary_dtype}; found "
            f"{len(primary)} among {[run['dtype'] for run in runs]}"
        )
    primary = primary[0]
    commits = {run["resolved_commit"] for run in runs}
    report = {
        "model": arguments.model,
        "resolved_commit": sorted(commits)[0] if len(commits) == 1 else sorted(commits),
        "stored_table": {
            "file": Path(arguments.stored).name,
            "sha256": _sha256(arguments.stored),
            "n_contexts_for_model": int(len(stored_rows)),
            "checkpoint_revision": sorted(map(str, stored_rows["checkpoint_revision"].unique()))
            if "checkpoint_revision" in stored_rows
            else None,
            "tokenizer_revision": sorted(map(str, stored_rows["tokenizer_revision"].unique()))
            if "tokenizer_revision" in stored_rows
            else None,
        },
        "primary_run": {
            key: primary[key]
            for key in (
                "dtype",
                "device",
                "n_contexts",
                "top_symbol_agreement",
                "top_symbol_agreement_ci95",
                "top_symbol_disagreements",
                "max_abs_diff",
                "mean_abs_diff",
                "mean_kl_bits",
            )
        },
        "sample": {"n": arguments.n, "seed": arguments.seed, "drawn_from": "distinct stored contexts, sorted"},
        "runs": runs,
        "code": {
            "commit": _code_commit(PROJECT),
            "check_prior_equivalence_sha256": _sha256(Path(__file__)),
        },
    }
    arguments.out.parent.mkdir(parents=True, exist_ok=True)
    arguments.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for run in runs:
        print(
            f"{run['dtype']} on {run['device']}{' (primary)' if run is primary else ''}: top-symbol agreement "
            f"{run['top_symbol_agreement']:.4f} ({run['n_contexts'] - run['top_symbol_disagreements']}/"
            f"{run['n_contexts']}), max abs diff {run['max_abs_diff']:.2e}, "
            f"mean abs diff {run['mean_abs_diff']:.2e}, mean KL {run['mean_kl_bits']:.2e} bits"
        )
    print(f"wrote {arguments.out}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("sample", "compare"):
        command = sub.add_parser(name)
        command.add_argument("--stored", type=Path, default=STORED)
        command.add_argument("--model", default=MODEL)
        command.add_argument("--n", type=int, default=SAMPLE_SIZE)
        command.add_argument("--seed", type=int, default=SAMPLE_SEED)
        command.add_argument("--out", type=Path, default=None)
        if name == "compare":
            command.add_argument("--scored", type=Path, action="append", required=True)
            command.add_argument(
                "--primary-dtype",
                default=PRIMARY_DTYPE,
                help="dtype of the scored file reported as primary_run (default float16)",
            )
    return parser


def main() -> None:
    arguments = build_parser().parse_args()
    if arguments.command == "sample":
        arguments.out = arguments.out or PROJECT / "output" / "contexts_equivalence.json"
        command_sample(arguments)
    else:
        arguments.out = arguments.out or OUTPUT
        command_compare(arguments)


if __name__ == "__main__":
    main()
