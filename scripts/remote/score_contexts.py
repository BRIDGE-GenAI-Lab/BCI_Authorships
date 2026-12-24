"""Score the next-symbol prior of one language model for a list of contexts.

Runs on the GPU host (Apple GPU, ``--device mps``) with the pinned environment. Uses
``authorship.priors.TransformerPrior.priors``, the prefix-locked scorer: each context is
tokenized once, one forward pass gives the next-token distribution, and its mass is
marginalized onto the 36 grid symbols by each token's first character.

The checkpoint is pinned by commit: ``--revision`` (a branch name such as ``main`` or a
commit hash) is resolved to the commit hash, the snapshot of that commit is the only thing
loaded, and the hash is written to the output (columns ``checkpoint_revision`` and
``tokenizer_revision`` and the parquet metadata key ``score_contexts``), so a later reader can
tell exactly which weights produced the numbers.

Contexts are given as a JSON list of strings, a parquet file with a ``context_prefix``
column, or a text file with one context per line (only the line break is removed, so
leading and trailing spaces and empty contexts are kept).

Example (from the staged folder on the GPU host):

    nice -n 19 python scripts/remote/score_contexts.py --model Qwen/Qwen2.5-32B \
        --revision main --device mps --dtype float16 \
        --contexts out/contexts.json --out out/scored_float16.parquet
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import List
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

from authorship.grid import SYMBOLS  # noqa: E402

COMMIT_PATTERN = re.compile(r"^[0-9a-f]{40}$")
METADATA_KEY = "score_contexts"


def read_contexts(path: Path) -> List[str]:
    """Contexts from a JSON list, a parquet ``context_prefix`` column or a text file."""
    path = Path(path)
    if path.suffix == ".json":
        contexts = json.loads(path.read_text(encoding="utf-8"))
    elif path.suffix == ".parquet":
        contexts = pd.read_parquet(path)["context_prefix"].tolist()
    else:
        with open(path, encoding="utf-8", newline="") as handle:
            contexts = [line.rstrip("\n").rstrip("\r") for line in handle]
    if not isinstance(contexts, list) or not all(isinstance(c, str) for c in contexts):
        raise ValueError(f"{path}: contexts must be a list of strings")
    return contexts


def resolve_snapshot(model: str, revision: str) -> "tuple[str, str]":
    """Return ``(local snapshot folder, commit hash)`` for ``model`` at ``revision``.

    The snapshot is downloaded when it is not in the local cache. The folder name of a
    Hugging Face snapshot is the commit hash, and it is checked against the hash the hub
    reports for the revision when the hub is reachable.
    """
    from huggingface_hub import model_info, snapshot_download

    folder = snapshot_download(model, revision=revision)
    commit = Path(folder).name
    if not COMMIT_PATTERN.match(commit):
        raise RuntimeError(f"snapshot folder is not a commit hash: {folder}")
    try:
        reported = model_info(model, revision=revision).sha
    except Exception as error:  # offline: the folder name stands
        print(f"hub unreachable for the hash cross-check ({error.__class__.__name__})", file=sys.stderr)
        reported = commit
    if reported != commit:
        raise RuntimeError(f"hub reports {reported} for {model}@{revision}; snapshot is {commit}")
    return folder, commit


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def environment() -> dict:
    import huggingface_hub
    import torch
    import transformers

    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "huggingface_hub": huggingface_hub.__version__,
    }


def write_scores(frame: pd.DataFrame, metadata: dict, out: Path) -> None:
    """Write the scores as parquet with ``metadata`` attached, plus a ``.meta.json`` copy."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pa.Table.from_pandas(frame, preserve_index=False)
    schema_metadata = dict(table.schema.metadata or {})
    schema_metadata[METADATA_KEY.encode()] = json.dumps(metadata, sort_keys=True).encode()
    pq.write_table(table.replace_schema_metadata(schema_metadata), out)
    Path(str(out) + ".meta.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", default="main", help="branch or commit hash (default main)")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--dtype", default="float16", help="torch dtype (default float16)")
    parser.add_argument("--contexts", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    return parser


def main() -> None:
    arguments = build_parser().parse_args()

    contexts = read_contexts(arguments.contexts)
    distinct = list(dict.fromkeys(contexts))
    folder, commit = resolve_snapshot(arguments.model, arguments.revision)
    print(f"{arguments.model}@{arguments.revision} -> {commit}; {len(distinct)} contexts", flush=True)

    from authorship.priors import TransformerPrior

    started = time.time()
    scorer = TransformerPrior(folder, device=arguments.device, dtype=arguments.dtype)
    loaded = time.time()
    print(f"loaded in {loaded - started:.0f}s", flush=True)
    priors = np.zeros((len(distinct), len(SYMBOLS)))
    for position, context in enumerate(distinct):
        priors[position] = scorer.prior(context)
        if (position + 1) % 25 == 0:
            print(f"  {position + 1}/{len(distinct)} ({time.time() - loaded:.0f}s)", flush=True)
    if not np.isfinite(priors).all():
        raise ValueError("non-finite prior values")
    if not np.allclose(priors.sum(axis=1), 1.0, atol=1e-5):
        raise ValueError("priors do not sum to one")

    frame = pd.DataFrame(
        {
            "prior_model": arguments.model,
            "context_prefix": distinct,
            "p_lm": [row.astype(float).tolist() for row in priors],
            "checkpoint_id": arguments.model,
            "checkpoint_revision": commit,
            "tokenizer_id": arguments.model,
            "tokenizer_revision": commit,
            "dtype": arguments.dtype,
            "device": arguments.device,
        }
    )
    metadata = {
        "model": arguments.model,
        "requested_revision": arguments.revision,
        "resolved_commit": commit,
        "dtype": arguments.dtype,
        "device": arguments.device,
        "n_contexts": len(distinct),
        "load_seconds": round(loaded - started, 1),
        "score_seconds": round(time.time() - loaded, 1),
        "scored_at_eastern": datetime.now(tz=ZoneInfo("America/New_York")).isoformat(timespec="seconds"),
        "environment": environment(),
        "contexts_file_sha256": file_sha256(arguments.contexts),
        "script_sha256": file_sha256(Path(__file__)),
        "priors_module_sha256": file_sha256(PROJECT / "authorship" / "priors.py"),
    }
    arguments.out.parent.mkdir(parents=True, exist_ok=True)
    write_scores(frame, metadata, arguments.out)
    print(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
