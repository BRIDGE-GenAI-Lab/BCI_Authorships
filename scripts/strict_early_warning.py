"""Copy-spelling part of the temporal early-warning analysis (Table S51) with strictly nested thresholds.

``scripts/ncf_early_warning.py --part copy_spelling`` builds each outer fold's attempts under strictly nested
temperatures (dynamic_stopping.strict_fold_inputs) but takes the thresholds of P1, P0, P2v and P3v from the stored
nested choices, which were made under the stored calibration (dynamic_stopping_digest.json). This script runs the same
part with the thresholds that dynamic_stopping_strict_digest.json chose under the same strict calibration the attempts
use, so that no value of a fold depends on an outer-test participant through a temperature or a threshold. Everything
else (the attempt engine, the arms, the models, C, the inner folds, the 200 refit replicates, the draws, the contexts)
is the code of ncf_early_warning, imported and called as it is.

It writes ncf_early_warning_strict_digest.json (never the stored name), with the copy-spelling blocks of the strict run,
the thresholds that differ from the stored ones, and every interval of the stored blocks beside its strict value
(``strict_minus_stored``). The conversational part is not run here: it already uses the strict thresholds.

Usage: python scripts/strict_early_warning.py [--workers 2] [--output PATH]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))

import ncf_early_warning as nw  # noqa: E402
import dynamic_stopping as ds  # noqa: E402
from authorship import early_warning as ew  # noqa: E402
from authorship.provenance import (  # noqa: E402
    OVERRIDE_FLAG,
    code_provenance,
    environment,
    require_pinned_environment,
    sha256_file,
)
from run_stats import OUTPUT  # noqa: E402

DIGEST = OUTPUT / "ncf_early_warning_strict_digest.json"
STRICT_DIGEST = PROJECT / "results" / "digests" / "ncf_early_warning_strict_digest.json"
STORED_NAME = nw.STORED_DIGEST.name
CHOICES = PROJECT / "results" / "digests" / "dynamic_stopping_strict_digest.json"
STORED_CHOICES = nw.CHOICES_DIGESTS["copy_spelling"]
COMPARED = ("arms", "contrasts", "references", "label_shares", "target")


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S %Z')}] {message}", flush=True)


def digest_output(path: Path | None) -> Path:
    """The strict digest's path: never the stored early-warning digest's name, in any folder."""
    path = DIGEST if path is None else Path(path)
    if path.name == STORED_NAME:
        raise SystemExit(f"this rerun never writes the stored digest name {STORED_NAME}; use "
                         f"{DIGEST.name} or another name")
    return path


def threshold_differences(stored_digest: dict, strict_digest: dict, priors) -> list:
    """Every (prior, fold, rule) at which the strict nested choice differs from the stored one."""
    out = []
    for prior in priors:
        stored = nw.stored_choices(stored_digest, prior)
        strict = nw.stored_choices(strict_digest, prior)
        if stored["folds"] != strict["folds"]:
            raise SystemExit(f"{prior}: the stored and strict choices place participants in different folds")
        for k in range(nw.N_FOLDS):
            a, b = stored["by_fold"][k]._asdict(), strict["by_fold"][k]._asdict()
            for field, value in a.items():
                if value != b[field]:
                    out.append({"prior": prior, "fold": k, "rule": field, "stored": value, "strict": b[field]})
    return out


def interval_pairs(stored, strict, path: str = "") -> list:
    """Every interval (a dict with ``estimate``) of ``stored`` beside the one at the same path in ``strict``."""
    if isinstance(stored, dict):
        if "estimate" in stored and "ci_low" in stored:
            if not isinstance(strict, dict) or "estimate" not in strict:
                return [{"path": path, "stored": stored, "strict": None}]
            a, b = stored["estimate"], strict["estimate"]
            both = isinstance(a, (int, float)) and isinstance(b, (int, float))
            return [{"path": path,
                     "stored": {k: stored[k] for k in ("estimate", "ci_low", "ci_high")},
                     "strict": {k: strict[k] for k in ("estimate", "ci_low", "ci_high")},
                     "strict_minus_stored_estimate": (b - a) if both else None}]
        out = []
        for key, value in stored.items():
            if key in nw.UNCOMPARED_KEYS or key == "sweep" or key not in strict:
                continue
            out += interval_pairs(value, strict[key], f"{path}.{key}" if path else str(key))
        return out
    return []


def compare_blocks(stored: dict, strict: dict) -> dict:
    """{context: {prior: [interval pairs]}} for the blocks of both digests that hold intervals."""
    out = {}
    for context, by_prior in strict.items():
        out[context] = {}
        for prior, block in by_prior.items():
            pairs = []
            for section in COMPARED:
                pairs += interval_pairs(stored[context][prior].get(section, {}), block.get(section, {}), section)
            out[context][prior] = pairs
    return out


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--refit-replicates", type=int, default=ew.REFIT_REPLICATES)
    parser.add_argument("--draws", type=int, default=ds.N_PERMUTED_DRAWS)
    parser.add_argument("--participants", type=int, default=None, help="evenly spaced subset (smoke runs)")
    parser.add_argument("--priors", default=",".join(nw.PRIORS))
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(OVERRIDE_FLAG, dest="allow_unpinned", action="store_true")
    args = parser.parse_args(argv)
    output = digest_output(args.output)
    pinned = require_pinned_environment(allow=args.allow_unpinned)
    threads = {name: os.environ.get(name) for name in ds.BLAS_VARIABLES}
    if any(value != "1" for value in threads.values()):
        raise SystemExit(f"set every BLAS thread variable to 1 before running: {threads}")
    if not 1 <= args.workers <= 4:
        raise SystemExit("use 1 to 4 worker processes")
    priors = [p.strip() for p in args.priors.split(",") if p.strip()]
    if set(priors) - set(nw.PRIORS):
        raise SystemExit(f"priors from {list(nw.PRIORS)}")
    complete = nw.complete_run("copy_spelling", participants=args.participants, refit=args.refit_replicates,
                               draws=args.draws, priors=priors, boosting=ew.REFIT_REPLICATES, loso=ew.REFIT_REPLICATES)
    if not complete and output.resolve() == DIGEST.resolve():
        raise SystemExit("a smoke run writes to another --output than the digest's name")
    started = time.time()
    strict_choices = json.loads(CHOICES.read_text())
    stored_choices_digest = json.loads(STORED_CHOICES.read_text())
    stored = json.loads(nw.STORED_DIGEST.read_text())
    inputs = [nw.INTERMEDIATE / name for name in ("selections.parquet", f"flash_{nw.VARIANT}.parquet",
                                                  "priors.parquet", ds.PERMUTATIONS.name)]
    provenance = {**code_provenance(), "environment": {**environment(), "pinned": pinned}, "blas_threads": threads,
                  "inputs_sha256": {p.name: sha256_file(p) for p in inputs}}
    settings = {"draws": args.draws, "participants": args.participants}
    secondary = {c: {prior: None for prior in nw.PRIORS} for c in nw.CONTEXTS}
    event_counts = {c: {prior: None for prior in nw.PRIORS} for c in nw.CONTEXTS}
    checks = {}
    for model in priors:
        choices = nw.stored_choices(strict_choices, model)
        built = nw.copy_spelling_prior(model, settings, choices)
        checks[model] = {"engine_check": built["engine_check"], "missing_prior_share": built["missing"],
                         "sequence_length_counts": built["sequence_length_counts"],
                         "calibration_by_fold": built["calibration_by_fold"],
                         "n_attempts": {c: built[f"n_attempts_{c}"] for c in nw.CONTEXTS}}
        for context in nw.CONTEXTS:
            prep = built["prepared"][context]
            result = nw.run_setting(prep, arms=ew.ARMS, learner="logistic", n_refit=args.refit_replicates,
                                    workers=args.workers, label=f"{model} {context} (strict thresholds)")
            block = nw.setting_block(result, prep, ew.ARMS)
            block["n_attempts"] = built[f"n_attempts_{context}"]
            secondary[context][model] = block
            event_counts[context][model] = nw.event_detail(prep)
        del built
    strict_blocks = nw._json({"secondary": secondary, "event_counts": event_counts})
    comparison, comparison_error = {}, None
    if complete:
        try:
            comparison = compare_blocks(stored["secondary"]["copy_spelling"], strict_blocks["secondary"])
        except Exception as error:  # the comparison never costs the run: the strict blocks are written regardless
            comparison_error = f"{type(error).__name__}: {error}"
    digest = {
        "description": "Copy-spelling part of the temporal early warning (Table S51) rerun with the strictly nested "
                       "thresholds of dynamic_stopping_strict_digest.json: the attempts were already built under "
                       "strictly nested temperatures; the thresholds of P1, P0, P2v and P3v of each fold are the "
                       "choices made under the same strict calibration, in place of the stored choices made under the "
                       "stored calibration",
        "definitions": nw.DEFINITIONS,
        "secondary": {"copy_spelling": strict_blocks["secondary"]},
        "event_counts": {"copy_spelling": strict_blocks["event_counts"]},
        "thresholds_differing_from_stored": threshold_differences(stored_choices_digest, strict_choices, priors),
        "strict_minus_stored": comparison,
        "strict_minus_stored_error": comparison_error,
        "threshold_source": {"file": CHOICES.name, "sha256": sha256_file(CHOICES), "code_sha": strict_choices.get("code_sha"),
                             "path": f"nested.{nw.VARIANT}.<prior>.choices_true_context.<rule>.by_fold",
                             "stored_choices": {"file": STORED_CHOICES.name, "sha256": sha256_file(STORED_CHOICES)}},
        "stored_digest": {"file": nw.STORED_DIGEST.name, "sha256": sha256_file(nw.STORED_DIGEST)},
        "settings": {"part": "copy_spelling", "refit_replicates": args.refit_replicates, "draws": args.draws,
                     "participants": args.participants, "workers": args.workers, "priors": priors},
        "complete_run": complete,
        "checks": checks,
        **provenance,
        "seconds": round(time.time() - started, 1),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(nw._json(digest), indent=1, sort_keys=False, default=str) + "\n")
    log(f"wrote {output} ({digest['seconds']} s)")
    if complete and output.resolve() == DIGEST.resolve():
        STRICT_DIGEST.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(output, STRICT_DIGEST)
        log(f"copied to {STRICT_DIGEST.relative_to(PROJECT)}")


if __name__ == "__main__":
    main()
