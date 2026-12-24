"""Assemble the oracle-correction (error-propagation) digest from the two model summaries.

Inputs are the outputs of `scripts/summarize_error_propagation.py` for the 5-gram and the
reference prior, the two-model comparison from `scripts/compare_error_propagation.py`, and
the merged raw folders (manifest and shard provenance). The digest renames budget keys
("0.1" -> "budget_10") so every value has a dotted path the tracer can name.

    python scripts/propagation_digest.py --config CFG \
        --summary ngram5_kn=S1.json --summary Qwen/Qwen2.5-32B=S2.json \
        --raw-dir ngram5_kn=DIR1 --raw-dir Qwen/Qwen2.5-32B=DIR2 \
        --comparison CMP.json --output results/digests/error_propagation_digest.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
MODELS = {"ngram5_kn": "ngram5_kn", "Qwen/Qwen2.5-32B": "reference_prior"}
COMPARATORS = ("neural_top_p", "neural_margin", "fused_entropy", "disagreement", "random")
BUDGETS = {"0.05": "budget_05", "0.1": "budget_10", "0.2": "budget_20"}
INTERVAL = ("estimate", "ci_low", "ci_high")


def interval(block: dict) -> dict:
    return {key: block[key] for key in INTERVAL}


def model_block(summary: dict, manifest: dict, provenance: dict | None) -> dict:
    if summary.get("pilot") is not False or manifest.get("pilot") is not False:
        raise ValueError(f"{summary.get('model')}: pilot output")
    if summary["config_sha256"] != manifest["config_sha256"]:
        raise ValueError(f"{summary.get('model')}: summary and raw folder differ in configuration")
    ranking = summary.get("ranking")
    if not isinstance(ranking, dict) or set(ranking) != set(BUDGETS):
        raise ValueError(f"{summary.get('model')}: ranking missing or incomplete")
    block = {
        "passes": manifest["passes"], "messages": manifest["messages"],
        "n_participants": summary["n_participants"],
        "participants_with_events": summary["participants_with_events"],
        "n_events": summary["n_events"],
        "events": {"positive": summary["positive_effect_events"], "negative": summary["negative_effect_events"],
                   "zero": summary["zero_effect_events"]},
        "positions": {"affected": summary["total_positions_affected"],
                      "prevented": summary["downstream_positions_prevented"],
                      "induced": summary["downstream_positions_induced"]},
        "downstream_effect": interval(summary["conditional_mean"]),
        "downstream_effect_10": interval(summary["conditional_mean_10"]),
        "eligible_participants_by_fold": summary["eligible_participants_by_fold"],
        "ranking": {},
        "raw": {"code_sha256": manifest["code_sha256"], "prior_meta": manifest["prior_meta"],
                "environment": manifest["environment"], "shards": provenance},
    }
    for key, name in BUDGETS.items():
        cell = ranking[key]
        differences = cell["paired_differences"]
        for comparator in COMPARATORS:
            if differences[comparator]["valid_replicates"] != differences[comparator]["requested_replicates"]:
                raise ValueError(f"{summary['model']}: incomplete bootstrap for {comparator}")
        block["ranking"][name] = {
            **cell["verification_burden"],
            "utilities": cell["utilities"],
            "prior_share_minus": {comparator: interval(differences[comparator]) for comparator in COMPARATORS},
        }
    return block


def build(config_bytes: bytes, summaries: dict, manifests: dict, provenances: dict, comparison: dict) -> dict:
    if set(summaries) != set(MODELS) or set(manifests) != set(MODELS):
        raise ValueError("both models are required")
    config_sha = hashlib.sha256(config_bytes).hexdigest()
    for model, summary in summaries.items():
        if summary.get("model") != model or summary.get("config_sha256") != config_sha:
            raise ValueError(f"{model}: summary does not match the configuration")
    if "checks" not in comparison:
        raise ValueError(f"comparison incomplete: {comparison.get('reason')}")
    config = json.loads(config_bytes)
    models = {MODELS[m]: model_block(summaries[m], manifests[m], provenances.get(m)) for m in MODELS}
    return {
        "description": "Oracle correction of one uncorrected error in simulated conversational spelling "
                       "(SWLDA, keyed draws, no correction policy, out-of-fold temperatures): downstream "
                       "errors prevented per corrected error, and whether ranking errors by prior share "
                       "(1 - NCF) at the index selects errors whose correction prevents more downstream "
                       "errors than conventional confidence measures at equal budgets",
        "config_sha256": config_sha,
        "seed": config["seed"],
        "bootstrap_replicates": config["bootstrap_replicates"],
        "primary_budget": "budget_10",
        "units": {"downstream_effect": "downstream character errors prevented per corrected error "
                                       "(participant-equal mean over events; positive = fewer errors)",
                  "utilities": "downstream errors prevented by the selected events, per participant",
                  "prior_share_minus": "paired difference in utility, prior-share ranking minus comparator"},
        "models": models,
        "prior_share_lower_bounds_above_zero": {
            MODELS[m]: {key.split(":", 1)[1]: value for key, value in comparison["checks"].items()
                        if key.startswith(m + ":")} for m in MODELS},
        "all_lower_bounds_above_zero": all(comparison["checks"].values()),
    }


def parse_pairs(items) -> dict:
    out = {}
    for item in items:
        model, _, path = item.partition("=")
        out[model] = Path(path)
    return out


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Assemble the error-propagation digest")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--summary", action="append", required=True)
    parser.add_argument("--raw-dir", action="append", required=True)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    sys.path.insert(0, str(PROJECT))
    from authorship.provenance import code_provenance, environment
    summaries = {m: json.loads(p.read_text()) for m, p in parse_pairs(args.summary).items()}
    raw = parse_pairs(args.raw_dir)
    manifests = {m: json.loads((p / "manifest.json").read_text()) for m, p in raw.items()}
    provenances = {m: json.loads((p / "shard_provenance.json").read_text())
                   for m, p in raw.items() if (p / "shard_provenance.json").is_file()}
    digest = build(args.config.read_bytes(), summaries, manifests, provenances, json.loads(args.comparison.read_text()))
    digest = {**digest, **code_provenance(), "environment": environment()}
    args.output.write_text(json.dumps(digest, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
