"""What each stopping rule emits, and where the language prior can change the emitted symbol (Note S1.25).

The rules of authorship.sequential are replayed on small synthetic posterior paths in which the neural and fused
winners differ, so that the emitted symbol of each rule can be read against the neural winner:

- "mismatch": neural argmax 0 (p 0.50), fused argmax 1 (a strong prior on symbol 1);
- "mismatch_cap": the same path with a threshold (0.99) the fused posterior never reaches, so every rule commits at
  the cap, with the fused or the neural fallback;
- "agree": neural and fused argmax both 0;
- "late": the neural posterior crosses the threshold only at the second flash;
- "none": no flash reaches the threshold (a cap commit at the last flash), under the fused fallback and the
  neural fallback;
- "tie": the top probability equals the threshold exactly (>= commits).

For each rule and scenario the table gives the flash of the commit, whether it was a cap commit, the emitted symbol,
the neural argmax at that flash, whether the emission differs from the neural winner and whether the prior hastened
the commit. Nothing here is estimated from data, so there is no resampling.

The numeric audit reads, from dynamic_stopping_digest, the language-model-driven errors per 100 selections (a fused
emission that is wrong while the neural top choice at the commit flash is right) with the correct choice scored on
permuted 5-gram context, for the support floor (P2v), the agreement accelerator (P3v), the share floor (P4v), the
confidence floor and the divergence cap, in the neural-fallback variants, split into commits before the cap and
commits at the cap. They are the numbers the text quotes, with their digest paths.

Usage (project root, pinned environment):
    python scripts/stopping_rules_audit.py [--output output/stopping_rules_audit_digest.json]
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))

from authorship.provenance import (  # noqa: E402
    OVERRIDE_FLAG,
    code_provenance,
    environment,
    require_pinned_environment,
    sha256_file,
)
from authorship.sequential import N_SYMBOLS, replay_selection  # noqa: E402
from phantom_audit import _json_safe  # noqa: E402
from run_stats import OUTPUT  # noqa: E402

DIGEST = OUTPUT / "stopping_rules_audit_digest.json"
RESULTS_DIGEST = PROJECT / "results" / "digests" / "stopping_rules_audit_digest.json"
STOPPING = PROJECT / "results" / "digests" / "dynamic_stopping_digest.json"
TAU = 0.9
RULE_PARAMETERS = {"P0": {}, "P1": {}, "P2": {"tau_n": 0.3}, "P3": {}, "P4": {"kappa": 0.0},
                   "P5": {"tau_c": 0.45}, "P6": {"delta": 100.0}}
# neural-fallback variants as named in dynamic_stopping_digest
VARIANT = {"P2": "P2v", "P3": "P3v", "P4": "P4v", "P5": "P5v", "P6": "P6v"}


def dist(mass: dict[int, float]) -> np.ndarray:
    """A 36-symbol distribution with the given masses and the rest spread evenly."""
    out = np.zeros(N_SYMBOLS)
    for symbol, value in mass.items():
        out[symbol] = value
    rest = [i for i in range(N_SYMBOLS) if i not in mass]
    out[rest] = (1.0 - sum(mass.values())) / len(rest)
    return out


def scenarios() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    prior_strong = dist({0: 0.02, 1: 0.90})
    flat = dist({})
    return {
        "mismatch": (np.stack([dist({0: 0.50, 1: 0.40})] * 2), prior_strong),
        "mismatch_cap": (np.stack([dist({0: 0.50, 1: 0.40})] * 2), prior_strong),
        "agree": (np.stack([dist({0: 0.60, 1: 0.30})] * 2), dist({0: 0.90, 1: 0.02})),
        "late": (np.stack([dist({0: 0.30, 1: 0.25}), dist({0: 0.97, 1: 0.01})]), flat),
        "none": (np.stack([dist({0: 0.30, 1: 0.25})] * 3), flat),
        "tie": (np.stack([dist({0: 0.40}), dist({0: 0.5})]), flat),
    }


def truth_table() -> list[dict]:
    rows = []
    for scenario, (path, prior) in scenarios().items():
        for rule, parameters in RULE_PARAMETERS.items():
            tau = {"tie": 0.5, "mismatch_cap": 0.99}.get(scenario, TAU)
            for fallback in ("fused", "neural"):
                commit = replay_selection(path, prior, rule=rule, tau=tau, cap_fallback=fallback, **parameters)
                rows.append({"scenario": scenario, "rule": rule, "variant": VARIANT.get(rule) if fallback == "neural" else rule,
                             "cap_fallback": fallback, "tau": tau, **{k: v for k, v in parameters.items()},
                             "n_flashes": commit.n_flashes, "capped": commit.capped, "emitted": commit.emitted,
                             "neural_argmax": commit.neural_argmax, "emission_differs_from_neural": commit.reversal,
                             "prior_hastened": commit.prior_hastened})
    return rows


def stored_error_rates(stopping: dict) -> dict:
    scope = stopping["nested"]["swlda8"]["ngram5_kn"]["scopes"]["true_choice_on_permuted"]
    out = {"path": "dynamic_stopping_digest.nested.swlda8.ngram5_kn.scopes.true_choice_on_permuted",
           "unit": "language-model-driven errors per 100 selections: a fused emission wrong while the neural "
                   "top choice at the commit flash is right", "rules": {}}
    for variant in ("P2v", "P3v", "P4v", "P5v", "P6v"):
        if variant in scope:
            cell = scope[variant]
            out["rules"][variant] = {key: cell[key] for key in ("lm_driven_errors_per_100", "lm_driven_errors_capped_per_100")
                                     if key in cell}
    return out


def build_digest(pinned, started: float) -> dict:
    stopping = json.loads(STOPPING.read_text())
    return {
        "description": "Truth table of what each stopping rule emits on synthetic posterior paths, and the stored "
                       "language-model-driven error rates by rule with neural fallback",
        **code_provenance(),
        "environment": {**environment(), "pinned": pinned},
        "stored_digests_sha256": {STOPPING.name: sha256_file(STOPPING)},
        "rules": {"P0": "neural only, emit the neural argmax", "P1": "fused, emit the fused argmax",
                  "P2": "fused plus a floor on the neural probability of the fused argmax (neural-support floor)",
                  "P3": "fused plus agreement of the neural and fused argmax (agreement accelerator)",
                  "P4": "fused plus a floor on NCF (neural-share floor)",
                  "P5": "fused plus a floor on the neural top probability",
                  "P6": "fused plus a cap on the prior's pull D(fused || neural) (divergence cap)"},
        "truth_table": truth_table(),
        "stored_language_model_driven_errors": stored_error_rates(stopping),
        "seconds": round(time.time() - started, 2),
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--output", type=Path, default=DIGEST)
    parser.add_argument(OVERRIDE_FLAG, dest="allow_unpinned", action="store_true")
    args = parser.parse_args(argv)
    started = time.time()
    digest = build_digest(require_pinned_environment(allow=args.allow_unpinned), started)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(_json_safe(digest), indent=2, allow_nan=False) + "\n")
    print(f"[stopping_rules_audit] wrote {args.output}", file=sys.stderr)
    if args.output.resolve() == DIGEST.resolve():
        RESULTS_DIGEST.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.output, RESULTS_DIGEST)


if __name__ == "__main__":
    main()
