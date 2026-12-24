"""Values the manuscript text quotes that no analysis digest carries.

`results/digests/text_checks_digest.json` holds numbers computed from the same frames the analysis
digests use, so that a sentence can cite a path for them (`text_checks_digest.<block>.<field>`). It
does not replace or alter `stats_digest.json` or `revision_digest.json`; it only adds blocks.

Blocks:

- `unweighted_median_prior_share`: the median, over the 3,373 selections and each selection weighted
  equally, of the per-selection prior share (1 - NCF), with the logistic decoder's neural posterior,
  the reference prior (Qwen/Qwen2.5-32B) and the calibrated equal-weight fusion at beta = 1
  (revision_analyses.load_calibrated_primary, which calls run_stats.calibrated_attribution_frame:
  held-out temperatures fitted on participant-grouped folds, 5 folds, seed 0). Main text, Results,
  "Most selections were almost entirely neural (unweighted median prior share ...)".
- `reproduction_check`: the participant-weighted mean prior share and mean NCF from the same frame,
  compared with `revision_digest.full_cohort_outcomes.prior_share.estimate` and
  `stats_digest.calibrated_primary_analysis.ncf.estimate`. The digest is written only if the
  differences are at most 1e-12; otherwise the script stops, because the environment does not
  reproduce the stored frame.
- `permutation_control_cells`: counts over the decoder-by-stratum cells of the context-permutation
  control in `decoder_ladder_digest.json` ("6 of 18 cells"), read from that digest.
- `constants`: the design constants the text states (seconds per flash, pause, folds, flash bin, the
  128 Hz resampling rate, the 150 microvolt rejection limit, the number of priors, bootstrap
  replicates, ...). Each entry has its value and either the module and attribute it was imported from
  (`source: imported`; a parameter default or a tuple index is named too) or, where the constant is a
  literal that cannot be imported here (the module needs `mne`, or `torch`, or the value is an
  expression inside a function), the file and line it was read from (`source: literal ...`), with the
  line's text and the reason it was not imported. A literal is re-read at every run and the run stops if
  the line no longer says what the entry claims.

Environment: run it in the pinned environment, single-threaded BLAS (set here before numpy loads):

    <pinned environment>/bin/python scripts/text_checks.py [--output path]
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib
import inspect
import json
import os
import re
import statistics
import sys
from pathlib import Path

BLAS_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS")
for _name in BLAS_VARIABLES:
    os.environ[_name] = "1"

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from authorship.provenance import code_provenance, environment  # noqa: E402

DIGESTS = PROJECT / "results" / "digests"
DIGEST = DIGESTS / "text_checks_digest.json"
REVISION_DIGEST = DIGESTS / "revision_digest.json"
STATS_DIGEST = DIGESTS / "stats_digest.json"
LADDER_DIGEST = DIGESTS / "decoder_ladder_digest.json"
TOLERANCE = 1e-12
P_VALUE_FLOOR = 0.05

MEDIAN_DEFINITION = (
    "Unweighted median, over every selection (each weighted equally), of the per-selection prior "
    "share 1 - NCF. Decoder: logistic. Prior: Qwen/Qwen2.5-32B (the reference prior). Fusion: "
    "calibrated equal-weight fusion at beta = 1, with held-out temperatures fitted on "
    "participant-grouped folds (5 folds, seed 0): revision_analyses.load_calibrated_primary, which "
    "calls run_stats.calibrated_attribution_frame. The participant-weighted mean of the same "
    "quantity is revision_digest.full_cohort_outcomes.prior_share."
)


# ------------------------------------------------------------------ pure functions


def unweighted_median_prior_share(ncf_values) -> float:
    """Median of 1 - ncf over the selections, every selection weighted equally."""
    shares = [1.0 - float(value) for value in ncf_values]
    if not shares:
        raise ValueError("no selections")
    return float(statistics.median(shares))


def reproduction_check(label: str, recomputed: float, stored: float, stored_path: str,
                       tolerance: float = TOLERANCE) -> dict:
    """One recomputed-against-stored comparison, as the digest records it."""
    difference = abs(float(recomputed) - float(stored))
    return {
        "quantity": label,
        "recomputed": float(recomputed),
        "stored": float(stored),
        "stored_path": stored_path,
        "abs_difference": difference,
        "tolerance": tolerance,
        "passes": bool(difference <= tolerance),
    }


def permutation_control_cells(ladder: dict) -> dict:
    """Counts over the decoder-by-stratum cells of the context-permutation control.

    A cell is one decoder (`by_decoder.<decoder>`) in one stratum
    (`permutation_control.strata.<stratum>.permuted_context_null`). The phantom-agreement arm is read
    in the upper tail (`phantom_agreement_p_value` = mean(null >= real)); the NCF arm in the lower tail
    (`ncf_p_value_lower_tail` = mean(null <= real)), because NCF sits below the permuted draws."""
    cells = []
    for decoder, block in sorted(ladder["by_decoder"].items()):
        strata = block.get("permutation_control", {}).get("strata", {})
        for stratum, entry in sorted(strata.items()):
            cells.append((decoder, stratum, entry["permuted_context_null"]))
    return {
        "definition": (
            "Cells are decoder x stratum entries of decoder_ladder_digest.by_decoder.<decoder>."
            "permutation_control.strata.<stratum>.permuted_context_null. The phantom-agreement arm "
            "uses the upper-tail p value (mean(null >= real)); the NCF arm uses the lower-tail p value "
            "(mean(null <= real)); both are one-sided."
        ),
        "n_cells": len(cells),
        "n_cells_phantom_agreement_above_every_draw": sum(
            1 for _, _, null in cells if null["phantom_agreement_p_value"] == 0.0),
        "n_cells_ncf_lower_tail_p_at_least_0_05": sum(
            1 for _, _, null in cells if null["ncf_p_value_lower_tail"] >= P_VALUE_FLOOR),
        "n_cells_ncf_lower_tail_p_below_0_05": sum(
            1 for _, _, null in cells if null["ncf_p_value_lower_tail"] < P_VALUE_FLOOR),
        "cells_ncf_lower_tail_p_at_least_0_05": [
            f"{decoder}/{stratum}" for decoder, stratum, null in cells
            if null["ncf_p_value_lower_tail"] >= P_VALUE_FLOOR],
        "n_permutations": sorted({int(null["n_permutations"]) for _, _, null in cells}),
    }


def imported_constant(description: str, module: str, attribute: str, parameter: str | None = None,
                      index: int | None = None) -> dict:
    """A constant read from the module that defines it. `parameter` takes the default of that
    parameter of the named function; `index` takes one element of a tuple."""
    target = getattr(importlib.import_module(module), attribute)
    entry = {"value": None, "description": description, "source": "imported", "module": module,
             "attribute": attribute}
    if parameter is not None:
        target = inspect.signature(target).parameters[parameter].default
        entry["parameter"] = parameter
    if index is not None:
        target = target[index]
        entry["index"] = index
    entry["value"] = target
    return entry


def _relative(path: Path) -> str:
    return os.path.relpath(Path(path).resolve(), PROJECT)


def literal_constant(description: str, path: Path, line: int | None, pattern: str, *, reason: str,
                     group: int = 1) -> dict:
    """A constant read from a literal in a file that cannot be imported here. `pattern` must match on
    the line (the first matching line when `line` is None) and its `group` is the value. The run stops
    if the file no longer reads that way."""
    lines = Path(path).read_text().splitlines()
    candidates = [line] if line is not None else [n + 1 for n in range(len(lines))]
    for number in candidates:
        match = re.search(pattern, lines[number - 1]) if 0 < number <= len(lines) else None
        if match:
            return {"value": float(match.group(group)), "description": description,
                    "source": "literal (read from the file; not imported)", "reason": reason,
                    "file": _relative(path), "line": number, "text": lines[number - 1].strip()}
    raise SystemExit(f"{_relative(path)}:{line or '*'} no longer matches {pattern!r}; update text_checks.py")


def literal_length(description: str, path: Path, line: int | None, name: str, *, reason: str) -> dict:
    """The length of a module-level tuple or list literal assigned to `name` in a file that cannot be
    imported here."""
    source = Path(path).read_text()
    for node in ast.parse(source).body:
        if (isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets)
                and (line is None or node.lineno == line)):
            value = ast.literal_eval(node.value)
            return {"value": len(value), "description": description,
                    "source": "literal (read from the file; not imported)", "reason": reason,
                    "file": _relative(path), "line": node.lineno, "counted": f"len({name})",
                    "text": source.splitlines()[node.lineno - 1].strip()}
    raise SystemExit(f"{_relative(path)}:{line or '*'} has no literal {name}; update text_checks.py")


def collect_constants() -> dict:
    """Every design constant the text states, from the module or file that defines it."""
    from authorship.paths import companion_root

    companion = companion_root() / "src" / "bigp3_als"
    mne = "the module imports mne, which the pinned environment does not carry"
    utility = PROJECT / "scripts" / "dynamic_stopping.py"
    utility_pattern = r"np\.where\(p > ([\d.]+), \(([\d.]+) \* p - ([\d.]+)\)"
    return {
        "n_symbols": imported_constant("symbols on the speller grid (the chance level is 1/N, and N - 1 enters ITR and BCI-Utility)",
                                       "authorship.attribution", "N_SYMBOLS"),
        "seconds_per_flash": imported_constant("seconds per flash in the replay and confirmation timing",
                                               "dynamic_stopping", "SECONDS_PER_FLASH"),
        "pause_seconds": imported_constant("seconds of pause between selections in the replay",
                                           "dynamic_stopping", "PAUSE_SECONDS"),
        "flashes_per_bin": imported_constant("flashes per calibration bin of the replay (one checkerboard sequence)",
                                             "dynamic_stopping", "FLASHES_PER_BIN"),
        "n_calibration_folds": imported_constant("participant-grouped folds of the held-out temperature calibration",
                                                 "authorship.calibration", "calibrated_fusion_frame", parameter="n_folds"),
        "n_veto_folds": imported_constant("participant folds of the held-out veto",
                                          "revision_analyses", "heldout_veto", parameter="n_folds"),
        "n_nested_folds": imported_constant("participant folds of the nested threshold choice in the replay",
                                            "dynamic_stopping", "N_FOLDS"),
        "resample_hz": imported_constant("rate to which the analysis decoders' epochs are resampled, with anti-aliasing",
                                         "authorship.strong_decoders", "TARGET_HZ"),
        "artifact_threshold_uv": literal_constant(
            "peak-to-peak rejection limit of the analysis epochs, in microvolts",
            companion / "features.py", None, r"^ARTIFACT_THRESHOLD_UV = ([\d.]+)", reason=mne),
        "n_priors": literal_length(
            "language priors in the ladder (uniform, the n-gram priors and the neural models)",
            PROJECT / "scripts" / "build_priors.py", None, "LADDER",
            reason="the module imports authorship.priors, which needs torch and transformers"),
        "n_neural_language_models": imported_constant("neural language models of the ladder",
                                                      "decoder_ladder", "N_NEURAL_LANGUAGE_MODELS"),
        "bootstrap_replicates": imported_constant("participant-cluster bootstrap replicates",
                                                  "run_stats", "N_BOOTSTRAP"),
        "epoch_ms": imported_constant("length in milliseconds of the window each flash is scored over",
                                      "authorship.validity", "EPOCH_MS"),
        "flash_onset_interval_ms": imported_constant("milliseconds between flash onsets",
                                                     "authorship.validity", "FLASH_ONSET_INTERVAL_MS"),
        "decision_lag_flashes": imported_constant("flashes that start before a flash's posterior exists",
                                                  "authorship.validity", "DECISION_LAG_FLASHES"),
        "confident_neural_p": imported_constant("neural top probability from which a neural decision is called confident",
                                                "revision_analyses", "CONFIDENT_NEURAL_P"),
        "n_online_channels": literal_length(
            "EEG channels of the online classifier (swlda8)", PROJECT / "authorship" / "swlda.py", None,
            "ONLINE_CHANNELS", reason=mne),
        "n_shared_channels": literal_length(
            "EEG channels shared by every session (swlda16 and the other analysis decoders)",
            companion / "edf.py", None, "SHARED_EEG_CHANNELS", reason=mne),
        "permutation_seed_start": imported_constant("first seed of the stored stratified context-permutation draws (draw k uses seed k)",
                                                    "decoder_ladder", "PERMUTATION_SEED_START"),
        "dynamic_permutation_seed_start": imported_constant("first seed of the permuted-context draws used in the replay",
                                                            "dynamic_stopping", "PERMUTATION_SEED_START"),
        "dynamic_permuted_draws": imported_constant("permuted-context draws used in the replay",
                                                    "dynamic_stopping", "N_PERMUTED_DRAWS"),
        "reliable_share": imported_constant("share of bootstrap replicates that must reach a matched-speed target for it to be reported",
                                            "dynamic_stopping", "RELIABLE_SHARE"),
        "identity_temperature": imported_constant("temperature 1, which leaves a distribution unchanged",
                                                  "authorship.calibration", "mean_negative_log_likelihood",
                                                  parameter="temperature"),
        "notice_probability_lower": imported_constant("lower probability that the user notices an error in the confirmation scenarios (the other is 1.0)",
                                                      "authorship.confirmation", "NOTICE_PROBABILITIES", index=1),
        "utility_chance_accuracy": literal_constant(
            "accuracy below which BCI-Utility is set to zero", utility, None, utility_pattern,
            reason="an expression inside utility_vector, not a module attribute", group=1),
        "utility_accuracy_scale": literal_constant(
            "factor of accuracy in the (2p - 1) of BCI-Utility", utility, None, utility_pattern,
            reason="an expression inside utility_vector, not a module attribute", group=2),
        "utility_accuracy_offset": literal_constant(
            "constant subtracted in the (2p - 1) of BCI-Utility", utility, None, utility_pattern,
            reason="an expression inside utility_vector, not a module attribute", group=3),
    }


def build_digest(*, median: float, mean: float, participant_mean: float, n_selections: int,
                 n_participants: int, checks: list[dict], cells: dict, code_sha, script_sha256: str,
                 environment: dict, inputs_sha256: dict, constants: dict | None = None,
                 code_files_sha256: dict | None = None, code_dirty: bool | None = None) -> dict:
    """Assemble the digest from already computed values."""
    digest = {
        "description": (
            "Values the manuscript text quotes that no analysis digest carries, computed from the "
            "frames the analysis digests use. Added by scripts/text_checks.py; stats_digest.json and "
            "revision_digest.json are not changed."),
        "code_sha": code_sha,
        "script_sha256": script_sha256,
        "environment": environment,
        "blas_threads": {name: os.environ.get(name) for name in BLAS_VARIABLES},
        "inputs_sha256": inputs_sha256,
        "unweighted_median_prior_share": {
            "value": median,
            "percent_rounded_1dp": round(100 * median, 1),
            "definition": MEDIAN_DEFINITION,
            "n_selections": n_selections,
            "n_participants": n_participants,
            "unweighted_mean_prior_share": mean,
            "participant_weighted_mean_prior_share": participant_mean,
            "decoder": "logistic",
            "prior": "Qwen/Qwen2.5-32B",
            "fusion": "calibrated equal-weight, beta = 1, participant-grouped 5-fold temperatures, seed 0",
        },
        "reproduction_check": {
            "tolerance": TOLERANCE,
            "all_pass": all(check["passes"] for check in checks),
            "checks": checks,
        },
        "permutation_control_cells": cells,
        "constants": constants if constants is not None else {},
    }
    if code_files_sha256 is not None:
        digest["code_files_sha256"] = code_files_sha256
        digest["code_dirty"] = code_dirty
    return digest


# ------------------------------------------------------------------ computation


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute() -> dict:
    import pandas as pd

    sys.path.insert(0, str(PROJECT))
    sys.path.insert(0, str(PROJECT / "scripts"))
    from revision_analyses import load_calibrated_primary
    from run_stats import CLUSTER, INTERMEDIATE, PRIMARY_PRIOR, participant_mean

    selections_path = INTERMEDIATE / "selections.parquet"
    priors_path = INTERMEDIATE / "priors.parquet"
    calibrated = load_calibrated_primary(pd.read_parquet(selections_path), pd.read_parquet(priors_path),
                                         PRIMARY_PRIOR)
    frame = calibrated.assign(prior_share=1.0 - calibrated["ncf"].astype(float))
    stored_share = json.loads(REVISION_DIGEST.read_text())["full_cohort_outcomes"]["prior_share"]["estimate"]
    stored_ncf = json.loads(STATS_DIGEST.read_text())["calibrated_primary_analysis"]["ncf"]["estimate"]
    checks = [
        reproduction_check("participant-weighted mean prior share (1 - NCF)",
                           participant_mean(frame, "prior_share"), stored_share,
                           "revision_digest.full_cohort_outcomes.prior_share.estimate"),
        reproduction_check("participant-weighted mean NCF", participant_mean(frame, "ncf"), stored_ncf,
                           "stats_digest.calibrated_primary_analysis.ncf.estimate"),
    ]
    failed = [check for check in checks if not check["passes"]]
    if failed:
        raise SystemExit(
            "this environment does not reproduce the stored calibrated frame; run it in "
            f"the pinned environment. Failed: {json.dumps(failed, indent=1)}")
    constants = collect_constants()
    code = code_provenance()  # after every module the digest needs is loaded
    return build_digest(
        median=unweighted_median_prior_share(frame["ncf"]),
        mean=float(frame["prior_share"].mean()),
        participant_mean=checks[0]["recomputed"],
        n_selections=int(len(frame)),
        n_participants=int(frame[CLUSTER].nunique()),
        checks=checks,
        cells=permutation_control_cells(json.loads(LADDER_DIGEST.read_text())),
        constants=constants,
        code_sha=code["code_sha"],
        code_files_sha256=code["code_files_sha256"],
        code_dirty=code["code_dirty"],
        script_sha256=_sha256(Path(__file__)),
        environment=environment(),
        inputs_sha256={"selections.parquet": _sha256(selections_path), "priors.parquet": _sha256(priors_path)},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--output", type=Path, default=DIGEST)
    args = parser.parse_args()
    digest = compute()
    args.output.write_text(json.dumps(digest, indent=1, allow_nan=False) + "\n")
    block = digest["unweighted_median_prior_share"]
    print(f"unweighted median prior share {block['value']!r} ({block['percent_rounded_1dp']}%), "
          f"n = {block['n_selections']}; reproduction passes: {digest['reproduction_check']['all_pass']}")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
