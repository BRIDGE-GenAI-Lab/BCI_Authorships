"""Held-out temperatures for the closed-loop replay (scripts/free_composition.py), and the checks that
come before it.

The replay fuses each emission's neural posterior and language-model prior with the temperatures that
calibrated those sources on selections the participant did not contribute to. This script derives them
from the stored full-length selections, the same way for every prior and decoder:

* neural temperature, one per participant and decoder: ``t_neural_used`` of
  ``authorship.calibration.calibrated_fusion_frame`` (five folds grouped by participant, seed 0) on
  that decoder's selections. Each participant sits in one held-out fold, so it has one value, the same
  under every prior (checked);
* prior temperature, one per prior: the mean over selections of ``t_lm_used``, that is the five
  held-out fold temperatures weighted by the number of selections in each fold. It does not depend on
  the decoder when the selection set and folds are the same (checked, to 1e-12). It is applied to
  every participant, so a participant's own selections inform four of the five fold temperatures it
  averages.

Two checks run first and are written to the report:

* each decoder's flash records rebuild its stored ``p_neural`` (``posterior_path(...)[-1]``);
* the character 5-gram (``CharNgramKNPrior``, order 5, Brown corpus) reproduces every stored
  ``ngram5_kn`` prior row (needs nltk; ``--skip-ngram-check`` leaves it out and says so).

Usage (from the project root, in the pinned environment, BLAS threads 1):

    python scripts/replay_temperatures.py --out-dir OUT

writes ``OUT/temperatures.json`` (read by ``free_composition.py run --temperatures``) and
``OUT/temperatures_report.json`` (the checks, the code commit and file hashes, the SHA-256 of each
input table and the environment).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))

from authorship.calibration import calibrated_fusion_frame  # noqa: E402
from authorship.flashes import posterior_path, unpack_membership  # noqa: E402
from authorship.provenance import code_provenance, environment, sha256_file  # noqa: E402
from run_stats import CLUSTER, INTERMEDIATE, primary_prior_frame  # noqa: E402

# decoder name -> (flash records, stored full-length selections), under output/intermediate
DECODER_FILES = {
    "swlda8": ("flash_swlda8.parquet", "selections_swlda8.parquet"),
    "logistic": ("flash_logistic.parquet", "selections.parquet"),
}
PRIORS = ("ngram5_kn", "Qwen/Qwen2.5-32B")
KEY = ["relative_path", "trial_number"]
SOURCE = (
    "neural: t_neural_used per participant from calibrated_fusion_frame (5 folds by participant) on each decoder's "
    "full-length selections; prior: mean t_lm_used on the swlda8 selection frame"
)
AGREEMENT = 1e-12


def _calibrated(selections: pd.DataFrame, priors: pd.DataFrame, prior_model: str) -> pd.DataFrame:
    return calibrated_fusion_frame(primary_prior_frame(selections, priors, prior_model), CLUSTER)


def neural_temperatures(selections: pd.DataFrame, priors: pd.DataFrame, prior_model: str) -> Dict[str, float]:
    """{participant: held-out neural temperature}; one value per participant."""
    frame = _calibrated(selections, priors, prior_model)
    spread = frame.groupby(CLUSTER)["t_neural_used"].agg(["min", "max"])
    assert (spread["min"] == spread["max"]).all(), "a participant has more than one neural temperature"
    return spread["min"].to_dict()


def prior_temperature(selections: pd.DataFrame, priors: pd.DataFrame, prior_model: str) -> float:
    """The mean over selections of the held-out prior temperature."""
    return float(_calibrated(selections, priors, prior_model)["t_lm_used"].mean())


def build_temperatures(
    selections_by_decoder: Mapping[str, pd.DataFrame], priors: pd.DataFrame, prior_models: Sequence[str] = PRIORS
) -> Tuple[dict, dict]:
    """The replay's temperatures JSON and a report of the agreement checks across decoders and priors.

    The neural temperatures are computed under the first prior and must equal those under every other
    prior; the prior temperature of each prior is the first decoder's and must equal every other
    decoder's to 1e-12."""
    decoders = list(selections_by_decoder)
    first_prior = prior_models[0]
    temperatures: dict = {"neural": {}, "prior": {}}
    report: dict = {"t_neural_range": {}, "t_lm_mean_by_decoder_frame": {}}
    for decoder in decoders:
        selections = selections_by_decoder[decoder]
        neural = neural_temperatures(selections, priors, first_prior)
        for prior_model in prior_models[1:]:
            assert neural_temperatures(selections, priors, prior_model) == neural, (
                f"the neural temperatures of {decoder} differ between {first_prior} and {prior_model}"
            )
        temperatures["neural"][decoder] = neural
        report["t_neural_range"][decoder] = [float(min(neural.values())), float(max(neural.values()))]
        for prior_model in prior_models:
            report["t_lm_mean_by_decoder_frame"].setdefault(prior_model, {})[decoder] = prior_temperature(
                selections, priors, prior_model
            )
    report["t_lm_same_across_decoders"] = {}
    for prior_model, by_decoder in report["t_lm_mean_by_decoder_frame"].items():
        values = list(by_decoder.values())
        agree = bool(max(values) - min(values) < AGREEMENT)
        report["t_lm_same_across_decoders"][prior_model] = agree
        if not agree:
            raise SystemExit(f"the prior temperature of {prior_model} differs between decoders: {by_decoder}")
        temperatures["prior"][prior_model] = by_decoder[decoders[0]]
    temperatures["source"] = SOURCE
    return temperatures, report


def posterior_check(flashes: pd.DataFrame, selections: pd.DataFrame) -> dict:
    """Largest absolute difference between each stored ``p_neural`` and the final posterior its flash
    records give; the two tables must match one to one on (relative_path, trial_number)."""
    merged = flashes.merge(selections[KEY + ["p_neural"]], on=KEY, how="inner", validate="one_to_one")
    difference = max(
        float(np.abs(
            posterior_path(row.flash_scores, unpack_membership(row.flash_masks), row.artifact_free)[-1]
            - np.asarray(row.p_neural)
        ).max())
        for row in merged.itertuples()
    )
    return {
        "n_flash": int(len(flashes)), "n_selections": int(len(selections)), "n_matched": int(len(merged)),
        "max_abs_difference": difference,
    }


def ngram_equivalence_check(priors: pd.DataFrame) -> dict:
    """The character 5-gram rebuilt from the Brown corpus against every stored ``ngram5_kn`` row."""
    from authorship.priors import CharNgramKNPrior, load_brown_corpus

    stored_rows = priors[priors.prior_model == "ngram5_kn"]
    model = CharNgramKNPrior(order=5, corpus_text=load_brown_corpus())
    stored = np.stack(stored_rows.p_lm.map(np.asarray).to_numpy())
    fresh = np.stack([model.prior(context) for context in stored_rows.context_prefix])
    return {
        "n_contexts": int(len(stored_rows)),
        "max_abs_difference": float(np.abs(stored - fresh).max()),
        "top_symbol_agreement": int((stored.argmax(1) == fresh.argmax(1)).sum()),
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--intermediate", type=Path, default=INTERMEDIATE)
    parser.add_argument("--skip-ngram-check", action="store_true", help="leave out the 5-gram check (needs nltk)")
    arguments = parser.parse_args(argv)
    intermediate = arguments.intermediate

    priors = pd.read_parquet(intermediate / "priors.parquet")
    report: dict = {"ngram5_kn_equivalence": (
        None if arguments.skip_ngram_check else ngram_equivalence_check(priors)
    )}
    qwen = priors[priors.prior_model == "Qwen/Qwen2.5-32B"]
    report["qwen_stored_revision"] = sorted(set(map(str, qwen.checkpoint_revision)))
    print(json.dumps(report), flush=True)

    selections = {}
    for decoder, (flash_name, selection_name) in DECODER_FILES.items():
        selections[decoder] = pd.read_parquet(intermediate / selection_name)
        report[f"{decoder}_posterior_check"] = posterior_check(pd.read_parquet(intermediate / flash_name), selections[decoder])
        print(json.dumps({decoder: report[f"{decoder}_posterior_check"]}), flush=True)
    temperatures, agreement = build_temperatures(selections, priors)
    report.update(agreement)

    inputs = {name: sha256_file(intermediate / name)
              for pair in DECODER_FILES.values() for name in pair} | {"priors.parquet": sha256_file(intermediate / "priors.parquet")}
    report["provenance"] = {**code_provenance(), "environment": environment(), "inputs_sha256": dict(sorted(inputs.items()))}
    temperatures["provenance"] = {"code_sha": report["provenance"]["code_sha"], "inputs_sha256": report["provenance"]["inputs_sha256"]}

    out = arguments.out_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "temperatures.json").write_text(json.dumps(temperatures, indent=1))
    (out / "temperatures_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
