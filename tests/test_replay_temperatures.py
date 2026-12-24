"""The held-out temperatures the closed-loop replay is run with (scripts/replay_temperatures.py)."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))

import replay_temperatures as rt  # noqa: E402
from authorship.calibration import calibrated_fusion_frame  # noqa: E402
from authorship.grid import SYMBOLS  # noqa: E402
from run_stats import CLUSTER, primary_prior_frame  # noqa: E402

DIGEST = PROJECT / "results" / "digests" / "free_composition_digest.json"
INTERMEDIATE = PROJECT / "output" / "intermediate"
REAL_DATA = pytest.mark.skipif(
    not all((INTERMEDIATE / name).exists() for name in (
        "priors.parquet", "selections.parquet", "selections_swlda8.parquet",
        "flash_logistic.parquet", "flash_swlda8.parquet")),
    reason="the intermediate tables are not distributed with the repository",
)


def _toy(n_participants=6, per_participant=7, seed=0):
    """Selections and two priors for a toy cohort: one row per selection, a prior row per context."""
    rng = np.random.default_rng(seed)
    rows, priors = [], []
    for participant in range(n_participants):
        for trial in range(per_participant):
            target = int(rng.integers(36))
            neural = rng.dirichlet(np.ones(36) * 0.3)
            neural[target] += 0.5
            neural /= neural.sum()
            context = f"p{participant}t{trial}"
            rows.append({CLUSTER: f"S:P_{participant:02d}", "target_symbol": SYMBOLS[target],
                         "context_prefix": context, "p_neural": neural})
            for model, concentration in (("ngram5_kn", 0.5), ("Qwen/Qwen2.5-32B", 0.2)):
                lm = rng.dirichlet(np.ones(36) * concentration)
                lm[target] += 0.3
                priors.append({"prior_model": model, "context_prefix": context, "p_lm": lm / lm.sum()})
    return pd.DataFrame(rows), pd.DataFrame(priors)


def test_neural_temperatures_are_one_per_participant_and_equal_under_every_prior():
    selections, priors = _toy()
    by_prior = {model: rt.neural_temperatures(selections, priors, model) for model in ("ngram5_kn", "Qwen/Qwen2.5-32B")}
    assert set(by_prior["ngram5_kn"]) == set(selections[CLUSTER])
    assert by_prior["ngram5_kn"] == by_prior["Qwen/Qwen2.5-32B"]
    frame = calibrated_fusion_frame(primary_prior_frame(selections, priors, "ngram5_kn"), CLUSTER)
    assert by_prior["ngram5_kn"] == frame.groupby(CLUSTER)["t_neural_used"].first().to_dict()


def test_prior_temperature_is_the_mean_held_out_temperature_over_selections():
    selections, priors = _toy()
    frame = calibrated_fusion_frame(primary_prior_frame(selections, priors, "Qwen/Qwen2.5-32B"), CLUSTER)
    assert rt.prior_temperature(selections, priors, "Qwen/Qwen2.5-32B") == float(frame["t_lm_used"].mean())
    # selection-weighted mean of the five held-out fold temperatures
    folds = frame.attrs["fold_temperatures"]
    weighted = sum(f["t_lm"] * f["n_held_out"] for f in folds) / sum(f["n_held_out"] for f in folds)
    assert rt.prior_temperature(selections, priors, "Qwen/Qwen2.5-32B") == pytest.approx(weighted, abs=1e-12)


def test_a_participant_with_two_neural_temperatures_is_refused(monkeypatch):
    selections, priors = _toy()
    original = rt.calibrated_fusion_frame

    def split_participant(frame, group, *args, **kwargs):
        result = original(frame, group, *args, **kwargs)
        result.loc[result.index[0], "t_neural_used"] += 0.1
        return result

    monkeypatch.setattr(rt, "calibrated_fusion_frame", split_participant)
    with pytest.raises(AssertionError, match="one neural temperature"):
        rt.neural_temperatures(selections, priors, "ngram5_kn")


def test_build_gives_the_replay_format_and_records_the_agreement_across_decoders():
    selections, priors = _toy()
    other = selections.copy()
    temperatures, report = rt.build_temperatures(
        {"swlda8": selections, "logistic": other}, priors, ("ngram5_kn", "Qwen/Qwen2.5-32B"))
    assert set(temperatures) >= {"neural", "prior", "source"}
    assert set(temperatures["neural"]) == {"swlda8", "logistic"}
    assert set(temperatures["prior"]) == {"ngram5_kn", "Qwen/Qwen2.5-32B"}
    assert all(isinstance(v, float) for v in temperatures["prior"].values())
    assert report["t_lm_same_across_decoders"] == {"ngram5_kn": True, "Qwen/Qwen2.5-32B": True}
    json.dumps(temperatures)


def test_build_refuses_a_prior_temperature_that_differs_between_decoder_frames():
    selections, priors = _toy()
    shorter = selections.iloc[: len(selections) - 3].copy()  # a different selection set changes the folds
    with pytest.raises(SystemExit, match="differs between decoders"):
        rt.build_temperatures({"swlda8": selections, "logistic": shorter}, priors, ("Qwen/Qwen2.5-32B",))


def _toy_flashes(n_selections=5, n_flashes=14, seed=1):
    """Flash records whose accumulated posterior is the stored p_neural of each selection."""
    from authorship.flashes import pack_membership, posterior_path

    rng = np.random.default_rng(seed)
    flash_rows, selection_rows = [], []
    for index in range(n_selections):
        membership = (rng.random((n_flashes, 36)) < 0.15).astype(float)
        scores = rng.normal(size=n_flashes)
        usable = rng.random(n_flashes) < 0.9
        key = {"relative_path": f"S/{index}.edf", "trial_number": index}
        flash_rows.append({**key, "flash_scores": scores, "flash_masks": pack_membership(membership),
                           "artifact_free": usable})
        selection_rows.append({**key, "p_neural": posterior_path(scores, membership, usable)[-1]})
    return pd.DataFrame(flash_rows), pd.DataFrame(selection_rows)


def test_posterior_check_is_zero_when_the_flash_records_rebuild_the_stored_posterior():
    flashes, selections = _toy_flashes()
    check = rt.posterior_check(flashes, selections)
    assert check["n_flash"] == check["n_selections"] == check["n_matched"] == 5
    assert check["max_abs_difference"] < 1e-12


def test_posterior_check_sees_a_stored_posterior_the_flash_records_do_not_rebuild():
    flashes, selections = _toy_flashes()
    wrong = selections.copy()
    wrong.at[0, "p_neural"] = np.full(36, 1 / 36)
    assert rt.posterior_check(flashes, wrong)["max_abs_difference"] > 0.01


def test_posterior_check_refuses_flash_records_that_do_not_match_the_selections_one_to_one():
    flashes, selections = _toy_flashes()
    with pytest.raises(Exception):
        rt.posterior_check(pd.concat([flashes, flashes.iloc[:1]], ignore_index=True), selections)


@REAL_DATA
def test_the_script_reproduces_the_temperatures_the_replay_was_run_with():
    """Recomputed from the intermediate tables, every temperature equals, to the last bit, the one the
    digest records for the fixed-decision cells it was run with."""
    digest = json.loads(DIGEST.read_text())
    stored_neural, stored_prior = {}, {}
    for cell in digest["cells"].values():
        if cell["decision"] != "fixed":
            continue
        assert isinstance(cell["neural_temperature"], dict)
        stored_neural.setdefault(cell["decoder"], cell["neural_temperature"])
        assert stored_neural[cell["decoder"]] == cell["neural_temperature"]
        stored_prior.setdefault(cell["prior"], cell["prior_temperature"])
        assert stored_prior[cell["prior"]] == cell["prior_temperature"]
    selections = {
        "swlda8": pd.read_parquet(INTERMEDIATE / "selections_swlda8.parquet"),
        "logistic": pd.read_parquet(INTERMEDIATE / "selections.parquet"),
    }
    priors = pd.read_parquet(INTERMEDIATE / "priors.parquet")
    temperatures, report = rt.build_temperatures(selections, priors, ("ngram5_kn", "Qwen/Qwen2.5-32B"))
    assert temperatures["neural"] == stored_neural
    assert temperatures["prior"] == stored_prior
    assert report["t_lm_same_across_decoders"] == {"ngram5_kn": True, "Qwen/Qwen2.5-32B": True}


@REAL_DATA
def test_the_script_reproduces_the_temperature_file_the_replay_read():
    stored = PROJECT / "output" / "free_composition" / "temperatures.json"
    if not stored.exists():
        pytest.skip("the temperature file of the replay run is not in this checkout")
    expected = json.loads(stored.read_text())
    selections = {
        "swlda8": pd.read_parquet(INTERMEDIATE / "selections_swlda8.parquet"),
        "logistic": pd.read_parquet(INTERMEDIATE / "selections.parquet"),
    }
    priors = pd.read_parquet(INTERMEDIATE / "priors.parquet")
    temperatures, _ = rt.build_temperatures(selections, priors, ("ngram5_kn", "Qwen/Qwen2.5-32B"))
    assert temperatures["neural"] == expected["neural"]
    assert temperatures["prior"] == expected["prior"]
    assert temperatures["source"] == expected["source"]


@REAL_DATA
def test_the_flash_records_rebuild_each_decoders_stored_posterior():
    for decoder, (flash_name, selection_name) in rt.DECODER_FILES.items():
        flashes = pd.read_parquet(INTERMEDIATE / flash_name)
        selections = pd.read_parquet(INTERMEDIATE / selection_name)
        check = rt.posterior_check(flashes, selections)
        assert check["n_matched"] == check["n_selections"] == check["n_flash"] == len(selections), decoder
        assert check["max_abs_difference"] < 1e-12, decoder


@REAL_DATA
def test_the_five_gram_rebuilds_every_stored_prior_row():
    pytest.importorskip("nltk")
    priors = pd.read_parquet(INTERMEDIATE / "priors.parquet")
    try:
        check = rt.ngram_equivalence_check(priors)
    except LookupError:
        pytest.skip("the nltk Brown corpus is not installed")
    assert check["n_contexts"] == check["top_symbol_agreement"] == 951
    assert check["max_abs_difference"] == 0.0


@REAL_DATA
def test_the_command_writes_the_temperatures_and_a_report_with_its_provenance(tmp_path):
    rt.main(["--out-dir", str(tmp_path), "--skip-ngram-check"])
    written = json.loads((tmp_path / "temperatures.json").read_text())
    report = json.loads((tmp_path / "temperatures_report.json").read_text())
    stored = json.loads(DIGEST.read_text())
    fixed = {c["decoder"]: c["neural_temperature"] for c in stored["cells"].values() if c["decision"] == "fixed"}
    assert written["neural"] == fixed
    assert written["provenance"]["inputs_sha256"] == report["provenance"]["inputs_sha256"]
    assert set(report["provenance"]["code_files_sha256"]) >= {"scripts/replay_temperatures.py"}
    assert report["ngram5_kn_equivalence"] is None
    for decoder in rt.DECODER_FILES:
        assert report[f"{decoder}_posterior_check"]["max_abs_difference"] < 1e-12
    assert report["provenance"]["environment"]["python"]
