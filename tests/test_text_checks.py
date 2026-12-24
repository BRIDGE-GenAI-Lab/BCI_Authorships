# tests/test_text_checks.py
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import text_checks  # noqa: E402
from text_checks import (  # noqa: E402
    build_digest,
    permutation_control_cells,
    reproduction_check,
    unweighted_median_prior_share,
)

PROJECT = Path(__file__).resolve().parents[1]


def test_unweighted_median_prior_share_is_the_median_of_one_minus_ncf():
    # Odd count: the middle selection. Even count: the mean of the two middle ones.
    assert unweighted_median_prior_share([0.9, 0.99, 0.5]) == pytest.approx(0.1)
    assert unweighted_median_prior_share([0.9, 0.99, 0.5, 1.0]) == pytest.approx((0.01 + 0.1) / 2)
    # Every selection counts once: one participant with many selections moves it.
    assert unweighted_median_prior_share([0.99] * 5 + [0.5]) == pytest.approx(0.01)
    with pytest.raises(ValueError):
        unweighted_median_prior_share([])


def test_reproduction_check_passes_only_within_the_tolerance():
    assert reproduction_check("x", 0.0856442512900103, 0.08564425129001019, "p")["passes"]
    off = reproduction_check("x", 0.0856442513, 0.08564425129001019, "p")
    assert not off["passes"] and off["abs_difference"] > 1e-12
    assert reproduction_check("x", 1.0, 1.0, "p")["abs_difference"] == 0.0


def _ladder(entries):
    return {"by_decoder": {
        decoder: {"permutation_control": {"strata": {
            stratum: {"permuted_context_null": {
                "n_permutations": 200, "phantom_agreement_p_value": ph, "ncf_p_value_lower_tail": ncf}}
            for stratum, (ph, ncf) in strata.items()}}}
        for decoder, strata in entries.items()}}


def test_permutation_control_cells_counts_each_arm_in_its_own_tail():
    ladder = _ladder({
        "logistic": {"full": (0.0, 0.0), "static": (0.0, 0.115)},
        "pool": {"full": (0.0, 0.04), "online_ge_70": (0.01, 0.07)},
    })
    cells = permutation_control_cells(ladder)
    assert cells["n_cells"] == 4
    assert cells["n_cells_phantom_agreement_above_every_draw"] == 3
    assert cells["n_cells_ncf_lower_tail_p_at_least_0_05"] == 2
    assert cells["n_cells_ncf_lower_tail_p_below_0_05"] == 2
    assert cells["cells_ncf_lower_tail_p_at_least_0_05"] == ["logistic/static", "pool/online_ge_70"]
    assert cells["n_permutations"] == [200]


def test_permutation_control_cells_on_the_stored_ladder_digest_is_six_of_eighteen():
    ladder = json.loads((PROJECT / "results" / "digests" / "decoder_ladder_digest.json").read_text())
    cells = permutation_control_cells(ladder)
    assert cells["n_cells"] == 18
    assert cells["n_cells_phantom_agreement_above_every_draw"] == 18
    assert cells["n_cells_ncf_lower_tail_p_at_least_0_05"] == 6


def test_build_digest_carries_value_definition_code_sha_environment_and_the_check():
    check = reproduction_check("x", 0.5, 0.5, "p")
    digest = build_digest(
        median=0.0289, mean=0.0897, participant_mean=0.0856, n_selections=3373, n_participants=47,
        checks=[check], cells={"n_cells": 18}, code_sha="abc", script_sha256="def",
        environment={"python": "3.9.6"}, inputs_sha256={"selections.parquet": "00"},
    )
    block = digest["unweighted_median_prior_share"]
    assert block["value"] == 0.0289 and block["percent_rounded_1dp"] == 2.9
    assert "unweighted median" in block["definition"].lower() and "1 - NCF" in block["definition"]
    assert digest["code_sha"] == "abc" and digest["environment"] == {"python": "3.9.6"}
    assert digest["reproduction_check"]["all_pass"] is True
    failing = build_digest(
        median=0.0289, mean=0.0897, participant_mean=0.0856, n_selections=3373, n_participants=47,
        checks=[check, reproduction_check("y", 0.5, 0.6, "q")], cells={}, code_sha=None,
        script_sha256="def", environment={}, inputs_sha256={},
    )
    assert failing["reproduction_check"]["all_pass"] is False
    json.dumps(digest, allow_nan=False)


def test_the_stored_text_checks_digest_records_a_passing_reproduction_and_the_quoted_value():
    path = PROJECT / "results" / "digests" / "text_checks_digest.json"
    digest = json.loads(path.read_text())
    check = digest["reproduction_check"]
    assert check["all_pass"] is True and check["tolerance"] == 1e-12
    for entry in check["checks"]:
        assert entry["abs_difference"] <= 1e-12
    block = digest["unweighted_median_prior_share"]
    assert block["n_selections"] == 3373
    assert 0.0 < block["value"] < 1.0
    # The median is the number the paper quotes as "unweighted median prior share".
    assert block["percent_rounded_1dp"] == round(100 * block["value"], 1)
    revision = json.loads((PROJECT / "results" / "digests" / "revision_digest.json").read_text())
    stored = revision["full_cohort_outcomes"]["prior_share"]["estimate"]
    assert abs(block["participant_weighted_mean_prior_share"] - stored) <= 1e-12


# --- the constants block -----------------------------------------------------------------------


def test_imported_constant_records_value_module_and_attribute():
    entry = text_checks.imported_constant("a constant", "math", "tau")
    assert entry["value"] == pytest.approx(6.283185307179586)
    assert (entry["source"], entry["module"], entry["attribute"]) == ("imported", "math", "tau")
    assert entry["description"] == "a constant"


def test_imported_constant_reads_a_parameter_default_and_a_tuple_index():
    def fold(frame, n_folds: int = 5, seed: int = 0):
        return frame

    import types

    module = types.ModuleType("fake_module_for_text_checks")
    module.fold = fold
    module.PROBABILITIES = (1.0, 0.8)
    sys.modules["fake_module_for_text_checks"] = module
    try:
        entry = text_checks.imported_constant("folds", "fake_module_for_text_checks", "fold", parameter="n_folds")
        assert entry["value"] == 5 and entry["parameter"] == "n_folds"
        entry = text_checks.imported_constant("p", "fake_module_for_text_checks", "PROBABILITIES", index=1)
        assert entry["value"] == 0.8 and entry["index"] == 1
    finally:
        del sys.modules["fake_module_for_text_checks"]


def test_literal_constant_records_file_line_and_text_and_stops_when_the_code_moves(tmp_path):
    source = tmp_path / "config.py"
    source.write_text("import os\n\nTHRESHOLD_UV = 150.0\nCHANNELS = (\n    'Fz',\n    'Cz',\n)\n")
    entry = text_checks.literal_constant("limit", source, 3, r"THRESHOLD_UV = ([\d.]+)", reason="needs mne")
    assert entry["value"] == 150.0 and entry["line"] == 3 and entry["file"].endswith("config.py")
    assert entry["text"] == "THRESHOLD_UV = 150.0" and entry["source"].startswith("literal")
    assert entry["reason"] == "needs mne"
    # A tuple is counted, not imported.
    counted = text_checks.literal_length("how many", source, 4, "CHANNELS", reason="needs mne")
    assert counted["value"] == 2 and counted["line"] == 4 and counted["counted"] == "len(CHANNELS)"
    with pytest.raises(SystemExit):
        text_checks.literal_constant("limit", source, 4, r"THRESHOLD_UV = ([\d.]+)", reason="x")
    with pytest.raises(SystemExit):
        text_checks.literal_length("how many", source, 3, "CHANNELS", reason="x")


def test_the_stored_constants_block_names_every_constant_and_its_source():
    digest = json.loads((PROJECT / "results" / "digests" / "text_checks_digest.json").read_text())
    constants = digest["constants"]
    expected = {
        "n_symbols": 36, "seconds_per_flash": 0.25, "pause_seconds": 3.5, "flashes_per_bin": 18,
        "n_calibration_folds": 5, "n_veto_folds": 5, "resample_hz": 128.0, "artifact_threshold_uv": 150.0,
        "n_priors": 25, "bootstrap_replicates": 2000, "epoch_ms": 800, "flash_onset_interval_ms": 250,
        "confident_neural_p": 0.5, "n_online_channels": 8, "n_shared_channels": 16,
        "permutation_seed_start": 0, "dynamic_permutation_seed_start": 0, "reliable_share": 0.95,
        "identity_temperature": 1.0, "notice_probability_lower": 0.8, "utility_accuracy_scale": 2.0,
        "utility_accuracy_offset": 1.0, "utility_chance_accuracy": 0.5,
    }
    for key, value in expected.items():
        assert constants[key]["value"] == value, key
    for key, entry in constants.items():
        assert entry["description"], key
        if entry["source"] == "imported":
            assert entry["module"] and entry["attribute"], key
        else:
            assert entry["source"].startswith("literal") and entry["file"] and entry["line"] and entry["reason"], key
            assert entry["text"], key


def test_build_digest_records_the_producing_files_and_whether_the_tree_was_clean():
    check = reproduction_check("x", 0.5, 0.5, "p")
    digest = build_digest(
        median=0.0289, mean=0.0897, participant_mean=0.0856, n_selections=3373, n_participants=47,
        checks=[check], cells={}, code_sha="abc", script_sha256="def", environment={},
        inputs_sha256={}, code_files_sha256={"scripts/text_checks.py": "def"}, code_dirty=False,
    )
    assert digest["code_files_sha256"] == {"scripts/text_checks.py": "def"}
    assert digest["code_dirty"] is False
    bare = build_digest(
        median=0.0289, mean=0.0897, participant_mean=0.0856, n_selections=3373, n_participants=47,
        checks=[check], cells={}, code_sha="abc", script_sha256="def", environment={}, inputs_sha256={},
    )
    assert "code_files_sha256" not in bare and "code_dirty" not in bare

