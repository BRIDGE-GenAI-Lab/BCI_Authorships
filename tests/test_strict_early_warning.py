"""The copy-spelling early-warning part with strictly nested thresholds (scripts/strict_early_warning.py)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))

import dynamic_stopping as ds  # noqa: E402
import ncf_early_warning as nw  # noqa: E402
import strict_early_warning as sew  # noqa: E402

DIGESTS = PROJECT / "results" / "digests"


def test_the_strict_rerun_never_takes_the_stored_name(tmp_path):
    assert sew.digest_output(None).name == "ncf_early_warning_strict_digest.json"
    for folder in (DIGESTS, PROJECT / "output", tmp_path):
        with pytest.raises(SystemExit, match="stored digest name"):
            sew.digest_output(folder / "ncf_early_warning_digest.json")
    assert sew.digest_output(tmp_path / "x.json") == tmp_path / "x.json"


def test_the_thresholds_the_rerun_uses_are_the_strict_choices_and_differ_from_the_stored():
    stored = json.loads(sew.STORED_CHOICES.read_text())
    strict = json.loads(sew.CHOICES.read_text())
    assert sew.CHOICES.name == "dynamic_stopping_strict_digest.json"
    assert sew.STORED_CHOICES.name == "dynamic_stopping_digest.json"
    differences = sew.threshold_differences(stored, strict, nw.PRIORS)
    assert differences, "the strict choices equal the stored ones: the rerun would repeat the stored run"
    for prior in nw.PRIORS:
        a, b = nw.stored_choices(stored, prior), nw.stored_choices(strict, prior)
        assert a["folds"] == b["folds"]
        assert a["by_participant"].keys() == b["by_participant"].keys()
    for row in differences:
        strict_value = nw.stored_choices(strict, row["prior"])["by_fold"][row["fold"]]._asdict()[row["rule"]]
        assert strict_value == row["strict"] != row["stored"]


def test_interval_pairs_read_every_interval_beside_its_stored_value():
    stored = {"arms": {"ncf": {"accuracy": {"estimate": 0.5, "ci_low": 0.4, "ci_high": 0.6, "replicates": 200},
                               "sweep": {"points": [1, 2]}}}, "seconds": 3}
    strict = {"arms": {"ncf": {"accuracy": {"estimate": 0.55, "ci_low": 0.42, "ci_high": 0.61, "replicates": 200},
                               "sweep": {"points": [3]}}}, "seconds": 9}
    pairs = sew.interval_pairs(stored, strict)
    assert [p["path"] for p in pairs] == ["arms.ncf.accuracy"]
    assert pairs[0]["strict_minus_stored_estimate"] == pytest.approx(0.05)
    assert pairs[0]["stored"] == {"estimate": 0.5, "ci_low": 0.4, "ci_high": 0.6}


def test_an_unreadable_interval_is_paired_without_a_difference():
    stored = {"arms": {"ncf": {"minus_P1_at_target_accuracy": {"estimate": 0.01, "ci_low": 0.0, "ci_high": 0.02}}}}
    strict = {"arms": {"ncf": {"minus_P1_at_target_accuracy": {"estimate": None, "ci_low": None, "ci_high": None}}}}
    pairs = sew.interval_pairs(stored, strict)
    assert pairs[0]["strict_minus_stored_estimate"] is None
    assert pairs[0]["strict"]["estimate"] is None
    pairs = sew.interval_pairs(strict, stored)
    assert pairs[0]["strict_minus_stored_estimate"] is None


def test_the_run_builds_every_fold_on_the_strict_choices(tmp_path, monkeypatch):
    seen = {}

    def fake_prior(model, settings, choices):
        seen[model] = choices
        return {"engine_check": {}, "missing": {}, "sequence_length_counts": {}, "calibration_by_fold": [],
                "n_attempts_true": 1, "n_attempts_permuted": 1, "prepared": {"true": None, "permuted": None}}

    for name in ds.BLAS_VARIABLES:
        monkeypatch.setenv(name, "1")
    monkeypatch.setattr(nw, "copy_spelling_prior", fake_prior)
    monkeypatch.setattr(nw, "run_setting", lambda *a, **k: {})
    monkeypatch.setattr(nw, "setting_block", lambda *a, **k: {"arms": {}})
    monkeypatch.setattr(nw, "event_detail", lambda prep: {})
    monkeypatch.setattr(sew, "code_provenance", lambda: {"code_sha": "x", "code_dirty": False})
    monkeypatch.setattr(sew, "environment", lambda: {})
    monkeypatch.setattr(sew, "sha256_file", lambda path: "sha")
    monkeypatch.setattr(sew, "require_pinned_environment", lambda allow=False: {})
    output = tmp_path / "smoke.json"
    sew.main(["--participants", "5", "--output", str(output)])
    written = json.loads(output.read_text())
    strict = json.loads(sew.CHOICES.read_text())
    stored = json.loads(sew.STORED_CHOICES.read_text())
    assert not written["complete_run"]
    assert written["threshold_source"]["file"] == "dynamic_stopping_strict_digest.json"
    for prior in nw.PRIORS:
        assert seen[prior]["by_fold"] == nw.stored_choices(strict, prior)["by_fold"]
    assert seen["Qwen/Qwen2.5-32B"]["by_fold"] != nw.stored_choices(stored, "Qwen/Qwen2.5-32B")["by_fold"]
    assert {(d["prior"], d["fold"], d["rule"]) for d in written["thresholds_differing_from_stored"]} == {
        (d["prior"], d["fold"], d["rule"]) for d in sew.threshold_differences(stored, strict, nw.PRIORS)}


def test_a_smoke_run_refuses_the_default_output(monkeypatch):
    for name in ds.BLAS_VARIABLES:
        monkeypatch.setenv(name, "1")
    monkeypatch.setattr(sew, "require_pinned_environment", lambda allow=False: {})
    with pytest.raises(SystemExit, match="smoke run"):
        sew.main(["--participants", "5"])
