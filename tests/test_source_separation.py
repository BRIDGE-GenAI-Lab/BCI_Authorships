"""Fused-only warning features and the raised threshold (Table S65)."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import source_separation_value as ssv  # noqa: E402
from authorship import closed_loop as cl  # noqa: E402


def test_fused_only_reads_no_neural_or_prior_term():
    assert set(cl.FUSED_ONLY) < set(cl.LOCAL_BASELINE)
    assert not [c for c in cl.FUSED_ONLY if "neural" in c or "prior" in c or "disagreement" in c or "support" in c]


def _bank():
    rows = {"pass_index": 0, "participant": ["a", "b"], "message_id": "m", "position": 0, "attempt": 1}
    for i, name in enumerate(ssv.SWEEP):
        rows[f"{name}_correct"], rows[f"{name}_flashes"] = [i >= 2, True], 10.0 * (i + 1)
    return pd.DataFrame(rows)


def test_tuned_threshold_respects_the_budget_and_prefers_fewer_flashes_on_a_tie():
    names = list(ssv.SWEEP)
    assert ssv.choose_tuned(_bank(), ["a", "b"], 45.0)["name"] == names[2]
    assert ssv.choose_tuned(_bank(), ["a", "b"], 15.0)["name"] == names[0]
    assert not ssv.choose_tuned(_bank(), ["a", "b"], 5.0)["feasible"]


def test_threshold_is_chosen_without_the_held_out_participant():
    assert ssv.choose_tuned(_bank(), ["b"], 45.0)["name"] == list(ssv.SWEEP)[0]


def test_waiting_bank_reads_only_the_higher_threshold():
    from authorship import early_warning as ew
    bank = pd.DataFrame({"p1_correct": [False, True, True], "handoff_correct": [False, False, False],
                         "handoff_flashes": 1.0, "label": 0, "sweep_P1_9_correct": [True, False, True],
                         "sweep_P1_9_flashes": [30.0, 40.0, 50.0]})
    out = ssv.waiting_bank(bank, "sweep_P1_9")
    assert out["label"].tolist() == [ew.HARM, ew.BENEFIT, ew.label_of(True, True)]
    assert out["handoff_flashes"].tolist() == [30.0, 40.0, 50.0] and bank["label"].tolist() == [0, 0, 0]


def test_equal_speed_is_zero_for_a_policy_that_is_the_threshold_itself():
    def table(accuracy, flashes):
        return pd.DataFrame({"accuracy_per_attempt": accuracy, "flashes_per_attempt": flashes, "seconds_per_character": flashes})
    curve = {0.8: table([0.7, 0.8, 0.9], [40.0, 50.0, 60.0]), 0.9: table([0.8, 0.9, 1.0], [60.0, 70.0, 80.0])}
    middle = table([0.75, 0.85, 0.95], [50.0, 60.0, 70.0])
    better = middle.assign(accuracy_per_attempt=middle["accuracy_per_attempt"] + 0.02)
    out = ssv.equal_speed({"warning_baseline": middle, "warning_fused_only": better, "warning_source_blind": middle}, curve, 50)
    assert abs(out["warning_baseline"]["accuracy_per_attempt"]["estimate"]) < 1e-12
    assert abs(out["warning_fused_only"]["accuracy_per_attempt"]["estimate"] - 0.02) < 1e-12
    assert abs(out["warning_fused_only"]["accuracy_per_attempt"]["ci_low"] - 0.02) < 1e-9
