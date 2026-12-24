"""Tests for the outcomes by session-level archive agreement (scripts/agreement_subsets.py)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import agreement_subsets as ag  # noqa: E402
from run_stats import CLUSTER  # noqa: E402

DIGEST = Path(__file__).resolve().parents[1] / "results" / "digests" / "agreement_subsets_digest.json"


def _frame(rows) -> pd.DataFrame:
    """Rows of (participant, session, collection, agree, neural_correct, fused_correct)."""
    out = pd.DataFrame(rows, columns=[CLUSTER, "session_id", "collection", "agree", "neural_correct", "fused_correct"])
    out["rescue"] = (1 - out["neural_correct"]) * out["fused_correct"]
    out["capture"] = out["neural_correct"] * (1 - out["fused_correct"])
    out["wrong_to_wrong"] = 0
    out["archived_correct"] = out["agree"]
    out["ncf"] = 0.9
    out["prior_share"] = 0.1
    out["changed"] = out["rescue"] + out["capture"]
    out["net"] = out["rescue"] - out["capture"]
    return out


def test_threshold_is_inclusive_and_compared_in_integers():
    rows = [("a", "s1", "static", 1, 1, 1)] * 4 + [("a", "s1", "static", 0, 0, 0)]          # 4 of 5 = 0.80
    rows += [("a", "s2", "static", 1, 1, 1)] * 9 + [("a", "s2", "static", 0, 0, 0)]         # 9 of 10 = 0.90
    rows += [("b", "s1", "static", 1, 1, 1)] * 8 + [("b", "s1", "static", 0, 0, 0)] * 2     # 8 of 10 = 0.80
    rows += [("b", "s2", "static", 1, 1, 1)] * 17 + [("b", "s2", "static", 0, 0, 0)] * 3    # 17 of 20 = 0.85
    sessions = ag.session_agreement(_frame(rows)).set_index([CLUSTER, "session_id"])
    assert sessions.loc[("a", "s1"), "ge80"] and not sessions.loc[("a", "s1"), "ge90"]
    assert sessions.loc[("a", "s2"), "ge80"] and sessions.loc[("a", "s2"), "ge90"]
    assert sessions.loc[("b", "s1"), "ge80"] and not sessions.loc[("b", "s1"), "ge90"]
    assert sessions.loc[("b", "s2"), "ge80"] and not sessions.loc[("b", "s2"), "ge90"]


def test_membership_keeps_whole_sessions_and_nothing_else():
    rows = [("a", "s1", "static", 1, 1, 1)] * 5 + [("a", "s2", "dynamic", 0, 0, 1)] * 5
    frame = _frame(rows)
    sessions = ag.session_agreement(frame)
    mask = ag.membership_mask(frame, sessions, "ge90")
    assert mask.tolist() == [True] * 5 + [False] * 5
    assert ag.membership_mask(frame, sessions, "all_sessions").all()


def test_static_only_membership_can_differ_from_all_row_membership():
    rows = [("a", "s1", "static", 1, 1, 1)] * 9 + [("a", "s1", "dynamic", 0, 0, 0)] * 1 + [("a", "s1", "dynamic", 0, 0, 0)] * 3
    frame = _frame(rows)
    all_rows = ag.session_agreement(frame)
    static_only = ag.session_agreement(frame, (frame["collection"] == "static").to_numpy())
    assert not all_rows["ge90"].iloc[0] and static_only["ge90"].iloc[0]


def test_conditional_rates_leave_out_participants_with_an_empty_denominator():
    rows = [("a", "s1", "static", 1, 1, 1)] * 4                      # no neural error
    rows += [("b", "s1", "static", 0, 0, 1), ("b", "s1", "static", 0, 0, 0)]  # one rescued of two errors
    block = ag.cell_block(_frame(rows), n_replicates=30, seed=1)
    assert block["eligible_participants"]["rescue_per_neural_error"] == 1
    assert block["percent_participant_weighted"]["rescue_per_neural_error"]["estimate"] == pytest.approx(50.0)
    assert block["rescues_over_neural_errors"] == [1, 2]


def test_empty_subset_has_no_rates():
    assert ag.cell_block(_frame([("a", "s1", "static", 1, 1, 1)]).iloc[0:0], n_replicates=10, seed=1) == {"n_selections": 0}


def test_within_person_contrast_uses_only_participants_with_both_sets():
    rows = [("a", "s1", "static", 1, 1, 1)] * 3 + [("a", "s2", "static", 0, 0, 1)] * 3   # a in both sets
    rows += [("b", "s1", "static", 1, 1, 1)] * 3                                        # b only inside
    frame = _frame(rows)
    member = np.array([True] * 3 + [False] * 3 + [True] * 3)
    out = ag.within_person(frame, member, n_replicates=30, seed=1)
    assert out["eligible_participants"]["rescue"] == 1
    # a: rescue rate 0 inside, 1 outside -> inside minus outside = -100 points
    assert out["points_inside_minus_outside"]["rescue"]["estimate"] == pytest.approx(-100.0)


@pytest.mark.skipif(not DIGEST.exists(), reason="digest not generated in this checkout")
def test_stored_digest_reproduces_the_logistic_table_and_counts():
    digest = json.loads(DIGEST.read_text())
    assert digest["checks"]["reproduces_logistic_table_s35"]["n_mismatches"] == 0
    for decoder, block in digest["by_decoder"].items():
        assert block["sessions"]["n_sessions"] == 115
        for membership in block["cells"].values():
            cell = membership["all"]
            if cell["n_selections"]:
                assert cell["n_neural_errors"] + cell["n_neural_correct"] == cell["n_selections"]
