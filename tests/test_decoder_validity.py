"""Tests for the decoder-validity measures (scripts/decoder_validity.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from decoder_validity import (  # noqa: E402
    DECISION_LAG_FLASHES,
    HEADLINE_CANDIDATES,
    bootstrap_statistics,
    collection_stratum,
    count_values,
    headline_decoder,
    informative_stopping_gap,
    pairwise_agreement,
    session_near_ceiling,
    stopping_concordance,
    top_two_tied,
)
from run_stats import CLUSTER, cluster_bootstrap  # noqa: E402

N = 36


def _row(top: float, symbol: int = 0) -> np.ndarray:
    row = np.full(N, (1.0 - top) / (N - 1))
    row[symbol] = top
    return row


def _path(tops, symbols=0) -> np.ndarray:
    if np.isscalar(symbols):
        symbols = [symbols] * len(tops)
    return np.stack([_row(top, symbol) for top, symbol in zip(tops, symbols)])


# ---------------------------------------------------------------- collection stratum


def test_collection_stratum_covers_all_nine_cells():
    static = [("StudyB", "CB"), ("StudyF", "Static"), ("StudyL", "CB"), ("StudyL", "CBCol"), ("StudyL", "RC")]
    dynamic = [("StudyF", "Dyn"), ("StudyF", "DynBigram"), ("StudyN", "Dry"), ("StudyN", "Wet")]
    assert [collection_stratum(*cell) for cell in static] == ["static"] * 5
    assert [collection_stratum(*cell) for cell in dynamic] == ["dynamic"] * 4


@pytest.mark.parametrize(
    "study, condition",
    [("StudyB", "RC"), ("StudyF", "CB"), ("StudyN", "Static"), ("StudyX", "CB"), ("StudyL", "cb")],
)
def test_collection_stratum_rejects_unknown(study, condition):
    with pytest.raises(ValueError):
        collection_stratum(study, condition)


# ---------------------------------------------------------------- pairwise agreement


def test_pairwise_agreement_values():
    # 2 x 2 table of correctness: both right 3, only a 1, only b 1, both wrong 3 -> phi = (9 - 1) / 16.
    correct_a = np.array([1, 1, 1, 0, 0, 0, 1, 0], dtype=bool)
    correct_b = np.array([1, 1, 0, 0, 0, 1, 1, 0], dtype=bool)
    symbol_a = np.array(["A", "A", "A", "B", "C", "F", "A", "D"])
    symbol_b = np.array(["A", "A", "G", "B", "E", "A", "A", "D"])
    result = pairwise_agreement(correct_a, correct_b, symbol_a, symbol_b)
    assert result["phi"] == pytest.approx(0.5)
    # Same symbol: the three both-right selections and two of the three both-wrong ones.
    assert result["agreement"] == pytest.approx(5 / 8)
    assert result["both_wrong"] == pytest.approx(3 / 8)
    assert result["same_wrong_given_both_wrong"] == pytest.approx(2 / 3)
    assert result["expected_agreement_independent"] == pytest.approx(0.5 * 0.5 + 0.5 * 0.5 / 35)


def test_pairwise_agreement_uncorrelated_and_undefined():
    result = pairwise_agreement(
        np.array([1, 1, 0, 0], dtype=bool), np.array([1, 0, 1, 0], dtype=bool),
        np.array(["A", "A", "B", "C"]), np.array(["A", "D", "A", "C"]),
    )
    assert result["phi"] == pytest.approx(0.0)
    assert result["same_wrong_given_both_wrong"] == pytest.approx(1.0)
    # A decoder that is always right has no variance: phi is missing, not zero, and with no
    # selection where both are wrong the same-wrong rate is missing too.
    constant = pairwise_agreement(
        np.ones(4, dtype=bool), np.array([1, 0, 1, 0], dtype=bool),
        np.array(["A"] * 4), np.array(["A", "B", "A", "C"]),
    )
    assert np.isnan(constant["phi"])
    assert np.isnan(constant["same_wrong_given_both_wrong"])
    assert constant["agreement"] == pytest.approx(0.5)


def test_pairwise_agreement_rejects_unequal_lengths():
    with pytest.raises(ValueError):
        pairwise_agreement(np.ones(3, bool), np.ones(4, bool), np.array(["A"] * 3), np.array(["A"] * 4))


# ---------------------------------------------------------------- stopping concordance


def _crossing_path(n_flashes: int, crossing: int | None) -> np.ndarray:
    """Top probability 0.5 before the 1-based flash ``crossing`` and 0.95 from it on."""
    tops = [0.95 if crossing is not None and flash >= crossing else 0.5 for flash in range(1, n_flashes + 1)]
    return _path(tops)


def test_stopping_concordance_exact_and_cap():
    assert DECISION_LAG_FLASHES == 3
    # Online decision lag of one flash: crossing at flash 30, 31 flashes recorded -> exact.
    one = stopping_concordance(_crossing_path(31, 30), recorded_n=31, cap_n=126, lag=1)
    assert one["predicted_n"] == 30
    assert one["capped"] is False
    assert one["exact"] is True and one["within_one"] is True
    # Default lag (the 800 ms epoch spans three further 250 ms flash onsets).
    exact = stopping_concordance(_crossing_path(33, 30), recorded_n=33, cap_n=126)
    assert exact["exact"] is True and exact["within_one"] is True and exact["offset"] == 0
    near = stopping_concordance(_crossing_path(34, 30), recorded_n=34, cap_n=126)
    assert near["exact"] is False and near["within_one"] is True and near["offset"] == 1
    far = stopping_concordance(_crossing_path(40, 30), recorded_n=40, cap_n=126)
    assert far["exact"] is False and far["within_one"] is False and far["offset"] == 7
    # Recorded 127 with cap 126: a cap hit, reported separately (no exact / within-one verdict).
    capped = stopping_concordance(_crossing_path(127, None), recorded_n=127, cap_n=126)
    assert capped["capped"] is True
    assert capped["predicted_n"] is None
    assert capped["exact"] is None and capped["within_one"] is None
    assert capped["cap_concordant"] is True
    assert capped["online_decision_n"] == 126
    early = stopping_concordance(_crossing_path(127, 30), recorded_n=127, cap_n=126)
    assert early["capped"] is True and early["cap_concordant"] is False


def test_stopping_concordance_no_crossing_before_online_stop():
    result = stopping_concordance(_crossing_path(50, None), recorded_n=50, cap_n=126)
    assert result["capped"] is False
    assert result["predicted_n"] is None
    assert result["exact"] is False and result["within_one"] is False
    assert result["offset"] is None
    # The replayed decision falls back to the last recorded flash.
    assert result["replay_decision_n"] == 50
    assert result["online_decision_n"] == 47


def test_stopping_concordance_symbols_at_decisions():
    tops = [0.5] * 29 + [0.95] * 11
    symbols = [4] * 29 + [7] * 11
    result = stopping_concordance(_path(tops, symbols), recorded_n=40, cap_n=126)
    assert result["replay_symbol"] == 7  # argmax at the predicted stop (flash 30)
    assert result["online_decision_n"] == 37
    assert result["symbol_at_online_decision"] == 7


def test_stopping_concordance_rejects_length_mismatch():
    with pytest.raises(ValueError):
        stopping_concordance(_crossing_path(30, None), recorded_n=31, cap_n=126)


# ---------------------------------------------------------------- informative stopping


def test_informative_stopping_gap():
    target = 3
    # A crosses 0.9 at flash 5 on the target.
    path_a = _path([0.4] * 4 + [0.92] * 16, target)
    # B points at a wrong symbol until flash 9, then at the target, crossing 0.9 at flash 12.
    path_b = _path([0.3] * 8 + [0.6] * 3 + [0.95] * 9, [10] * 8 + [target] * 12)
    gap = informative_stopping_gap(path_a, path_b, target)
    assert gap["t_a"] == 5 and gap["a_capped"] is False
    assert gap["a_correct_at_t_a"] is True
    assert gap["b_correct_at_t_a"] is False
    assert gap["t_b"] == 12 and gap["b_capped"] is False
    assert gap["b_correct_at_t_b"] is True
    assert gap["b_correct_full"] is True
    assert gap["b_no_evidence_at_t_a"] is False


def test_informative_stopping_gap_never_crossing_and_uniform():
    uniform = np.full((6, N), 1.0 / N)
    gap = informative_stopping_gap(_path([0.5] * 6, 2), uniform, 2)
    assert gap["t_a"] == 6 and gap["a_capped"] is True
    assert gap["t_b"] == 6 and gap["b_capped"] is True
    assert gap["b_no_evidence_at_t_a"] is True
    with pytest.raises(ValueError):
        informative_stopping_gap(_path([0.5] * 6), _path([0.5] * 5), 0)


# ---------------------------------------------------------------- headline decoder


def test_headline_decoder_tie_break():
    assert HEADLINE_CANDIDATES == ("logistic", "xdawn_riemann", "eegnet", "pool", "swlda8")
    tied = {"logistic": 0.70, "xdawn_riemann": 0.80, "eegnet": 0.80, "pool": 0.75, "swlda8": 0.79}
    assert headline_decoder(tied) == "xdawn_riemann"
    assert headline_decoder({**tied, "swlda8": 0.81}) == "swlda8"
    # Extra keys are ignored; a missing or NaN candidate is an error, never a silent zero.
    assert headline_decoder({**tied, "swlda16": 0.99}) == "xdawn_riemann"
    with pytest.raises(ValueError):
        headline_decoder({key: value for key, value in tied.items() if key != "pool"})
    with pytest.raises(ValueError):
        headline_decoder({**tied, "eegnet": float("nan")})


# ---------------------------------------------------------------- near-ceiling sessions


def test_session_near_ceiling_counts():
    rows = []
    # Session s1: online 1.0, decoder 1.0, agreement 1.0; s2: online 0.5, decoder 0.5, agreement 0.5;
    # s3: online 0.85, decoder 0.95, agreement 0.90 (17 both right, 1 same wrong symbol).
    spec = {"s1": (20, 20, 20), "s2": (10, 10, 10), "s3": (17, 19, 18)}
    for session, (online_right, decoder_right, agree) in spec.items():
        for i in range(20):
            rows.append({
                CLUSTER: f"p_{session}", "session_id": "SE001",
                "online_correct": int(i < online_right), "decoder_correct": int(i < decoder_right),
                "decoder_agrees": int(i < agree),
            })
    frame = pd.DataFrame(rows)
    result = session_near_ceiling(frame, "decoder_correct", "decoder_agrees")
    assert result["n_sessions"] == 3
    assert result["n_sessions_agreement_ge_90"] == 2
    bands = result["agreement_ge_90_by_online_band"]
    assert bands["online_lt_80"] == {"n_sessions": 1, "n_agreement_ge_90": 0}
    assert bands["online_80_to_90"] == {"n_sessions": 1, "n_agreement_ge_90": 1}
    assert bands["online_ge_90"] == {"n_sessions": 1, "n_agreement_ge_90": 1}
    lower = np.array([1.0, 0.5, 0.85])
    agreement = np.array([1.0, 0.5, 0.90])
    assert result["pearson_r_agreement_vs_lower_accuracy"] == pytest.approx(np.corrcoef(agreement, lower)[0, 1])


# ---------------------------------------------------------------- bootstrap of several statistics


def test_bootstrap_statistics_matches_separate_cluster_bootstraps():
    rng = np.random.default_rng(4)
    frame = pd.DataFrame({
        CLUSTER: np.repeat([f"p{i}" for i in range(12)], 5),
        "x": rng.integers(0, 2, 60),
        "y": rng.integers(0, 2, 60),
    })

    def both(resampled: pd.DataFrame) -> dict:
        return {"x": float(resampled["x"].mean()), "diff": float(resampled["x"].mean() - resampled["y"].mean())}

    combined = bootstrap_statistics(frame, both, n_replicates=200)
    alone_x = cluster_bootstrap(frame, lambda f: float(f["x"].mean()), n_replicates=200)
    alone_diff = cluster_bootstrap(frame, lambda f: float(f["x"].mean() - f["y"].mean()), n_replicates=200)
    for key, alone in (("x", alone_x), ("diff", alone_diff)):
        for field in ("estimate", "ci_low", "ci_high", "bootstrap_replicates"):
            assert combined[key][field] == pytest.approx(alone[field])


# ---------------------------------------------------------------- complete histograms and exact ties


def test_count_values_is_complete():
    # Values far outside any display range are kept, and every value present appears once.
    values = np.array([3, 3, 3, -12, 0, 47, 3, 1, 47])
    assert count_values(values) == [[-12, 1], [0, 1], [1, 1], [3, 4], [47, 2]]
    assert sum(n for _, n in count_values(values)) == len(values)
    assert count_values(np.array([], dtype=int)) == []
    with pytest.raises(ValueError):
        count_values(np.array([1.5, 2.0]))


def test_top_two_tied_counts_exact_ties_only():
    uniform = np.full(N, 1.0 / N)
    tied = _row(0.3, 0).copy()
    tied[5] = 0.3
    tied[[i for i in range(N) if i not in (0, 5)]] = 0.4 / (N - 2)
    near = tied.copy()
    near[5] = 0.3 - 1e-15
    near[0] = 0.3 + 1e-15
    clear = _row(0.9, 2)
    flags = top_two_tied(np.stack([uniform, tied, near, clear]))
    assert flags.tolist() == [True, True, False, False]
    # argmax breaks the exact tie to the lower index, the convention the flags document.
    assert int(tied.argmax()) == 0
    with pytest.raises(ValueError):
        top_two_tied(np.ones((2, 5)))


def test_concordance_summary_keeps_every_difference(monkeypatch):
    import decoder_validity as dv

    monkeypatch.setattr(dv, "bootstrap_statistics", lambda frame, statistic, **_: {
        key: {"estimate": value, "ci_low": value, "ci_high": value, "bootstrap_replicates": 1}
        for key, value in statistic(frame).items()
    })
    recorded = [33, 33, 60, 80, 127]
    predicted = [30, 30, 25, None, None]
    rows = pd.DataFrame({
        CLUSTER: ["p1", "p1", "p2", "p2", "p3"],
        "capped": [False, False, False, False, True],
        "exact": [True, True, False, False, None],
        "within_one": [True, True, False, False, None],
        "predicted_n": predicted,
        "online_decision_n": [30, 30, 57, 77, 126],
        "recorded_minus_predicted": [r - p if p is not None else None for r, p in zip(recorded, predicted)],
        "cap_concordant": [None, None, None, None, True],
        "agrees_at_replay_stop": [1, 1, 0, 1, 1],
        "agrees_at_online_decision": [1, 1, 1, 1, 1],
        "agrees_full_recording": [1, 1, 1, 0, 1],
    })
    summary = dv.concordance_summary(rows, cap_n=126)
    # 35 lies beyond the old +20 display limit and must still be counted.
    assert summary["recorded_minus_predicted_counts"] == [[3, 2], [35, 1]]
    assert "recorded_minus_predicted_above_range" not in summary
    assert summary["n_non_cap_no_crossing"] == 1
    assert summary["n_cap_hits_concordant"] == 1
