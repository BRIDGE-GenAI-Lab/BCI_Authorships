"""Tests for the event-level audit of phantom agreement and prior capture against the archived online
decisions (scripts/phantom_audit.py)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import phantom_audit as pa  # noqa: E402
from authorship.grid import SYMBOLS  # noqa: E402
from authorship.validity import DYNAMIC_CELLS, STATIC_CELLS  # noqa: E402
from run_stats import CLUSTER, INTERMEDIATE  # noqa: E402

DIGESTS = Path(__file__).resolve().parents[1] / "results" / "digests"
LADDER_DIGEST = DIGESTS / "decoder_ladder_digest.json"
AUDIT_DIGEST = DIGESTS / "phantom_audit_digest.json"

REAL_DATA = pytest.mark.skipif(
    not (INTERMEDIATE / "selections_swlda8.parquet").exists() or not (INTERMEDIATE / "priors.parquet").exists(),
    reason="real intermediates not present in this checkout",
)
COUNT_COLUMNS = ("archived_wrong_same_symbol", "archived_wrong_other_symbol", "archived_correct")


# ---------------------------------------------------------------- synthetic frames


def _posterior(neural: int, target: int, rank: int, rng) -> np.ndarray:
    """A decoder posterior whose argmax is `neural`, with the target `rank` symbols below the top."""
    p = rng.uniform(0.001, 0.002, len(SYMBOLS))
    p[neural] = 0.6
    if target != neural:
        others = [index for index in rng.permutation(len(SYMBOLS)) if index not in (neural, target)][:rank - 1]
        for k, index in enumerate(others):
            p[index] = 0.2 - 0.01 * k
        p[target] = 0.1
    return p / p.sum()


def _synthetic_inputs(seed: int = 0, n_participants: int = 9, per_participant: int = 40):
    """A selections table and a calibrated frame with the columns the audit reads; symbols are drawn from
    four letters so that every kind of event occurs, and a neural error ranks the target second to fourth in
    the decoder's posterior."""
    rng = np.random.default_rng(seed)
    cells = list(STATIC_CELLS) + list(DYNAMIC_CELLS)
    letters = np.array(SYMBOLS[:4])
    rows = []
    for participant in range(n_participants):
        study, condition = cells[participant % len(cells)]
        for _ in range(per_participant):
            target = rng.choice(letters)
            neural = target if rng.random() < 0.6 else rng.choice(letters)
            fused = target if rng.random() < 0.65 else rng.choice(letters)
            archive = rng.choice([target, neural, rng.choice(letters)])
            rows.append((f"P{participant}", study, condition, target, neural, fused, archive))
    table = pd.DataFrame(rows, columns=[CLUSTER, "study", "condition", "target_symbol", "neural", "fused",
                                        "archive_selected_symbol"])
    selections = table[[CLUSTER, "study", "condition", "target_symbol", "archive_selected_symbol"]].copy()
    selections["archive_correct"] = (table["archive_selected_symbol"] == table["target_symbol"]).astype(int)
    index = {symbol: position for position, symbol in enumerate(SYMBOLS)}
    selections["p_neural"] = [
        _posterior(index[n], index[t], 0 if n == t else int(rng.integers(1, 4)), rng)
        for n, t in zip(table["neural"], table["target_symbol"])
    ]
    neural_correct = (table["neural"] == table["target_symbol"]).astype(int)
    fused_correct = (table["fused"] == table["target_symbol"]).astype(int)
    calibrated = pd.DataFrame({
        CLUSTER: table[CLUSTER],
        "neural_only_symbol": table["neural"],
        "emitted_symbol": table["fused"],
        "neural_correct": neural_correct,
        "fused_correct": fused_correct,
        "phantom_agreement": ((fused_correct == 1) & (neural_correct == 0)).astype(int),
        "prior_capture": ((neural_correct == 1) & (fused_correct == 0)).astype(int),
    })
    return calibrated, selections


def _audit_rows(rows, near_miss=None):
    """An audit frame from (participant, phantom, neural_error, archive_wrong) tuples; `near_miss` marks the
    non-rescued neural errors whose target ranked second (default none)."""
    frame = pd.DataFrame(rows, columns=[CLUSTER, "phantom_agreement", "neural_error", "archive_wrong"])
    frame["prior_capture"] = 0
    frame["near_miss_error"] = 0 if near_miss is None else near_miss
    return frame


# ---------------------------------------------------------------- counts


def test_counts_partition_events():
    calibrated, selections = _synthetic_inputs()
    frame = pa.audit_frame(calibrated, selections)
    frames = pa.collection_frames(frame)
    assert set(frames) == set(pa.COLLECTIONS)
    assert len(frames["static"]) + len(frames["dynamic"]) == len(frames["all"]) == len(frame)
    for event in pa.EVENTS:
        for collection, subset in frames.items():
            counts = pa.event_counts(subset, event)
            assert counts["n"] == int(subset[event].sum())
            assert sum(counts[name] for name in COUNT_COLUMNS) == counts["n"], (event, collection)
            assert 0 <= counts["online_bigram"] <= counts["n"]
            split = counts["online_bigram_by_archive"]
            assert set(split) == set(COUNT_COLUMNS)
            assert sum(split.values()) == counts["online_bigram"], (event, collection)
            for name in COUNT_COLUMNS:
                assert 0 <= split[name] <= counts[name]
        assert pa.event_counts(frames["all"], event)["n"] > 0
    # For prior capture the reconstructed neural choice is the target character, so the archived
    # decision can be wrong only with another symbol.
    assert pa.event_counts(frames["all"], "prior_capture")["archived_wrong_same_symbol"] == 0
    assert pa.event_counts(frames["static"], "phantom_agreement")["online_bigram"] == 0


def test_audit_frame_marks_nonrescued_and_near_miss_errors():
    calibrated, selections = _synthetic_inputs()
    frame = pa.audit_frame(calibrated, selections)
    posterior = np.stack(selections["p_neural"].to_numpy())
    target = frame["target"].to_numpy()
    rank = (posterior > posterior[np.arange(len(target)), target][:, None]).sum(axis=1)
    assert np.array_equal(frame["target_rank"].to_numpy(), rank)
    nonrescued = (frame["neural_error"] == 1) & (frame["phantom_agreement"] == 0)
    assert np.array_equal(frame["nonrescued_error"].to_numpy(), nonrescued.astype(int).to_numpy())
    assert np.array_equal(frame["near_miss_error"].to_numpy(), (nonrescued & (rank == 1)).astype(int).to_numpy())
    assert frame["near_miss_error"].sum() > 0
    assert int(frame["nonrescued_error"].sum()) + int(frame["phantom_agreement"].sum()) == int(frame["neural_error"].sum())
    missing = selections.copy()
    broken = np.array(missing["p_neural"].iat[0], dtype=float)
    broken[5] = np.nan
    missing["p_neural"] = [broken] + list(missing["p_neural"].iloc[1:])
    with pytest.raises(ValueError, match="missing"):
        pa.audit_frame(calibrated, missing)


def test_near_miss_rank_reads_the_decoders_own_posterior():
    """A target far down the decoder's posterior is not a near miss, even where the calibrated frame's floor
    ties it with the other small probabilities (the calibrated rank is not read)."""
    calibrated, selections = _synthetic_inputs()
    frame = pa.audit_frame(calibrated, selections)
    row = int(np.flatnonzero(frame["nonrescued_error"].to_numpy() == 1)[0])
    neural, target = int(frame["neural_choice"].iat[row]), int(frame["target"].iat[row])
    p = np.full(len(SYMBOLS), 1e-160)
    p[neural] = 1.0
    others = [index for index in range(len(SYMBOLS)) if index not in (neural, target)][:5]
    p[others] = 1e-40
    p = p / p.sum()
    changed = selections.copy()
    changed["p_neural"] = [p if i == row else value for i, value in enumerate(changed["p_neural"])]
    calibrated = calibrated.assign(neural_rank_of_target=1)
    out = pa.audit_frame(calibrated, changed)
    assert out["target_rank"].iat[row] == 6
    assert out["near_miss_error"].iat[row] == 0


def test_audit_frame_refuses_inconsistent_archive_record():
    calibrated, selections = _synthetic_inputs()
    broken = selections.copy()
    broken.loc[broken.index[0], "archive_correct"] = 1 - int(broken["archive_correct"].iat[0])
    with pytest.raises(ValueError, match="archive_correct"):
        pa.audit_frame(calibrated, broken)
    missing = selections.copy()
    missing.loc[missing.index[0], "archive_selected_symbol"] = None
    with pytest.raises(ValueError, match="missing"):
        pa.audit_frame(calibrated, missing)


@pytest.mark.skipif(not AUDIT_DIGEST.exists(), reason="digest not yet written")
def test_digest_counts_partition_events():
    digest = json.loads(AUDIT_DIGEST.read_text())
    for decoder in pa.DECODERS:
        for event in pa.EVENTS:
            for collection in pa.COLLECTIONS:
                cell = digest["audit"][decoder][event][collection]
                assert sum(cell[name] for name in COUNT_COLUMNS) == cell["n"], (decoder, event, collection)
            parts = digest["audit"][decoder][event]
            assert parts["static"]["n"] + parts["dynamic"]["n"] == parts["all"]["n"]


@REAL_DATA
def test_swlda_phantom_counts_match_verification():
    frame = pa.calibrated_audit_frame("swlda8")
    frames = pa.collection_frames(frame)
    expected = {"all": (73, 18, 32, 35), "static": (36, 10, 17, 21), "dynamic": (37, 8, 15, 18)}
    for collection, (same, other, correct, participants) in expected.items():
        counts = pa.event_counts(frames[collection], "phantom_agreement")
        assert tuple(counts[name] for name in COUNT_COLUMNS) == (same, other, correct), collection
        assert counts["n"] == same + other + correct
        assert counts["n_participants"] == participants
    expected_capture = {"all": (45, 16, 8, 26), "static": (24, 9, 5, 14), "dynamic": (21, 7, 3, 14)}
    for collection, (correct, wrong, fused_symbol, participants) in expected_capture.items():
        counts = pa.event_counts(frames[collection], "prior_capture")
        assert counts["archived_correct"] == correct, collection
        assert counts["archived_wrong_same_symbol"] == 0
        assert counts["archived_wrong_other_symbol"] == wrong
        assert counts["archived_wrong_fused_symbol"] == fused_symbol
        assert counts["n_participants"] == participants
    assert int(frame["online_bigram"].sum()) == 348


# ---------------------------------------------------------------- rates and enrichment


def test_zero_event_participants_give_finite_intervals():
    rows = []
    # P0 and P1 have phantom events; P2 to P5 have neural errors but none rescued; P5 has no neural error.
    rows += [("P0", 1, 1, 1), ("P0", 1, 1, 0), ("P0", 0, 1, 1), ("P0", 0, 0, 0), ("P0", 0, 0, 0)]
    rows += [("P1", 1, 1, 1), ("P1", 0, 0, 0), ("P1", 0, 0, 0)]
    rows += [("P2", 0, 1, 0), ("P2", 0, 1, 1), ("P2", 0, 0, 0)]
    rows += [("P3", 0, 1, 0), ("P3", 0, 0, 0)]
    rows += [("P4", 0, 1, 1), ("P4", 0, 0, 0), ("P4", 0, 0, 1)]
    rows += [("P5", 0, 0, 0), ("P5", 0, 0, 0)]
    frame = _audit_rows(rows)
    block = pa.rate_block(frame, n_replicates=400, seed=1)
    given_phantom = block["p_archived_wrong_given_phantom"]
    # Each participant with a phantom event contributes its own rate; the others have no rate (not 0).
    assert given_phantom["estimate"] == pytest.approx(np.mean([0.5, 1.0]))
    given_error = block["p_archived_wrong_given_neural_error"]
    assert given_error["estimate"] == pytest.approx(np.mean([2 / 3, 1.0, 0.5, 0.0, 1.0]))
    assert block["difference"]["estimate"] == pytest.approx(given_phantom["estimate"] - given_error["estimate"])
    # The corroborated rate is over every selection, so a participant without events counts as 0 there.
    assert block["corroborated_phantom"]["estimate"] == pytest.approx(100 * np.mean([1 / 5, 1 / 3, 0, 0, 0, 0]))
    for name in ("p_archived_wrong_given_phantom", "p_archived_wrong_given_neural_error", "difference",
                 "corroborated_phantom", "phantom_agreement"):
        interval = block[name]
        assert np.isfinite(interval["ci_low"]) and np.isfinite(interval["ci_high"]), name
        assert interval["ci_low"] <= interval["estimate"] <= interval["ci_high"], name
        assert 0 < interval["bootstrap_replicates"] <= 400
    # Replicates that draw no participant with a phantom event have no rate and are left out.
    assert block["p_archived_wrong_given_phantom"]["bootstrap_replicates"] < 400

    no_events = _audit_rows([(p, 0, e, w) for p, _, e, w in rows])
    empty = pa.rate_block(no_events, n_replicates=50, seed=1)
    assert empty["p_archived_wrong_given_phantom"]["estimate"] is None
    assert empty["p_archived_wrong_given_phantom"]["ci_low"] is None
    assert empty["difference"]["estimate"] is None
    assert empty["corroborated_phantom"]["estimate"] == 0.0


def test_rate_block_refuses_missing_indicators():
    frame = _audit_rows([("P0", 1, 1, 1), ("P1", 0, 1, 0), ("P2", 0, 0, 0)])
    frame["archive_wrong"] = frame["archive_wrong"].astype(float)
    frame.loc[0, "archive_wrong"] = np.nan
    with pytest.raises(ValueError, match="missing"):
        pa.rate_block(frame, n_replicates=10, seed=0)


def test_rate_block_reference_comparator_uses_the_same_draws():
    rows = [("P0", 1, 1, 1), ("P0", 0, 1, 0), ("P1", 1, 1, 0), ("P1", 0, 0, 0), ("P2", 0, 1, 1), ("P3", 0, 0, 1)]
    frame = _audit_rows(rows)
    frame["reference_neural_error"] = [1, 0, 1, 0, 1, 1]
    block = pa.rate_block(frame, n_replicates=200, seed=3, reference_column="reference_neural_error")
    reference = block["p_archived_wrong_given_reference_neural_error"]
    assert reference["estimate"] == pytest.approx(np.mean([1.0, 0.0, 1.0, 1.0]))
    assert block["difference_vs_reference_neural_error"]["estimate"] == pytest.approx(
        block["p_archived_wrong_given_phantom"]["estimate"] - reference["estimate"])


# ---------------------------------------------------------------- within-participant contrasts


def _within_rows():
    """P0 and P1 have phantom events and non-rescued errors; P2 has non-rescued errors only, all of them
    archived correct, so it pulls the separate-set comparator down but cannot enter the paired contrast."""
    rows = []
    rows += [("P0", 1, 1, 1), ("P0", 1, 1, 0), ("P0", 0, 1, 1), ("P0", 0, 1, 1), ("P0", 0, 0, 0)]
    rows += [("P1", 1, 1, 1), ("P1", 0, 1, 1), ("P1", 0, 1, 0), ("P1", 0, 0, 0)]
    rows += [("P2", 0, 1, 0), ("P2", 0, 1, 0), ("P2", 0, 1, 0), ("P2", 0, 0, 1)]
    rows += [("P3", 0, 0, 0), ("P3", 0, 0, 1)]
    near_miss = [0, 0, 1, 0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0, 0]
    return _audit_rows(rows, near_miss=near_miss)


def test_within_participant_contrast_uses_only_participants_with_both():
    frame = _within_rows()
    frame["nonrescued_error"] = frame["neural_error"] * (1 - frame["phantom_agreement"])
    paired = pa.within_participant_rates(frame, "nonrescued_error")
    # P0: phantom 1/2, non-rescued 2/2; P1: phantom 1/1, non-rescued 1/2. P2 has no phantom event.
    assert paired["n_participants"] == 2
    assert paired["n_phantom_events"] == 3 and paired["n_comparator_events"] == 4
    assert paired["p_phantom"] == pytest.approx(np.mean([0.5, 1.0]))
    assert paired["p_comparator"] == pytest.approx(np.mean([1.0, 0.5]))
    assert paired["difference"] == pytest.approx(np.mean([0.5 - 1.0, 1.0 - 0.5]))
    # Mantel-Haenszel weights n_phantom * n_comparator / (n_phantom + n_comparator): P0 1.0, P1 2/3.
    weights = np.array([1.0, 2 / 3])
    assert paired["mantel_haenszel_difference"] == pytest.approx(
        np.sum(weights * np.array([-0.5, 0.5])) / weights.sum())
    # The separate-set comparator includes P2 (0/3), so the unpaired difference differs from the paired one.
    block = pa.rate_block(frame, n_replicates=200, seed=4)
    assert block["p_archived_wrong_given_nonrescued_neural_error"]["estimate"] == pytest.approx(
        np.mean([1.0, 0.5, 0.0]))
    unpaired = block["p_archived_wrong_given_phantom"]["estimate"] - \
        block["p_archived_wrong_given_nonrescued_neural_error"]["estimate"]
    assert abs(unpaired - paired["difference"]) > 0.2
    assert block["within_nonrescued_difference"]["estimate"] == pytest.approx(paired["difference"])
    assert block["within_nonrescued_mantel_haenszel_difference"]["estimate"] == pytest.approx(
        paired["mantel_haenszel_difference"])
    # Near misses: P0 has one (archived wrong), P1 has two (one wrong); P2's has no phantom event beside it.
    near = pa.within_participant_rates(frame, "near_miss_error")
    assert near["n_participants"] == 2 and near["n_comparator_events"] == 3
    assert near["difference"] == pytest.approx(np.mean([0.5 - 1.0, 1.0 - 0.5]))
    assert block["within_near_miss_difference"]["estimate"] == pytest.approx(near["difference"])
    for name in ("within_nonrescued_difference", "within_near_miss_difference",
                 "within_nonrescued_mantel_haenszel_difference", "within_near_miss_mantel_haenszel_difference"):
        interval = block[name]
        assert np.isfinite(interval["ci_low"]) and np.isfinite(interval["ci_high"]), name
        assert 0 < interval["bootstrap_replicates"] <= 200


def test_within_participant_contrast_counts_a_participant_drawn_twice():
    frame = _within_rows()
    frame["nonrescued_error"] = frame["neural_error"] * (1 - frame["phantom_agreement"])
    p0 = frame[frame[CLUSTER] == "P0"]
    p1 = frame[frame[CLUSTER] == "P1"]
    # A bootstrap draw of P0, P0 and P1, relabelled as run_stats.cluster_bootstrap does.
    drawn = pd.concat([p0.assign(**{CLUSTER: "P0#0"}), p0.assign(**{CLUSTER: "P0#1"}),
                       p1.assign(**{CLUSTER: "P1#2"})], ignore_index=True)
    paired = pa.within_participant_rates(drawn, "nonrescued_error")
    assert paired["n_participants"] == 3
    assert paired["difference"] == pytest.approx(np.mean([-0.5, -0.5, 0.5]))
    assert paired["p_phantom"] == pytest.approx(np.mean([0.5, 0.5, 1.0]))


def test_within_participant_contrast_without_eligible_participants_is_missing():
    frame = _audit_rows([("P0", 1, 1, 1), ("P1", 0, 1, 0), ("P2", 0, 0, 0)])
    frame["nonrescued_error"] = frame["neural_error"] * (1 - frame["phantom_agreement"])
    paired = pa.within_participant_rates(frame, "nonrescued_error")
    assert paired["n_participants"] == 0
    assert np.isnan(paired["difference"]) and np.isnan(paired["mantel_haenszel_difference"])
    block = pa.rate_block(frame, n_replicates=50, seed=0)
    assert block["within_nonrescued_difference"]["estimate"] is None
    assert block["within_nonrescued_difference"]["ci_low"] is None


@REAL_DATA
def test_swlda_within_participant_contrasts_match_review():
    frame = pa.calibrated_audit_frame("swlda8")
    paired = pa.within_participant_rates(frame, "nonrescued_error")
    assert paired["n_participants"] == 34
    assert round(100 * paired["p_phantom"], 1) == 66.9
    assert round(100 * paired["p_comparator"], 1) == 84.6
    assert round(100 * paired["difference"], 1) == -17.7
    assert round(100 * paired["mantel_haenszel_difference"], 1) == -14.2
    # Near misses on the decoder's own posterior; an independent per-participant loop gives the same values.
    near = pa.within_participant_rates(frame, "near_miss_error")
    rows = []
    for _, block in frame.groupby(CLUSTER):
        events = block[block["phantom_agreement"] == 1]
        errors = block[(block["neural_error"] == 1) & (block["phantom_agreement"] == 0) & (block["target_rank"] == 1)]
        if len(events) and len(errors):
            rows.append((len(events), events["archive_wrong"].mean(), len(errors), errors["archive_wrong"].mean()))
    table = pd.DataFrame(rows, columns=["n1", "p1", "n0", "p0"])
    weight = table.n1 * table.n0 / (table.n1 + table.n0)
    assert near["n_participants"] == len(table)
    assert near["difference"] == pytest.approx((table.p1 - table.p0).mean())
    assert near["mantel_haenszel_difference"] == pytest.approx(float((weight * (table.p1 - table.p0)).sum() / weight.sum()))
    assert int(frame["nonrescued_error"].sum()) == 547
    assert int((frame["nonrescued_error"] * frame["archive_wrong"]).sum()) == 463
    assert int(frame["near_miss_error"].sum()) == 116
    assert int((frame["near_miss_error"] * frame["archive_wrong"]).sum()) == 83


# ---------------------------------------------------------------- observed minus permuted


def test_observed_minus_permuted_uses_participant_clusters(monkeypatch):
    rows = []
    # Unequal participant sizes, so the participant-weighted and selection-weighted means differ.
    for participant, n_rows, observed, permuted in (("P0", 20, 0.10, 0.05), ("P1", 4, 0.50, 0.10),
                                                    ("P2", 8, 0.0, 0.02), ("P3", 10, 0.2, 0.2)):
        for index in range(n_rows):
            rows.append((participant, int(index < round(observed * n_rows)), permuted))
    frame = pd.DataFrame(rows, columns=[CLUSTER, "observed_phantom", "permuted_phantom_mean"])
    calls = []
    real = pa.cluster_bootstrap

    def spy(data, statistic, *args, **kwargs):
        calls.append(data.copy())
        return real(data, statistic, *args, **kwargs)

    monkeypatch.setattr(pa, "cluster_bootstrap", spy)
    block = pa.observed_minus_permuted(frame, n_replicates=300, seed=2)
    assert len(calls) == 1
    passed = calls[0]
    assert CLUSTER in passed.columns
    assert set(passed[CLUSTER]) == {"P0", "P1", "P2", "P3"}
    assert len(passed) == len(frame)
    per_participant = frame.assign(d=frame["observed_phantom"] - frame["permuted_phantom_mean"]).groupby(CLUSTER)["d"].mean()
    assert block["difference"]["estimate"] == pytest.approx(100 * per_participant.mean())
    selection_weighted = 100 * (frame["observed_phantom"] - frame["permuted_phantom_mean"]).mean()
    assert abs(block["difference"]["estimate"] - selection_weighted) > 1.0
    assert block["difference"]["estimate"] == pytest.approx(
        block["observed"]["estimate"] - block["permuted"]["estimate"])
    assert block["difference"]["bootstrap_replicates"] == 300
    assert block["difference"]["ci_low"] <= block["difference"]["estimate"] <= block["difference"]["ci_high"]


# ---------------------------------------------------------------- the written digest


@pytest.mark.skipif(not AUDIT_DIGEST.exists() or not LADDER_DIGEST.exists(), reason="digests not present")
def test_digest_reproduces_decoder_ladder_rates():
    digest = json.loads(AUDIT_DIGEST.read_text())
    ladder = json.loads(LADDER_DIGEST.read_text())
    for decoder in pa.DECODERS:
        for collection, stratum in (("all", "full"), ("static", "static")):
            stored = ladder["by_decoder"][decoder]["strata"][stratum]["reference_prior"]
            for measure in ("phantom_agreement", "prior_capture"):
                assert digest["rates"][decoder][collection][measure] == stored[measure], (decoder, collection)
            control = ladder["by_decoder"][decoder]["permutation_control"]["strata"][stratum]
            detail = digest["permutation_detail"][decoder][collection]
            assert detail["real_phantom_agreement_unweighted"] == control["real_context"]["phantom_agreement_mean"]
            assert detail["permuted_phantom_agreement_unweighted"] == \
                control["permuted_context_null"]["phantom_agreement_null_mean"]
    swlda = digest["rates"]["swlda8"]
    assert round(100 * swlda["all"]["phantom_agreement"]["estimate"], 1) == 3.2
    assert round(100 * swlda["static"]["phantom_agreement"]["estimate"], 1) == 2.6
    for key in ("code_sha", "code_dirty", "code_files_sha256", "environment", "inputs_sha256"):
        assert key in digest
