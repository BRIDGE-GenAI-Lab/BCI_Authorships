"""Tests for the comparison of the reconstructed neural-only and fused decoders with the archived online
decisions (scripts/online_comparison.py)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import online_comparison as oc  # noqa: E402
from run_stats import CLUSTER, INTERMEDIATE  # noqa: E402

DIGESTS = Path(__file__).resolve().parents[1] / "results" / "digests"
LADDER_DIGEST = DIGESTS / "decoder_ladder_digest.json"
VALIDITY_DIGEST = DIGESTS / "decoder_validity_digest.json"
COMPARISON_DIGEST = DIGESTS / "online_comparison_digest.json"

REAL_DATA = pytest.mark.skipif(
    not (INTERMEDIATE / "selections_swlda8.parquet").exists() or not (INTERMEDIATE / "priors.parquet").exists(),
    reason="real intermediates not present in this checkout",
)
CONTRASTS = ("fused_minus_archived", "neural_minus_archived", "fused_minus_neural")
ARMS = ("archived", "neural", "fused")


# ---------------------------------------------------------------- synthetic frames


def _frame(rows) -> pd.DataFrame:
    """An audit-style frame from (participant, collection, target, neural, fused, archive) tuples; the
    archived symbol may be NaN (no archived decision recorded)."""
    frame = pd.DataFrame(rows, columns=[CLUSTER, "collection", "target", "neural_choice", "fused_choice",
                                        "archive"])
    frame["online_bigram"] = 0
    return frame


def _random_frame(seed: int = 0, sizes=(40, 12, 25, 6, 31, 18), missing: float = 0.0) -> pd.DataFrame:
    """Participants of unequal size over both collections; each arm is right with its own probability, and a
    share `missing` of the archived symbols is NaN."""
    rng = np.random.default_rng(seed)
    rows = []
    for participant, size in enumerate(sizes):
        collection = "static" if participant % 2 == 0 else "dynamic"
        for _ in range(size):
            target = int(rng.integers(0, 5))
            others = [symbol for symbol in range(5) if symbol != target]
            neural = target if rng.random() < 0.6 else int(rng.choice(others))
            fused = target if rng.random() < 0.7 else int(rng.choice(others))
            archive = target if rng.random() < 0.65 else int(rng.choice(others))
            if rng.random() < missing:
                archive = np.nan
            rows.append((f"P{participant}", collection, target, neural, fused, archive))
    return _frame(rows)


def _loop_means(frame: pd.DataFrame) -> dict:
    """Participant-weighted accuracy of the three arms by an independent loop over the participants."""
    out = {name: [] for name in ARMS}
    for _, block in frame.groupby(CLUSTER):
        out["archived"].append(np.mean(block["archive"].to_numpy() == block["target"].to_numpy()))
        out["neural"].append(np.mean(block["neural_choice"].to_numpy() == block["target"].to_numpy()))
        out["fused"].append(np.mean(block["fused_choice"].to_numpy() == block["target"].to_numpy()))
    return {name: float(np.mean(values)) for name, values in out.items()}


# ---------------------------------------------------------------- paired differences


def test_paired_difference_equals_difference_of_weighted_means():
    frame = _random_frame(seed=3)
    slim, excluded = oc.correctness_frame(frame)
    assert excluded == {"all": 0, "static": 0, "dynamic": 0}
    block = oc.comparison_block(slim, n_replicates=300, seed=5)
    means = _loop_means(frame)
    for arm in ARMS:
        assert block["accuracy"][arm]["estimate"] == pytest.approx(100 * means[arm], abs=1e-9)
    paired = block["paired"]
    assert paired["fused_minus_archived"]["estimate"] == pytest.approx(
        100 * (means["fused"] - means["archived"]), abs=1e-9)
    assert paired["neural_minus_archived"]["estimate"] == pytest.approx(
        100 * (means["neural"] - means["archived"]), abs=1e-9)
    assert paired["fused_minus_neural"]["estimate"] == pytest.approx(
        100 * (means["fused"] - means["neural"]), abs=1e-9)
    # The contrasts are exactly additive, on the point estimate and on every replicate's difference.
    assert paired["fused_minus_archived"]["estimate"] == pytest.approx(
        paired["fused_minus_neural"]["estimate"] + paired["neural_minus_archived"]["estimate"], abs=1e-9)
    for name in CONTRASTS:
        interval = paired[name]
        assert interval["ci_low"] <= interval["ci_high"]
        assert 0 < interval["bootstrap_replicates"] <= 300
    # Participants are weighted equally, so unequal sizes make the selection-weighted difference differ.
    selection_weighted = 100 * float(np.mean(frame["fused_choice"] == frame["target"])
                                     - np.mean(frame["archive"] == frame["target"]))
    assert abs(paired["fused_minus_archived"]["estimate"] - selection_weighted) > 0.05
    unweighted = block["unweighted"]
    assert unweighted["fused"] == pytest.approx(100 * np.mean(frame["fused_choice"] == frame["target"]))
    assert unweighted["archived"] == pytest.approx(100 * np.mean(frame["archive"] == frame["target"]))
    assert unweighted["neural"] == pytest.approx(100 * np.mean(frame["neural_choice"] == frame["target"]))


def test_paired_contrasts_read_the_same_participant_draws():
    """One bootstrap per cell: the interval of a contrast is that of the difference of the same draws, so
    a participant whose arms are equal everywhere contributes 0 to every replicate's contrast."""
    rows = []
    for participant in range(8):
        for index in range(6):
            target = index % 3
            right = target
            wrong = (target + 1) % 3
            # Every participant: neural and fused identical, archived right half of the time.
            decision = right if participant % 2 == 0 else wrong
            rows.append((f"P{participant}", "static", target, decision, decision,
                         right if index % 2 == 0 else wrong))
    frame = _frame(rows)
    slim, _ = oc.correctness_frame(frame)
    block = oc.comparison_block(slim, n_replicates=200, seed=1)
    zero = block["paired"]["fused_minus_neural"]
    assert zero["estimate"] == 0.0 and zero["ci_low"] == 0.0 and zero["ci_high"] == 0.0
    fused_archived = block["paired"]["fused_minus_archived"]
    neural_archived = block["paired"]["neural_minus_archived"]
    for key in ("estimate", "ci_low", "ci_high"):
        assert fused_archived[key] == neural_archived[key]


# ---------------------------------------------------------------- missing is not zero


def test_missing_archived_symbol_excluded_and_counted():
    frame = _random_frame(seed=4, missing=0.15)
    n_missing = int(frame["archive"].isna().sum())
    assert n_missing > 0
    slim, excluded = oc.correctness_frame(frame)
    by_collection = frame[frame["archive"].isna()].groupby("collection").size().to_dict()
    assert excluded == {"all": n_missing, "static": by_collection.get("static", 0),
                        "dynamic": by_collection.get("dynamic", 0)}
    assert len(slim) == len(frame) - n_missing
    retained = frame[frame["archive"].notna()]
    block = oc.comparison_block(slim, n_replicates=100, seed=2)
    means = _loop_means(retained)
    for arm in ARMS:
        # The missing symbols are left out of every arm, not scored as wrong archived decisions.
        assert block["accuracy"][arm]["estimate"] == pytest.approx(100 * means[arm], abs=1e-9), arm
    assert block["n_selections"] == len(retained)
    assert block["n_participants"] == retained[CLUSTER].nunique()
    scored_as_wrong = _loop_means(frame.assign(archive=frame["archive"].fillna(-1)))["archived"]
    assert abs(block["accuracy"]["archived"]["estimate"] - 100 * scored_as_wrong) > 0.5


def test_participant_with_every_archived_symbol_missing_leaves_the_cell():
    frame = _random_frame(seed=6, sizes=(10, 10, 10, 10))
    frame.loc[frame[CLUSTER] == "P0", "archive"] = np.nan
    slim, excluded = oc.correctness_frame(frame)
    assert excluded["all"] == 10 and excluded["static"] == 10 and excluded["dynamic"] == 0
    assert "P0" not in set(slim[CLUSTER])
    results = oc.decoder_comparison(frame, n_replicates=50, seed=0)
    assert results["all"]["n_participants"] == 3
    assert results["static"]["n_participants"] == 1
    assert results["static"]["n_excluded"] == 10 and results["all"]["n_excluded"] == 10


def test_missing_target_or_decision_is_refused_not_excluded():
    for column in ("target", "neural_choice", "fused_choice"):
        frame = _random_frame(seed=1)
        frame[column] = frame[column].astype(float)
        frame.loc[frame.index[3], column] = np.nan
        with pytest.raises(ValueError, match="missing"):
            oc.correctness_frame(frame)


def test_absent_stratum_is_absent_not_zero():
    frame = _random_frame(seed=2, sizes=(20, 20, 20, 20))
    only_static = frame[frame["collection"] == "static"]
    results = oc.decoder_comparison(only_static, n_replicates=50, seed=0)
    assert set(results) == {"all", "static", "dynamic"}
    absent = results["dynamic"]
    assert absent["n_selections"] == 0 and absent["n_participants"] == 0 and absent["n_excluded"] == 0
    for arm in ARMS:
        assert absent["accuracy"][arm] is None
        assert absent["unweighted"][arm] is None
    for name in CONTRASTS:
        assert absent["paired"][name] is None
    assert json.dumps(absent, allow_nan=False)
    assert results["static"]["accuracy"]["fused"]["estimate"] == results["all"]["accuracy"]["fused"]["estimate"]
    assert results["static"]["n_selections"] == results["all"]["n_selections"] == len(only_static)


def test_participant_without_selections_in_a_collection_is_absent_not_zero():
    """A participant with static selections only has no dynamic rate: the dynamic mean averages the
    participants who have dynamic selections, and a zero is never filled in."""
    rows = [("A", "static", 0, 0, 0, 0)] * 4 + [("A", "static", 1, 1, 1, 1)] * 4
    rows += [("B", "dynamic", 0, 0, 0, 1)] * 5 + [("B", "dynamic", 1, 1, 1, 1)] * 5
    rows += [("C", "dynamic", 0, 1, 1, 1)] * 5
    frame = _frame(rows)
    slim, _ = oc.correctness_frame(frame)
    block = oc.comparison_block(slim[slim["collection"] == "dynamic"], n_replicates=50, seed=0)
    assert block["n_participants"] == 2
    # B: archived 0.5, neural 1.0; C: archived 0.0, neural 0.0 (no A, whose zero rows would pull both down).
    assert block["accuracy"]["archived"]["estimate"] == pytest.approx(100 * np.mean([0.5, 0.0]))
    assert block["accuracy"]["neural"]["estimate"] == pytest.approx(100 * np.mean([1.0, 0.0]))


def test_online_bigram_selections_are_counted_per_collection():
    frame = _random_frame(seed=8, sizes=(10, 10, 10, 10))
    frame.loc[(frame["collection"] == "dynamic") & (frame[CLUSTER] == "P1"), "online_bigram"] = 1
    results = oc.decoder_comparison(frame, n_replicates=30, seed=0)
    assert results["dynamic"]["n_online_bigram"] == 10
    assert results["all"]["n_online_bigram"] == 10
    assert results["static"]["n_online_bigram"] == 0


# ---------------------------------------------------------------- against the stored digests (real data)


@pytest.fixture(scope="module")
def swlda_comparison():
    from phantom_audit import calibrated_audit_frame
    frame = calibrated_audit_frame("swlda8")
    return oc.decoder_comparison(frame, n_replicates=oc.N_BOOTSTRAP, seed=oc.SEED)


@REAL_DATA
def test_fused_minus_neural_reproduces_decoder_ladder(swlda_comparison):
    ladder = json.loads(LADDER_DIGEST.read_text())["by_decoder"]["swlda8"]["strata"]
    for collection, stratum in (("all", "full"), ("static", "static")):
        stored = ladder[stratum]["reference_prior"]
        mine = swlda_comparison[collection]
        assert mine["n_selections"] == stored["n_selections"]
        assert mine["n_participants"] == stored["n_participants"]
        assert mine["n_excluded"] == 0
        pairs = ((mine["paired"]["fused_minus_neural"], stored["accuracy_gain"]),
                 (mine["accuracy"]["neural"], stored["neural_correct"]),
                 (mine["accuracy"]["fused"], stored["fused_correct"]))
        for block, reference in pairs:
            for key in ("estimate", "ci_low", "ci_high"):
                assert block[key] == pytest.approx(100 * reference[key], abs=1e-9), (collection, key)
            assert block["bootstrap_replicates"] == reference["bootstrap_replicates"]


@REAL_DATA
def test_archived_accuracy_reproduces_decoder_validity(swlda_comparison):
    """The point estimate of every collection and the interval of all selections. decoder_validity_digest
    bootstraps all participants once and takes each collection's rows inside every draw, so its interval for
    the static or dynamic collection comes from other draws than the collection's own bootstrap used here
    and in decoder_ladder_digest; the point estimate is the same."""
    validity = json.loads(VALIDITY_DIGEST.read_text())["accuracy_agreement"]["by_stratum"]
    for collection in ("all", "static", "dynamic"):
        stored = validity[collection]["entries"]["online"]["accuracy_participant_weighted"]
        mine = swlda_comparison[collection]["accuracy"]["archived"]
        assert validity[collection]["n_selections"] == swlda_comparison[collection]["n_selections"]
        assert validity[collection]["n_participants"] == swlda_comparison[collection]["n_participants"]
        keys = ("estimate", "ci_low", "ci_high") if collection == "all" else ("estimate",)
        for key in keys:
            assert mine[key] == pytest.approx(100 * stored[key], abs=1e-9), (collection, key)
    all_cell = swlda_comparison["all"]
    assert round(all_cell["accuracy"]["archived"]["estimate"], 1) == 81.5
    assert round(swlda_comparison["static"]["accuracy"]["archived"]["estimate"], 1) == 84.6
    assert all_cell["n_online_bigram"] == 348


# ---------------------------------------------------------------- the stored digest


def _digest():
    return json.loads(COMPARISON_DIGEST.read_text())


def _is_interval(block) -> bool:
    return (isinstance(block, dict) and {"estimate", "ci_low", "ci_high", "bootstrap_replicates"} <= set(block)
            and block["estimate"] is not None and block["ci_low"] <= block["ci_high"])


def test_digest_holds_every_documented_key():
    digest = _digest()
    assert digest["decoders"] == ["swlda8", "logistic"]
    assert digest["collections"] == ["all", "static", "dynamic"]
    assert digest["bootstrap"]["replicates"] == 2000 and digest["bootstrap"]["seed"] == 20260726
    for decoder in digest["decoders"]:
        for collection in digest["collections"]:
            cell = digest["accuracy"][decoder][collection]
            for arm in ARMS:
                assert _is_interval(cell[arm]), (decoder, collection, arm)
            for key in ("n_selections", "n_participants", "n_excluded"):
                assert isinstance(cell[key], int)
            assert cell["n_selections"] > 0 and cell["n_excluded"] == 0
            paired = digest["paired"][decoder][collection]
            for name in CONTRASTS:
                assert _is_interval(paired[name]), (decoder, collection, name)
                mine = {"fused_minus_archived": ("fused", "archived"), "neural_minus_archived": ("neural", "archived"),
                        "fused_minus_neural": ("fused", "neural")}[name]
                assert paired[name]["estimate"] == pytest.approx(
                    cell[mine[0]]["estimate"] - cell[mine[1]]["estimate"], abs=1e-9)
            plain = digest["unweighted"][decoder][collection]
            for arm in ARMS:
                assert 0 < plain[arm] < 100


def test_digest_records_its_provenance_and_checks():
    digest = _digest()
    assert digest["code_sha"] and not str(digest["code_sha"]).endswith("-dirty")
    assert digest["code_dirty"] is False
    assert "scripts/online_comparison.py" in digest["code_files_sha256"]
    pinned = digest["environment"]["pinned"]
    assert pinned["mismatches"] == {} and pinned["override"] is False
    for name in ("selections.parquet", "selections_swlda8.parquet", "priors.parquet"):
        assert len(digest["inputs_sha256"][name]) == 64
    assert set(digest["stored_digests_sha256"]) == {"decoder_ladder_digest.json", "decoder_validity_digest.json"}
    checks = digest["checks"]
    for decoder in digest["decoders"]:
        reproduced = checks["reproduces_decoder_ladder_and_validity_digests"][decoder]
        assert reproduced["n_mismatches"] == 0 and reproduced["n_values_compared"] > 0
        assert reproduced["intervals_compared"] is True
    assert checks["online_bigram_selections"]["n"] == 348
    static = checks["static_fused_minus_neural_swlda8"]
    assert static["this_digest"] == static["decoder_ladder_digest"]


def test_digest_static_fused_minus_neural_is_the_decoder_ladder_value():
    ladder = json.loads(LADDER_DIGEST.read_text())["by_decoder"]
    digest = _digest()
    for decoder in digest["decoders"]:
        for collection, stratum in (("all", "full"), ("static", "static")):
            stored = ladder[decoder]["strata"][stratum]["reference_prior"]["accuracy_gain"]
            mine = digest["paired"][decoder][collection]["fused_minus_neural"]
            for key in ("estimate", "ci_low", "ci_high"):
                assert mine[key] == pytest.approx(100 * stored[key], abs=1e-9), (decoder, collection, key)


def test_digest_archived_accuracy_is_the_same_for_both_decoders():
    digest = _digest()
    for collection in digest["collections"]:
        assert (digest["accuracy"]["swlda8"][collection]["archived"]
                == digest["accuracy"]["logistic"][collection]["archived"])
