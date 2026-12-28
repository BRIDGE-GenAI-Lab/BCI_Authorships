"""Every measure read against ablation with the same information."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import t as student

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT), str(PROJECT / "scripts")]

import same_information as si  # noqa: E402
from information_account import COLUMNS  # noqa: E402

DIGESTS = PROJECT / "results" / "digests"
SPELLERS = 40


def half(seed, scale=1.0):
    """Averages of made-up spellers: the fraction read without targets equals the one with targets."""
    rng = np.random.default_rng(seed)
    neural, prior = rng.uniform(0.5, 4, SPELLERS), scale * rng.uniform(0.05, 1.5, SPELLERS)
    m = {c: np.zeros(SPELLERS) for c in COLUMNS}
    m.update(neural_bits=neural, prior_bits=prior, neural_true=neural.copy(), prior_true=prior.copy(), changed=rng.uniform(0, 0.4, SPELLERS),
             neural_top=rng.uniform(0.2, 0.9, SPELLERS), fused_entropy=rng.uniform(0.3, 3, SPELLERS))
    return m


def test_an_exact_reading_has_no_error():
    found = si.errors(half(1), half(2))
    assert set(found) == {"read_directly", "measured_in_the_other_half", "disagreement", "neural_confidence", "posterior_entropy", "three_named_measures"}
    assert np.abs(found["read_directly"]).max() < 1e-12
    assert found["disagreement"].max() > 0.01
    assert all(e.shape == (SPELLERS,) and (e >= 0).all() for e in found.values())


def test_the_value_of_the_other_half_does_not_use_the_half_that_is_read():
    a, b = half(1), half(2)
    before = si.errors(a, b)["measured_in_the_other_half"]
    changed = {**b, "neural_bits": b["neural_bits"] * 3, "changed": b["changed"] / 2}
    assert np.array_equal(si.errors(a, changed)["measured_in_the_other_half"], before)
    share = {k: m["prior_true"] / (m["prior_true"] + m["neural_true"]) for k, m in (("a", a), ("b", b))}
    assert before == pytest.approx(np.abs(share["a"] - share["b"]))


def test_spread_of_known_errors():
    assert si.spread(np.arange(101.0)) == {"mean": 50.0, "p95": 95.0, "largest": 100.0}


def test_known_letters_leave_out_the_fold_that_is_read():
    groups = np.repeat(np.arange(10), 7)  # five folds of two people each
    assert si.known_letters(groups) == {"calibration": [56, 56], "all": 70}


def halves_of_two_groups():
    """Two small halves: (spellers, participants, columns) as ``read_half`` returns them."""
    rng = np.random.default_rng(3)
    out = []
    for people in (6, 5):
        m = [half(10 + i) for i in range(people)]
        values = np.stack([np.column_stack([one[c] for c in COLUMNS]) for one in m], 1)
        out.append({"values": values * rng.uniform(0.9, 1.1, (1, people, 1))})
    return out


def test_mean_errors_have_intervals_around_them_and_the_others_ordered_ones():
    found = si.with_intervals(*halves_of_two_groups(), replicates=50)
    for name, value in found.items():
        assert set(value) == {"mean", "p95", "largest"} | ({"mean_minus_ncf"} if name != "read_directly" else set())
        assert 0 <= value["mean"]["ci_low"] <= value["mean"]["estimate"] <= value["mean"]["ci_high"], name
        assert value["p95"]["ci_low"] <= value["p95"]["ci_high"] and value["largest"]["ci_low"] <= value["largest"]["ci_high"], name


def test_the_interval_of_a_mean_error_leaves_out_everybody_of_both_halves_once():
    """Student's t times the jackknife's standard error, worked out here from the values without one participant."""
    source, target = halves_of_two_groups()
    mean = lambda values: dict(zip(COLUMNS, values.mean(1).T))  # noqa: E731
    a, b = source["values"], target["values"]
    without = {"source": [si.errors(mean(np.delete(a, i, 1)), mean(b)) for i in range(a.shape[1])],
               "target": [si.errors(mean(a), mean(np.delete(b, i, 1))) for i in range(b.shape[1])]}
    found = si.with_intervals(source, target, replicates=2)
    for name in ("disagreement", "three_named_measures", "measured_in_the_other_half"):
        parts = {g: np.array([one[name].mean() for one in v]) for g, v in without.items()}
        variance = {g: (len(x) - 1) ** 2 / len(x) * x.var(ddof=1) for g, x in parts.items()}
        freedom = sum(variance.values()) ** 2 / sum(v ** 2 / (len(parts[g]) - 1) for g, v in variance.items())
        reach = student.ppf(0.975, freedom) * np.sqrt(sum(variance.values()))
        mean_error = si.errors(mean(a), mean(b))[name].mean()
        assert reach > 0 and found[name]["mean"] == pytest.approx({"estimate": mean_error, "ci_low": max(mean_error - reach, 0.0), "ci_high": mean_error + reach}), name


def test_a_mean_error_is_compared_with_that_of_ncf_within_each_participant_left_out():
    """The two errors move together when somebody is left out, so their difference has its own standard error."""
    source, target = halves_of_two_groups()
    mean = lambda values: dict(zip(COLUMNS, values.mean(1).T))  # noqa: E731
    a, b = source["values"], target["values"]
    ahead = lambda found, name: found[name].mean() - found["read_directly"].mean()  # noqa: E731
    without = {"source": [si.errors(mean(np.delete(a, i, 1)), mean(b)) for i in range(a.shape[1])],
               "target": [si.errors(mean(a), mean(np.delete(b, i, 1))) for i in range(b.shape[1])]}
    found = si.with_intervals(source, target, replicates=2)
    for name in ("disagreement", "three_named_measures", "measured_in_the_other_half"):
        parts = {g: np.array([ahead(one, name) for one in v]) for g, v in without.items()}
        variance = {g: (len(x) - 1) ** 2 / len(x) * x.var(ddof=1) for g, x in parts.items()}
        freedom = sum(variance.values()) ** 2 / sum(v ** 2 / (len(parts[g]) - 1) for g, v in variance.items())
        reach, middle = student.ppf(0.975, freedom) * np.sqrt(sum(variance.values())), ahead(si.errors(mean(a), mean(b)), name)
        assert reach > 0 and found[name]["mean_minus_ncf"] == pytest.approx({"estimate": middle, "ci_low": middle - reach, "ci_high": middle + reach}), name


def stored(name):
    path = DIGESTS / name
    if not path.exists():
        pytest.skip(f"{name} is not stored")
    return json.loads(path.read_text())


def test_stored_errors_equal_the_comparison_of_measures():
    new, old = stored("same_information_digest.json"), stored("information_account_digest.json")["turned_into_the_share"]
    for way in ("A_to_B", "B_to_A"):
        known = {**old[way]["measures"], **old[way]["together"]}
        for name, value in new["spellers"][way].items():
            assert value["mean"]["estimate"] == pytest.approx(known[name]["mean_error"], abs=1e-9), (way, name)
            assert value["largest"]["estimate"] == pytest.approx(known[name]["largest_error"], abs=1e-9), (way, name)
            assert value["mean"]["estimate"] <= value["p95"]["estimate"] <= value["largest"]["estimate"]
            assert value["mean"]["ci_low"] <= value["mean"]["estimate"] <= value["mean"]["ci_high"]


def test_stored_differences_from_ncf_equal_those_of_the_comparison_of_measures():
    """The same differences as in ``information_account.py``, there with participants drawn again; both leave out zero in the same split."""
    new, old = stored("same_information_digest.json"), stored("information_account_digest.json")["turned_into_the_share"]
    apart = []
    for way in ("B_to_A", "A_to_B"):
        assert "mean_minus_ncf" not in new["spellers"][way]["read_directly"]
        drawn, left_out = old[way]["together"]["three_named_measures"]["error_minus_direct"], new["spellers"][way]["three_named_measures"]["mean_minus_ncf"]
        assert left_out["estimate"] == pytest.approx(drawn["estimate"], abs=1e-9)
        apart.append((left_out["ci_low"] > 0, drawn["ci_low"] > 0))
    assert apart == [(True, True), (False, False)]


def test_the_largest_error_of_ncf_has_the_interval_of_the_ledger():
    new, ledger = stored("same_information_digest.json"), stored("source_ledger_digest.json")["agreement"]
    for way, h in (("B_to_A", "A"), ("A_to_B", "B")):
        for k in ("estimate", "ci_low", "ci_high"):
            assert new["spellers"][way]["read_directly"]["largest"][k] == pytest.approx(ledger[h]["unique_model_fraction"]["largest_interval"][k], abs=1e-9)
