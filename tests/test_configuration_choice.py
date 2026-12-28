"""Choosing between about equally accurate configurations by what each measure reads beforehand."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT = Path(__file__).resolve().parents[1]
for entry in (PROJECT, PROJECT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import configuration_choice as choice  # noqa: E402
from source_ledger import FEWEST, accuracy_bands  # noqa: E402

DIGESTS = PROJECT / "results" / "digests"
DIGEST = DIGESTS / choice.NAME


@pytest.fixture(scope="module")
def digest():
    return json.loads(DIGEST.read_text())


def test_a_group_reaches_from_a_configuration_to_one_point_more_accurate():
    accuracy = np.array([[0.500, 0.505, 0.509, 0.521]])
    assert choice.groups_of(accuracy)[0].astype(int).tolist() == [[1, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0], [0, 0, 0, 0]]  # one member is no choice


def test_groups_are_those_of_the_ledger_analysis():
    accuracy = np.round(np.random.default_rng(1).uniform(0.4, 0.6, 180), 3)  # many ties
    bands = [b for b in accuracy_bands(accuracy, accuracy) if b["spellers"] >= FEWEST]
    groups = choice.groups_of(accuracy[None], fewest=FEWEST)[0]
    assert sorted(b["spellers"] for b in bands) == sorted(groups.sum(1)[groups.any(1)])


def test_the_best_group_holds_the_most_accurate_and_those_one_point_below():
    accuracy = np.array([[0.500, 0.505, 0.510, 0.521], [0.60, 0.70, 0.695, 0.61]])
    assert choice.best_group(accuracy).astype(int).tolist() == [[[0, 0, 0, 0]], [[0, 1, 1, 0]]]


def test_the_lowest_value_is_chosen_and_ties_share_the_choice():
    groups = np.array([[[1, 1, 1, 0], [0, 1, 1, 1]]], bool)
    share = choice.chosen(np.array([[3.0, 1.0, 1.0, 0.0]]), groups)
    assert share.tolist() == [[[0, 0.5, 0.5, 0], [0, 0, 0, 1]]]
    assert choice.chosen(np.zeros((1, 4)), groups)[0, 0].tolist() == pytest.approx([1 / 3, 1 / 3, 1 / 3, 0])  # at random


def test_every_eeg_setting_counts_the_same():
    """Setting 1 has two groups that lose 1 and 3, setting 2 one group that loses 6, setting 3 none: (2 + 6) / 2."""
    groups = np.array([[[1, 1, 0], [0, 1, 1]], [[1, 1, 0], [0, 0, 0]], [[0, 0, 0], [0, 0, 0]]], bool)
    share = choice.chosen(np.array([[0.0, 1.0, 2.0], [0.0, 1.0, 2.0], [0.0, 1.0, 2.0]]), groups)
    assert choice.mean_outcome(share, np.array([[1.0, 3.0, 9.0], [6.0, 0.0, 0.0], [5.0, 5.0, 5.0]])) == pytest.approx(4.0)


def test_pairs_count_ties_as_one_half():
    """One setting, three configurations about equally accurate, losses 1 < 2 < 3."""
    accuracy, lost = np.array([[0.5, 0.501, 0.502]]), np.array([[1.0, 2.0, 3.0]])
    right = lambda v: choice.pairs_right(np.array([v], float), lost, choice.pairs_within(accuracy))  # noqa: E731
    assert right([1, 2, 3]) == 1 and right([3, 2, 1]) == 0 and right([0, 0, 0]) == 0.5
    assert right([1, 1, 0]) == pytest.approx((0.5 + 0 + 0) / 3)
    assert choice.pairs_right(np.array([[1.0, 2.0, 0.0]]), lost, choice.pairs_within([[0.5, 0.501, 0.9]])) == 1  # the third is not about as accurate


def test_the_regression_learns_only_in_the_choosing_half():
    rng = np.random.default_rng(2)
    m = {k: rng.uniform(0.1, 0.9, (3, 8)) for k in ("changed", "neural_top", "fused_entropy", "prior_bits", "neural_bits", "correct")}
    m["lost"] = 0.3 * m["changed"] + 0.1 * m["fused_entropy"] ** 2
    values = choice.rule_values(m, np.zeros((3, 8)))
    assert np.allclose(values["three_measures"], m["lost"])
    assert np.allclose(values["counted_losses"], m["lost"]) and np.all(values["fewest_possible"] == 0)
    assert set(values) == set(choice.RULES)


def test_low_share_high_confidence_low_entropy_and_high_accuracy_win():
    m = {"changed": np.array([[0.1, 0.2]]), "neural_top": np.array([[0.9, 0.8]]), "fused_entropy": np.array([[1.0, 2.0]]),
         "prior_bits": np.array([[0.1, 0.9]]), "neural_bits": np.array([[0.9, 0.1]]), "correct": np.array([[0.7, 0.6]]), "lost": np.array([[0.0, 0.1]])}
    values = choice.rule_values(m, m["lost"])
    for rule in ("most_accurate", "disagreement", "neural_confidence", "posterior_entropy", "ncf", "model_bits", "counted_losses", "fewest_possible"):
        assert values[rule][0, 0] < values[rule][0, 1], rule
    assert values["least_accurate"][0, 0] > values["least_accurate"][0, 1]
    assert np.ptp(values["random"]) == 0 and "lowest_weight" not in values
    assert choice.rule_values({**m, "weight": np.array([[0.3, 0.1]])}, m["lost"])["lowest_weight"].tolist() == [[0.3, 0.1]]  # typed text only


def test_the_weight_of_a_typed_configuration_is_that_of_its_place():
    """Two language models with three weights each: the weight runs fastest, and ``use`` picks configurations."""
    assert choice.weights_of(np.array([0.1, 0.5, 1.0]), 2, slice(None), 2).tolist() == [[0.1, 0.5, 1.0, 0.1, 0.5, 1.0]] * 2
    assert choice.weights_of(np.array([0.1, 0.5]), 2, np.array([False, False, True, True]), 1).tolist() == [[0.1, 0.5]]


def test_choices_and_pairs_equal_the_slow_way():
    rng = np.random.default_rng(6)
    keys = ("changed", "neural_top", "fused_entropy", "prior_bits", "neural_bits", "correct", "lost", "accuracy")
    here, there = ({k: np.round(rng.uniform(0.1, 0.9, (4, 40)), 2) for k in keys} for _ in "AB")
    here["correct"] = np.round(rng.uniform(0.60, 0.66, (4, 40)), 3)
    out = choice.one_direction(here, there, choice.groups_of, ("lost", "accuracy"))
    for rule, v in choice.rule_values(here, there["lost"]).items():
        lost, right = [], []
        for s in range(4):
            a, order = here["correct"][s], np.argsort(here["correct"][s], kind="stable")
            groups = [g for i, first in enumerate(order) for g in [[j for j in order[i:] if a[j] - a[first] <= 0.01]] if len(g) >= 2]
            lost.append(np.mean([np.mean([there["lost"][s, j] for j in g if v[s, j] <= min(v[s, k] for k in g) + 1e-12]) for g in groups]))
            pairs = [(i, j) for i in range(40) for j in range(i) if abs(a[i] - a[j]) <= 0.01]
            signs = [np.sign(np.round(v[s, i] - v[s, j], 12)) * np.sign(np.round(there["lost"][s, i] - there["lost"][s, j], 12)) for i, j in pairs]
            right.append(np.mean([(1 + x) / 2 for x in signs]))
        assert out[rule, "lost"] == pytest.approx(np.mean(lost)) and out[rule, "pairs_right"] == pytest.approx(np.mean(right)), rule


def test_intervals_leave_out_one_participant_at_a_time_and_name_the_resampled_ones():
    """The value of a rule is the weighted mean of what each participant contributes, so that the jackknife is that of a mean."""
    x = {"A": np.array([1.0, 2.0, 3.0, 6.0]), "B": np.array([2.0, 4.0, 9.0])}

    def build(people):
        w = {h: np.ones(len(x[h])) if people is None else people[h] for h in "AB"}
        mean = {h: np.einsum("p,p,p->", x[h], np.isfinite(x[h]), w[h]) / np.einsum("p,p->", np.isfinite(x[h]), w[h]) for h in "AB"}  # as ``averaged``: weights must be numbers
        return [{("ncf", "lost"): 0.0, ("random", "lost"): mean[h]} for h in "AB"]
    out = choice.with_intervals(build, {h: len(v) for h, v in x.items()}, 400)
    of = out["random"]["lost"]
    assert of["estimate"] == pytest.approx(4.0) and out["random"]["each_direction"]["lost"] == [3.0, 5.0]
    sd = np.sqrt(sum(v.var(ddof=1) / len(v) for v in x.values())) / 2
    assert 2 * sd < (of["ci_high"] - of["ci_low"]) / 2 < 4.5 * sd and of["ci_low"] + of["ci_high"] == pytest.approx(8.0)
    assert of["resampled"][0] < 4 < of["resampled"][1] and of["resampled"][1] - of["resampled"][0] < of["ci_high"] - of["ci_low"]
    assert out["random"]["lost_minus_ncf"]["estimate"] == pytest.approx(4.0) and "lost_minus_ncf" not in out["ncf"]


# ---- the stored result

def test_the_digest_comes_from_committed_code_and_the_usual_draws(digest):
    assert digest["code_dirty"] is False
    assert (digest["replicates"], digest["seed"]) == (2000, 20260726)
    assert digest["participants"] == {"A": 24, "B": 23}


def test_every_rule_group_and_outcome_is_reported(digest):
    for name, parts in digest["results"].items():
        for part, by_models in parts.items():
            for models, found in by_models.items():
                assert set(found["rules"]) == set(choice.RULES) | ({"lowest_weight"} if name.startswith("own_errors") else set()), (name, part, models)
                for rule, values in found["rules"].items():
                    assert set(values) >= set(choice.OUTCOMES[name])
                    for outcome in choice.OUTCOMES[name]:
                        v = values[outcome]
                        assert v["ci_low"] <= v["estimate"] <= v["ci_high"] and v["resampled"][0] <= v["resampled"][1]
                        if rule != "ncf":
                            assert values[f"{outcome}_minus_ncf"]["estimate"] == pytest.approx(v["estimate"] - found["rules"]["ncf"][outcome]["estimate"], abs=1e-12)


def test_the_bounds_bound(digest):
    """No rule loses less than the lowest loss that was there, and choosing at random is right in half of the pairs."""
    for parts in digest["results"].values():
        for by_models in parts.values():
            for found in by_models.values():
                lost = {r: v["lost"]["estimate"] for r, v in found["rules"].items()}
                assert min(lost, key=lost.get) == "fewest_possible"
                if "pairs_right" in found["rules"]["random"]:
                    assert found["rules"]["random"]["pairs_right"]["estimate"] == 0.5
                    assert found["rules"]["fewest_possible"]["pairs_right"]["estimate"] > 0.99


def test_the_losses_are_those_of_the_stored_analysis(digest):
    stored = json.loads((DIGESTS / "later_losses_digest.json").read_text())["read_in"]
    for half in "AB":
        assert digest["mean_loss_of_all"][half] == pytest.approx(stored[half]["lost"]["per_letter"]["mean"], abs=1e-12)
        for models in ("all_models", "neural_models"):
            assert digest["groups"]["another_context"]["nothing_fixed"][models][half]["groups"] == stored[half][models]["equal_accuracy"]["bands"]
