"""Rules for the language model's weight that read the forecast."""
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT), str(PROJECT / "scripts")]

import audit_weight as aw  # noqa: E402
from authorship.audit import GRID, over_people, read  # noqa: E402
from authorship.free_text import MEASURES  # noqa: E402

WEIGHTS, SPELLERS, PEOPLE = aw.WEIGHTS, 6, 5


def made(rng, people=PEOPLE):
    """Rates [speller, weight, 2 sets, participant, measure] in which everything grows with the weight."""
    w = np.linspace(0, 1, len(WEIGHTS))[None, :, None, None]
    base, other = 0.5 + rng.random((SPELLERS, 1, 1, people)), rng.random((SPELLERS, 1, 1, people))
    out = np.zeros((SPELLERS, len(WEIGHTS), 2, people, len(MEASURES)))
    of = {"prior_bits": base * w, "neural_bits": 2 - w * base, "changed": 0.2 * base * w, "harm": 0.08 * base * w ** 2, "neural_top": 0.4 + 0.1 * other, "neural_correct": 0.5 + 0 * base,
          "correct": 0.5 + 0.1 * base * w, "fused_entropy": 2 - base * w, "neural_entropy": 2 + 0 * base, "prior_entropy": 3 + 0 * base, "shared_bits": 0.3 - 0.5 * w * base, "letters": 100 + 0 * base}
    for k, v in of.items():
        out[..., MEASURES.index(k)] = np.broadcast_to(v, out.shape[:-1])
    terms = rng.random((SPELLERS, len(WEIGHTS), people, len(GRID), 3)) * 0.02
    terms[..., 2] = 0.06 * np.broadcast_to((base * w)[:, :, 0, :, None], terms.shape[:-1])
    terms[..., 0, 0] = 0
    return out, terms


@pytest.fixture(scope="module")
def example():
    rng = np.random.default_rng(0)
    (learn, _), (use, terms) = made(rng), made(rng)
    learned = aw.rules(aw.read_rules(learn), (0.01, 0.02, 0.03))
    return use, terms, learned, aw.read_rules(use, {"audit": aw.forecast(terms)})


def test_capped_is_never_above_either_curve(example):
    _, _, learned, c = example
    a, b, both = (aw.chosen(c, r, learned, (0.01, 0.02, 0.03)) for r in (aw.CURVE, "confidence_fitted", "capped"))
    assert np.array_equal(both, np.minimum(a, b)) and (a != b).any()


def test_weight_grows_with_the_accepted_loss_and_meets_it(example):
    _, terms, learned, c = example
    j = aw.chosen(c, "audit", learned, (0.01, 0.02, 0.03))
    assert (np.diff(j, axis=1) >= 0).all() and (np.diff(j, axis=1) > 0).any()
    loss = aw.forecast(terms)[..., 1]  # at the chosen weight the forecast loss is the accepted one, unless no weight reaches it
    at = np.array([np.interp(np.log(c["weight"][j[s, 1]]), np.log(WEIGHTS), loss[s]) for s in range(SPELLERS)])
    reached = loss.max(1) > 0.02
    assert np.allclose(at[reached], 0.02, atol=2e-3) and (j[~reached, 1] == len(c["weight"]) - 1).all()


def test_every_weight_costs_too_much():
    rng = np.random.default_rng(1)
    use, terms = made(rng)
    terms[..., 2] = 0.2
    c = aw.read_rules(use, {"audit": aw.forecast(terms)})
    assert (aw.chosen(c, "audit", {}, (0.01, 0.02)) == 0).all()


def test_weight_with_the_largest_forecast_gain_needs_no_accepted_loss():
    rng = np.random.default_rng(6)
    use, _ = made(rng)
    w = np.linspace(0, 1, len(WEIGHTS))
    told = np.zeros((SPELLERS, len(WEIGHTS), 2))
    told[..., 0], told[..., 1] = 0.10 * w, np.where(np.arange(SPELLERS)[:, None] < 3, 0.15 * w ** 3, 0.0)  # overturned letters outgrow the corrected ones in three spellers
    c = aw.read_rules(use, {"audit": told})
    j = aw.chosen(c, "most_forecast_gain", {}, (0.01, 0.03))
    assert np.array_equal(j[:, 0], j[:, 1]) and (j[3:] == len(c["weight"]) - 1).all()
    best = np.interp(np.log(c["weight"][j[:3, 0]]), np.log(WEIGHTS), np.arange(len(WEIGHTS)))
    net = told[0, :, 0] - told[0, :, 1]
    assert np.allclose(best, net.argmax(), atol=0.05) and 0 < net.argmax() < len(WEIGHTS) - 1  # the grid of weights is finer than the typed ones
    assert aw.available([(aw.read_rules(use), {})], aw.RULES) == [r for r in aw.RULES if r not in (*aw.AUDITS, "most_forecast_gain")]


def test_tuned_weight_drops_to_the_smallest_where_the_sources_contradict_each_other(example):
    use, _, learned, c = example
    fixed, dropped = (aw.chosen(c, r, learned, (0.01, 0.02, 0.03)) for r in ("fixed_weight", "tuned_or_smallest"))
    shared = np.stack([np.interp(np.log(c["weight"]), np.log(WEIGHTS), use[s, :, 0, :, MEASURES.index("shared_bits")].mean(1)) for s in range(SPELLERS)])
    below = np.take_along_axis(shared, fixed, 1) < 0
    assert below.any() and (dropped[below] == 0).all() and np.array_equal(dropped[~below], fixed[~below])


def test_draws_equal_direct_averages():
    rng = np.random.default_rng(2)
    _, terms = made(rng)
    terms[1, :, 2] = np.nan  # one person has no letters with one speller
    draws = np.stack([np.bincount(rng.integers(0, PEOPLE, PEOPLE), minlength=PEOPLE) for _ in range(7)]).astype(float)
    draws[draws.sum(1) == draws[:, 2]] = 1.0
    fast = aw.drawn_forecast(terms.astype(np.float32), draws, block=3)
    for r, people in enumerate(draws):
        of = read(over_people(terms, people))
        assert np.allclose(fast[r], np.stack([of["rescue"], of["capture"]], -1), atol=1e-6)


def test_forecasts_are_taken_from_the_letters_that_set_the_weight():
    """Two read sets, one speller of two, everybody together or every person alone; one trust from the finer EEG where there is one."""
    rng = np.random.default_rng(5)
    follows, alone, terms = rng.random((2, 3, 2, 4, 2)), rng.random((2, 3, 2, 5, 2)), rng.random((2, 3, 2, 5, len(GRID), 3))
    found = {"read_sets": np.array([6, 0]), "follows": follows, "follows_alone": alone, "terms": 0 * terms, "finer": terms}
    everybody, single = aw.told(found, 0, slice(1, 2)), aw.told(found, 0, slice(1, 2), alone=True)
    assert np.array_equal(everybody["audit"], follows[1:2, :, 1, 0]) and np.allclose(everybody["audit_one_trust"], aw.forecast(terms[1:2, :, 1]))
    assert np.array_equal(single["audit"], alone[1:2, :, 1]) and np.allclose(single["audit_one_trust"][:, :, 3], aw.forecast(terms[1:2, :, 1, 3:4]))


def test_gain_at_equal_loss_and_loss_at_equal_gain():
    lost, gained = np.array([0.0, 0.01, 0.03]), np.array([0.0, 0.04, 0.06])
    assert aw.at_level(0.02, lost, gained) == pytest.approx(0.05) and aw.at_level(0.05, gained, lost) == pytest.approx(0.02)
    assert np.isnan(aw.at_level(0.05, lost, gained))


def test_pairs_above_the_limit_at_an_accepted_loss_and_at_equal_gain():
    """Two rules, three people, two spellers, three accepted losses: rule b gains less, and at the gain of the tuned weight it has cost more."""
    def rule(loss, gain):
        return np.stack([np.broadcast_to(np.array(x)[None, None], (3, 2, 3)) for x in (loss, gain)]).astype(float)
    found = {aw.CURVE: rule([0.01, 0.02, 0.09], [0.02, 0.05, 0.07]), "fixed_weight": rule([0.01, 0.02, 0.04], [0.02, 0.04, 0.05]), "usual_fusion": rule([0.1] * 3, [0.06] * 3)}
    of = aw.person_summary(found, 1, 20)
    assert of["participants"] == 3 and of["pairs"] == 6
    assert of["rules"][aw.CURVE]["above_5_percent"]["estimate"] == 0.0 and of["rules"]["usual_fusion"]["above_5_percent"]["estimate"] == 1.0
    assert of["rules"][aw.CURVE]["gain_minus_tuned_weight"]["estimate"] == pytest.approx(0.01)
    assert of["rules"][aw.CURVE]["above_5_percent_at_equal_gain"]["estimate"] == pytest.approx(0.0) and "above_5_percent_at_equal_gain" not in of["rules"]["usual_fusion"]


def test_one_person_reads_one_set_and_counts_in_another(example):
    use, terms, _, _ = example
    learned = aw.rules(aw.read_rules(made(np.random.default_rng(3))[0]), (0.02,))
    said = np.stack([aw.forecast(terms[:, :, p:p + 1]) for p in range(PEOPLE)], 2)
    found = aw.of_each_person(use, {"audit": said}, learned, 0, 1, (0.02,), WEIGHTS, (aw.CURVE, "audit", "usual_fusion"))
    p = 3
    c = aw.read_rules(use[:, :, :, p:p + 1], {"audit": aw.forecast(terms[:, :, p:p + 1])})
    j = aw.chosen(c, "audit", learned, (0.02,))[:, 0]
    assert np.allclose(found["audit"][0, p, :, 0], c["harm"][np.arange(SPELLERS), j]) and np.allclose(found["audit"][1, p, :, 0], c["gain"][np.arange(SPELLERS), j])
    assert found["usual_fusion"].shape == (2, PEOPLE, SPELLERS, 1)


# ---- the regression on six measures as a rule

def follows_its_measures(rng, sets=7):
    """Rates in which the share of changed letters that are overturned is a linear function of shared bits."""
    out = np.repeat(made(rng)[0][:, :, :1], sets, 2)
    at = {k: MEASURES.index(k) for k in MEASURES}
    out[..., at["harm"]] = out[..., at["changed"]] * (0.45 - 0.5 * out[..., at["shared_bits"]])
    out[..., at["rescue"]] = out[..., at["changed"]] * 0.3
    return out


def test_the_regression_sets_the_largest_weight_that_costs_no_more_than_accepted():
    rng = np.random.default_rng(8)
    learned = aw.learned_rules({k: follows_its_measures(rng) for k in ("everyday", "names", "random", "digits")})["everyday"]["main"]
    use = follows_its_measures(rng)
    c = aw.read_rules(use)
    for rule in aw.SIX:
        j = aw.chosen(c, rule, learned, (0.01, 0.02, 0.03))
        lost = np.take_along_axis(c["harm"], j, 1)
        reached = c["harm"].max(1)[:, None] > np.array([0.01, 0.02, 0.03])
        assert reached.any() and np.allclose(lost[reached], np.broadcast_to([0.01, 0.02, 0.03], lost.shape)[reached], atol=2e-3), rule
        assert (j[~reached] == len(c["weight"]) - 1).all(), rule


def test_the_regression_that_saw_misfitting_text_never_saw_the_kind_that_is_read():
    rng = np.random.default_rng(9)
    of = {k: follows_its_measures(rng) for k in ("everyday", "names", "random", "digits")}
    before = aw.learned_rules(of)
    names = of["names"].copy()
    names[..., MEASURES.index("harm")] *= 0.1
    after = aw.learned_rules({**of, "names": names})
    alone, seen = aw.SIX
    for kind in of:
        for aims in ("main", "sweep"):
            same = lambda rule: all(np.allclose(x, y) for x, y in zip(before[kind][aims][rule], after[kind][aims][rule]))  # noqa: B023,E731
            assert same(alone) and same(seen) == (kind == "names"), (kind, aims)
    assert np.array_equal(before["names"]["main"]["fixed_weight"], aw.rules(aw.read_rules(of["everyday"]), aw.AIMS)["fixed_weight"])
