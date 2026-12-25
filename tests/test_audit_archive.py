"""Forecast against count in the archived contexts: what is fitted where, and what is counted."""
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT), str(PROJECT / "scripts")]

import audit_archive as aa  # noqa: E402
from authorship.audit import FACE_VALUE, GRID, over_people, read  # noqa: E402

HERE = (aa.INTERMEDIATE / "priors.parquet").exists()
recorded = pytest.mark.skipif(not HERE, reason="intermediate tables are not on this computer")


def averages(rng, n=60):
    """Averages of ``n`` spellers in which every measure carries some information about the counts."""
    base = rng.random(n)
    out = {c: base + 0.1 * rng.random(n) for c in aa.COLUMNS}
    out["changed"] = np.full(n, 3.0) + 0.1 * base  # large enough that no fitted value is cut
    return {**out, **{k: {"rescue": base + i / 10, "capture": 1 - base} for i, k in enumerate(aa.FORECASTS)}}


def both(rng):
    a = averages(rng)
    return a, aa.pooled([a, averages(rng)]), averages(rng)


# ---- what is fitted where

def test_curves_never_see_the_half_they_are_read_in():
    rng = np.random.default_rng(0)
    fit, b = both(rng), averages(rng)
    assert set(aa.forecasts(fit[:2], b, "net")) == set(aa.READINGS) - {"same_text_elsewhere"}
    before = {k: aa.forecasts(fit, b, k) for k in aa.KINDS}
    b["rescue"], b["capture"], b["eeg_right"] = rng.random(60), rng.random(60), rng.random(60)
    after = {k: aa.forecasts(fit, b, k) for k in aa.KINDS}
    for k in aa.KINDS:
        assert set(before[k]) == set(aa.READINGS)
        for reading in aa.READINGS:
            assert np.array_equal(before[k][reading], after[k][reading]), (k, reading)


def test_left_out_group_is_not_in_the_fit():
    rng = np.random.default_rng(1)
    (a, _, _), b, groups = both(rng), averages(rng), np.repeat(["x", "y", "z"], 20)
    with_misfit = lambda: (a, aa.pooled([a, a]))  # noqa: E731
    before = aa.forecasts(with_misfit(), b, "capture", groups)
    a["capture"] = np.where(groups == "y", 2.0, a["capture"])
    after = aa.forecasts(with_misfit(), b, "capture", groups)
    for reading in ("disagreement", "neural_confidence", "three_measures", "six_measures", "average_speller", "disagreement|misfit_seen", "three_measures|misfit_seen", "six_measures|misfit_seen"):
        assert np.allclose(before[reading][groups == "y"], after[reading][groups == "y"]), reading
        assert not np.allclose(before[reading][groups != "y"], after[reading][groups != "y"]), reading
    assert "same_speller_elsewhere" not in before


def test_curves_that_have_seen_misfit_are_fitted_on_both():
    rng = np.random.default_rng(7)
    (a, _, _), b = both(rng), averages(rng)
    harm = {k: (v if isinstance(v, dict) else v.copy()) for k, v in a.items()}
    harm["capture"] = harm["capture"] + 1.0
    alone, seen = aa.forecasts((a, None), b, "capture"), aa.forecasts((a, aa.pooled([a, harm])), b, "capture")
    assert not any(r.endswith(aa.MISFIT) for r in alone)
    assert np.array_equal(alone["disagreement"], seen["disagreement"]) and np.array_equal(alone["average_speller"], seen["average_speller"])
    assert seen["disagreement|misfit_seen"].mean() > seen["disagreement"].mean() + 0.3


def test_fitted_values_stay_between_nothing_and_the_changed_letters():
    rng = np.random.default_rng(8)
    fit, b = both(rng), averages(rng)
    b["changed"] = np.full(60, 0.05)
    for kind, low in (("rescue", 0.0), ("capture", 0.0), ("net", -0.05)):
        found = aa.forecasts(fit, b, kind)
        for reading in aa.FITTED:
            assert found[reading].min() >= low and found[reading].max() <= 0.05, (kind, reading)


def test_net_is_rescue_minus_capture():
    rng = np.random.default_rng(2)
    fit, b = both(rng), averages(rng)
    net, rescue, capture = (aa.forecasts(fit, b, k)["audit"] for k in ("net", "rescue", "capture"))
    assert np.allclose(net, rescue - capture) and np.allclose(aa.truth(b, "net"), b["rescue"] - b["capture"])


def test_the_six_measures_read_corrected_and_overturned_letters_separately():
    """Their net is the difference of the two readings, as for the forecast; the module's own reading is what is reported."""
    from authorship.changed_letters import fitted, read as six
    rng = np.random.default_rng(3)
    fit, b = both(rng), averages(rng)
    found = {k: aa.forecasts(fit, b, k) for k in aa.KINDS}
    for label, source in (("", fit[0]), (aa.MISFIT, fit[1])):
        direct = six(fitted(source, source), b)
        assert np.allclose(found["rescue"]["six_measures" + label], direct["rescue"]) and np.allclose(found["net"]["six_measures" + label], direct["rescue"] - direct["capture"])


def test_the_count_on_the_same_kind_of_text_stands_beside_the_one_on_text_that_fits():
    rng = np.random.default_rng(6)
    (a, seen, same), b = both(rng), averages(rng)
    found = aa.forecasts((a, seen, same), b, "net")
    assert np.array_equal(found["same_text_elsewhere"], same["rescue"] - same["capture"]) and np.array_equal(found["same_speller_elsewhere"], a["rescue"] - a["capture"])
    assert "same_text_elsewhere" not in aa.forecasts((a, seen, None), b, "net")


def test_a_measure_that_does_not_vary_gives_the_mean_count():
    flat = aa.curve(np.full(5, 0.3), np.array([0.1, 0.2, 0.3, 0.4, 0.5]), np.array([0.1, 0.3, 0.9]))
    assert np.allclose(flat, 0.3)
    assert np.allclose(aa.curve(np.arange(5.0), np.full(5, 0.2), np.array([2.5])), 0.2)


# ---- accuracy and its interval

def test_accuracy_of_a_forecast():
    found = aa.accuracy(np.array([0.1, 0.2, 0.4]), np.array([0.1, 0.1, 0.1]))
    assert found["mean_error"] == pytest.approx(0.4 / 3) and found["largest_error"] == pytest.approx(0.3)
    assert found["mean_difference"] == pytest.approx(0.4 / 3)


def test_net_losses_that_a_forecast_finds():
    count, forecast = np.array([-0.02, -0.01, 0.0, 0.03, 0.04]), np.array([-0.01, 0.01, -0.01, 0.02, -0.03])
    assert aa.net_losses(forecast, count) == {"counted": 2, "found": 1, "called_wrongly": 2, "spellers": 5}


def test_jackknife_of_a_mean_is_the_usual_interval_for_few_people():
    """Two groups: the standard error of the mean of their means, with Welch's degrees of freedom."""
    from scipy.stats import t
    rng = np.random.default_rng(5)
    a, b = rng.normal(0, 1, 24), rng.normal(0, 2, 23)
    point = (a.mean() + b.mean()) / 2
    left_out = {"A": [(np.delete(a, i).mean() + b.mean()) / 2 for i in range(24)], "B": [(a.mean() + np.delete(b, i).mean()) / 2 for i in range(23)]}
    found = aa.jackknife(point, left_out)
    va, vb = a.var(ddof=1) / 24, b.var(ddof=1) / 23
    half = t.ppf(0.975, (va + vb) ** 2 / (va ** 2 / 23 + vb ** 2 / 22)) * np.sqrt(va + vb) / 2
    assert found["estimate"] == point and found["ci_high"] - point == pytest.approx(half, rel=1e-9) and point - found["ci_low"] == pytest.approx(half, rel=1e-9)
    five = rng.normal(0, 1, 5)
    alone = aa.jackknife(five.mean(), {"cohort": [np.delete(five, i).mean() for i in range(5)]})
    assert alone["ci_high"] - alone["estimate"] == pytest.approx(2.776445 * five.std(ddof=1) / np.sqrt(5), rel=1e-6)


def test_a_mean_error_has_no_interval_below_zero():
    left_out = {"cohort": [0.1, 0.9, 0.4]}
    assert aa.jackknife(0.4, left_out)["ci_low"] < 0 and aa.jackknife(0.4, left_out, least=0.0)["ci_low"] == 0.0
    same = aa.jackknife(0.4, {"cohort": [0.4, 0.4, 0.4]})  # nobody makes a difference
    assert same["ci_low"] == pytest.approx(0.4) and same["ci_high"] == pytest.approx(0.4)


def test_readings_of_the_terms():
    """The finer EEG calibration is the main reading, the speller's own stands beside it, and so do both sources at face value; a half
    that only fits has none."""
    rng = np.random.default_rng(4)
    terms, finer = rng.random((2, 1, 5, 3, len(GRID), 3)) / 10
    terms[..., 0, 0] = finer[..., 0, 0] = 0.0
    data = {"measures": rng.random((1, 5, 3, len(aa.COLUMNS))), "terms": terms, "finer": finer}
    m = aa.averages(data, 0, np.array([1.0, 1.0, 0.0]))
    assert np.allclose(m["audit"]["rescue"], read(finer[0, :, :2].mean(1))["rescue"]) and np.allclose(m["audit_speller_eeg"]["capture"], read(terms[0, :, :2].mean(1))["capture"])
    assert np.allclose(m["calibrated_sources"]["rescue"], terms[0, :, :2].mean(1)[:, FACE_VALUE, 1])
    assert set(aa.averages({"measures": data["measures"]}, 0)) == set(aa.COLUMNS)
    only = aa.averages({k: data[k] for k in ("measures", "terms")}, 0)  # no finer calibration: the one that there is
    assert np.allclose(only["audit"]["capture"], read(terms[0].mean(1))["capture"]) and "audit_speller_eeg" not in only


def test_a_forecast_that_follows_the_text_takes_the_main_name():
    rng = np.random.default_rng(8)
    terms, finer = rng.random((2, 1, 5, 3, len(GRID), 3)) / 10
    follows, own = rng.random((2, 1, 5, 2, 2)) / 10
    data = {"measures": rng.random((1, 5, 3, len(aa.COLUMNS))), "terms": terms, "finer": finer, "crowds": np.array([[1.0, 1, 1], [1, 1, 0]]),
            "follows": follows, "follows_speller_eeg": own, "follows_fit": np.full((1, 5, 3), 2), "follows_fit_speller_eeg": np.full((1, 5, 3), 1)}
    some = np.array([1.0, 1.0, 0.0])
    m = aa.averages(data, 0, some)
    assert np.array_equal(m["audit"]["rescue"], follows[0, :, 1, 0]) and np.array_equal(m["audit_speller_eeg"]["capture"], own[0, :, 1, 1])
    assert np.array_equal(aa.averages(data, 0)["audit"]["rescue"], follows[0, :, 0, 0])
    assert np.allclose(m["audit_one_trust"]["capture"], read(finer[0, :, :2].mean(1))["capture"])
    assert np.allclose(m["audit_one_trust_speller_eeg"]["capture"], read(terms[0, :, :2].mean(1))["capture"])
    with pytest.raises(ValueError):  # nobody read the letters of these two together
        aa.averages(data, 0, np.array([0.0, 1.0, 1.0]))
    given = aa.trust_given([m])
    assert given["median_exponent"] == GRID[2][0] and given["after_an_error"]["median_share"] == GRID[2][1] and given["median_recovery"] == 0.25


def test_errors_by_eeg_accuracy_use_every_person_under_the_common_trust():
    measures, common = np.zeros((1, 2, 6, len(aa.COLUMNS))), np.zeros((1, 2, 6, 2))
    measures[..., aa.COLUMNS.index("eeg_right")] = np.array([0.9, 0.1, 0.5, 0.2, 0.6, 0.8])
    common[..., 0] = np.array([0.03, 0.10, 0.05, 0.12, 0.07, 0.01])  # rescues that nobody counted
    found = aa.by_eeg_accuracy({"measures": measures, "follows_common": common}, 0)
    assert np.allclose(found["eeg_right"], [0.15, 0.55, 0.85]) and np.allclose(found["rescue"], [0.11, 0.06, 0.02]) and np.allclose(found["net"], found["rescue"])


def test_letters_read_with_fewer_keys_use_their_own_flat_prior():
    """A speller with 27 keys: the flat prior is one over 27, and a model that is flat over the keys earns no shared bits."""
    rng = np.random.default_rng(3)
    q, p = np.zeros((50, 36)), np.zeros((50, 36))
    q[:, :27], p[:, :27] = rng.dirichlet(np.ones(27) * 0.3, 50), 1 / 27
    values, terms = aa.letters_read(q, p, q * p / (q * p).sum(1, keepdims=True), rng.integers(0, 27, 50), keys=np.arange(27))
    assert terms.shape == (50, len(GRID), 3) and np.allclose(terms[..., 0], 0, atol=1e-9)
    assert values.shape == (50, len(aa.COLUMNS)) and np.isfinite(values).all()


# ---- the recorded letters

@pytest.fixture(scope="module")
def small():
    """Two decoders at two amounts of EEG with two language models, temperatures from half A, letters of half B."""
    table = aa.selections("swlda8")
    priors, index = aa.stored_priors(["ngram5_kn", "gpt2"])
    raw = {(d, a): rows for d in ("swlda8", "logistic") for a, rows in zip((3, 99), aa.neural_posteriors(d, (3, 99)))}
    return table, raw, priors, index, aa.temperatures(table, raw, priors, index, "A")


def contexts_of(table, index, eeg):
    return table["context_prefix"].map(index).to_numpy(int)[eeg.rows][:, None]


@recorded
def test_fast_reading_equals_letter_by_letter(small):
    table, raw, priors, index, warm = small
    eeg, weights = aa.eeg_of(table, raw, warm, "B"), np.array([0.3, 1.0])
    contexts = contexts_of(table, index, eeg)
    data = aa.read_spellers(eeg, contexts, priors, warm, weights)
    s = data["names"].index(("logistic", 3, "gpt2"))
    q = aa.scaled(raw["logistic", 3][eeg.rows], warm["eeg"]["logistic", 3])
    p = aa.scaled(priors["gpt2"][contexts[:, 0]], warm["model"]["gpt2"])
    for w, weight in enumerate(weights):
        working = aa.at_weight(p, weight)
        values, terms = aa.letters_read(q, p, aa.fuse(q, working), eeg.targets, working=working)
        assert np.allclose(data["measures"][w, s], eeg.mean @ values, atol=1e-9)
        assert np.allclose(data["terms"][w, s], np.einsum("pl,lgk->pgk", eeg.mean, terms), atol=1e-6)


@recorded
def test_targets_of_the_read_half_reach_the_count_only(small):
    table, raw, priors, index, warm = small
    changed = table.copy()
    changed.loc[aa.halves(table) == "B", "target_symbol"] = "E"
    again = aa.temperatures(changed, raw, priors, index, "A")
    assert again["eeg"] == warm["eeg"] and again["finer"] == warm["finer"] and again["model"] == warm["model"]
    eeg = [aa.eeg_of(t, raw, warm, "B") for t in (table, changed)]
    one, two = (aa.read_spellers(e, contexts_of(table, index, e), priors, warm, np.ones(1)) for e in eeg)
    assert np.array_equal(one["terms"], two["terms"]) and np.array_equal(one["finer"], two["finer"]) and not np.allclose(one["measures"], two["measures"])


@recorded
def test_counts_equal_those_of_the_typing_engine(small):
    from authorship.free_text import MEASURES, type_messages
    from unseen_models import Recorded
    table, raw, priors, index, warm = small
    eeg, weights = aa.eeg_of(table, {("swlda8", 3): raw["swlda8", 3]}, warm, "B"), np.array([0.4, 1.0])
    contexts = contexts_of(table, index, eeg)
    data = aa.read_spellers(eeg, contexts, {"ngram5_kn": priors["ngram5_kn"]}, warm, weights)
    p, n = aa.scaled(priors["ngram5_kn"][contexts[:, 0]], warm["model"]["ngram5_kn"]), len(eeg.rows)
    sums = type_messages(eeg.q, eeg.targets, [np.array([i]) for i in range(n)], eeg.person, np.ones((1, n), bool), Recorded(p), weights)[0, :, 0]
    means = sums / sums[..., MEASURES.index("letters")][..., None]
    for ours, theirs in (("capture", "harm"), ("rescue", "rescue"), ("changed", "changed"), ("fused_entropy", "fused_entropy"), ("prior_bits", "prior_bits"),
                         ("neural_bits", "neural_bits"), ("neural_top", "neural_top"), ("eeg_right", "neural_correct"), ("shared_bits", "shared_bits"), ("neural_entropy", "neural_entropy"),
                         ("prior_entropy", "prior_entropy")):
        assert np.allclose(data["measures"][:, 0, :, aa.COLUMNS.index(ours)], means[..., MEASURES.index(theirs)], atol=1e-9), ours
    shared = over_people(data["terms"][1, 0].astype(float))[FACE_VALUE, 0]
    assert shared == pytest.approx(means[1, :, MEASURES.index("shared_bits")].mean(), abs=1e-5)


@recorded
def test_the_third_cohort_can_do_without_a_persons_own_letters():
    """One temperature for every person, the one that fits the other four people; as stored, one for every visit."""
    own, others = aa.ThirdCohort(), aa.OtherPeoplesTemperature()
    raw = aa.normalised(np.load(aa.COHORTS / "third.npz")["evidence"][:, [i for i in range(28) if i != 26]])
    places, letter = raw.argmax(1), np.arange(len(raw))
    second = np.where(np.arange(27) == places[:, None], -1.0, raw).argmax(1)
    odds = lambda x: np.log(x[letter, places] / x[letter, second])  # noqa: E731
    clear = (odds(raw) > 0.1) & (raw[letter, second] > 1e-9)  # above the floor under every probability
    temperature = {k: odds(raw)[clear] / odds(c.recorded[:, aa.THIRD_KEYS])[clear] for k, c in (("own", own), ("others", others))}
    within = np.array([aa.THIRD_KEYS.index(t) for t in others.targets])
    for person in others.people:
        mine = others.person == person
        assert np.allclose(temperature["others"][mine[clear]], aa.fit_temperature(raw[~mine], within[~mine]), rtol=1e-6)
    assert max(np.ptp(temperature["own"][(own.person == p)[clear]]) for p in own.people) > 0.01


@recorded
def test_sessions_and_warmth_change_only_what_they_should(small):
    table, raw, priors, index, warm = small
    matched = aa.well_matched(table)
    sessions = table["study_participant_id"] + "|" + table["session_id"].astype(str)
    assert sessions.nunique() == 115 and sessions[matched].nunique() == 85 and not set(sessions[matched]) & set(sessions[~matched])

    def reading(**change):
        eeg = aa.eeg_of(table, {("swlda8", 99): raw["swlda8", 99]}, warm, "B", **change)
        return eeg, aa.read_spellers(eeg, contexts_of(table, index, eeg), {"gpt2": priors["gpt2"]}, warm, np.ones(1))["measures"][0, 0]
    (whole, all_), (high, a), (low, b) = reading(), reading(kept=matched), reading(kept=~matched)
    assert len(high.rows) + len(low.rows) == len(whole.rows) and list(high.people) == list(whole.people)
    n = [np.bincount(e.person, minlength=len(whole.people)) for e in (high, low)]
    assert np.allclose(sum(np.nan_to_num(x) * k[:, None] for x, k in zip((a, b), n)) / sum(n)[:, None], all_)
    top = aa.COLUMNS.index("neural_top")
    assert (reading(warmth=1.25)[1][:, top] < all_[:, top]).all() and (reading(warmth=0.8)[1][:, top] > all_[:, top]).all()


@recorded
def test_stated_chance_and_frequency_agree_when_letters_follow_the_forecast(small):
    """Letters drawn from the forecast's own chances: the bins must meet, and the perfect error is what is left."""
    table, raw, priors, index, warm = small
    eeg = aa.eeg_of(table, {("swlda8", 3): raw["swlda8", 3]}, warm, "B")
    contexts, gpt2 = contexts_of(table, index, eeg), {"gpt2": priors["gpt2"]}
    g = aa.fuse(eeg.finer[0], aa.scaled(priors["gpt2"][contexts[:, 0]], warm["model"]["gpt2"]))
    rng, errors = np.random.default_rng(0), []
    for i in range(30):
        eeg.targets = (g.cumsum(1) > rng.random((len(g), 1))).argmax(1)
        data = aa.read_spellers(eeg, contexts, gpt2, warm, np.ones(1), spread=True)
        m, said = aa.averages(data, 0), over_people(data["finer"][0, 0].astype(float))[FACE_VALUE]
        errors.append([abs(said[i] - m[k][0]) for i, k in ((1, "rescue"), (2, "capture"))])
        if i == 0:
            for n, stated, seen in aa.stated_and_observed(eeg, contexts, gpt2, warm, np.array([FACE_VALUE])).values():
                enough = n > 30
                assert enough.any() and (np.abs(stated - seen)[enough] / n[enough] < 4 * 0.5 / np.sqrt(n[enough])).all()
    perfect = aa.perfect_error(data, np.array([FACE_VALUE]))
    assert perfect["rescue"] == pytest.approx(np.mean(errors, 0)[0], rel=0.4) and perfect["capture"] == pytest.approx(np.mean(errors, 0)[1], rel=0.4)
