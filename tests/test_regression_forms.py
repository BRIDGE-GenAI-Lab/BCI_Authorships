"""Readings that learn from known counts, in many forms, beside the forecast that needs none."""
import json
from pathlib import Path

import numpy as np
import pytest

import scripts.regression_forms as forms

DIGESTS = Path(__file__).resolve().parents[1] / "results" / "digests"
STORED = Path(__file__).resolve().parents[1] / "output" / "intermediate" / "same_eeg_ngram_A.npz"
COLUMNS = ("rescue", "capture", *forms.SIX, *(f"{k}|finer" for k in forms.SIX))


def _rows(n, seed=0):
    """Made-up spellers whose corrected and overturned shares are a linear function of three measures."""
    rng = np.random.default_rng(seed)
    x = {k: rng.uniform(0.2, 0.8, n) for k in forms.SIX}
    share = 0.2 + 0.5 * x["neural_top"] - 0.1 * x["fused_entropy"]
    x["rescue"], x["capture"] = share * x["changed"], (0.8 - share) * x["changed"]
    x.update({f"{k}|finer": x[k] if k == "changed" else 2 * x[k] + 1 for k in forms.SIX})  # another scale changes no linear form
    return x


def test_twentyfour_linear_forms_and_two_of_boosted_trees_with_either_eeg_calibration():
    assert len(forms.FORMS) == 52 and len(set(forms.FORMS)) == 52
    for finer in (False, True):
        of = [f for f in forms.FORMS.values() if f.finer == finer]
        assert len(of) == 26 and sum(f.trees for f in of) == 2 and {len(f.measures) for f in of} == {3, 4, 5, 6}
    assert not forms.FORMS[forms.USED].finer


def test_other_language_models_are_counted_in_the_learning_half_but_never_learned_from(tmp_path, monkeypatch):
    """Their letters in the half that learns give the counts of other people; measures with the finer EEG are stored for the letters that are read."""
    rng, spellers, people = np.random.default_rng(3), 2, 4
    monkeypatch.setattr(forms, "INTERMEDIATE", tmp_path)
    weights, sets = forms.FULL["gpt2"] + 1, forms.EVERY["everyday"] + 1
    typed = {f"{use}|everyday|rates": rng.random((spellers, weights, sets, people, len(forms.MEASURES))) for use in ("learn", "apply")}
    typed.update({f"{use}|everyday|letters": np.full((sets, people), 30) for use in ("learn", "apply")})
    typed.update({f"apply|everyday|{k}": rng.random((spellers, weights, 1, people, 2)) for k in forms.FORECASTS.values()})
    np.savez(tmp_path / "audit_typed_gpt2_A.npz", **typed, **{"apply|everyday|read_sets": np.array([forms.EVERY["everyday"]])})
    np.savez(tmp_path / "same_eeg_gpt2_A.npz", **{"apply|everyday|measures": rng.random((spellers, people, len(forms.SIX)))})
    learn, apply = forms.rows_of("gpt2", "A", "learn", "everyday"), forms.rows_of("gpt2", "A", "apply", "everyday")
    assert not any(k.endswith("|finer") for k in learn[0]) and all(f"{k}|finer" in apply[0] for k in forms.SIX)
    for kind in forms.KINDS:
        of = typed["learn|everyday|rates"][:, forms.FULL["gpt2"], forms.EVERY["everyday"], :, forms.MEASURES.index(forms.FROM_RATES[kind])]
        assert np.allclose(learn[0][kind], of.mean(1)) and np.allclose(learn[1][kind], of.ravel())


def test_a_form_with_the_finer_eeg_learns_from_and_reads_those_measures():
    """The two sets of measures hold different rules: a form finds the one that belongs to its own set."""
    a, b = _rows(200), _rows(100, 1)
    a, b = ({**x, **{f"{k}|finer": np.random.default_rng(9).permutation(x[k]) if k != "changed" else x[k] for k in forms.SIX}} for x in (a, b))
    own, finer = (forms.learned(forms.FORMS[name], a, b) for name in (forms.USED, f"{forms.USED}, finer EEG"))
    assert np.abs(own["rescue"] - b["rescue"]).max() < 1e-9 and np.abs(finer["rescue"] - b["rescue"]).max() > 0.01


def test_a_linear_form_finds_a_linear_rule():
    a, b = _rows(200), _rows(100, 1)
    for name, form in forms.FORMS.items():
        if form.target == "share" and not form.trees:
            found = forms.learned(form, a, b)
            for kind in ("rescue", "capture"):
                assert np.abs(found[kind] - b[kind]).max() < 1e-9, name


def test_no_reading_gives_more_than_was_changed_or_less_than_nothing():
    a, b = _rows(200), {k: 3 * v if k != "changed" else v for k, v in _rows(100, 1).items()}
    for name, form in forms.FORMS.items():
        found = forms.learned(form, a, b)
        for kind in ("rescue", "capture"):
            assert (found[kind] >= 0).all() and (found[kind] <= b["changed"]).all(), name


def test_letters_that_the_language_model_never_changed_teach_nothing_and_get_nothing():
    a, b = _rows(200), _rows(100, 1)
    none = {k: np.where(np.arange(200) < 5, 0.0, v) if k in ("changed", "rescue", "capture") else v for k, v in a.items()}
    b = {k: np.where(np.arange(100) < 5, 0.0, v) if k in ("changed", "rescue", "capture") else v for k, v in b.items()}
    for name, form in forms.FORMS.items():
        found = forms.learned(form, none, b)
        assert all(np.isfinite(found[k]).all() and (found[k][:5] == 0).all() for k in found), name


@pytest.fixture(scope="module")
def digest():
    path = DIGESTS / "regression_forms_digest.json"
    if not path.exists():
        pytest.skip("the digest is not there")
    return json.loads(path.read_text())


def test_the_form_used_elsewhere_has_the_errors_stored_there(digest):
    """The regression on six measures of Tables 2, S78 and S79 is one of the forms."""
    typed = json.loads((DIGESTS / "audit_typed_digest.json").read_text())["full_weight"]
    for learn, label in (("text_that_fits", ""), ("misfit_seen", "|misfit_seen")):
        of = digest["forms"][forms.USED][learn]
        for name, setting in forms.SETTINGS.items():
            for kind in ("rescue", "capture", "net"):
                assert of["averages"][name][kind] == pytest.approx(typed[setting]["averages"][kind]["readings"]["six_measures" + label]["mean_error"], abs=1e-6)
                assert of["one_person_at_a_time"][name][kind] == pytest.approx(typed[setting]["one_person_at_a_time"][kind]["readings"]["six_measures" + label]["mean_error"]["estimate"], abs=1e-6)


def test_the_closest_form_is_the_one_with_the_smallest_mean_error_over_the_settings(digest):
    for level in forms.LEVELS:
        for learn in forms.LEARN:
            for kind in ("rescue", "capture", "net"):
                mean = {name: np.mean([of[learn][level][s][kind] for s in forms.SETTINGS]) for name, of in digest["forms"].items()}
                found = digest["closest"][level][learn][kind]
                assert found["form"] == min(mean, key=mean.get) and found["mean_error"] == pytest.approx(min(mean.values()))


def test_the_forecast_beside_them_is_that_of_the_typed_analysis(digest):
    typed = json.loads((DIGESTS / "audit_typed_digest.json").read_text())["full_weight"]
    value = lambda x: x["estimate"] if isinstance(x, dict) else x  # noqa: E731
    for level in forms.LEVELS:
        for reading in ("audit", "audit_speller_eeg", "same_text_elsewhere"):
            for kind in ("rescue", "capture", "net"):
                wanted = np.mean([value(typed[s][level][kind]["readings"][reading]["mean_error"]) for s in forms.SETTINGS.values()])
                assert digest["beside"][level][reading][kind] == pytest.approx(wanted)


def test_errors_of_people_are_resampled_with_all_their_pairs_and_texts():
    """Two texts; person 1 is always off by 2 with the first reading and by 1 with the second, everybody else by 1 with both; the forecast
    with the speller's own EEG calibration is off by 1.5 for everybody."""
    person = np.repeat(np.arange(4), 3)
    first, second = np.where(person == 1, 2.0, 1.0), np.ones(12)
    parts = {text: [(person, {"audit": second, "audit_speller_eeg": 1.5 * second, "other": first}), (person, {"audit": second, "audit_speller_eeg": 1.5 * second, "other": second})] for text in ("a", "b")}
    out = forms.resampled_errors(parts, [4, 4], 200)
    assert out["audit"]["mean_error"] == {"estimate": 1.0, "ci_low": 1.0, "ci_high": 1.0}
    assert out["other"]["mean_error"]["estimate"] == pytest.approx(1.125) and out["other"]["error_minus_forecast"]["estimate"] == pytest.approx(0.125)
    assert out["other"]["error_minus_forecast"]["ci_low"] == 0.0 and 0.25 <= out["other"]["error_minus_forecast"]["ci_high"] <= 0.5
    assert "error_minus_forecast" not in out["audit"] and "error_minus_forecast_speller_eeg" not in out["audit_speller_eeg"]
    assert out["audit_speller_eeg"]["error_minus_forecast"] == {"estimate": 0.5, "ci_low": 0.5, "ci_high": 0.5}
    assert out["other"]["error_minus_forecast_speller_eeg"]["estimate"] == pytest.approx(-0.375)


def test_errors_for_one_person_agree_with_the_other_analysis(digest):
    """Mean over the five settings of the errors stored by ``audit_typed.py``, for the forecast and for each reading beside it."""
    typed = json.loads((DIGESTS / "audit_typed_digest.json").read_text())["full_weight"]
    for kind, of in digest["one_person"].items():
        assert set(of) == {"audit", "audit_speller_eeg", "six_measures", "six_measures|misfit_seen", "same_text_elsewhere", "closest"}
        for reading, e in of.items():
            stored = [typed[s]["one_person_at_a_time"][kind]["readings"][reading]["mean_error"]["estimate"] for s in forms.SETTINGS.values()] if reading != "closest" else [min(digest["closest"]["one_person_at_a_time"][learn][kind]["mean_error"] for learn in forms.LEARN)]
            assert e["mean_error"]["estimate"] == pytest.approx(np.mean(stored), abs=1e-6), (kind, reading)
            assert e["mean_error"]["ci_low"] < e["mean_error"]["estimate"] < e["mean_error"]["ci_high"]
            if reading != "audit":
                assert e["error_minus_forecast"]["estimate"] == pytest.approx(e["mean_error"]["estimate"] - of["audit"]["mean_error"]["estimate"])


@pytest.mark.skipif(not STORED.exists(), reason="needs the stored letters of both typed analyses")
def test_rows_hold_the_averages_and_the_single_people_of_one_text():
    averages, people = forms.rows_of("ngram", "A", "apply", "names")
    assert set(COLUMNS) <= set(averages) and len(averages["changed"]) == 90
    assert len(people["changed"]) % 90 == 0 and people["letters"].min() > 0
    assert set(people["person"]) == set(range(len(people["changed"]) // 90))
    for forecast in ("audit", "audit_speller_eeg"):
        assert people[forecast].shape == (len(people["changed"]), 2) and np.isfinite(people[forecast]).all()
    assert not np.array_equal(people["audit"], people["audit_speller_eeg"]) and np.array_equal(people["changed"], people["changed|finer"])
