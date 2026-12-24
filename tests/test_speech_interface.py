"""Words read by a speech decoder alone and as shown after its language models."""
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from speech_interface import compare, load, matched, share, words  # noqa: E402

CAT, HAT, SAT = ("K", "AE", "T"), ("HH", "AE", "T"), ("S", "AE", "T")


def spoken(*parts):
    return [sound for word in parts for sound in (*word, "SIL")]


def test_words_are_split_at_the_pause():
    assert words(["SIL", "K", "AE", "T", "SIL", "SIL", "HH", "AE", "T"]) == [CAT, HAT]
    assert words([]) == []


def test_words_are_matched_in_order():
    right, errors = matched([CAT, HAT, SAT], [CAT, SAT])  # one word left out
    assert right.tolist() == [True, False, True] and errors == 1
    right, errors = matched([CAT, HAT], [CAT, CAT, HAT])  # one word too many
    assert right.tolist() == [True, True] and errors == 1


def test_rescued_and_overturned_words_are_counted_against_the_decoder_alone():
    found = compare(spoken(CAT, HAT, SAT), alone=spoken(CAT, CAT, SAT), shown=spoken(CAT, HAT, HAT))
    assert found == {"words": 3, "alone": 2, "shown": 2, "rescued": 1, "overturned": 1, "sentence_alone": 0, "sentence_shown": 0}
    assert compare(spoken(CAT), alone=spoken(HAT), shown=spoken(CAT))["sentence_shown"] == 1


def test_share_resamples_days():
    out = share(np.array([1.0, 3.0]), np.array([2.0, 4.0]), np.random.default_rng(0), 500)
    assert out["estimate"] == pytest.approx(4 / 6) and out["ci_low"] == pytest.approx(0.5) and out["ci_high"] == pytest.approx(0.75)


def test_loader_refuses_anything_but_plain_data(tmp_path):
    good, bad = tmp_path / "good.pkl", tmp_path / "bad.pkl"
    good.write_bytes(pickle.dumps({"a": np.arange(3)}))
    bad.write_bytes(pickle.dumps(Path("x")))
    assert load(good)["a"].tolist() == [0, 1, 2]
    with pytest.raises(pickle.UnpicklingError):
        load(bad)
