"""Language-model temperatures on ordinary text."""
import sys
from pathlib import Path

import numpy as np
import pytest

for entry in (Path(__file__).resolve().parents[1], Path(__file__).resolve().parents[1] / "scripts"):
    sys.path.insert(0, str(entry))

import ordinary_text as ot  # noqa: E402
from authorship.grid import SYMBOLS, symbol_index  # noqa: E402


def test_every_letter_counts_once_with_the_correct_text_before_it():
    contexts, targets = ot.letters_of(["AB", "AC"])
    assert contexts == ["", "A", "", "A"] and [SYMBOLS[t] for t in targets] == ["A", "B", "A", "C"]


def test_the_temperature_of_an_overconfident_model_is_found():
    rng = np.random.default_rng(0)
    logs = rng.normal(0, 1.5, (400, 36))
    truth = np.exp(logs) / np.exp(logs).sum(1, keepdims=True)
    contexts = [f"{SYMBOLS[i % 36]}{SYMBOLS[i // 36]}" for i in range(400)] * 25
    drawn = [int(rng.choice(36, p=truth[i % 400])) for i in range(len(contexts))]
    stated = truth ** 2 / (truth ** 2).sum(1, keepdims=True)  # twice as sure as it should be
    found = ot.fitted("made up", dict(zip(contexts, np.tile(stated, (25, 1)))), contexts, np.array(drawn))
    assert found["temperature"] == pytest.approx(2.0, rel=0.05) and found["letters"] == 10_000
    assert found["bits_at_the_temperature"] < found["bits_as_given"]


def test_rows_that_differ_from_the_archive_are_refused():
    """Half precision moves single probabilities; another way of scoring moves many."""
    stored = {str(i): np.full(36, 1 / 36) for i in range(200)}
    off = np.r_[0.9, np.full(35, 0.1 / 35)]
    one = {**stored, "7": off}
    assert ot.differences(stored, stored).max() == 0
    assert ot.differences(one, stored).max() == pytest.approx(0.9 - 1 / 36)
    ot.same_as_archive("made up", one, stored)
    with pytest.raises(ValueError, match="made up"):
        ot.same_as_archive("made up", {**stored, **{str(i): off for i in range(5)}}, stored)


def test_rows_survive_being_kept(tmp_path):
    rows = {"": np.full(36, 1 / 36, np.float32), "THE ": np.eye(36, dtype=np.float32)[symbol_index("Q")]}
    ot.keep(tmp_path / "x.npz", rows)
    back = ot.kept(tmp_path / "x.npz")
    assert set(back) == set(rows) and all(np.array_equal(back[k], rows[k]) for k in rows)
    assert ot.kept(tmp_path / "missing.npz") == {}


def test_only_models_that_still_answer_as_in_the_archive_are_named():
    """Their temperatures are in the stored table, one row each."""
    import pandas as pd

    assert set(pd.read_csv(ot.TABLE)["model"]) == set(ot.MODELS) and len(ot.MODELS) == 6
