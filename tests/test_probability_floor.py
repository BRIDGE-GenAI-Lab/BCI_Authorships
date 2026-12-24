"""The smallest probability that a source may state is varied in every place that reads it, and put back afterwards."""
import re
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT = Path(__file__).resolve().parents[1]
for entry in (PROJECT, PROJECT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from authorship import calibration, information_share, speller_systems  # noqa: E402
from probability_floor import HOLDERS, MAIN_FLOOR, below_the_floor, floor_of, spellers  # noqa: E402


def test_the_floor_is_changed_everywhere_and_put_back():
    before = [getattr(m, name) for m, name in HOLDERS]
    assert set(before) == {MAIN_FLOOR}
    with pytest.raises(RuntimeError):
        with floor_of(1e-4):
            assert {getattr(m, name) for m, name in HOLDERS} == {1e-4}
            raise RuntimeError
    assert [getattr(m, name) for m, name in HOLDERS] == before


def test_no_module_between_posterior_and_ledger_holds_a_floor_that_is_not_changed():
    held = {(m.__name__, name) for m, name in HOLDERS}
    for module in (calibration, information_share, speller_systems):
        for name in re.findall(r"\b(PROBABILITY_FLOOR|FLOOR)\b", Path(module.__file__).read_text()):
            if hasattr(module, name):
                assert (module.__name__, name) in held


def test_one_target_with_a_tiny_probability_sets_the_temperature_only_without_a_floor():
    rng = np.random.default_rng(0)
    rows = np.full((400, 36), 0.2 / 35)
    targets = rng.integers(0, 36, 400)
    rows[np.arange(400), targets] = 0.8
    rows[0] = 1e-250
    rows[0, (targets[0] + 1) % 36] = 1.0
    found = []
    for floor in (1e-6, 1e-12, 1e-300):
        with floor_of(floor):
            found.append(calibration.fit_temperature(rows, targets))
    assert abs(found[0] - found[1]) < 0.15 and found[2] > found[1] + 0.5


def test_targets_below_the_floor_are_counted_with_their_participants():
    rows = np.full((4, 36), 1 / 36)
    rows[1, 5] = rows[2, 5] = rows[3, 5] = 1e-20
    assert below_the_floor(rows, np.array([5, 5, 5, 4]), np.array(["a", "b", "b", "c"])) == {"selections": 2, "participants": 1}


def test_reading_equals_ablation_when_both_sources_state_the_chances_they_have():
    """The target is symbol 0. The EEG favours it in 60% of 3,500 letters, the language model in 30%, independently of each other."""
    q, p = np.full((3500, 36), 0.4 / 35), np.full((3500, 36), 0.7 / 35)
    favourites = [(0, 0)] * 630 + [(0, 1)] * 1470 + [(1, 0)] * 420 + [(1, 1)] * 28 + [(1, 2)] * 952
    for row, (of_q, of_p) in enumerate(favourites):
        q[row, of_q], p[row, of_p] = 0.6, 0.3
    read, true = spellers({"d": q}, {"m": p, "flatter": p ** 0.5 / (p ** 0.5).sum(1, keepdims=True)}, np.zeros(3500, int), np.zeros(3500, int))
    assert read[0] == pytest.approx(true[0], abs=1e-12) and 0 < read[0] < 1
    assert abs(read[1] - true[1]) > 0.01  # a source that understates what it knows
