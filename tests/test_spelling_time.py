"""Seconds of flashing after a number of stimulation sequences, and when the EEG alone reaches an accuracy."""
import numpy as np
import pytest

from authorship.spelling_time import seconds_after, seconds_to_reach


def test_seconds_after_counts_whole_sequences():
    """Two selections of one person, one of another: flashes every 0.25 s, four flashes to a sequence."""
    onsets = [10 + 0.25 * np.arange(12), 3 + 0.25 * np.arange(8), 0.5 * np.arange(4)]
    sequences = [np.repeat([0, 1, 2], 4), np.repeat([1, 2], 4), np.repeat([5], 4)]
    found = seconds_after(onsets, sequences, np.array(["a", "a", "b"]), (1, 2, 99))
    assert found.shape == (2, 3)
    assert np.allclose(found[0], [1.0, 2.0, 2.5])  # the second selection ends after two sequences
    assert np.allclose(found[1], [2.0, 2.0, 2.0])


def test_seconds_to_reach_interpolates_and_stops_at_the_end():
    seconds, curve = np.array([2.0, 4.0, 10.0]), np.array([0.4, 0.6, 0.8])
    assert seconds_to_reach(0.5, seconds, curve) == pytest.approx(3.0) and seconds_to_reach(0.6, seconds, curve) == pytest.approx(4.0)
    assert seconds_to_reach(0.8, seconds, curve) == pytest.approx(10.0) and seconds_to_reach(0.3, seconds, curve) == pytest.approx(2.0)
    assert np.isnan(seconds_to_reach(0.81, seconds, curve))
