"""Scores of the calibration phase with the scored word left out of the decoder's training."""
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mne")
PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT), str(PROJECT / "scripts")]

import calibration_phase as cp  # noqa: E402
from authorship.swlda import ONLINE_CHANNELS  # noqa: E402


def test_phase2_runs_finds_every_stretch():
    assert cp.phase2_runs(np.array([1, 2, 2, 3, 2, 2, 2])) == [(1, 3), (4, 7)]
    assert cp.phase2_runs(np.array([2, 2])) == [(0, 2)]
    assert cp.phase2_runs(np.array([1, 3])) == []


def test_folds_never_split_a_word_and_fit_three_files():
    three = cp.folds_of(["c.edf", "a.edf", "b.edf"])
    assert three == {"a.edf": 0, "b.edf": 1, "c.edf": 2}
    seven = cp.folds_of([f"{i}.edf" for i in range(7)])
    assert len(seven) == 7 and sorted(set(seven.values())) == [0, 1, 2, 3, 4]
    with pytest.raises(ValueError):
        cp.folds_of(["only.edf"])


def letter(file, position, flashes=6, clean=None):
    member = np.zeros((flashes, 36))
    member[np.arange(flashes), np.arange(flashes)] = 1
    return cp.Letter(file=file, word="AB", position=position, target=0, epochs=np.full((flashes, 1, 2), float(position)), member=member,
                     onset=np.arange(flashes) / 8, sequence=np.zeros(flashes, int), artifact_free=np.ones(flashes, bool) if clean is None else clean)


def test_no_letter_is_scored_by_a_decoder_that_saw_its_word():
    files = ["a.edf", "b.edf", "c.edf"]
    flashes = {f: (np.zeros((4, 1, 2)), np.array([1, 0, 0, 0])) for f in files}
    fitted_on = []

    def fit(epochs, labels, groups):
        fitted_on.append(set(groups))
        return lambda e: np.full(len(e), len(fitted_on), float)

    letters = [letter(f, k) for f in files for k in range(2)]
    fold = cp.folds_of(files)
    scores = cp.left_out_scores(fit, letters, flashes, fold)
    assert len(scores) == 6 and len(fitted_on) == 3
    for one, own in zip(letters, scores):
        assert one.file not in fitted_on[int(own[0]) - 1]


def test_flashes_with_an_artefact_get_no_score():
    flashes = {f: (np.zeros((4, 1, 2)), np.array([1, 0, 0, 0])) for f in ("a.edf", "b.edf")}
    clean = np.array([True, False, True, True, True, True])
    scores = cp.left_out_scores(lambda e, y, g: (lambda x: np.ones(len(x))), [letter("a.edf", 0, clean=clean)], flashes, {"a.edf": 0, "b.edf": 1})
    assert np.isnan(scores[0][1]) and np.isfinite(scores[0][clean]).all()


def test_refit_on_shared_channels_when_no_feature_is_selected():
    rng = np.random.default_rng(0)
    epochs, labels = rng.normal(0, 1e-6, (240, len(cp.SHARED), 205)), np.tile([1, 0, 0, 0, 0, 0], 40)
    epochs[labels == 1, :, 60:100] += 1e-6
    online = [cp.SHARED.index(c) for c in ONLINE_CHANNELS]
    epochs[:, online] = 0.0  # nothing to select on the eight channels
    score = cp.fitted("swlda8", epochs, labels, np.repeat(["a", "b"], 120), 256.0)
    found = score(epochs)
    assert np.isfinite(found).all() and found[labels == 1].mean() > found[labels == 0].mean()


def test_epochs_equal_those_of_the_main_decoders():
    from authorship.neural_posterior import ONLINE, resolve_epoching
    from authorship.swlda import calibration_flash_epochs
    from build_flash_evidence import plan_sessions
    from bigp3_als.features import _extract_file_epochs
    if not cp.CACHE_ROOT.exists():
        pytest.skip("recordings are not on this computer")
    _, train, _, _ = plan_sessions()[0][0]
    raw, _, _ = calibration_flash_epochs(train[0], resolve_epoching(ONLINE, cp.SHARED))
    letters = cp.letters_of(train[0], "swlda8")
    assert np.array_equal(np.concatenate([x.epochs for x in letters]), raw)
    filtered, labels, _, _ = _extract_file_epochs(train[0])
    letters = cp.letters_of(train[0], "logistic")
    assert np.allclose(np.concatenate([x.epochs[x.artifact_free] for x in letters]), filtered, atol=1e-15)
    lit = np.concatenate([x.member[x.artifact_free, x.target] for x in letters])
    assert np.array_equal(lit, labels)
    assert "".join(cp.SYMBOLS[x.target] for x in letters) == letters[0].word
