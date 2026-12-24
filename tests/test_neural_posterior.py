import numpy as np
import pandas as pd
import pytest

from authorship import neural_posterior
from authorship.flashes import posterior_path, sequence_index_from_codes, unpack_membership
from authorship.neural_posterior import (
    accumulate_evidence,
    build_selection_flash_records,
    build_selection_posteriors,
    phase2_window,
)
from authorship.paths import companion_root


def make_membership(n_flashes=120, n_active=4, target_index=7, seed=0):
    """Checkerboard-like membership where each flash illuminates n_active symbols."""
    rng = np.random.default_rng(seed)
    membership = np.zeros((n_flashes, 36), dtype=float)
    for flash in range(n_flashes):
        others = rng.choice([i for i in range(36) if i != target_index], n_active - 1, replace=False)
        membership[flash, others] = 1.0
        if flash % 9 == 0:
            membership[flash, target_index] = 1.0
    return membership


def test_posterior_is_a_distribution_over_the_alphabet():
    membership = make_membership()
    scores = np.zeros(len(membership))
    posterior = accumulate_evidence(membership, scores)
    assert posterior.shape == (36,)
    assert abs(posterior.sum() - 1.0) < 1e-9
    assert (posterior >= 0).all()


def test_posterior_concentrates_on_the_consistently_scored_symbol():
    target_index = 7
    membership = make_membership(target_index=target_index)
    scores = np.where(membership[:, target_index] == 1, 2.0, -0.5)
    posterior = accumulate_evidence(membership, scores)
    assert int(posterior.argmax()) == target_index
    assert posterior[target_index] > 0.5


def test_uniform_scores_give_a_near_uniform_posterior_under_balanced_membership():
    membership = np.zeros((36, 36))
    for index in range(36):
        membership[index, index] = 1.0
    posterior = accumulate_evidence(membership, np.zeros(36))
    assert np.allclose(posterior, 1 / 36)


def test_accumulate_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        accumulate_evidence(np.zeros((10, 36)), np.zeros(9))


def test_phase2_window_returns_the_contiguous_block_before_feedback():
    phase = np.array([1, 1, 2, 2, 2, 3, 3, 1, 2, 2, 3])
    assert phase2_window(phase, phase3_start=5) == (2, 5)
    assert phase2_window(phase, phase3_start=10) == (8, 10)


def test_phase2_window_returns_none_when_feedback_is_not_preceded_by_stimulation():
    phase = np.array([1, 1, 3, 3])
    assert phase2_window(phase, phase3_start=2) is None


# ---------------------------------------------------------------------------------------
# Flash-level records, checked on the smallest real session (B_01 / SE001: six calibration
# files, three checkerboard Test files). Skipped when the raw EEG archive is not present.
# ---------------------------------------------------------------------------------------

SESSION_ROOT = companion_root() / "data" / "source_cache" / "bigP3BCI-data" / "StudyB" / "B_01" / "SE001"
TRAIN_PATHS = sorted(SESSION_ROOT.glob("Train/CB/*.edf")) if SESSION_ROOT.exists() else []
TEST_PATHS = sorted(SESSION_ROOT.glob("Test/CB/*.edf")) if SESSION_ROOT.exists() else []
needs_session = pytest.mark.skipif(
    not (TRAIN_PATHS and TEST_PATHS), reason="B_01/SE001 raw EEG not available locally"
)


def _relative(path):
    return path.relative_to(companion_root() / "data" / "source_cache").as_posix()


@pytest.fixture(scope="module")
def logistic_decoder():
    from authorship.decoder import fit_session_decoder

    return fit_session_decoder(TRAIN_PATHS)


@pytest.fixture(scope="module")
def first_test_file():
    return TEST_PATHS[0], _relative(TEST_PATHS[0])


class _SampleStub:
    """Decoder stand-in that returns one raw sample of the first channel of every epoch."""

    def __init__(self, sample):
        self.sample = sample
        self.shapes = []

    def score_epochs(self, epochs):
        self.shapes.append(epochs.shape)
        return epochs[:, 0, self.sample].astype(float)


def _archive_flash_onsets(path):
    import mne

    raw = mne.io.read_raw_edf(path, preload=False, verbose="ERROR")
    return raw, np.rint(raw.get_data(picks=["StimulusBegin"])[0]).astype(int)


@needs_session
def test_flash_records_reproduce_posteriors(logistic_decoder):
    for path in TEST_PATHS:
        relative = _relative(path)
        posteriors = build_selection_posteriors(path, relative, logistic_decoder)
        records = build_selection_flash_records(path, relative, logistic_decoder)
        assert len(posteriors) > 0
        assert list(records["trial_number"]) == list(posteriors["trial_number"])
        for (_, record), (_, posterior) in zip(records.iterrows(), posteriors.iterrows()):
            path_rows = posterior_path(
                np.asarray(record["flash_scores"]),
                unpack_membership(np.asarray(record["flash_masks"])),
                np.asarray(record["artifact_free"], dtype=bool),
            )
            assert np.max(np.abs(path_rows[-1] - np.asarray(posterior["p_neural"]))) <= 1e-12
            assert int(np.sum(record["artifact_free"])) == posterior["n_flashes"]


@needs_session
def test_flash_records_keep_the_posterior_metadata_columns(logistic_decoder, first_test_file):
    path, relative = first_test_file
    posteriors = build_selection_posteriors(path, relative, logistic_decoder)
    records = build_selection_flash_records(path, relative, logistic_decoder)
    shared = [column for column in posteriors.columns if column != "p_neural"]
    pd.testing.assert_frame_equal(records[shared], posteriors[shared])
    assert list(records.columns) == shared + [
        "flash_scores",
        "flash_masks",
        "flash_onset_s",
        "stimulus_code",
        "sequence_index",
        "artifact_free",
    ]


@needs_session
def test_flash_records_describe_every_flash_of_a_selection(logistic_decoder, first_test_file):
    path, relative = first_test_file
    records = build_selection_flash_records(path, relative, logistic_decoder)
    for _, record in records.iterrows():
        n = len(record["flash_scores"])
        assert n == 180  # B_01 checkerboard selections: 10 sequences of 18 flashes
        for column in ("flash_masks", "flash_onset_s", "stimulus_code", "sequence_index", "artifact_free"):
            assert len(record[column]) == n
        assert np.isfinite(record["flash_scores"]).all()
        assert record["flash_onset_s"][0] == 0.0
        assert (np.diff(record["flash_onset_s"]) > 0).all()
        membership = unpack_membership(np.asarray(record["flash_masks"]))
        assert set(membership.sum(axis=1)) <= {3.0, 4.0, 5.0}
        # every symbol is lit twice per sequence of 18 flashes
        sequence = np.asarray(record["sequence_index"])
        np.testing.assert_array_equal(np.bincount(sequence), [18] * 10)
        for index in range(10):
            np.testing.assert_array_equal(membership[sequence == index].sum(axis=0), 2.0)
        # checkerboard stimulus codes are unique within the selection
        assert len(set(record["stimulus_code"])) == n
        assert record["n_flashes"] + record["n_flashes_dropped"] == n


@needs_session
def test_stimulus_code_is_read_at_the_flash_onset(logistic_decoder, first_test_file):
    import mne

    path, relative = first_test_file
    records = build_selection_flash_records(path, relative, logistic_decoder)
    raw = mne.io.read_raw_edf(path, preload=False, verbose="ERROR")
    codes = np.rint(raw.get_data(picks=["StimulusCode"])[0]).astype(int)
    begin = np.rint(raw.get_data(picks=["StimulusBegin"])[0]).astype(int)
    onsets = np.flatnonzero((begin == 1) & np.r_[True, begin[:-1] != 1])
    first = records.iloc[0]
    expected = codes[onsets[np.isin(codes[onsets], first["stimulus_code"])]]
    assert sorted(first["stimulus_code"]) == sorted(expected.tolist())


@needs_session
def test_analysis_records_score_flagged_flashes_and_exclude_them_from_the_posterior(
    logistic_decoder, first_test_file, monkeypatch
):
    path, relative = first_test_file
    monkeypatch.setattr(neural_posterior, "ARTIFACT_THRESHOLD_UV", 45.0)
    posteriors = build_selection_posteriors(path, relative, logistic_decoder)
    records = build_selection_flash_records(path, relative, logistic_decoder)
    flagged = sum(int(np.sum(~np.asarray(flags))) for flags in records["artifact_free"])
    assert flagged > 0, "the lowered rejection level should flag some flashes"
    assert flagged == int(posteriors["n_flashes_dropped"].sum())
    assert list(records["trial_number"]) == list(posteriors["trial_number"])
    for (_, record), (_, posterior) in zip(records.iterrows(), posteriors.iterrows()):
        assert np.isfinite(record["flash_scores"]).all()  # flagged flashes carry a score too
        path_rows = posterior_path(
            np.asarray(record["flash_scores"]),
            unpack_membership(np.asarray(record["flash_masks"])),
            np.asarray(record["artifact_free"], dtype=bool),
        )
        assert np.max(np.abs(path_rows[-1] - np.asarray(posterior["p_neural"]))) <= 1e-12


@needs_session
def test_online_records_use_raw_unbaselined_samples_from_onset(first_test_file):
    path, relative = first_test_file
    channels = ("EEG_Cz", "EEG_Pz", "EEG_Fz")
    raw, begin = _archive_flash_onsets(path)
    onsets = np.flatnonzero((begin == 1) & np.r_[True, begin[:-1] != 1])
    cz = raw.get_data(picks=["EEG_Cz"])[0]
    post_samples = round(0.8 * raw.info["sfreq"])

    seen = {}
    for sample, offset in ((0, 0), (-1, post_samples - 1)):
        stub = _SampleStub(sample)
        records = build_selection_flash_records(
            path, relative, stub, preprocessing="online", channels=channels
        )
        # the decoder sees raw epochs of the requested channels, 0 to 0.8 s after the onset
        assert len(stub.shapes) == len(records) > 0
        assert all(shape[1:] == (3, post_samples) for shape in stub.shapes)
        scores = np.concatenate([np.asarray(record["flash_scores"]) for _, record in records.iterrows()])
        assert len(scores) == int(records["n_flashes"].sum())
        assert (records["n_flashes_dropped"] == 0).all()
        assert all(all(flags) for flags in records["artifact_free"])
        # first channel of the request, no baseline, no band-pass: the archive's own samples
        assert set(np.round(scores, 15)) <= set(np.round(cz[onsets + offset], 15))
        seen[sample] = scores
    assert not np.allclose(seen[0], seen[-1])


class _ZeroStub:
    def score_epochs(self, epochs):
        return np.zeros(len(epochs))


ROW_COLUMN_FILE = (
    companion_root()
    / "data/source_cache/bigP3BCI-data/StudyL/L_01/SE001/Test/RC/L_01_SE001_RC_Test06.edf"
)


@pytest.mark.skipif(not ROW_COLUMN_FILE.exists(), reason="L_01/SE001 row-column EEG not available")
def test_row_column_sequences_agree_between_stimulus_codes_and_symbols_lit():
    records = build_selection_flash_records(
        ROW_COLUMN_FILE, _relative(ROW_COLUMN_FILE), _ZeroStub(), preprocessing="analysis"
    )
    assert len(records) > 0
    for _, record in records.iterrows():
        from_codes = sequence_index_from_codes(np.asarray(record["stimulus_code"]))
        np.testing.assert_array_equal(record["sequence_index"], from_codes)
        np.testing.assert_array_equal(np.bincount(from_codes), [12] * (from_codes.max() + 1))


def test_online_records_default_to_the_shared_channel_set(tmp_path):
    from authorship.neural_posterior import resolve_epoching

    spec = resolve_epoching("online", None)
    assert spec.band_pass is False and spec.baseline is False and spec.artifact_rule is False
    assert spec.start_seconds == 0.0 and spec.end_seconds == 0.8
    assert len(spec.channels) == 16


def test_epoching_rejects_bad_requests():
    from authorship.neural_posterior import resolve_epoching

    with pytest.raises(ValueError):
        resolve_epoching("offline", None)
    with pytest.raises(ValueError):
        resolve_epoching("analysis", ("EEG_Cz",))
    with pytest.raises(ValueError):
        resolve_epoching("online", ())


def test_flash_records_fail_before_reading_for_bad_arguments(tmp_path):
    with pytest.raises(ValueError):
        build_selection_flash_records(tmp_path / "missing.edf", "x", object(), preprocessing="offline")


@needs_session
def test_selection_posterior_frame_is_unchanged_by_the_generator_refactor(
    logistic_decoder, first_test_file
):
    """The frame returned for a fixed decoder has the documented columns and a normalised
    36-way posterior per selection."""
    path, relative = first_test_file
    frame = build_selection_posteriors(path, relative, logistic_decoder)
    assert list(frame.columns) == [
        "study",
        "participant_id",
        "study_participant_id",
        "session_id",
        "condition",
        "relative_path",
        "trial_number",
        "target_code",
        "target_symbol",
        "archive_selected_symbol",
        "archive_correct",
        "n_flashes",
        "n_flashes_dropped",
        "p_neural",
    ]
    assert np.allclose([np.sum(row) for row in frame["p_neural"]], 1.0)
