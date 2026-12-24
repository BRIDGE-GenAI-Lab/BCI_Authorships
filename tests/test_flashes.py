import numpy as np
import pytest

from authorship.flashes import (
    pack_membership,
    posterior_path,
    sequence_index_from_codes,
    sequence_index_from_membership,
    unpack_membership,
)
from authorship.neural_posterior import accumulate_evidence


def _random_membership(n_flashes, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.random((n_flashes, 36)) < 0.11).astype(float)


def test_pack_unpack_roundtrip():
    membership = (np.random.default_rng(1).random((50, 36)) < 0.5).astype(float)
    masks = pack_membership(membership)
    assert masks.dtype == np.int64
    assert masks.shape == (50,)
    np.testing.assert_array_equal(unpack_membership(masks), membership)


def test_pack_sets_bit_i_for_symbol_i():
    membership = np.zeros((3, 36))
    membership[0, 0] = 1
    membership[1, 35] = 1
    membership[2, [3, 4]] = 1
    np.testing.assert_array_equal(pack_membership(membership), [1, 2**35, 2**3 + 2**4])


def test_pack_rejects_values_other_than_zero_and_one():
    with pytest.raises(ValueError):
        pack_membership(np.full((2, 36), 2.0))
    with pytest.raises(ValueError):
        pack_membership(np.zeros((2, 35)))


def test_sequence_index_from_codes():
    rng = np.random.default_rng(2)
    codes = np.concatenate([rng.permutation(np.arange(1, 13)) for _ in range(3)])
    np.testing.assert_array_equal(sequence_index_from_codes(codes), [0] * 12 + [1] * 12 + [2] * 12)


def test_sequence_index_from_codes_keeps_a_partial_final_sequence():
    codes = np.array([3, 1, 2, 3, 2])
    np.testing.assert_array_equal(sequence_index_from_codes(codes), [0, 0, 0, 1, 1])


def _row_column_membership(codes):
    """Row-column flashes: codes 1..6 light a grid row, 7..12 a grid column."""
    grid = np.arange(36).reshape(6, 6)
    rows = np.zeros((len(codes), 36))
    for position, code in enumerate(codes):
        symbols = grid[code - 1, :] if code <= 6 else grid[:, code - 7]
        rows[position, symbols] = 1
    return rows


def test_sequence_index_from_membership_agrees_with_codes_for_row_column_flashes():
    rng = np.random.default_rng(3)
    codes = np.concatenate([rng.permutation(np.arange(1, 13)) for _ in range(4)])[:-5]
    membership = _row_column_membership(codes)
    np.testing.assert_array_equal(
        sequence_index_from_membership(membership), sequence_index_from_codes(codes)
    )


def test_sequence_index_from_membership_when_codes_never_repeat():
    """Checkerboard recordings carry a fresh stimulus code on every flash, so only the
    symbols lit by each flash identify a sequence: every symbol twice per sequence."""
    rng = np.random.default_rng(4)
    pass_one = _row_column_membership(rng.permutation(np.arange(1, 13)))  # 12 flashes, each symbol twice
    membership = np.vstack([pass_one, pass_one[::-1], pass_one[:7]])
    index = sequence_index_from_membership(membership)
    np.testing.assert_array_equal(index, [0] * 12 + [1] * 12 + [2] * 7)


def test_sequence_index_from_membership_rejects_bad_shape():
    with pytest.raises(ValueError):
        sequence_index_from_membership(np.zeros((5, 12)))


def test_posterior_path_last_row_equals_accumulate_evidence():
    rng = np.random.default_rng(5)
    membership = _random_membership(120, seed=5)
    scores = rng.normal(0, 1.5, 120)
    path = posterior_path(scores, membership, np.ones(120, dtype=bool))
    assert path.shape == (120, 36)
    assert np.allclose(path[-1], accumulate_evidence(membership, scores), atol=1e-12, rtol=0)
    assert np.allclose(path.sum(axis=1), 1.0)


def test_posterior_path_skips_unused_flashes():
    rng = np.random.default_rng(6)
    membership = _random_membership(40, seed=6)
    scores = rng.normal(0, 1.5, 40)
    use = rng.random(40) < 0.7
    use[0] = False
    use[[7, 8, 9]] = False
    scores[~use] = np.nan  # an unused flash may carry no usable score at all
    path = posterior_path(scores, membership, use)
    np.testing.assert_allclose(path[0], np.full(36, 1 / 36))
    for k in range(1, 40):
        if not use[k]:
            np.testing.assert_array_equal(path[k], path[k - 1])
    assert np.allclose(
        path[-1], accumulate_evidence(membership[use], scores[use]), atol=1e-12, rtol=0
    )


def test_posterior_path_is_uniform_before_the_first_used_flash():
    membership = _random_membership(6, seed=7)
    path = posterior_path(np.ones(6), membership, np.array([False, False, True, False, True, True]))
    np.testing.assert_allclose(path[:2], 1 / 36)
    assert not np.allclose(path[2], 1 / 36)


def test_posterior_path_rejects_non_finite_scores_on_used_flashes():
    membership = _random_membership(4, seed=8)
    with pytest.raises(ValueError):
        posterior_path(np.array([0.0, np.nan, 1.0, 2.0]), membership, np.ones(4, dtype=bool))


def test_posterior_path_rejects_misaligned_inputs():
    with pytest.raises(ValueError):
        posterior_path(np.zeros(5), np.zeros((4, 36)), np.ones(4, dtype=bool))
    with pytest.raises(ValueError):
        posterior_path(np.zeros(4), np.zeros((4, 36)), np.ones(5, dtype=bool))


# ---------------------------------------------------------------------------------------
# Helpers of scripts/build_flash_evidence.py
# ---------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def evidence_script():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    try:
        import build_flash_evidence
    except ImportError as error:  # companion package not on this host
        pytest.skip(f"companion package not available: {error}")
    return build_flash_evidence


def _records_and_stored(n_rows=4, n_flashes=30, seed=10):
    import pandas as pd

    rng = np.random.default_rng(seed)
    records, stored = [], []
    for trial in range(1, n_rows + 1):
        membership = _random_membership(n_flashes, seed=seed + trial)
        scores = rng.normal(0, 1, n_flashes)
        free = rng.random(n_flashes) < 0.9
        free[:2] = True
        posterior = posterior_path(scores, membership, free)[-1]
        records.append(
            {
                "study": "StudyX",
                "participant_id": "X_01",
                "session_id": "SE001",
                "relative_path": "bigP3BCI-data/StudyX/X_01/SE001/Test/CB/f.edf",
                "trial_number": trial,
                "flash_scores": scores.tolist(),
                "flash_masks": pack_membership(membership).tolist(),
                "artifact_free": free.tolist(),
                "sequence_index": ([0] * 18 + [1] * 12),
            }
        )
        stored.append(
            {
                "relative_path": "bigP3BCI-data/StudyX/X_01/SE001/Test/CB/f.edf",
                "trial_number": trial,
                "p_neural": posterior.tolist(),
            }
        )
    return pd.DataFrame(records), pd.DataFrame(stored)


def test_verification_passes_when_posteriors_and_keys_match(evidence_script):
    records, stored = _records_and_stored()
    check = evidence_script.verify_against_stored(records, stored)
    assert check["passed"] and check["n_compared"] == 4 and check["max_abs_difference"] <= 1e-12


def test_verification_fails_when_a_posterior_differs_beyond_tolerance(evidence_script):
    records, stored = _records_and_stored()
    shifted = np.asarray(stored.loc[2, "p_neural"])
    shifted[0] += 1e-9
    stored.at[2, "p_neural"] = shifted.tolist()
    check = evidence_script.verify_against_stored(records, stored)
    assert not check["passed"] and check["n_over_tolerance"] == 1
    assert check["worst_row"][1] == 3
    assert check["n_over_tolerance_by_session"] == {"StudyX:X_01:SE001": 1}


def test_verification_fails_on_missing_or_extra_keys(evidence_script):
    records, stored = _records_and_stored()
    missing = evidence_script.verify_against_stored(records.iloc[:-1], stored)
    assert not missing["passed"] and missing["n_missing_keys"] == 1
    extra = evidence_script.verify_against_stored(records, stored.iloc[:-1])
    assert not extra["passed"] and extra["n_extra_keys"] == 1


def test_complete_sequence_sizes_leave_out_each_final_sequence(evidence_script):
    records, _ = _records_and_stored()
    assert evidence_script.complete_sequence_sizes(records) == {"18": 4}


def test_sessions_argument_parses_study_participant_session(evidence_script):
    assert evidence_script.parse_sessions(None) is None
    assert evidence_script.parse_sessions(["StudyB:B_01:SE001"]) == {("StudyB", "B_01", "SE001")}
    with pytest.raises(SystemExit):
        evidence_script.parse_sessions(["StudyB:B_01"])


def test_script_pins_single_threaded_linear_algebra(evidence_script):
    import os

    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        assert os.environ[name] == "1"


def test_verification_fails_when_a_stored_posterior_is_not_a_number(evidence_script):
    records, stored = _records_and_stored()
    stored.at[1, "p_neural"] = [float("nan")] * 36
    check = evidence_script.verify_against_stored(records, stored)
    assert check["passed"] is False
    assert check["n_over_tolerance"] == 1
    assert check["n_non_finite_difference"] == 1
    assert np.isnan(check["max_abs_difference"])
    assert check["worst_row"][1] == 2
    assert check["n_over_tolerance_by_session"] == {"StudyX:X_01:SE001": 1}


def test_verification_names_the_not_a_number_row_as_worst_in_any_row_order(evidence_script):
    records, stored = _records_and_stored()
    shifted = np.asarray(stored.loc[3, "p_neural"])
    shifted[0] += 1e-6  # a large finite difference on the last row
    stored.at[3, "p_neural"] = shifted.tolist()
    stored.at[0, "p_neural"] = [float("nan")] * 36
    for order in (list(range(4)), list(range(3, -1, -1))):
        check = evidence_script.verify_against_stored(records.iloc[order], stored)
        assert not check["passed"] and check["n_over_tolerance"] == 2
        assert np.isnan(check["max_abs_difference"]) and check["worst_row"][1] == 1


@pytest.mark.parametrize("length", [1, 35, 37])
def test_verification_fails_when_a_stored_posterior_has_the_wrong_length(evidence_script, length):
    records, stored = _records_and_stored()
    stored.at[2, "p_neural"] = [1.0 / 36] * length  # length 1 would broadcast against 36 values
    check = evidence_script.verify_against_stored(records, stored)
    assert check["passed"] is False
    assert check["n_shape_mismatch"] == 1 and check["n_over_tolerance"] == 1
    assert check["worst_row"][1] == 3


def test_a_failing_run_removes_an_earlier_verified_table(evidence_script, tmp_path):
    import pandas as pd

    frame = pd.DataFrame({"x": [1]})
    verified = evidence_script.write_records(frame, tmp_path, "flash_logistic", True)
    assert verified == tmp_path / "flash_logistic.parquet" and verified.exists()
    unverified = evidence_script.write_records(frame, tmp_path, "flash_logistic", False)
    assert unverified == tmp_path / "flash_logistic.unverified.parquet" and unverified.exists()
    assert not verified.exists()


def test_a_passing_run_removes_a_stale_unverified_table(evidence_script, tmp_path):
    import pandas as pd

    frame = pd.DataFrame({"x": [1]})
    evidence_script.write_records(frame, tmp_path, "flash_eegnet", False)
    verified = evidence_script.write_records(frame, tmp_path, "flash_eegnet", True)
    assert verified.exists()
    assert not (tmp_path / "flash_eegnet.unverified.parquet").exists()
    assert sorted(path.name for path in tmp_path.iterdir()) == ["flash_eegnet.parquet"]


def test_write_records_leaves_other_names_alone(evidence_script, tmp_path):
    import pandas as pd

    frame = pd.DataFrame({"x": [1]})
    other = evidence_script.write_records(frame, tmp_path, "flash_logistic_subset", True)
    evidence_script.write_records(frame, tmp_path, "flash_logistic", False)
    assert other.exists()
