"""The pooled decoder: the per-flash mean of three decoders' scores is their geometric-mean posterior."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from authorship.flashes import pack_membership, posterior_path
from authorship.neural_posterior import accumulate_evidence
from build_pool_decoder import pool_flash_scores

N_SELECTIONS = 3
FLASHES_PER_SELECTION = 24


def _membership(n_flashes, seed):
    return (np.random.default_rng(seed).random((n_flashes, 36)) < 0.15).astype(float)


def _frame(scores_by_selection, seed=0):
    """Flash records of several selections that share flashes, flags and metadata."""
    rows = []
    for number, scores in enumerate(scores_by_selection, start=1):
        membership = _membership(len(scores), seed=100 * seed + number)
        flags = np.ones(len(scores), dtype=bool)
        flags[[2, 7]] = False  # flashes the artefact rule leaves out
        rows.append(
            {
                "relative_path": f"bigP3BCI-data/StudyB/B_01/SE001/Test/CB/file{number}.edf",
                "trial_number": number,
                "n_flashes": len(scores),
                "n_flashes_dropped": int((~flags).sum()),
                "flash_scores": list(scores),
                "flash_masks": pack_membership(membership).tolist(),
                "flash_onset_s": (np.arange(len(scores)) * 0.125).tolist(),
                "stimulus_code": list(range(1, len(scores) + 1)),
                "sequence_index": [position // 12 for position in range(len(scores))],
                "artifact_free": flags.tolist(),
            }
        )
    return pd.DataFrame(rows)


def _three_decoders(seed=7):
    rng = np.random.default_rng(seed)
    return [
        _frame([rng.normal(0.0, scale, FLASHES_PER_SELECTION) for _ in range(N_SELECTIONS)], seed=1)
        for scale in (0.6, 1.2, 2.0)
    ]


def _final_posterior(row):
    from authorship.flashes import unpack_membership

    return posterior_path(
        np.asarray(row.flash_scores, dtype=float),
        unpack_membership(np.asarray(row.flash_masks, dtype=np.int64)),
        np.asarray(row.artifact_free, dtype=bool),
    )[-1]


def test_pool_equals_geometric_mean():
    frames = _three_decoders()
    pooled = pool_flash_scores(frames)
    assert len(pooled) == N_SELECTIONS
    for position in range(N_SELECTIONS):
        posteriors = np.stack([_final_posterior(next(frame.iloc[[position]].itertuples())) for frame in frames])
        geometric = np.exp(np.log(posteriors).mean(axis=0))
        geometric /= geometric.sum()
        pooled_posterior = _final_posterior(next(pooled.iloc[[position]].itertuples()))
        np.testing.assert_allclose(pooled_posterior, geometric, rtol=0, atol=1e-12)


def test_pool_score_is_the_per_flash_mean_and_keeps_the_flash_columns():
    frames = _three_decoders()
    pooled = pool_flash_scores(frames)
    for position in range(N_SELECTIONS):
        expected = np.mean([np.asarray(frame["flash_scores"].iloc[position]) for frame in frames], axis=0)
        np.testing.assert_allclose(pooled["flash_scores"].iloc[position], expected, rtol=0, atol=1e-15)
    assert list(pooled.columns) == list(frames[0].columns)
    for column in ("relative_path", "trial_number", "flash_masks", "flash_onset_s", "stimulus_code",
                   "sequence_index", "artifact_free", "n_flashes", "n_flashes_dropped"):
        assert pooled[column].tolist() == frames[0][column].tolist()


def test_pool_posterior_matches_accumulate_evidence_on_every_flash():
    # the same membership matrix and three random score vectors, all flashes used
    membership = _membership(40, seed=3)
    rng = np.random.default_rng(11)
    scores = [rng.normal(0, 1.5, 40) for _ in range(3)]
    posteriors = np.stack([accumulate_evidence(membership, vector) for vector in scores])
    geometric = np.exp(np.log(posteriors).mean(axis=0))
    geometric /= geometric.sum()
    np.testing.assert_allclose(accumulate_evidence(membership, np.mean(scores, axis=0)), geometric, atol=1e-12)


def test_pool_does_not_change_its_inputs():
    frames = _three_decoders()
    before = [frame.copy(deep=True) for frame in frames]
    pool_flash_scores(frames)
    for frame, original in zip(frames, before):
        pd.testing.assert_frame_equal(frame, original)


def test_pool_rejects_misaligned_flashes():
    frames = _three_decoders()
    shifted = frames[2].copy()
    shifted.at[1, "flash_masks"] = [mask + 1 for mask in shifted.at[1, "flash_masks"]]
    with pytest.raises(ValueError, match="flash_masks"):
        pool_flash_scores([frames[0], frames[1], shifted])

    flags = frames[1].copy()
    flags.at[0, "artifact_free"] = [True] * FLASHES_PER_SELECTION
    with pytest.raises(ValueError, match="artifact_free"):
        pool_flash_scores([frames[0], flags, frames[2]])

    shorter = frames[1].copy()
    shorter.at[2, "flash_scores"] = shorter.at[2, "flash_scores"][:-1]
    with pytest.raises(ValueError):
        pool_flash_scores([frames[0], shorter, frames[2]])


def test_pool_rejects_other_selections_and_empty_input():
    frames = _three_decoders()
    with pytest.raises(ValueError, match="selection"):
        pool_flash_scores([frames[0], frames[1], frames[2].iloc[:2]])
    reordered = frames[2].iloc[::-1].reset_index(drop=True)
    with pytest.raises(ValueError, match="selection"):
        pool_flash_scores([frames[0], frames[1], reordered])
    with pytest.raises(ValueError):
        pool_flash_scores([])
    with pytest.raises(ValueError):
        pool_flash_scores([frames[0]])
