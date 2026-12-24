"""Participant-held-out temperatures: each participant is calibrated on participants outside its own fold,
and an outer-test participant is calibrated on training participants only (authorship/strict_calibration.py)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GroupKFold

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))

from authorship.calibration import calibrated_fusion_frame, fit_temperature  # noqa: E402
from authorship.strict_calibration import (  # noqa: E402
    fold_of,
    nested_temperatures,
    out_of_fold_temperatures,
)

CLUSTER = "study_participant_id"
PRIMARY_PRIOR = "Qwen/Qwen2.5-32B"
INTERMEDIATE = PROJECT / "output" / "intermediate"
REAL_DATA = pytest.mark.skipif(
    not all((INTERMEDIATE / name).exists() for name in ("priors.parquet", "selections_swlda8.parquet")),
    reason="the intermediate tables are not distributed with the repository",
)
KINDS = {"neural": ("p_neural", "t_neural_used"), "prior": ("p_lm", "t_lm_used")}


def _toy(n_participants=14, seed=0):
    """A cohort with unequal selections per participant, so the folds are not trivially balanced."""
    rng = np.random.default_rng(seed)
    rows = []
    for participant in range(n_participants):
        for _ in range(int(rng.integers(3, 9))):
            target = int(rng.integers(36))
            neural = rng.dirichlet(np.ones(36) * 0.3)
            neural[target] += 0.5
            lm = rng.dirichlet(np.ones(36) * 0.2)
            lm[target] += 0.3
            rows.append({
                CLUSTER: f"S:P_{participant:02d}", "target_index": target,
                "p_neural": neural / neural.sum(), "p_lm": lm / lm.sum(),
            })
    return pd.DataFrame(rows)


def _real_frame():
    from run_stats import primary_prior_frame

    selections = pd.read_parquet(INTERMEDIATE / "selections_swlda8.parquet")
    priors = pd.read_parquet(INTERMEDIATE / "priors.parquet")
    return primary_prior_frame(selections, priors, PRIMARY_PRIOR)


def _perturb_targets(frame, participant):
    """Move every target of one participant to a different symbol, leaving the distributions as they are."""
    changed = frame.copy()
    mask = changed[CLUSTER] == participant
    changed.loc[mask, "target_index"] = (changed.loc[mask, "target_index"] + 7) % 36
    return changed


def _reference_folds(participants):
    groups = np.asarray(participants)
    folds = {}
    for number, (_, held_out) in enumerate(GroupKFold(n_splits=5).split(np.zeros((len(groups), 1)), groups=groups)):
        for participant in np.unique(groups[held_out]):
            folds[str(participant)] = number
    return folds


# ---- fold assignment ------------------------------------------------------------------------------------

def test_fold_of_is_the_unshuffled_group_five_fold_split_of_the_rows():
    frame = _toy()
    folds = fold_of(frame[CLUSTER])
    assert folds == _reference_folds(frame[CLUSTER])
    assert set(folds) == set(frame[CLUSTER])
    assert sorted(set(folds.values())) == [0, 1, 2, 3, 4]


def test_fold_of_accepts_a_plain_list_and_returns_ints():
    frame = _toy()
    folds = fold_of(list(frame[CLUSTER]))
    assert all(type(value) is int for value in folds.values())
    assert all(type(key) is str for key in folds)


@REAL_DATA
def test_fold_of_matches_calibrated_fusion_frame():
    frame = _real_frame()
    calibrated = calibrated_fusion_frame(frame, CLUSTER)
    folds = fold_of(frame[CLUSTER])
    assert folds == _reference_folds(frame[CLUSTER])
    row_fold = frame[CLUSTER].map(folds)
    fold_temperatures = calibrated.attrs["fold_temperatures"]
    assert len(fold_temperatures) == 5
    for number, entry in enumerate(fold_temperatures):
        in_fold = (row_fold == number).to_numpy()
        assert int(in_fold.sum()) == entry["n_held_out"]
        assert np.all(calibrated.loc[in_fold, "t_lm_used"].to_numpy() == entry["t_lm"])
        assert np.all(calibrated.loc[in_fold, "t_neural_used"].to_numpy() == entry["t_neural"])


# ---- out-of-fold temperatures ---------------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["neural", "prior"])
def test_out_of_fold_temperature_is_fitted_on_the_other_four_folds(kind):
    frame = _toy()
    column, _ = KINDS[kind]
    folds = fold_of(frame[CLUSTER])
    row_fold = frame[CLUSTER].map(folds).to_numpy()
    matrix = np.stack(frame[column].to_numpy())
    targets = frame["target_index"].to_numpy(dtype=int)
    expected = {
        participant: fit_temperature(matrix[row_fold != folds[participant]], targets[row_fold != folds[participant]])
        for participant in folds
    }
    assert out_of_fold_temperatures(frame, kind) == expected


@REAL_DATA
def test_out_of_fold_prior_temperature_reproduces_t_lm_used():
    frame = _real_frame()
    calibrated = calibrated_fusion_frame(frame, CLUSTER)
    stored = calibrated.groupby(CLUSTER)["t_lm_used"].agg(["min", "max"])
    assert (stored["min"] == stored["max"]).all()
    temperatures = out_of_fold_temperatures(frame, "prior")
    assert set(temperatures) == set(stored.index)
    for participant, value in temperatures.items():
        assert abs(value - stored.loc[participant, "min"]) <= 1e-12


@REAL_DATA
def test_out_of_fold_neural_temperature_reproduces_t_neural_used():
    frame = _real_frame()
    calibrated = calibrated_fusion_frame(frame, CLUSTER)
    stored = calibrated.groupby(CLUSTER)["t_neural_used"].agg(["min", "max"])
    assert (stored["min"] == stored["max"]).all()
    temperatures = out_of_fold_temperatures(frame, "neural")
    for participant, value in temperatures.items():
        assert abs(value - stored.loc[participant, "min"]) <= 1e-12


@pytest.mark.parametrize("kind", ["neural", "prior"])
def test_out_of_fold_value_ignores_own_fold(kind):
    frame = _toy()
    folds = fold_of(frame[CLUSTER])
    participant = sorted(folds)[0]
    before = out_of_fold_temperatures(frame, kind)
    after = out_of_fold_temperatures(_perturb_targets(frame, participant), kind)
    same_fold = [name for name in folds if folds[name] == folds[participant]]
    assert len(same_fold) >= 2
    for name in same_fold:
        assert after[name] == before[name]
    other_folds = [name for name in folds if folds[name] != folds[participant]]
    assert any(after[name] != before[name] for name in other_folds), "the perturbation did not reach any fit"


@pytest.mark.parametrize("kind", ["neural", "prior"])
def test_every_participant_has_a_temperature_toy(kind):
    frame = _toy()
    temperatures = out_of_fold_temperatures(frame, kind)
    assert set(temperatures) == set(frame[CLUSTER])
    assert all(np.isfinite(value) and 0.05 <= value <= 20.0 for value in temperatures.values())


@REAL_DATA
@pytest.mark.parametrize("kind", ["neural", "prior"])
def test_every_participant_has_a_temperature(kind):
    frame = _real_frame()
    temperatures = out_of_fold_temperatures(frame, kind)
    assert len(temperatures) == 47
    assert set(temperatures) == set(frame[CLUSTER])
    assert all(np.isfinite(value) for value in temperatures.values())


def test_unknown_kind_is_refused():
    with pytest.raises(ValueError, match="kind"):
        out_of_fold_temperatures(_toy(), "joint")
    with pytest.raises(ValueError, match="kind"):
        nested_temperatures(_toy(), "joint", sorted(set(_toy()[CLUSTER]))[:8])


def test_a_non_finite_distribution_is_refused_not_filled():
    frame = _toy()
    broken = frame.copy()
    vector = np.array(broken.at[0, "p_lm"], dtype=float)
    vector[3] = np.nan
    broken.at[0, "p_lm"] = vector
    with pytest.raises(ValueError, match="non-finite"):
        out_of_fold_temperatures(broken, "prior")


# ---- nested temperatures --------------------------------------------------------------------------------

def _split_participants(frame, n_train=10):
    participants = sorted(set(frame[CLUSTER]))
    return participants[:n_train], participants[n_train:]


@pytest.mark.parametrize("kind", ["neural", "prior"])
def test_nested_temperatures_follow_the_inner_folds_and_the_full_training_fit(kind):
    frame = _toy()
    column, _ = KINDS[kind]
    train, test = _split_participants(frame)
    training = frame[frame[CLUSTER].isin(train)]
    inner = fold_of(training[CLUSTER])
    inner_fold = training[CLUSTER].map(inner).to_numpy()
    matrix = np.stack(training[column].to_numpy())
    targets = training["target_index"].to_numpy(dtype=int)
    expected = {
        participant: fit_temperature(matrix[inner_fold != inner[participant]], targets[inner_fold != inner[participant]])
        for participant in inner
    }
    full = fit_temperature(matrix, targets)
    expected.update({participant: full for participant in test})
    assert nested_temperatures(frame, kind, train) == expected


@pytest.mark.parametrize("kind", ["neural", "prior"])
def test_nested_temperatures_never_see_test_participants(kind):
    frame = _toy()
    train, test = _split_participants(frame)
    before = nested_temperatures(frame, kind, train)
    assert set(before) == set(frame[CLUSTER])
    for participant in test:
        after = nested_temperatures(_perturb_targets(frame, participant), kind, train)
        assert after == before
    rng = np.random.default_rng(5)
    scrambled = frame.copy()
    for column in ("p_neural", "p_lm"):
        scrambled[column] = [
            rng.dirichlet(np.ones(36)) if participant in test else vector
            for participant, vector in zip(scrambled[CLUSTER], scrambled[column])
        ]
    scrambled["target_index"] = [
        int(rng.integers(36)) if participant in test else target
        for participant, target in zip(scrambled[CLUSTER], scrambled["target_index"])
    ]
    assert nested_temperatures(scrambled, kind, train) == before


def test_nested_temperatures_use_training_participants_only_and_are_sensitive_to_them():
    frame = _toy()
    train, _ = _split_participants(frame)
    before = nested_temperatures(frame, "prior", train)
    after = nested_temperatures(_perturb_targets(frame, train[0]), "prior", train)
    assert after != before


def test_a_training_participant_is_never_fitted_on_its_own_inner_fold():
    frame = _toy()
    train, _ = _split_participants(frame)
    inner = fold_of(frame[frame[CLUSTER].isin(train)][CLUSTER])
    own = train[0]
    before = nested_temperatures(frame, "neural", train)
    after = nested_temperatures(_perturb_targets(frame, own), "neural", train)
    for participant in train:
        if inner[participant] == inner[own]:
            assert after[participant] == before[participant]


def test_nested_temperatures_with_every_participant_in_training_equal_out_of_fold():
    frame = _toy()
    everyone = sorted(set(frame[CLUSTER]))
    assert nested_temperatures(frame, "prior", everyone) == out_of_fold_temperatures(frame, "prior")


def test_nested_temperatures_refuse_unknown_or_too_few_training_participants():
    frame = _toy()
    with pytest.raises(ValueError, match="not in the frame"):
        nested_temperatures(frame, "prior", ["S:P_00", "S:P_01", "S:P_02", "S:P_03", "S:P_04", "S:nobody"])
    with pytest.raises(ValueError, match="at least 5"):
        nested_temperatures(frame, "prior", sorted(set(frame[CLUSTER]))[:4])


@REAL_DATA
@pytest.mark.parametrize("kind", ["neural", "prior"])
def test_nested_temperatures_on_real_data_cover_all_47_participants(kind):
    frame = _real_frame()
    folds = fold_of(frame[CLUSTER])
    train = sorted(name for name in folds if folds[name] != 0)
    temperatures = nested_temperatures(frame, kind, train)
    assert len(temperatures) == 47
    assert all(np.isfinite(value) for value in temperatures.values())
    test_values = {temperatures[name] for name in folds if folds[name] == 0}
    assert len(test_values) == 1, "every outer-test participant takes the value fitted on all training participants"
