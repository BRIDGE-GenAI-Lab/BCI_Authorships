"""Tests for scripts/dynamic_stopping.py: stopping rules replayed on recorded flash sequences."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))
import dynamic_stopping as ds  # noqa: E402
from authorship.flashes import posterior_path  # noqa: E402
from authorship.measures import fuse_rows  # noqa: E402
from authorship.sequential import (  # noqa: E402
    bci_utility_bits_per_min,
    replay_selection,
    wolpaw_itr_bits_per_min,
)
from run_stats import CLUSTER  # noqa: E402

N = 36


def _row(top: float, symbol: int = 0) -> np.ndarray:
    row = np.full(N, (1.0 - top) / (N - 1))
    row[symbol] = top
    return row


def _prior_on(symbol: int, mass: float) -> np.ndarray:
    prior = np.full(N, (1.0 - mass) / (N - 1))
    prior[symbol] = mass
    return prior


def _random_path(rng: np.random.Generator, n_flashes: int, target: int, signal: float = 0.8) -> np.ndarray:
    membership = (rng.random((n_flashes, N)) < 0.2).astype(float)
    scores = rng.normal(0.0, 1.0, n_flashes) + signal * membership[:, target]
    return posterior_path(scores, membership, np.ones(n_flashes, dtype=bool))


def _random_prior(rng: np.random.Generator, concentration: float) -> np.ndarray:
    return rng.dirichlet(np.full(N, concentration))


def _grid(*cells) -> pd.DataFrame:
    """A small rules grid: each cell is (rule, tau[, tau_n, kappa, tau_c or delta]).

    The tau_c and delta columns appear only when a P5 or P6 cell asks for them, so a grid of the earlier
    rules keeps the earlier five columns.
    """
    rows = []
    for cell in cells:
        rule, tau = cell[0], cell[1]
        extra = cell[2] if len(cell) > 2 else np.nan
        row = {"rule": rule, "tau": tau, "tau_n": extra if rule in ("P2", "P2v") else np.nan,
               "kappa": extra if rule in ("P4", "P4v") else np.nan}
        if rule in ("P5", "P5v"):
            row["tau_c"] = extra
        if rule in ("P6", "P6v"):
            row["delta"] = extra
        rows.append(row)
    frame = pd.DataFrame(rows)
    frame.insert(0, "cell", np.arange(len(frame)))
    return frame


def _thresholds(row) -> dict:
    """The extra thresholds of a grid row as replay_selection keywords (None where the row has none)."""
    return {name: (None if np.isnan(getattr(row, name)) else getattr(row, name))
            for name in ("tau_n", "kappa", "tau_c", "delta")}


# ---------------------------------------------------------------- static stratum


def test_static_keys_exclude_dynamic_conditions():
    cells = [("StudyB", "CB"), ("StudyF", "Static"), ("StudyF", "Dyn"), ("StudyF", "DynBigram"),
             ("StudyL", "RC"), ("StudyN", "Dry"), ("StudyN", "Wet"), ("StudyL", "CB"), ("StudyL", "CBCol")]
    frame = pd.DataFrame({
        "study": [s for s, _ in cells], "condition": [c for _, c in cells],
        "relative_path": [f"r{i}" for i in range(len(cells))], "trial_number": list(range(len(cells))),
    })
    keys = ds.static_keys(frame)
    assert isinstance(keys, pd.Index)
    assert list(keys) == [("r0", 0), ("r1", 1), ("r4", 4), ("r7", 7), ("r8", 8)]
    with pytest.raises(ValueError):
        ds.static_keys(frame.assign(condition=["Mystery"] * len(frame)))


# ---------------------------------------------------------------- grid and engine


def test_rules_grid_follows_the_design_grids():
    grid = ds.rules_grid()
    assert len(grid) == 390
    assert grid["cell"].tolist() == list(range(390))
    assert grid.columns.tolist() == ["cell", "rule", "tau", "tau_n", "kappa", "tau_c", "delta"]
    counts = grid["rule"].value_counts().to_dict()
    assert counts == {"P0": 10, "P1": 10, "P1a": 10, "P2": 40, "P3": 10, "P4": 50, "P2v": 40, "P3v": 10, "P4v": 50,
                      "P5": 40, "P6": 40, "P5v": 40, "P6v": 40}
    assert sorted(grid["tau"].unique()) == [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.925, 0.95, 0.975, 0.99]
    for column, rules, values in (("tau_n", ("P2", "P2v"), [0.1, 0.2, 0.3, 0.5]),
                                  ("kappa", ("P4", "P4v"), [0.5, 0.6, 0.7, 0.8, 0.9]),
                                  ("tau_c", ("P5", "P5v"), [0.1, 0.2, 0.3, 0.5]),
                                  ("delta", ("P6", "P6v"), [0.1, 0.25, 0.5, 1.0])):
        for rule in rules:
            assert sorted(grid.loc[grid["rule"] == rule, column].unique()) == values
        assert grid.loc[~grid["rule"].isin(rules), column].isna().all()
    # The specified rules keep cells 0-129 in their order and the twins P2v-P4v cells 130-229; the
    # neural-confidence floor, the cap on the prior's pull and their twins follow from cell 230.
    assert grid["rule"].iloc[:130].isin(["P0", "P1", "P1a", "P2", "P3", "P4"]).all()
    assert grid["rule"].iloc[130:230].isin(["P2v", "P3v", "P4v"]).all()
    assert grid["rule"].iloc[230:].tolist() == ["P5"] * 40 + ["P6"] * 40 + ["P5v"] * 40 + ["P6v"] * 40
    p5 = grid[grid["rule"] == "P5"]
    assert list(zip(p5["tau"], p5["tau_c"]))[:5] == [(0.5, 0.1), (0.5, 0.2), (0.5, 0.3), (0.5, 0.5), (0.6, 0.1)]
    assert ds.MATCHED_FLASHES == (20, 30, 45, 60, 75, 90)


@pytest.mark.parametrize("min_flashes", [0, 18, 500])
def test_run_grid_matches_replay_selection(min_flashes):
    rng = np.random.default_rng(3)
    grid = ds.rules_grid()
    paths, priors, targets = [], [], []
    for i in range(8):
        target = int(rng.integers(N))
        paths.append(_random_path(rng, int(rng.integers(20, 60)), target, signal=0.6 + 0.1 * i))
        priors.append(np.full(N, 1.0 / N) if i == 0 else _random_prior(rng, 0.3 if i % 2 else 3.0))
        targets.append(target)
    groups = np.array(["a", "a", "b", "b", "c", "c", "d", "d"])
    cells = ds.run_grid(paths, np.stack(priors), groups, np.array(targets), grid, min_flashes=min_flashes)
    assert len(cells) == len(paths) * len(grid)
    fields = ("n_flashes", "emitted", "neural_argmax", "prior_hastened", "reversal", "capped")
    for row in cells.itertuples(index=False):
        rule, fallback = (row.rule[:-1], "neural") if row.rule.endswith("v") else (row.rule, "fused")
        commit = replay_selection(paths[row.selection], priors[row.selection], rule=rule, tau=row.tau,
                                  min_flashes=min_flashes, cap_fallback=fallback, **_thresholds(row))
        for field in fields:
            assert getattr(row, field) == getattr(commit, field), (field, row)
        assert row.neural_top_p == commit.neural_top_p
        assert row.fused_top_p == pytest.approx(commit.fused_top_p, abs=1e-15)
        if np.isnan(commit.ncf):
            assert np.isnan(row.ncf)
        else:
            assert row.ncf == pytest.approx(commit.ncf, abs=1e-12)
        assert getattr(row, CLUSTER) == groups[row.selection]
        assert row.correct == int(commit.emitted == targets[row.selection])


# ---------------------------------------------------------------- earlier cells pinned

# Cells 0-229 (P0 to P4 and the twins P2v to P4v) are every cell of dynamic_stopping_digest.json. The
# values below were computed with the engine as it stood before P5 and P6 existed (commit 2da3838), on the
# fixed selections of _pinned_selections, at min_flashes 0 and 18.
PINNED_CELLS = 230
PINNED_INTEGER_FIELDS = ("n_flashes", "emitted", "neural_argmax", "capped", "prior_hastened", "reversal")
PINNED_GRID_SHA256 = "1ec8315fb236af71d2b2c43fa17427e5a543984364a4b695e0bdd10b11aa9c46"
PINNED_COMMIT_SHA256 = {
    "n_flashes": "4c443faa57fa22e7f15456c937706a2c0781be03d92b5e52616ab2eb88d2f90e",
    "emitted": "c82ab79d743421288fd8f996896c4ae73995b46ed3a3e40622832adfef886eec",
    "neural_argmax": "5014fbd662d5d0eb598f8bf70c30069153a10452ac3ebd4da5d85dcf2ff39033",
    "capped": "b07f6167b1eca8b10098308dd091662163e4bd484ebbf2661cabbe0e56c7d1d4",
    "prior_hastened": "6822d423780ef78474e16cb22b66edfcc18798d41fc3b92d15a8ca82ee53bb5b",
    "reversal": "d22316da2862de02e74f882b07e33139b02c45c7650fbb8adc622034bd5a04f9",
}
PINNED_TOTALS = {"n_flashes": 384236, "capped": 6453, "prior_hastened": 4046, "reversal": 1579}
PINNED_FUSED_TOP_P_SUM = 10634.53650258536
PINNED_NCF_SUM = 7392.814864920001
PINNED_NCF_MISSING = 0


def _pinned_selections() -> list[tuple[np.ndarray, np.ndarray]]:
    """Six fixed selections, each with five priors, built without a random generator.

    Neural evidence for the target grows linearly over the flashes at six strengths under a sinusoidal
    disturbance; odd selections also carry a weaker rival. The priors are uniform, 0.6 on the target,
    0.9 on the rival, a smooth non-uniform prior and 0.95 on the target.
    """
    symbols = np.arange(N)
    selections = []
    for s in range(6):
        target, rival = (7 * s + 3) % N, (7 * s + 8) % N
        flashes = np.arange(1, 25 + 6 * s)[:, None]
        logits = (np.sin(1.7 * flashes + 0.37 * (s + 1) * symbols)
                  + (0.06 + 0.03 * s) * flashes * (symbols == target)
                  + 0.03 * (s % 2) * flashes * (symbols == rival))
        path = np.exp(logits)
        path /= path.sum(axis=1, keepdims=True)
        smooth = np.exp(2.0 * np.cos(0.5 * symbols + s))
        priors = np.stack([np.full(N, 1.0 / N), _prior_on(target, 0.6), _prior_on(rival, 0.9),
                           smooth / smooth.sum(), _prior_on(target, 0.95)])
        selections.append((path, priors))
    return selections


def _pinned_commits() -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """The whole grid replayed on the fixed selections; every field restricted to cells 0-229."""
    grid = ds.rules_grid()
    spec = ds._GridSpec(grid)
    fields = PINNED_INTEGER_FIELDS + ("fused_top_p", "ncf")
    collected = {field: [] for field in fields}
    for min_flashes in (0, 18):
        for path, priors in _pinned_selections():
            commits = ds._commit_arrays(ds._prepare_path(path, 1.0), priors, spec, min_flashes)
            for field in fields:
                collected[field].append(commits[field][:, :PINNED_CELLS])
    return grid, {field: np.concatenate(values, axis=0) for field, values in collected.items()}


def _pinned_grid_sha256(grid: pd.DataFrame) -> str:
    lines = [f"{row.cell},{row.rule},{row.tau!r},{row.tau_n!r},{row.kappa!r}"
             for row in grid.iloc[:PINNED_CELLS].itertuples(index=False)]
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def _pinned_field_sha256(values: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(values.astype("<i8")).tobytes()).hexdigest()


def test_existing_rules_unchanged():
    # Later rules join the grid after cell 229 and are replayed together with the earlier cells; neither the
    # earlier cells' definitions nor any of their commits on the fixed selections may move.
    grid, commits = _pinned_commits()
    assert _pinned_grid_sha256(grid) == PINNED_GRID_SHA256
    for field in PINNED_INTEGER_FIELDS:
        assert commits[field].shape == (60, PINNED_CELLS)
        assert _pinned_field_sha256(commits[field]) == PINNED_COMMIT_SHA256[field], field
    totals = {"n_flashes": int(commits["n_flashes"].sum()), "capped": int(commits["capped"].sum()),
              "prior_hastened": int(commits["prior_hastened"].sum()), "reversal": int(commits["reversal"].sum())}
    assert totals == PINNED_TOTALS
    assert float(commits["fused_top_p"].sum()) == pytest.approx(PINNED_FUSED_TOP_P_SUM, rel=1e-12)
    assert float(np.nansum(commits["ncf"])) == pytest.approx(PINNED_NCF_SUM, rel=1e-12)
    assert int(np.isnan(commits["ncf"]).sum()) == PINNED_NCF_MISSING


# Commits of cells 0-229 on three selections whose source-aware rules reverse the neural argmax at a commit
# they triggered (not only at the cap), captured with the engine of commit fdf422f; identical under numpy 2.0.2
# and 2.5.4.
REVERSAL_COMMIT_SHA256 = {
    "n_flashes": "e7fd0d5167ca2562ac7cdb4f16f038da3d307f4ab981d08a072756fde1cd314c",
    "emitted": "7c1580b1a88417c18e7a2e6f8661af93a394298af4040998b9caeeadd7211179",
    "neural_argmax": "c08cc925155ba4a3f689a7c87ee1a4b2c1fe1c89f68eb69dc96715020feccdb7",
    "capped": "4c4bd759c6cb783c51bbdbf80ccdc3e703afc218d643a541a0c9054ddbb1ceef",
    "prior_hastened": "fa47186eaf38815be78decbc20a324c4fe6907b7340c37bf93dbb2e16417b273",
    "reversal": "64cdbe2d48ff30d9b7e56e9dafbcb205166ead30f99d40a6b43e2e8f550d9ea7",
}
REVERSAL_TOTALS = {"n_flashes": 20455, "emitted": 8148, "neural_argmax": 5750, "capped": 612, "prior_hastened": 78,
                   "reversal": 394}
TRIGGERED_REVERSALS = {"P1": 6, "P2": 14, "P3": 0, "P4": 20, "P2v": 14, "P4v": 20}


def _reversal_selections() -> list[tuple[np.ndarray, np.ndarray]]:
    """Two symbols share the neural evidence, the leader slightly ahead, while the prior favours the runner.

    The fused argmax is then the runner, which still has neural support near one half and a fused posterior far
    from the prior, so P2 (low tau_n) and P4 commit to it before the cap: a triggered reversal.
    """
    symbols = np.arange(N)
    selections = []
    for lead, runner, gap, rate, pull in ((0, 1, 0.1, 0.12, 0.08), (5, 9, 0.2, 0.08, 0.2), (20, 33, 0.05, 0.15, 0.05)):
        flashes = np.arange(1, 31)[:, None]
        logits = rate * flashes * ((symbols == lead) | (symbols == runner)) - gap * (symbols == runner)
        path = np.exp(logits)
        path /= path.sum(axis=1, keepdims=True)
        prior = np.full(N, (1.0 - pull - 0.02) / (N - 2))
        prior[runner], prior[lead] = pull, 0.02
        selections.append((path, prior))
    return selections


def test_existing_rules_unchanged_at_triggered_reversals():
    grid = ds.rules_grid()
    spec = ds._GridSpec(grid)
    collected = {field: [] for field in PINNED_INTEGER_FIELDS}
    for path, prior in _reversal_selections():
        commits = ds._commit_arrays(ds._prepare_path(path, 1.0), prior[None], spec, 0)
        for field in PINNED_INTEGER_FIELDS:
            collected[field].append(commits[field][:, :PINNED_CELLS])
    commits = {field: np.concatenate(values) for field, values in collected.items()}
    for field in PINNED_INTEGER_FIELDS:
        assert _pinned_field_sha256(commits[field]) == REVERSAL_COMMIT_SHA256[field], field
    assert {field: int(commits[field].sum()) for field in PINNED_INTEGER_FIELDS} == REVERSAL_TOTALS
    rules = grid["rule"].to_numpy()[:PINNED_CELLS]
    triggered = commits["reversal"].astype(bool) & ~commits["capped"].astype(bool)
    assert {rule: int(triggered[:, rules == rule].sum()) for rule in TRIGGERED_REVERSALS} == TRIGGERED_REVERSALS
    # By hand on the first selection: P2 at tau 0.5 and tau_n 0.1 commits to the runner (symbol 1) at a flash
    # where the leader (symbol 0) is the neural argmax, and the scalar replay agrees on every triggered reversal.
    cell = int(grid.index[(grid["rule"] == "P2") & (grid["tau"] == 0.5) & (grid["tau_n"] == 0.1)][0])
    assert (commits["emitted"][0, cell], commits["neural_argmax"][0, cell], commits["capped"][0, cell]) == (1, 0, 0)
    selections = _reversal_selections()
    for s, position in zip(*np.nonzero(triggered)):
        row = grid.iloc[position]
        rule, fallback = (row["rule"][:-1], "neural") if row["rule"].endswith("v") else (row["rule"], "fused")
        commit = replay_selection(selections[s][0], selections[s][1], rule=rule, tau=row["tau"],
                                  cap_fallback=fallback, **_thresholds(row))
        assert (commit.n_flashes, commit.emitted, commit.reversal, commit.capped) == (
            commits["n_flashes"][s, position], commits["emitted"][s, position], True, False)


@pytest.mark.parametrize("rule, column", [("P5", "tau_c"), ("P6", "delta"), ("P5v", "tau_c"), ("P6v", "delta")])
def test_engine_rejects_nan_tau_c_and_delta(rule, column):
    grid = ds.rules_grid()
    broken = grid.copy()
    broken.loc[int(broken.index[broken["rule"] == rule][3]), column] = np.nan
    with pytest.raises(ValueError, match=f"needs {column}"):
        ds._GridSpec(broken)
    path = _random_path(np.random.default_rng(37), 20, target=4)
    with pytest.raises(ValueError, match=f"needs {column}"):
        ds.run_grid([path], np.full((1, N), 1.0 / N), np.array(["a"]), np.array([4]), broken)
    stacks = np.full((1, 2, N), 1.0 / N)
    with pytest.raises(ValueError, match=f"needs {column}"):
        ds.replay_contexts([path], stacks, np.array([4]), broken)


# ---------------------------------------------------------------- neural-confidence floor and prior pull


@pytest.mark.parametrize("min_flashes", [0, 18, 500])
def test_engine_matches_replay_selection_new_rules(min_flashes):
    # The whole grid is replayed at once, as in a run; every P5, P6, P5v and P6v cell must equal the
    # scalar replay field by field.
    rng = np.random.default_rng(29)
    grid = ds.rules_grid()
    paths, priors, targets = [], [], []
    for i in range(10):
        target = int(rng.integers(N))
        paths.append(_random_path(rng, int(rng.integers(20, 60)), target, signal=0.5 + 0.1 * i))
        if i == 0:
            priors.append(np.full(N, 1.0 / N))
        elif i % 3 == 0:
            priors.append(_prior_on(int(rng.integers(N)), 0.95))
        else:
            priors.append(_random_prior(rng, 0.2 if i % 2 else 2.0))
        targets.append(target)
    groups = np.array(["a", "a", "b", "b", "c", "c", "d", "d", "e", "e"])
    cells = ds.run_grid(paths, np.stack(priors), groups, np.array(targets), grid, min_flashes=min_flashes)
    new = cells[cells["rule"].isin(["P5", "P6", "P5v", "P6v"])]
    assert len(new) == 160 * len(paths)
    for row in new.itertuples(index=False):
        rule, fallback = (row.rule[:-1], "neural") if row.rule.endswith("v") else (row.rule, "fused")
        commit = replay_selection(paths[row.selection], priors[row.selection], rule=rule, tau=row.tau,
                                  min_flashes=min_flashes, cap_fallback=fallback, **_thresholds(row))
        for field in ("n_flashes", "emitted", "neural_argmax", "prior_hastened", "reversal", "capped"):
            assert getattr(row, field) == getattr(commit, field), (field, row)
        assert row.neural_top_p == commit.neural_top_p
        assert row.fused_top_p == pytest.approx(commit.fused_top_p, abs=1e-15)
        if np.isnan(commit.ncf):
            assert np.isnan(row.ncf)
        else:
            assert row.ncf == pytest.approx(commit.ncf, abs=1e-12)
        assert row.correct == int(commit.emitted == targets[row.selection])
    if min_flashes == 500:
        assert new["capped"].all()
        return
    # The comparison has teeth: both extra conditions hold some commits back past P1 at the same tau, and
    # both neural-fallback twins emit differently from their fused-fallback rule at some capped commit.
    p1 = cells[cells["rule"] == "P1"].set_index(["selection", "tau"])["n_flashes"]
    for rule in ("P5", "P6"):
        block = cells[cells["rule"] == rule]
        at_p1 = p1.loc[list(zip(block["selection"], block["tau"]))].to_numpy()
        assert (block["n_flashes"].to_numpy() > at_p1).any(), rule
        assert (block["n_flashes"].to_numpy() >= at_p1).all(), rule
        fused = block["emitted"].to_numpy()
        neural = cells.loc[cells["rule"] == rule + "v", "emitted"].to_numpy()
        assert (fused != neural).any(), rule


def test_new_rule_curves_split_by_their_threshold():
    grid = ds.rules_grid()
    curves = ds.curve_positions(grid)
    for rule, column, values in (("P5", "tau_c", (0.1, 0.2, 0.3, 0.5)), ("P6", "delta", (0.1, 0.25, 0.5, 1.0))):
        for twin in (rule, rule + "v"):
            for value in values:
                positions = curves[f"{twin}_{column}_{value:g}"]
                block = grid.iloc[positions]
                assert (block["rule"] == twin).all() and (block[column] == value).all()
                assert block["tau"].tolist() == sorted(ds.TAU_GRID)
            assert twin not in curves
    contrasts = ds.matched_contrasts(curves)
    for pair in (("P5_tau_c_0.3", "P1"), ("P5v_tau_c_0.3", "P5_tau_c_0.3"), ("P6_delta_0.25", "P1"),
                 ("P6v_delta_0.25", "P6_delta_0.25")):
        assert pair in contrasts
    # Earlier curves keep their names and cells.
    assert curves["P2_tau_n_0.3"].tolist() == grid.index[(grid["rule"] == "P2") & (grid["tau_n"] == 0.3)].tolist()
    assert ds.fallback_twin("P6v_delta_0.5") == "P6_delta_0.5"
    # A threshold column is never read as a metric of a curve.
    curve = pd.DataFrame({"tau": [0.5, 0.9], "tau_c": [0.3, 0.3], "delta": [np.nan, np.nan],
                          "mean_flashes": [10.0, 20.0], "accuracy": [0.6, 0.8]})
    assert set(ds.interpolate_at_flashes(curve, [15])[15]) == {"accuracy"}


def test_nested_choice_and_engine_check_cover_the_new_rules():
    rng = np.random.default_rng(31)
    grid = ds.rules_grid()
    paths, stacks, targets = [], [], []
    for i in range(3):
        target = int(rng.integers(N))
        paths.append(_random_path(rng, 30, target))
        stacks.append(np.stack([_random_prior(rng, 0.3) for _ in range(2)]))
        targets.append(target)
    stacks, targets = np.stack(stacks), np.array(targets)
    groups = np.array(["a", "b", "c"])
    check = ds._check_engine(paths, stacks, targets, groups, grid, 0)
    assert check == {"n_commits_compared": 2 * len(paths) * len(grid), "n_mismatched": 0}
    cells = ds.run_grid(paths, stacks[:, 0], groups, targets, grid)
    chosen = ds.nested_selection(cells, cells[CLUSTER].to_numpy(), n_folds=3, seed=0)
    assert {"P5", "P6", "P5v", "P6v"} <= set(chosen["rule"])
    for rule, column in (("P5", "tau_c"), ("P6", "delta"), ("P5v", "tau_c"), ("P6v", "delta")):
        block = chosen[chosen["rule"] == rule]
        assert block[column].notna().all() and block[column].isin(grid[column].dropna().unique()).all()
    assert chosen.loc[chosen["rule"] == "P1", ["tau_c", "delta"]].isna().all().all()


def test_lm_driven_error_definition():
    grid = _grid(("P0", 0.5), ("P1", 0.5))
    target = 0
    paths = [
        # neural right (0.6 on the target), prior strongly on symbol 1: fused emits 1
        np.stack([_row(0.3, 0), _row(0.6, 0)]),
        # neural wrong (symbol 2), prior strongly on the target: fused emits the target
        np.stack([_row(0.3, 2), _row(0.6, 2)]),
        # neural wrong (symbol 2), prior strongly on symbol 1 (also wrong): fused emits 1
        np.stack([_row(0.3, 2), _row(0.6, 2)]),
        # neural right, prior on the target: both right
        np.stack([_row(0.3, 0), _row(0.6, 0)]),
    ]
    priors = np.stack([_prior_on(1, 0.95), _prior_on(0, 0.95), _prior_on(1, 0.95), _prior_on(0, 0.95)])
    cells = ds.run_grid(paths, priors, np.array(["p"] * 4), np.full(4, target), grid)
    fused = cells[cells["rule"] == "P1"].set_index("selection")
    assert fused["emitted"].tolist() == [1, 0, 1, 0]
    assert fused["neural_correct"].tolist() == [1, 0, 0, 1]
    assert fused["correct"].tolist() == [0, 1, 0, 1]
    # LM-driven error: the fused emission is wrong while the neural argmax at the commit flash is right.
    assert fused["lm_driven_error"].tolist() == [1, 0, 0, 0]
    assert fused["phantom_agreement"].tolist() == [0, 1, 0, 0]
    neural_only = cells[cells["rule"] == "P0"]
    assert neural_only["lm_driven_error"].sum() == 0
    assert neural_only["phantom_agreement"].sum() == 0


def test_lm_driven_error_uses_the_commit_flash():
    # The neural argmax is wrong at the commit flash (symbol 2) and right only at the last flash: the fused
    # error is not LM-driven, because the neural evidence at the moment of commit was also wrong.
    grid = _grid(("P1", 0.5))
    path = np.stack([_row(0.3, 2), _row(0.6, 2), _row(0.8, 0)])
    cells = ds.run_grid([path], _prior_on(1, 0.95)[None], np.array(["p"]), np.array([0]), grid)
    row = cells.iloc[0]
    assert row["n_flashes"] == 1 and row["emitted"] == 1 and row["neural_argmax"] == 2
    assert int(path[-1].argmax()) == 0
    assert row["lm_driven_error"] == 0 and row["correct"] == 0


def test_lm_driven_error_at_a_capped_commit_is_counted_apart():
    # Neural right (symbol 0), prior strongly on symbol 1: the fused argmax never agrees with the neural
    # argmax, so P3 caps and commits the fused argmax at the last flash, an LM-driven error at a capped commit.
    grid = _grid(("P1", 0.5), ("P3", 0.5))
    path = np.stack([_row(0.3, 0), _row(0.6, 0)])
    cells = ds.run_grid([path], _prior_on(1, 0.95)[None], np.array(["p"]), np.array([0]), grid)
    by_rule = cells.set_index("rule")
    assert by_rule.loc["P3", "capped"] == 1 and by_rule.loc["P3", "emitted"] == 1
    assert by_rule.loc["P3", "lm_driven_error"] == 1 and by_rule.loc["P3", "lm_driven_error_capped"] == 1
    assert by_rule.loc["P1", "capped"] == 0
    assert by_rule.loc["P1", "lm_driven_error"] == 1 and by_rule.loc["P1", "lm_driven_error_capped"] == 0
    aggregated = ds.aggregate(cells).set_index("rule")
    assert aggregated.loc["P3", "lm_driven_errors_capped_per_100"] == pytest.approx(100.0)
    assert aggregated.loc["P1", "lm_driven_errors_capped_per_100"] == pytest.approx(0.0)


def test_neural_fallback_twins_differ_only_at_capped_commits():
    # Neural wrong (symbol 2), prior strongly on the target (0): P3 never sees agreement and caps.
    # The fused fallback emits the target (a phantom agreement at a capped commit); the neural
    # fallback emits the neural argmax (an error): the price of the fallback is the lost rescue.
    grid = _grid(("P3", 0.5), ("P3v", 0.5), ("P2", 0.5, 0.5), ("P2v", 0.5, 0.5), ("P4", 0.5, 0.95),
                 ("P4v", 0.5, 0.95))
    path = np.stack([_row(0.3, 2), _row(0.6, 2)])
    cells = ds.run_grid([path], _prior_on(0, 0.95)[None], np.array(["p"]), np.array([0]), grid).set_index("rule")
    for fused, neural in (("P3", "P3v"), ("P2", "P2v"), ("P4", "P4v")):
        assert cells.loc[fused, "capped"] == 1 and cells.loc[neural, "capped"] == 1
        assert cells.loc[fused, "emitted"] == 0 and cells.loc[neural, "emitted"] == 2
        assert cells.loc[fused, "phantom_agreement"] == 1 and cells.loc[fused, "phantom_agreement_capped"] == 1
        assert cells.loc[neural, "phantom_agreement"] == 0 and cells.loc[neural, "correct"] == 0
        assert cells.loc[neural, "reversal"] == 0
        assert cells.loc[fused, "n_flashes"] == cells.loc[neural, "n_flashes"]
    aggregated = ds.aggregate(cells.reset_index()).set_index("rule")
    assert aggregated.loc["P3", "phantom_agreements_capped_per_100"] == pytest.approx(100.0)
    assert aggregated.loc["P3v", "phantom_agreements_capped_per_100"] == pytest.approx(0.0)


def test_p3v_never_emits_against_the_neural_argmax():
    rng = np.random.default_rng(21)
    grid = ds.rules_grid()
    paths, priors, targets = [], [], []
    for i in range(10):
        target = int(rng.integers(N))
        paths.append(_random_path(rng, int(rng.integers(10, 50)), target, signal=0.3 + 0.1 * i))
        priors.append(_prior_on(int(rng.integers(N)), 0.9) if i % 2 else _random_prior(rng, 0.2))
        targets.append(target)
    cells = ds.run_grid(paths, np.stack(priors), np.array(["a"] * 5 + ["b"] * 5), np.array(targets), grid)
    p3v = cells[cells["rule"] == "P3v"]
    assert len(p3v) == 100
    assert (p3v["emitted"] == p3v["neural_argmax"]).all()
    assert p3v["reversal"].sum() == 0 and p3v["lm_driven_error"].sum() == 0
    assert ds.p3v_reversals(cells) == 0
    # The fused-fallback P3 does reverse at its cap on these selections, so the check has teeth.
    assert cells.loc[cells["rule"] == "P3", "reversal"].sum() > 0


def test_matched_contrasts_cover_the_neural_fallback_twins():
    contrasts = ds.matched_contrasts(ds.curve_positions(ds.rules_grid()))
    for pair in (("P3v", "P1"), ("P3v", "P3"), ("P2v_tau_n_0.3", "P1"), ("P2v_tau_n_0.3", "P2_tau_n_0.3"),
                 ("P4v_kappa_0.7", "P1"), ("P4v_kappa_0.7", "P4_kappa_0.7"), ("P3", "P1"), ("P1", "P0")):
        assert pair in contrasts
    assert ("P3v", "P0") not in contrasts
    for pair in (("P2v", "P1"), ("P3v", "P1"), ("P4v", "P1"), ("P2v", "P2"), ("P3v", "P3"), ("P4v", "P4")):
        assert pair in ds.NESTED_CONTRASTS


def test_target_reach_labels():
    assert ds.target_reach(44.8, 94.6, 20) == "not reached: below the fastest mean flashes of the curve"
    assert ds.target_reach(44.8, 94.6, 60) == "reached"
    assert ds.target_reach(44.8, 94.6, 94.6) == "reached"
    assert ds.target_reach(32.4, 83.5, 90) == "not reached: above the slowest mean flashes of the curve"


def test_replay_contexts_separates_true_and_averages_permuted_draws():
    rng = np.random.default_rng(11)
    grid = ds.rules_grid()
    paths, stacks, targets = [], [], []
    for _ in range(4):
        target = int(rng.integers(N))
        paths.append(_random_path(rng, 40, target))
        stacks.append(np.stack([_random_prior(rng, 0.4) for _ in range(3)]))
        targets.append(target)
    stacks = np.stack(stacks)
    targets = np.array(targets)
    groups = np.array(["a", "a", "b", "b"])
    true, permuted = ds.replay_contexts(paths, stacks, targets, grid)
    reference = ds.run_grid(paths, stacks[:, 0], groups, targets, grid)
    for measure in ("n_flashes", "correct", "lm_driven_error", "prior_hastened", "capped", "ncf"):
        expected = reference.sort_values(["selection", "cell"])[measure].to_numpy(dtype=float).reshape(4, -1)
        np.testing.assert_array_equal(true[measure], expected)
    draws = [ds.run_grid(paths, stacks[:, k], groups, targets, grid).sort_values(["selection", "cell"])
             for k in (1, 2)]
    for measure in ("n_flashes", "correct", "lm_driven_error", "phantom_agreement", "hastened_non_reversal"):
        expected = np.mean([d[measure].to_numpy(dtype=float).reshape(4, -1) for d in draws], axis=0)
        np.testing.assert_allclose(permuted[measure], expected, rtol=0, atol=1e-15)


def test_beta_replays_the_weighted_neural_path():
    rng = np.random.default_rng(5)
    grid = _grid(("P0", 0.9), ("P1", 0.9))
    path = _random_path(rng, 50, 3, signal=0.5)
    prior = _random_prior(rng, 0.5)
    beta = 2.0
    cells = ds.run_grid([path], prior[None], np.array(["p"]), np.array([3]), grid, beta=beta)
    weighted = fuse_rows(path, np.tile(np.full(N, 1.0 / N), (len(path), 1)), beta)
    for rule in ("P0", "P1"):
        expected = replay_selection(weighted, prior, rule=rule, tau=0.9)
        row = cells[cells["rule"] == rule].iloc[0]
        assert (row["n_flashes"], row["emitted"]) == (expected.n_flashes, expected.emitted)
    # The P1 emission is the argmax of log-linear fusion with exponent beta at the commit flash.
    row = cells[cells["rule"] == "P1"].iloc[0]
    fused = fuse_rows(path[row["n_flashes"] - 1][None], prior[None], beta)[0]
    assert row["emitted"] == int(fused.argmax())


# ---------------------------------------------------------------- aggregation


def _capped_cells():
    rng = np.random.default_rng(2)
    grid = _grid(("P0", 0.5), ("P1", 0.6), ("P3", 0.9))
    paths, targets, groups = [], [], []
    for participant, n_selections in (("a", 1), ("b", 3)):
        for _ in range(n_selections):
            length = int(rng.integers(4, 9))
            rows = rng.dirichlet(np.full(N, 50.0), size=length)  # every probability far below 0.4
            paths.append(rows)
            targets.append(int(rows[-1].argmax()) if participant == "a" else int((rows[-1].argmax() + 1) % N))
            groups.append(participant)
    priors = np.tile(np.full(N, 1.0 / N), (len(paths), 1))
    return ds.run_grid(paths, priors, np.array(groups), np.array(targets), grid), paths


def test_aggregate_counts_capped_commits():
    cells, paths = _capped_cells()
    assert cells["capped"].all()
    aggregated = ds.aggregate(cells)
    assert len(aggregated) == 3
    # Every selection stays in every denominator, committed at its last flash.
    assert (aggregated["n_selections"] == len(paths)).all()
    assert (aggregated["capped_share"] == 1.0).all()
    lengths = np.array([len(p) for p in paths], dtype=float)
    participant_flashes = (lengths[0] + lengths[1:].mean()) / 2
    assert aggregated["mean_flashes"].tolist() == pytest.approx([participant_flashes] * 3)
    # Participant a is always right, b always wrong: participant-weighted accuracy 0.5.
    assert aggregated["accuracy"].tolist() == pytest.approx([0.5] * 3)
    assert aggregated["mean_seconds"].tolist() == pytest.approx([participant_flashes * 0.25 + 3.5] * 3)
    # A capped commit is never prior-hastened, so there is no share among hastened commits.
    assert (aggregated["prior_hastened_share"] == 0.0).all()
    assert aggregated["non_reversal_share_among_hastened"].isna().all()
    assert (aggregated["n_participants_with_hastened"] == 0).all()


def test_aggregate_throughput_and_cost_weighted_error():
    rows = []
    for participant, outcomes in (("a", [(1, 0, 10), (0, 1, 20)]), ("b", [(1, 0, 30), (0, 0, 30)])):
        for selection, (correct, lm, flashes) in enumerate(outcomes):
            rows.append({"selection": len(rows), CLUSTER: participant, "cell": 0, "rule": "P1", "tau": 0.9,
                         "tau_n": np.nan, "kappa": np.nan, "n_flashes": flashes, "correct": correct,
                         "neural_correct": int(correct or lm), "lm_driven_error": lm, "lm_driven_error_capped": 0,
                         "phantom_agreement": 0, "phantom_agreement_capped": 0,
                         "prior_hastened": 1, "hastened_non_reversal": 1 - lm, "reversal": lm, "capped": 0,
                         "ncf": 0.8})
    aggregated = ds.aggregate(pd.DataFrame(rows)).iloc[0]
    assert aggregated["accuracy"] == pytest.approx(0.5)
    assert aggregated["mean_flashes"] == pytest.approx((15 + 30) / 2)
    seconds = 22.5 * 0.25 + 3.5
    assert aggregated["itr_bits_per_min"] == pytest.approx(wolpaw_itr_bits_per_min(0.5, 36, seconds))
    assert aggregated["utility_bits_per_min"] == pytest.approx(bci_utility_bits_per_min(0.5, 36, seconds))
    assert aggregated["lm_driven_errors_per_100"] == pytest.approx(25.0)
    assert aggregated["cost_weighted_error_per_100_w1"] == pytest.approx(50.0)
    assert aggregated["cost_weighted_error_per_100_w2"] == pytest.approx(75.0)
    assert aggregated["cost_weighted_error_per_100_w5"] == pytest.approx(150.0)
    # Non-reversal share among hastened commits: a 1/2, b 2/2.
    assert aggregated["non_reversal_share_among_hastened"] == pytest.approx(0.75)


def test_vector_throughput_matches_the_scalar_functions():
    rng = np.random.default_rng(0)
    accuracy = np.concatenate([[0.0, 1 / 36, 0.5, 0.5000001, 1.0], rng.random(50)])
    seconds = rng.uniform(4.0, 60.0, len(accuracy))
    itr = ds.itr_vector(accuracy, seconds)
    utility = ds.utility_vector(accuracy, seconds)
    for p, s, i, u in zip(accuracy, seconds, itr, utility):
        assert i == pytest.approx(wolpaw_itr_bits_per_min(p, 36, s), abs=1e-12)
        assert u == pytest.approx(bci_utility_bits_per_min(p, 36, s), abs=1e-12)


# ---------------------------------------------------------------- matched speed


def test_interpolate_at_flashes_monotone_curve():
    curve = pd.DataFrame({
        "tau": [0.95, 0.5, 0.7, 0.9],
        "mean_flashes": [40.0, 10.0, 20.0, 40.0],
        "accuracy": [0.95, 0.6, 0.7, 0.9],
        "lm_driven_errors_per_100": [1.0, 4.0, 3.0, 1.0],
    })
    out = ds.interpolate_at_flashes(curve, [5, 10, 30, 40, 50])
    assert out[5] is None and out[50] is None
    assert out[10]["accuracy"] == pytest.approx(0.6)
    assert out[30]["accuracy"] == pytest.approx(0.8)
    assert out[30]["lm_driven_errors_per_100"] == pytest.approx(2.0)
    # On a flat stretch the first threshold to reach the target speed is the one read.
    assert out[40]["accuracy"] == pytest.approx(0.9)
    with pytest.raises(ValueError):
        ds.interpolate_at_flashes(curve.assign(mean_flashes=[5.0, 10.0, 20.0, 40.0]), [30])


# ---------------------------------------------------------------- nested selection


def _nested_cells() -> pd.DataFrame:
    """Ten participants, rules P0 (two thresholds) and P1 (three), two selections per participant and cell."""
    grid = _grid(("P0", 0.5), ("P0", 0.9), ("P1", 0.5), ("P1", 0.7), ("P1", 0.9))
    rng = np.random.default_rng(7)
    rows = []
    for p in range(10):
        for cell in grid.itertuples(index=False):
            for _ in range(2):
                rows.append({CLUSTER: f"p{p}", "cell": cell.cell, "rule": cell.rule, "tau": cell.tau,
                             "tau_n": cell.tau_n, "kappa": cell.kappa,
                             "correct": int(rng.random() < 0.55 + 0.4 * cell.tau),
                             "n_flashes": float(10 + 80 * cell.tau + rng.integers(0, 10)),
                             "neural_correct": 1, "lm_driven_error": 0, "lm_driven_error_capped": 0, "phantom_agreement": 0, "phantom_agreement_capped": 0,
                             "prior_hastened": 0, "hastened_non_reversal": 0, "reversal": 0, "capped": 0,
                             "ncf": 1.0})
    frame = pd.DataFrame(rows)
    frame.insert(0, "selection", np.arange(len(frame)))
    return frame


def test_nested_selection_excludes_heldout():
    cells = _nested_cells()
    groups = cells[CLUSTER].to_numpy()
    chosen = ds.nested_selection(cells, groups, n_folds=5, seed=0)
    assert set(chosen["rule"]) == {"P0", "P1"}
    # Every participant is held out exactly once per rule and never trains its own fold's choice.
    for rule, block in chosen.groupby("rule"):
        held = [p for members in block["held_out"] for p in members]
        assert sorted(held) == sorted(set(groups))
        for members, training in zip(block["held_out"], block["training"]):
            assert not set(members) & set(training)
    fold = chosen[(chosen["rule"] == "P1") & (chosen["fold"] == 0)].iloc[0]
    held_out = set(fold["held_out"])
    # Permute the held-out fold's outcomes across cells (and make them extreme): its choice is unchanged.
    permuted = cells.copy()
    mask = permuted[CLUSTER].isin(held_out).to_numpy()
    permuted.loc[mask, "correct"] = permuted.loc[mask, "correct"].to_numpy()[::-1]
    permuted.loc[mask, "n_flashes"] = permuted.loc[mask, "n_flashes"].to_numpy()[::-1]
    permuted.loc[mask & (permuted["tau"] == 0.5).to_numpy(), ["correct", "n_flashes"]] = [1, 1.0]
    again = ds.nested_selection(permuted, groups, n_folds=5, seed=0)
    columns = ["rule", "fold", "cell", "tau", "tau_n", "kappa", "training_utility"]
    pd.testing.assert_frame_equal(
        chosen.loc[chosen["fold"] == 0, columns].reset_index(drop=True),
        again.loc[again["fold"] == 0, columns].reset_index(drop=True),
    )
    # (The other folds train on fold 0's participants, so their choices may move; fold 0's may not.)
    assert (again["fold"] == 0).sum() == 2
    # Positive control: the same change to the training participants moves the fold's choice.
    trained = cells.copy()
    mask = ~trained[CLUSTER].isin(held_out).to_numpy() & (trained["rule"] == "P1").to_numpy()
    best = trained["tau"].to_numpy() == (0.5 if fold["tau"] != 0.5 else 0.9)
    trained.loc[mask & best, ["correct", "n_flashes"]] = [1, 1.0]
    moved = ds.nested_selection(trained, groups, n_folds=5, seed=0)
    moved_fold = moved[(moved["rule"] == "P1") & (moved["fold"] == 0)].iloc[0]
    assert moved_fold["tau"] != fold["tau"]


def test_nested_selection_keeps_copies_of_a_participant_in_one_fold():
    cells = _nested_cells()
    # A bootstrap replicate: participant p0 drawn twice under two cluster labels.
    copy = cells[cells[CLUSTER] == "p0"].assign(**{CLUSTER: "p0#copy"})
    doubled = pd.concat([cells, copy], ignore_index=True)
    groups = np.where(doubled[CLUSTER] == "p0#copy", "p0", doubled[CLUSTER])
    chosen = ds.nested_selection(doubled, groups, n_folds=5, seed=0)
    for members in chosen["held_out"]:
        assert ("p0" in members) == ("p0#copy" in members)


# ---------------------------------------------------------------- system level


def test_system_correlations_resample_whole_priors():
    priors = [f"m{i}" for i in range(6)]
    rows = []
    for i, prior in enumerate(priors):
        for beta in (0.5, 1.0, 2.0):
            share = 0.1 * i + 0.01 * beta
            rows.append({"prior_model": prior, "beta": beta, "mean_prior_share": share,
                         "reversal_rate": -share, "mean_fused_minus_neural_top_p": share,
                         "flashes_saved": 3 * share, "extra_lm_driven_errors_per_100_permuted": 2 * share,
                         "lm_driven_errors_per_100_permuted_minus_true": -share})
    result = ds.system_correlations(pd.DataFrame(rows), n_replicates=200, seed=1)
    block = result["flashes_saved"]
    assert block["mean_prior_share"]["estimate"] == pytest.approx(1.0)
    assert block["reversal_rate"]["estimate"] == pytest.approx(-1.0)
    difference = block["mean_prior_share_minus_reversal_rate"]
    assert difference["estimate"] == pytest.approx(2.0)
    assert difference["ci_low"] == pytest.approx(2.0) and difference["ci_high"] == pytest.approx(2.0)
    assert result["n_priors"] == 6 and result["n_cells"] == 18
    second = result["lm_driven_errors_per_100_permuted_minus_true"]
    assert second["mean_prior_share"]["estimate"] == pytest.approx(-1.0)
    assert second["mean_prior_share_minus_reversal_rate"]["estimate"] == pytest.approx(-2.0)


# ---------------------------------------------------------------- archive validation


def test_lagged_stop_adds_the_decision_lag_up_to_the_recorded_cap():
    # Archived StudyF Dyn selections that ran to the cap hold 127 recorded flashes.
    assert ds.RECORDED_CAP == 127
    assert ds.lagged_stop(10, capped=False) == 13
    assert ds.lagged_stop(123, capped=False) == 126
    assert ds.lagged_stop(125, capped=False) == 127
    assert ds.lagged_stop(126, capped=True) == 127
    assert ds.lagged_stop(90, capped=True) == 127


def test_previous_digest_comparison_reads_the_earlier_shape(tmp_path):
    settings = {"replicates": 2000, "draws": 20, "participants": None}
    interval = {"estimate": 0.8, "ci_low": 0.7, "ci_high": 0.9, "bootstrap_replicates": 2000}
    previous = {
        "settings": settings, "complete_run": True, "code_sha": "abc",
        "curves": {"swlda8": {"q": {"true": [{"cell": 0, "rule": "P0", "accuracy": 0.8}]}}},
        "matched_speed": {"swlda8": {"q": {"targets_mean_flashes": [20, 60],
                                           "curve_mean_flash_range": {"true": {"P0": [50.0, 97.0]}},
                                           "true": {"P0": {"60": {"accuracy": interval}}}}}},
    }
    current = {
        "curves": {"swlda8": {"q": {"true": [{"cell": 0, "rule": "P0", "accuracy": 0.8, "new_column": 1.0},
                                             {"cell": 130, "rule": "P3v", "accuracy": 0.5}]}}},
        "matched_speed": {"swlda8": {"q": {"targets_mean_flashes": [20, 60, 90],
                                           "curve_mean_flash_range": {"true": {"P0": {
                                               "min_mean_flashes": 50.0, "max_mean_flashes": 97.0,
                                               "targets": {"20": "not reached: below"}}}},
                                           "true": {"P0": {"60": {"accuracy": interval}, "90": {}}}}}},
    }
    path = tmp_path / "previous.json"
    previous["matched_speed"]["swlda8"]["q"]["true"]["P0"]["60"]["utility_bits_per_min"] = interval
    path.write_text(__import__("json").dumps(previous))
    result = ds.compare_with_previous(current, settings, complete=True, path=path)
    assert result["compared"] and result["within_tolerance"] and result["max_abs_difference"] == 0.0
    # cell id and accuracy, min and max, four interval fields; matched utility is recomputed, so not compared
    assert result["n_values"] == 8
    current["curves"]["swlda8"]["q"]["true"][0]["accuracy"] = 0.81
    changed = ds.compare_with_previous(current, settings, complete=True, path=path)
    assert not changed["within_tolerance"] and changed["worst_path"].endswith("accuracy")
    assert not ds.compare_with_previous(current, {**settings, "draws": 2}, complete=False, path=path)["compared"]
    assert not ds.compare_with_previous(current, settings, complete=True, path=None)["compared"]


# ---------------------------------------------------------------- fix round: pauses, pairing, joins


def _toy_arrays(accuracy, flashes, n_cells):
    """Participant arrays (P x n_cells) with the given accuracy and mean flashes per participant and cell."""
    accuracy = np.asarray(accuracy, dtype=float)
    flashes = np.asarray(flashes, dtype=float)
    zeros = np.zeros_like(accuracy)
    arrays = {measure: zeros.copy() for measure in ds._ARRAY_MEASURES}
    arrays.update({"correct": accuracy, "neural_correct": accuracy, "n_flashes": flashes, "ncf": zeros + 1.0,
                   "non_reversal_share": zeros + np.nan, "n_selections": zeros + 10.0})
    assert accuracy.shape[1] == n_cells
    return arrays


def test_stimulation_gaps_measure_the_pause_between_selections():
    sfreq = 100.0
    phase = np.zeros(1000, dtype=int)
    stimulus = np.zeros(1000, dtype=int)
    # Selection 1 flashes at samples 100, 125, 150 (phase 2 from 100 to 174); selection 2 at 600, 625.
    phase[100:175] = 2
    phase[175:300] = 3
    phase[600:650] = 2
    for onset in (100, 125, 150, 600, 625):
        stimulus[onset:onset + 6] = 1
    pauses = ds.stimulation_gaps(phase, stimulus, sfreq)
    # Last onset 150 -> next first onset 600: 4.5 s, minus the 0.25 s onset asynchrony.
    assert pauses == pytest.approx([4.25])


def test_cell_metrics_and_nested_utility_use_participant_pauses():
    accuracy = np.array([[0.9, 0.8], [0.9, 0.8], [0.7, 0.9], [0.8, 0.8], [0.9, 0.6], [0.6, 0.9]])
    flashes = np.array([[40.0, 20.0]] * 6)
    arrays = _toy_arrays(accuracy, flashes, 2)
    pauses = np.array([2.0, 2.0, 2.0, 6.0, 6.0, 6.0])
    arrays["pause_seconds"] = np.repeat(pauses[:, None], 2, axis=1)
    metrics = ds.cell_metrics(arrays)
    np.testing.assert_allclose(metrics["mean_seconds"], flashes.mean(axis=0) * 0.25 + pauses.mean())
    np.testing.assert_allclose(metrics["utility_bits_per_min"],
                               ds.utility_vector(accuracy.mean(axis=0), flashes.mean(axis=0) * 0.25 + pauses.mean()))
    labels = [f"p{i}" for i in range(6)]
    _, records, _ = ds._nested_core(arrays, arrays, labels, {"P1": np.array([0, 1])}, 3, 0)
    for record in records["P1"]:
        train = record["training"]
        seconds = flashes[train].mean(axis=0) * 0.25 + pauses[train].mean()
        expected = ds.utility_vector(accuracy[train].mean(axis=0), seconds)
        assert record["training_utility"] == pytest.approx(expected.max())


def test_matched_contrast_is_paired_and_unreached_replicates_are_dropped():
    grid = _grid(("P0", 0.5), ("P0", 0.9), ("P1", 0.5), ("P1", 0.9))
    rng = np.random.default_rng(4)
    n = 12
    base = rng.uniform(0.5, 0.8, size=n)
    # P1 is P0 plus exactly 0.1 accuracy for every participant at the same flashes: a paired contrast is 0.1
    # in every replicate. The fastest point is 10 flashes for half the participants and 50 for the other half,
    # so the target 30 (the full-sample start of the curve) is reached only in replicates drawing at least
    # as many fast participants as slow ones.
    fast = np.arange(n) % 2 == 0
    low = np.where(fast, 10.0, 50.0)
    flashes = np.column_stack([low, low + 60, low, low + 60])
    accuracy = np.column_stack([base, base + 0.1, base + 0.1, base + 0.2])
    arrays = _toy_arrays(accuracy, flashes, 4)
    participants = np.array([f"p{i:02d}" for i in range(n)], dtype=object)
    statistic = ds.ConfigStatistic(participants, {"true": arrays, "permuted": arrays}, grid)
    intervals = ds.bootstrap_vector(participants, statistic, statistic.names, n_replicates=200, seed=3)
    contrast = intervals["matched|true|P1-P0|30|accuracy"]
    assert contrast["estimate"] == pytest.approx(0.1)
    assert contrast["ci_low"] == pytest.approx(0.1) and contrast["ci_high"] == pytest.approx(0.1)
    # Count the replicates that reach 30 flashes with cluster_bootstrap's own draws.
    draw = np.random.default_rng(3)
    reached = 0
    for _ in range(200):
        rows = draw.choice(np.arange(n), size=n, replace=True)
        reached += int(flashes[rows, 0].mean() <= 30.0)
    assert 0 < reached < 200
    assert contrast["replicates_used"] == reached == contrast["bootstrap_replicates"]
    marked = ds.mark_reliable({"a": {"b": dict(contrast)}, "c": {"estimate": 0.1, "replicates_used": 199}}, 200)
    assert marked["a"]["b"]["reliable"] is (reached >= 190)
    assert marked["c"]["reliable"] is True


def test_matched_block_agrees_with_interpolate_at_flashes():
    tau = np.array([0.5, 0.7, 0.9, 0.95])
    curve = pd.DataFrame({"tau": tau, "mean_flashes": [25.0, 40.0, 70.0, 95.0]})
    rng = np.random.default_rng(8)
    for metric in ds.MATCHED_METRICS:
        curve[metric] = rng.uniform(0.0, 1.0, len(tau))
    curve["accuracy"] = [0.6, 0.7, 0.85, 0.9]
    metrics = {name: curve[name].to_numpy() for name in curve.columns}
    block = ds._matched_block(metrics, {"P1": np.arange(4)}, pause=3.5)
    reference = ds.interpolate_at_flashes(curve, ds.MATCHED_FLASHES, metrics=list(ds.MATCHED_METRICS), pause=3.5)
    for t, target in enumerate(ds.MATCHED_FLASHES):
        if reference[target] is None:
            assert np.isnan(block[0, t]).all()
            continue
        for m, metric in enumerate(ds.MATCHED_METRICS):
            assert block[0, t, m] == pytest.approx(reference[target][metric])
        # Throughput at a target comes from the interpolated accuracy and that target's seconds.
        seconds = target * 0.25 + 3.5
        accuracy = reference[target]["accuracy"]
        assert reference[target]["utility_bits_per_min"] == pytest.approx(ds.utility_vector(accuracy, seconds)[0])
        assert reference[target]["itr_bits_per_min"] == pytest.approx(ds.itr_vector(accuracy, seconds)[0])


def test_system_speed_join_takes_the_primary_decoder_rows():
    replay = [{"prior_model": m, "beta": b, "flashes_saved": i + b, "extra_lm_driven_errors_per_100_permuted": i * b,
               "lm_driven_errors_per_100_permuted_minus_true": -i}
              for i, m in enumerate(("a", "b", "c", "d")) for b in (0.5, 1.0)]
    copy = []
    for decoder, offset in (("swlda8", 0.0), ("logistic", 100.0)):
        for i, m in enumerate(("a", "b", "c", "d")):
            for b in (0.5, 1.0):
                copy.append({"decoder": decoder, "prior_model": m, "beta": b, "mean_prior_share": offset + i,
                             "reversal_rate": offset + 2 * i + b, "mean_fused_minus_neural_top_p": offset - i})
    result = ds.system_speed(replay, copy, n_replicates=50)
    cells = pd.DataFrame(result["cells"])
    assert len(cells) == 8
    assert cells["mean_prior_share"].max() < 100  # the logistic rows were not joined
    row = cells[(cells["prior_model"] == "c") & (cells["beta"] == 1.0)].iloc[0]
    assert (row["mean_prior_share"], row["reversal_rate"], row["mean_fused_minus_neural_top_p"]) == (2, 5.0, -2)
    assert result["spearman"]["n_cells"] == 8
    with pytest.raises(SystemExit):
        ds.system_speed(replay + [{**replay[0], "prior_model": "z"}], copy, n_replicates=5)


def test_main_refuses_in_an_unpinned_environment_before_computing_or_writing(tmp_path, monkeypatch):
    from authorship import provenance

    output = tmp_path / "dynamic_stopping_digest.json"
    monkeypatch.setattr(provenance, "_installed_version", lambda package: "9.9.9")
    monkeypatch.setattr(sys, "argv", ["dynamic_stopping.py", "--output", str(output)])
    with pytest.raises(SystemExit, match="pinned"):
        ds.main()
    assert not output.exists()


def test_main_accepts_the_override_flag_in_an_unpinned_environment(tmp_path, monkeypatch):
    from authorship import provenance

    monkeypatch.setattr(provenance, "_installed_version", lambda package: "9.9.9")
    monkeypatch.setattr(sys, "argv", ["dynamic_stopping.py", "--allow-unpinned-environment", "--workers", "9"])
    # the guard passes, so the next check (one to four workers) is the one that stops the run
    with pytest.raises(SystemExit, match="1 to 4 worker"):
        ds.main()
