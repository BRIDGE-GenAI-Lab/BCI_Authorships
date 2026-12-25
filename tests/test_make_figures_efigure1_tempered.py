"""Figure S1 (eFigure 1) panel d: the prior share measured against the neural evidence at the
same exponent, drawn beside the series the figure already carried.

The neural contribution fraction is what the panel's axis shows, and it is the complement of the
prior share, so the tempered reference is drawn as one minus the digest's tempered prior share.
The two references are the same quantity at exponent 1, because there the
tempered reference is the neural posterior itself, so the two series must meet at exponent 1.
Every number comes from results/digests/ncf_measurement_digest.json by key path.
"""

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import make_figures as mf  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]
DIGESTS = PROJECT / "results" / "digests"
OUTPUT = PROJECT / "output"
BETAS = [0.25, 0.5, 1.0, 2.0, 4.0]


@pytest.fixture(scope="module")
def measurement():
    path = DIGESTS / "ncf_measurement_digest.json"
    if not path.exists():
        pytest.skip("results/digests/ncf_measurement_digest.json is not present")
    return json.loads(path.read_text())


@pytest.fixture(scope="module")
def calibrated_records():
    """The calibrated series the figure draws, as the stats digest stores it."""
    grid = json.loads((DIGESTS / "stats_digest.json").read_text())[
        "sensitivity"]["fusion_exponent_calibrated"]
    return [{"beta": float(beta), "ncf": {"estimate": block["ncf"]}}
            for beta, block in sorted(grid.items(), key=lambda item: float(item[0]))]


def test_the_tempered_series_is_one_minus_the_digests_tempered_prior_share(measurement,
                                                                           calibrated_records):
    series = mf.tempered_ncf_series(measurement, calibrated_records)
    grid = measurement["logistic"]["fusion_exponent_grid_reference_prior"]
    assert list(series["beta"]) == BETAS
    for beta, estimate, low, high in zip(BETAS, series["estimate"], series["low"],
                                         series["high"]):
        block = grid[f"{beta}"]["prior_share_tempered_participant_mean"]
        assert estimate == pytest.approx(1 - block["estimate"], abs=1e-12)
        assert low == pytest.approx(1 - block["ci_high"], abs=1e-12)  # the complement flips ends
        assert high == pytest.approx(1 - block["ci_low"], abs=1e-12)
        assert low < estimate < high or beta == 1.0
    # the tempered prior shares of the logistic decoder: 0.589, 0.239, 0.086, 0.034, 0.016
    assert [round(1 - value, 3) for value in series["estimate"]] == [
        0.589, 0.239, 0.086, 0.034, 0.016]


def test_the_two_series_meet_at_exponent_one(measurement, calibrated_records):
    series = mf.tempered_ncf_series(measurement, calibrated_records)
    at_one = BETAS.index(1.0)
    assert series["estimate"][at_one] == pytest.approx(series["untempered"][at_one], abs=1e-12)
    assert series["estimate"][at_one] == pytest.approx(0.9143557487099898, abs=1e-9)
    # and they differ everywhere else
    for index, beta in enumerate(BETAS):
        if beta != 1.0:
            assert abs(series["estimate"][index] - series["untempered"][index]) > 0.01


def test_the_untempered_series_is_the_calibrated_series_the_figure_draws(measurement,
                                                                         calibrated_records):
    series = mf.tempered_ncf_series(measurement, calibrated_records)
    assert series["untempered"] == pytest.approx(
        [record["ncf"]["estimate"] for record in calibrated_records], abs=1e-9)


def test_the_helper_refuses_a_series_that_is_not_the_one_drawn(measurement, calibrated_records):
    changed = copy.deepcopy(calibrated_records)
    changed[0]["ncf"]["estimate"] += 0.01
    with pytest.raises(RuntimeError, match="untempered series"):
        mf.tempered_ncf_series(measurement, changed)


def test_the_helper_refuses_references_that_differ_at_exponent_one(measurement,
                                                                    calibrated_records):
    changed = copy.deepcopy(measurement)
    block = changed["logistic"]["fusion_exponent_grid_reference_prior"]["1.0"]
    block["prior_share_tempered_participant_mean"]["estimate"] += 0.02
    with pytest.raises(RuntimeError, match="differ at exponent 1"):
        mf.tempered_ncf_series(changed, calibrated_records)


def test_the_swlda_series_is_in_the_same_block_and_meets_at_exponent_one(measurement):
    """SWLDA's tempered grid is the digest's headline block; it also coincides at exponent 1."""
    assert measurement["headline_decoder"] == "swlda8"
    grid = measurement["headline_block"]["fusion_exponent_grid_reference_prior"]
    block = grid["1.0"]
    assert block["prior_share_tempered_participant_mean"]["estimate"] == pytest.approx(
        block["prior_share_untempered_as_figure_s1"], abs=1e-12)
    assert [round(grid[f"{b}"]["prior_share_tempered_participant_mean"]["estimate"], 3)
            for b in BETAS] == [0.451, 0.192, 0.078, 0.034, 0.018]


# ------------------------------------------------------------------------------- the drawn figure
@pytest.fixture(scope="module")
def efigure1():
    needed = [OUTPUT / "stats_digest.json", OUTPUT / "intermediate" / "attribution.parquet",
              OUTPUT / "intermediate" / "selections.parquet",
              OUTPUT / "intermediate" / "priors.parquet"]
    if any(not path.exists() for path in needed):
        pytest.skip("the analysis outputs eFigure 1 is built from have not been written")
    captured = {}
    original = mf.save
    mf.save = lambda fig, path: captured.setdefault("fig", fig)
    try:
        mf.apply_style()
        digest, attribution = mf.load()
        try:
            mf.efigure1(digest, attribution)
        except RuntimeError as error:
            if "recomputed" in str(error):
                pytest.skip("eFigure 1 recomputes its grid and this environment's numerics do "
                            "not reproduce the stored digest; run it in the pinned environment")
            raise
    finally:
        mf.save = original
    fig = captured["fig"]
    fig.canvas.draw()
    yield fig
    plt.close(fig)


def _panel_d(fig):
    (axes,) = [a for a in fig.axes if a.get_ylabel() == "Neural contribution fraction"
               and a.get_ylim()[0] < 0.1]
    return axes


def test_panel_d_draws_both_series_and_they_meet_at_exponent_one(efigure1, measurement):
    ax = _panel_d(efigure1)
    # the series are the five-point lines; the two-point dashed line is the marker of the
    # main analysis's exponent (an axvline) every panel carries
    dashed = [line for line in ax.get_lines()
              if len(line.get_xdata()) == 5 and line.get_linestyle() == "--"]
    (tempered,) = dashed
    reported = [line for line in ax.get_lines() if line.get_linestyle() == "-"
                and len(line.get_xdata()) == 5]
    (reported,) = reported
    assert list(tempered.get_xdata()) == BETAS and list(reported.get_xdata()) == BETAS
    at_one = BETAS.index(1.0)
    assert tempered.get_ydata()[at_one] == pytest.approx(reported.get_ydata()[at_one], abs=1e-9)
    grid = measurement["logistic"]["fusion_exponent_grid_reference_prior"]
    assert list(tempered.get_ydata()) == pytest.approx(
        [1 - grid[f"{b}"]["prior_share_tempered_participant_mean"]["estimate"] for b in BETAS],
        abs=1e-12)
    assert list(reported.get_ydata()) == pytest.approx(
        [1 - grid[f"{b}"]["prior_share_untempered_as_figure_s1"] for b in BETAS], abs=1e-9)


def test_panel_d_has_a_legend_naming_both_references(efigure1):
    ax = _panel_d(efigure1)
    legend = ax.get_legend()
    assert legend is not None
    labels = [text.get_text().replace("\n", " ") for text in legend.get_texts()]
    assert labels == [
        "Measured against the neural posterior at exponent 1 (as reported)",
        "Measured against the neural evidence at the same exponent",
    ]


def test_every_other_element_of_the_figure_is_still_there(efigure1):
    fig = efigure1
    assert len(fig.axes) == 4
    ylabels = sorted(a.get_ylabel() for a in fig.axes)
    assert ylabels == ["Corrected selections (%)", "Corrected selections (%)",
                       "Neural contribution fraction", "Neural contribution fraction"]
    # the three other panels carry no legend and no dashed series
    for axes in fig.axes:
        if axes is _panel_d(fig):
            continue
        assert axes.get_legend() is None
        assert not [line for line in axes.get_lines()
                    if len(line.get_xdata()) == 5 and line.get_linestyle() == "--"]
    # exponent 1 is marked as the main analysis in every panel, and the axis label is unchanged
    for axes in fig.axes:
        assert [label.get_text() for label in axes.get_xticklabels()] == [
            "0.25", "0.5", "1\n(main analysis)", "2", "4"]
    assert all(a.get_xlabel() == "Fusion exponent on neural evidence (beta)" for a in fig.axes)
    assert np.isclose(_panel_d(fig).get_xlim()[0], 0.20) and np.isclose(
        _panel_d(fig).get_xlim()[1], 5.0)
