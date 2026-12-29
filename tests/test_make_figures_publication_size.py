"""Figure 1 and Figure 3 at the size the journal actually prints them.

A figure drawn wider than the journal's 183 mm double column is scaled down on reproduction,
taking every glyph with it, which can push the smallest type under the 5-7 pt band Nature
Portfolio asks for at final size. These checks keep the canvas and type size inside that band.

The measurement: save() exports with bbox_inches="tight", so
the declared figsize is not the published size: what ships is the tight bounding box of what was
actually drawn, plus save()'s own 0.08 inch pad on each side. Everything below is taken from
that, and cross-checked against the committed PNG's own pixel dimensions at its 600 dpi.

Figure 4 is covered by the same checks.
"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from matplotlib.text import Text  # noqa: E402

import make_figures  # noqa: E402
from make_figures import apply_style, figure1, figure2, figure3, figure4  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]
DIGEST = PROJECT / "output" / "stats_digest.json"
FIGURES = PROJECT / "results" / "figures"  # the committed figures; output/ is not in the repository
ATTRIBUTION = PROJECT / "output" / "intermediate" / "attribution.parquet"

MM_PER_INCH = 25.4
SAVE_PAD_IN = 0.08          # what figure_kit.save passes as pad_inches
DOUBLE_COLUMN_MM = 183.0    # Nature Portfolio's full double-column width
FIGURE_MAX_WIDTH_MM = 180.0  # the budget every main-text figure is held to
SIZED_FIGURES = ["Figure1", "Figure2", "Figure3", "Figure4"]
FINAL_SIZE_FLOOR_PT = 5.0   # and the smallest type it accepts at final size
# The margin this file exists to hold. Not a journal number: the floor above is. 183 mm is the
# widest a double-column figure is printed, so a figure that only just clears 5 pt there has no
# room left if it is placed any narrower, and none of these two figures' hand-placed text can be
# re-tuned cheaply. Half a point of headroom is what the re-layout bought, and asserting it
# means a later canvas change fails here while there is still slack to absorb it, rather than
# passing silently on the way under the floor.
REQUIRED_MARGIN_PT = 0.5


def _undrawn_tick_labels(fig):
    """Tick labels matplotlib keeps but does not draw, because the tick is outside the view.

    They carry stale positions and put no ink on the page, so counting them would let a
    phantom 10 pt label vouch for a figure whose real smallest type is 6 pt.
    """
    dead = set()
    for axes in fig.axes:
        for axis in (axes.xaxis, axes.yaxis):
            low, high = sorted(axis.get_view_interval())
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if not low <= tick.get_loc() <= high:
                    dead.update({id(tick.label1), id(tick.label2)})
    return dead


def _measure(fig):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    tight = fig.get_tightbbox(renderer)
    dead = _undrawn_tick_labels(fig)
    sizes = [
        float(text.get_fontsize())
        for text in fig.findobj(Text)
        if text.get_visible() and text.get_text().strip() and id(text) not in dead
    ]
    width_mm = (tight.width + 2 * SAVE_PAD_IN) * MM_PER_INCH
    return {
        "width_mm": width_mm,
        "smallest_pt": min(sizes),
        # What the smallest type measures on the page once the figure is laid into a full
        # double column. Above 1.0 the figure is being enlarged, below it, shrunk.
        "smallest_pt_at_final_size": min(sizes) * DOUBLE_COLUMN_MM / width_mm,
    }


@pytest.fixture(scope="module")
def measured():
    if not DIGEST.exists():
        pytest.skip("run_stats has not written output/stats_digest.json")
    digest = json.loads(DIGEST.read_text())
    captured = {}

    def capture(fig, path_no_ext, dpi=600):
        captured[Path(path_no_ext).name] = _measure(fig)
        plt.close(fig)
        return f"{path_no_ext}.png"

    original = make_figures.save
    make_figures.save = capture
    try:
        # figure3 and figure4 do not call apply_style themselves; in the pipeline figure1 has
        # already done it, and without it every rc-driven size here would be matplotlib's 10 pt
        # default.
        apply_style()
        figure1(digest)
        if ATTRIBUTION.exists():
            import pandas as pd

            figure2(digest, pd.read_parquet(ATTRIBUTION))
        figure3(digest)
        figure4(digest)
    finally:
        make_figures.save = original
    return captured


@pytest.mark.parametrize("figure", SIZED_FIGURES)
def test_the_rendered_figure_fits_the_double_column_it_is_printed_in(measured, figure):
    if figure not in measured:
        pytest.skip(f"{figure} needs output/intermediate/attribution.parquet")
    width = measured[figure]["width_mm"]
    assert width <= DOUBLE_COLUMN_MM, (
        f"{figure} renders {width:.1f} mm wide, past the {DOUBLE_COLUMN_MM:.0f} mm double "
        "column, so the journal will scale it down and take every glyph on it with it"
    )


@pytest.mark.parametrize("figure", SIZED_FIGURES)
def test_every_main_text_figure_is_no_wider_than_180_mm(measured, figure):
    """Each is exported at its own tight bounding box plus the save pad. The box is the union of
    the axes and the ink, so a strip of empty axes on one side, or a note or label hanging off
    the other, adds to the width without adding anything to look at (Figure 1's 6.9 in
    schematic axes, Figure 2's one-line panel b note, Figure 4's panel d annotation)."""
    if figure not in measured:
        pytest.skip(f"{figure} needs output/intermediate/attribution.parquet")
    width = measured[figure]["width_mm"]
    assert width <= FIGURE_MAX_WIDTH_MM, (
        f"{figure} renders {width:.1f} mm wide, over the {FIGURE_MAX_WIDTH_MM:.0f} mm budget"
    )


@pytest.mark.parametrize("figure", SIZED_FIGURES)
def test_the_smallest_type_clears_the_final_size_floor_with_margin(measured, figure):
    if figure not in measured:
        pytest.skip(f"{figure} needs output/intermediate/attribution.parquet")
    final = measured[figure]["smallest_pt_at_final_size"]
    assert final >= FINAL_SIZE_FLOOR_PT + REQUIRED_MARGIN_PT, (
        f"{figure}'s smallest type measures {final:.2f} pt once the figure is laid into a "
        f"{DOUBLE_COLUMN_MM:.0f} mm column, which leaves under {REQUIRED_MARGIN_PT} pt over the "
        f"{FINAL_SIZE_FLOOR_PT:.0f} pt final-size floor. Widen no further; bring the canvas in "
        "or lift the type."
    )


@pytest.mark.parametrize("figure", ["Figure1", "Figure3", "Figure4"])
def test_the_committed_png_is_the_width_this_code_renders(measured, figure):
    """The figure in results/figures is the artifact that gets published, not the one this
    process just drew. If they have drifted apart, the measurements above are about a file
    nobody is going to publish."""
    png = FIGURES / f"{figure}.png"
    if not png.exists():
        pytest.skip(f"{png.name} has not been rendered")
    from PIL import Image

    with Image.open(png) as image:
        dpi = image.info.get("dpi", (600, 600))[0] or 600
        committed_mm = image.size[0] / dpi * MM_PER_INCH
    assert committed_mm == pytest.approx(measured[figure]["width_mm"], abs=0.5), (
        f"the committed {png.name} is {committed_mm:.1f} mm wide but this code now renders "
        f"{measured[figure]['width_mm']:.1f} mm; re-run scripts/make_figures.py"
    )


@pytest.fixture(scope="module")
def figure1_live():
    """Figure 1's own Figure object, left open (not swapped for a captured measurement dict
    and closed) so its patches and text artists can be inspected directly."""
    if not DIGEST.exists():
        pytest.skip("run_stats has not written output/stats_digest.json")
    digest = json.loads(DIGEST.read_text())
    captured = {}

    def capture(fig, path_no_ext, dpi=600):
        captured["fig"] = fig
        return f"{path_no_ext}.png"

    original = make_figures.save
    make_figures.save = capture
    try:
        apply_style()
        figure1(digest)
    finally:
        make_figures.save = original
    fig = captured["fig"]
    fig.canvas.draw()
    yield fig
    plt.close(fig)


BOX_REQUIRED_CLEARANCE_PT = 1.0  # minimum clearance between text and its box


def _panel_d_axes(fig):
    """Panel d's estimate axis: the only inset in Figure 1 with no y ticks and a percentage
    x axis, which is enough to name it without reaching back into figure1()'s coordinates.

    Figure 1's insets are children of its schematic axis, not of the figure, so they are in
    `child_axes` and never appear in `fig.axes`.
    """
    found = [
        axes for axes in fig.axes[0].child_axes
        if not len(axes.get_yticks())
        and [label.get_text() for label in axes.get_xticklabels()][:1] == ["0%"]
    ]
    assert len(found) == 1, f"expected 1 panel d estimate axis, found {len(found)}"
    return found[0]


def test_panel_d_draws_both_co_primary_estimates_as_points_with_intervals(figure1_live):
    """Panel d is a chart, not styled text: one dot (or, for the 21-model ladder range, one open
    circle) and one interval bar per row on a shared percentage axis, three rows per
    co-primary measure: the logistic
    decoder's full-cohort estimate, the rebuilt online classifier's, and the range across the
    full neural ladder. This asserts the marks themselves exist - 6 dots, 6
    error bars, every interval bracketing its own estimate - so a future edit cannot quietly
    return the panel to text, or drop one of the three widths of evidence back to two.
    """
    d_axis = _panel_d_axes(figure1_live)

    # The range rows are drawn with the same "o" marker as the two decoder rows,
    # open rather than filled (see figure1()'s panel d loop), so this counts marker shape,
    # not fill: all 6 rows use a circle.
    dots = [line for line in d_axis.lines if line.get_marker() == "o"]
    assert len(dots) == 6, f"expected panel d's 6 estimate dots, found {len(dots)}"

    # errorbar() draws its bars as a LineCollection per container, one container per call.
    intervals = []
    for container in d_axis.containers:
        (estimate_x,), (_,) = container[0].get_data()
        segments = container.lines[2][0].get_segments()[0]
        intervals.append((float(segments[0][0]), float(estimate_x), float(segments[1][0])))
    assert len(intervals) == 6, f"expected 6 interval bars in panel d, found {len(intervals)}"
    for low, estimate, high in intervals:
        assert low < estimate < high, (
            f"panel d drew an interval [{low:.2f}, {high:.2f}] that does not bracket its own "
            f"estimate {estimate:.2f}; the complement's interval ends have to be swapped"
        )
    assert max(high for _, _, high in intervals) <= d_axis.get_xlim()[1], (
        "panel d's widest interval runs past its own axis, so the whisker is clipped"
    )


def test_the_panel_c_card_border_is_not_clipped_at_the_axes_edge(figure1_live):
    """The view translation puts the card's right edge on the axes boundary, where a clipped
    border loses its outer half and draws thinner than the other three. The card is the one box
    that reaches the boundary, so its border is drawn unclipped."""
    ax = figure1_live.axes[0]
    renderer = figure1_live.canvas.get_renderer()
    axes_right = ax.get_window_extent(renderer).x1
    edge = [
        patch for patch in ax.patches
        if isinstance(patch, FancyBboxPatch)
        and abs(patch.get_window_extent(renderer).x1 - axes_right) < 3.0
    ]
    assert len(edge) == 1, f"expected the panel c card on the axes boundary, found {len(edge)}"
    assert edge[0].get_clip_on() is False


def test_panel_d_draws_the_two_decoder_rows_at_equal_weight(figure1_live):
    """The logistic decoder's row and the rebuilt online classifier's row carry the same type,
    colour, dot, interval and printed value: neither is the one the panel leads with."""
    ax = figure1_live.axes[0]
    d_axis = _panel_d_axes(figure1_live)
    logistic = [t for t in ax.texts if t.get_text().startswith("Logistic\n")]  # the range over 21 models names the same decoder in small grey type
    rebuilt = [t for t in ax.texts if t.get_text().startswith("SWLDA")]
    assert len(logistic) == len(rebuilt) == 2
    for one, other in zip(logistic, rebuilt):
        assert one.get_fontsize() == other.get_fontsize()
        assert one.get_fontweight() == other.get_fontweight() == "bold"
        assert one.get_color() == other.get_color()
    dots = [line for line in d_axis.lines if line.get_marker() == "o"]
    containers = d_axis.containers
    for first, second in ((0, 1), (3, 4)):
        assert dots[first].get_markersize() == dots[second].get_markersize()
        assert dots[first].get_color() == dots[second].get_color()
        assert (containers[first].lines[2][0].get_linewidth()
                == containers[second].lines[2][0].get_linewidth())
    # the printed values (the percentages) of the two rows share one size and weight
    values = {}
    for text in ax.texts:
        if text.get_text().endswith("%") and text.get_text()[:-1].replace(".", "").isdigit():
            values.setdefault((text.get_fontsize(), text.get_fontweight()), []).append(text)
    sizes = sorted(size for size, _ in values)
    assert 9.6 in sizes and len(values[(9.6, "bold")]) == 4, (
        "expected the four decoder rows' values at one size, bold"
    )


def test_panel_d_row_text_clears_the_marks_it_labels(figure1_live):
    """Each panel d row carries three hand-placed pieces of text in the schematic's own 0-1
    space - the row's own label, its headline percentage, and its interval - positioned by
    one row-centre number each, while the dot they belong to is placed inside an inset axis.
    Those two coordinate systems are only kept in register by arithmetic in figure1(), and
    every number in the row is interpolated from the digest, so a stats rerun changes the
    text's width but not its anchor. This measures the actual gap between a row's own text and
    the axis it sits beside, in points, rather than trusting that arithmetic.
    """
    ax = figure1_live.axes[0]
    renderer = figure1_live.canvas.get_renderer()
    dpi = figure1_live.dpi
    d_axis = _panel_d_axes(figure1_live)
    axis_bbox = d_axis.get_window_extent(renderer)

    # The row text is what sits at the estimate axis's own height but outside it: three pieces
    # per row (name, percentage, interval) for each of the 6 rows of panel d, one heading per
    # measure (2), plus the panel letter, which sits above the top row's own height
    # and is measured here for the same reason the rows are.
    beside = []
    for text in ax.texts:
        if not text.get_visible() or not text.get_text().strip():
            continue
        bbox = text.get_window_extent(renderer)
        mid_y = (bbox.y0 + bbox.y1) / 2
        if axis_bbox.y0 <= mid_y <= axis_bbox.y1:
            beside.append((text, bbox))
    assert len(beside) == 21, (
        f"expected panel d's 18 row texts (3 per row x 6 rows), 2 measure headings and its "
        f"panel letter beside the estimate axis, found {len(beside)}: "
        + ", ".join(repr(text.get_text()) for text, _ in beside)
    )

    for text, bbox in beside:
        if bbox.x1 <= axis_bbox.x0:
            clearance_pt = (axis_bbox.x0 - bbox.x1) / dpi * 72
        elif bbox.x0 >= axis_bbox.x1:
            clearance_pt = (bbox.x0 - axis_bbox.x1) / dpi * 72
        else:
            clearance_pt = -1.0
        assert clearance_pt >= BOX_REQUIRED_CLEARANCE_PT, (
            f"panel d's {text.get_text()!r} clears the estimate axis by {clearance_pt:.2f} pt, "
            f"under the {BOX_REQUIRED_CLEARANCE_PT} pt this test requires; move the row's own "
            "x anchor in figure1(), or narrow the axis"
        )


def test_every_figure_1_box_contains_the_text_it_encloses(figure1_live):
    """Figure 1 draws its prose inside hand-sized boxes, while the text inside them is
    interpolated and wrapped at render time, so a fixed box height can leave a last line
    outside its own border. This measures all four edges of every box in the schematic.
    """
    ax = figure1_live.axes[0]
    renderer = figure1_live.canvas.get_renderer()
    dpi = figure1_live.dpi

    boxes = [
        patch for patch in ax.patches
        if isinstance(patch, FancyBboxPatch)
        and patch.get_window_extent(renderer).width > 20
        and patch.get_window_extent(renderer).height > 20
    ]
    assert boxes, "found no boxes in Figure 1's schematic axis"

    for box in boxes:
        box_bbox = box.get_window_extent(renderer)
        for text in ax.texts:
            if not text.get_visible() or not text.get_text().strip():
                continue
            bbox = text.get_window_extent(renderer)
            centre = ((bbox.x0 + bbox.x1) / 2, (bbox.y0 + bbox.y1) / 2)
            if not (box_bbox.x0 <= centre[0] <= box_bbox.x1
                    and box_bbox.y0 <= centre[1] <= box_bbox.y1):
                continue  # this text belongs to a different box
            clearance_pt = min(
                bbox.x0 - box_bbox.x0, box_bbox.x1 - bbox.x1,
                bbox.y0 - box_bbox.y0, box_bbox.y1 - bbox.y1,
            ) / dpi * 72
            assert clearance_pt >= BOX_REQUIRED_CLEARANCE_PT, (
                f"{text.get_text()!r} clears its own box border by {clearance_pt:.2f} pt, under "
                f"the {BOX_REQUIRED_CLEARANCE_PT} pt this test requires; give the box more room "
                "or narrow the character budget of the _flow call that wrote the text"
            )


def test_no_stale_raw_basis_or_already_emitted_wording(figure1_live):
    """Panel e's closed-loop and parameter-count cards use the calibrated basis the rest of the
    figure and its own footer declare, and the panel a context-tile label avoids "characters
    already emitted" wording, which would describe the emitted-context arm rather than the
    oracle-context arm this figure's primary analysis plots. Both are easy to reintroduce on a
    future card edit or digest-key rename, and neither is caught by the clearance or width
    tests above.
    """
    texts = " ".join(
        text.get_text() for text in figure1_live.axes[0].texts
        if text.get_visible() and text.get_text().strip()
    )
    assert "already emitted" not in texts
    assert "under raw, uncalibrated fusion" not in texts
    assert "log parameters, raw fusion" not in texts


