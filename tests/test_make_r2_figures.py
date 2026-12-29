"""Figures 5 and 6 and Supplementary Figures S7 to S10: size, type, fonts, panel letters, units, plain
names, colour, and that every plotted number is the digest's own.

The checks mirror tests/test_make_figures_publication_size.py. The figures are drawn from the
digests under results/digests/ only, so nothing here needs the raw recordings, and every figure
renders in a few seconds on any machine with matplotlib.

What is asserted, and why it is asserted rather than eyeballed:

* width at most 180 mm and height at most 247 mm, measured the way the kit's save() exports (the
  tight bounding box plus its 0.08 inch pad), and checked against the written PNG's pixels;
* every piece of text between 5.5 and 7.2 pt, except the bold single-letter panel labels (at
  most 9.5 pt); strokes at most 1 pt;
* TrueType fonts embedded in the PDF, no Type 3 fonts, 600 dpi PNG;
* every panel letter present;
* every Figure 5 axis label carries its unit;
* no arm code or analysis key as a label, no en or em dash;
* every plotted value is read from the digest (mutating the digest moves the mark);
* the colours drawn keep 3:1 against white (marks) or 4.5:1 (text) and stay apart from each
  other, the same way the study's other figures are held.
"""

import copy
import itertools
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.text import Text  # noqa: E402

import make_r2_figures as r2  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]
DIGEST_DIR = PROJECT / "results" / "digests"
NEEDED = tuple(f"{name}_digest.json" for name in (
    "decoder_ladder", "decoder_validity", "dynamic_stopping", "source_ledger", "natural_experiments", "information_account",
    "reconstruction_validity", "evidence_matched_fidelity", "archived_choice", "ncf_identifiability"))

MM_PER_INCH = 25.4
SAVE_PAD_IN = 0.08
MAX_WIDTH_MM = 180.0
MAX_HEIGHT_MM = 247.0
TEXT_FLOOR_PT = 5.5     # Nature Portfolio's floor is 5 pt; half a point of headroom
TEXT_CEILING_PT = 7.2   # and its ceiling is 7 pt
LETTER_CEILING_PT = 9.5
MAX_STROKE_PT = 1.0

DRAWERS = {"Figure5": r2.figure5, "Figure6": r2.figure6, "eFigure7": r2.figure_s7, "eFigure8": r2.figure_s8,
           "eFigure9": r2.figure_s9, "eFigure10": r2.figure_s10}
LETTERS = {"Figure5": "ab", "Figure6": "ab", "eFigure7": "abc", "eFigure8": "abcdefg", "eFigure9": "", "eFigure10": "ab"}


@pytest.fixture(autouse=True)
def _house_style():
    """Measure and draw inside the figures' own style: a generic font family resolves when text
    is measured, so outside it the same text is laid out in the default font."""
    with r2.house_style():
        yield


@pytest.fixture(scope="module")
def digests():
    missing = [n for n in NEEDED if not (DIGEST_DIR / n).exists()]
    if missing:
        pytest.skip(f"digests not present: {missing}")
    return r2.load_digests()


def _draw(name, digests, monkeypatch=None, **options):
    """Draw one figure and hand back its Figure object instead of writing files."""
    captured = {}

    def capture(fig, path_no_ext, dpi=600):
        captured["fig"] = fig
        return f"{path_no_ext}.png"

    original = r2.save
    r2.save = capture
    try:
        DRAWERS[name](digests, "unused", **options)
    finally:
        r2.save = original
    return captured["fig"]


@pytest.fixture(scope="module")
def figures(digests):
    with r2.house_style():
        drawn = {name: _draw(name, digests) for name in DRAWERS}
        for fig in drawn.values():
            fig.canvas.draw()
    yield drawn
    for fig in drawn.values():
        plt.close(fig)


def _tight_mm(fig):
    """The exported size: the tight bounding box measured at the 600 dpi the files are written
    at (text extents shift a little with resolution), plus the kit's own save pad."""
    previous = fig.dpi
    fig.set_dpi(600)
    try:
        fig.canvas.draw()
        box = fig.get_tightbbox(fig.canvas.get_renderer())
    finally:
        fig.set_dpi(previous)
    return ((box.width + 2 * SAVE_PAD_IN) * MM_PER_INCH,
            (box.height + 2 * SAVE_PAD_IN) * MM_PER_INCH)


def _visible_texts(fig):
    return [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]


def _undrawn_tick_labels(fig):
    dead = set()
    for axes in fig.axes:
        for axis in (axes.xaxis, axes.yaxis):
            low, high = sorted(axis.get_view_interval())
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if not low <= tick.get_loc() <= high:
                    dead.update({id(tick.label1), id(tick.label2)})
    return dead


def _letter_texts(fig):
    return [t for t in _visible_texts(fig)
            if re.fullmatch(r"[a-z]", t.get_text()) and t.get_fontweight() in ("bold", 700)
            and t.get_fontsize() > 8]


# ----------------------------------------------------------------------------- size and type
@pytest.mark.parametrize("name", list(DRAWERS))
def test_the_figure_fits_the_double_column_and_the_page(figures, name):
    width, height = _tight_mm(figures[name])
    assert width <= MAX_WIDTH_MM, f"{name} renders {width:.1f} mm wide, over {MAX_WIDTH_MM} mm"
    assert height <= MAX_HEIGHT_MM, f"{name} renders {height:.1f} mm tall, over {MAX_HEIGHT_MM} mm"


@pytest.mark.parametrize("name", list(DRAWERS))
def test_every_piece_of_text_sits_inside_the_journal_size_band(figures, name):
    dead = _undrawn_tick_labels(figures[name])
    letters = set(map(id, _letter_texts(figures[name])))
    for text in _visible_texts(figures[name]):
        if id(text) in dead:
            continue
        size = float(text.get_fontsize())
        if id(text) in letters:
            assert size <= LETTER_CEILING_PT, f"panel letter {text.get_text()!r} is {size} pt"
            continue
        assert TEXT_FLOOR_PT <= size <= TEXT_CEILING_PT, (
            f"{name}: {text.get_text()!r} is {size:.2f} pt, outside "
            f"{TEXT_FLOOR_PT} to {TEXT_CEILING_PT} pt"
        )


@pytest.mark.parametrize("name", list(DRAWERS))
def test_no_stroke_is_thicker_than_one_point(figures, name):
    fig = figures[name]
    for axes in fig.axes:
        for spine in axes.spines.values():
            assert spine.get_linewidth() <= MAX_STROKE_PT
        for line in axes.get_lines():
            assert line.get_linewidth() <= MAX_STROKE_PT, f"{name}: line width {line.get_linewidth()}"
            assert line.get_markeredgewidth() <= MAX_STROKE_PT
        for collection in axes.collections:
            widths = np.atleast_1d(collection.get_linewidths())
            assert (widths <= MAX_STROKE_PT).all()
    for legend in fig.legends:
        for handle in legend.get_lines():
            assert handle.get_linewidth() <= MAX_STROKE_PT


@pytest.mark.parametrize("name", list(DRAWERS))
def test_every_panel_letter_is_present(figures, name):
    found = sorted(t.get_text() for t in _letter_texts(figures[name]))
    assert found == sorted(LETTERS[name]), f"{name} carries panel letters {found}"


# ---------------------------------------------------------------------------- written files
@pytest.fixture(scope="module")
def written(digests, tmp_path_factory):
    folder = tmp_path_factory.mktemp("r2_figures")
    paths = {}
    for name, draw in DRAWERS.items():
        draw(digests, folder / name)
        paths[name] = folder / name
    return paths


@pytest.mark.parametrize("name", list(DRAWERS))
def test_the_pdf_embeds_truetype_fonts_and_no_type3(written, name):
    data = Path(f"{written[name]}.pdf").read_bytes()
    assert b"/Type3" not in data, f"{name}.pdf carries a Type 3 font"
    assert b"/FontFile2" in data, f"{name}.pdf embeds no TrueType font file"
    assert b"/FontFile3" not in data and b"/FontFile " not in data


@pytest.mark.parametrize("name", list(DRAWERS))
def test_the_png_is_600_dpi_and_the_width_the_code_renders(written, figures, name):
    from PIL import Image

    with Image.open(f"{written[name]}.png") as image:
        dpi = image.info["dpi"][0]
        width_mm = image.size[0] / dpi * MM_PER_INCH
    assert dpi == pytest.approx(600, abs=1)
    assert width_mm <= MAX_WIDTH_MM
    assert width_mm == pytest.approx(_tight_mm(figures[name])[0], abs=0.5)


# ------------------------------------------------------------------------------ Figure 5 text
UNIT = re.compile(r"\(%\)|\(s\)|% of|flashes|\(%$|selections")


def _axis_labels(fig):
    labels = []
    for axes in fig.axes:
        for text in (axes.get_xlabel(), axes.get_ylabel()):
            if text.strip():
                labels.append(text.replace("\n", " "))
    return labels


def test_figure_5_axis_labels_carry_their_units(figures):
    labels = _axis_labels(figures["Figure5"])
    assert labels
    for label in labels:
        assert UNIT.search(label), f"Figure 5 axis label {label!r} states no unit"
    assert "Accuracy (%)" in labels
    assert "Neural-only accuracy (%)" in labels


def test_figure_5_has_no_title_text_inside_the_artwork(figures):
    for axes in figures["Figure5"].axes:
        assert not axes.get_title(loc="center").strip()


CODE = re.compile(r"\bP(0|1|1a|2|3|4|5|6|7|8)v?\b|swlda8|swlda16|xdawn_riemann|ngram5|logistic\b"
                  r"|eegnet|_digest|calibrated_|Qwen/")


@pytest.mark.parametrize("name", list(DRAWERS))
def test_no_arm_code_or_analysis_key_is_a_label(figures, name):
    for text in _visible_texts(figures[name]):
        assert not CODE.search(text.get_text()), (
            f"{name} shows an analysis key or arm code: {text.get_text()!r}")


@pytest.mark.parametrize("name", list(DRAWERS))
def test_no_en_or_em_dash_in_the_artwork(figures, name):
    for text in _visible_texts(figures[name]):
        assert "–" not in text.get_text() and "—" not in text.get_text(), (
            f"{name}: {text.get_text()!r}")


def test_every_decoder_in_the_digest_has_a_plain_name(digests):
    for decoder in digests["ladder"]["decoders"]:
        assert decoder in r2.DECODER_NAME
    assert len(set(r2.DECODER_NAME.values())) == len(r2.DECODER_NAME), "two decoders share a plain name"


# --------------------------------------------------------------- values come from the digests
def _axes_with_ylabel(fig, fragment):
    found = [a for a in fig.axes if fragment in a.get_ylabel().replace("\n", " ")]
    assert found, f"no axes with a y label containing {fragment!r}"
    return found


def _errorbar_points(axes):
    points = []
    for container in axes.containers:
        x, y = (np.asarray(v, dtype=float) for v in container[0].get_data())
        segments = container.lines[2][0].get_segments()[0]
        points.append((float(x[0]), float(y[0]), float(segments[0][1]), float(segments[1][1])))
    return points


@pytest.mark.parametrize("measure,fragment", [
    ("phantom_agreement", "Corrected"),
    ("prior_capture", "Overturned"),
    ("prior_share", "Prior share"),
    ("rescue_rate", "Correction rate"),
    ("capture_rate", "Overturn rate"),
])
def test_panel_a_plots_the_ladder_digests_own_estimates(figures, digests, measure, fragment):
    (axes,) = _axes_with_ylabel(figures["Figure5"], fragment)
    reference = digests["ladder"]["reference_prior"]
    assert reference == "Qwen/Qwen2.5-32B"
    points = _errorbar_points(axes)
    assert len(points) == len(r2.DECODER_ORDER) == 6
    for decoder, (x, y, low, high) in zip(r2.DECODER_ORDER, points):
        block = digests["ladder"]["by_decoder"][decoder]["strata"]["full"]["reference_prior"]
        assert x == pytest.approx(100 * block["neural_correct"]["estimate"])
        assert y == pytest.approx(100 * block[measure]["estimate"])
        assert low == pytest.approx(100 * block[measure]["ci_low"])
        assert high == pytest.approx(100 * block[measure]["ci_high"])


def test_panel_a_draws_the_archived_online_accuracy_as_a_vertical_reference(figures, digests):
    online = digests["validity"]["accuracy_agreement"]["by_stratum"]["all"]["entries"]["online"][
        "accuracy_participant_weighted"]
    for fragment in ("Corrected", "Correction rate"):
        (axes,) = _axes_with_ylabel(figures["Figure5"], fragment)
        vertical = [line for line in axes.get_lines()
                    if len(set(np.asarray(line.get_xdata(), dtype=float))) == 1
                    and len(line.get_xdata()) == 2]
        assert any(abs(line.get_xdata()[0] - 100 * online["estimate"]) < 1e-9
                   for line in vertical), f"no online-accuracy line in the {fragment} axes"


def test_panel_b_reports_the_archive_check_with_the_lag_and_the_recorded_cap(figures, digests):
    texts = " ".join(t.get_text() for t in _visible_texts(figures["Figure5"]))
    archive = digests["dynamic"]["archive_validation"]
    assert archive["recorded_cap_flashes"] == 127
    assert "recorded cap 127 flashes" in texts
    assert f"{archive['decision_lag_flashes']}-flash decision lag" in texts
    assert "Replay with" in texts and "3-flash lag" in texts
    weighted = archive["participant_weighted"]
    assert f"{100 * weighted['simulated_cap_share']['estimate']:.1f}%" in texts
    assert f"{100 * weighted['archived_dyn_cap_share']['estimate']:.1f}%" in texts


def test_panel_b_static_rows_are_the_digests_cells(digests):
    rows = r2.static_agreement_rows(digests["validity"])
    by_cell = digests["validity"]["swlda_fidelity"]["variants"]["swlda8"]["static"]["by_cell"]
    assert len(rows) == 6
    for row, cell in zip(rows, r2.STATIC_CELLS + ("all_static",)):
        block = by_cell[cell]["static_rule_agreement_selection_weighted"]
        assert row[1] == pytest.approx(100 * block["estimate"])
        assert row[2] <= row[1] <= row[3]
        assert row[4] == pytest.approx(100 * by_cell[cell]["expected_agreement_independent"])


def test_a_changed_digest_value_moves_the_mark(digests):
    """Nothing is typed into the figure: shift one digest number and the plotted point moves."""
    changed = copy.deepcopy(digests)
    block = changed["ladder"]["by_decoder"]["swlda8"]["strata"]["full"]["reference_prior"]
    block["phantom_agreement"]["estimate"] += 0.01
    block["phantom_agreement"]["ci_high"] += 0.01
    fig = _draw("Figure5", changed)
    fig.canvas.draw()
    (axes,) = _axes_with_ylabel(fig, "Corrected")
    swlda = _errorbar_points(axes)[r2.DECODER_ORDER.index("swlda8")]
    original = digests["ladder"]["by_decoder"]["swlda8"]["strata"]["full"]["reference_prior"]
    assert swlda[1] == pytest.approx(100 * (original["phantom_agreement"]["estimate"] + 0.01))
    plt.close(fig)


# ------------------------------------------------------------------------------------ colour
def _luminance(hexcode):
    r, g, b = (int(hexcode[i:i + 2], 16) / 255 for i in (1, 3, 5))
    r, g, b = (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in (r, g, b))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _contrast(one, two="#FFFFFF"):
    hi, lo = sorted((_luminance(one), _luminance(two)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


MARK_COLOURS = {"KEY": r2.KEY, "ACCENT3": r2.ACCENT3, "INK": r2.INK, "MUTED": r2.MUTED, "SHARED": r2.SHARED}


@pytest.mark.parametrize("name,colour", sorted(MARK_COLOURS.items()))
def test_every_mark_colour_keeps_three_to_one_against_white(name, colour):
    assert _contrast(colour) >= 3.0, f"{name} {colour} is {_contrast(colour):.2f}:1 on white"


@pytest.mark.parametrize("colour", [r2.KEY, r2.ACCENT3, r2.INK, r2.MUTED])
def test_every_text_colour_keeps_four_and_a_half_to_one_against_white(colour):
    assert _contrast(colour) >= 4.5, f"{colour} is {_contrast(colour):.2f}:1 on white"


def _ciede2000_reference():
    """The study's own colour-difference implementation, read from the palette test."""
    source = (Path(__file__).parent / "test_make_figures_palette.py").read_text()
    start, end = source.index("def _lab"), source.index("def test_the_difference_measure")
    namespace = {}
    exec("import math\n" + source[start:end], namespace)  # noqa: S102 (our own test helper)
    return namespace["_ciede2000"]


def test_the_three_semantic_colours_stay_apart():
    distance = _ciede2000_reference()
    for one, two in ((r2.KEY, r2.ACCENT3), (r2.KEY, r2.INK), (r2.ACCENT3, r2.INK)):
        assert distance(one, two) >= 17.0, f"{one} and {two} are too close"


# ------------------------------------------------------------------ labels and drawing details
def test_no_figure_says_headline(figures):
    for name, fig in figures.items():
        for text in _visible_texts(fig):
            assert "headline" not in text.get_text().lower(), f"{name}: {text.get_text()!r}"


def test_the_rebuilt_online_classifier_is_named_in_plain_words(figures, digests):
    assert r2.DECODER_NAME["swlda8"] == "SWLDA 8 channels (online classifier rebuilt)"
    legend_texts = " ".join(t.get_text() for t in _visible_texts(figures["Figure5"]))
    assert "online classifier rebuilt" in legend_texts.replace("\n", " ")
    for name in ("eFigure9",):
        text = " ".join(t.get_text() for t in _visible_texts(figures[name])).replace("\n", " ")
        assert "online classifier rebuilt" in text, f"{name} does not name the decoder"


def _footprint(marker, size, filled, edge):
    """Area, in square points, of the whole marker as drawn: its ink and the hollow it encloses.
    Measured on a rendered marker (1200 dpi), because the apparent size of a marker is its
    outline as it is stroked, not the path it is drawn along."""
    from scipy import ndimage

    fig = plt.figure(figsize=(0.6, 0.6), dpi=1200)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.plot([0], [0], marker=marker, ms=size, mfc="#444444" if filled else "none",
            mec="white" if filled else "#444444", mew=edge, ls="")
    fig.canvas.draw()
    pixels = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].astype(int)
    plt.close(fig)
    covered = ndimage.binary_fill_holes(pixels.sum(axis=2) < 3 * 250)
    return covered.sum() / (1200 / 72) ** 2


def test_every_decoder_marker_covers_about_the_same_area():
    """Filled and hollow markers alike: the hollow SWLDA 16 diamond is drawn smaller and with a
    thinner outline so that its footprint is not about twice the filled diamond's."""
    areas = {}
    for decoder in r2.DECODER_ORDER:
        hollow = decoder in r2.DECODER_OPEN
        areas[decoder] = _footprint(
            r2.DECODER_MARKER[decoder], r2.marker_size(decoder, 4.0), not hollow,
            r2.OPEN_EDGE if hollow else r2.FILLED_EDGE)
    circle = areas["logistic"]
    for decoder, area in areas.items():
        assert area == pytest.approx(circle, rel=0.08), f"{decoder} footprint {area:.1f} pt^2"
    # the same hollow diamond at the filled diamond's nominal size and a 0.9 pt outline is
    # clearly larger: that is what the shrink and the thinner outline correct
    unshrunk = _footprint("D", 4.0 * r2.MARKER_AREA_SCALE["D"], False, 0.9)
    assert unshrunk > 1.35 * areas["swlda8"]


def test_panel_a_draws_markers_through_the_area_matched_sizes(figures):
    (axes,) = _axes_with_ylabel(figures["Figure5"], "Corrected")
    for container, decoder in zip(axes.containers, r2.DECODER_ORDER):
        assert container[0].get_markersize() == pytest.approx(r2.marker_size(decoder, 4.0))
    open_marker = axes.containers[r2.DECODER_ORDER.index("swlda16")][0]
    assert open_marker.get_markerfacecolor() == "none"


def test_the_flashes_label_sits_with_its_own_axes_not_the_lower_ones_title(figures):
    fig = figures["Figure5"]
    renderer = fig.canvas.get_renderer()
    upper = [a for a in fig.axes if a.get_xlabel() == "Mean flashes to stop"]
    lower = [a for a in fig.axes if a.get_xlabel() == "Accuracy (%)"]
    assert len(upper) == len(lower) == 1
    label = upper[0].xaxis.label.get_window_extent(renderer)
    lower_top = lower[0].get_window_extent(renderer).y1
    own_ticks_bottom = min(t.get_window_extent(renderer).y0 for t in upper[0].get_xticklabels())
    dpi = fig.dpi
    gap_to_own = (own_ticks_bottom - label.y1) / dpi * 72
    gap_to_lower = (label.y0 - lower_top) / dpi * 72
    assert gap_to_lower >= 10.0, f"label is {gap_to_lower:.1f} pt above the lower axes"
    assert gap_to_own < 4.0 <= gap_to_lower


def test_s6_and_figure_5_hollow_markers_are_not_larger_than_the_filled_ones(figures):
    (axes,) = _axes_with_ylabel(figures["Figure5"], "Corrected")
    hollow = axes.containers[r2.DECODER_ORDER.index("swlda16")][0]
    filled = axes.containers[r2.DECODER_ORDER.index("swlda8")][0]
    assert hollow.get_markerfacecolor() == "none"
    assert hollow.get_markersize() < filled.get_markersize()
    assert hollow.get_markeredgewidth() <= 0.7


# ------------------------------------------------------------------------------------ S9


def _norm(text):
    return " ".join(text.replace("\n", " ").split())


def _artist_by_gid(fig, gid):
    found = [t for t in _visible_texts(fig) if t.get_gid() == gid]
    assert len(found) == 1, f"expected one text with gid {gid!r}, found {len(found)}"
    return found[0]


def _text_by_gid(fig, gid):
    return _norm(_artist_by_gid(fig, gid).get_text())


def _scenario_axes(fig):
    found = {a.get_title(loc="left"): a for a in fig.axes
             if a.get_title(loc="left").startswith("Scenario")}
    assert set(found) == {"Scenario A", "Scenario B"}
    return found["Scenario A"], found["Scenario B"]


def _bar_heights(ax):
    return [patch.get_height() for patch in ax.patches]


def _swap_exists(ce):
    """Brute force over every relabelling of the five symbols: B equals A with the two sources
    exchanged, the symbols renamed by one permutation."""
    n = len(ce["neural"])
    for sigma in itertools.permutations(range(n)):
        neural_ok = all(abs(ce["A"]["prior"][sigma[k]] - ce["neural"][k]) < 1e-12 for k in range(n))
        prior_ok = all(abs(ce["neural"][sigma[k]] - ce["B"]["prior"][k]) < 1e-12 for k in range(n))
        fused_ok = all(abs(ce["A"]["fused"][sigma[k]] - ce["B"]["fused"][k]) < 1e-12
                       for k in range(n))
        if neural_ok and prior_ok and fused_ok:
            return True
    return False


def test_s9_counterexample_from_digest(figures, digests):
    fig = figures["eFigure9"]
    ce = digests["identifiability"]["counterexample"]
    for ax, key in zip(_scenario_axes(fig), ("A", "B")):
        heights = _bar_heights(ax)
        assert len(heights) == 15
        assert heights[:5] == pytest.approx(ce["neural"])
        assert heights[5:10] == pytest.approx(ce[key]["prior"])
        assert heights[10:] == pytest.approx(ce[key]["fused"])
        notes = [t.get_text() for t in ax.texts if "NCF" in t.get_text()]
        assert len(notes) == 1 and f"{ce[key]['ncf']:.3f}" in notes[0]
    assert f"{ce['A']['ncf']:.3f}" == "0.552" and f"{ce['B']['ncf']:.3f}" == "0.448"
    # every conventional summary is listed once, with the digest's value, and A equals B
    assert ce["max_abs_difference_conventional_summaries"] == 0.0
    assert set(ce["A"]["conventional_summaries"]) == set(r2.CONVENTIONAL_NAME)
    for name, value in ce["A"]["conventional_summaries"].items():
        assert value == ce["B"]["conventional_summaries"][name]
        assert _text_by_gid(fig, f"summary-label:{name}") == r2.CONVENTIONAL_NAME[name]
        assert _text_by_gid(fig, f"summary-value:{name}") == f"{value:.3f}"
    assert _text_by_gid(fig, "summary-difference").endswith(
        f"{ce['max_abs_difference_conventional_summaries']:.1f}")


def test_s9_says_b_is_a_with_the_sources_swapped_only_because_it_is(figures, digests):
    ce = digests["identifiability"]["counterexample"]
    assert _swap_exists(ce)
    assert r2.swap_relabelling(ce) is not None
    note = _text_by_gid(figures["eFigure9"], "swap-note")
    assert "B is A with the two sources swapped, up to relabelling of the symbols" in note
    changed = copy.deepcopy(digests)
    changed["identifiability"]["counterexample"]["B"]["prior"][1] += 0.01
    assert not _swap_exists(changed["identifiability"]["counterexample"])
    with pytest.raises(ValueError, match="swapped"):
        _draw("eFigure9", changed)


def test_s9_reports_the_real_data_explained_variance(figures, digests):
    block = digests["identifiability"]["explained_variance"][
        digests["identifiability"]["headline_decoder"]]
    fig = figures["eFigure9"]
    r2_block = block["r2"]
    value = _text_by_gid(fig, "explained-variance-note")
    assert value == (f"{r2_block['estimate']:.3f} (95% CI {r2_block['ci_low']:.3f} to "
                     f"{r2_block['ci_high']:.3f})")
    detail = _text_by_gid(fig, "explained-variance-detail")
    assert f"{block['n_selections_used']:,}" in detail and "cross-fitted by participant" in detail
    decoder = digests["identifiability"]["headline_decoder"]
    assert "stepwise linear discriminant analysis (SWLDA), 8 channels (online classifier rebuilt)" \
        in detail
    assert r2.DECODER_NAME[decoder].replace("SWLDA", "stepwise linear discriminant analysis "
                                                     "(SWLDA),", 1) in detail


def test_s9_gives_the_explained_variance_the_weight_of_the_counterexample(figures):
    """The recorded-data R2 is set exactly like the counterexample's NCF line: same size, same
    weight, same ink, so the emphasis does not tilt toward NCF."""
    fig = figures["eFigure9"]
    ncf_row = [t for t in _visible_texts(fig) if t.get_text() == "NCF"]
    assert len(ncf_row) == 1
    r2_label = [t for t in _visible_texts(fig) if t.get_text() == "R\u00b2 of NCF"]
    assert len(r2_label) == 1
    value = _artist_by_gid(fig, "explained-variance-note")
    for text in (r2_label[0], value):
        assert text.get_fontsize() == ncf_row[0].get_fontsize()
        assert text.get_fontweight() == ncf_row[0].get_fontweight()
        assert text.get_color() == ncf_row[0].get_color()


def test_s9_spells_out_swlda_where_it_first_appears(figures):
    text = _norm(" ".join(t.get_text() for t in _visible_texts(figures["eFigure9"])))
    assert text.count("SWLDA") == text.count("stepwise linear discriminant analysis (SWLDA)") == 1


def _mathtext_min_pt(text, size):
    """The smallest glyph, in points, that mathtext draws for `text` set at `size`: an exponent
    is drawn at 0.7 of the size of the line it rides on."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.mathtext import MathTextParser

    parsed = MathTextParser("path").parse(text, dpi=72, prop=FontProperties(size=size))
    return min(glyph[1] for glyph in parsed.glyphs)


MATHTEXT_FLOOR_PT = 5.0


def test_the_mathtext_measure_sees_an_exponent_too_small():
    """Guard for the guard: a 6.5 pt tick label passes the plain size band but its exponent is
    4.55 pt, which the mathtext measure must catch; at 7.2 pt the exponent is 5.04 pt."""
    assert _mathtext_min_pt(r"$\mathdefault{10^{-6}}$", 6.5) < MATHTEXT_FLOOR_PT
    assert _mathtext_min_pt(r"$\mathdefault{10^{-6}}$", 7.2) >= MATHTEXT_FLOOR_PT


@pytest.mark.parametrize("name", list(DRAWERS))
def test_every_mathtext_label_keeps_its_exponent_at_five_points_or_more(figures, name):
    for text in _visible_texts(figures[name]):
        if "$" in text.get_text():
            smallest = _mathtext_min_pt(text.get_text(), float(text.get_fontsize()))
            assert smallest >= MATHTEXT_FLOOR_PT, (
                f"{name}: {text.get_text()!r} draws a {smallest:.2f} pt glyph")
            assert float(text.get_fontsize()) <= TEXT_CEILING_PT


def _by_gid(fig, gid):
    found = [a for a in fig.findobj(lambda a: getattr(a, "get_gid", lambda: None)() == gid)]
    return found


def _one(fig, gid):
    found = _by_gid(fig, gid)
    assert len(found) == 1, f"expected one artist with gid {gid!r}, found {len(found)}"
    return found[0]


def _xy(line):
    return [float(v) for v in line.get_xdata()], [float(v) for v in line.get_ydata()]


# ================================================================ Figure S7 (eFigure7): reliability of the SWLDA posterior
def test_figure_s7_plots_every_nonempty_bin_of_the_stored_reliability_table(figures, digests):
    cells = digests["reconstruction"]["by_decoder"]["swlda8"]["calibration"]
    fig = figures["eFigure7"]
    for collection, _ in r2.S7_PANELS:
        for kind in ("raw", "scaled"):
            bins = [b for b in cells[collection]["reliability"][kind] if b["n"]]
            line = _one(fig, f"s7-{collection}-{kind}")
            assert _xy(line) == ([b["mean_confidence"] for b in bins], [b["accuracy"] for b in bins])


# ================================================================ Figure S8 (eFigure8): evidence-matched sessions
def test_s8_draws_the_digest_curve_and_the_low_agreement_point(figures, digests):
    main = digests["evidence_matched"]["result"]["main"]
    drawn = {line.get_gid(): line for ax in figures["eFigure8"].axes for line in ax.get_lines() if line.get_gid()}
    for outcome, _ in r2.S8_PANELS:
        assert np.allclose(drawn[f"s8-{outcome}-curve"].get_ydata(), 100 * np.array(main["curve"][outcome]))
        assert np.allclose(drawn[f"s8-{outcome}-low"].get_ydata(), 100 * main["outcomes"][outcome]["low"]["estimate"])


def test_s8_draws_every_rebuilt_speller_and_the_rate_at_the_archived_accuracy(figures, digests):
    drawn = {ln.get_gid(): ln for ax in figures["eFigure8"].axes for ln in ax.lines if ln.get_gid()}
    read = digests["archived_choice"]["result"]["at_archived_accuracy"]["without_online_model"]
    for outcome in ("rescue", "capture"):
        for decoder in r2.S8_DECODER:
            mine = [(p["accuracy"], p[outcome]) for p in read["points"] if p["decoder"] == decoder]
            assert len(mine) == 5 and np.allclose(np.transpose(drawn[f"s8-spellers-{outcome}-{decoder}"].get_data()), mine)
        x, y = drawn[f"s8-spellers-{outcome}-read"].get_data()
        assert (x[0], y[0]) == pytest.approx((read["archived_accuracy"]["estimate"], read["rates"][outcome]["read"]["estimate"]))
        assert np.polyval(read["rates"][outcome]["curve"], x[0]) == pytest.approx(y[0])


def test_s8_draws_prior_share_with_and_without_a_rebuilt_decoder(figures, digests):
    r = digests["archived_choice"]["result"]
    drawn = {line.get_gid(): line for ax in figures["eFigure8"].axes for line in ax.get_lines() if line.get_gid()}
    for evidence, _ in r2.S8_EVIDENCE:
        values = [r["groups"][g]["evidence"][evidence]["prior_share"]["estimate"] for g in ("static_high", "static_low")]
        values.append(r["low_minus_high"]["swlda8"]["evidence"][evidence]["prior_share"]["estimate"])
        assert np.allclose([drawn[f"s8-archived-{g}-{evidence}"].get_xdata()[0] for g, _ in r2.S8_GROUPS], values)
    for evidence in ("swlda8", "swlda8_choices"):
        x, y = drawn[f"s8-archived-priors-{evidence}"].get_data()
        assert len(x) == r["priors"]["n"] == 24
        assert np.allclose(np.asarray(y) - x, [v[evidence]["prior_share"] - v["archived"]["prior_share"] for v in r["priors"]["values"].values()])


# ================================================================ Figure 6: the source ledger
def _offsets(fig, gid):
    return np.asarray(_by_gid(fig, gid)[0].get_offsets())


def test_figure6_stacks_the_ledger_of_four_example_spellers(figures, digests):
    """Bars to the right of zero for bits supplied, to the left for shared bits below zero; the tick marks the total."""
    fig = figures["Figure6"]
    assert len(r2.F6_EXAMPLE) == 4
    for row, (speller, context, _) in enumerate(r2.F6_EXAMPLE):
        e = digests["ledger"]["examples"][speller][context]
        for line in r2.F6_LINE:
            bar = _one(fig, f"f6-ledger-{row}-{line}")
            assert bar.get_width() == pytest.approx(e[line]["estimate"]) and bar.get_y() + bar.get_height() / 2 == pytest.approx(row)
        assert _one(fig, f"f6-ledger-{row}-total").get_xdata()[0] == pytest.approx(e["total"]["estimate"])
        assert f"{100 - 100 * e['unique_model_fraction']['estimate']:.0f}%" in _text_by_gid(fig, f"f6-ledger-{row}-ncf")
    assert any(digests["ledger"]["examples"][s][c]["shared"]["estimate"] < -1 for s, c, _ in r2.F6_EXAMPLE)


def test_figure6_draws_both_unique_lines_of_every_speller(figures, digests):
    for split in "AB":
        for line in ("unique_neural", "unique_model"):
            e = digests["ledger"]["agreement"][split][line]
            drawn = _offsets(figures["Figure6"], f"f6-agree-{split}-{line}")
            assert len(drawn) == 720 and np.allclose(drawn, np.transpose([e["points"]["without_target"], e["points"]["with_target"]]))
    note = _text_by_gid(figures["Figure6"], "f6-agree-largest")
    for line in ("unique_neural", "unique_model"):
        assert f"{max(digests['ledger']['agreement'][h][line]['largest'] for h in 'AB'):.2f}" in note


def test_the_fraction_read_as_it_stands_has_the_errors_of_table_s66(digests):
    account = digests["account"]
    for way, h in {"A_to_B": "B", "B_to_A": "A"}.items():
        assert account["turned_into_the_share"][way]["measures"]["read_directly"]["largest_error"] == pytest.approx(account["share"][h]["largest_error"]["kl"])


def test_figure6_axis_labels_carry_their_units(figures):
    assert sorted(_axis_labels(figures["Figure6"])) == ["Bits per letter", "By ablation, bits per letter", "Without targets, bits per letter"]


# ================================================================ Figure S10 (eFigure10): the ledger as one source changes
def test_s10_draws_the_ledger_beside_ablation_when_mainly_one_source_changes(figures, digests):
    of = digests["contrasts"]["contrasts"]["ngram5_kn"]
    for name, *_ in r2.S10_CHANGE:
        for value in ("unique_neural", "true_neural", "unique_model", "true_model", "posterior_entropy"):
            assert np.allclose(_one(figures["eFigure10"], f"s10-change-{name}-{value}").get_ydata(), [level[value]["estimate"] for level in of[name]["levels"]])


def test_s10_draws_accuracy_against_the_unique_model_fraction(figures, digests):
    """The fraction as it is read with the right context and without targets: this is what is known before the context goes wrong."""
    fig = figures["eFigure10"]
    for split in "AB":
        e = digests["ledger"]["equal_accuracy"][split]["points"]
        drawn = np.concatenate([_offsets(fig, f"s10-alike-{split}-{kind}") for kind in ("ngram", "neural")])
        assert len(drawn) == 720 and np.allclose(np.sort(drawn[:, 1]), np.sort(100 * np.array(e["fraction_without_target"])))
        assert np.allclose(np.sort(drawn[:, 0]), np.sort(100 * np.array(e["accuracy"])))
        few = _offsets(fig, f"s10-alike-{split}-ngram")                     # three of the 24 language models are n-grams
        assert len(few) == 720 * 3 / 24 and few[:, 1].mean() > _offsets(fig, f"s10-alike-{split}-neural")[:, 1].mean()


def test_ledger_figures_use_one_set_of_terms(figures):
    for name in ("Figure6", "eFigure10"):
        text = " ".join(t.get_text().replace("\n", " ").lower() for t in _visible_texts(figures[name]))
        for old in ("model's share", "foretell", "usual fusion", "messages right", "letters right", "everybody", "half ", "missed"):
            assert old not in text, (name, old)


# ================================================================ the figures of the paper
def test_the_script_draws_the_figures_of_the_paper_and_no_other():
    assert r2.DRAW == DRAWERS and list(LETTERS) == list(DRAWERS)


def test_figure5_has_two_panels_and_figure6_two(figures):
    for name in ("Figure5", "Figure6"):
        assert sorted(t.get_text() for t in _letter_texts(figures[name])) == ["a", "b"], name


def test_figure6a_shows_similar_disagreement_and_different_shares(figures, digests):
    """The two spellers with one flash sequence disagree about equally often with the EEG's own choice, but owe their choices to the language model to different degrees."""
    assert [name for *_, name in r2.F6_EXAMPLE][1:3] == ["First sequence,\nQwen2.5-32B", "First sequence,\n5-gram"]
    texts = [t.get_text() for t in _visible_texts(figures["Figure6"])]
    assert "41.9%" in texts and "43.0%" in texts
    shares = []
    for row, model in ((1, "Qwen/Qwen2.5-32B"), (2, "ngram5_kn")):
        level = digests["contrasts"]["contrasts"][model]["amount_of_eeg"]["levels"][0]
        assert level["level"] in (1, "1") and _text_by_gid(figures["Figure6"], f"f6-ledger-{row}-disagreement") == f"{100 * level['disagreement']['estimate']:.1f}%"
        speller, context, _ = r2.F6_EXAMPLE[row]
        shares.append(digests["ledger"]["examples"][speller][context]["unique_model_fraction"]["estimate"])
        assert level["model_fraction"]["estimate"] == pytest.approx(shares[-1])   # the same speller in both result files
    assert abs(shares[0] - shares[1]) > 0.1
