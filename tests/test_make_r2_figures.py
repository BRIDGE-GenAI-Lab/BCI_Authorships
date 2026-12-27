"""Figure 5 and Supplementary Figures S7 to S10: size, type, fonts, panel letters, units, plain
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
import math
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
from matplotlib.collections import QuadMesh  # noqa: E402
from matplotlib.text import Text  # noqa: E402

import make_r2_figures as r2  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]
DIGEST_DIR = PROJECT / "results" / "digests"
NEEDED = ("decoder_ladder_digest.json", "decoder_validity_digest.json",
          "measure_comparison_digest.json", "dynamic_stopping_digest.json",
          "ncf_identifiability_digest.json", "ncf_intervention_digest.json",
          "stopping_arms_digest.json", "ncf_headlines_digest.json",
          "free_composition_digest.json", "conversational_frontier_digest.json",
          "ncf_early_warning_digest.json", "reconstruction_validity_digest.json",
          "information_account_digest.json", "share_level_digest.json", "share_level_neural_digest.json", "hidden_message_digest.json",
          "evidence_matched_fidelity_digest.json", "archived_choice_digest.json", "audit_archive_digest.json", "audit_typed_digest.json", "audit_weight_digest.json",
          "limit_on_harm_digest.json", "same_eeg_digest.json", "sentence_repair_digest.json")

MM_PER_INCH = 25.4
SAVE_PAD_IN = 0.08
MAX_WIDTH_MM = 180.0
MAX_HEIGHT_MM = 247.0
TEXT_FLOOR_PT = 5.5     # Nature Portfolio's floor is 5 pt; half a point of headroom
TEXT_CEILING_PT = 7.2   # and its ceiling is 7 pt
LETTER_CEILING_PT = 9.5
MAX_STROKE_PT = 1.0

DRAWERS = {
    "Figure5": r2.figure5,
    "eFigure7": r2.figure_s7,
    "eFigure8": r2.figure_s8,
    "eFigure9": r2.figure_s9,
    "Figure6": r2.figure6,
    "eFigure14": r2.figure_s14,
    "eFigure10": r2.figure_s10,
    "Figure7": r2.figure7,
    "eFigure11": r2.figure_s11,
    "eFigure12": r2.figure_s12,
    "eFigure13": r2.figure_s13,
    "eFigure15": r2.figure_s15,
    "eFigure16": r2.figure_s16,
    "eFigure17": r2.figure_s17,
}
LETTERS = {
    "Figure5": "abcd", "eFigure7": "ab", "eFigure8": "ab", "eFigure9": "ab", "Figure6": "abcdefg",
    "eFigure14": "abc",
    "eFigure10": "abcde", "Figure7": "ab", "eFigure11": "abc",
    "eFigure12": "abc",
    "eFigure13": "abcdefg",
    "eFigure15": "abcd",
    "eFigure16": "abcdef",
    "eFigure17": "ab",
}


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
    assert "Mean time per selection (s)" in labels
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


def test_every_decoder_and_rule_in_the_digests_has_a_plain_name(digests):
    for decoder in digests["ladder"]["decoders"]:
        assert decoder in r2.DECODER_NAME
    for rule in digests["dynamic"]["design"]["rules"]:
        assert rule in r2.RULE_NAME
    for prior in digests["dynamic"]["design"]["priors"]:
        assert prior in r2.PRIOR_NAME
    for context in digests["dynamic"]["design"]["contexts"]:
        assert context in r2.CONTEXT_NAME
    names = list(r2.DECODER_NAME.values()) + list(r2.RULE_NAME.values())
    assert len(set(names)) == len(names), "two decoders or rules share a plain name"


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


def _curve_axes(fig):
    return [a for a in fig.axes if a.get_xlabel().startswith("Mean time per selection")]


@pytest.mark.parametrize("index,prior,context", [
    (0, "Qwen/Qwen2.5-32B", "true"),
    (1, "Qwen/Qwen2.5-32B", "permuted"),
    (2, "ngram5_kn", "permuted"),
])
def test_panels_c_and_d_plot_the_replay_curves_of_the_four_rules(figures, digests, index,
                                                                   prior, context):
    axes = _curve_axes(figures["Figure5"])
    assert len(axes) == 3
    ax = axes[index]
    drawn = [line for line in ax.get_lines() if len(line.get_xdata()) == 10
             and line.get_linestyle() != "None"]
    assert len(drawn) == 4
    for line, rule in zip(drawn, r2.FIG5_RULES):
        rows = r2.curve(digests["dynamic"], prior, context, rule)
        assert np.allclose(line.get_xdata(), [r["mean_seconds"] for r in rows])
        assert np.allclose(line.get_ydata(), [100 * r["accuracy"] for r in rows])
    # the prior-hastened share printed for the language prior at its own chosen threshold
    tau_p1 = r2.chosen_taus(digests["dynamic"], prior)["P1"]
    (p1,) = [r for r in r2.curve(digests["dynamic"], prior, context, "P1")
             if abs(r["tau"] - tau_p1) < 1e-9]
    notes = [a.get_text() for a in ax.texts if "Prior-hastened" in a.get_text()]
    assert len(notes) == 1
    assert f"{100 * p1['prior_hastened_share']:.1f}%" in notes[0]


def test_panel_c_and_d_use_the_primary_decoder_and_the_reference_prior(digests):
    design = digests["dynamic"]["design"]
    assert design["primary_variant"] == "swlda8"
    assert design["reference_prior"] == "Qwen/Qwen2.5-32B"
    assert r2.REFERENCE_PRIOR == design["reference_prior"]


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


# --------------------------------------------------------------------- the supplementary figures
def test_s7_matrix_cells_are_the_digests_phi_values(figures, digests):
    fig = figures["eFigure7"]
    heatmaps = [a for a in fig.axes if a.images]
    assert len(heatmaps) == 3
    members = r2.PHI_MEMBERS
    for axes, (stratum, _) in zip(heatmaps, r2.PHI_STRATA):
        pairs = digests["validity"]["pairwise"]["by_stratum"][stratum]["pairs"]
        lookup = r2.phi_lookup(pairs)
        matrix = axes.images[0].get_array()
        for i, row in enumerate(members[1:]):
            for j, col in enumerate(members[:-1]):
                if j <= i:
                    assert matrix[i, j] == pytest.approx(lookup[(col, row)])
                else:
                    assert np.ma.is_masked(matrix[i, j])


def test_s7_phi_is_symmetric_and_complete(digests):
    for stratum, _ in r2.PHI_STRATA:
        lookup = r2.phi_lookup(digests["validity"]["pairwise"]["by_stratum"][stratum]["pairs"])
        assert len(lookup) == 2 * math.comb(len(r2.PHI_MEMBERS), 2)
        for (a, b), value in lookup.items():
            assert lookup[(b, a)] == value


def test_s8_plots_the_headline_decoders_aurocs_and_robustness(figures, digests):
    fig = figures["eFigure8"]
    measure = digests["measure"]
    assert measure["headline_decoder"] == "swlda8"
    dot_axes = [a for a in fig.axes if a.get_xlabel() == "AUROC"]
    assert len(dot_axes) == 4
    data = r2.discrimination_rows(measure, "fused_error")["rows"]
    estimates = {est for est, _, _ in data.values()}
    plotted = {round(float(line.get_xdata()[0]), 9) for line in dot_axes[0].get_lines()
               if len(line.get_xdata()) == 1}
    assert {round(e, 9) for e in estimates} <= plotted
    heatmaps = [a for a in fig.axes if a.images]
    assert len(heatmaps) == 2
    for axes, basis in zip(heatmaps, ("raw", "calibrated")):
        matrix, _ = r2.robustness_matrix(measure, basis)
        assert np.allclose(np.ma.filled(axes.images[0].get_array(), np.nan), matrix,
                           equal_nan=True)
    # the reference cell of the robustness block is exactly 1
    calibrated, betas = r2.robustness_matrix(measure, "calibrated")
    assert calibrated[0, betas.index(1.0)] == pytest.approx(1.0)


def test_s9_draws_every_rule_for_both_priors_and_both_contexts(figures, digests):
    fig = figures["eFigure9"]
    grid = [a for a in fig.axes if a.get_xlim() == (10.0, 30.0)]
    assert len(grid) == 2 * 4 * 4, f"expected 32 small multiples, found {len(grid)}"
    design = digests["dynamic"]["design"]
    expected = (
        3                                   # P0, P1, P1a
        + 2 + 2 * len(design["tau_n_grid"])  # references, P2 and P2v at each tau_n
        + 2 + 2                              # references, P3 and P3v
        + 2 + 2 * len(design["kappa_grid"])  # references, P4 and P4v at each kappa
    )
    drawn = sum(len([l for l in a.get_lines() if len(l.get_xdata()) == 10]) for a in grid[:16])
    assert drawn == expected * 4, f"accuracy panels draw {drawn} curves, expected {expected * 4}"
    for rule in design["rules"]:
        assert rule in {r[0] for family in r2._s9_families(digests["dynamic"])
                        for r in family[1]}


def test_s9_language_model_driven_errors_are_zero_for_neural_only_and_prior_as_accelerator(
        figures, digests):
    for prior in digests["dynamic"]["design"]["priors"]:
        for context in digests["dynamic"]["design"]["contexts"]:
            for rule in ("P0", "P3v"):
                rows = r2.curve(digests["dynamic"], prior, context, rule)
                assert all(r["lm_driven_errors_per_100"] == 0 for r in rows)


# ------------------------------------------------------------------------------------ colour
def _luminance(hexcode):
    r, g, b = (int(hexcode[i:i + 2], 16) / 255 for i in (1, 3, 5))
    r, g, b = (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in (r, g, b))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _contrast(one, two="#FFFFFF"):
    hi, lo = sorted((_luminance(one), _luminance(two)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


MARK_COLOURS = {"KEY": r2.KEY, "ACCENT3": r2.ACCENT3, "INK": r2.INK, "MUTED": r2.MUTED,
                "LEARNED": r2.LEARNED,
                **{f"RAMP4_{i}": c for i, c in enumerate(r2.RAMP_4)},
                **{f"RAMP5_{i}": c for i, c in enumerate(r2.RAMP_5)}}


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


def test_the_three_semantic_colours_and_each_grey_ramp_stay_apart():
    distance = _ciede2000_reference()
    for one, two in ((r2.KEY, r2.ACCENT3), (r2.KEY, r2.INK), (r2.ACCENT3, r2.INK)):
        assert distance(one, two) >= 17.0, f"{one} and {two} are too close"
    for ramp in (r2.RAMP_4, r2.RAMP_5):
        steps = [distance(a, b) for a, b in zip(ramp, ramp[1:])]
        assert min(steps) >= 9.0, f"adjacent steps of a grey ramp are {min(steps):.1f} apart"


def test_figure_5_rules_differ_in_line_style_and_marker_as_well_as_colour():
    """Colour is never the only encoding: any two of the four rules differ in dash or marker."""
    styles = {rule: (spec["ls"], spec["marker"], spec["filled"])
              for rule, spec in r2.RULE_STYLE.items()}
    assert len(set(styles.values())) == len(styles)
    assert len({(s["color"], s["ls"]) for s in r2.RULE_STYLE.values()}) == len(r2.RULE_STYLE)


def test_dashed_always_means_the_eeg_decides_at_the_cap(digests):
    for family, specs in r2._s9_families(digests["dynamic"]):
        for rule, _, _, _, linestyle, _ in specs:
            if rule.endswith("v"):
                assert linestyle == "--"
            elif rule != "P1a":
                assert linestyle == "-"
    assert r2.RULE_STYLE["P3v"]["ls"] == "--"
    assert r2.RULE_STYLE["P1a"]["ls"] == ":"


def test_tau_labels_and_the_enlarged_thresholds_come_from_the_digest(figures, digests):
    design = digests["dynamic"]["design"]
    texts = " ".join(t.get_text() for t in _visible_texts(figures["Figure5"]))
    assert f"\u03c4 = {design['tau_grid'][0]:g}" in texts
    assert f"\u03c4 = {design['tau_grid'][-1]:g}" in texts
    for ax, (prior, _context) in zip(_curve_axes(figures["Figure5"]), PANELS):
        tau_p1 = r2.chosen_taus(digests["dynamic"], prior)["P1"]
        notes = [a.get_text() for a in ax.texts if "Prior-hastened" in a.get_text()]
        assert len(notes) == 1 and f"at \u03c4 = {tau_p1:g}" in notes[0]
    nine = " ".join(t.get_text() for t in _visible_texts(figures["eFigure9"]))
    assert f"from {design['tau_grid'][0]:g}" in nine and f"to {design['tau_grid'][-1]:g}" in nine


PANELS = (("Qwen/Qwen2.5-32B", "true"), ("Qwen/Qwen2.5-32B", "permuted"),
          ("ngram5_kn", "permuted"))


def test_each_rules_threshold_is_the_most_frequent_fold_choice_under_true_context(digests):
    """The 5-gram prior's folds chose 0.7 for Language prior, 0.7/0.7/0.6/0.6/0.6 for the
    EEG-decides rule and 0.8 for Neural only, so a single enlarged threshold is wrong there;
    for the reference prior every rule chose 0.8 in every fold."""
    nested = digests["dynamic"]["nested"]["swlda8"]
    reference = nested[r2.REFERENCE_PRIOR]["choices_true_context"]
    for rule in r2.FIG5_RULES:
        assert [f["tau"] for f in reference[rule]["by_fold"]] == [0.8] * 5
    assert r2.chosen_taus(digests["dynamic"], r2.REFERENCE_PRIOR) == {
        "P0": 0.8, "P1": 0.8, "P1a": 0.8, "P3v": 0.8}
    ngram = nested["ngram5_kn"]["choices_true_context"]
    assert [f["tau"] for f in ngram["P3v"]["by_fold"]] == [0.7, 0.7, 0.6, 0.6, 0.6]
    assert [f["tau"] for f in ngram["P1"]["by_fold"]] == [0.7] * 5
    assert [f["tau"] for f in ngram["P0"]["by_fold"]] == [0.8] * 5
    chosen = r2.chosen_taus(digests["dynamic"], "ngram5_kn")
    assert chosen["P0"] == 0.8 and chosen["P1"] == 0.7 and chosen["P3v"] == 0.6


def test_the_enlarged_markers_sit_at_each_rules_own_chosen_threshold(figures, digests):
    for ax, (prior, context) in zip(_curve_axes(figures["Figure5"]), PANELS):
        taus = r2.chosen_taus(digests["dynamic"], prior)
        enlarged = [line for line in ax.get_lines() if line.get_markersize() == 5.4]
        assert len(enlarged) == len(r2.FIG5_RULES)
        for line, rule in zip(sorted(enlarged, key=lambda l: l.get_zorder()),
                              sorted(r2.FIG5_RULES, key=lambda r: r2.ENLARGED_ZORDER[r])):
            (row,) = [r for r in r2.curve(digests["dynamic"], prior, context, rule)
                      if abs(r["tau"] - taus[rule]) < 1e-9]
            assert line.get_xdata()[0] == pytest.approx(row["mean_seconds"])
            assert line.get_ydata()[0] == pytest.approx(100 * row["accuracy"])


def test_the_annotated_share_is_the_curve_value_and_matches_the_nested_scope(figures, digests):
    """Each panel annotates Language prior's prior-hastened share read from the replay curve at
    that prior's own chosen threshold. Panel c (true context) equals the nested scope 'true';
    the permuted-context panels equal 'true_choice_on_permuted' (the true-context choice scored
    on permuted context), not 'permuted' (thresholds chosen on permuted context)."""
    scope_of = {"true": "true", "permuted": "true_choice_on_permuted"}
    printed = []
    for ax, (prior, context) in zip(_curve_axes(figures["Figure5"]), PANELS):
        tau_p1 = r2.chosen_taus(digests["dynamic"], prior)["P1"]
        (row,) = [r for r in r2.curve(digests["dynamic"], prior, context, "P1")
                  if abs(r["tau"] - tau_p1) < 1e-9]
        nested = r2.nested_hastened_share(digests["dynamic"], prior, scope_of[context])
        assert row["prior_hastened_share"] == pytest.approx(nested, abs=1e-12)
        other = r2.nested_hastened_share(digests["dynamic"], prior,
                                         "permuted" if context == "permuted" else "true")
        notes = [a.get_text() for a in ax.texts if "Prior-hastened" in a.get_text()]
        assert len(notes) == 1 and f"{100 * nested:.1f}% of commits" in notes[0]
        printed.append(f"{100 * nested:.1f}%")
        if context == "permuted":
            assert abs(other - nested) > 0.01  # the scope with thresholds chosen on permuted data
    assert printed == ["35.9%", "26.8%", "52.8%"]


def test_the_figure_refuses_to_single_out_a_threshold_the_folds_split_on(digests):
    changed = copy.deepcopy(digests)
    choices = changed["dynamic"]["nested"]["swlda8"][r2.REFERENCE_PRIOR]["choices_true_context"]
    for fold, tau in zip(choices["P1"]["by_fold"], (0.8, 0.8, 0.9, 0.9, 0.7)):
        fold["tau"] = tau
    with pytest.raises(RuntimeError, match="split evenly"):
        _draw("Figure5", changed)


def test_context_is_named_correct_or_misleading_in_figures_5_and_s9(figures):
    """The panels name the archive's own context 'Correct context' and the permuted one 'Misleading
    context', the manuscript's words; 'true context' and 'permuted context' appear in neither figure."""
    titles = [ax.get_title(loc="left") for ax in _curve_axes(figures["Figure5"])]
    assert [title.split(",")[0] for title in titles] == [r2.CONTEXT_NAME[c] for _, c in PANELS]
    assert set(r2.CONTEXT_NAME.values()) == {"Correct context", "Misleading context"}
    for name in ("Figure5", "eFigure9"):
        texts = " ".join(t.get_text() for t in _visible_texts(figures[name])).replace("\n", " ").lower()
        assert "true context" not in texts and "permuted context" not in texts, name
        assert "correct context" in texts and "misleading context" in texts, name


def test_the_note_says_where_the_enlarged_markers_come_from(figures, digests):
    texts = " ".join(t.get_text() for t in _visible_texts(figures["Figure5"])).replace("\n", " ")
    folds = digests["dynamic"]["design"]["nested_folds"]
    assert ("Enlarged markers: each rule's threshold chosen on the other participants' folds "
            f"under correct context (the most frequent choice across the {folds} folds)") in texts


def test_plain_rule_names_say_what_the_digest_defines(digests):
    definitions = digests["dynamic"]["definitions"]["rules"]
    assert "0.9 x prior + 0.1 / 36" in definitions["P1a"]
    assert "10% uniform" in r2.RULE_NAME["P1a"]
    for rule in ("P2v", "P3v", "P4v"):
        assert "neural" in definitions[rule] and "neural fallback" in r2.RULE_NAME[rule]
    for rule in ("P2", "P3", "P4"):
        assert "neural fallback" not in r2.RULE_NAME[rule]
    assert "neural argmax == fused argmax" in definitions["P3"]
    assert "NCF" in definitions["P4"] and "neural-share" in r2.RULE_NAME["P4"]
    assert "neural probability" in definitions["P2"] and "neural-support" in r2.RULE_NAME["P2"]


# ------------------------------------------------------------------ labels and drawing details
def test_no_figure_says_headline(figures):
    for name, fig in figures.items():
        for text in _visible_texts(fig):
            assert "headline" not in text.get_text().lower(), f"{name}: {text.get_text()!r}"


def test_the_rebuilt_online_classifier_is_named_in_plain_words(figures, digests):
    assert r2.DECODER_NAME["swlda8"] == "SWLDA 8 channels (online classifier rebuilt)"
    legend_texts = " ".join(t.get_text() for t in _visible_texts(figures["Figure5"]))
    assert "online classifier rebuilt" in legend_texts.replace("\n", " ")
    for name in ("eFigure7", "eFigure8", "eFigure9"):
        text = " ".join(t.get_text() for t in _visible_texts(figures[name])).replace("\n", " ")
        assert "online classifier rebuilt" in text, f"{name} does not name the decoder"


def test_s8_labels_say_what_the_digest_defines(figures, digests):
    texts = [t.get_text() for t in _visible_texts(figures["eFigure8"])]
    assert "Neural and fused choices disagree" in texts
    assert not any("prior disagree" in t for t in texts)
    assert "Fusion exponent on neural evidence (beta)" in texts
    assert not any("Weight on the prior" in t for t in texts)
    # the exponent multiplies the neural term: log fused = beta * log neural + log prior
    fuse_source = (PROJECT / "authorship" / "attribution.py").read_text()
    assert "beta * np.log(neural) + np.log(prior)" in fuse_source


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


def test_panels_c_and_d_share_one_vertical_range(figures):
    axes = _curve_axes(figures["Figure5"])
    ranges = {tuple(round(v, 6) for v in ax.get_ylim()) for ax in axes}
    assert len(ranges) == 1, f"panels c and d use different y ranges: {ranges}"


def test_figure_5_says_the_curves_are_point_estimates_and_where_the_intervals_are(figures):
    texts = " ".join(t.get_text() for t in _visible_texts(figures["Figure5"]))
    assert "Curves are point estimates" in texts
    assert "paired held-out and matched-speed intervals" in texts
    assert "Supplement tables" in texts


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


def test_s7_open_markers_are_hollow_so_overlapping_ones_stay_visible(figures):
    fig = figures["eFigure7"]
    (dots,) = [a for a in fig.axes if a.get_xlabel() == "phi with the archived online system"]
    marker_lines = [l for l in dots.get_lines() if l.get_marker() == "D"]
    faces = {l.get_markerfacecolor() for l in marker_lines}
    assert "none" in faces, "no hollow diamond in the phi dot plot"
    hollow = [l for l in marker_lines if l.get_markerfacecolor() == "none"]
    assert hollow and all(l.get_markeredgecolor() == r2.INK for l in hollow)


def test_s9_marks_the_lines_that_are_zero_by_construction(figures, digests):
    fig = figures["eFigure9"]
    assert set(r2.ZERO_BY_CONSTRUCTION) == {"P0", "P3v"}
    for prior in digests["dynamic"]["design"]["priors"]:
        for context in digests["dynamic"]["design"]["contexts"]:
            for rule in r2.ZERO_BY_CONSTRUCTION:
                rows = r2.curve(digests["dynamic"], prior, context, rule)
                assert all(r["lm_driven_errors_per_100"] == 0 for r in rows)
    texts = [t.get_text() for t in _visible_texts(fig)]
    assert texts.count("zero by construction") == 2
    legend = " ".join(t.get_text() for t in _visible_texts(fig)).replace("\n", " ")
    assert "zero by construction (neural only, and the neural fallback at the cap)" in legend
    # the zero lines in the error panels are drawn lighter than the empirical curves
    error_axes = [a for a in fig.axes if a.get_xlim() == (10.0, 30.0)][16:]
    faint = [l for a in error_axes for l in a.get_lines()
             if l.get_alpha() is not None and l.get_alpha() < 1.0]
    assert faint, "no faint zero-by-construction lines in panel b"
    for line in faint:
        assert set(np.asarray(line.get_ydata(), dtype=float)) == {0.0}
    # one faint line per column for each of the four rows' neutral-only reference and one more
    # for the prior-as-accelerator row's own zero rule: 5 lines in each of the 4 columns
    assert len(faint) == 5 * len(r2.S9_COLUMNS)


def test_s9_refuses_to_call_a_nonzero_curve_zero_by_construction(digests):
    changed = copy.deepcopy(digests)
    for row in changed["dynamic"]["curves"]["swlda8"]["Qwen/Qwen2.5-32B"]["true"]:
        if row["rule"] == "P3v":
            row["lm_driven_errors_per_100"] = 0.5
    with pytest.raises(RuntimeError, match="zero by construction"):
        _draw("eFigure9", changed)


def test_the_marker_at_the_held_out_threshold_is_drawn_on_top_for_language_prior(figures):
    """At the held-out threshold the four rules' enlarged markers sit almost on
    one another; the annotated rule (Language prior) is drawn last, so it is not hidden by the
    EEG-decides diamond and the leader line visibly starts at its own square."""
    assert r2.ENLARGED_ZORDER["P1"] == max(r2.ENLARGED_ZORDER.values())
    for ax in _curve_axes(figures["Figure5"]):
        enlarged = [line for line in ax.get_lines() if line.get_markersize() == 5.4]
        assert len(enlarged) == len(r2.FIG5_RULES)
        top = max(enlarged, key=lambda line: line.get_zorder())
        assert top.get_marker() == r2.RULE_STYLE["P1"]["marker"]
        assert top.get_markerfacecolor() == r2.RULE_STYLE["P1"]["color"]


def test_s7_decoders_keep_their_own_height_in_a_row_so_no_marker_is_hidden(figures):
    fig = figures["eFigure7"]
    (dots,) = [a for a in fig.axes if a.get_xlabel() == "phi with the archived online system"]
    markers = [l for l in dots.get_lines() if l.get_marker() not in (None, "None", "")]
    assert len(markers) == 9 * 6
    points = dots.transData.transform(np.array([[l.get_xdata()[0], l.get_ydata()[0]]
                                                for l in markers]))
    rows = {}
    for line, point in zip(markers, points):
        rows.setdefault(round(line.get_ydata()[0]), []).append(point)
    assert len(rows) == 9
    for row, row_points in rows.items():
        assert len(row_points) == 6
        for i in range(6):
            for j in range(i + 1, 6):
                distance_pt = np.linalg.norm(row_points[i] - row_points[j]) / fig.dpi * 72
                assert distance_pt >= 2.0, f"two markers in row {row} are {distance_pt:.1f} pt apart"
    # the same height order in every row
    order = {}
    for line in markers:
        order.setdefault(line.get_marker() + str(line.get_markerfacecolor()), set()).add(
            round(line.get_ydata()[0] - round(line.get_ydata()[0]), 3))
    assert all(len(heights) == 1 for heights in order.values())


def test_s6_and_figure_5_hollow_markers_are_not_larger_than_the_filled_ones(figures):
    (axes,) = _axes_with_ylabel(figures["Figure5"], "Corrected")
    hollow = axes.containers[r2.DECODER_ORDER.index("swlda16")][0]
    filled = axes.containers[r2.DECODER_ORDER.index("swlda8")][0]
    assert hollow.get_markerfacecolor() == "none"
    assert hollow.get_markersize() < filled.get_markersize()
    assert hollow.get_markeredgewidth() <= 0.7


# ------------------------------------------------------------------------------------ Figure 6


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


def _f6_axes(fig, xlabel_start):
    found = [a for a in fig.axes if _norm(a.get_xlabel()).startswith(xlabel_start)]
    assert len(found) == 1, f"expected one axes with an x label starting {xlabel_start!r}"
    return found[0]


def _errorbar_xy(container):
    """(x, y, (x_low, x_high), (y_low, y_high)) of one two-sided error bar container."""
    xs, ys = (np.asarray(v, dtype=float) for v in container[0].get_data())
    x_segments = y_segments = None
    for collection in container.lines[2]:
        seg = np.asarray(collection.get_segments()[0])
        if abs(seg[0][1] - seg[1][1]) < 1e-12 and abs(seg[0][0] - seg[1][0]) > 1e-12:
            x_segments = (float(seg[0][0]), float(seg[1][0]))
        elif abs(seg[0][0] - seg[1][0]) < 1e-12:
            y_segments = (float(seg[0][1]), float(seg[1][1]))
    return float(xs[0]), float(ys[0]), x_segments, y_segments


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


def test_s14_counterexample_from_digest(figures, digests):
    fig = figures["eFigure14"]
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


def test_s14_says_b_is_a_with_the_sources_swapped_only_because_it_is(figures, digests):
    ce = digests["identifiability"]["counterexample"]
    assert _swap_exists(ce)
    assert r2.swap_relabelling(ce) is not None
    note = _text_by_gid(figures["eFigure14"], "swap-note")
    assert "B is A with the two sources swapped, up to relabelling of the symbols" in note
    changed = copy.deepcopy(digests)
    changed["identifiability"]["counterexample"]["B"]["prior"][1] += 0.01
    assert not _swap_exists(changed["identifiability"]["counterexample"])
    with pytest.raises(ValueError, match="swapped"):
        _draw("eFigure14", changed)


def test_s14_reports_the_real_data_explained_variance(figures, digests):
    block = digests["identifiability"]["explained_variance"][
        digests["identifiability"]["headline_decoder"]]
    fig = figures["eFigure14"]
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


def test_s14_gives_the_explained_variance_the_weight_of_the_counterexample(figures):
    """The recorded-data R2 is set exactly like the counterexample's NCF line: same size, same
    weight, same ink, so the emphasis does not tilt toward NCF."""
    fig = figures["eFigure14"]
    ncf_row = [t for t in _visible_texts(fig) if t.get_text() == "NCF"]
    assert len(ncf_row) == 1
    r2_label = [t for t in _visible_texts(fig) if t.get_text() == "R\u00b2 of NCF"]
    assert len(r2_label) == 1
    value = _artist_by_gid(fig, "explained-variance-note")
    for text in (r2_label[0], value):
        assert text.get_fontsize() == ncf_row[0].get_fontsize()
        assert text.get_fontweight() == ncf_row[0].get_fontweight()
        assert text.get_color() == ncf_row[0].get_color()


def test_s14_panel_b_plots_the_interventions_own_cells_and_quintiles(figures, digests):
    fig = figures["eFigure14"]
    intervention = digests["intervention"]
    block = intervention["by_decoder"][intervention["headline_decoder"]]
    heat = [a for a in fig.axes if a.get_xlabel() == "Prior share (1 \u2212 NCF)"]
    assert len(heat) == 1
    (mesh,) = [c for c in heat[0].collections if isinstance(c, QuadMesh)]
    support = block["figure_support"]["histogram2d"]
    counts = np.array(support["counts"], dtype=float)
    shown = np.ma.filled(np.ma.asarray(mesh.get_array()), 0).reshape(counts.T.shape)
    assert np.array_equal(shown, counts.T)
    coords = np.asarray(mesh.get_coordinates())
    assert np.allclose(coords[0, :, 0], support["prior_share_edges"])
    assert np.allclose(coords[:, 0, 1], support["delta_edges"])
    # the binned means by prior-share quintile
    quint = _f6_axes(fig, "Prior share by quintile")
    rows = block["figure_support"]["by_prior_share_quintile"]
    assert len(quint.containers) == len(rows) == 5
    for container, row in zip(quint.containers, rows):
        x, y, x_range, _ = _errorbar_xy(container)
        assert y == pytest.approx(row["mean_delta"])
        assert x_range == pytest.approx((row["prior_share_low"], row["prior_share_high"]))
        assert x == pytest.approx(math.sqrt(row["prior_share_low"] * row["prior_share_high"]))


def _forest_pair(fig):
    return (_f6_axes(fig, "Oriented marginal Spearman"), _f6_axes(fig, "Oriented partial Spearman"))


def test_s14_forest_is_the_oriented_partial_correlations_with_their_intervals(figures,
                                                                                  digests):
    fig = figures["eFigure14"]
    intervention = digests["intervention"]
    block = intervention["by_decoder"][intervention["headline_decoder"]]
    _, ax = _forest_pair(fig)
    conventional = block["partial_conventional"]
    assert list(conventional) == [k for k in intervention["conventional_set"]]
    refit = block["q1"]["refit_check"]["refit_percentile_interval"]
    fixed = block["q1"]["oriented_rho_interval"]
    expected = [
        (refit["estimate"], refit["ci_low"], refit["ci_high"]),   # the interval Q1's p belongs to
        (fixed["estimate"], fixed["ci_low"], fixed["ci_high"]),
    ] + [(v["oriented_rho_interval"]["estimate"], v["oriented_rho_interval"]["ci_low"],
          v["oriented_rho_interval"]["ci_high"]) for v in conventional.values()]
    assert len(ax.containers) == len(expected) == 12
    for row, (container, (estimate, low, high)) in enumerate(zip(ax.containers, expected)):
        x, y, x_range, _ = _errorbar_xy(container)
        assert y == row
        assert x == pytest.approx(estimate)
        assert x_range == pytest.approx((low, high))
    # orientation: each conventional predictor is plotted as its expected sign times its raw rho
    for container, (name, v) in zip(ax.containers[2:], conventional.items()):
        x, _, _, _ = _errorbar_xy(container)
        assert x == pytest.approx(v["a_priori_sign"] * v["raw_rho"]["estimate"])
        assert v["a_priori_sign"] == intervention["predictor_orientation"][name]
    labels = [t.get_text() for t in _forest_pair(fig)[0].get_yticklabels()]
    assert labels[0] == r2.FOREST_NCF_REFIT_LABEL and labels[1] == r2.FOREST_NCF_LABEL
    assert labels[2:] == [r2.PREDICTOR_NAME[k] for k in conventional]


def test_s14_the_refitted_row_is_the_primary_one_and_the_fixed_row_secondary(figures):
    ax = _forest_pair(figures["eFigure14"])[1]
    primary, secondary = ax.containers[0][0], ax.containers[1][0]
    assert primary.get_markerfacecolor() == r2.ACCENT3          # solid
    assert secondary.get_markerfacecolor() == "white"           # hollow
    assert primary.get_markersize() > secondary.get_markersize()
    first_bar = np.atleast_1d(ax.containers[0].lines[2][0].get_linewidth())[0]
    second_bar = np.atleast_1d(ax.containers[1].lines[2][0].get_linewidth())[0]
    assert first_bar > second_bar
    assert "Q1" in r2.FOREST_NCF_REFIT_LABEL


def test_s14_marginal_column_shows_every_predictor_beside_its_partial(figures, digests):
    """The slope of Delta with prior share is not specific to NCF: the marginal correlation of
    every conventional predictor is drawn in the row of its partial correlation."""
    intervention = digests["intervention"]
    block = intervention["by_decoder"][intervention["headline_decoder"]]
    ax, _ = _forest_pair(figures["eFigure14"])
    marginal = block["spearman_with_delta"]
    names = ["prior_share"] + list(block["partial_conventional"])
    assert len(ax.containers) == len(names) == 11
    for container, name, row in zip(ax.containers, names, range(1, 12)):
        x, y, x_range, _ = _errorbar_xy(container)
        interval = marginal[name]["oriented_rho_interval"]
        assert y == row
        assert x == pytest.approx(interval["estimate"])
        assert x_range == pytest.approx((interval["ci_low"], interval["ci_high"]))
        assert interval["estimate"] == pytest.approx(
            marginal[name]["a_priori_sign"] * marginal[name]["raw_rho"])
    # the refitted row has no marginal counterpart and is left empty
    assert all(_errorbar_xy(c)[1] != 0 for c in ax.containers)
    # the row labels sit on this column; the partial column shares the rows
    assert [t.get_text() for t in ax.get_yticklabels()][:2] == [
        r2.FOREST_NCF_REFIT_LABEL, r2.FOREST_NCF_LABEL]
    # in the digest some conventional predictors correlate with Delta at least as strongly as
    # prior share does; the figure draws them all
    shares = marginal["prior_share"]["oriented_rho_interval"]["estimate"]
    stronger = [n for n in block["partial_conventional"]
                if abs(marginal[n]["oriented_rho_interval"]["estimate"]) >= shares]
    assert stronger, "no conventional predictor is as strongly related to Delta as prior share"


def test_s14_states_what_each_partial_correlation_is_adjusted_for(figures, digests):
    intervention = digests["intervention"]
    block = intervention["by_decoder"][intervention["headline_decoder"]]
    conventional = intervention["conventional_set"]
    assert block["q1"]["covariates"] == conventional
    for name, entry in block["partial_conventional"].items():
        assert set(entry["covariates"]) == (set(conventional) - {name}) | {"prior_share"}
    note = _text_by_gid(figures["eFigure14"], "forest-note")
    assert (f"Each conventional row is adjusted for the other {len(conventional) - 1} "
            "conventional predictors and prior share") in note
    assert f"both prior-share rows are adjusted for all {len(conventional)} conventional " \
           "predictors" in note
    assert ("Signs are set so that positive means the association with \u0394 points in the "
            "direction expected from each predictor's definition") in note


def test_s14_marks_q1_as_no_association_detected(figures, digests):
    holm = digests["headlines"]["holm"]["tests"]["Q1"]
    q1 = digests["intervention"]["by_decoder"]["swlda8"]["q1"]
    assert holm["raw_two_sided_p"] == q1["refit_check"]["refit_two_sided_p"] == 0.44
    note = _text_by_gid(figures["eFigure14"], "q1-note")
    assert note.startswith("Q1 asks whether prior share relates to \u0394 beyond the conventional "
                           "summaries")
    assert "No association detected" in note
    assert f"partial \u03c1 = {holm['estimate']:.2f}" in note
    assert f"p = {holm['raw_two_sided_p']:.2f} after the refit" in note
    assert f"Holm-adjusted p = {holm['holm_adjusted_p']:.1f}" in note


def test_s14_delta_note_reconciles_the_selection_counts(figures, digests):
    intervention = digests["intervention"]
    block = intervention["by_decoder"][intervention["headline_decoder"]]
    eligibility, delta, rates = intervention["eligibility"], block["delta"], block["rates"]
    assert (eligibility["n_selections"] - eligibility["n_dynamic_excluded"]
            - eligibility["n_nonpermutable_excluded"] - eligibility["n_unreplaceable_excluded"]
            ) == eligibility["n_eligible"] == block["counts"]["n_selections"]
    # negative, positive and zero together are every selection that is analysed
    assert (delta["n_negative_eeg_dominant"] + delta["n_positive_prior_dominant"]
            + delta["n_zero"]) == eligibility["n_eligible"]
    # panel a's count is the recorded selections, panel b's is what is left of them
    explained = digests["identifiability"]["explained_variance"]["swlda8"]
    assert explained["n_selections_used"] == eligibility["n_selections"]
    note = _text_by_gid(figures["eFigure14"], "delta-note")
    for expected in (
            f"It is negative for {delta['n_negative_eeg_dominant']:,} "
            f"({100 * delta['share_negative']:.0f}%), positive for "
            f"{delta['n_positive_prior_dominant']} and zero for {delta['n_zero']} of "
            f"{eligibility['n_eligible']:,}",
            "because replacing the EEG changes the character far more often "
            f"({100 * rates['r_neural']['mean_selection_weighted']:.0f}% of draws) than replacing "
            f"the context ({100 * rates['r_prior']['mean_selection_weighted']:.0f}%)",
            "its sign does not show which source carries the character",
            f"The {eligibility['n_eligible']:,} selections, from "
            f"{eligibility['n_participants_eligible']} participants, are the "
            f"{eligibility['n_selections']:,} recorded less {eligibility['n_dynamic_excluded']:,} "
            f"from dynamic stopping and {eligibility['n_nonpermutable_excluded']} static ones "
            "without a permutable context",
            "Blank cells hold no selection"):
        assert expected in note, expected
    assert ("\u0394 is how often replacing the context (P) changes the emitted character minus "
            "how often replacing the EEG (N) does") in note


def test_s14_y_label_is_neutral_about_which_source_dominates(figures):
    """The sign of Delta mostly reflects how unequal the two replacements are, so neither the
    axis nor any note reads it as 'EEG-dominant' or 'prior-dominant'."""
    heat = _f6_axes(figures["eFigure14"], "Prior share (1")
    assert heat.get_ylabel() == "\u0394 = $\\mathbf{R_P}$ \u2212 $\\mathbf{R_N}$"
    text = _norm(" ".join(t.get_text() for t in _visible_texts(figures["eFigure14"]))).lower()
    assert "dominan" not in text
    assert "which source carries the character" in text


def test_s14_names_which_conventional_set_each_panel_shows(figures, digests):
    fig = figures["eFigure14"]
    summaries = list(digests["identifiability"]["counterexample"]["A"]["conventional_summaries"])
    predictors = digests["intervention"]["conventional_set"]
    assert (len(summaries), len(predictors)) == (11, 10)
    assert _text_by_gid(fig, "summary-title") == (
        f"{len(summaries)} conventional summaries, identical in A and B")
    added = [k for k in predictors if k not in summaries]
    dropped = [k for k in summaries if k not in predictors]
    assert sorted(added) == ["n_sequences", "prior_support"]
    assert sorted(dropped) == ["fused_margin", "neural_margin", "reversal_margin"]

    def words(keys, names):
        lower = [names[k][0].lower() + names[k][1:] for k in keys]
        return lower[0] if len(lower) == 1 else ", ".join(lower[:-1]) + " and " + lower[-1]

    note = _text_by_gid(fig, "forest-note")
    assert (f"The {len(predictors)} predictors are not panel a's {len(summaries)} summaries: "
            f"they add {words(added, r2.PREDICTOR_NAME)} and drop "
            f"{words(dropped, r2.CONVENTIONAL_NAME)}") in note


def test_s14_explains_the_blank_marginal_cell_and_the_two_x_scales(figures):
    fig = figures["eFigure14"]
    marginal, partial = _forest_pair(fig)
    cell = [t for t in marginal.texts if t.get_text() == "same as below"]
    assert len(cell) == 1
    assert all(_errorbar_xy(c)[1] != 0 for c in marginal.containers)   # nothing drawn in row 0
    assert partial.containers and _errorbar_xy(partial.containers[0])[1] == 0
    note = _text_by_gid(fig, "forest-note")
    assert "A marginal correlation has no fitted model, so the refitted row repeats the row " \
           "below it" in note
    assert "The two columns use different x scales" in note
    assert marginal.get_xlim() != partial.get_xlim()


def test_s14_spells_out_swlda_and_kn_where_they_first_appear(figures):
    text = _norm(" ".join(t.get_text() for t in _visible_texts(figures["eFigure14"])))
    assert "stepwise linear discriminant analysis (SWLDA)" in text
    assert "Kneser-Ney (KN)" in text
    # the abbreviation never appears except inside its own expansion
    assert text.count("SWLDA") == text.count("(SWLDA)") == 1
    assert text.count("KN") == text.count("(KN)") == 1


def test_s14_panel_c_right_title_sits_on_the_left_titles_baseline(figures):
    fig = figures["eFigure14"]
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    ax = _f6_axes(fig, "Seconds per selection")
    left = ax._left_title.get_window_extent(renderer)
    right = _artist_by_gid(fig, "q-title").get_window_extent(renderer)
    assert abs(left.y0 - right.y0) / fig.dpi * 72 <= 1.5, (left.y0, right.y0)
    assert _artist_by_gid(fig, "q-title").get_fontsize() == ax._left_title.get_fontsize()
    assert _artist_by_gid(fig, "q-title").get_fontweight() == ax._left_title.get_fontweight()


def test_s14_panel_c_plots_the_nested_heldout_points_with_intervals(figures, digests):
    fig = figures["eFigure14"]
    q2 = digests["headlines"]["holm"]["tests"]["Q2"]["description"]
    prior, scope = q2["prior"], q2["scope"]
    assert prior == "ngram5_kn" and scope == "true_choice_on_permuted"
    assert digests["arms"]["design"]["headline_prior"] == prior
    ax = _f6_axes(fig, "Seconds per selection under correct context")
    assert ax.get_ylabel() == "Accuracy under misleading context (%)"
    nested = digests["arms"]["arms"][prior]["nested"]
    assert r2.FIG6_RULES == ("P1", "P3v", "P4v", "P7v", "P8v")
    assert len(ax.containers) == 5
    for container, rule in zip(ax.containers, r2.FIG6_RULES):
        x, y, x_range, y_range = _errorbar_xy(container)
        seconds, accuracy = nested["true"][rule]["mean_seconds"], nested[scope][rule]["accuracy"]
        assert x == pytest.approx(seconds["estimate"])
        assert x_range == pytest.approx((seconds["ci_low"], seconds["ci_high"]))
        assert y == 100 * accuracy["estimate"]   # every mark sits at its digest value, none moved
        assert y_range == pytest.approx((100 * accuracy["ci_low"], 100 * accuracy["ci_high"]),
                                        rel=1e-12)
    for rule in r2.FIG6_RULES:
        assert _text_by_gid(fig, f"rule-label:{rule}") == _norm(r2.RULE_NAME[rule])


def test_s14_annotates_q2_and_q3_as_no_difference_with_their_holm_adjusted_p(figures,
                                                                                  digests):
    fig = figures["eFigure14"]
    tests = digests["headlines"]["holm"]["tests"]
    for question, a_rule, b_rule in (("Q2", "P7v", "P8v"), ("Q3", "P3v", "P4v")):
        test = tests[question]
        assert test["holm_adjusted_p"] == 1.0
        assert _text_by_gid(fig, f"{question.lower()}-note") == f"{question}: no difference detected"
        result = _text_by_gid(fig, f"{question.lower()}-result")
        assert f"Holm-adjusted p = {test['holm_adjusted_p']:.1f}" in result
        assert f"p = {test['raw_two_sided_p']:.2f}" in result
        assert f"{r2.signed(100 * test['estimate'], 1)} percentage points" in result
        assert r2.signed(100 * test["ci_low"], 1) in result
        assert r2.signed(100 * test["ci_high"], 1) in result
        assert test["description"]["contrast"] == f"{b_rule}-{a_rule}"
    note_c = _text_by_gid(fig, "settings-note")
    assert "5-gram" in note_c and "correct context" in note_c
    assert f"{digests['arms']['design']['nested_folds']} folds" in note_c
    arm = digests["arms"]["arms"]["ngram5_kn"]
    assert f"{arm['n_selections']:,} static selections from {len(arm['participants'])} " \
           "participants" in note_c


def test_s14_key_glyphs_stand_in_sentence_order_beside_their_own_rule(figures, digests):
    """Q2 and Q3 name a pair of rules, 'first minus second'. Each rule's own mark sits on the
    first line of its name, the first rule above the second, so no mark can be read against the
    wrong rule; the marks are the ones panel c plots."""
    fig = figures["eFigure14"]
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    tests = digests["headlines"]["holm"]["tests"]
    ax = _f6_axes(fig, "Seconds per selection")
    plotted = {rule: container[0] for rule, container in zip(r2.FIG6_RULES, ax.containers)}
    glyphs = {g.get_gid(): g for g in fig.artists if g.get_gid()}
    for question in ("Q2", "Q3"):
        q = question.lower()
        plus, base = tests[question]["description"]["contrast"].split("-")
        texts = {role: _artist_by_gid(fig, f"{q}-{role}") for role in ("plus", "base")}
        minus = _artist_by_gid(fig, f"{q}-minus")
        assert _norm(texts["plus"].get_text()) == _norm(r2.RULE_NAME[plus])
        assert _norm(texts["base"].get_text()) == _norm(r2.RULE_NAME[base])
        assert _norm(minus.get_text()) == "minus"
        tops = [texts["plus"].get_window_extent(renderer).y1, minus.get_window_extent(renderer).y1,
                texts["base"].get_window_extent(renderer).y1]
        assert tops[0] > tops[1] > tops[2], f"{question}: the lines are not in sentence order"
        for role, rule in (("plus", plus), ("base", base)):
            glyph = glyphs[f"{q}-glyph-{role}"]
            line = plotted[rule]
            assert glyph.get_marker() == line.get_marker()
            assert glyph.get_markeredgecolor() == line.get_markeredgecolor()
            assert glyph.get_markerfacecolor() == line.get_markerfacecolor()
            gx, gy = glyph.get_transform().transform((glyph.get_xdata()[0], glyph.get_ydata()[0]))
            box = texts[role].get_window_extent(renderer)
            first_line = texts[role].get_fontsize() * 1.25 * fig.dpi / 72
            assert box.y1 - first_line <= gy <= box.y1, f"{question} {role}: mark off its line"
            assert gx < box.x0, f"{question} {role}: mark is not left of its name"


def test_s14_the_two_glyph_pairs_are_different_for_the_two_questions():
    """Q2's pair and Q3's pair never share a mark, and within a pair the two marks differ."""
    q2 = {(r2.FIG6_STYLE[r]["marker"], r2.FIG6_STYLE[r]["filled"]) for r in ("P7v", "P8v")}
    q3 = {(r2.FIG6_STYLE[r]["marker"], r2.FIG6_STYLE[r]["filled"]) for r in ("P3v", "P4v")}
    assert len(q2) == len(q3) == 2 and not (q2 & q3)


def test_s14_level_marks_sit_at_their_values_and_the_two_intervals_differ_in_grey(
        figures, digests):
    fig = figures["eFigure14"]
    fig.canvas.draw()
    ax = _f6_axes(fig, "Seconds per selection")
    assert not hasattr(r2, "FIG6_DODGE"), "no mark is drawn away from its value any more"
    nested = digests["arms"]["arms"]["ngram5_kn"]["nested"]["true_choice_on_permuted"]
    true = {r: 100 * nested[r]["accuracy"]["estimate"] for r in ("P3v", "P4v")}
    assert abs(true["P3v"] - true["P4v"]) < 0.5, "the two accuracies are not level any more"
    containers = {r: ax.containers[r2.FIG6_RULES.index(r)] for r in ("P3v", "P4v")}
    for rule, container in containers.items():
        # the plotted y is the digest's accuracy exactly, not shifted to separate the intervals
        assert _errorbar_xy(container)[1] == true[rule]
    # so the drawn vertical gap is the true gap, a fraction of a point on the page
    gap_pt = abs(ax.transData.transform((0, true["P3v"]))[1]
                 - ax.transData.transform((0, true["P4v"]))[1]) / fig.dpi * 72
    assert gap_pt < 1.0, f"the two marks are {gap_pt:.1f} pt apart"

    def x_interval(container):
        bar = next(b for b in container.lines[2]
                   if abs(np.asarray(b.get_segments()[0])[0][1]
                          - np.asarray(b.get_segments()[0])[1][1]) < 1e-12)
        caps = [c for c in container.lines[1] if c.get_marker() == "|"]
        return (bar.get_color(), float(np.atleast_1d(bar.get_linewidth())[0]),
                max(c.get_markersize() for c in caps))

    (colour3, width3, cap3), (colour4, width4, cap4) = (x_interval(containers["P3v"]),
                                                        x_interval(containers["P4v"]))
    assert matplotlib.colors.to_hex(colour3[0]) != matplotlib.colors.to_hex(colour4[0])
    assert width4 > width3 and cap4 > cap3 and width4 <= MAX_STROKE_PT
    assert _contrast(r2.FIG6_XBAR_STYLE["P4v"]["color"]) >= 3.0
    note = _text_by_gid(fig, "level-note")
    assert "nearly level" in note and "lighter, heavier bar" in note
    assert "above and below" not in note and "offset" not in note


def test_s14_says_when_the_two_learned_rules_coincide(figures, digests):
    nested = digests["arms"]["arms"]["ngram5_kn"]["nested"]
    sec = [nested["true"][r]["mean_seconds"]["estimate"] for r in ("P7v", "P8v")]
    acc = [100 * nested["true_choice_on_permuted"][r]["accuracy"]["estimate"]
           for r in ("P7v", "P8v")]
    note = _text_by_gid(figures["eFigure14"], "coincide-note")
    assert note == (f"The two learned rules coincide: {sec[0]:.2f} and {sec[1]:.2f} s, "
                    f"{acc[0]:.2f}% and {acc[1]:.2f}% accuracy.")
    assert abs(sec[0] - sec[1]) < 0.1 and abs(acc[0] - acc[1]) < 0.5


def test_s14_does_not_say_coincide_when_the_learned_rules_differ(digests):
    changed = copy.deepcopy(digests)
    nested = changed["arms"]["arms"]["ngram5_kn"]["nested"]
    nested["true"]["P8v"]["mean_seconds"]["estimate"] += 3.0
    fig = _draw("eFigure14", changed)
    fig.canvas.draw()
    assert "The two learned rules differ" in _text_by_gid(fig, "coincide-note")
    plt.close(fig)


def test_s14_axis_labels_carry_their_units(figures):
    fig = figures["eFigure14"]
    a = _scenario_axes(fig)[0]
    assert a.get_ylabel() == "Probability" and a.get_xlabel() == "Symbol"
    heat = _f6_axes(fig, "Prior share (1")
    assert heat.get_xlabel() == "Prior share (1 \u2212 NCF)"
    assert heat.get_ylabel().startswith("\u0394")
    c = _f6_axes(fig, "Seconds per selection")
    assert c.get_xlabel() == "Seconds per selection under correct context (s)"


def test_s14_every_headline_test_is_shown_with_a_holm_adjusted_p_of_one(figures, digests):
    text = _norm(" ".join(t.get_text() for t in _visible_texts(figures["eFigure14"])))
    assert text.count("Holm-adjusted p = 1.0") == 3
    assert digests["headlines"]["holm"]["n_adjusted_p_below_alpha"] == 0


def test_s14_rule_names_are_plain_and_unique():
    assert r2.RULE_NAME["P7v"] == "Learned commit rule (neural fallback)"
    assert r2.RULE_NAME["P8v"] == "Learned commit rule + prior share (neural fallback)"
    assert r2.RULE_NAME["P3v"] == "Prior as accelerator (neural fallback)"
    assert r2.RULE_NAME["P4v"] == "Prior with neural-share floor (neural fallback)"
    assert r2.RULE_NAME["P1"] == "Language prior"
    names = list(r2.RULE_NAME.values())
    assert len(set(names)) == len(names)
    for key in r2.PREDICTOR_NAME:
        assert not CODE.search(r2.PREDICTOR_NAME[key])


def test_s14_rule_marks_differ_in_shape_and_fill_as_well_as_colour():
    styles = {rule: (spec["marker"], spec["filled"], spec["color"])
              for rule, spec in r2.FIG6_STYLE.items()}
    assert set(styles) == set(r2.FIG6_RULES)
    assert len(set(styles.values())) == 5
    assert len({(spec["marker"], spec["filled"]) for spec in r2.FIG6_STYLE.values()}) == 5
    for rule in ("P1", "P3v"):  # the same marks as Figure 5
        assert r2.FIG6_STYLE[rule]["marker"] == r2.RULE_STYLE[rule]["marker"]
        assert r2.FIG6_STYLE[rule]["color"] == r2.RULE_STYLE[rule]["color"]


def test_s14_learned_rule_colour_stays_apart_from_the_other_three():
    distance = _ciede2000_reference()
    for other in (r2.KEY, r2.ACCENT3, r2.INK):
        assert distance(r2.LEARNED, other) >= 17.0, f"{r2.LEARNED} is too close to {other}"


def test_a_changed_digest_value_moves_s14_marks(digests):
    changed = copy.deepcopy(digests)
    nested = changed["arms"]["arms"]["ngram5_kn"]["nested"]
    nested["true_choice_on_permuted"]["P4v"]["accuracy"]["estimate"] += 0.01
    nested["true"]["P1"]["mean_seconds"]["estimate"] += 0.5
    block = changed["intervention"]["by_decoder"]["swlda8"]
    block["partial_conventional"]["neural_top_p"]["oriented_rho_interval"]["estimate"] += 0.02
    changed["identifiability"]["counterexample"]["A"]["ncf"] += 0.01
    fig = _draw("eFigure14", changed)
    fig.canvas.draw()
    c = _f6_axes(fig, "Seconds per selection")
    _, y, _, _ = _errorbar_xy(c.containers[r2.FIG6_RULES.index("P4v")])
    original = digests["arms"]["arms"]["ngram5_kn"]["nested"]["true_choice_on_permuted"]
    assert y == pytest.approx(100 * (original["P4v"]["accuracy"]["estimate"] + 0.01))
    x, _, _, _ = _errorbar_xy(c.containers[0])
    assert x == pytest.approx(
        digests["arms"]["arms"]["ngram5_kn"]["nested"]["true"]["P1"]["mean_seconds"]["estimate"] + 0.5)
    forest = _f6_axes(fig, "Oriented partial Spearman")
    x, _, _, _ = _errorbar_xy(forest.containers[2 + list(block["partial_conventional"]).index("neural_top_p")])
    old = digests["intervention"]["by_decoder"]["swlda8"]["partial_conventional"]["neural_top_p"]
    assert x == pytest.approx(old["oriented_rho_interval"]["estimate"] + 0.02)
    a_axes = _scenario_axes(fig)[0]
    assert f"{digests['identifiability']['counterexample']['A']['ncf'] + 0.01:.3f}" in " ".join(
        t.get_text() for t in a_axes.texts)
    plt.close(fig)


def test_s14_refuses_a_trade_off_whose_two_tests_use_different_settings(digests):
    changed = copy.deepcopy(digests)
    changed["headlines"]["holm"]["tests"]["Q3"]["description"]["scope"] = "permuted"
    with pytest.raises(ValueError, match="different settings"):
        _draw("eFigure14", changed)


def test_s14_states_which_interval_each_test_uses(figures, digests):
    tests = digests["headlines"]["holm"]["tests"]
    note = _text_by_gid(figures["eFigure14"], "q-interval-note")
    assert f"{tests['Q2']['interval_replicates']:,} replicates" in note
    assert f"{tests['Q3']['interval_replicates']:,} replicates" in note
    assert tests["Q2"]["interval_replicates"] == 200 and tests["Q3"]["interval_replicates"] == 2000


def test_s14_the_q1_note_shows_the_refit_interval_and_the_fixed_one_is_in_the_forest(
        figures, digests):
    block = digests["intervention"]["by_decoder"]["swlda8"]
    refit = block["q1"]["refit_check"]["refit_percentile_interval"]
    holm = digests["headlines"]["holm"]["tests"]["Q1"]
    assert holm["ci_low"] == refit["ci_low"] and holm["ci_high"] == refit["ci_high"]
    note = _text_by_gid(figures["eFigure14"], "q1-note")
    assert r2.signed(refit["ci_low"], 2) in note and f"{refit['ci_high']:.2f}" in note
    forest = _f6_axes(figures["eFigure14"], "Oriented partial Spearman")
    _, _, refit_range, _ = _errorbar_xy(forest.containers[0])   # the primary row is Q1's
    assert refit_range == pytest.approx((refit["ci_low"], refit["ci_high"]))
    _, _, fixed_range, _ = _errorbar_xy(forest.containers[1])
    assert fixed_range == pytest.approx((block["q1"]["oriented_rho_interval"]["ci_low"],
                                         block["q1"]["oriented_rho_interval"]["ci_high"]))


def test_s14_mutated_headline_p_changes_the_printed_note(digests):
    changed = copy.deepcopy(digests)
    changed["headlines"]["holm"]["tests"]["Q2"]["holm_adjusted_p"] = 0.5
    fig = _draw("eFigure14", changed)
    fig.canvas.draw()
    assert "Holm-adjusted p = 0.5" in _text_by_gid(fig, "q2-result")
    plt.close(fig)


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
    seen = 0
    for text in _visible_texts(figures[name]):
        if "$" in text.get_text():
            seen += 1
            smallest = _mathtext_min_pt(text.get_text(), float(text.get_fontsize()))
            assert smallest >= MATHTEXT_FLOOR_PT, (
                f"{name}: {text.get_text()!r} draws a {smallest:.2f} pt glyph")
            assert float(text.get_fontsize()) <= TEXT_CEILING_PT
    if name == "eFigure14":
        assert seen >= 3, "the log axis of panel b draws its exponents as mathtext"


def test_s14_a_cell_with_one_selection_differs_from_a_blank_cell_and_from_the_grid(figures):
    from matplotlib.colors import to_hex

    distance = _ciede2000_reference()
    one_selection = to_hex(r2.HEAT_CMAP(0.0))          # LogNorm(vmin=1): a count of 1 maps to 0
    assert distance(one_selection, "#FFFFFF") >= 10.0
    assert distance(one_selection, r2.GRID) >= 10.0
    heat = _f6_axes(figures["eFigure14"], "Prior share (1")
    assert not any(line.get_visible() for line in heat.get_xgridlines() + heat.get_ygridlines())


def test_s14_panel_b_x_labels_hang_at_one_height(figures):
    fig = figures["eFigure14"]
    renderer = fig.canvas.get_renderer()
    axes = [_f6_axes(fig, "Prior share (1"), _f6_axes(fig, "Prior share by quintile"),
            *_forest_pair(fig)]
    tops = [a.xaxis.label.get_window_extent(renderer).y1 for a in axes]
    assert (max(tops) - min(tops)) / fig.dpi * 72 <= 0.5, tops


def test_s14_spells_out_ncf_and_delta_and_never_calls_a_result_null(figures):
    text = _norm(" ".join(t.get_text() for t in _visible_texts(figures["eFigure14"])))
    assert "neural contribution fraction" in text
    assert "NCF is the neural contribution fraction; prior share is 1 \u2212 NCF" in text
    assert "\u0394 is how often replacing the context (P) changes the emitted character" in text
    assert "null" not in text.lower()
    assert text.count("no difference detected") == 2          # Q2 and Q3
    assert text.count("No association detected") == 1         # Q1
    for question in ("Q1", "Q2", "Q3"):
        assert question in text


# ------------------------------------------------------------------------------------ S10
REF = "Qwen/Qwen2.5-32B"
GRAM = "ngram5_kn"
DECODER = "swlda8"
SERIES_PRIOR = {"reference": REF, "ngram": GRAM}
TARGET_SETS = ("conversational", "rare_names", "random_strings", "digit_strings")
POLICIES = ("none", "p0.8", "immediate")
POSITIONS = ("space", "word_start", "within_word")


def _scaled(block, scale=100.0):
    return (scale * block["estimate"], scale * block["ci_low"], scale * block["ci_high"])


def _s10_axes(fig, gid):
    found = [a for a in fig.axes if a.get_gid() == gid]
    assert len(found) == 1, f"expected one axes with gid {gid!r}, found {len(found)}"
    return found[0]


def _s10_marks(ax):
    """series -> {row index counted from the top: (estimate, low, high)} of what an axes draws.

    A series is one error-bar container; its points sit at row y plus a small offset for the
    series, so the row is the nearest whole number of the y position."""
    top = max(round(float(y)) for c in ax.containers for y in np.atleast_1d(c[0].get_ydata()))
    marks = {}
    for container in ax.containers:
        xs, ys = (np.atleast_1d(np.asarray(v, dtype=float)) for v in container[0].get_data())
        segments = container.lines[2][0].get_segments()
        assert len(segments) == len(xs)
        rows = {}
        for x, y, seg in zip(xs, ys, segments):
            rows[top - int(round(y))] = (float(x), float(seg[0][0]), float(seg[1][0]))
        marks[container.get_label()] = rows
    return marks


def _digest_cell(free, series, target_set, policy, block=None):
    root = free if block is None else free[block]
    return root["results"][target_set][SERIES_PRIOR[series]][DECODER][policy]


def _expect(values):
    """{row: interval} from a list of intervals or None for a missing one."""
    return {row: v for row, v in enumerate(values) if v is not None}


def _same(drawn, expected):
    assert drawn.keys() == expected.keys(), (sorted(drawn), sorted(expected))
    for row, values in expected.items():
        assert drawn[row] == pytest.approx(values, abs=1e-9), (row, drawn[row], values)


def _shift_every_interval(node, by):
    """A word-boundary-aware block for tests: the primary's summaries with every estimate and
    interval end moved by the same amount."""
    if isinstance(node, dict):
        return {k: (v + by if k in ("estimate", "ci_low", "ci_high") and isinstance(v, float)
                    and not isinstance(v, bool) else _shift_every_interval(v, by))
                for k, v in node.items()}
    if isinstance(node, list):
        return [_shift_every_interval(v, by) for v in node]
    return node


def _with_word_boundary_block(free, by=0.003):
    changed = copy.deepcopy(free)
    changed["word_boundary_aware"] = {
        "prior": REF,
        "results": {ts: {REF: _shift_every_interval(free["results"][ts][REF], by)}
                    for ts in free["results"]},
        "secondary": {REF: _shift_every_interval(free["secondary"][REF], by)},
    }
    return changed


def _with_free(digests, free):
    changed = dict(digests)
    changed["free"] = free
    return changed


def _all_text(fig):
    return " ".join(_norm(t.get_text()) for t in _visible_texts(fig))


@pytest.fixture(scope="module")
def free(digests):
    return digests["free"]


@pytest.fixture(scope="module")
def s10(figures):
    return figures["eFigure10"]


def test_the_digest_in_hand_has_no_word_boundary_block(free):
    """The figure is built before the sensitivity run lands; these tests then cover the build
    without the block."""
    assert "word_boundary_aware" not in free


# ------------- every plotted value is the digest's own, panel by panel
@pytest.mark.parametrize("measure", ["phantom_agreement", "prior_capture",
                                     "accuracy_change_from_prior"])
def test_s10_panel_a_plots_each_target_sets_character_outcomes(s10, free, measure):
    marks = _s10_marks(_s10_axes(s10, f"s10-a-{measure}"))
    assert set(marks) == {"reference", "ngram"}
    for series in marks:
        _same(marks[series], _expect([
            _scaled(_digest_cell(free, series, ts, "none")["character"][measure])
            for ts in TARGET_SETS]))


def test_s10_panel_b_plots_the_position_outcomes_and_the_double_space_share(s10, free):
    marks = _s10_marks(_s10_axes(s10, "s10-b-position"))
    for series in marks:
        cell = _digest_cell(free, series, "conversational", "none")
        _same(marks[series], _expect([
            _scaled(cell["character_by_position"][p]["accuracy_change_from_prior"])
            for p in POSITIONS]))
    marks = _s10_marks(_s10_axes(s10, "s10-b-double_space"))
    for series in marks:
        cell = _digest_cell(free, series, "conversational", "none")
        _same(marks[series], _expect([_scaled(cell["space_after_space"]["double_space_share"])]))


@pytest.mark.parametrize("measure,scale", [("delivered_exactly", 100.0),
                                           ("any_prior_decided", 100.0),
                                           ("selections_per_message", 1.0)])
def test_s10_panel_d_plots_the_message_outcomes_by_correction_policy(s10, free, measure, scale):
    marks = _s10_marks(_s10_axes(s10, f"s10-d-{measure}"))
    assert set(marks) == {"reference", "ngram"}
    for series in marks:
        _same(marks[series], _expect([
            _scaled(_digest_cell(free, series, "conversational", pol)["message"][measure], scale)
            for pol in POLICIES]))


def test_s10_panel_c_plots_error_propagation_overall_and_within_positions(s10, free):
    marks = _s10_marks(_s10_axes(s10, "s10-c-propagation"))
    key = "capture_after_uncorrected_minus_after_correct"
    for series in marks:
        cell = _digest_cell(free, series, "conversational", "none")
        blocks = [cell["error_propagation"][key]] + [
            cell["character_by_position"][p]["error_propagation"][key] for p in POSITIONS]
        _same(marks[series], _expect([_scaled(b) for b in blocks]))


@pytest.mark.parametrize("gid,key", [("s10-e-accuracy", "accuracy"),
                                     ("s10-e-n_flashes", "n_flashes"),
                                     ("s10-e-selections", "selections"),
                                     ("s10-e-seconds", "seconds")])
def test_s10_panel_e_plots_the_stopping_contrast_of_the_reference_prior(s10, free, gid, key):
    marks = _s10_marks(_s10_axes(s10, gid))
    assert set(marks) == {"reference"}
    contrast = free["secondary"][REF][DECODER]["immediate"]["contrasts"]["P2v_minus_P1"][key]
    scale = 100.0 if key == "accuracy" else 1.0
    _same(marks["reference"], {0: _scaled(contrast, scale)})


def test_s10_plots_the_values_the_brief_reports(s10):
    """Headline values read off the marks, to three decimals (fractions) or one decimal."""
    def at(gid, series, row, scale=100.0):
        return _s10_marks(_s10_axes(s10, gid))[series][row][0] / scale

    assert at("s10-a-accuracy_change_from_prior", "reference", 0) == pytest.approx(-0.023, abs=5e-4)
    assert at("s10-a-phantom_agreement", "reference", 0) == pytest.approx(0.032, abs=5e-4)
    assert at("s10-a-prior_capture", "reference", 0) == pytest.approx(0.055, abs=5e-4)
    assert at("s10-a-accuracy_change_from_prior", "ngram", 2) == pytest.approx(-0.140, abs=5e-4)
    assert at("s10-b-position", "reference", 0) == pytest.approx(0.100, abs=5e-4)
    assert at("s10-b-position", "reference", 1) == pytest.approx(-0.128, abs=5e-4)
    assert at("s10-b-position", "reference", 2) == pytest.approx(-0.024, abs=5e-4)
    assert at("s10-b-double_space", "reference", 0) == pytest.approx(0.046, abs=5e-4)
    assert at("s10-d-any_prior_decided", "reference", 0) == pytest.approx(0.676, abs=5e-4)
    assert at("s10-d-delivered_exactly", "reference", 2) == pytest.approx(0.916, abs=5e-4)
    assert at("s10-d-selections_per_message", "reference", 2, 1.0) == pytest.approx(76.7, abs=0.05)
    assert at("s10-d-selections_per_message", "reference", 0, 1.0) == pytest.approx(32.4, abs=0.05)
    assert at("s10-c-propagation", "reference", 0) == pytest.approx(-0.022, abs=5e-4)
    assert at("s10-c-propagation", "ngram", 0) == pytest.approx(0.230, abs=5e-4)
    assert at("s10-c-propagation", "reference", 3) == pytest.approx(0.021, abs=5e-4)
    assert at("s10-e-accuracy", "reference", 0) == pytest.approx(0.091, abs=5e-4)
    assert at("s10-e-n_flashes", "reference", 0, 1.0) == pytest.approx(10.9, abs=0.05)
    assert at("s10-e-selections", "reference", 0, 1.0) == pytest.approx(-21.0, abs=0.05)
    assert at("s10-e-seconds", "reference", 0, 1.0) == pytest.approx(-126.1, abs=0.05)


def test_a_changed_digest_value_moves_the_s10_mark(digests):
    free = copy.deepcopy(digests["free"])
    cell = free["results"]["rare_names"][GRAM][DECODER]["none"]
    cell["character"]["accuracy_change_from_prior"]["estimate"] += 0.01
    cell["character"]["accuracy_change_from_prior"]["ci_high"] += 0.01
    free["secondary"][REF][DECODER]["immediate"]["contrasts"]["P2v_minus_P1"]["selections"][
        "estimate"] += 3.0
    fig = _draw("eFigure10", _with_free(digests, free))
    fig.canvas.draw()
    moved = _s10_marks(_s10_axes(fig, "s10-a-accuracy_change_from_prior"))["ngram"][1]
    original = digests["free"]["results"]["rare_names"][GRAM][DECODER]["none"]["character"]
    assert moved[0] == pytest.approx(100 * (original["accuracy_change_from_prior"]["estimate"] + 0.01))
    assert moved[2] == pytest.approx(100 * (original["accuracy_change_from_prior"]["ci_high"] + 0.01))
    stop = digests["free"]["secondary"][REF][DECODER]["immediate"]["contrasts"]["P2v_minus_P1"]
    assert _s10_marks(_s10_axes(fig, "s10-e-selections"))["reference"][0][0] == pytest.approx(
        stop["selections"]["estimate"] + 3.0)
    plt.close(fig)


def test_s10_leaves_out_an_interval_the_digest_does_not_have_instead_of_drawing_zero(digests):
    free = copy.deepcopy(digests["free"])
    block = free["results"]["conversational"][REF][DECODER]["none"]["character_by_position"][
        "word_start"]["error_propagation"]["capture_after_uncorrected_minus_after_correct"]
    block.update(estimate=None, ci_low=None, ci_high=None, n_participants=0)
    fig = _draw("eFigure10", _with_free(digests, free))
    fig.canvas.draw()
    marks = _s10_marks(_s10_axes(fig, "s10-c-propagation"))["reference"]
    assert sorted(marks) == [0, 1, 3], "row 2 (word starts) has no interval and is left blank"
    plt.close(fig)


def test_s10_refuses_an_estimate_outside_its_own_interval(digests):
    free = copy.deepcopy(digests["free"])
    block = free["results"]["conversational"][REF][DECODER]["none"]["character"]["prior_capture"]
    block["estimate"] = block["ci_low"] - 0.01
    with pytest.raises(ValueError, match="outside its interval"):
        _draw("eFigure10", _with_free(digests, free))


# ------------- the reserved word-boundary-aware series
def _legend_labels(fig):
    return [t.get_text() for legend in fig.legends for t in legend.get_texts()]


def test_s10_builds_without_the_word_boundary_block_and_omits_its_slot(s10, free):
    assert "word_boundary_aware" not in free
    for axes in s10.axes:
        assert {c.get_label() for c in axes.containers} <= {"reference", "ngram"}
    assert "pending" not in _all_text(s10).lower()
    assert not [label for label in _legend_labels(s10) if "word-boundary" in label.lower()]
    # two series share a group symmetrically, so no space is held back for a third
    marks = _s10_axes(s10, "s10-a-accuracy_change_from_prior").containers
    offsets = {c.get_label(): float(c[0].get_ydata()[0]) % 1 for c in marks}
    assert offsets["reference"] + offsets["ngram"] == pytest.approx(1.0)


def test_s10_draft_mode_says_pending_and_the_default_build_does_not(digests):
    draft = _draw("eFigure10", digests, draft=True)
    draft.canvas.draw()
    text = _all_text(draft).lower()
    assert "pending" in text and "word-boundary-aware" in text
    assert [label for label in _legend_labels(draft) if "word-boundary" in label.lower()]
    for axes in draft.axes:
        assert {c.get_label() for c in axes.containers} <= {"reference", "ngram"}, (
            "a pending slot draws no marks")
    default = _draw("eFigure10", digests)
    default.canvas.draw()
    assert "pending" not in _all_text(default).lower()
    plt.close(draft)
    plt.close(default)


def test_s10_draft_mode_reserves_the_slot_so_the_third_series_does_not_move_the_others(digests):
    draft = _draw("eFigure10", digests, draft=True)
    filled = _draw("eFigure10", _with_free(digests, _with_word_boundary_block(digests["free"])))
    for fig in (draft, filled):
        fig.canvas.draw()
    for gid in ("s10-a-accuracy_change_from_prior", "s10-b-position", "s10-c-propagation"):
        reserved = {c.get_label(): list(np.asarray(c[0].get_ydata(), dtype=float))
                    for c in _s10_axes(draft, gid).containers}
        occupied = {c.get_label(): list(np.asarray(c[0].get_ydata(), dtype=float))
                    for c in _s10_axes(filled, gid).containers}
        assert reserved["reference"] == pytest.approx(occupied["reference"])
        assert reserved["ngram"] == pytest.approx(occupied["ngram"])
    plt.close(draft)
    plt.close(filled)


def test_s10_draws_the_word_boundary_series_from_its_digest_block_when_it_exists(digests):
    free = _with_word_boundary_block(digests["free"], by=0.003)
    fig = _draw("eFigure10", _with_free(digests, free))
    fig.canvas.draw()
    assert "pending" not in _all_text(fig).lower()
    assert [label for label in _legend_labels(fig) if "word-boundary" in label.lower()]
    for measure in ("phantom_agreement", "prior_capture", "accuracy_change_from_prior"):
        marks = _s10_marks(_s10_axes(fig, f"s10-a-{measure}"))
        assert set(marks) == {"reference", "word_boundary", "ngram"}
        _same(marks["word_boundary"], _expect([
            _scaled(_digest_cell(free, "reference", ts, "none", "word_boundary_aware")["character"][
                measure]) for ts in TARGET_SETS]))
        for row, values in marks["word_boundary"].items():
            assert values[0] == pytest.approx(marks["reference"][row][0] + 0.3)
    marks = _s10_marks(_s10_axes(fig, "s10-b-position"))["word_boundary"]
    cell = _digest_cell(free, "reference", "conversational", "none", "word_boundary_aware")
    _same(marks, _expect([_scaled(cell["character_by_position"][p]["accuracy_change_from_prior"])
                          for p in POSITIONS]))
    stop = free["word_boundary_aware"]["secondary"][REF][DECODER]["immediate"]["contrasts"][
        "P2v_minus_P1"]["accuracy"]
    drawn = _s10_marks(_s10_axes(fig, "s10-e-accuracy"))["word_boundary"]
    assert drawn.keys() == {0}
    assert drawn[0] == pytest.approx(_scaled(stop))
    plt.close(fig)


def test_s10_word_boundary_series_differs_from_the_primary_by_fill_not_only_by_colour():
    spec = r2.S10_SERIES
    assert spec["word_boundary"]["color"] == spec["reference"]["color"]
    assert spec["reference"]["filled"] and not spec["word_boundary"]["filled"]
    shapes = {(s["marker"], s["filled"]) for s in spec.values()}
    assert len(shapes) == len(spec), "two series share marker shape and fill"


def test_s10_series_colours_stay_apart_and_keep_contrast():
    distance = _ciede2000_reference()
    reference, gram = r2.S10_SERIES["reference"]["color"], r2.S10_SERIES["ngram"]["color"]
    assert distance(reference, gram) >= 17.0
    for series in r2.S10_SERIES.values():
        assert _contrast(series["color"]) >= 3.0


# ------------- plain names and units
def test_s10_names_every_target_set_policy_and_position_the_digest_holds(free):
    for target_set in free["results"]:
        assert target_set in r2.TARGET_SET_NAME
    for policy in free["policies"] if "policies" in free else POLICIES:
        assert policy in r2.POLICY_NAME
    cell = _digest_cell(free, "reference", "conversational", "none")
    for position in POSITIONS:
        assert position in cell["character_by_position"] and position in r2.POSITION_NAME
    names = list(r2.TARGET_SET_NAME.values()) + list(r2.POLICY_NAME.values())
    assert len(set(names)) == len(names)


def test_s10_x_axis_labels_carry_their_units(s10):
    labels = [a.get_xlabel().replace("\n", " ") for a in s10.axes if a.get_xlabel().strip()]
    assert labels
    unit = re.compile(r"percentage points|\(%\)|% of|per selection|per message|flashes", re.I)
    for label in labels:
        assert unit.search(label), f"S10 axis label {label!r} states no unit"


def test_s10_says_which_decoder_and_what_the_bars_are(s10):
    text = _all_text(s10)
    assert r2.DECODER_NAME["swlda8"] in text
    assert "95% CI" in text


def test_s10_note_counts_come_from_the_digest(s10, free):
    text = _all_text(s10)
    assert f"{free['sample']['conversational']['n_participants']} participants" in text
    assert f"{free['bootstrap']['n_replicates']:,}" in text
    for target_set in TARGET_SETS:
        assert f"{free['sample'][target_set]['n_messages']:,}" in text


def test_the_free_composition_digest_loads_only_when_the_file_exists(tmp_path, monkeypatch):
    monkeypatch.setattr(r2, "DIGESTS", tmp_path)
    monkeypatch.setattr(r2, "_load_required", lambda: {"ladder": {}})
    assert "free" not in r2.load_digests()
    (tmp_path / "free_composition_digest.json").write_text('{"code_sha": "abc"}')
    assert r2.load_digests()["free"] == {"code_sha": "abc"}


# ------------- reading order, terms, counts, net time
def _letter_order(fig):
    """The panel letters in reading order: top to bottom, and left to right within a row."""
    letters = [(t.get_text(), t.get_window_extent(fig.canvas.get_renderer()))
               for t in _letter_texts(fig)]
    row_tolerance = 0.1 * fig.dpi        # a tenth of an inch
    ordered = sorted(letters, key=lambda item: -item[1].y1)
    rows, current = [], [ordered[0]]
    for item in ordered[1:]:
        if abs(current[-1][1].y1 - item[1].y1) <= row_tolerance:
            current.append(item)
        else:
            rows.append(current)
            current = [item]
    rows.append(current)
    return "".join(letter for row in rows for letter, box in sorted(row, key=lambda i: i[1].x0))


def test_s10_panel_letters_read_left_to_right_and_top_to_bottom(s10):
    s10.canvas.draw()
    assert _letter_order(s10) == "abcde"


def test_the_letter_order_check_catches_the_old_order():
    """Guard for the guard: a figure that reads a, b, d, c, e is reported by this measure."""
    class Box:
        def __init__(self, x0, y1):
            self.x0, self.y1 = x0, y1

    rows = [[("a", Box(0, 100))], [("b", Box(0, 80)), ("d", Box(50, 80))],
            [("c", Box(0, 60))], [("e", Box(0, 40))]]
    flat = "".join(letter for row in rows for letter, _ in sorted(row, key=lambda i: i[1].x0))
    assert flat == "abdce" != "abcde"


def test_s10_says_flashes_per_emission_not_per_selection(s10, free):
    labels = [a.get_xlabel() for a in s10.axes if a.get_gid() == "s10-e-n_flashes"]
    assert labels == ["Flashes per\nemission"]
    assert "Flashes per selection" not in _all_text(s10)
    assert "one selection that emitted a symbol" in free["definitions"]["emission"]


def _propagation_blocks(free):
    key = "capture_after_uncorrected_minus_after_correct"
    blocks = []
    for series in ("reference", "ngram"):
        cell = _digest_cell(free, series, "conversational", "none")
        blocks += [cell["error_propagation"][key]] + [
            cell["character_by_position"][p]["error_propagation"][key] for p in POSITIONS]
    return blocks


def test_s10_error_propagation_states_how_many_participants_it_rests_on(s10, free):
    counted = [b["n_participants"] for b in _propagation_blocks(free) if b["estimate"] is not None]
    total = free["sample"]["conversational"]["n_participants"]
    assert (min(counted), max(counted)) == (35, 44) and total == 47
    note = _text_by_gid(s10, "s10-propagation-n")
    assert f"{min(counted)} to {max(counted)} of {total} participants" in note
    assert "after an uncorrected error and after a correct character" in note


def test_s10_adds_the_net_time_per_message_and_says_it_includes_zero(s10, free):
    block = free["secondary"][REF][DECODER]["immediate"]["contrasts"]["P2v_minus_P1"]["seconds"]
    marks = _s10_marks(_s10_axes(s10, "s10-e-seconds"))
    assert marks["reference"][0] == pytest.approx(
        (block["estimate"], block["ci_low"], block["ci_high"]))
    assert block["ci_low"] < 0.0 < block["ci_high"]
    note = _text_by_gid(s10, "s10-note")
    assert (f"Net time per message: {r2.signed(block['estimate'], 0)} s (95% CI "
            f"{r2.signed(block['ci_low'], 0)} to +{block['ci_high']:.0f}), which includes zero"
            ) in note
    assert any(t.get_text() == "Seconds\nper message" for t in
               [_s10_axes(s10, "s10-e-seconds").xaxis.label])


def test_s10_note_says_panel_e_shows_the_reference_prior_only(s10):
    assert "shows the Qwen2.5-32B prior only" in _text_by_gid(s10, "s10-note")


def test_s10_note_says_how_many_digit_strings_are_distinct(s10, free):
    note = _text_by_gid(s10, "s10-note")
    digit = free["sample"]["digit_strings"]
    assert (f"{digit['n_messages']:,} digit-string messages ({digit['n_distinct_messages']:,} "
            "distinct)") in note
    assert (digit["n_messages"], digit["n_distinct_messages"]) == (1316, 28)
    for target_set in ("conversational", "rare_names", "random_strings"):
        block = free["sample"][target_set]
        assert block["n_distinct_messages"] == block["n_messages"], "a set that repeats messages"
    assert "distinct)" not in note.replace("(28 distinct)", "")


def test_s10_gives_the_double_space_counts_of_both_priors(s10, free):
    note = _text_by_gid(s10, "s10-double-counts")
    for series, label in (("reference", "Qwen2.5-32B prior"), ("ngram", "5-gram KN prior")):
        cell = _digest_cell(free, series, "conversational", "none")["space_after_space"]
        assert f"{cell['n_double_space']:,} of {cell['n_emissions']:,} ({label})" in note
    gram = _digest_cell(free, "ngram", "conversational", "none")["space_after_space"]
    assert (gram["n_double_space"], gram["n_emissions"]) == (3, 104285)


def test_s10_defines_corrected_and_overturned_as_the_code_does(s10):
    note = _text_by_gid(s10, "s10-definitions")
    assert ("Corrected: the fused emission is the target character although the neural "
            "choice is wrong") in note
    assert "Overturned: the neural choice is right but the fused emission is wrong" in note
    source = (PROJECT / "authorship" / "attribution.py").read_text()
    assert '"phantom_agreement": bool(fused_correct and not neural_correct)' in source
    assert '"prior_capture": bool(neural_correct and not fused_correct)' in source


def test_s10_spells_out_kn_in_the_legend(s10):
    labels = _legend_labels(s10)
    assert "5-gram Kneser-Ney (KN) prior" in labels
    assert not [t for t in _visible_texts(s10) if "KN" in t.get_text()
                and "Kneser-Ney (KN)" not in t.get_text() and t.get_gid() != "s10-double-counts"
                and t.get_gid() != "s10-note"]


# ================================================================ Figure 7 and Figure S11 (eFigure11)
# Figure 7: the conversational accuracy-speed frontiers. Figure S11: the early-warning readings. Parts that
# are computed on a GPU (the reference prior's frontier, the early-warning primary) are marked pending when
# their digest blocks are missing; synthetic digests stand in.
QWEN = r2.REFERENCE_PRIOR
F7_RULES = ("P0", "P1", "P2v", "P3v", "P4v", "P6v")


def _by_gid(fig, gid):
    found = [a for a in fig.findobj(lambda a: getattr(a, "get_gid", lambda: None)() == gid)]
    return found


def _one(fig, gid):
    found = _by_gid(fig, gid)
    assert len(found) == 1, f"expected one artist with gid {gid!r}, found {len(found)}"
    return found[0]


def _xy(line):
    return [float(v) for v in line.get_xdata()], [float(v) for v in line.get_ydata()]


def _with_reference_frontier(frontier, shift=0.004, first_character=False):
    fr = copy.deepcopy(frontier)
    for section, value in list(fr.items()):
        if isinstance(value, dict) and "ngram5_kn" in value and section != "runs":
            value[QWEN] = copy.deepcopy(value["ngram5_kn"])
    for rows in fr["curves"][QWEN].values():
        for row in rows:
            row["accuracy_per_attempt"] += shift
    fr["settings"][QWEN]["prior_meta"] = {"prior": QWEN, "word_boundary_aware": True}
    fr["priors"] = sorted(set(fr["priors"]) | {QWEN})
    fr["pending_priors"] = {}
    # the first-character block only where the test asks for it
    fr["curves"].pop(r2.FIRST_CHARACTER_PRIOR, None)
    fr["priors"] = [p for p in fr["priors"] if p != r2.FIRST_CHARACTER_PRIOR]
    if first_character:
        fr["curves"][r2.FIRST_CHARACTER_PRIOR] = {
            rule: [dict(row, accuracy_per_attempt=row["accuracy_per_attempt"] - 0.01)
                   for row in fr["curves"][QWEN][rule]] for rule in r2.F7_FIRST_CHARACTER_RULES}
    return fr


def _draw_with(name, digests, key, value):
    changed = dict(digests)
    changed[key] = value
    fig = _draw(name, changed)
    fig.canvas.draw()
    return fig


@pytest.fixture(scope="module")
def frontier(digests):
    return digests["frontier"]


@pytest.fixture(scope="module")
def early(digests):
    return digests["early_warning"]


def test_the_new_digests_load_only_when_their_files_exist(tmp_path, monkeypatch):
    monkeypatch.setattr(r2, "DIGESTS", tmp_path)
    monkeypatch.setattr(r2, "_load_required", lambda: {"ladder": {}})
    loaded = r2.load_digests()
    assert "frontier" not in loaded and "early_warning" not in loaded
    (tmp_path / "conversational_frontier_digest.json").write_text('{"kind": "f"}')
    (tmp_path / "ncf_early_warning_digest.json").write_text('{"kind": "e"}')
    loaded = r2.load_digests()
    assert loaded["frontier"] == {"kind": "f"} and loaded["early_warning"] == {"kind": "e"}


# ------------- Figure 7
def test_figure7_panel_b_plots_every_rules_5gram_frontier_exactly(figures, frontier):
    fig = figures["Figure7"]
    for rule in F7_RULES:
        rows = frontier["curves"]["ngram5_kn"][rule]
        x, y = _xy(_one(fig, f"f7-b-curve-{rule}"))
        assert x == [row["flashes_per_attempt"] for row in rows]
        assert y == [100 * row["accuracy_per_attempt"] for row in rows]
        assert _one(fig, f"f7-b-curve-{rule}").get_linestyle() == "-"


def test_figure7_transferred_points_are_hollow_and_the_emitted_context_points_are_overlaid(figures, frontier):
    fig = figures["Figure7"]
    shown = []
    for rule in F7_RULES:
        node = frontier["transferred_points"]["ngram5_kn"][rule]
        line = _one(fig, f"f7-b-transferred-correct_prefix-{rule}")
        assert _xy(line) == ([node["correct_prefix"]["flashes_per_attempt"]["estimate"]],
                             [100 * node["correct_prefix"]["accuracy_per_attempt"]["estimate"]])
        assert line.get_markerfacecolor() == "none", f"{rule}: transferred point is not hollow"
        dx = node["emitted"]["flashes_per_attempt"]["estimate"] - node["correct_prefix"]["flashes_per_attempt"]["estimate"]
        dy = 100 * (node["emitted"]["accuracy_per_attempt"]["estimate"]
                    - node["correct_prefix"]["accuracy_per_attempt"]["estimate"])
        if max(abs(dx), abs(dy)) >= r2.F7_EMITTED_VISIBLE:
            cross = _one(fig, f"f7-b-transferred-emitted-{rule}")
            assert cross.get_marker() == "x"
            assert _xy(cross) == ([node["emitted"]["flashes_per_attempt"]["estimate"]],
                                  [100 * node["emitted"]["accuracy_per_attempt"]["estimate"]])
            shown.append(rule)
        else:
            # it would sit on its hollow marker: not drawn, and the note says these rules moved by less
            assert not _by_gid(fig, f"f7-b-transferred-emitted-{rule}")
    assert shown == ["P1"]


FRONTIER_EMITTED = "ngram5_kn (emitted context)"


def test_figure7_panel_b_overlays_the_emitted_context_frontier_dashed(figures, frontier):
    if FRONTIER_EMITTED not in frontier["priors"]:
        pytest.skip("no emitted-context frontier in the digest")
    fig = figures["Figure7"]
    for rule in F7_RULES:
        rows = frontier["curves"][FRONTIER_EMITTED][rule]
        line = _one(fig, f"f7-b-emitted-curve-{rule}")
        assert _xy(line) == ([row["flashes_per_attempt"] for row in rows],
                             [100 * row["accuracy_per_attempt"] for row in rows])
        assert line.get_linestyle() == "--"
        assert line.get_color() == r2.F7_STYLE[rule]["color"]
    # the correct-prefix curves stay solid and unchanged
    for rule in F7_RULES:
        assert _one(fig, f"f7-b-curve-{rule}").get_linestyle() == "-"


def test_figure7_legend_and_note_state_both_context_modes(figures, frontier):
    if FRONTIER_EMITTED not in frontier["priors"]:
        pytest.skip("no emitted-context frontier in the digest")
    fig = figures["Figure7"]
    labels = [t.get_text() for legend in fig.legends for t in legend.get_texts()]
    assert "Correct prefix after a cap failure" in labels
    assert "Emitted text after a cap failure, panel b" in labels
    assert "First-character projection, panel a" in labels
    assert not any("primary" in label.lower() for label in labels)


def test_figure7_never_extrapolates_a_curve(figures, frontier):
    fig = figures["Figure7"]
    ax = _one(fig, "f7-b-curve-P1").axes
    for rule in F7_RULES:
        x, _ = _xy(_one(fig, f"f7-b-curve-{rule}"))
        assert len(x) == len(frontier["settings"]["ngram5_kn"]["tau_grid"])
        low, high = ax.get_xlim()
        assert low <= min(x) and max(x) <= high


def test_figure7_carries_no_in_art_caption_and_its_numbers_match_the_legend(figures, frontier):
    """The manuscript legend carries the caption; the art keeps only labels, and the threshold labels are written
    as the legend writes them (0.50 to 0.99)."""
    fig = figures["Figure7"]
    assert not _by_gid(fig, "f7-note")
    grid = frontier["settings"]["ngram5_kn"]["tau_grid"]
    taus = sorted({t.get_text() for t in _visible_texts(fig) if t.get_text().startswith("\u03c4 = ")})
    assert taus == sorted({f"\u03c4 = {grid[0]:.2f}", f"\u03c4 = {grid[-1]:.2f}"})
    for text in _visible_texts(fig):
        assert len(_norm(text.get_text())) < 120, f"a caption-length text remains in the art: {text.get_text()[:60]!r}"


def test_figure7_marks_the_first_character_copy_spelling_points(figures, frontier):
    if r2.FIRST_CHARACTER_PRIOR not in frontier["priors"]:
        pytest.skip("no first-character block in the digest")
    fig = figures["Figure7"]
    for rule in r2.F7_FIRST_CHARACTER_RULES:
        node = frontier["transferred_points"][r2.FIRST_CHARACTER_PRIOR][rule]["correct_prefix"]
        mark = _one(fig, f"f7-a-first-character-transferred-{rule}")
        assert _xy(mark) == ([node["flashes_per_attempt"]["estimate"]], [100 * node["accuracy_per_attempt"]["estimate"]])
        assert mark.get_markerfacecolor() == "none" and mark.get_marker() == r2.F7_STYLE[rule]["marker"]
    p1 = frontier["transferred_points"][r2.FIRST_CHARACTER_PRIOR]["P1"]["correct_prefix"]
    # the point the manuscript quotes (74.1% at 59.3 flashes)
    assert (f"{100 * p1['accuracy_per_attempt']['estimate']:.1f}", f"{p1['flashes_per_attempt']['estimate']:.1f}") == ("74.1", "59.3")
    title = [a for a in fig.axes if a.get_gid() == "f7-a"][0].get_title(loc="left")
    assert "word-boundary (solid)" in _norm(title) and "first-character (dashed)" in _norm(title)


def test_figure7_marks_the_reference_prior_pending_while_its_block_is_missing(figures, frontier):
    fig = figures["Figure7"]
    if QWEN in frontier["priors"]:
        pytest.skip("the reference prior's block exists")
    assert "pending" in _text_by_gid(fig, "f7-a-pending").lower()
    assert not _by_gid(fig, "f7-a-curve-P1")


def test_figure7_fills_panel_a_once_the_reference_block_exists(digests, frontier):
    fr = _with_reference_frontier(frontier)
    fig = _draw_with("Figure7", digests, "frontier", fr)
    assert not _by_gid(fig, "f7-a-pending")
    for rule in F7_RULES:
        line = _one(fig, f"f7-a-curve-{rule}")
        assert _xy(line)[1] == [100 * row["accuracy_per_attempt"] for row in fr["curves"][QWEN][rule]]
        assert line.get_linestyle() == "-"
    # no first-character block yet: its two curves are marked pending
    assert "pending" in _text_by_gid(fig, "f7-a-first-character-pending").lower()
    plt.close(fig)
    fr = _with_reference_frontier(frontier, first_character=True)
    fig = _draw_with("Figure7", digests, "frontier", fr)
    assert not _by_gid(fig, "f7-a-first-character-pending")
    for rule in r2.F7_FIRST_CHARACTER_RULES:
        line = _one(fig, f"f7-a-first-character-{rule}")
        assert line.get_linestyle() == "--"
        assert _xy(line)[1] == [100 * row["accuracy_per_attempt"]
                                for row in fr["curves"][r2.FIRST_CHARACTER_PRIOR][rule]]
    plt.close(fig)


def test_figure7_a_changed_digest_value_moves_the_mark(digests, frontier):
    fr = copy.deepcopy(frontier)
    fr["curves"]["ngram5_kn"]["P3v"][4]["accuracy_per_attempt"] += 0.02
    fig = _draw_with("Figure7", digests, "frontier", fr)
    assert _xy(_one(fig, "f7-b-curve-P3v"))[1][4] == 100 * fr["curves"]["ngram5_kn"]["P3v"][4]["accuracy_per_attempt"]
    plt.close(fig)


def test_figure7_rules_differ_in_marker_as_well_as_colour_and_keep_contrast():
    distance = _ciede2000_reference()
    styles = r2.F7_STYLE
    assert set(styles) == set(F7_RULES)
    assert len({s["marker"] for s in styles.values()}) == len(styles)
    for one, two in itertools.combinations(styles.values(), 2):
        assert distance(one["color"], two["color"]) >= 17.0
    for style in styles.values():
        assert _contrast(style["color"]) >= 3.0


def test_figure7_axis_labels_carry_their_units(figures):
    labels = _axis_labels(figures["Figure7"])
    assert "Flashes per attempt" in labels and "Accuracy per attempt (%)" in labels


# ------------- Figure S11 (eFigure11)
S11_CELLS = [(c, p) for c in ("true", "permuted") for p in (QWEN, "ngram5_kn")]


def _s11_key(context, prior):
    return f"{context}-{'reference' if prior == QWEN else 'ngram'}"


def _primary_filled(early):
    ew = copy.deepcopy(early)
    cell = copy.deepcopy(ew["secondary"]["copy_spelling"]["true"]["ngram5_kn"])
    for arm in cell["arms"].values():
        arm["accuracy"]["estimate"] += 0.001
    ew["primary"] = {**cell["contrasts"]["ncf_minus_baseline"]["accuracy"], "setting": cell,
                     "target_mean_flashes": cell["target"]["mean_flashes"]}
    ew["projection_used"]["primary"] = {"projection": "word_boundary", "caches": {}}
    return ew


def test_s11_plots_each_copy_spelling_cells_readings_exactly(figures, early):
    fig = figures["eFigure11"]
    for context, prior in S11_CELLS:
        cell = early["secondary"]["copy_spelling"][context][prior]
        key = _s11_key(context, prior)
        target = cell["target"]["mean_flashes"]["estimate"]
        for arm in ("baseline", "ncf", "divergence"):
            acc = cell["arms"][arm]["accuracy"]
            assert _xy(_one(fig, f"s11-{key}-{arm}")) == ([target], [100 * acc["estimate"]])
            # the arms are compared on the same attempts: only panel c carries (paired) intervals
            assert not _by_gid(fig, f"s11-{key}-{arm}-ci")
        for rule in ("P1", "P2v"):
            acc = cell["simple_rules_at_target"][rule]["accuracy"]
            assert _xy(_one(fig, f"s11-{key}-{rule}-at-target")) == ([target], [100 * acc["estimate"]])
        for rule in ("P1", "handoff_all", "P3v"):
            ref = cell["references"][rule]
            assert _xy(_one(fig, f"s11-{key}-{rule}")) == ([ref["mean_flashes"]["estimate"]],
                                                           [100 * ref["accuracy"]["estimate"]])


def test_s11_panel_c_plots_the_paired_differences_exactly(figures, early):
    fig = figures["eFigure11"]
    for context, prior in S11_CELLS:
        cell = early["secondary"]["copy_spelling"][context][prior]
        key = _s11_key(context, prior)
        for contrast in ("ncf_minus_baseline", "divergence_minus_baseline"):
            node = cell["contrasts"][contrast]["accuracy"]
            assert _xy(_one(fig, f"s11-c-{contrast}-{key}"))[0] == [100 * node["estimate"]]
            assert _xy(_one(fig, f"s11-c-{contrast}-{key}-ci"))[0] == [100 * node["ci_low"], 100 * node["ci_high"]]
        for arm in ("baseline", "ncf"):
            node = cell["arms"][arm]["minus_best_simple_rule_accuracy"]
            assert _xy(_one(fig, f"s11-c-minus_best-{arm}-{key}"))[0] == [100 * node["estimate"]]


def test_s11_marks_the_primary_pending_while_its_block_is_missing(figures, early):
    if early["primary"] is not None:
        pytest.skip("the primary block exists")
    fig = figures["eFigure11"]
    assert "pending" in _text_by_gid(fig, "s11-b-pending").lower()
    assert "pending" in _text_by_gid(fig, "s11-c-pending").lower()
    assert not _by_gid(fig, "s11-primary-baseline")


def test_s11_fills_the_primary_once_its_block_exists(digests, early):
    ew = _primary_filled(early)
    fig = _draw_with("eFigure11", digests, "early_warning", ew)
    assert not _by_gid(fig, "s11-b-pending") and not _by_gid(fig, "s11-c-pending")
    cell = ew["primary"]["setting"]
    target = cell["target"]["mean_flashes"]["estimate"]
    for arm in ("baseline", "ncf", "divergence"):
        assert _xy(_one(fig, f"s11-primary-{arm}")) == ([target], [100 * cell["arms"][arm]["accuracy"]["estimate"]])
    node = cell["contrasts"]["ncf_minus_baseline"]["accuracy"]
    assert _xy(_one(fig, "s11-c-ncf_minus_baseline-primary"))[0] == [100 * node["estimate"]]
    plt.close(fig)


def test_s11_carries_no_in_art_caption(figures):
    """The manuscript legend says which points of each sweep are shown; the art keeps only labels."""
    fig = figures["eFigure11"]
    assert not _by_gid(fig, "s11-note")
    texts = [_norm(t.get_text()) for t in _visible_texts(fig)]
    assert sum("sideways" in t for t in texts) == 0
    assert all(len(t) < 120 for t in texts)


def test_s11_a_changed_digest_value_moves_the_mark(digests, early):
    ew = copy.deepcopy(early)
    ew["secondary"]["copy_spelling"]["permuted"]["ngram5_kn"]["arms"]["ncf"]["accuracy"]["estimate"] += 0.01
    fig = _draw_with("eFigure11", digests, "early_warning", ew)
    y = _xy(_one(fig, "s11-permuted-ngram-ncf"))[1][0]
    assert y == 100 * ew["secondary"]["copy_spelling"]["permuted"]["ngram5_kn"]["arms"]["ncf"]["accuracy"]["estimate"]
    plt.close(fig)


# ------------- the filled digests (reference frontier, early-warning primary)
def test_figure7_panel_a_draws_the_reference_prior_from_its_blocks(figures, frontier):
    if QWEN not in frontier["priors"] or r2.FIRST_CHARACTER_PRIOR not in frontier["priors"]:
        pytest.skip("the reference prior's blocks are not in the digest")
    fig = figures["Figure7"]
    assert not _by_gid(fig, "f7-a-pending") and not _by_gid(fig, "f7-a-first-character-pending")
    for rule in F7_RULES:
        line = _one(fig, f"f7-a-curve-{rule}")
        rows = frontier["curves"][QWEN][rule]
        assert _xy(line) == ([row["flashes_per_attempt"] for row in rows],
                             [100 * row["accuracy_per_attempt"] for row in rows])
        assert line.get_linestyle() == "-"
    for rule in r2.F7_FIRST_CHARACTER_RULES:
        line = _one(fig, f"f7-a-first-character-{rule}")
        rows = frontier["curves"][r2.FIRST_CHARACTER_PRIOR][rule]
        assert _xy(line) == ([row["flashes_per_attempt"] for row in rows],
                             [100 * row["accuracy_per_attempt"] for row in rows])
        assert line.get_linestyle() == "--"
    assert {"P1", "P3v"} <= set(r2.F7_FIRST_CHARACTER_RULES)
    # every rule's copy-spelling point under the emitted context is overlaid on panel a
    for rule in F7_RULES:
        node = frontier["transferred_points"][QWEN][rule]
        hollow = _one(fig, f"f7-a-transferred-correct_prefix-{rule}")
        assert _xy(hollow) == ([node["correct_prefix"]["flashes_per_attempt"]["estimate"]],
                               [100 * node["correct_prefix"]["accuracy_per_attempt"]["estimate"]])
        cross = _one(fig, f"f7-a-transferred-emitted-{rule}")
        assert _xy(cross) == ([node["emitted"]["flashes_per_attempt"]["estimate"]],
                              [100 * node["emitted"]["accuracy_per_attempt"]["estimate"]])
    title = [a for a in fig.axes if a.get_gid() == "f7-a"][0].get_title(loc="left")
    assert "word-boundary" in title


def test_s11_draws_the_primary_warning_threshold_sweeps_exactly(figures, early):
    if early["primary"] is None:
        pytest.skip("the primary block is not in the digest")
    fig = figures["eFigure11"]
    assert not _by_gid(fig, "s11-b-pending") and not _by_gid(fig, "s11-c-pending")
    cell = early["primary"]["setting"]
    target = cell["target"]["mean_flashes"]["estimate"]
    for arm in ("baseline", "ncf", "divergence"):
        sweep = cell["arms"][arm]["sweep"]
        line = _one(fig, f"s11-primary-sweep-{arm}")
        x, y = _xy(line)
        assert x == list(sweep["mean_flashes"]) and y == [100 * a for a in sweep["accuracy"]]
        assert _xy(_one(fig, f"s11-primary-{arm}")) == ([target], [100 * cell["arms"][arm]["accuracy"]["estimate"]])
    node = cell["contrasts"]["ncf_minus_baseline"]["accuracy"]
    assert _xy(_one(fig, "s11-c-ncf_minus_baseline-primary"))[0] == [100 * node["estimate"]]
    labels = [t.get_text() for legend in fig.legends for t in legend.get_texts()]
    assert "Full sweep of each policy (panel b)" in labels


# ================================================================ Figure S12 (eFigure12): reliability of the SWLDA posterior
def test_figure_s12_plots_every_nonempty_bin_of_the_stored_reliability_table(figures, digests):
    cells = digests["reconstruction"]["by_decoder"]["swlda8"]["calibration"]
    fig = figures["eFigure12"]
    for collection, _ in r2.S12_PANELS:
        for kind in ("raw", "scaled"):
            bins = [b for b in cells[collection]["reliability"][kind] if b["n"]]
            line = _one(fig, f"s12-{collection}-{kind}")
            assert _xy(line) == ([b["mean_confidence"] for b in bins], [b["accuracy"] for b in bins])


# ================================================================ Figure S13 (eFigure13): evidence-matched sessions
def test_s13_draws_the_digest_curve_and_the_low_agreement_point(figures, digests):
    main = digests["evidence_matched"]["result"]["main"]
    drawn = {line.get_gid(): line for ax in figures["eFigure13"].axes for line in ax.get_lines() if line.get_gid()}
    for outcome, _ in r2.S13_PANELS:
        assert np.allclose(drawn[f"s13-{outcome}-curve"].get_ydata(), 100 * np.array(main["curve"][outcome]))
        assert np.allclose(drawn[f"s13-{outcome}-low"].get_ydata(), 100 * main["outcomes"][outcome]["low"]["estimate"])


def test_s13_draws_every_rebuilt_speller_and_the_rate_at_the_archived_accuracy(figures, digests):
    drawn = {ln.get_gid(): ln for ax in figures["eFigure13"].axes for ln in ax.lines if ln.get_gid()}
    read = digests["archived_choice"]["result"]["at_archived_accuracy"]["without_online_model"]
    for outcome in ("rescue", "capture"):
        for decoder in r2.S13_DECODER:
            mine = [(p["accuracy"], p[outcome]) for p in read["points"] if p["decoder"] == decoder]
            assert len(mine) == 5 and np.allclose(np.transpose(drawn[f"s13-spellers-{outcome}-{decoder}"].get_data()), mine)
        x, y = drawn[f"s13-spellers-{outcome}-read"].get_data()
        assert (x[0], y[0]) == pytest.approx((read["archived_accuracy"]["estimate"], read["rates"][outcome]["read"]["estimate"]))
        assert np.polyval(read["rates"][outcome]["curve"], x[0]) == pytest.approx(y[0])


def test_s13_draws_prior_share_with_and_without_a_rebuilt_decoder(figures, digests):
    r = digests["archived_choice"]["result"]
    drawn = {line.get_gid(): line for ax in figures["eFigure13"].axes for line in ax.get_lines() if line.get_gid()}
    for evidence, _ in r2.S13_EVIDENCE:
        values = [r["groups"][g]["evidence"][evidence]["prior_share"]["estimate"] for g in ("static_high", "static_low")]
        values.append(r["low_minus_high"]["swlda8"]["evidence"][evidence]["prior_share"]["estimate"])
        assert np.allclose([drawn[f"s13-archived-{g}-{evidence}"].get_xdata()[0] for g, _ in r2.S13_GROUPS], values)
    for evidence in ("swlda8", "swlda8_choices"):
        x, y = drawn[f"s13-archived-priors-{evidence}"].get_data()
        assert len(x) == r["priors"]["n"] == 24
        assert np.allclose(np.asarray(y) - x, [v[evidence]["prior_share"] - v["archived"]["prior_share"] for v in r["priors"]["values"].values()])


def _offsets(fig, gid):
    return np.asarray(_by_gid(fig, gid)[0].get_offsets())


def test_figure6_stacks_the_ledger_of_three_example_spellers(figures, digests):
    """Bars to the right of zero for bits supplied, to the left for shared bits below zero; the tick marks the total."""
    fig = figures["Figure6"]
    assert len(r2.F6_EXAMPLE) == 3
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


def test_figure6_draws_forecast_against_count_for_every_speller(figures, digests):
    """Corrected and overturned letters of typed text; each point is one speller of one participant split."""
    fig, points = figures["Figure6"], digests["typed"]["points"]
    for kind in ("rescue", "capture"):
        for key, _, settings, _ in r2.F6_TYPED:
            wanted = np.concatenate([np.transpose([points[s][kind]["counted"], points[s][kind]["forecast"]]) for s in settings])
            drawn = _offsets(fig, f"f6-forecast-{kind}-{key}")
            assert np.allclose(drawn, 100 * wanted), (kind, key)
            ax = _by_gid(fig, f"f6-forecast-{kind}-{key}")[0].axes
            assert drawn.min() >= ax.get_xlim()[0] and drawn[:, 0].max() <= ax.get_xlim()[1] and drawn[:, 1].max() <= ax.get_ylim()[1]
    assert {s for _, _, settings, _ in r2.F6_TYPED for s in settings} == {"other_people", "unseen_models", *(f"{k}|{m}" for k in ("names", "random", "digits") for m in ("ngram", "unseen_models")),
                                                                         "second_cohort", "third_cohort"}


def test_figure6_draws_the_error_of_every_reading_in_the_settings_of_table2(figures, digests):
    tables = pytest.importorskip("make_r2_tables", reason="the table builder is not in this copy")

    fig = figures["Figure6"]
    assert [key for key, _ in r2.F6_READING] == list(tables.T2_READING)
    for kind in ("rescue", "capture"):
        for reading, _ in r2.F6_READING:
            drawn = []
            for source, setting, _ in tables.T2_SELECTIONS:
                of = (digests["kept"]["full_weight"][setting] if source == "archive" else digests["typed"]["full_weight"][setting]["averages"])[kind]["readings"]
                if reading in of:
                    drawn.append(100 * of[reading]["mean_error"])
                    assert _one(fig, f"f6-reading-{kind}-{reading}-{source}-{setting}").get_xdata()[0] == pytest.approx(drawn[-1])
            largest = _one(fig, f"f6-reading-{kind}-{reading}-largest")
            assert largest.get_xdata()[1] == pytest.approx(max(drawn)) and max(drawn) <= largest.axes.get_xlim()[1]


def test_the_fraction_read_as_it_stands_has_the_errors_of_table_s66(digests):
    account = digests["account"]
    for way, h in {"A_to_B": "B", "B_to_A": "A"}.items():
        assert account["turned_into_the_share"][way]["measures"]["read_directly"]["largest_error"] == pytest.approx(account["share"][h]["largest_error"]["kl"])


def test_figure6_sets_the_letters_lost_beside_every_limit(figures, digests):
    """For 1, 2 and 3% accepted, one row per rule: a mark for each of the seven settings, a bar over their range, and a line at the limit. The second row is
    the forecast with the EEG calibration of the other rules, which in the further cohorts is the only one."""
    fig, weight, own = figures["Figure6"], digests["rules"]["settings"], digests["same_eeg"]["settings"]
    settings = {s: {**weight[s], "audit_speller_eeg": own[s]["speller_eeg"] if s in own else weight[s]["audit"]} for s in weight}
    rules = [key for key, _ in r2.F6_LIMIT]
    assert rules[:2] == ["audit", "audit_speller_eeg"] and dict(r2.F6_LIMIT)["audit_speller_eeg"] == "Same, EEG as in the speller"
    assert set(rules[2:]) == {"ncf_share_fitted", "fixed_weight", "posterior_entropy_fitted", "disagreement_fitted", "confidence_fitted"}
    seven = [s for _, _, of in r2.F6_PLACE for s in of]
    assert len(seven) == len(set(seven)) == 7
    for aim in ("1%", "2%", "3%"):
        limit = _one(fig, f"f6-limit-{aim}")
        assert set(limit.get_xdata()) == {float(aim[:-1])}
        for row, rule in enumerate(rules):
            lost = [100 * settings[s][rule]["loss"][aim]["estimate"] for s in seven]
            for s, value in zip(seven, lost):
                mark = _one(fig, f"f6-limit-{aim}-{rule}-{s}")
                assert mark.get_xdata()[0] == pytest.approx(value) and mark.get_ydata()[0] == row and mark.axes is limit.axes and value <= mark.axes.get_xlim()[1], (aim, rule, s)
            bar = _one(fig, f"f6-limit-{aim}-{rule}-range")
            assert np.allclose(bar.get_xdata(), [min(lost), max(lost)])
        colours = {rule: _one(fig, f"f6-limit-{aim}-{rule}-range").get_color() for rule in rules}
        assert {rule for rule, c in colours.items() if c == r2.ACCENT3} == {"audit", "audit_speller_eeg"} and len(set(colours.values())) == 2      # only NCF in letters stands out
    axes = [_one(fig, f"f6-limit-{aim}").axes for aim in ("1%", "2%", "3%")]
    names = {t.get_text(): t.get_color() for t in axes[0].get_yticklabels()}
    assert dict(r2.F6_LIMIT)["audit"] == "Forecast loss (NCF in letters)" and dict(r2.F6_LIMIT)["ncf_share_fitted"] == "Curve, pooled NCF (bits)"
    assert names["Curve, pooled NCF (bits)"] == names["Curve, neural confidence"] != names["Forecast loss (NCF in letters)"]
    assert len({ax.get_xlim() for ax in axes}) == 1 and [ax.get_title() for ax in axes] == ["1% accepted", "2% accepted", "3% accepted"]


def test_figure6_orders_the_rules_by_their_distance_from_the_limit(digests):
    """From the rule whose letters lost lie nearest the accepted loss to the one that misses it most, over the three limits and seven settings."""
    of = {**digests["limit"]["versions"]["all_spellers"], "audit_speller_eeg": digests["limit"]["versions"]["speller_eeg"]["audit"]}
    far = [of[rule]["mean_distance"]["all"]["estimate"] for rule, _ in r2.F6_LIMIT]
    assert far == sorted(far)


def test_figure6_draws_shared_bits_by_attention_and_the_windows_that_pass(figures, digests):
    fig, results = figures["Figure6"], digests["attention"]["results"]
    for key in ("main", "gpt2"):
        assert np.allclose(_one(fig, f"f6-attention-{key}").get_ydata(), [results[key]["levels"][f]["shared"]["estimate"] for f in ("0", "25", "50", "75", "100")])
    for measure, _ in r2.F6_PASS:
        for attended in ("0", "100"):
            drawn = np.sort(_offsets(fig, f"f6-pass-{measure}-{attended}")[:, 0])
            assert np.allclose(drawn, np.sort([100 * r["windows_that_pass"][attended][measure]["estimate"] for r in results.values()]))
    assert _offsets(fig, "f6-pass-shared_bits_test-0")[:, 0].max() < 6 < 90 < _offsets(fig, "f6-pass-fused_confidence-0")[:, 0].max()
    titles = {a: _by_gid(fig, f"f6-pass-ncf-{a}")[0].axes.get_title() for a in ("0", "100")}
    assert titles == {"0": "Without attention", "100": "With attention"} and "pass" not in " ".join(t.get_text().lower() for t in _visible_texts(fig))


def test_figure6_draws_the_test_of_each_new_portion_of_eeg_first(figures, digests):
    """The one test whose limit holds when a letter may end early: its windows as a mark, its whole texts in words."""
    fig, stopped = figures["Figure6"], digests["attention"]["results"]["stopping"]
    for attended, windows, texts in (("0", 2.4, "2.1% of texts"), ("100", 80.6, "97.4% of texts")):
        mark = _one(fig, f"f6-pass-each_portion-{attended}")
        assert mark.get_xdata()[0] == pytest.approx(100 * stopped["windows_that_pass"][attended]["stepwise_test"]["estimate"]) and round(mark.get_xdata()[0], 1) == windows
        assert mark.get_ydata()[0] < min(_offsets(fig, "f6-pass-shared_bits_test-0")[:, 1])        # the first row
        assert texts in _text_by_gid(fig, f"f6-pass-each_portion-texts-{attended}")
        assert texts.startswith(f"{100 * stopped['stepwise_certificate'][attended]['within']['200']['estimate']:.1f}%")


def test_figure6_draws_the_messages_of_the_digest(figures, digests):
    fig = figures["Figure6"]
    for key, _ in r2.F6_FURTHER:
        for way, _, _ in r2.F6_WAY:
            assert _one(fig, f"f6-further-{key}-{way}").get_xdata()[0] == pytest.approx(digests["hidden"]["further_cohorts"][key]["outcomes"][way]["messages"]["estimate"])


def test_figure6_draws_the_small_model_with_its_check_in_every_row(figures, digests):
    fig, settings = figures["Figure6"], digests["sentences"]["settings"]
    for panel, rows in (("first", r2.F6_FIRST), ("further", r2.F6_FURTHER)):
        for key, _ in rows:
            name = {"third|everyday": "third"}.get(key, key.replace("second|", "second_").replace("|everyday", ""))
            mark = _one(fig, f"f6-{panel}-{key}-small_model")
            assert mark.get_xdata()[0] == pytest.approx(settings[name]["ways"]["checked"]["messages"]["estimate"]), key
            low, high = mark.axes.get_xlim()
            assert low < mark.get_xdata()[0] < high and mark.get_ydata()[0] == [k for k, _ in rows].index(key)
            others = [_one(fig, f"f6-{panel}-{key}-{way}") for way, _, _ in r2.F6_WAY]  # names, strings and digits: nearly the 5-gram's value, so the mark must lie on top, set off by a white edge
            assert mark.get_zorder() > max(m.get_zorder() for m in others) and matplotlib.colors.to_hex(mark.get_markeredgecolor()) == "#ffffff" and mark.get_markeredgewidth() > 0, key
    assert any("checked by shared bits" in t.get_text() for t in _visible_texts(fig))


def test_figure6_axis_labels_carry_their_units(figures):
    labels = " ".join(_axis_labels(figures["Figure6"]))
    for unit in ("Bits per letter", "bits", "points", "Fully correct messages, %", "Counted with targets, %", "overturned, %"):
        assert unit in labels


# ================================================================ Figure S15 (eFigure15): setting a language model's weight
def test_s15_draws_both_errors_of_predicted_harm(figures, digests):
    account = digests["account"]
    for key, _ in r2.S15_PREDICT:
        for way in ("A_to_B", "B_to_A"):
            harm = account["foretelling"][way]
            found = harm["together"][key] if key == "three_named_measures" else harm["measures"][key]
            assert _one(figures["eFigure15"], f"s15-predict-{key}-{way}").get_xdata()[0] == pytest.approx(100 * found["mean_error"])


def test_s15_draws_the_losses_of_every_speller_and_the_letters_needed(figures, digests):
    fig = figures["eFigure15"]
    for key, _ in r2.S15_LEVEL:
        assert np.allclose(np.sort(_offsets(fig, f"s15-level-{key}")[:, 0]), np.sort(100 * np.array(digests["level"]["losses_at_2_percent"][key])))
        assert _offsets(fig, f"s15-level-{key}")[:, 0].max() <= _by_gid(fig, f"s15-level-{key}")[0].axes.get_xlim()[1]     # and none beyond the axis
    for key, _, _ in r2.S15_SETTING:
        cells = [digests["level"]["own_weight_per_participant"][n][key]["above_5_percent"]["estimate"] for n, _ in r2.S15_LETTERS]
        assert np.allclose(_one(fig, f"s15-setting-{key}").get_ydata(), 100 * np.array(cells))
    grid = np.asarray(_one(fig, "s15-misfit").get_array()).reshape(len(r2.S15_MISFIT), 3)
    assert grid[0, 0] == pytest.approx(digests["hidden"]["context_check"]["swlda8"]["measures"]["shared_bits"]["names"]["auc"]["estimate"])


# ================================================================ Figure S16 (eFigure16): single people, messages and time
def test_s16_draws_forecast_and_count_of_every_person(figures, digests):
    fig = figures["eFigure16"]
    for model, _ in r2.S16_MODEL:
        persons = digests["typed"]["persons"][f"{model}|everyday"]["persons"].values()
        ranked = sorted(persons, key=lambda v: v["net"][1])
        assert len(ranked) == 47
        for which, name in ((0, "forecast"), (1, "counted")):
            assert np.allclose(_one(fig, f"s16-person-{model}-{name}").get_ydata(), [100 * v["net"][which] for v in ranked]), (model, name)
        few = _one(fig, f"s16-person-{model}-few")
        assert np.allclose(few.get_xdata(), [i for i, v in enumerate(ranked) if v["recordings"] < 30]) and len(few.get_xdata()) == 8


def test_s16_draws_messages_with_an_overturned_letter(figures, digests):
    for text, _ in r2.S16_TEXT:
        of = digests["typed"]["messages_with_an_overturned_letter"][text]
        for which in ("counted", "forecast"):
            assert _one(figures["eFigure16"], f"s16-messages-{text}-{which}").get_xdata()[0] == pytest.approx(100 * of[which]["estimate"])


def test_s16_draws_accuracy_over_seconds_of_flashing(figures, digests):
    rules, amounts = digests["rules"], ("1", "2", "3", "5", "99")
    seconds = [rules["seconds_of_flashing"]["by_amount"][a] for a in amounts]
    for setting, _ in r2.S16_SETTING:
        alone = np.array([rules["settings"][setting]["eeg_alone"]["accuracy_by_amount"][a]["estimate"] for a in amounts])
        for key, *_ in r2.S16_RULE:
            line = _one(figures["eFigure16"], f"s16-seconds-{setting}-{key}")
            added = 0 if key == "eeg_alone" else np.array([rules["settings"][setting][key]["gain_by_amount"][a]["estimate"] for a in amounts])
            assert np.allclose(line.get_xdata(), seconds) and np.allclose(line.get_ydata(), 100 * (alone + added)), (setting, key)


def test_s16_draws_stated_and_observed_chances(figures, digests):
    of = digests["kept"]["stated_and_observed"]
    for context, _ in r2.S16_CONTEXT:
        for kind in ("rescue", "capture"):
            n, stated, observed = (np.array(x, float) for x in of[context][kind])
            line = _one(figures["eFigure16"], f"s16-chance-{context}-{kind}")
            assert np.allclose(line.get_xdata(), 100 * (stated / n)[n > 0]) and np.allclose(line.get_ydata(), 100 * (observed / n)[n > 0]), (context, kind)


# ================================================================ Figure S17 (eFigure17): the ledger as one source changes
def test_s17_draws_the_ledger_beside_ablation_when_mainly_one_source_changes(figures, digests):
    of = digests["contrasts"]["contrasts"]["ngram5_kn"]
    for name, *_ in r2.S17_CHANGE:
        for value in ("unique_neural", "true_neural", "unique_model", "true_model", "posterior_entropy"):
            assert np.allclose(_one(figures["eFigure17"], f"s17-change-{name}-{value}").get_ydata(), [level[value]["estimate"] for level in of[name]["levels"]])


def test_s17_draws_accuracy_against_the_unique_model_fraction(figures, digests):
    """The fraction as it is read with the right context and without targets: this is what is known before the context goes wrong."""
    fig = figures["eFigure17"]
    for split in "AB":
        e = digests["ledger"]["equal_accuracy"][split]["points"]
        drawn = np.concatenate([_offsets(fig, f"s17-alike-{split}-{kind}") for kind in ("ngram", "neural")])
        assert len(drawn) == 720 and np.allclose(np.sort(drawn[:, 1]), np.sort(100 * np.array(e["fraction_without_target"])))
        assert np.allclose(np.sort(drawn[:, 0]), np.sort(100 * np.array(e["accuracy"])))
        few = _offsets(fig, f"s17-alike-{split}-ngram")                     # three of the 24 language models are n-grams
        assert len(few) == 720 * 3 / 24 and few[:, 1].mean() > _offsets(fig, f"s17-alike-{split}-neural")[:, 1].mean()


def test_ledger_figures_use_one_set_of_terms(figures):
    for name in ("Figure6", "eFigure15", "eFigure16", "eFigure17"):
        text = " ".join(t.get_text().replace("\n", " ").lower() for t in _visible_texts(figures[name]))
        for old in ("model's share", "foretell", "usual fusion", "messages right", "letters right", "everybody", "half ", "missed"):
            assert old not in text, (name, old)


def test_figure6_gives_a_kind_of_text_the_same_mark_in_every_panel():
    """Panels c, d and e show the same settings; a reader must not have to learn two sets of marks."""
    mark = {}
    for key, _, settings, style in r2.F6_TYPED:
        mark.update({s: style["marker"] for s in settings})
    for _, marker, settings in r2.F6_SETTING:
        for source, s in settings:
            if source == "typed":
                assert mark[s] == marker, s
            else:
                assert marker not in mark.values(), "recorded selections are in panel d alone"
    same = {"first_cohort": "other_people", "names|own_letters": "names|ngram", "random|own_letters": "random|ngram", "digits|own_letters": "digits|ngram"}
    for _, marker, settings in r2.F6_PLACE:
        for s in settings:
            assert mark[same.get(s, s)] == marker, s
