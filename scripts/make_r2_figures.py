"""Figures 5 and 6 and Supplementary Figures S7 to S10.

Every number on every figure is read from a digest under results/digests/ by key path at draw
time; nothing is typed in here. The digests are:

    decoder_ladder_digest.json             attribution outcomes under each of six neural decoders
    decoder_validity_digest.json           agreement of each decoder with the archived online system
    dynamic_stopping_digest.json           simulated stopping beside the archived selections (Figure 5b)
    source_ledger_digest.json              unique and shared bits of the example spellers and of 720 spellers
    natural_experiments_digest.json        the ledger where mainly one source changes
    information_account_digest.json        the list of language models (Figure S10b)
    reconstruction_validity_digest.json    calibration of the rebuilt classifier (Figure S7)
    evidence_matched_fidelity_digest.json  high-agreement sessions cut to the accuracy of the others (Figure S8)
    archived_choice_digest.json            prior share with the archived choice as the only neural evidence (Figure S8)
    ncf_identifiability_digest.json        the matched-summary counterexample and explained variance (Figure S9)

Figure 5 (main text)
    a  the decoder ladder: participant-weighted neural-only accuracy against corrected selections,
       overturned selections, prior share, correction rate and overturn rate, one marker per decoder,
       with the archived online system's own accuracy as a vertical reference line
    b  how closely the reconstructed SWLDA decoder reproduces the archived online system: static
       selection agreement, the dynamic-stopping check against the archive, and stopping-point
       concordance

Figure 6 (main text), the source ledger
    a  unique neural, shared and unique model bits per letter of four example spellers, with pooled
       NCF, and disagreement for the two that read the first flash sequence
    b  unique bits read without targets against the bits measured by ablation, one point per speller

Supplementary figures (files eFigure7 to eFigure10; S6 is drawn in make_revision_figures.py)
    S7   reliability of the SWLDA posterior before and after the held-out temperature
    S8   prior influence in high-agreement and low-agreement sessions, at equal neural accuracy and
         without a rebuilt decoder, and in 30 rebuilt spellers
    S9   two scenarios whose conventional summaries are identical (B is A with the two sources
         swapped) and whose NCF differs
    S10  the ledger where mainly one source changes, and fused accuracy against the unique-model
         fraction, one point per speller

Plain names. Decoders carry the words below on every figure; the short codes the analysis code uses
never appear as a label. See DECODER_NAME.

Colour grammar, as in every other figure of the study: KEY (blue) is the neural decoder, ACCENT3
(vermilion) is the language-model prior and anything the prior is responsible for, INK
(charcoal) is the fused or combined decision, CONTEXT and MUTED (greys) are reference material.
"""
from __future__ import annotations

import contextlib
import functools
import itertools
import json
import math
import sys
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

PROJECT = Path(__file__).resolve().parents[1]
KIT = Path(__file__).resolve().parent / "figure_style"
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(KIT))

from figure_kit import ACCENT3, CONTEXT, INK, KEY, MUTED, apply_style, save  # noqa: E402
from make_figures import CONDITION_LABEL, STUDY_LABEL  # noqa: E402

DIGESTS = PROJECT / "results" / "digests"
FIGURES = PROJECT / "results" / "figures"


# ------------------------------------------------------------------------------------ plain names
# Names as in the paper and its supplement.
DECODER_ORDER = ("logistic", "xdawn_riemann", "eegnet", "pool", "swlda8", "swlda16")
DECODER_NAME = {
    "logistic": "Logistic",
    "xdawn_riemann": "xDAWN-Riemannian",
    "eegnet": "EEGNet-8,2",
    "pool": "Pool of the three",
    "swlda8": "SWLDA 8 channels (online classifier rebuilt)",
    "swlda16": "SWLDA 16 channels",
}
DECODER_MARKER = {
    "logistic": "o", "xdawn_riemann": "s", "eegnet": "^", "pool": "v", "swlda8": "D",
    "swlda16": "D",
}
DECODER_OPEN = {"swlda16"}
# Marker size per shape, so that every decoder's marker covers the same area on the page (the
# same nominal size draws a triangle at about 0.64 of a circle's area and a diamond at about 1.3
# times it); tests/test_make_r2_figures.py measures the areas from the marker paths.
MARKER_AREA_SCALE = {"o": 1.0, "s": 0.89, "^": 1.25, "v": 1.25, "D": 0.89}


# A hollow marker's outline adds to its extent and a filled marker's white edge takes from its
# own, so a hollow marker drawn at the filled marker's nominal size looks about twice the area.
# The hollow one is drawn this much smaller (points, across the marker) with a thinner outline.
OPEN_EXTENT_SHRINK = 1.2
OPEN_EDGE = 0.7
FILLED_EDGE = 0.5


def marker_size(decoder: str, base: float = 4.0) -> float:
    """Nominal marker size for a decoder, as drawn: area-matched by shape, and smaller by
    OPEN_EXTENT_SHRINK for a hollow marker so that its outline does not make it larger."""
    size = base * MARKER_AREA_SCALE[DECODER_MARKER[decoder]]
    return size - OPEN_EXTENT_SHRINK if decoder in DECODER_OPEN else size


GRID = "#E5E7EB"
LETTER_PT = 9.0
TICK_PT = 6.5
LABEL_PT = 6.8
NOTE_PT = 6.3
CANVAS_W = 6.9  # inches; the tight bounding box plus the save pad stays under 180 mm


def _apply_style():
    apply_style()
    plt.rcParams.update({
        "font.size": LABEL_PT,
        "axes.labelsize": LABEL_PT,
        "axes.titlesize": LABEL_PT,
        "xtick.labelsize": TICK_PT,
        "ytick.labelsize": TICK_PT,
        "legend.fontsize": NOTE_PT,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "xtick.major.pad": 2.0,
        "ytick.major.pad": 2.0,
        "axes.labelpad": 2.0,
        "lines.linewidth": 0.9,
        "lines.markeredgewidth": 0.5,
        "grid.linewidth": 0.5,
        "axes.titlepad": 3.0,
    })


@contextlib.contextmanager
def house_style():
    """The kit's style plus the sizes set here, in an rc context of its own.

    A generic font family ("sans-serif") is resolved against rcParams when text is drawn or
    measured, not when it is created, so anything that measures or draws one of these figures
    outside the figure functions (a test, for instance) has to do so inside this context, or it
    gets the default font and different widths.
    """
    with plt.rc_context():
        _apply_style()
        yield


def _styled(draw):
    """Run a figure function inside `house_style`, so the style and sizes set here never leak
    into another figure drawn later in the same process."""
    @functools.wraps(draw)
    def wrapper(*args, **kwargs):
        with house_style():
            return draw(*args, **kwargs)
    return wrapper


def _axes_in(fig, size, left, top, width, height, **kwargs):
    """An axes placed in inches from the canvas's top left corner."""
    figure_w, figure_h = size
    return fig.add_axes(
        [left / figure_w, 1 - (top + height) / figure_h, width / figure_w, height / figure_h],
        **kwargs,
    )


def _letter(fig, size, x_in, y_in, letter):
    fig.text(x_in / size[0], 1 - y_in / size[1], letter, fontsize=LETTER_PT, fontweight="bold",
             color=INK, ha="left", va="top")


def _grid(ax, axis="both"):
    ax.grid(axis=axis, color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)


def _load(name: str) -> dict:
    return json.loads((DIGESTS / name).read_text())


def load_digests() -> dict:
    return {key: _load(f"{name}_digest.json") for key, name in (
        ("ladder", "decoder_ladder"), ("validity", "decoder_validity"), ("dynamic", "dynamic_stopping"),
        ("ledger", "source_ledger"), ("contrasts", "natural_experiments"), ("account", "information_account"),
        ("reconstruction", "reconstruction_validity"), ("evidence_matched", "evidence_matched_fidelity"),
        ("archived_choice", "archived_choice"), ("identifiability", "ncf_identifiability"))}


def _pct(block):
    return 100 * block["estimate"], 100 * block["ci_low"], 100 * block["ci_high"]


# ------------------------------------------------------------------------------------ data access


def ladder_points(ladder: dict, stratum: str = "full", prior: str = "reference_prior") -> dict:
    """decoder -> measure -> (estimate, low, high) in percent, participant-weighted."""
    measures = ("neural_correct", "phantom_agreement", "prior_capture", "prior_share",
                "rescue_rate", "capture_rate")
    out = {}
    for decoder in DECODER_ORDER:
        block = ladder["by_decoder"][decoder]["strata"][stratum][prior]
        out[decoder] = {m: _pct(block[m]) for m in measures}
    return out


def online_accuracy(validity: dict) -> tuple:
    """The archived online system's own accuracy, participant-weighted, all selections."""
    entry = validity["accuracy_agreement"]["by_stratum"]["all"]["entries"]["online"]
    return _pct(entry["accuracy_participant_weighted"])


STATIC_CELLS = ("StudyB_CB", "StudyF_Static", "StudyL_CB", "StudyL_CBCol", "StudyL_RC")
DYNAMIC_CELLS = ("StudyF_Dyn", "StudyN_Dry", "StudyN_Wet")


def cell_label(cell: str, two_lines: bool = True) -> str:
    study, condition = cell.split("_", 1)
    return f"{STUDY_LABEL[study]}{chr(10) if two_lines else ', '}{CONDITION_LABEL[condition].lower()}"


def static_agreement_rows(validity: dict) -> list:
    """(label, estimate, low, high, expected_if_independent, n_selections), percent."""
    by_cell = validity["swlda_fidelity"]["variants"]["swlda8"]["static"]["by_cell"]
    rows = []
    for cell in STATIC_CELLS + ("all_static",):
        block = by_cell[cell]
        estimate, low, high = _pct(block["static_rule_agreement_selection_weighted"])
        label = "All static\nselections" if cell == "all_static" else cell_label(cell)
        rows.append((label, estimate, low, high, 100 * block["expected_agreement_independent"],
                     block["n_selections"]))
    return rows


def archive_check(dynamic: dict) -> dict:
    """Study F dynamic stopping: replay of the online stopping rule against the archive."""
    block = dynamic["archive_validation"]
    weighted = block["participant_weighted"]
    flashes = [
        ("Replay", weighted["simulated_flashes"]),
        ("Replay with\n3-flash lag", weighted["simulated_flashes_with_lag"]),
        ("Archived\nonline system", weighted["archived_dyn_flashes"]),
    ]
    accuracy = [
        ("Replay", weighted["simulated_accuracy"]),
        ("Archived,\ndynamic", weighted["archived_dyn_accuracy"]),
        ("Archived,\nstatic", weighted["archived_static_accuracy"]),
    ]
    return {
        "flashes": [(name, block_["estimate"], block_["ci_low"], block_["ci_high"])
                    for name, block_ in flashes],
        "accuracy": [(name, 100 * b["estimate"], 100 * b["ci_low"], 100 * b["ci_high"])
                     for name, b in accuracy],
        "cap_share_replay": 100 * weighted["simulated_cap_share"]["estimate"],
        "cap_share_archive": 100 * weighted["archived_dyn_cap_share"]["estimate"],
        "recorded_cap_flashes": block["recorded_cap_flashes"],
        "lag_flashes": block["decision_lag_flashes"],
        "n_participants": block["n_participants"],
    }


def concordance_rows(validity: dict) -> list:
    """Per dynamic-stopping condition: share of non-capped stops on the same flash (with CI and
    the share expected if the two systems stopped independently), and the selection agreement at
    the replay stop. Percent."""
    stopping = validity["swlda_fidelity"]["variants"]["swlda8"]["stopping_concordance"]
    rows = []
    for cell in DYNAMIC_CELLS:
        block = stopping[cell]
        exact = _pct(block["non_cap_exact"])
        agreement = block["selection_agreement"]["agrees_at_replay_stop_selection_weighted"]
        if isinstance(agreement, dict):
            agree = _pct(agreement)
        else:
            agree = (100 * agreement, np.nan, np.nan)
        rows.append({
            "label": cell_label(cell),
            "exact": exact,
            "expected_exact": 100 * block["expected_exact_independent"],
            "agree": agree,
            "n_non_cap": block["n_non_cap"],
            "n_selections": block["n_selections"],
        })
    return rows


# ------------------------------------------------------------------------------------ Figure 5


def _marker_kwargs(color, decoder, ms):
    """Errorbar keywords for one decoder's point; `ms` is the nominal size, scaled by shape."""
    filled = decoder not in DECODER_OPEN
    return dict(
        fmt=DECODER_MARKER[decoder], ms=marker_size(decoder, ms), color=color, ecolor=color,
        elinewidth=0.8, capsize=1.6, capthick=0.8,
        mfc=(color if filled else "none"), mec=("white" if filled else color),
        mew=FILLED_EDGE if filled else OPEN_EDGE, zorder=4,
    )


def _ladder_axis(ax, points, measure, color, ylabel, online, ymax=None, first=False):
    for decoder in DECODER_ORDER:
        x = points[decoder]["neural_correct"][0]
        est, low, high = points[decoder][measure]
        ax.errorbar([x], [est], yerr=[[est - low], [high - est]],
                    **_marker_kwargs(color, decoder, 4.0))
    online_est, online_low, online_high = online
    ax.axvspan(online_low, online_high, color=CONTEXT, alpha=0.10, lw=0, zorder=1)
    ax.axvline(online_est, color=MUTED, lw=0.8, ls=(0, (3, 2)), zorder=2)
    ax.set_xlim(70, 87)
    ax.set_xticks([70, 75, 80, 85])
    top = ymax if ymax is not None else max(p[measure][2] for p in points.values()) * 1.12
    ax.set_ylim(0, top)
    ax.set_xlabel("Neural-only accuracy (%)")
    ax.set_ylabel(ylabel)
    _grid(ax)


def _legend_cell(ax, online):
    ax.axis("off")
    handles = []
    for decoder in DECODER_ORDER:
        open_ = decoder in DECODER_OPEN
        handles.append(Line2D([], [], marker=DECODER_MARKER[decoder], ls="",
                              ms=marker_size(decoder, 4.2), mfc="none" if open_ else MUTED,
                              mec=MUTED, mew=OPEN_EDGE if open_ else 0.4,
                              label=textwrap.fill(DECODER_NAME[decoder], 24)))
    handles.append(Line2D([], [], color=MUTED, lw=0.8, ls=(0, (3, 2)),
                          label=f"Archived online system\n(accuracy {online[0]:.1f}%,\n"
                                f"95% CI {online[1]:.1f} to {online[2]:.1f})"))
    ax.legend(handles=handles, loc="center left", frameon=False, fontsize=NOTE_PT,
              handletextpad=0.5, labelspacing=0.55, borderaxespad=0, bbox_to_anchor=(0.0, 0.5))


def _panel_a(fig, size, digests, top_in):
    ladder, validity = digests["ladder"], digests["validity"]
    points = ladder_points(ladder)
    online = online_accuracy(validity)
    left, width, gap = 0.62, 1.62, 0.52
    height, row_gap = 0.78, 0.56
    first = _axes_in(fig, size, left, top_in, width, height)
    axes = {"phantom_agreement": first}
    columns = [left + i * (width + gap) for i in range(3)]
    axes["prior_capture"] = _axes_in(fig, size, columns[1], top_in, width, height)
    axes["prior_share"] = _axes_in(fig, size, columns[2], top_in, width, height)
    second_top = top_in + height + row_gap
    axes["rescue_rate"] = _axes_in(fig, size, columns[0], second_top, width, height)
    axes["capture_rate"] = _axes_in(fig, size, columns[1], second_top, width, height)
    legend_ax = _axes_in(fig, size, columns[2] - 0.1, second_top - 0.05, width + 0.3, height + 0.1)

    specs = {
        "phantom_agreement": (ACCENT3, "Corrected\n(% of selections)", None),
        "prior_capture": (ACCENT3, "Overturned\n(% of selections)", None),
        "prior_share": (ACCENT3, "Prior share\n(% of displacement)", None),
        "rescue_rate": (INK, "Correction rate\n(% of neural errors)", None),
        "capture_rate": (INK, "Overturn rate\n(% of neural-correct)", None),
    }
    for measure, (color, ylabel, ymax) in specs.items():
        _ladder_axis(axes[measure], points, measure, color, ylabel, online, ymax)
    _legend_cell(legend_ax, online)
    _letter(fig, size, 0.02, top_in - 0.12, "a")
    return second_top + height + 0.36  # bottom of panel a incl. its x label


def _panel_b(fig, size, digests, top_in):
    validity, dynamic = digests["validity"], digests["dynamic"]
    title_h = 0.36
    top = top_in + title_h
    height = 1.62

    def observed(ax, y, est, low, high, color=INK, face=None):
        ax.plot([low, high], [y, y], color=color, lw=0.9, solid_capstyle="butt", zorder=3)
        ax.plot([est], [y], "o", ms=3.8, mfc=face or color, mec=color if face else "white",
                mew=0.9 if face else 0.5, zorder=4)

    def expected(ax, y, value):
        ax.plot([value], [y], "D", ms=3.0, mfc="none", mec=MUTED, mew=0.8, zorder=3)

    # b1 static agreement -----------------------------------------------------------------
    rows = static_agreement_rows(validity)
    ax1 = _axes_in(fig, size, 1.0, top, 1.5, height)
    positions = np.arange(len(rows))[::-1].astype(float)
    for y, row in zip(positions, rows):
        observed(ax1, y, row[1], row[2], row[3])
        expected(ax1, y, row[4])
    ax1.set_yticks(positions)
    ax1.set_yticklabels([r[0] for r in rows], fontsize=TICK_PT, linespacing=0.95)
    ax1.set_xlim(50, 100)
    ax1.set_xticks([50, 60, 70, 80, 90, 100])
    ax1.set_ylim(positions.min() - 0.6, positions.max() + 0.6)
    ax1.axhline(positions[-1] + 0.5, color=MUTED, lw=0.5, ls=":")
    ax1.set_xlabel("Same selection as the archive (%)")
    ax1.set_title("Static selections", loc="left", fontsize=LABEL_PT, fontweight="bold")
    _grid(ax1, "x")
    ax1.tick_params(axis="y", length=0)
    ax1.spines["left"].set_visible(False)

    # b2 dynamic-stopping check -----------------------------------------------------------------
    check = archive_check(dynamic)
    left2, width2 = 3.66, 0.84
    ax2a = _axes_in(fig, size, left2, top, width2, 0.62)
    flashes = check["flashes"]
    for y, row in zip((2.0, 1.0, 0.0), flashes):
        observed(ax2a, y, row[1], row[2], row[3])
    ax2a.set_yticks([2.0, 1.0, 0.0])
    ax2a.set_yticklabels([r[0] for r in flashes], fontsize=TICK_PT, linespacing=0.95)
    ax2a.set_xlim(20, 100)
    ax2a.set_xticks([25, 50, 75, 100])
    ax2a.set_ylim(-0.5, 2.5)
    ax2a.set_xlabel("Mean flashes to stop")
    ax2a.set_title("Study F, dynamic stopping", loc="left", fontsize=LABEL_PT,
                   fontweight="bold", x=-0.95)
    ax2b = _axes_in(fig, size, left2, top + 1.10, width2, 0.62)
    accuracy = check["accuracy"]
    for y, row in zip((2.0, 1.0, 0.0), accuracy):
        observed(ax2b, y, row[1], row[2], row[3])
    ax2b.set_yticks([2.0, 1.0, 0.0])
    ax2b.set_yticklabels([r[0] for r in accuracy], fontsize=TICK_PT, linespacing=0.95)
    ax2b.set_xlim(30, 100)
    ax2b.set_xticks([40, 60, 80, 100])
    ax2b.set_ylim(-0.5, 2.5)
    ax2b.set_xlabel("Accuracy (%)")
    for ax in (ax2a, ax2b):
        _grid(ax, "x")
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)

    # b3 stopping concordance -----------------------------------------------------------------
    conc = concordance_rows(validity)
    ax3 = _axes_in(fig, size, 5.66, top, 1.16, height)
    positions = np.arange(len(conc))[::-1].astype(float)
    for y, row in zip(positions, conc):
        observed(ax3, y + 0.17, *row["exact"])
        expected(ax3, y + 0.17, row["expected_exact"])
        est, low, high = row["agree"]
        observed(ax3, y - 0.17, est, low, high, color=MUTED, face="none")
    ax3.set_yticks(positions)
    ax3.set_yticklabels([r["label"] for r in conc], fontsize=TICK_PT, linespacing=0.95)
    ax3.set_xlim(0, 100)
    ax3.set_xticks([0, 25, 50, 75, 100])
    ax3.set_ylim(positions.min() - 0.7, positions.max() + 0.7)
    ax3.set_xlabel("Share of selections (%)")
    ax3.set_title("Stopping point and selection", loc="left", fontsize=LABEL_PT,
                  fontweight="bold", x=-0.52)
    _grid(ax3, "x")
    ax3.tick_params(axis="y", length=0)
    ax3.spines["left"].set_visible(False)

    key_y = top + height + 0.55
    handles = [
        Line2D([], [], marker="o", ls="-", color=INK, ms=3.8, lw=0.9, mec="white",
               label="Static agreement; stop on the same flash (non-capped stops)"),
        Line2D([], [], marker="o", ls="-", color=MUTED, ms=3.8, lw=0.9, mfc="none", mew=0.9,
               label="Same selection at the replay stop"),
        Line2D([], [], marker="D", ls="", mfc="none", mec=MUTED, ms=3.0, mew=0.8,
               label="Expected if the two systems were independent"),
    ]
    fig.legend(handles=handles, loc="upper left", ncol=2, frameon=False, fontsize=NOTE_PT,
               bbox_to_anchor=(0.55 / size[0], 1 - key_y / size[1]), handletextpad=0.5,
               columnspacing=1.4, labelspacing=0.3, borderaxespad=0)
    note = (f"Dots are estimates with 95% CI. Study F dynamic stopping, {check['n_participants']} "
            f"participants: recorded cap {check['recorded_cap_flashes']} flashes, reached in "
            f"{check['cap_share_replay']:.1f}% of replayed and\n{check['cap_share_archive']:.1f}% "
            f"of archived selections; the replay is shown without and with the "
            f"{check['lag_flashes']}-flash decision lag.")
    fig.text(0.55 / size[0], 1 - (key_y + 0.40) / size[1], note, fontsize=NOTE_PT, color=MUTED,
             ha="left", va="top", linespacing=1.25)
    _letter(fig, size, 0.02, top_in - 0.02, "b")
    return key_y + 0.72


def _fit(builder):
    """Build a figure whose canvas is exactly as tall as its content.

    `builder(fig, size)` places everything in inches from the top-left corner and returns the
    y, in inches, of the lowest thing it drew. It runs once on a tall scratch canvas to find
    that y, then again on a canvas of exactly that height, so no panel is clipped and no blank
    paper is left under the last one.
    """
    scratch = plt.figure(figsize=(CANVAS_W, 16))
    bottom = builder(scratch, (CANVAS_W, 16))
    plt.close(scratch)
    size = (CANVAS_W, bottom + 0.02)
    fig = plt.figure(figsize=size)
    builder(fig, size)
    return fig


@_styled
def figure5(digests: dict, path) -> None:

    def build(fig, size):
        after_a = _panel_a(fig, size, digests, 0.30)
        return _panel_b(fig, size, digests, after_a + 0.12)

    save(_fit(build), str(path))


# ------------------------------------------------------------------------------------ Figure 6
# The source ledger: its three lines, read without targets and by ablation.
SHARED = "#7A5BA6"
F6_LINE = {"unique_neural": ("Unique neural", KEY), "shared": ("Shared", SHARED), "unique_model": ("Unique model", ACCENT3)}
F6_EXAMPLE = (("all_flashes", "recorded_context", "All flashes,\nQwen2.5-32B"), ("one_sequence", "recorded_context", "First sequence,\nQwen2.5-32B"),
              ("one_sequence_5gram", "recorded_context", "First sequence,\n5-gram"), ("all_flashes_5gram", "another_trials_context", "All flashes, 5-gram,\nwrong context"))
F6_ONE_SEQUENCE = {1: "Qwen/Qwen2.5-32B", 2: "ngram5_kn"}  # rows whose disagreement is printed: similar in the two, unlike the language model's share


def _f6_ledger(fig, size, ledger, contrasts, top, height):
    """Bits per letter of four example spellers: supplied by one source, by either, or lost to their contradiction."""
    ax = _axes_in(fig, size, 1.02, top, 1.92, height)
    for row, (speller, context, _) in enumerate(F6_EXAMPLE):
        e, start = ledger["examples"][speller][context], 0.0
        for line, (_, colour) in F6_LINE.items():
            value = e[line]["estimate"]
            ax.add_patch(plt.Rectangle((0 if value < 0 else start, row - 0.27), value, 0.54, color=colour, lw=0, zorder=2, gid=f"f6-ledger-{row}-{line}"))
            start += max(value, 0)
        ax.plot([e["total"]["estimate"]] * 2, [row - 0.38, row + 0.38], color=INK, lw=1.0, zorder=4)[0].set_gid(f"f6-ledger-{row}-total")
        ax.text(6.30, row, f"{100 - 100 * e['unique_model_fraction']['estimate']:.0f}%", fontsize=NOTE_PT, ha="center", va="center", color=INK).set_gid(f"f6-ledger-{row}-ncf")
    for row, model in F6_ONE_SEQUENCE.items():
        first = contrasts["contrasts"][model]["amount_of_eeg"]["levels"][0]
        if first["level"] != "1":
            raise ValueError(f"the first level is {first['level']!r}, not one flash sequence")
        ax.text(7.95, row, f"{100 * first['disagreement']['estimate']:.1f}%", fontsize=NOTE_PT, ha="center", va="center", color=INK).set_gid(f"f6-ledger-{row}-disagreement")
    for x, y, name in ((6.30, -0.62, "NCF"), (7.95, 0.52, "Disagreement")):
        ax.text(x, y, name, fontsize=NOTE_PT, ha="center", va="center", color=MUTED)
    ax.set_yticks(range(len(F6_EXAMPLE)), [name for _, _, name in F6_EXAMPLE])
    ax.set_ylim(len(F6_EXAMPLE) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.axvline(0, color=INK, lw=0.7, zorder=3)
    ax.set_xlim(-1.8, 5.8)
    ax.set_xticks([0, 2, 4])
    ax.set_xlabel("Bits per letter")
    ax.grid(axis="x", color=GRID, lw=0.5, zorder=0)
    handles = [Patch(facecolor=c, edgecolor="none", label=n) for n, c in F6_LINE.values()] + [Line2D([0], [0], color=INK, lw=1.0, marker="|", ls="", ms=6, mew=1.0, label="Total")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.02 / size[0], 1 - (top + height + 0.38) / size[1]), ncol=4, frameon=False, fontsize=NOTE_PT, columnspacing=1.0, handlelength=0.8,
               handletextpad=0.35, borderpad=0)


def _f6_agree(fig, size, ledger, top, height):
    """Both unique lines of every speller, read without targets and by ablation."""
    ax = _axes_in(fig, size, 5.02, top, height, height)
    ax.plot([-0.1, 4.6], [-0.1, 4.6], color=INK, lw=0.6, zorder=1)
    for split in "AB":
        for line in ("unique_neural", "unique_model"):
            points = ledger["agreement"][split][line]["points"]
            ax.scatter(points["without_target"], points["with_target"], s=4, color=F6_LINE[line][1], alpha=0.45, lw=0, zorder=2, rasterized=True).set_gid(f"f6-agree-{split}-{line}")
    ax.set_xlim(-0.1, 4.6)
    ax.set_ylim(-0.1, 4.6)
    ax.set_xticks(range(5))
    ax.set_yticks(range(5))
    ax.set_xlabel("Without targets, bits per letter")
    ax.set_ylabel("By ablation, bits per letter")
    _grid(ax)
    neural, model = (max(ledger["agreement"][h][line]["largest"] for h in "AB") for line in ("unique_neural", "unique_model"))
    ax.text(0.04, 0.97, f"largest difference\n{neural:.2f} and {model:.2f} bits", transform=ax.transAxes, fontsize=NOTE_PT, va="top", color=INK).set_gid("f6-agree-largest")


@_styled
def figure6(digests: dict, path) -> None:
    """Figure 6: the source ledger of four example spellers, and its agreement with ablation."""

    def build(fig, size):
        top, height = 0.34, 1.80
        _f6_ledger(fig, size, digests["ledger"], digests["contrasts"], top, height)
        _f6_agree(fig, size, digests["ledger"], top, height)
        for x, letter in ((0.0, "a"), (4.52, "b")):
            _letter(fig, size, x, top - 0.32, letter)
        return top + height + 0.52

    save(_fit(build), str(path))


# ------------------------------------------------------------------------------------ S7
S7_PANELS = (("all", "All selections"), ("static", "Static collection"), ("dynamic", "Dynamic stopping"))


@_styled
def figure_s7(digests: dict, path) -> None:
    """Figure S7: reliability of the SWLDA posterior against the target character, before and after the held-out
    temperature, with the number of selections in each bin."""
    cells = digests["reconstruction"]["by_decoder"]["swlda8"]["calibration"]

    def build(fig, size):
        left0, width, gap, height, top = 0.62, 1.82, 0.40, 1.82, 0.42
        bottom = top
        for index, (collection, name) in enumerate(S7_PANELS):
            left = left0 + index * (width + gap)
            ax = _axes_in(fig, size, left, top, width, height)
            ax.plot([0, 1], [0, 1], color=MUTED, lw=0.7, ls=(0, (3, 2)), zorder=1)
            for kind, color, marker in (("raw", MUTED, "o"), ("scaled", KEY, "D")):
                bins = [b for b in cells[collection]["reliability"][kind] if b["n"]]
                x = [b["mean_confidence"] for b in bins]
                y = [b["accuracy"] for b in bins]
                line, = ax.plot(x, y, color=color, lw=0.9, zorder=2)
                line.set_gid(f"s7-{collection}-{kind}")
                for b in bins:
                    ms = 1.8 + 5.2 * math.sqrt(b["n"] / max(c["n"] for c in cells[collection]["reliability"][kind]))
                    ax.plot([b["mean_confidence"]], [b["accuracy"]], ls="", marker=marker, ms=ms, clip_on=False,
                            mfc="none" if b["sparse"] else color, mec=color, mew=0.7, zorder=3)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_xlabel("Mean top-choice probability in the bin", fontsize=LABEL_PT)
            if index == 0:
                ax.set_ylabel("Share that were the target", fontsize=LABEL_PT)
            ax.set_title(f"{name} ({cells[collection]['n_selections']:,} selections)", loc="left", fontsize=LABEL_PT,
                         fontweight="bold")
            _grid(ax)
            _letter(fig, size, left - 0.5 if index == 0 else left - 0.30, 0.02, "abc"[index])
            bottom = top + height
        legend_top = bottom + 0.52
        handles = [Line2D([0], [0], color=MUTED, lw=0.9, marker="o", ms=4, label="Before the held-out temperature"),
                   Line2D([0], [0], color=KEY, lw=0.9, marker="D", ms=4, label="After the held-out temperature"),
                   Line2D([0], [0], color=MUTED, lw=0.7, ls=(0, (3, 2)), label="Identity: confidence equals accuracy")]
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(left0 / size[0], 1 - (legend_top - 0.1) / size[1]),
                   ncol=3, frameon=False, fontsize=NOTE_PT, handlelength=1.8, columnspacing=1.4)
        return legend_top + 0.22

    save(_fit(build), str(path))


# ------------------------------------------------------------------------------------ S8
S8_PANELS = (("prior_share", "Prior share, %"), ("rescue", "Corrected, %"), ("capture", "Overturned, %"))
S8_GROUPS = (("high", "High agreement"), ("low", "Low agreement"), ("difference", "Difference, points"))
S8_EVIDENCE = (("archived", "Archived online choices, nothing rebuilt"), ("swlda8_choices", "SWLDA's choices, read in the same way"),
                ("swlda8", "SWLDA's posterior"))
S8_MARK = {"archived": dict(marker="D", ms=4.4, open=True), "swlda8_choices": dict(marker="s", ms=4.2, open=True), "swlda8": dict(marker="D", ms=4.4, open=False)}
S8_DECODER = {"swlda8": "SWLDA, 8 channels", "swlda16": "SWLDA, 16 channels", "logistic": "Logistic", "xdawn_riemann": "xDAWN-Riemannian",
               "eegnet": "EEGNet-8,2", "pool": "Pool of these three"}


def s8_shares(archived: dict) -> dict:
    """(group, evidence) -> prior share in percent with its interval; the difference of the groups in points."""
    r = archived["result"]
    out = {(g, e): r["groups"][f"static_{g}"]["evidence"][e]["prior_share"] for g in ("high", "low") for e, _ in S8_EVIDENCE}
    return {**out, **{("difference", e): r["low_minus_high"]["swlda8"]["evidence"][e]["prior_share"] for e, _ in S8_EVIDENCE}}


@_styled
def figure_s8(digests: dict, path) -> None:
    """Figure S8: prior influence against neural accuracy as the high-agreement sessions lose flashes, with the
    low-agreement sessions at full length; prior share when the archived online choice is the only neural evidence; and
    the two rates in 30 rebuilt spellers, read at the accuracy of the archived choices."""
    main = digests["evidence_matched"]["result"]["main"]
    archived = digests["archived_choice"]

    def build(fig, size):
        left0, width, gap, height, top = 0.62, 1.82, 0.40, 1.82, 0.42
        x = [100 * v for v in main["curve"]["accuracy"]]
        for index, (outcome, label) in enumerate(S8_PANELS):
            left = left0 + index * (width + gap)
            ax = _axes_in(fig, size, left, top, width, height)
            y = [100 * v for v in main["curve"][outcome]]
            low = [100 * b["ci_low"] for b in main["curve_ci"][outcome]]
            high = [100 * b["ci_high"] for b in main["curve_ci"][outcome]]
            ax.fill_between(x, low, high, color=MUTED, alpha=0.18, lw=0, zorder=1)
            line, = ax.plot(x, y, color=MUTED, lw=0.9, marker="o", ms=2.6, zorder=2)
            line.set_gid(f"s8-{outcome}-curve")
            ax.plot([x[-1]], [y[-1]], ls="", marker="s", ms=4.6, mfc="white", mec=MUTED, mew=0.9, zorder=3)
            point = main["outcomes"][outcome]["low"]
            px, py = 100 * main["target"], 100 * point["estimate"]
            across = main["low_ci"]["accuracy"]
            ax.errorbar([px], [py], xerr=[[px - 100 * across["ci_low"]], [100 * across["ci_high"] - px]],
                        yerr=[[py - 100 * point["ci_low"]], [100 * point["ci_high"] - py]], color=KEY, lw=0.9, marker="D",
                        ms=4.4, zorder=4).lines[0].set_gid(f"s8-{outcome}-low")
            ax.set_xlim(0, 100)
            ax.set_ylim(bottom=0)
            ax.set_xlabel("Neural accuracy, %", fontsize=LABEL_PT)
            ax.set_title(label, loc="left", fontsize=LABEL_PT, fontweight="bold")
            _grid(ax)
            _letter(fig, size, left - 0.5 if index == 0 else left - 0.30, 0.02, "abc"[index])
        legend_top = top + height + 0.52
        handles = [Line2D([0], [0], color=MUTED, lw=0.9, marker="o", ms=3, label="High agreement, first n flashes"),
                   Line2D([0], [0], color=MUTED, lw=0, marker="s", ms=4.6, mfc="white", label="High agreement, all flashes"),
                   Line2D([0], [0], color=KEY, lw=0.9, marker="D", ms=4.4, label="Low agreement, all flashes")]
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(left0 / size[0], 1 - (legend_top - 0.1) / size[1]),
                   ncol=3, frameon=False, fontsize=NOTE_PT, handlelength=1.8, columnspacing=1.4)

        row, low_height = legend_top + 0.62, 1.42
        left, wide = left0 + 0.62, 2.60
        ax = _axes_in(fig, size, left, row, wide, low_height)
        shares = s8_shares(archived)
        for y, (group, _) in enumerate(S8_GROUPS):
            color = {"high": MUTED, "low": KEY, "difference": INK}[group]
            for shift, (evidence, _) in zip((-0.24, 0.0, 0.24), S8_EVIDENCE):
                v, mark = shares[group, evidence], S8_MARK[evidence]
                ax.errorbar([v["estimate"]], [y + shift], xerr=[[v["estimate"] - v["ci_low"]], [v["ci_high"] - v["estimate"]]], color=color, lw=0.9,
                            marker=mark["marker"], ms=mark["ms"], mfc="white" if mark["open"] else color, mec=color, mew=0.9,
                            zorder=3).lines[0].set_gid(f"s8-archived-{group}-{evidence}")
        ax.set_ylim(2.55, -0.55)
        ax.set_yticks(range(3), [name for _, name in S8_GROUPS])
        ax.set_xlim(0, 25)
        ax.set_xlabel("Prior share, %; difference in points", fontsize=LABEL_PT)
        ax.set_title("With and without a rebuilt decoder", loc="left", fontsize=LABEL_PT, fontweight="bold")
        _grid(ax, "x")
        _letter(fig, size, left0 - 0.5, row - 0.40, "d")

        priors = archived["result"]["priors"]["values"].values()
        left = left0 + 2 * (width + gap)
        ax = _axes_in(fig, size, left, row, low_height, low_height)
        points = {e: [v[e]["prior_share"] for v in priors] for e, _ in S8_EVIDENCE}
        end = 5 * math.ceil(max(map(max, points.values())) / 5)
        ax.plot([0, end], [0, end], color=MUTED, lw=0.7, ls=(0, (3, 2)), zorder=1)
        for evidence in ("swlda8", "swlda8_choices"):
            line, = ax.plot(points["archived"], points[evidence], ls="", marker=S8_MARK[evidence]["marker"], ms=3.4, mec=KEY, mew=0.7, zorder=3,
                            mfc="white" if S8_MARK[evidence]["open"] else KEY)
            line.set_gid(f"s8-archived-priors-{evidence}")
        ax.set_xlim(0, end)
        ax.set_ylim(0, end)
        ax.set_xlabel("Prior share, archived choices, %", fontsize=LABEL_PT)
        ax.set_ylabel("Prior share, SWLDA, %", fontsize=LABEL_PT)
        ax.set_title("Each language model", loc="left", fontsize=LABEL_PT, fontweight="bold")
        _grid(ax)
        _letter(fig, size, left - 0.42, row - 0.40, "e")

        legend_top = row + low_height + 0.52
        handles = [Line2D([0], [0], color=INK, lw=0.9, marker=S8_MARK[e]["marker"], ms=S8_MARK[e]["ms"], mfc="white" if S8_MARK[e]["open"] else INK, label=name)
                   for e, name in S8_EVIDENCE]
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(left0 / size[0], 1 - (legend_top - 0.1) / size[1]),
                   ncol=3, frameon=False, fontsize=NOTE_PT, handlelength=1.8, columnspacing=1.4)

        row, wide = legend_top + 0.62, 2.18
        read = archived["result"]["at_archived_accuracy"]["without_online_model"]
        at = read["archived_accuracy"]["estimate"]
        for index, (outcome, label) in enumerate(S8_PANELS[1:]):
            left = left0 + index * (wide + 0.42)
            ax = _axes_in(fig, size, left, row, wide, low_height)
            rate = read["rates"][outcome]
            line, = ax.plot(grid := np.linspace(30, 86, 60), np.polyval(rate["curve"], grid), color=MUTED, lw=0.9, zorder=1)
            line.set_gid(f"s8-spellers-{outcome}-curve")
            for decoder in S8_DECODER:
                mine = [p for p in read["points"] if p["decoder"] == decoder]
                color, hollow = (KEY if decoder == "swlda8" else MUTED), decoder in DECODER_OPEN
                ax.plot([p["accuracy"] for p in mine], [p[outcome] for p in mine], ls="", marker=DECODER_MARKER[decoder], ms=3.4, mec=color, mew=0.7,
                        mfc="white" if hollow else color, zorder=3 if decoder == "swlda8" else 2)[0].set_gid(f"s8-spellers-{outcome}-{decoder}")
            v = rate["read"]
            ax.axvline(at, color=INK, lw=0.7, ls=(0, (3, 2)), zorder=1)
            ax.errorbar([at], [v["estimate"]], yerr=[[v["estimate"] - v["ci_low"]], [v["ci_high"] - v["estimate"]]], color=INK, lw=0.9, marker="*", ms=6,
                        zorder=4).lines[0].set_gid(f"s8-spellers-{outcome}-read")
            ax.set_xlim(30, 90)
            ax.set_ylim(bottom=0)
            ax.set_xlabel("Neural accuracy, %", fontsize=LABEL_PT)
            ax.set_title(label, loc="left", fontsize=LABEL_PT, fontweight="bold")
            _grid(ax)
            _letter(fig, size, left - (0.5 if index == 0 else 0.30), row - 0.40, "fg"[index])
        handles = [Line2D([0], [0], ls="", marker=DECODER_MARKER[d], ms=3.8, mec=KEY if d == "swlda8" else MUTED, mew=0.7,
                          mfc="white" if d in DECODER_OPEN else KEY if d == "swlda8" else MUTED, label=name) for d, name in S8_DECODER.items()]
        handles += [Line2D([0], [0], color=MUTED, lw=0.9, label="Curve over the 30"),
                    Line2D([0], [0], color=INK, lw=0.9, marker="*", ms=6, label="At the accuracy of\nthe archived choices")]
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=((left0 + 2 * wide + 0.42 + 0.12) / size[0], 1 - (row - 0.05) / size[1]),
                   ncol=1, frameon=False, fontsize=NOTE_PT, handlelength=1.6, labelspacing=0.55)
        return row + low_height + 0.45

    save(_fit(build), str(path))


# ------------------------------------------------------------------------------------ S9
S9_BARS = (("Neural", KEY), ("Prior", ACCENT3), ("Fused", INK))
CONVENTIONAL_NAME = {
    "neural_top_p": "Neural top probability",
    "neural_entropy_bits": "Neural entropy (bits)",
    "neural_margin": "Neural margin",
    "neural_support": "Neural support",
    "disagreement": "Neural and fused choices disagree",
    "reversal_margin": "Reversal margin",
    "prior_top_p": "Prior top probability",
    "prior_entropy_bits": "Prior entropy (bits)",
    "fused_top_p": "Fused top probability",
    "fused_entropy_bits": "Fused entropy (bits)",
    "fused_margin": "Fused margin",
}


def counterexample(identifiability: dict) -> dict:
    return identifiability["counterexample"]


def swap_relabelling(ce: dict, tol: float = 1e-9):
    """The permutation of the symbols under which scenario B is scenario A with its two sources
    exchanged (B's neural term is A's prior, B's prior is A's neural term, and B's fused
    distribution is A's), or None when there is none."""
    n = len(ce["neural"])
    for sigma in itertools.permutations(range(n)):
        if (all(abs(ce["A"]["prior"][sigma[k]] - ce["neural"][k]) < tol for k in range(n))
                and all(abs(ce["neural"][sigma[k]] - ce["B"]["prior"][k]) < tol for k in range(n))
                and all(abs(ce["A"]["fused"][sigma[k]] - ce["B"]["fused"][k]) < tol
                        for k in range(n))):
            return sigma
    return None


def _note(fig, size, x_in, y_in, text, gid, width, color=MUTED, ha="left", weight="normal",
          fontsize=None):
    """Wrapped note placed in inches from the top left; returns the y of its last line's foot."""
    wrapped = textwrap.fill(text, width=width, break_on_hyphens=False)
    artist = fig.text(x_in / size[0], 1 - y_in / size[1], wrapped,
                      fontsize=NOTE_PT if fontsize is None else fontsize, color=color, ha=ha,
                      va="top", linespacing=1.25, fontweight=weight)
    artist.set_gid(gid)
    lines = wrapped.count("\n") + 1
    return y_in + lines * (NOTE_PT * 1.25 / 72)


def _swlda_expanded(decoder: str) -> str:
    """The decoder's plain name with SWLDA spelled out, for its first use in a figure."""
    return DECODER_NAME[decoder].replace(
        "SWLDA", "stepwise linear discriminant analysis (SWLDA),", 1)


def _matched_summaries(fig, size, digests, top_in):
    ce = counterexample(digests["identifiability"])
    if swap_relabelling(ce) is None:
        raise ValueError("scenario B is not scenario A with the two sources swapped under any "
                         "relabelling of the symbols")
    n_symbols = len(ce["neural"])
    axes_top, height, width = top_in + 0.34, 1.12, 1.70
    lefts = (0.60, 2.50)
    for index, (left, key) in enumerate(zip(lefts, ("A", "B"))):
        ax = _axes_in(fig, size, left, axes_top, width, height)
        series = (ce["neural"], ce[key]["prior"], ce[key]["fused"])
        for offset, (values, (_name, colour)) in zip((-0.27, 0.0, 0.27), zip(series, S9_BARS)):
            ax.bar(np.arange(n_symbols) + offset, values, width=0.25, color=colour,
                   edgecolor="white", linewidth=0.3, zorder=3)
        ax.set_xlim(-0.55, n_symbols - 0.45)
        ax.set_ylim(0, 1)
        ax.set_xticks(range(n_symbols))
        ax.set_xticklabels([str(i + 1) for i in range(n_symbols)])
        ax.set_yticks([0, 0.5, 1])
        ax.set_xlabel("Symbol")
        if index == 0:
            ax.set_ylabel("Probability")
        else:
            ax.tick_params(labelleft=False)
        ax.set_title(f"Scenario {key}", loc="left", fontsize=LABEL_PT, fontweight="bold")
        _grid(ax, "y")
        ax.text(0.97, 0.95, f"NCF {ce[key]['ncf']:.3f}", transform=ax.transAxes, ha="right",
                va="top", fontsize=7.0, fontweight="bold", color=INK)
    legend_y = axes_top + height + 0.42
    fig.legend(handles=[Patch(facecolor=colour, edgecolor="none", label=name)
                        for name, colour in S9_BARS],
               loc="upper center", ncol=3, frameon=False, fontsize=NOTE_PT,
               bbox_to_anchor=((lefts[0] + lefts[1] + width) / 2 / size[0],
                               1 - legend_y / size[1]),
               handlelength=1.0, handleheight=0.8, handletextpad=0.5, columnspacing=1.6)
    bottom = _note(
        fig, size, 0.02, legend_y + 0.22,
        "B is A with the two sources swapped, up to relabelling of the symbols. Both priors are "
        "permutations of the neural probabilities, so every conventional summary matches. NCF is "
        "the neural contribution fraction; prior share is 1 \u2212 NCF.",
        "swap-note", 92)
    # the conventional summaries, identical in A and B
    summaries = ce["A"]["conventional_summaries"]
    left, right = 4.62, 6.86
    _note(fig, size, left, axes_top - 0.30,
          f"{len(summaries)} conventional summaries, identical in A and B", "summary-title", 60,
          color=INK, weight="bold", fontsize=LABEL_PT)
    row = axes_top - 0.10
    pitch = 0.128
    for name, value in summaries.items():
        for text, x_in, ha, gid in ((CONVENTIONAL_NAME[name], left, "left", f"summary-label:{name}"),
                                    (f"{value:.3f}", right, "right", f"summary-value:{name}")):
            artist = fig.text(x_in / size[0], 1 - row / size[1], text, fontsize=NOTE_PT, color=INK,
                              ha=ha, va="top")
            artist.set_gid(gid)
        row += pitch
    difference = ce["max_abs_difference_conventional_summaries"]
    _note(fig, size, left, row + 0.02,
          f"Largest difference between A and B: {difference:.1f}", "summary-difference", 60)
    row += 0.02 + 0.14

    def rule(y_in):
        fig.add_artist(Line2D([left / size[0], right / size[0]], [1 - y_in / size[1]] * 2,
                              color=GRID, lw=0.6, transform=fig.transFigure))

    # the counterexample's NCF and the recorded data's explained variance carry the same weight
    identifiability = digests["identifiability"]
    decoder = identifiability["headline_decoder"]
    block = identifiability["explained_variance"][decoder]
    r2_block = block["r2"]
    heavy = dict(fontsize=NOTE_PT + 0.5, fontweight="bold", color=INK, va="top")
    rule(row + 0.04)
    fig.text(left / size[0], 1 - (row + 0.09) / size[1], "NCF", ha="left", **heavy)
    fig.text(right / size[0], 1 - (row + 0.09) / size[1],
             f"A {ce['A']['ncf']:.3f}, B {ce['B']['ncf']:.3f}", ha="right", **heavy)
    row += 0.29
    rule(row - 0.03)
    fig.text(left / size[0], 1 - (row + 0.02) / size[1], "R\u00b2 of NCF", ha="left", **heavy)
    value = fig.text(right / size[0], 1 - (row + 0.02) / size[1],
                     f"{r2_block['estimate']:.3f} (95% CI {r2_block['ci_low']:.3f} to "
                     f"{r2_block['ci_high']:.3f})", ha="right", **heavy)
    value.set_gid("explained-variance-note")
    detail_bottom = _note(
        fig, size, left, row + 0.17,
        f"NCF regressed on these summaries in the {block['n_selections_used']:,} recorded "
        f"selections, cross-fitted by participant; decoded by {_swlda_expanded(decoder)}.",
        "explained-variance-detail", 56, color=INK)
    return max(bottom, detail_bottom)


@_styled
def figure_s9(digests: dict, path) -> None:
    """Figure S9: two decisions with the same conventional summaries and different neural contribution fractions."""
    save(_fit(lambda fig, size: _matched_summaries(fig, size, digests, 0.0)), str(path))


# ------------------------------------------------------------------------------------ S10
# The source ledger where mainly one source changes, and spellers of equal accuracy.
S10_CHANGE = (("amount_of_eeg", "More EEG", "Flash\nsequences", 1.05), ("position_in_word", "More context", "Letter of\nthe word", 1.20),
              ("electrodes_own_temperature", "Electrodes", "", 0.60), ("digits", "Text", "", 0.60))
S10_LEVEL_NAME = {"Dry": "dry", "Wet": "wet", "letters": "word", "digits": "digit"}


def _s10_change(fig, size, contrasts, top, height):
    """The ledger with the 5-gram where mainly one source changes: solid, without targets; dotted, by ablation."""
    left, of = 0.50, contrasts["contrasts"]["ngram5_kn"]
    for index, (name, title, xlabel, width) in enumerate(S10_CHANGE):
        ax = _axes_in(fig, size, left, top + 0.13, width, height - 0.13)
        levels = of[name]["levels"]
        x = np.arange(len(levels))
        for value, colour, style in (("posterior_entropy", MUTED, dict(ls=(0, (4, 2)), lw=0.9)), ("unique_neural", KEY, dict(marker="o", ms=2.8)), ("true_neural", KEY, dict(ls=":", marker="o", ms=2.8, mfc="white", mew=0.6)),
                                     ("unique_model", ACCENT3, dict(marker="o", ms=2.8)), ("true_model", ACCENT3, dict(ls=":", marker="o", ms=2.8, mfc="white", mew=0.6))):
            ax.plot(x, [v[value]["estimate"] for v in levels], color=colour, zorder=2 if value.startswith("post") else 3, **{"lw": 0.9, **style})[0].set_gid(f"s10-change-{name}-{value}")
        ax.set_xlim(-0.35, len(levels) - 0.65)
        ax.set_ylim(-0.15, 4.95)
        ax.set_yticks(range(5))
        ax.set_xticks(x, [S10_LEVEL_NAME.get(v["level"], v["level"]) for v in levels])
        ax.set_title(title, fontsize=NOTE_PT, pad=3, color=INK)
        ax.set_xlabel(xlabel)
        if index:
            ax.tick_params(labelleft=False)
        else:
            ax.set_ylabel("Bits per letter")
        _grid(ax, "y")
        left += width + 0.06
    handles = [Line2D([0], [0], color=KEY, lw=0.9, marker="o", ms=2.8, label="Unique neural"), Line2D([0], [0], color=ACCENT3, lw=0.9, marker="o", ms=2.8, label="Unique model"),
               Line2D([0], [0], color=INK, lw=0.9, ls=":", marker="o", ms=2.8, mfc="white", mew=0.6, label="By ablation"), Line2D([0], [0], color=MUTED, lw=0.9, ls=(0, (4, 2)), label="Posterior entropy")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.46 / size[0], 1 - (top + height + 0.42) / size[1]), ncol=4, frameon=False, fontsize=5.8, columnspacing=1.2, handlelength=1.5,
               handletextpad=0.35, borderpad=0)


def _s10_alike(fig, size, digests, top, height):
    """Fused accuracy against the unique-model fraction, both with the right context, the fraction read without targets; the colour says how many correct choices are
    lost with another trial's context."""
    ax = _axes_in(fig, size, 4.80, top, 1.45, height)
    models = digests["account"]["models"]
    ngram = np.array([m.startswith("ngram") for m in models])
    for split in "AB":
        e = {k: 100 * np.array(v) for k, v in digests["ledger"]["equal_accuracy"][split]["points"].items()}
        kind = np.tile(ngram, len(e["accuracy"]) // len(models))
        for name, keep, marker, area in (("neural", ~kind, "o", 4), ("ngram", kind, "^", 7)):
            drawn = ax.scatter(e["accuracy"][keep], e["fraction_without_target"][keep], c=e["overturned"][keep], s=area, marker=marker, cmap="viridis", vmin=0, vmax=20, lw=0, alpha=0.85, zorder=2, rasterized=True)
            drawn.set_gid(f"s10-alike-{split}-{name}")
    ax.set_xlim(20, 95)
    ax.set_ylim(0, 66)
    ax.set_xticks([20, 40, 60, 80])
    ax.set_yticks([0, 20, 40, 60])
    ax.set_xlabel("Fused character accuracy, %")
    ax.set_ylabel("Unique-model fraction, %")
    _grid(ax)
    ax.legend(handles=[Line2D([0], [0], ls="", marker="^", ms=3.2, color=MUTED, label="n-gram"), Line2D([0], [0], ls="", marker="o", ms=2.6, color=MUTED, label="neural")], loc="upper right",
              bbox_to_anchor=(1.02, 1.03), fontsize=5.8, frameon=False, handletextpad=0.1, labelspacing=0.15, borderpad=0.1)
    bar = _axes_in(fig, size, 6.33, top + 0.10, 0.07, height - 0.20)
    fig.colorbar(drawn, cax=bar, ticks=[0, 10, 20]).outline.set_visible(False)
    bar.tick_params(length=0, pad=1.5, labelsize=5.8)
    bar.set_ylabel("Choices lost, wrong\ncontext, %", fontsize=5.8, labelpad=2.5)


@_styled
def figure_s10(digests: dict, path) -> None:
    """Figure S10: the ledger where mainly one source changes, and fused accuracy against the unique-model fraction."""

    def build(fig, size):
        top, height = 0.16, 1.50
        _s10_change(fig, size, digests["contrasts"], top, height)
        _s10_alike(fig, size, digests, top, height)
        for x, letter in ((0.0, "a"), (4.28, "b")):
            _letter(fig, size, x, top - 0.14, letter)
        return top + height + 0.66

    save(_fit(build), str(path))


# ------------------------------------------------------------------------------------ main
DRAW = {"Figure5": figure5, "Figure6": figure6, "eFigure7": figure_s7, "eFigure8": figure_s8, "eFigure9": figure_s9, "eFigure10": figure_s10}


def main(argv: list | None = None) -> None:
    """Draw every figure, or only the ones named (for example `Figure6 eFigure10`)."""
    names = list(argv if argv is not None else sys.argv[1:]) or list(DRAW)
    unknown = [n for n in names if n not in DRAW]
    if unknown:
        raise SystemExit(f"unknown figures {unknown}; known: {list(DRAW)}")
    digests = load_digests()
    FIGURES.mkdir(parents=True, exist_ok=True)
    for name in names:
        DRAW[name](digests, FIGURES / name)
    print("figures written to", FIGURES)


if __name__ == "__main__":
    main()
