"""Figures 5 to 7 and the new supplementary figures (S7 to S15) for the decoder-validity,
dynamic-stopping, replay, stopping-frontier, early-warning, information and hidden-message analyses.

Every number on every figure is read from a digest under results/digests/ by key path at draw
time; nothing is typed in here. The digests are:

    decoder_ladder_digest.json     attribution outcomes under each of six neural decoders
    decoder_validity_digest.json   agreement of each decoder with the archived online system
    measure_comparison_digest.json the neural contribution fraction against simpler signals
    dynamic_stopping_digest.json   dynamic-stopping rules replayed on the recorded flashes
    ncf_identifiability_digest.json   the matched-summary counterexample and explained variance
    ncf_intervention_digest.json   the dual-source intervention (Delta) and partial correlations
    stopping_arms_digest.json      nested held-out error-speed trade-off of the stopping rules
    ncf_headlines_digest.json      Holm-adjusted p values of the three headline questions
    free_composition_digest.json   closed-loop replay on new text (S10 only)
    conversational_frontier_digest.json   conversational stopping frontiers (Figure 7 only)
    ncf_early_warning_digest.json  temporal NCF early warning (S11 only)

Figure 5 (main text)
    a  the decoder ladder: participant-weighted neural-only accuracy against phantom agreement,
       prior capture, prior share, rescue rate and capture rate, one marker per decoder, with the
       archived online system's own accuracy as a vertical reference line
    b  how closely the reconstructed SWLDA decoder reproduces the archived online system: static
       selection agreement, the dynamic-stopping check against the archive, and stopping-point
       concordance
    c  accuracy against mean seconds per selection under the true context
    d  the same under permuted context, for the reference prior and for the 5-gram prior

Supplementary figures (files eFigure7 to eFigure9; S6 is regenerated in make_revision_figures.py)
    S7  pairwise phi of correctness among the archived online system and every decoder
    S8  head-to-head discrimination of the neural contribution fraction, and its robustness
    S9  every dynamic-stopping rule, both priors, both contexts, accuracy and language-model-driven
        errors against seconds per selection

Figure 6 (main text), the source ledger and its uses (source_ledger_digest,
natural_experiments_digest, information_account_digest, label_free_weight_digest,
patient_in_loop_digest, hidden_message_digest)
    a  unique neural, shared and unique model bits per letter of three example spellers
    b  unique bits read without targets against the bits measured by ablation, one point per speller
    c  the ledger where mainly one source changes: more EEG, more context, electrodes, digits
    d  fused accuracy against the unique-model fraction, one point per speller
    e  error of the unique-model fraction: pooled NCF as it stands, other measures through curves
    f  accuracy points by which each way of setting the weight falls short of the best one
    g  text typed without attention: shared bits, and windows of 20 letters that pass each test
    h  fully correct messages in three cohorts, by use of the language model

Supplementary figure S15 (file eFigure15), setting the weight of a language model
    a  error of the predicted harm of a misleading context, by measure
    b  correct EEG choices lost by each speller when one level sets the weight, by measure
    c  participant-speller pairs that lost more than 5% of letters, by letters used
    d  AUROC for text that the model does not fit, by measure

Supplementary figure S14 (file eFigure14), source attribution beside conventional summaries
    a  the matched-summary counterexample: two scenarios whose conventional summaries are
       identical (B is A with the two sources swapped) and whose NCF differs
    b  the dual-source intervention: change in the emission when the context is replaced minus
       when the EEG is replaced (Delta) against prior share, the binned means, and the oriented
       partial Spearman correlation of prior share and of each conventional predictor
    c  the error-speed trade-off: accuracy under misleading context (thresholds chosen under
       correct context) against seconds per selection under correct context, nested held-out
       points with 95% intervals, with the three headline tests marked as nulls

Supplementary figure S10 (replay outcomes, file eFigure10), built when
results/digests/free_composition_digest.json exists (digest key "free")
    a  phantom agreement, prior capture and the accuracy change from the prior by target set
       (conversational messages, rare names, random strings, digit strings) for the reference
       prior and the 5-gram prior, no correction
    b  accuracy change by the position of the intended character (space, word start, within
       word) and the share of emissions that are a double space
    c  message outcomes by correction policy: delivered exactly, at least one prior-decided
       character, selections per message
    d  error propagation: prior capture after an uncorrected error minus after a correct
       character, overall and within each position
    e  the stopping rule with a neural-support floor (neural fallback) minus the language prior,
       reference prior, immediate correction
The word-boundary-aware replay of the reference prior is a reserved series (hollow mark) in
every panel: it is drawn from the digest's `word_boundary_aware` block when that block exists,
left out when it does not, and shown as "pending" only in a draft build (`draft=True`).

Figure 7 (main text), built when results/digests/conversational_frontier_digest.json exists
(digest key "frontier"): accuracy per attempt against flashes per attempt in simulated
conversational spelling, every rule over its threshold grid (neural only, language prior, the
neural-support floor, the accelerator, the neural-share floor and the cap on the prior's pull,
all but the first two with the neural fallback at the cap)
    a  the reference prior (word-boundary projection; the first-character projection dashed for
       the language prior and the accelerator), pending until the digest holds its block
    b  the 5-gram prior
Each rule's copy-spelling threshold point is a hollow marker under the correct-prefix context
and a cross under the emitted context. Curves join measured thresholds only.

Supplementary figure S11 (file eFigure11), built when results/digests/ncf_early_warning_digest.json
exists (digest key "early_warning"): the temporal NCF early-warning readings
    a  copy-spelling, both priors and both contexts: each warning policy's sweep ends and its
       reading at the target speed beside the simple rules
    b  the conversational primary, pending until the digest holds its block
    c  the paired differences at the target speed, one row per setting

Plain names. Decoders and rules carry the words below on every figure; the short codes the
analysis code uses (P0, P1, ...) appear only in a caption when a reader needs to find the
matching table, never as a figure's only label. See DECODER_NAME and RULE_NAME.

Colour grammar, as in every other figure of the study: KEY (blue) is the neural decoder, ACCENT3
(vermilion) is the language-model prior and anything the prior is responsible for, INK
(charcoal) is the fused or combined decision, CONTEXT and MUTED (greys) are reference material.
Line style grammar added here: a dashed line is a rule whose last-flash fallback is the neural
argmax ("neural fallback"); a dotted line is the prior mixed with 10% uniform.
"""
from __future__ import annotations

import collections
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
from matplotlib.colors import LinearSegmentedColormap, LogNorm, to_hex
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

PROJECT = Path(__file__).resolve().parents[1]
KIT = Path(__file__).resolve().parent / "figure_style"
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(KIT))

from hochberg_kit import ACCENT2, ACCENT3, CONTEXT, INK, KEY, MUTED, apply_style, save  # noqa: E402
from make_figures import CONDITION_LABEL, STUDY_LABEL  # noqa: E402

DIGESTS = PROJECT / "results" / "digests"
FIGURES = PROJECT / "results" / "figures"

# ------------------------------------------------------------------------------ plain names
# Decided once; the manuscript and supplement use the same words.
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

RULE_NAME = {
    "P0": "Neural only",
    "P1": "Language prior",
    "P1a": "Prior with 10% uniform",
    "P2": "Prior with neural-support floor",
    "P2v": "Prior with neural-support floor (neural fallback)",
    "P3": "Prior as accelerator (fused fallback)",
    "P3v": "Prior as accelerator (neural fallback)",
    "P4": "Prior with neural-share floor",
    "P4v": "Prior with neural-share floor (neural fallback)",
    "P6v": "Prior with a cap on the prior's pull (neural fallback)",
    "P7v": "Learned commit rule (neural fallback)",
    "P8v": "Learned commit rule + prior share (neural fallback)",
}
PRIOR_NAME = {"Qwen/Qwen2.5-32B": "Qwen2.5-32B prior", "ngram5_kn": "5-gram KN prior"}
CONTEXT_NAME = {"true": "Correct context", "permuted": "Misleading context"}

# The four rules the main-text figure draws, with one style each.
FIG5_RULES = ("P0", "P1", "P1a", "P3v")
RULE_STYLE = {
    "P0": dict(color=KEY, marker="o", ls="-", filled=True),
    "P1": dict(color=ACCENT3, marker="s", ls="-", filled=True),
    "P1a": dict(color=ACCENT3, marker="^", ls=":", filled=False),
    "P3v": dict(color=INK, marker="D", ls="--", filled=True),
}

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
    digests = _load_required()
    for key, name in (("free", "free_composition_digest.json"), ("frontier", "conversational_frontier_digest.json"),
                      ("early_warning", "ncf_early_warning_digest.json"),
                      ("reconstruction", "reconstruction_validity_digest.json"),
                      ("evidence_matched", "evidence_matched_fidelity_digest.json"),
                      ("archived_choice", "archived_choice_digest.json"),
                      ("account", "information_account_digest.json"), ("level", "share_level_digest.json"),
                      ("hidden", "hidden_message_digest.json"), ("ledger", "source_ledger_digest.json"),
                      ("contrasts", "natural_experiments_digest.json"), ("attention", "patient_in_loop_digest.json"),
                      ("kept", "audit_archive_digest.json"), ("typed", "audit_typed_digest.json"), ("rules", "audit_weight_digest.json")):
        if (DIGESTS / name).exists():
            digests[key] = _load(name)
    return digests


def _load_required() -> dict:
    return {
        "ladder": _load("decoder_ladder_digest.json"),
        "validity": _load("decoder_validity_digest.json"),
        "measure": _load("measure_comparison_digest.json"),
        "dynamic": _load("dynamic_stopping_digest.json"),
        "identifiability": _load("ncf_identifiability_digest.json"),
        "intervention": _load("ncf_intervention_digest.json"),
        "arms": _load("stopping_arms_digest.json"),
        "headlines": _load("ncf_headlines_digest.json"),
    }


def _pct(block):
    return 100 * block["estimate"], 100 * block["ci_low"], 100 * block["ci_high"]


# ------------------------------------------------------------------------------ data access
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


def curve(dynamic: dict, prior: str, context: str, rule: str, variant: str = "swlda8",
          tau_n=None, kappa=None) -> list:
    """Replay rows of one rule, ordered by tau: dicts with tau, accuracy (%), mean_seconds, ..."""
    rows = [
        r for r in dynamic["curves"][variant][prior][context]
        if r["rule"] == rule and r["tau_n"] == tau_n and r["kappa"] == kappa
    ]
    return sorted(rows, key=lambda r: r["tau"])


def _hastened_share(rows: list, tau: float) -> float:
    (row,) = [r for r in rows if abs(r["tau"] - tau) < 1e-9]
    return 100 * row["prior_hastened_share"]


# ------------------------------------------------------------------------------ Figure 5
REFERENCE_PRIOR = "Qwen/Qwen2.5-32B"


def chosen_taus(dynamic: dict, prior: str) -> dict:
    """Each rule's own stopping threshold, as chosen on the other participants' folds.

    Figure 5 encloses this threshold on each rule's curve and prints Language prior's
    prior-hastened share at its own. A rule's threshold is the most frequent choice across the
    folds of the digest's nested selection under true context, for the prior of the panel (the
    permuted-context panels show the true-context choice). The draw refuses to continue when
    the folds split evenly, so the figure cannot single out a threshold the analysis did not
    select.
    """
    variant = dynamic["design"]["primary_variant"]
    choices = dynamic["nested"][variant][prior]["choices_true_context"]
    taus = {}
    for rule in FIG5_RULES:
        counts = collections.Counter(fold["tau"] for fold in choices[rule]["by_fold"])
        (best, n_best), *rest = counts.most_common()
        if rest and rest[0][1] == n_best:
            raise RuntimeError(
                f"Figure 5 singles out the threshold the held-out folds chose for {rule} "
                f"({prior}), but the folds split evenly: {dict(counts)}")
        taus[rule] = best
    return taus


def nested_hastened_share(dynamic: dict, prior: str, scope: str) -> float:
    """The held-out estimate of Language prior's prior-hastened share (a fraction) in one scope
    of the nested selection: 'true' (chosen and scored under true context), 'permuted' (chosen
    and scored under permuted context) or 'true_choice_on_permuted' (chosen under true context,
    scored on permuted context, which is what the permuted-context panels show)."""
    variant = dynamic["design"]["primary_variant"]
    block = dynamic["nested"][variant][prior]["scopes"][scope]["P1"]
    return block["prior_hastened_share"]["estimate"]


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
        "phantom_agreement": (ACCENT3, "Phantom agreement\n(% of selections)", None),
        "prior_capture": (ACCENT3, "Prior capture\n(% of selections)", None),
        "prior_share": (ACCENT3, "Prior share\n(% of displacement)", None),
        "rescue_rate": (INK, "Rescue rate\n(% of neural errors)", None),
        "capture_rate": (INK, "Capture rate\n(% of neural-correct)", None),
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


# Stacking order of the enlarged marker at the held-out threshold. At that threshold the four
# rules' markers sit within a second of each other and a point of accuracy, so the one the
# panel annotates (Language prior) is drawn last, on top, and the leader line starts at it.
ENLARGED_ZORDER = {"P0": 5.0, "P3v": 5.2, "P1a": 5.4, "P1": 6.0}


def _draw_rule(ax, rows, rule, emphasise):
    style = RULE_STYLE[rule]
    x = [r["mean_seconds"] for r in rows]
    y = [100 * r["accuracy"] for r in rows]
    face = style["color"] if style["filled"] else "none"
    ax.plot(x, y, color=style["color"], ls=style["ls"], lw=0.9, zorder=3,
            solid_capstyle="round")
    ax.plot(x, y, ls="", marker=style["marker"], ms=2.9, mfc=face, mec=style["color"],
            mew=0.6, zorder=4)
    for row in rows:
        if abs(row["tau"] - emphasise) < 1e-9:
            ax.plot([row["mean_seconds"]], [100 * row["accuracy"]], ls="", marker=style["marker"],
                    ms=5.4, mfc=face, mec=style["color"] if not style["filled"] else "white",
                    mew=0.9 if not style["filled"] else 0.6, zorder=ENLARGED_ZORDER[rule])


def _panel_cd(fig, size, digests, top_in):
    dynamic = digests["dynamic"]
    tau_first, tau_last = dynamic["design"]["tau_grid"][0], dynamic["design"]["tau_grid"][-1]
    height = 2.0
    width = 1.74
    lefts = [0.62, 2.86, 5.08]
    specs = [
        (REFERENCE_PRIOR, "true"),
        (REFERENCE_PRIOR, "permuted"),
        ("ngram5_kn", "permuted"),
    ]
    # One vertical range for the three panels, from the lowest to the highest accuracy any of
    # the four rules reaches in any of them, so that a gap between two curves is the same
    # height wherever it is read.
    accuracies = [100 * row["accuracy"] for prior, context in specs for rule in FIG5_RULES
                  for row in curve(dynamic, prior, context, rule)]
    ylim = (2 * math.floor((min(accuracies) - 3) / 2), 2 * math.ceil((max(accuracies) + 2) / 2))
    for index, (prior, context) in enumerate(specs):
        ax = _axes_in(fig, size, lefts[index], top_in + 0.34, width, height)
        rows_by_rule = {r: curve(dynamic, prior, context, r) for r in FIG5_RULES}
        taus = chosen_taus(dynamic, prior)
        for rule in FIG5_RULES:
            _draw_rule(ax, rows_by_rule[rule], rule, taus[rule])
        ax.set_xlim(10, 30)
        ax.set_ylim(*ylim)
        ax.set_xlabel("Mean time per selection (s)")
        ax.set_ylabel("Accuracy (%)")
        ax.set_title(f"{CONTEXT_NAME[context]}, {PRIOR_NAME[prior]}", loc="left",
                     fontsize=LABEL_PT, fontweight="bold")
        _grid(ax)
        # the first and last threshold of the neural-only curve, set where no curve runs
        p0 = rows_by_rule["P0"]
        above = prior == "ngram5_kn"
        ax.annotate(f"\u03c4 = {tau_first:g}", (p0[0]["mean_seconds"], 100 * p0[0]["accuracy"]),
                    xytext=(-4, 3) if above else (4, -6), textcoords="offset points",
                    fontsize=NOTE_PT, color=KEY, ha="right" if above else "left",
                    va="bottom" if above else "top")
        ax.annotate(f"\u03c4 = {tau_last:g}", (p0[-1]["mean_seconds"], 100 * p0[-1]["accuracy"]),
                    xytext=(0, 5 if above else -6), textcoords="offset points",
                    fontsize=NOTE_PT, color=KEY, ha="center", va="bottom" if above else "top")
        share = _hastened_share(rows_by_rule["P1"], taus["P1"])
        (p1_row,) = [r for r in rows_by_rule["P1"] if abs(r["tau"] - taus["P1"]) < 1e-9]
        ax.annotate(
            f"Prior-hastened:\n{share:.1f}% of commits\nat \u03c4 = {taus['P1']:g}",
            (p1_row["mean_seconds"], 100 * p1_row["accuracy"]),
            xytext=(0.50, 0.12), textcoords="axes fraction", fontsize=NOTE_PT, color=ACCENT3,
            ha="left", va="center",
            arrowprops=dict(arrowstyle="-", lw=0.6, color=ACCENT3, shrinkA=0, shrinkB=3),
        )
    _letter(fig, size, 0.02, top_in - 0.02, "c")
    _letter(fig, size, lefts[1] - 0.62, top_in - 0.02, "d")
    handles = [
        Line2D([], [], color=RULE_STYLE[r]["color"], ls=RULE_STYLE[r]["ls"],
               marker=RULE_STYLE[r]["marker"], ms=3.6, lw=0.9,
               mfc=RULE_STYLE[r]["color"] if RULE_STYLE[r]["filled"] else "none",
               label=RULE_NAME[r])
        for r in FIG5_RULES
    ]
    legend_y = top_in + 0.34 + height + 0.62
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=NOTE_PT,
               bbox_to_anchor=(0.52, 1 - legend_y / size[1]),
               handletextpad=0.5, columnspacing=1.6)
    n_folds = dynamic["design"]["nested_folds"]
    fig.text(0.52, 1 - (legend_y + 0.28) / size[1],
             "Enlarged markers: each rule's threshold chosen on the other participants' folds "
             f"under correct context (the most frequent choice across the {n_folds} folds).\n"
             "Curves are point estimates. The paired held-out and matched-speed intervals are "
             "in the Supplement tables.",
             fontsize=NOTE_PT, color=MUTED, ha="center", va="top", linespacing=1.25)
    return legend_y + 0.24 + 0.26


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
        after_b = _panel_b(fig, size, digests, after_a + 0.12)
        return _panel_cd(fig, size, digests, after_b + 0.10)

    save(_fit(build), str(path))


# ------------------------------------------------------------------------------------ S7
PHI_MEMBERS = ("online", "logistic", "xdawn_riemann", "eegnet", "pool", "swlda8",
               "swlda8_static_rule")
MEMBER_NAME = {
    "online": "Archived online",
    "logistic": "Logistic",
    "xdawn_riemann": "xDAWN-Riemannian",
    "eegnet": "EEGNet-8,2",
    "pool": "Pool of the three",
    "swlda8": "Rebuilt SWLDA, posterior",
    "swlda8_static_rule": "Rebuilt SWLDA, static rule",
}
PHI_STRATA = (("all", "All selections"), ("static", "Static collection"),
              ("dynamic", "Dynamic stopping"))
PHI_CMAP = LinearSegmentedColormap.from_list("phi", ["#F3F6FB", "#9DB7DE", KEY])
PHI_VMIN, PHI_VMAX = 0.3, 1.0


def phi_lookup(pairs: dict) -> dict:
    """(first, second) -> phi for every pair in either order."""
    out = {}
    for key, block in pairs.items():
        first, second = key.split("_vs_")
        out[(first, second)] = out[(second, first)] = block["phi"]
    return out


def _cell_text_color(value, vmin, vmax):
    return "white" if (value - vmin) / (vmax - vmin) > 0.55 else INK


def _heatmap_triangle(ax, lookup, members, show_rows):
    rows, cols = members[1:], members[:-1]
    matrix = np.full((len(rows), len(cols)), np.nan)
    for i, row in enumerate(rows):
        for j, col in enumerate(cols):
            if j <= i:
                matrix[i, j] = lookup[(col, row)]
    image = ax.imshow(np.ma.masked_invalid(matrix), cmap=PHI_CMAP, vmin=PHI_VMIN, vmax=PHI_VMAX,
                      aspect="equal")
    for i in range(len(rows)):
        for j in range(len(cols)):
            if not np.isnan(matrix[i, j]):
                ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=NOTE_PT,
                        color=_cell_text_color(matrix[i, j], PHI_VMIN, PHI_VMAX))
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([MEMBER_NAME[c] for c in cols], rotation=45, ha="right",
                       rotation_mode="anchor", fontsize=TICK_PT)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([MEMBER_NAME[r] for r in rows] if show_rows else [], fontsize=TICK_PT)
    ax.tick_params(length=0)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(cols), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rows), 1), minor=True)
    ax.grid(which="minor", color="white", lw=0.8)
    ax.tick_params(which="minor", length=0)
    return image


@_styled
def figure_s7(digests: dict, path) -> None:
    validity = digests["validity"]["pairwise"]

    def build(fig, size):
        cell = 0.27
        side = cell * (len(PHI_MEMBERS) - 1)
        left0, gap = 1.0, 0.30
        top = 0.50
        image = None
        for index, (stratum, name) in enumerate(PHI_STRATA):
            block = validity["by_stratum"][stratum]
            ax = _axes_in(fig, size, left0 + index * (side + gap), top, side, side)
            image = _heatmap_triangle(ax, phi_lookup(block["pairs"]), PHI_MEMBERS, index == 0)
            ax.set_title(f"{name}\n(n = {block['n_selections']:,} selections)", loc="left",
                         fontsize=LABEL_PT, fontweight="bold", x=-0.02 if index else -0.55)
        _letter(fig, size, 0.02, 0.18, "a")
        bar_top = top + side + 0.95
        cax = _axes_in(fig, size, left0, bar_top, 1.9, 0.09)
        bar = fig.colorbar(image, cax=cax, orientation="horizontal")
        bar.set_ticks([0.3, 0.5, 0.7, 0.9, 1.0])
        bar.outline.set_linewidth(0.5)
        cax.tick_params(labelsize=TICK_PT, length=2)
        bar.set_label("phi between the correct-or-wrong outcomes of two systems", fontsize=NOTE_PT)

        # b: phi with the archived online system, by study and condition -----------------------
        panel_top = bar_top + 0.62
        cells = list(validity["by_study_condition"].keys())
        height = 0.25 * len(cells)
        ax = _axes_in(fig, size, 2.0, panel_top + 0.12, 4.7, height)
        comparators = ("logistic", "xdawn_riemann", "eegnet", "pool", "swlda8",
                       "swlda8_static_rule")
        style = {
            "logistic": ("o", KEY, True), "xdawn_riemann": ("s", KEY, True),
            "eegnet": ("^", KEY, True), "pool": ("v", KEY, True),
            "swlda8": ("D", INK, True), "swlda8_static_rule": ("D", INK, False),
        }
        positions = np.arange(len(cells))[::-1].astype(float)
        # Each decoder keeps its own height inside a row (the same order in every row), so two
        # decoders with nearly the same phi never sit on top of each other.
        dodge = dict(zip(comparators, np.linspace(0.32, -0.32, len(comparators))))
        labels = []
        for y, cell_key in zip(positions, cells):
            block = validity["by_study_condition"][cell_key]
            lines = textwrap.wrap(cell_label(cell_key, two_lines=False), 30)
            n_part = f" (n = {block['n_selections']})"
            if len(lines[-1]) + len(n_part) > 34:
                lines.append(n_part.strip())
            else:
                lines[-1] += n_part
            labels.append("\n".join(lines))
            ax.axhline(y, color=GRID, lw=0.5, zorder=0)
            for comparator in comparators:
                marker, color, filled = style[comparator]
                value = block["pairs"][f"online_vs_{comparator}"]["phi"]
                base_ms = 3.8 * MARKER_AREA_SCALE[marker]
                ax.plot([value], [y + dodge[comparator]], ls="", marker=marker,
                        ms=base_ms if filled else base_ms - OPEN_EXTENT_SHRINK,
                        mfc=color if filled else "none", mec="white" if filled else color,
                        mew=FILLED_EDGE if filled else OPEN_EDGE, zorder=3)
        ax.set_yticks(positions)
        ax.set_yticklabels(labels, fontsize=TICK_PT)
        ax.set_xlim(0.3, 1.0)
        ax.set_ylim(-0.6, len(cells) - 0.4)
        ax.set_xlabel("phi with the archived online system")
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        _grid(ax, "x")
        handles = [
            Line2D([], [], ls="", marker=style[c][0],
                   ms=3.8 * MARKER_AREA_SCALE[style[c][0]]
                   - (0 if style[c][2] else OPEN_EXTENT_SHRINK),
                   mfc=style[c][1] if style[c][2] else "none", mec=style[c][1],
                   mew=FILLED_EDGE if style[c][2] else OPEN_EDGE, label=MEMBER_NAME[c])
            for c in comparators
        ]
        fig.legend(handles=handles, loc="upper left", ncol=3, frameon=False, fontsize=NOTE_PT,
                   bbox_to_anchor=(2.0 / size[0], 1 - (panel_top + 0.12 + height + 0.55) / size[1]),
                   columnspacing=1.6, handletextpad=0.4, labelspacing=0.4, borderaxespad=0)
        _letter(fig, size, 0.02, panel_top - 0.02, "b")
        note_y = panel_top + 0.12 + height + 0.55 + 0.46
        fig.text(2.0 / size[0], 1 - note_y / size[1],
                 textwrap.fill(
                     f"Rebuilt SWLDA is {DECODER_NAME['swlda8']}. Its posterior reading is the "
                     "argmax of the full-recording posterior; its static rule is the rule the "
                     "online system applied in the static collection. Within a row, each decoder "
                     "keeps its own height (same order in every row) so that close values do not "
                     "overlap.", 92),
                 fontsize=NOTE_PT, color=MUTED, ha="left", va="top", linespacing=1.25)
        return note_y + 0.42

    save(_fit(build), str(path))


# ------------------------------------------------------------------------------------ S8
SIGNAL_NAME = {
    "neural_top_p": "Neural top probability",
    "neural_entropy_bits": "Neural entropy",
    "neural_margin": "Neural margin",
    "neural_support": "Neural support for the emitted symbol",
    "disagreement": "Neural and fused choices disagree",
    "reversal_margin": "Reversal margin",
    "prior_top_p": "Prior top probability",
    "prior_entropy_bits": "Prior entropy",
    "fused_top_p": "Fused top probability",
    "prior_share": "Prior share (1 \u2212 neural contribution)",
}
# group, colour, filled
SIGNAL_GROUP = {
    "neural_top_p": ("neural", KEY, True), "neural_entropy_bits": ("neural", KEY, True),
    "neural_margin": ("neural", KEY, True), "neural_support": ("neural", KEY, True),
    "disagreement": ("both", INK, True), "reversal_margin": ("both", INK, True),
    "fused_top_p": ("both", INK, True),
    "prior_top_p": ("prior", ACCENT3, False), "prior_entropy_bits": ("prior", ACCENT3, False),
    "prior_share": ("share", ACCENT3, True),
}
SIGNAL_ROWS = ("neural_top_p", "neural_entropy_bits", "neural_margin", "neural_support",
               None, "disagreement", "reversal_margin", "fused_top_p",
               None, "prior_top_p", "prior_entropy_bits", "prior_share", None,
               "set_s", "set_s_prior")
OUTCOME_NAME = {
    "fused_error": "Fused error",
    "prior_capture": "Prior capture",
    "phantom_agreement": "Phantom agreement",
    "split_flash_contradiction": "Split-flash contradiction",
}
VARIANT_NAME = {
    "kl": "KL divergence (reference)",
    "js": "Jensen-Shannon",
    "hellinger": "Hellinger",
    "tv": "Total variation",
    "logodds": "Log-odds, target character",
    "logodds_emitted": "Log-odds, emitted character",
    "shapley": "Shapley, target character",
    "shapley_emitted": "Shapley, emitted character",
}
VARIANT_ORDER = tuple(VARIANT_NAME)
BASIS_NAME = {"raw": "Raw sources", "calibrated": "Held-out calibrated sources"}


def discrimination_rows(measure: dict, outcome: str) -> dict:
    """row key -> (estimate, low, high) AUROC, plus the outcome's counts."""
    block = measure["headline_block"]["discrimination"][outcome]
    rows = {name: (block["single_signal"][name]["auroc"]["estimate"],
                   block["single_signal"][name]["auroc"]["ci_low"],
                   block["single_signal"][name]["auroc"]["ci_high"])
            for name in SIGNAL_NAME}
    for key, source in (("set_s", "cv_auroc_simple_set"),
                        ("set_s_prior", "cv_auroc_simple_set_plus_prior_share")):
        value = block[source]
        rows[key] = (value["estimate"], value["ci_low"], value["ci_high"])
    return {"rows": rows, "n": block["n"], "n_positive": block["n_positive"]}


def robustness_matrix(measure: dict, basis: str) -> np.ndarray:
    """Spearman correlation with the reference measure: variants by beta."""
    variants = measure["headline_block"]["robustness"]["variants"]
    betas = sorted({v["beta"] for v in variants})
    matrix = np.full((len(VARIANT_ORDER), len(betas)), np.nan)
    for variant in variants:
        if variant["basis"] != basis:
            continue
        matrix[VARIANT_ORDER.index(variant["kind"]), betas.index(variant["beta"])] = (
            variant["spearman_vs_reference"])
    return matrix, betas


@_styled
def figure_s8(digests: dict, path) -> None:
    measure = digests["measure"]
    n_simple = len(measure["definitions"]["simple_set"])

    def build(fig, size):
        top = 0.62
        height = 2.55
        outcomes = ("fused_error", "prior_capture", "phantom_agreement",
                    "split_flash_contradiction")
        left0, width, gap = 2.2, 1.0, 0.12
        y_of = {}
        cursor = 0.0
        for key in SIGNAL_ROWS[::-1]:
            if key is None:
                cursor += 0.55
                continue
            y_of[key] = cursor
            cursor += 1.0
        for index, outcome in enumerate(outcomes):
            ax = _axes_in(fig, size, left0 + index * (width + gap), top, width, height)
            data = discrimination_rows(measure, outcome)
            ax.axvline(0.5, color=MUTED, lw=0.6, ls=(0, (3, 2)), zorder=1)
            for key, (est, low, high) in data["rows"].items():
                y = y_of[key]
                if key.startswith("set_"):
                    color, filled, marker = INK, key == "set_s_prior", "s"
                else:
                    group = SIGNAL_GROUP[key]
                    color, filled, marker = group[1], group[2], "o"
                ax.plot([low, high], [y, y], color=color, lw=0.9, solid_capstyle="butt",
                        zorder=3)
                ax.plot([est], [y], ls="", marker=marker, ms=3.8,
                        mfc=color if filled else "none", mec="white" if filled else color,
                        mew=0.5 if filled else 0.9, zorder=4)
            ax.set_xlim(0.35, 1.0)
            ax.set_xticks([0.4, 0.6, 0.8, 1.0])
            ax.set_ylim(-0.6, cursor - 0.5)
            ax.set_xlabel("AUROC")
            ax.set_title(f"{OUTCOME_NAME[outcome]}\n{data['n_positive']:,} of {data['n']:,}",
                         loc="left", fontsize=LABEL_PT, fontweight="bold", x=0.0)
            _grid(ax, "x")
            ax.spines["left"].set_visible(index == 0)
            ax.tick_params(axis="y", length=0 if index else 2.4)
            if index == 0:
                ax.set_yticks([y_of[k] for k in y_of])
                ax.set_yticklabels(
                    [SIGNAL_NAME[k] if k in SIGNAL_NAME else
                     (f"Signals except prior share ({n_simple}), cross-validated" if k == "set_s"
                      else f"Same plus prior share ({n_simple + 1}), cross-validated")
                     for k in y_of], fontsize=TICK_PT)
            else:
                ax.set_yticks([])
        _letter(fig, size, 0.02, top - 0.34, "a")
        handles = [
            Line2D([], [], ls="", marker="o", ms=3.8, mfc=KEY, mec="white", mew=0.5,
                   label="Neural-source signal"),
            Line2D([], [], ls="", marker="o", ms=3.8, mfc=INK, mec="white", mew=0.5,
                   label="Both sources"),
            Line2D([], [], ls="", marker="o", ms=3.8, mfc="none", mec=ACCENT3, mew=0.9,
                   label="Prior-source signal"),
            Line2D([], [], ls="", marker="o", ms=3.8, mfc=ACCENT3, mec="white", mew=0.5,
                   label="Prior share"),
            Line2D([], [], ls="", marker="s", ms=3.8, mfc="none", mec=INK, mew=0.9,
                   label="Cross-validated set"),
        ]
        key_y = top + height + 0.52
        fig.legend(handles=handles, loc="upper left", ncol=5, frameon=False, fontsize=NOTE_PT,
                   bbox_to_anchor=(1.3 / size[0], 1 - key_y / size[1]), columnspacing=1.2,
                   handletextpad=0.3, borderaxespad=0)

        basis = measure["basis"]
        fig.text(1.3 / size[0], 1 - (key_y + 0.26) / size[1],
                 f"Decoder: {DECODER_NAME[measure['headline_decoder']]}. "
                 f"{PRIOR_NAME[basis['prior_model']]}, held-out per-source calibration, fusion "
                 f"exponent {basis['beta']:g} in panel a.",
                 fontsize=NOTE_PT, color=MUTED, ha="left", va="top")
        # b: how far every other variant of the measure ranks selections like the reference ----
        panel_top = key_y + 0.62
        cell_w, cell_h = 0.4, 0.235
        betas = None
        image = None
        for index, basis in enumerate(("raw", "calibrated")):
            matrix, betas = robustness_matrix(measure, basis)
            left = 2.1 + index * (len(betas) * cell_w + 0.5)
            ax = _axes_in(fig, size, left, panel_top + 0.4, len(betas) * cell_w,
                          len(VARIANT_ORDER) * cell_h)
            image = ax.imshow(matrix, cmap=PHI_CMAP, vmin=0.0, vmax=1.0, aspect="auto")
            for i in range(matrix.shape[0]):
                for j in range(matrix.shape[1]):
                    if not np.isnan(matrix[i, j]):
                        ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center",
                                fontsize=NOTE_PT, color=_cell_text_color(matrix[i, j], 0.0, 1.0))
            ax.set_xticks(range(len(betas)))
            ax.set_xticklabels([f"{b:g}" for b in betas], fontsize=TICK_PT)
            ax.set_yticks(range(len(VARIANT_ORDER)))
            ax.set_yticklabels([VARIANT_NAME[v] for v in VARIANT_ORDER] if index == 0 else [],
                               fontsize=TICK_PT)
            ax.set_xlabel("Fusion exponent on neural evidence (beta)")
            ax.set_title(BASIS_NAME[basis], loc="left", fontsize=LABEL_PT, fontweight="bold",
                         x=0.0 if index else -0.0)
            ax.tick_params(length=0)
            for side in ax.spines.values():
                side.set_visible(False)
            ax.set_xticks(np.arange(-0.5, len(betas), 1), minor=True)
            ax.set_yticks(np.arange(-0.5, len(VARIANT_ORDER), 1), minor=True)
            ax.grid(which="minor", color="white", lw=0.8)
            ax.tick_params(which="minor", length=0)
            if basis == "calibrated":
                j = betas.index(1.0)
                ax.add_patch(plt.Rectangle((j - 0.5, -0.5), 1, 1, fill=False, ec=ACCENT3, lw=0.9,
                                           zorder=5))
        _letter(fig, size, 0.02, panel_top + 0.08, "b")
        bottom = panel_top + 0.4 + len(VARIANT_ORDER) * cell_h
        cax = _axes_in(fig, size, 2.1, bottom + 0.55, 1.9, 0.09)
        bar = fig.colorbar(image, cax=cax, orientation="horizontal")
        bar.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
        bar.outline.set_linewidth(0.5)
        cax.tick_params(labelsize=TICK_PT, length=2)
        bar.set_label("Spearman correlation with the reference measure", fontsize=NOTE_PT)
        return bottom + 0.55 + 0.45

    save(_fit(build), str(path))


# ------------------------------------------------------------------------------------ S9
S9_COLUMNS = (
    (REFERENCE_PRIOR, "true"), (REFERENCE_PRIOR, "permuted"),
    ("ngram5_kn", "true"), ("ngram5_kn", "permuted"),
)
# Rules whose language-model-driven errors are zero by their definition (no prior at all, or a
# prior that can hasten a commit but never overrides the neural argmax); S9 draws them faint.
ZERO_BY_CONSTRUCTION = ("P0", "P3v")
# Grey ramps for the parameter of a floor rule: darker is the stricter floor.
RAMP_4 = ("#8A9099", "#68707A", "#454C55", "#1A1A1A")
RAMP_5 = ("#858C95", "#6A727C", "#4F5660", "#343A43", "#1A1A1A")


def _s9_families(dynamic: dict) -> list:
    """(title, [(key, label)]) for each row of small multiples. Each entry of a family is a
    callable-free spec: ('rule', rule, tau_n, kappa, colour, linestyle, linewidth)."""
    design = dynamic["design"]
    tau_n_grid, kappa_grid = design["tau_n_grid"], design["kappa_grid"]
    return [
        ("Baseline rules", [
            ("P0", None, None, KEY, "-", 1.0),
            ("P1", None, None, ACCENT3, "-", 1.0),
            ("P1a", None, None, ACCENT3, ":", 1.0),
        ]),
        (f"Neural-support floor ({tau_n_grid[0]:g} to {tau_n_grid[-1]:g})",
         [("P2", tn, None, RAMP_4[i], "-", 0.8) for i, tn in enumerate(tau_n_grid)]
         + [("P2v", tn, None, RAMP_4[i], "--", 0.8) for i, tn in enumerate(tau_n_grid)]),
        ("Prior as accelerator", [
            ("P3", None, None, INK, "-", 0.9),
            ("P3v", None, None, INK, "--", 0.9),
        ]),
        (f"Neural-share floor ({kappa_grid[0]:g} to {kappa_grid[-1]:g})",
         [("P4", None, k, RAMP_5[i], "-", 0.8) for i, k in enumerate(kappa_grid)]
         + [("P4v", None, k, RAMP_5[i], "--", 0.8) for i, k in enumerate(kappa_grid)]),
    ]


def _s9_series(dynamic, prior, context, rule, tau_n, kappa):
    return curve(dynamic, prior, context, rule, tau_n=tau_n, kappa=kappa)


def _s9_limits(dynamic, families, metric):
    """y limits per column, over every curve drawn in that column (families share a column's
    scale so that a family can be read against the others)."""
    limits = []
    for prior, context in S9_COLUMNS:
        values = []
        for _, specs in families:
            for rule, tau_n, kappa, *_ in specs:
                for row in _s9_series(dynamic, prior, context, rule, tau_n, kappa):
                    values.append(100 * row["accuracy"] if metric == "accuracy"
                                  else row["lm_driven_errors_per_100"])
        low, high = min(values), max(values)
        span = high - low
        if metric == "accuracy":
            limits.append((low - 0.06 * span, high + 0.06 * span))
        else:
            limits.append((-0.05 * high, high * 1.06))
    return limits


@_styled
def figure_s9(digests: dict, path) -> None:
    dynamic = digests["dynamic"]
    families = _s9_families(dynamic)
    tau_first, tau_last = dynamic["design"]["tau_grid"][0], dynamic["design"]["tau_grid"][-1]

    def build(fig, size):
        left_label, left_tick = 0.04, 0.78
        width, gap = 1.25, 0.34
        height, row_pitch = 0.56, 0.80
        cursor = 0.55
        for block, (metric, ylabel, letter) in enumerate((
                ("accuracy", "Accuracy (%)", "a"),
                ("lm_errors", "Language-model-driven errors per 100 selections", "b"))):
            limits = _s9_limits(dynamic, families, metric)
            block_top = cursor
            for r, (title, specs) in enumerate(families):
                top = block_top + 0.22 + r * row_pitch
                for c, (prior, context) in enumerate(S9_COLUMNS):
                    ax = _axes_in(fig, size, left_tick + c * (width + gap), top, width, height)
                    # reference curves under the family's own
                    refs = [] if r == 0 else [("P0", None, None, KEY, "-", 0.7),
                                              ("P1", None, None, ACCENT3, "-", 0.7)]
                    for rule, tau_n, kappa, color, ls, lw in refs + list(specs):
                        rows = _s9_series(dynamic, prior, context, rule, tau_n, kappa)
                        y = [100 * row["accuracy"] if metric == "accuracy"
                             else row["lm_driven_errors_per_100"] for row in rows]
                        faint = metric == "lm_errors" and rule in ZERO_BY_CONSTRUCTION
                        if faint and any(value != 0 for value in y):
                            raise RuntimeError(
                                f"S9 draws {rule} as zero by construction, but the digest has "
                                f"nonzero language-model-driven errors for it ({prior}, {context})")
                        ax.plot([row["mean_seconds"] for row in rows], y, color=color, ls=ls,
                                lw=lw * (0.8 if faint else 1.0), alpha=0.5 if faint else 1.0,
                                zorder=2 if faint else 3, solid_capstyle="round")
                    ax.set_xlim(10, 30)
                    ax.set_ylim(*limits[c])
                    ax.set_xticks([10, 20, 30])
                    ax.tick_params(labelbottom=(r == len(families) - 1))
                    _grid(ax)
                    if c == 0:
                        ax.set_title(title, loc="left", fontsize=NOTE_PT, fontweight="bold",
                                     pad=2.0, x=-0.0)
                    if metric == "lm_errors" and c == 0 and r in (0, 2):
                        ax.text(0.98, 0.14, "zero by construction", transform=ax.transAxes,
                                ha="right", va="bottom", fontsize=NOTE_PT, style="italic",
                                color=KEY if r == 0 else INK)
                    if r == 0:
                        ax.annotate(
                            f"{PRIOR_NAME[prior]}\n{CONTEXT_NAME[context].lower()}",
                            (0.5, 1.0), xycoords="axes fraction", xytext=(0, 14),
                            textcoords="offset points", ha="center", va="bottom",
                            fontsize=NOTE_PT, fontweight="bold")
                    if r == len(families) - 1:
                        ax.set_xlabel("Mean time per selection (s)", fontsize=NOTE_PT)
            mid = block_top + 0.22 + (len(families) * row_pitch - 0.26) / 2
            fig.text(left_label / size[0], 1 - mid / size[1], ylabel, rotation=90,
                     fontsize=LABEL_PT, fontweight="bold", ha="left", va="center")
            _letter(fig, size, 0.0, block_top - 0.02, letter)
            cursor = block_top + 0.22 + len(families) * row_pitch + 0.2 + 0.40
        handles = [
            Line2D([], [], color=KEY, lw=1.0, label=RULE_NAME["P0"]),
            Line2D([], [], color=ACCENT3, lw=1.0, label=RULE_NAME["P1"]),
            Line2D([], [], color=ACCENT3, lw=1.0, ls=":", label=RULE_NAME["P1a"]),
            Line2D([], [], color=INK, lw=0.9, ls="-",
                   label="Floor or accelerator rules: fused fallback at the cap"),
            Line2D([], [], color=INK, lw=0.9, ls="--",
                   label="Same rules: neural fallback at the cap"),
            Line2D([], [], color=MUTED, lw=0.7, alpha=0.5,
                   label=textwrap.fill("Lighter line at zero in panel b: zero by construction "
                                       "(neural only, and the neural fallback at the cap)", 58)),
        ]
        fig.legend(handles=handles, loc="upper left", ncol=2, frameon=False, fontsize=NOTE_PT,
                   bbox_to_anchor=(left_tick / size[0], 1 - (cursor - 0.3) / size[1]),
                   columnspacing=2.2, handletextpad=0.5, labelspacing=0.35, borderaxespad=0)
        fig.text(left_tick / size[0], 1 - (cursor + 0.44) / size[1],
                 textwrap.fill(
                     f"All curves use {DECODER_NAME['swlda8']}. Each curve traces the stopping "
                     f"threshold \u03c4 from {tau_first:g} (shortest time) to {tau_last:g}. "
                     "Within a floor rule, a darker grey is a stricter floor. Baseline curves "
                     "are repeated in thin lines for orientation. Rows share a vertical scale "
                     "within a column, not across columns.", 118),
                 fontsize=NOTE_PT, color=MUTED, ha="left", va="top", linespacing=1.25)
        return cursor + 0.98

    save(_fit(build), str(path))


# ------------------------------------------------------------------------------------ S14
# The learned commit rules' colour: a teal that keeps 3:1 against white, at least 14 apart from
# the other three marks under protanopia, deuteranopia and tritanopia (validate_palette.js, all
# pairs against KEY, ACCENT3 and INK), and so is the one hue added to the study's grammar.
LEARNED = "#2A9D8F"

FIG6_RULES = ("P1", "P3v", "P4v", "P7v", "P8v")
# Marker, fill and colour of each rule in panel c. Language prior and Prior as accelerator keep
# the marks they carry in Figure 5; the rule that adds a floor or the prior share is the hollow
# version of its partner's mark, so each tested pair (Q3: diamonds, Q2: circles) reads as a pair.
FIG6_STYLE = {
    "P1": dict(color=ACCENT3, marker="s", filled=True),
    "P3v": dict(color=INK, marker="D", filled=True),
    "P4v": dict(color=INK, marker="D", filled=False),
    "P7v": dict(color=LEARNED, marker="o", filled=True),
    "P8v": dict(color=LEARNED, marker="o", filled=False),
}
FIG6_MARKER_SIZE = {"s": 3.4, "D": 3.2, "o": 3.8}
FIG6_HOLLOW_EXTRA = 2.0
FIG6_BARS = (("Neural", KEY), ("Prior", ACCENT3), ("Fused", INK))
FIG6_QUESTION_ORDER = ("Q2", "Q3")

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
PREDICTOR_NAME = {
    "fused_top_p": "Fused top probability",
    "fused_entropy_bits": "Fused entropy (bits)",
    "neural_top_p": "Neural top probability",
    "neural_entropy_bits": "Neural entropy (bits)",
    "neural_support": "Neural support",
    "disagreement": "Neural and fused choices disagree",
    "prior_support": "Prior support",
    "prior_top_p": "Prior top probability",
    "prior_entropy_bits": "Prior entropy (bits)",
    "n_sequences": "Sequences recorded",
}
FOREST_NCF_LABEL = "Prior share, models fixed"
FOREST_NCF_REFIT_LABEL = "Prior share, refitted (Q1)"
# A cell holding one selection must differ from a blank one and from the grid (#E5E7EB).
HEAT_CMAP = LinearSegmentedColormap.from_list("counts", ["#A9B1BC", "#6F7781", "#1A1A1A"])
# Prior as accelerator and Prior with neural-share floor sit 0.2 percentage points apart in
# accuracy, so their horizontal intervals fall on one line. Every mark and interval stays at its
# own value; the floor's horizontal interval is told apart by a lighter grey, a heavier stroke
# and longer end caps than the other rule's.
FIG6_XBAR_STYLE = {"P4v": dict(color=MUTED, lw=1.0, capsize=2.6)}


def signed(value: float, digits: int) -> str:
    """A number with a true minus sign, never a negative zero."""
    text = f"{abs(value):.{digits}f}"
    if float(text) == 0.0:
        return text
    return ("\u2212" if value < 0 else "") + text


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


def intervention_block(intervention: dict) -> dict:
    return intervention["by_decoder"][intervention["headline_decoder"]]


def forest_rows(intervention: dict) -> list:
    """(label, estimate, low, high, kind) for prior share with the fitted models refitted in the
    bootstrap replicates (the interval Q1's p belongs to), prior share with them held fixed, and
    each conventional predictor (models held fixed), every one as the oriented partial Spearman
    correlation with Delta."""
    block = intervention_block(intervention)
    fixed = block["q1"]["oriented_rho_interval"]
    refit = block["q1"]["refit_check"]["refit_percentile_interval"]
    rows = [(FOREST_NCF_REFIT_LABEL, refit["estimate"], refit["ci_low"], refit["ci_high"],
             "ncf_refit"),
            (FOREST_NCF_LABEL, fixed["estimate"], fixed["ci_low"], fixed["ci_high"], "ncf")]
    for name, entry in block["partial_conventional"].items():
        interval = entry["oriented_rho_interval"]
        rows.append((PREDICTOR_NAME[name], interval["estimate"], interval["ci_low"],
                     interval["ci_high"], "conventional"))
    return rows


def marginal_rows(intervention: dict) -> list:
    """The oriented marginal Spearman correlation with Delta (estimate, low, high), one entry per
    row of `forest_rows`: None for the refitted row (a marginal correlation has no fitted model),
    prior share beside the fixed-model row, then each conventional predictor."""
    block = intervention_block(intervention)
    marginal = block["spearman_with_delta"]
    out = [None]
    for name in ["prior_share"] + list(block["partial_conventional"]):
        interval = marginal[name]["oriented_rho_interval"]
        out.append((interval["estimate"], interval["ci_low"], interval["ci_high"]))
    return out


def headline_setting(headlines: dict) -> tuple:
    """(prior, scope) of the error-speed trade-off, read from the headline questions; Q2 and Q3
    are asked in the same setting."""
    tests = headlines["holm"]["tests"]
    settings = {(tests[q]["description"]["prior"], tests[q]["description"]["scope"])
                for q in FIG6_QUESTION_ORDER}
    if len(settings) != 1:
        raise ValueError(f"Q2 and Q3 are asked in different settings: {sorted(settings)}")
    return settings.pop()


def tradeoff_points(arms: dict, prior: str, scope: str) -> dict:
    """rule -> {'x': (estimate, low, high) seconds per selection under true context,
    'y': (estimate, low, high) accuracy in percent under `scope`}, nested held-out."""
    nested = arms["arms"][prior]["nested"]
    out = {}
    for rule in FIG6_RULES:
        seconds = nested["true"][rule]["mean_seconds"]
        accuracy = nested[scope][rule]["accuracy"]
        out[rule] = {
            "x": (seconds["estimate"], seconds["ci_low"], seconds["ci_high"]),
            "y": tuple(100 * accuracy[k] for k in ("estimate", "ci_low", "ci_high")),
        }
    return out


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


def _kn_expanded(prior: str) -> str:
    """The prior's plain name with KN spelled out, for its first use in a figure."""
    return PRIOR_NAME[prior].replace("KN", "Kneser-Ney (KN)")


def _f6_panel_a(fig, size, digests, top_in):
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
        for offset, (values, (_name, colour)) in zip((-0.27, 0.0, 0.27), zip(series, FIG6_BARS)):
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
                        for name, colour in FIG6_BARS],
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
    _letter(fig, size, 0.02, top_in - 0.02, "a")
    return max(bottom, detail_bottom)


def _join_names(names: list) -> str:
    """'a', 'a and b' or 'a, b and c', each name starting in lower case."""
    names = [n[0].lower() + n[1:] for n in names]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def _f6_forest(fig, size, left, top, width, height, labels, entries, colours_by_kind, title,
               xlabel, show_labels, sharey=None):
    """One column of the dot-and-interval block in panel b: a row per label, an entry of None
    leaves its row empty."""
    ax = _axes_in(fig, size, left, top, width, height, sharey=sharey)
    for index, entry in enumerate(entries):
        if entry is None:
            continue
        label, estimate, low, high, kind = entry
        colour = colours_by_kind[kind]
        marker = "s" if kind.startswith("ncf") else "o"
        hollow = kind == "ncf"
        primary = kind == "ncf_refit"
        ax.errorbar([estimate], [index], xerr=[[estimate - low], [high - estimate]], fmt=marker,
                    ms=3.6 if primary else 3.2, mfc="white" if hollow else colour, mec=colour,
                    mew=0.7 if hollow else 0.4, ecolor=colour,
                    elinewidth=0.9 if primary else 0.6, capsize=1.4, capthick=0.7 if primary else 0.6,
                    zorder=4)
    ax.axvline(0, color=MUTED, lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax.axhline(1.5, color=GRID, lw=0.5, zorder=1)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.set_yticks(range(len(labels)))
    if show_labels:
        ax.set_yticklabels(labels, fontsize=NOTE_PT - 0.3)
    else:
        ax.tick_params(labelleft=False)
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left", fontsize=LABEL_PT, fontweight="bold")
    _grid(ax, "x")
    return ax


def _f6_panel_b(fig, size, digests, top_in):
    intervention = digests["intervention"]
    block = intervention_block(intervention)
    support = block["figure_support"]
    counts_block = block["counts"]
    eligibility = intervention["eligibility"]
    delta = block["delta"]
    axes_top, height = top_in + 0.36, 1.52
    label_drop = 0.24   # inches from an axes' bottom edge to the top of its x label
    # b1: Delta against prior share, counts per cell
    ax = _axes_in(fig, size, 0.58, axes_top, 1.62, height)
    hist = support["histogram2d"]
    counts = np.array(hist["counts"], dtype=float)
    shares, deltas = np.meshgrid(hist["prior_share_edges"], hist["delta_edges"])
    mesh = ax.pcolormesh(shares, deltas, np.ma.masked_equal(counts.T, 0), cmap=HEAT_CMAP,
                         norm=LogNorm(vmin=1, vmax=counts.max()), linewidth=0, zorder=2)
    ax.axhline(0, color=MUTED, lw=0.6, ls=(0, (3, 2)), zorder=3)
    ax.set_xlim(0, 1)
    ax.set_ylim(-1, 1)
    ax.set_xlabel("Prior share (1 \u2212 NCF)")
    # Delta = R_P - R_N, neutral about which source dominates; the subscripts are mathtext set at
    # 7.2 pt so that they are drawn at 5 pt
    ax.set_ylabel("\u0394 = $\\mathbf{R_P}$ \u2212 $\\mathbf{R_N}$", fontsize=7.2)
    ax.set_title("All selections", loc="left", fontsize=LABEL_PT, fontweight="bold")
    cax = ax.inset_axes([0.38, 0.90, 0.56, 0.04])
    bar = fig.colorbar(mesh, cax=cax, orientation="horizontal")
    bar.set_ticks([1, 10, 100, int(10 ** math.floor(math.log10(counts.max())))])
    bar.ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    bar.ax.minorticks_off()
    bar.ax.tick_params(labelsize=NOTE_PT - 0.6, length=1.5, width=0.4, pad=1.0)
    bar.outline.set_linewidth(0.4)
    bar.ax.set_title("Selections per cell", fontsize=NOTE_PT - 0.3, pad=1.5, fontweight="normal")
    # b2: mean Delta in quintiles of prior share
    quint = _axes_in(fig, size, 2.38, axes_top, 0.95, height, sharey=ax)
    rows = support["by_prior_share_quintile"]
    for row in rows:
        low, high = row["prior_share_low"], row["prior_share_high"]
        mid = math.sqrt(low * high)
        quint.errorbar([mid], [row["mean_delta"]], xerr=[[mid - low], [high - mid]], fmt="s",
                       ms=3.2, mfc=ACCENT3, mec="white", mew=0.4, ecolor=ACCENT3, elinewidth=0.7,
                       capsize=1.4, capthick=0.7, zorder=4)
    quint.axhline(0, color=MUTED, lw=0.6, ls=(0, (3, 2)), zorder=1)
    quint.set_xscale("log")
    lows = [r["prior_share_low"] for r in rows]
    floor_exp = int(math.floor(math.log10(min(lows))))
    quint.set_xlim(10.0 ** floor_exp, 1)
    quint.set_xticks([10.0 ** e for e in range(floor_exp, 1, 2)])
    quint.minorticks_off()
    # the exponent of a mathtext tick label is drawn at 0.7 of the label's size: 7.2 pt keeps it
    # at 5.0 pt, the journal's floor
    quint.tick_params(axis="x", labelsize=7.2)
    quint.tick_params(labelleft=False)
    quint.set_xlabel("Prior share by quintile\n(log scale)")
    quint.set_title("Mean \u0394 in quintiles", loc="left", fontsize=LABEL_PT, fontweight="bold")
    _grid(quint)
    # b3 and b4: marginal and partial Spearman correlations of each predictor with Delta
    table = forest_rows(intervention)
    margin = marginal_rows(intervention)
    colours = {"ncf": ACCENT3, "ncf_refit": ACCENT3, "conventional": INK}
    marginal_table = [None if m is None else (t[0], m[0], m[1], m[2], t[4])
                      for t, m in zip(table, margin)]
    labels = [t[0] for t in table]
    marginal_axes = _f6_forest(fig, size, 4.84, axes_top, 0.80, height, labels, marginal_table,
                               colours, "Marginal", "Oriented marginal\nSpearman \u03c1", True)
    reach = [m[i] for m in margin if m is not None for i in (1, 2)]
    lo, hi = 0.1 * math.floor(min(reach) / 0.1), 0.1 * math.ceil(max(reach) / 0.1)
    marginal_axes.set_xlim(lo, hi)
    marginal_axes.set_xticks([0, hi / 2])
    marginal_axes.set_xticklabels(["0", f"{hi / 2:g}"])
    marginal_axes.text(0.5, 0, "same as below", transform=marginal_axes.get_yaxis_transform(),
                       ha="center", va="center", fontsize=NOTE_PT - 0.5, style="italic",
                       color=MUTED)
    partial_axes = _f6_forest(fig, size, 5.78, axes_top, 1.07, height, labels, table, colours,
                              "Partial", "Oriented partial\nSpearman \u03c1", False,
                              sharey=marginal_axes)
    reach = max(max(abs(r[2]), abs(r[3])) for r in table)
    limit = 0.05 * math.ceil(reach / 0.05)
    partial_axes.set_xlim(-limit, limit)
    partial_axes.set_xticks([-limit, 0, limit])
    partial_axes.set_xticklabels([signed(-limit, 2), "0", f"{limit:.2f}"])
    # every x label of the row hangs the same distance below its axes
    for axes in (ax, quint, marginal_axes, partial_axes):
        axes.xaxis.set_label_coords(0.5, -label_drop / height, transform=axes.transAxes)
    # notes
    notes_top = axes_top + height + label_drop + 0.30
    sizes = sorted({r["n_selections"] for r in rows})
    rates = block["rates"]
    bottom = _note(
        fig, size, 0.02, notes_top,
        "\u0394 is how often replacing the context (P) changes the emitted character minus how "
        "often replacing the EEG (N) does. It is negative for "
        f"{delta['n_negative_eeg_dominant']:,} ({100 * delta['share_negative']:.0f}%), positive "
        f"for {delta['n_positive_prior_dominant']} and zero for {delta['n_zero']} of "
        f"{eligibility['n_eligible']:,}, because replacing the EEG changes the character far "
        f"more often ({100 * rates['r_neural']['mean_selection_weighted']:.0f}% of draws) than "
        f"replacing the context ({100 * rates['r_prior']['mean_selection_weighted']:.0f}%); its "
        "sign does not show which source carries the character. The "
        f"{eligibility['n_eligible']:,} selections, from "
        f"{eligibility['n_participants_eligible']} participants, are the "
        f"{eligibility['n_selections']:,} recorded less {eligibility['n_dynamic_excluded']:,} "
        f"from dynamic stopping and {eligibility['n_nonpermutable_excluded']} static ones "
        "without a permutable context. Blank cells hold no selection; each quintile holds "
        f"{sizes[0]:,} to {sizes[-1]:,}.", "delta-note", 78)
    q1 = digests["headlines"]["holm"]["tests"]["Q1"]
    refit = block["q1"]["refit_check"]
    folds = block["q1"]["oriented_rho_interval"]["bootstrap_replicates"]
    n_covariates = len(block["q1"]["covariates"])
    q1_bottom = _note(
        fig, size, 3.45, notes_top,
        "Q1 asks whether prior share relates to \u0394 beyond the conventional summaries. No "
        f"association detected: partial \u03c1 = {q1['estimate']:.2f} (95% CI "
        f"{signed(q1['ci_low'], 2)} to {q1['ci_high']:.2f}), p = {q1['raw_two_sided_p']:.2f} "
        f"after the refit, Holm-adjusted p = {q1['holm_adjusted_p']:.1f}.", "q1-note", 84,
        color=INK)
    summaries = set(digests["identifiability"]["counterexample"]["A"]["conventional_summaries"])
    predictors = set(intervention["conventional_set"])
    added = sorted(predictors - summaries, key=intervention["conventional_set"].index)
    dropped = [k for k in digests["identifiability"]["counterexample"]["A"][
        "conventional_summaries"] if k not in predictors]
    q1_bottom = _note(
        fig, size, 3.45, q1_bottom + 0.03,
        "Signs are set so that positive means the association with \u0394 points in the "
        "direction expected from each predictor's definition. Each conventional row is adjusted "
        f"for the other {n_covariates - 1} conventional predictors and prior share; both "
        f"prior-share rows are adjusted for all {n_covariates} conventional predictors. Fitted "
        f"models held fixed ({folds:,} replicates), except the refitted row "
        f"({refit['n_replicates']}). A marginal correlation has no fitted model, so the refitted "
        "row repeats the row below it. The two columns use different x scales. The "
        f"{len(predictors)} predictors are not panel a's {len(summaries)} summaries: they add "
        f"{_join_names([PREDICTOR_NAME[k] for k in added])} and drop "
        f"{_join_names([CONVENTIONAL_NAME[k] for k in dropped])}.", "forest-note", 84)
    _letter(fig, size, 0.02, top_in - 0.02, "b")
    return max(bottom, q1_bottom)


def _f6_label_layout(points, ylim, axes_height_in, lift_in=0.05):
    """Vertical positions (data units) for the labels stacked in the right-hand column, in the
    order of the points they name from the top, evenly spaced and centred a little above the
    points' mean height, so every leader line is a diagonal and none runs along an interval."""
    per_line = NOTE_PT * 1.25 / 72 / axes_height_in * (ylim[1] - ylim[0])
    gap = 1.6 * per_line
    ordered = sorted(points, key=lambda p: -p[1])
    total = sum(p[2] for p in ordered) * per_line + gap * (len(ordered) - 1)
    centre = sum(p[1] for p in ordered) / len(ordered) + lift_in / axes_height_in * (ylim[1] - ylim[0])
    cursor = min(centre + total / 2, ylim[1] - per_line)
    placed = {}
    for rule, _y, lines in ordered:
        placed[rule] = cursor - lines * per_line / 2
        cursor -= lines * per_line + gap
    return placed


def _glyph(fig, size, x_in, y_in, rule, gid):
    """The mark a rule carries in panel c, drawn beside its name in the key."""
    style = FIG6_STYLE[rule]
    artist = Line2D([x_in / size[0]], [1 - y_in / size[1]], transform=fig.transFigure,
                    marker=style["marker"], ls="", ms=FIG6_MARKER_SIZE[style["marker"]],
                    mfc=style["color"] if style["filled"] else "white", mec=style["color"],
                    mew=0.5 if style["filled"] else 0.8)
    artist.set_gid(gid)
    fig.add_artist(artist)
    return artist


def _f6_panel_c(fig, size, digests, top_in):
    headlines, arms = digests["headlines"], digests["arms"]
    prior, scope = headline_setting(headlines)
    points = tradeoff_points(arms, prior, scope)
    axes_top, height, left, width = top_in + 0.34, 1.90, 0.62, 3.55
    ax = _axes_in(fig, size, left, axes_top, width, height)
    xs = [v for p in points.values() for v in p["x"]]
    ys = [v for p in points.values() for v in p["y"]]
    label_x = max(p["x"][2] for p in points.values()) + 0.9
    x_low = math.floor(min(xs)) - 1
    ylim = (5 * math.floor((min(ys) - 2) / 5), 5 * math.ceil((max(ys) + 6) / 5))
    # draw the data first, so the mark each label points at is exactly where it is plotted
    for rule in FIG6_RULES:
        style, point = FIG6_STYLE[rule], points[rule]
        size_pt = FIG6_MARKER_SIZE[style["marker"]] + (0 if style["filled"] else FIG6_HOLLOW_EXTRA)
        x, x_lo, x_hi = point["x"]
        y, y_lo, y_hi = point["y"]
        container = ax.errorbar([x], [y], xerr=[[x - x_lo], [x_hi - x]],
                                yerr=[[y - y_lo], [y_hi - y]],
                                fmt=style["marker"], ms=size_pt,
                                mfc=style["color"] if style["filled"] else "white",
                                mec=style["color"], mew=0.5 if style["filled"] else 0.8,
                                ecolor=style["color"], elinewidth=0.6, capsize=1.3,
                                capthick=0.6, zorder=5 if style["filled"] else 4)
        xbar = FIG6_XBAR_STYLE.get(rule)
        if xbar:
            # the horizontal interval only: its bar and its two upright end caps
            for bar in container.lines[2]:
                seg = np.asarray(bar.get_segments()[0])
                if abs(seg[0][1] - seg[1][1]) < 1e-12:
                    bar.set_color(xbar["color"])
                    bar.set_linewidth(xbar["lw"])
            for cap in container.lines[1]:
                if cap.get_marker() == "|":
                    cap.set_color(xbar["color"])
                    cap.set_markeredgecolor(xbar["color"])
                    cap.set_markersize(2 * xbar["capsize"])
    right_rules = [r for r in FIG6_RULES if r != "P3v"]
    wrap = {"P1": 22, "P3v": 24, "P4v": 24, "P7v": 24, "P8v": 24}
    labels = {r: textwrap.fill(RULE_NAME[r], width=wrap[r], break_on_hyphens=False)
              for r in FIG6_RULES}
    lines = {r: labels[r].count("\n") + 1 for r in FIG6_RULES}
    placed = _f6_label_layout([(r, points[r]["y"][0], lines[r]) for r in right_rules], ylim,
                              height)
    arrow = dict(arrowstyle="-", lw=0.45, color=CONTEXT, shrinkA=0, shrinkB=2.5)
    for rule in right_rules:
        artist = ax.annotate(labels[rule], (points[rule]["x"][0], points[rule]["y"][0]),
                             xytext=(label_x, placed[rule]), textcoords="data", fontsize=NOTE_PT,
                             color=INK, ha="left", va="center", arrowprops=arrow, annotation_clip=False,
                             linespacing=1.2, zorder=1.5)
        artist.set_gid(f"rule-label:{rule}")
    # Prior as accelerator sits level with the rule beside it, so its label goes above, to the left
    artist = ax.annotate(labels["P3v"], (points["P3v"]["x"][0], points["P3v"]["y"][0]),
                         xytext=(x_low + 0.3, ylim[1] - 1.2), textcoords="data",
                         fontsize=NOTE_PT, color=INK, ha="left", va="top", arrowprops=arrow,
                         linespacing=1.2, zorder=1.5)
    artist.set_gid("rule-label:P3v")
    ax.set_xlim(x_low, label_x + 5.6)
    ax.set_ylim(*ylim)
    ax.set_xticks(range(5 * math.ceil(x_low / 5), math.ceil(label_x) + 1, 5))
    ax.set_xlabel("Seconds per selection under correct context (s)")
    ax.set_ylabel("Accuracy under misleading context (%)")
    ax.set_title("Nested held-out points, 5-gram prior", loc="left", fontsize=LABEL_PT,
                 fontweight="bold")
    _grid(ax)
    folds = arms["design"]["nested_folds"]
    arm = arms["arms"][prior]
    bottom = _note(
        fig, size, 0.02, axes_top + height + 0.40,
        f"Held-out participants ({folds} folds): {arm['n_selections']:,} static selections from "
        f"{len(arm['participants'])} participants. Each rule's threshold is chosen on the other "
        "participants under correct context and then scored under misleading context "
        f"({_kn_expanded(prior)}, permuted context). Bars: 95% CI.", "settings-note", 92)
    # the two paired tests, each with the mark of the rule next to the rule's name
    left_text, name_x = 4.55, 4.76
    tests = headlines["holm"]["tests"]
    # the right-hand title sits on the same baseline as the axes title to its left
    title = fig.text(left_text / size[0],
                     1 - (axes_top - plt.rcParams["axes.titlepad"] / 72) / size[1],
                     "Differences in accuracy under misleading context", fontsize=LABEL_PT,
                     fontweight="bold", color=INK, ha="left", va="baseline")
    title.set_gid("q-title")
    cursor = axes_top + 0.14
    line = NOTE_PT * 1.25 / 72
    for question in FIG6_QUESTION_ORDER:
        test = tests[question]
        plus, base = test["description"]["contrast"].split("-")
        cursor = _note(fig, size, left_text, cursor,
                       f"{question}: no difference detected", f"{question.lower()}-note", 60,
                       color=INK, weight="bold") + 0.02
        for role, rule in (("plus", plus), ("base", base)):
            if role == "base":
                cursor = _note(fig, size, name_x, cursor, "minus", f"{question.lower()}-minus", 20,
                               color=MUTED) + 0.0
            text = textwrap.fill(RULE_NAME[rule], width=40, break_on_hyphens=False)
            _glyph(fig, size, left_text + 0.10, cursor + 0.5 * line - 0.02, rule,
                   f"{question.lower()}-glyph-{role}")
            cursor = _note(fig, size, name_x, cursor, text, f"{question.lower()}-{role}", 60,
                           color=INK) + 0.0
        cursor = _note(
            fig, size, left_text, cursor + 0.02,
            f"{signed(100 * test['estimate'], 1)} percentage points (95% CI "
            f"{signed(100 * test['ci_low'], 1)} to {signed(100 * test['ci_high'], 1)}); "
            f"p = {test['raw_two_sided_p']:.2f}, Holm-adjusted p = {test['holm_adjusted_p']:.1f}.",
            f"{question.lower()}-result", 56, color=INK) + 0.08
    reps = {q: tests[q]["interval_replicates"] for q in FIG6_QUESTION_ORDER}
    fixed = [q for q in FIG6_QUESTION_ORDER if reps[q] == max(reps.values())]
    refit = [q for q in FIG6_QUESTION_ORDER if reps[q] != max(reps.values())]
    if refit:
        cursor = _note(fig, size, left_text, cursor,
                       f"{', '.join(refit)}: the commit models are refitted in each of "
                       f"{reps[refit[0]]:,} replicates. {', '.join(fixed)}: "
                       f"{reps[fixed[0]]:,} replicates.", "q-interval-note", 56)
    # what the marks show: the two learned rules coincide; the pair of level marks differ in grey
    learned = {r: tradeoff_points(arms, prior, scope)[r] for r in ("P7v", "P8v")}
    (x7, _, _), (x8, _, _) = learned["P7v"]["x"], learned["P8v"]["x"]
    (y7, _, _), (y8, _, _) = learned["P7v"]["y"], learned["P8v"]["y"]
    verb = "coincide" if abs(x7 - x8) < 0.1 and abs(y7 - y8) < 0.5 else "differ"
    cursor = _note(
        fig, size, left_text, cursor + 0.06,
        f"The two learned rules {verb}: {x7:.2f} and {x8:.2f} s, {y7:.2f}% and {y8:.2f}% accuracy.",
        "coincide-note", 56, color=INK)
    _note(
        fig, size, left_text, cursor + 0.03,
        "Prior as accelerator and the neural-share floor are nearly level, so their "
        "horizontal intervals share a line; the floor's is the lighter, heavier bar.",
        "level-note", 56)
    _letter(fig, size, 0.02, top_in - 0.02, "c")
    return bottom


@_styled
def figure_s14(digests: dict, path) -> None:
    """Figure S14, source attribution beyond decoding confidence (three panels, observed results)."""

    def build(fig, size):
        after_a = _f6_panel_a(fig, size, digests, 0.30)
        after_b = _f6_panel_b(fig, size, digests, after_a + 0.10)
        return _f6_panel_c(fig, size, digests, after_b + 0.10)

    save(_fit(build), str(path))


# ------------------------------------------------------------------------------------ Figure 6
# The source ledger: its three lines, read without targets and by ablation, and what they are for.
SHARED = "#7A5BA6"
F6_LINE = {"unique_neural": ("Unique neural", KEY), "shared": ("Shared", SHARED), "unique_model": ("Unique model", ACCENT3)}
F6_EXAMPLE = (("all_flashes", "recorded_context", "All flashes,\nQwen2.5-32B"), ("one_sequence_5gram", "recorded_context", "First sequence,\n5-gram"),
              ("all_flashes_5gram", "another_trials_context", "All flashes, 5-gram,\nwrong context"))
OTHER_TEXT = ("names", "random", "digits")
F6_TYPED = (("misfit", "Names, random strings, digits", tuple(f"{k}|{m}" for k in OTHER_TEXT for m in ("ngram", "unseen_models")), dict(color=ACCENT3, marker="^", s=5)),
            ("ngram", "Everyday messages, n-grams", ("other_people",), dict(color=MUTED, marker="o", s=5)),
            ("unseen", "Everyday messages, unseen models", ("unseen_models",), dict(color=KEY, marker="D", s=4)),
            ("further", "Everyday messages, further cohorts", ("second_cohort", "third_cohort"), dict(color=INK, marker="s", s=6)))
F6_READING = (("audit", "Forecast, no targets"), ("audit_speller_eeg", "The same, EEG calibrated\nas in the speller"), ("disagreement", "Curve, disagreement"), ("six_measures", "Regression, six measures"),
              ("six_measures|misfit_seen", "The same, misfitting\ntext in the fit"), ("same_text_elsewhere", "Counted in other people"))
F6_SETTING = (("Recorded selections", "v", (("archive", "other_people"), ("archive", "wrong_context"))), ("Everyday messages, n-grams", "o", (("typed", "other_people"),)),
              ("Everyday messages, unseen models", "D", (("typed", "unseen_models"),)), ("Names, random strings, digits", "^", tuple(("typed", f"{k}|ngram") for k in OTHER_TEXT)),
              ("Further cohorts", "s", (("typed", "second_cohort"), ("typed", "third_cohort"))))
F6_ERROR = (("read_directly", "Pooled NCF"), ("disagreement", "Disagreement"), ("neural_confidence", "Neural confidence"), ("posterior_entropy", "Posterior entropy"),
            ("three_named_measures", "Last three together"))
F6_RULE = (("ncf_share_fitted", "Curve, pooled NCF"), ("audit", "Forecast loss"), ("fixed_weight", "One tuned weight"), ("usual_fusion", "Full-weight fusion"), ("disagreement_fitted", "Curve, disagreement"),
           ("confidence_fitted", "Curve, neural confidence"), ("posterior_entropy_fitted", "Curve, posterior entropy"), ("three_measures_fitted", "Curve, last three"),
           ("six_measures", "Regression, six measures"), ("six_measures|misfit_seen", "The same, misfitting text"))
F6_PLACE = (("First cohort", "o", ("first_cohort",), INK), ("Further cohorts", "s", ("second_cohort", "third_cohort"), INK), ("Unseen models", "D", ("unseen_models",), INK),
            ("Names, random strings, digits", "^", tuple(f"{k}|own_letters" for k in OTHER_TEXT), INK))
F6_SPELLER = (("main", "5-gram", dict(color=INK, marker="o")), ("gpt2", "GPT-2", dict(color=LEARNED, marker="^")), ("Qwen/Qwen2.5-14B", "Qwen2.5-14B", dict(color=MUTED, marker="v")),
              ("Qwen/Qwen2.5-32B", "Qwen2.5-32B", dict(color=KEY, marker="s")))
F6_PORTION = "Each new portion of EEG"  # the test whose limit holds when a letter may end early; known for the speller that stops letters early
F6_PASS = (("shared_bits_test", "Shared bits, no learned cut-off"), ("unique_model", "Unique model bits"), ("ncf", "Pooled NCF"), ("neural_confidence", "Neural confidence"),
           ("fused_confidence", "Fused confidence"), ("posterior_entropy", "Posterior entropy"), ("disagreement", "Disagreement"))
F6_ATTENDED = ("0", "25", "50", "75", "100")
F6_FIRST = (("everyday", "Everyday messages"), ("names", "First names"), ("random", "Random strings"), ("digits", "Digit strings"),
            ("written", "By a person with ALS"))
F6_FURTHER = (("second|2|everyday", "Second, 2 repetitions"), ("second|3|everyday", "Second, 3 repetitions"),
              ("second|5|everyday", "Second, 5 repetitions"), ("second|10|everyday", "Second, 10 repetitions"),
              ("third|everyday", "Third cohort"))
F6_WAY = (("eeg_alone", "EEG alone", dict(color=KEY, marker="o")), ("usual_fusion", "Full-weight fusion, letter by letter", dict(color=MUTED, marker="s", mfc="white")),
          ("whole_text", "Whole message decoded at a low weight", dict(color=INK, marker="D")))
WAYS = (("A_to_B", True, -0.14), ("B_to_A", False, 0.14))  # filled: read in split B or the second cohort; open: split A or the third


def _rows_axis(ax, names, first_colour=ACCENT3):
    """Horizontal rows from top to bottom, the first name in the language model's colour."""
    ax.set_yticks(range(len(names)), names)
    ax.set_ylim(len(names) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    if first_colour:
        ax.get_yticklabels()[0].set_color(first_colour)
        ax.get_yticklabels()[0].set_fontweight("bold")


def _f6_ledger(fig, size, ledger, top, height):
    """Bits per letter of three example spellers: supplied by one source, by either, or lost to their contradiction."""
    ax = _axes_in(fig, size, 0.98, top, 1.20, height)
    for row, (speller, context, _) in enumerate(F6_EXAMPLE):
        e, start = ledger["examples"][speller][context], 0.0
        for line, (_, colour) in F6_LINE.items():
            value = e[line]["estimate"]
            ax.add_patch(plt.Rectangle((0 if value < 0 else start, row - 0.27), value, 0.54, color=colour, lw=0, zorder=2, gid=f"f6-ledger-{row}-{line}"))
            start += max(value, 0)
        ax.plot([e["total"]["estimate"]] * 2, [row - 0.38, row + 0.38], color=INK, lw=1.0, zorder=4)[0].set_gid(f"f6-ledger-{row}-total")
        ax.text(5.95, row, f"NCF {100 - 100 * e['unique_model_fraction']['estimate']:.0f}%", fontsize=NOTE_PT, ha="left", va="center", color=INK).set_gid(f"f6-ledger-{row}-ncf")
    _rows_axis(ax, [name for _, _, name in F6_EXAMPLE], None)
    ax.axvline(0, color=INK, lw=0.7, zorder=3)
    ax.set_xlim(-1.8, 5.8)
    ax.set_xticks([0, 2, 4])
    ax.set_xlabel("Bits per letter")
    ax.grid(axis="x", color=GRID, lw=0.5, zorder=0)
    handles = [Patch(facecolor=c, edgecolor="none", label=n) for n, c in F6_LINE.values()] + [Line2D([0], [0], color=INK, lw=1.0, marker="|", ls="", ms=6, mew=1.0, label="Total")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.10 / size[0], 1 - (top + height + 0.33) / size[1]), ncol=4, frameon=False, fontsize=5.8, columnspacing=0.8, handlelength=0.8,
               handletextpad=0.35, borderpad=0)


def _f6_agree(fig, size, ledger, top, height):
    ax = _axes_in(fig, size, 2.98, top, 1.12, height)
    ax.plot([-0.1, 4.6], [-0.1, 4.6], color=INK, lw=0.6, zorder=1)
    for split in "AB":
        for line in ("unique_neural", "unique_model"):
            points = ledger["agreement"][split][line]["points"]
            ax.scatter(points["without_target"], points["with_target"], s=3, color=F6_LINE[line][1], alpha=0.45, lw=0, zorder=2, rasterized=True).set_gid(f"f6-agree-{split}-{line}")
    ax.set_xlim(-0.1, 4.6)
    ax.set_ylim(-0.1, 4.6)
    ax.set_xticks(range(5))
    ax.set_yticks(range(5))
    ax.set_xlabel("Without targets, bits")
    ax.set_ylabel("By ablation, bits")
    _grid(ax)
    neural, model = (max(ledger["agreement"][h][line]["largest"] for h in "AB") for line in ("unique_neural", "unique_model"))
    ax.text(0.04, 0.97, f"largest difference\n{neural:.2f} and {model:.2f} bits", transform=ax.transAxes, fontsize=5.8, va="top", color=INK).set_gid("f6-agree-largest")


def _f6_forecast(fig, size, typed, top, height):
    """Letters of typed text that the language model corrected and overturned: forecast without targets against the count, one point per speller and split."""
    for left, kind, title in ((4.60, "rescue", "Corrected letters"), (5.79, "capture", "Overturned letters")):
        ax = _axes_in(fig, size, left, top + 0.13, 1.07, height - 0.13)
        ax.plot([0, 26], [0, 26], color=INK, lw=0.6, zorder=1)
        for key, _, settings, style in F6_TYPED:
            counted, forecast = (100 * np.concatenate([typed["points"][s][kind][k] for s in settings]) for k in ("counted", "forecast"))
            ax.scatter(counted, forecast, alpha=0.6, lw=0, zorder=3 if key == "further" else 2, rasterized=True, **style).set_gid(f"f6-forecast-{kind}-{key}")
        ax.set_xlim(0, 26)
        ax.set_ylim(0, 26)
        ax.set_xticks([0, 10, 20])
        ax.set_yticks([0, 10, 20])
        ax.set_title(title, fontsize=NOTE_PT, pad=3, color=INK)
        if kind == "rescue":
            ax.set_ylabel("Forecast, %")
        else:
            ax.tick_params(labelleft=False)
        _grid(ax)
    ax.set_xlabel("Counted with targets, %")
    ax.xaxis.set_label_coords((5.73 - 5.79) / 1.07, -0.16 / (height - 0.13))      # centred under both squares
    handles = [Line2D([0], [0], ls="", marker=style["marker"], ms=3.0, mew=0, color=style["color"], label=name) for _, name, _, style in F6_TYPED]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(6.93 / size[0], 1 - (top + height + 0.33) / size[1]), ncol=2, frameon=False, fontsize=5.8, columnspacing=0.6, handletextpad=0.1,
               labelspacing=0.2, borderpad=0)


def _f6_readings(fig, size, digests, top, height):
    """Mean error of the forecast and of its rivals in the nine settings of Table 2(b); the bar ends at the largest."""
    for left, kind, title in ((1.14, "rescue", "Corrected"), (1.76, "capture", "Overturned")):
        ax = _axes_in(fig, size, left, top + 0.20, 0.54, height - 0.20)
        for row, (reading, _) in enumerate(F6_READING):
            found, colour = [], ACCENT3 if reading.startswith("audit") else INK  # both forecasts need no targets
            for _, marker, settings in F6_SETTING:
                for source, s in settings:
                    of = (digests["kept"]["full_weight"][s] if source == "archive" else digests["typed"]["full_weight"][s]["averages"])[kind]["readings"]
                    if reading in of:
                        found.append(100 * of[reading]["mean_error"])
                        ax.plot([found[-1]], [row], ls="", marker=marker, ms=2.9, color=colour, mfc="white", mew=0.6, zorder=3)[0].set_gid(f"f6-reading-{kind}-{reading}-{source}-{s}")
            ax.plot([0, max(found)], [row, row], color=GRID, lw=1.0, zorder=1, solid_capstyle="butt")[0].set_gid(f"f6-reading-{kind}-{reading}-largest")
        _rows_axis(ax, [name for _, name in F6_READING])
        if kind == "capture":
            ax.set_yticklabels([])
        ax.set_xlim(-0.35, 8.35)
        ax.set_xticks([0, 2, 4, 6, 8])
        ax.set_title(title, fontsize=NOTE_PT, pad=3, color=INK)
        ax.grid(axis="x", color=GRID, lw=0.5, zorder=0)
    ax.set_xlabel("Mean error, points")
    ax.xaxis.set_label_coords((1.72 - 1.76) / 0.54, -0.18 / (height - 0.20))
    handles = [Line2D([0], [0], ls="", marker=m, ms=2.9, color=INK, mfc="white", mew=0.6, label=name) for name, m, _ in F6_SETTING]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.05 / size[0], 1 - (top + height + 0.36) / size[1]), ncol=2, frameon=False, fontsize=5.8, columnspacing=0.5, handletextpad=0.1,
               labelspacing=0.2, borderpad=0)


def _f6_errors(fig, size, account, top, height):
    """The unique-model fraction: pooled NCF as it stands, the other measures through curves learned with known targets."""
    read, far = account["turned_into_the_share"], account["carried_to_other_cohorts"]
    near = lambda way, key: (read[way]["together"] if key == "three_named_measures" else read[way]["measures"])[key]["largest_error"]  # noqa: E731
    cohort = {"A_to_B": "second", "B_to_A": "third"}
    for left, most, ticks, title, name, cell in ((3.38, 57, [0, 25, 50], "Largest,\nfirst cohort", "largest", near),
                                                 (4.00, 31, [0, 10, 20, 30], "Mean, further\ncohorts", "carried", lambda way, key: far[cohort[way]]["measures"][key]["mean_error"])):
        ax = _axes_in(fig, size, left, top + 0.20, 0.47, height - 0.20)
        for row, (key, _) in enumerate(F6_ERROR):
            for way, filled, dy in WAYS:
                value, colour = 100 * cell(way, key), ACCENT3 if key == "read_directly" else INK
                ax.plot([0, value], [row + dy] * 2, color=GRID, lw=0.9, zorder=1)
                ax.plot([value], [row + dy], ls="", marker="o", ms=3.6, color=colour, mfc=colour if filled else "white", mew=0.7, zorder=3)[0].set_gid(f"f6-{name}-{key}-{way}")
        _rows_axis(ax, [label for _, label in F6_ERROR])
        if name == "carried":
            ax.set_yticklabels([])
        ax.set_xlim(0, most)
        ax.set_xticks(ticks)
        ax.set_title(title, fontsize=NOTE_PT, pad=3, color=INK)
        ax.grid(axis="x", color=GRID, lw=0.5, zorder=0)
    ax.set_xlabel("Absolute error, points")
    ax.xaxis.set_label_coords((3.925 - 4.00) / 0.47, -0.18 / (height - 0.20))     # centred under both columns


def _f6_lost(fig, size, rules, top, height):
    """Letters that a rule in fact overturned when it accepted 2%, in seven settings; at the right, how far its accuracy gain fell short of the best rule's at the most."""
    settings, four = rules["settings"], ("first_cohort", "second_cohort", "third_cohort", "unseen_models")
    gain = {s: {k: 100 * settings[s][k]["gain"]["2%"]["estimate"] for k, _ in F6_RULE} for s in four}
    ax = _axes_in(fig, size, 5.62, top + 0.20, 1.00, height - 0.20)
    ax.axvline(2, color=INK, lw=0.7, ls=(0, (3, 2)), zorder=1)
    for row, (rule, _) in enumerate(F6_RULE):
        colour, found = {"ncf_share_fitted": ACCENT3, "audit": ACCENT3}.get(rule, INK), []
        for _, marker, of, _ in F6_PLACE:
            for s in of:
                found.append(100 * settings[s][rule]["loss"]["2%"]["estimate"])
                ax.plot([found[-1]], [row], ls="", marker=marker, ms=2.9, color=colour, mfc="white", mew=0.6, zorder=3)[0].set_gid(f"f6-lost-{rule}-{s}")
        ax.plot([min(found), max(found)], [row, row], color=GRID, lw=1.0, zorder=1, solid_capstyle="butt")
        ax.text(1.06, row, f"{max(max(g.values()) - g[rule] for g in gain.values()):.1f}", transform=ax.get_yaxis_transform(), fontsize=NOTE_PT, ha="left", va="center", color=colour,
                fontweight="bold" if colour == ACCENT3 else "normal").set_gid(f"f6-short-{rule}")
    _rows_axis(ax, [name for _, name in F6_RULE])
    ax.get_yticklabels()[1].set_color(ACCENT3)
    ax.get_yticklabels()[1].set_fontweight("bold")
    ax.set_xlim(0, 17)
    ax.set_xticks([0, 2, 5, 10, 15])
    ax.set_xlabel("Letters overturned, %")
    ax.grid(axis="x", color=GRID, lw=0.5, zorder=0)
    ax.text(1.04, 1.03, "Points\nshort", transform=ax.transAxes, fontsize=NOTE_PT, ha="left", va="bottom", color=MUTED)
    handles = [Line2D([0], [0], ls="", marker=m, ms=2.9, color=INK, mfc="white", mew=0.6, label=name) for name, m, _, _ in F6_PLACE] + [Line2D([0], [0], color=INK, lw=0.7, ls=(0, (3, 2)), label="Accepted, 2%")]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(6.93 / size[0], 1 - (top + height + 0.36) / size[1]), ncol=2, frameon=False, fontsize=5.8, columnspacing=0.6, handletextpad=0.25,
               handlelength=1.2, labelspacing=0.2, borderpad=0)


def _f6_attention(fig, size, attention, top, height):
    results = attention["results"]
    ax = _axes_in(fig, size, 0.50, top, 1.45, height)
    ax.axhline(0, color=INK, lw=0.7, zorder=1)
    for index, (key, name, style) in enumerate(k for k in F6_SPELLER if k[0] in results):
        cells = [results[key]["levels"][f]["shared"] for f in F6_ATTENDED]
        y, low, high = (np.array([c[k] for c in cells]) for k in ("estimate", "ci_low", "ci_high"))
        bars = ax.errorbar(np.array([float(f) for f in F6_ATTENDED]) + 1.6 * (index - 1), y, yerr=[y - low, high - y], ms=3.2, lw=0.9, elinewidth=0.6, label=name, zorder=3, **style)
        bars.lines[0].set_gid(f"f6-attention-{key}")
    ax.set_xlim(-6, 106)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_ylim(-2.1, 2.1)
    ax.set_yticks([-2, -1, 0, 1, 2])
    ax.set_xlabel("Letters attended, %")
    ax.set_ylabel("Shared bits per letter")
    ax.legend(loc="upper left", bbox_to_anchor=(0.03, 1.02), fontsize=5.8, frameon=False, handlelength=1.4, handletextpad=0.35, labelspacing=0.2, borderpad=0.1)
    _grid(ax, "y")
    for left, attended, title in ((3.62, "0", "No attention: false passes"), (5.32, "100", "Attention: passes")):
        ax = _axes_in(fig, size, left, top + 0.12, 1.50, height - 0.12)
        stopped = results["stopping"]
        windows, texts = 100 * stopped["windows_that_pass"][attended]["stepwise_test"]["estimate"], 100 * stopped["stepwise_certificate"][attended]["within"]["200"]["estimate"]
        ax.plot([windows], [0], ls="", marker="D", ms=3.6, mew=0, color=SHARED, zorder=4)[0].set_gid(f"f6-pass-each_portion-{attended}")
        ax.text(9 if attended == "0" else windows - 5, 0, f"{texts:.1f}% of texts", fontsize=NOTE_PT, ha="left" if attended == "0" else "right", va="center",
                color=INK).set_gid(f"f6-pass-each_portion-texts-{attended}")
        for row, (measure, _) in enumerate(F6_PASS, 1):
            values = np.array([100 * r["windows_that_pass"][attended][measure]["estimate"] for r in results.values()])
            jitter = np.random.default_rng(1).uniform(-0.24, 0.24, len(values))
            ax.scatter(values, row + jitter, s=7, color=SHARED if row == 1 else MUTED, alpha=0.8, lw=0, zorder=3).set_gid(f"f6-pass-{measure}-{attended}")
        _rows_axis(ax, [F6_PORTION, *(name for _, name in F6_PASS)], SHARED)
        if attended == "0":
            ax.axvline(5, color=INK, lw=0.7, ls=(0, (3, 2)), zorder=2)
        else:
            ax.set_yticklabels([])
        ax.set_xlim(-3, 103)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xlabel("Windows of 20 letters, %")
        ax.set_title(title, fontsize=NOTE_PT, pad=3, color=INK)
        ax.grid(axis="x", color=GRID, lw=0.5, zorder=0)


def _f6_messages(fig, size, hidden, top, height):
    first = {k: v["outcomes"] for k, v in hidden["first_cohort"]["swlda8"].items() if k in dict(F6_FIRST)}
    first["written"] = hidden["written_text"]["swlda8"]["outcomes"]
    further = {k: hidden["further_cohorts"][k]["outcomes"] for k, _ in F6_FURTHER}
    for left, rows, cells, name in ((1.22, F6_FIRST, first, "first"), (4.62, F6_FURTHER, further, "further")):
        ax = _axes_in(fig, size, left, top, 1.42, height)
        for row, (key, _) in enumerate(rows):
            value = {way: cells[key][way]["messages"]["estimate"] for way, _, _ in F6_WAY}
            ax.plot([value["eeg_alone"], value["whole_text"]], [row, row], color=INK, lw=0.8, zorder=2)
            for way, _, style in F6_WAY:
                mark, = ax.plot([value[way]], [row], ls="", ms=4.0, mew=0.7, zorder=3 if way != "usual_fusion" else 2.5, **{"mfc": style["color"], **style})
                mark.set_gid(f"f6-{name}-{key}-{way}")
            gain = cells[key]["whole_text"]["messages"]["minus_eeg_alone"]
            ax.text(1.03, row, f"{gain['estimate']:+.1f} ({gain['ci_low']:.1f} to {gain['ci_high']:.1f})", transform=ax.get_yaxis_transform(),
                    fontsize=NOTE_PT, ha="left", va="center", color=INK).set_gid(f"f6-gain-{name}-{key}")
        _rows_axis(ax, [n for _, n in rows], None)
        ax.set_xlim(-2, 82)
        ax.set_xticks([0, 20, 40, 60, 80])
        ax.set_xlabel("Fully correct messages, %")
        ax.grid(axis="x", color=GRID, lw=0.5, zorder=0)
        ax.text(1.03, 1.03, "Whole minus\nEEG alone", transform=ax.transAxes, fontsize=NOTE_PT, ha="left", va="bottom", color=MUTED)
    handles = [Line2D([0], [0], ls="", ms=4.0, mew=0.7, label=label, **{"mfc": style["color"], **style}) for _, label, style in F6_WAY]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1 - (top + height + 0.36) / size[1]), ncol=3, frameon=False, fontsize=NOTE_PT, columnspacing=1.8, handletextpad=0.3)
    return top + height + 0.36 + 0.20


@_styled
def figure6(digests: dict, path) -> None:
    """Figure 6: the source ledger, its agreement with ablation, the forecast of corrected and overturned letters, and the uses of both."""

    def build(fig, size):
        first, second, third, fourth, height = 0.16, 2.34, 4.46, 6.26, 1.20
        _f6_ledger(fig, size, digests["ledger"], first, height)
        _f6_agree(fig, size, digests["ledger"], first, height)
        _f6_forecast(fig, size, digests["typed"], first, height)
        _f6_readings(fig, size, digests, second, height + 0.08)
        _f6_errors(fig, size, digests["account"], second, height + 0.08)
        _f6_lost(fig, size, digests["rules"], second, height + 0.08)
        _f6_attention(fig, size, digests["attention"], third, height)
        for x, y, letter in ((0.0, first, "a"), (2.62, first, "b"), (4.20, first, "c"), (0.0, second, "d"), (2.42, second, "e"), (4.62, second, "f"), (0.0, third, "g"), (0.0, fourth, "h")):
            _letter(fig, size, x, y - 0.14, letter)
        return _f6_messages(fig, size, digests["hidden"], fourth + 0.12, 0.95)

    save(_fit(build), str(path))


# ------------------------------------------------------------------------------------ S15
# Setting a language model's weight: harm predicted, losses by speller, letters needed, text that the model does not fit.
S15_PREDICT = (("ncf_share", "Unique-model fraction"), ("model_bits", "Unique model bits"), ("disagreement", "Disagreement"),
               ("neural_confidence", "Neural confidence"), ("posterior_entropy", "Posterior entropy"), ("three_named_measures", "Last three together"))
S15_LEVEL = (("ncf_share_fitted", "Pooled NCF"), ("usual_fusion", "Full-weight fusion"), ("fixed_weight", "One tuned weight"), ("disagreement_fitted", "Disagreement"), ("confidence_fitted", "Neural confidence"),
             ("posterior_entropy_fitted", "Posterior entropy"), ("three_measures_fitted", "Last three together"), ("true_letters", "Known targets"))
S15_LETTERS = (("25", "25"), ("50", "50"), ("100", "100"), ("200", "200"), ("all", "all"))
S15_SETTING = (("ncf_share_fitted", "Pooled NCF,\nno targets", dict(color=ACCENT3, marker="o", ls="-")),
               ("confidence_fitted", "Neural confidence,\nno targets", dict(color=KEY, marker="D", ls="-")),
               ("true_letters", "Own letters with\nknown targets", dict(color=INK, marker="s", ls="-")),
               ("best_true_letters_and_same_speller", "Known targets,\npooled with others", dict(color=INK, marker="s", ls=":", mfc="white")),
               ("disagreement_fitted", "Disagreement,\nno targets", dict(color=LEARNED, marker="^", ls="-")),
               ("fixed_weight", "One tuned weight", dict(color=MUTED, marker="v", ls="--")))
S15_MISFIT = (("shared_bits", "Shared bits"), ("probability_in_the_language_model", "P(text), model"), ("certainty_of_text", "P(text), fused"), ("posterior_entropy", "Posterior entropy"),
              ("model_bits", "Unique model bits"), ("disagreement", "Disagreement"), ("ncf_share", "Unique-model fraction"), ("neural_confidence", "Neural confidence"))
S15_TEXTS = (("names", "First\nnames"), ("random", "Random\nstrings"), ("digits", "Digit\nstrings"))


def _s15_predict(fig, size, account, top, height):
    ax = _axes_in(fig, size, 1.22, top, 1.20, height)
    for row, (key, _) in enumerate(S15_PREDICT):
        for way, filled, dy in WAYS:
            harm = account["foretelling"][way]
            value, colour = 100 * harm["together" if key == "three_named_measures" else "measures"][key]["mean_error"], ACCENT3 if key == "ncf_share" else INK
            ax.plot([0, value], [row + dy] * 2, color=GRID, lw=0.9, zorder=1)
            ax.plot([value], [row + dy], ls="", marker="o", ms=3.8, color=colour, mfc=colour if filled else "white", mew=0.7, zorder=3)[0].set_gid(f"s15-predict-{key}-{way}")
    _rows_axis(ax, [label for _, label in S15_PREDICT])
    ax.set_xlim(0, 3.6)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xlabel("Mean absolute error of the\npredicted harm, points")
    ax.grid(axis="x", color=GRID, lw=0.5, zorder=0)


def _s15_levels(fig, size, level, top, height):
    ax = _axes_in(fig, size, 4.10, top, 2.20, height)
    ax.axvline(2, color=INK, lw=0.7, ls="--", zorder=1)
    rules = level["results"]["everyday"]
    for row, (key, _) in enumerate(S15_LEVEL):
        values = 100 * np.array(level["losses_at_2_percent"][key])
        jitter = np.random.default_rng(0).uniform(-0.27, 0.27, len(values))
        colour = {"ncf_share_fitted": ACCENT3, "true_letters": INK}.get(key, MUTED)
        ax.scatter(values, row + jitter, s=3.4, color=colour, alpha=0.65, lw=0, zorder=2, rasterized=True).set_gid(f"s15-level-{key}")
        ax.text(1.02, row, f"SD {100 * rules[key]['2%']['sd']:.2f}", transform=ax.get_yaxis_transform(), fontsize=5.8, ha="left", va="center",
                color=INK).set_gid(f"s15-level-sd-{key}")
    _rows_axis(ax, [name for _, name in S15_LEVEL])
    ax.set_xlim(0, 17.5)
    ax.set_xticks([0, 2, 5, 10, 15])
    ax.set_xlabel("Correct EEG choices lost, % of letters")
    ax.grid(axis="x", color=GRID, lw=0.5, zorder=0)


def _s15_setting(fig, size, level, top, height):
    ax = _axes_in(fig, size, 0.50, top, 1.92, height)
    for index, (key, _, style) in enumerate(S15_SETTING):
        cells = [_pct(level["own_weight_per_participant"][n][key]["above_5_percent"]) for n, _ in S15_LETTERS]
        x = np.arange(len(cells)) + 0.07 * (index - (len(S15_SETTING) - 1) / 2)
        y, low, high = (np.array([c[k] for c in cells]) for k in range(3))
        bars = ax.errorbar(x, y, yerr=[y - low, high - y], ms=3.4, lw=0.9, elinewidth=0.5, mew=0.7, zorder=4 if key == "ncf_share_fitted" else 3,
                           **{"mfc": style["color"], **style})
        bars.lines[0].set_gid(f"s15-setting-{key}")
    ax.set_xticks(range(len(S15_LETTERS)), [name for _, name in S15_LETTERS])
    ax.set_ylim(0, 18)
    ax.set_yticks([0, 5, 10, 15])
    ax.set_xlabel("Letters used to set one person's weight")
    ax.set_ylabel("Pairs losing over 5% of letters, %")
    _grid(ax, "y")
    handles = [Line2D([0], [0], lw=0.9, ms=3.4, mew=0.7, label=name, **{"mfc": style["color"], **style}) for _, name, style in S15_SETTING]
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=5.8, frameon=False, handlelength=1.5, handletextpad=0.4, labelspacing=0.55)


def _s15_misfit(fig, size, hidden, top, height):
    ax = _axes_in(fig, size, 5.00, top, 1.30, height)
    measures = hidden["context_check"]["swlda8"]["measures"]
    grid = np.array([[measures[m][t]["auc"]["estimate"] for t, _ in S15_TEXTS] for m, _ in S15_MISFIT])
    ax.pcolormesh(grid, cmap="viridis", vmin=0.5, vmax=1.0, edgecolors="white", linewidth=0.8).set_gid("s15-misfit")
    for i, row in enumerate(grid):
        for j, value in enumerate(row):
            ax.text(j + 0.5, i + 0.5, f"{value:.2f}", ha="center", va="center", fontsize=NOTE_PT, color="white" if value < 0.78 else INK)
    ax.set_yticks(np.arange(len(grid)) + 0.5, [name for _, name in S15_MISFIT])
    ax.set_ylim(len(grid), 0)
    ax.set_xticks(np.arange(3) + 0.5, [name for _, name in S15_TEXTS])
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_xlabel("AUROC against everyday messages")


@_styled
def figure_s15(digests: dict, path) -> None:
    """Figure S15: harm predicted without targets, losses by speller, letters needed and text that the model does not fit."""

    def build(fig, size):
        first, second, height = 0.16, 2.42, 1.55
        _s15_predict(fig, size, digests["account"], first, height)
        _s15_levels(fig, size, digests["level"], first, height)
        _s15_setting(fig, size, digests["level"], second, height)
        _s15_misfit(fig, size, digests["hidden"], second, height)
        for x, y, letter in ((0.0, first, "a"), (2.90, first, "b"), (0.0, second, "c"), (3.70, second, "d")):
            _letter(fig, size, x, y - 0.14, letter)
        return second + height + 0.55

    save(_fit(build), str(path))


# ------------------------------------------------------------------------------------ S16
# The forecast for single people and messages, its stated chances, and accuracy over the time spent flashing.
S16_MODEL = (("ngram5", "5-gram"), ("Qwen/Qwen2.5-32B", "Qwen2.5-32B"))
S16_TEXT = (("everyday", "Everyday messages"), ("names", "First names"), ("random", "Random strings"), ("digits", "Digit strings"))
S16_CONTEXT = (("right_context", "Correct text so far"), ("wrong_context", "Text of another trial"))
S16_KIND = (("rescue", "corrected", KEY), ("capture", "overturned", ACCENT3))
S16_SETTING = (("first_cohort", "n-grams of order 3 to 5"), ("unseen_models", "Four unseen language models"))
S16_RULE = (("eeg_alone", "EEG alone", dict(color=KEY, marker="o")), ("ncf_share_fitted", "Weight from pooled NCF", dict(color=ACCENT3, marker="o", ms=5.0)), ("audit", "Weight from the forecast loss", dict(color=INK, marker="s", ms=2.4)),
            ("fixed_weight", "One tuned weight", dict(color=MUTED, marker="v", ls="--")), ("usual_fusion", "Full-weight fusion", dict(color=MUTED, marker="^", mfc="white", ls=":")))
S16_AMOUNTS = ("1", "2", "3", "5", "99")


def _s16_persons(fig, size, persons, model, left, top, width, height, name):
    """Corrected minus overturned letters of every person, from the largest loss to the largest gain, beside the forecast from the person's unlabelled letters."""
    ax = _axes_in(fig, size, left, top, width, height)
    ranked = sorted(persons[f"{model}|everyday"]["persons"].values(), key=lambda v: v["net"][1])
    forecast, counted = (100 * np.array([v["net"][k] for v in ranked]) for k in (0, 1))
    x, few = np.arange(len(ranked)), [i for i, v in enumerate(ranked) if v["recordings"] < 30]
    ax.axhline(0, color=INK, lw=0.7, zorder=1)
    ax.vlines(x, np.minimum(forecast, counted), np.maximum(forecast, counted), color=GRID, lw=1.0, zorder=1)
    ax.plot(x, counted, ls="", marker="o", ms=3.0, color=INK, mfc="white", mew=0.6, zorder=3, label="Counted with targets")[0].set_gid(f"s16-person-{model}-counted")
    ax.plot(x, forecast, ls="", marker="o", ms=3.0, color=ACCENT3, mew=0, zorder=2, label="Forecast, no targets")[0].set_gid(f"s16-person-{model}-forecast")
    low = np.floor(min(forecast.min(), counted.min())) - 2
    ax.plot(few, np.full(len(few), low + 0.8), ls="", marker="|", ms=3.6, mew=0.8, color=MUTED, zorder=3, label="Fewer than 30 recorded selections")[0].set_gid(f"s16-person-{model}-few")
    ax.set_xlim(-1, len(ranked))
    ax.set_ylim(low, np.ceil(max(forecast.max(), counted.max())) + 1)
    ax.set_xticks([])
    ax.set_xlabel(f"{len(ranked)} people, ordered by the count")
    ax.set_ylabel("Corrected minus\noverturned letters, %")
    ax.set_title(f"SWLDA, all flashes, {name}", loc="left", fontsize=LABEL_PT, fontweight="bold")
    _grid(ax, "y")
    return ax


def _s16_messages(fig, size, messages, left, top, width, height):
    ax = _axes_in(fig, size, left, top, width, height)
    for row, (text, _) in enumerate(S16_TEXT):
        for which, dy, style in (("counted", -0.15, dict(color=INK, mfc="white")), ("forecast", 0.15, dict(color=ACCENT3))):
            value, low, high = _pct(messages[text][which])
            ax.errorbar([value], [row + dy], xerr=[[value - low], [high - value]], marker="o", ms=3.4, lw=0.8, mew=0.7, zorder=3, **style).lines[0].set_gid(f"s16-messages-{text}-{which}")
    _rows_axis(ax, [name for _, name in S16_TEXT], None)
    ax.set_xlim(0, 42)
    ax.set_xticks([0, 10, 20, 30, 40])
    ax.set_xlabel("Messages with an overturned letter, %")
    ax.grid(axis="x", color=GRID, lw=0.5, zorder=0)


def _s16_chances(fig, size, stated, left, top, width, height):
    ax = _axes_in(fig, size, left, top, width, height)
    ax.plot([0, 100], [0, 100], color=INK, lw=0.6, zorder=1)
    for context, _ in S16_CONTEXT:
        for kind, _, colour in S16_KIND:
            n, said, seen = (np.array(x, float) for x in stated[context][kind])
            keep, right = n > 0, context == "right_context"
            ax.plot(100 * (said[keep] / n[keep]), 100 * (seen[keep] / n[keep]), marker="o", ms=3.0, lw=0.8, color=colour, ls="-" if right else ":", mfc=colour if right else "white", mew=0.6,
                    zorder=3)[0].set_gid(f"s16-chance-{context}-{kind}")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xticks([0, 50, 100])
    ax.set_yticks([0, 50, 100])
    ax.set_xlabel("Stated chance, %")
    ax.set_ylabel("Confirmed by targets, %")
    _grid(ax)
    handles = [Line2D([0], [0], color=c, lw=0.8, marker="o", ms=3.0, mew=0.6, ls="-" if right else ":", mfc=c if right else "white", label=f"{name[0].upper()}{name[1:]}, {text}")
               for right, text in ((True, "correct text"), (False, "another trial's text")) for _, name, c in S16_KIND]
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=5.8, frameon=False, handlelength=1.6, handletextpad=0.4, labelspacing=0.5)


def _s16_seconds(fig, size, rules, setting, name, left, top, width, height):
    ax = _axes_in(fig, size, left, top, width, height)
    x = [rules["seconds_of_flashing"]["by_amount"][a] for a in S16_AMOUNTS]
    of = rules["settings"][setting]
    alone = np.array([of["eeg_alone"]["accuracy_by_amount"][a]["estimate"] for a in S16_AMOUNTS])
    for key, _, style in S16_RULE:
        added = 0 if key == "eeg_alone" else np.array([of[key]["gain_by_amount"][a]["estimate"] for a in S16_AMOUNTS])
        ax.plot(x, 100 * (alone + added), zorder=3, **{"ms": 3.0, "lw": 0.9, "mew": 0.6, **style})[0].set_gid(f"s16-seconds-{setting}-{key}")
    ax.set_xlim(0, 32)
    ax.set_xticks([0, 10, 20, 30])
    ax.set_ylim(35, 88)
    ax.set_yticks([40, 50, 60, 70, 80])
    ax.set_xlabel("Seconds of flashing for a letter")
    ax.set_ylabel("Letters correct, %")
    ax.set_title(name, loc="left", fontsize=LABEL_PT, fontweight="bold")
    _grid(ax)


@_styled
def figure_s16(digests: dict, path) -> None:
    """Figure S16: forecast and count for every person and by message, the chances that the forecast states, and accuracy over the time spent flashing."""

    def build(fig, size):
        first, second, third = 0.30, 2.42, 4.38
        persons, typed = digests["typed"]["persons"], digests["typed"]
        for left, (model, name) in zip((0.58, 4.06), S16_MODEL):
            ax = _s16_persons(fig, size, persons, model, left, first, 2.82, 1.40, name)
        handles, labels = ax.get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.55 / size[0], 1 - (first + 1.40 + 0.24) / size[1]), ncol=3, frameon=False, fontsize=NOTE_PT, columnspacing=1.6, handletextpad=0.2)
        _s16_messages(fig, size, typed["messages_with_an_overturned_letter"], 1.12, second, 1.70, 1.20)
        _s16_chances(fig, size, digests["kept"]["stated_and_observed"], 3.98, second, 1.20, 1.20)
        for left, (setting, name) in zip((0.58, 3.98), S16_SETTING):
            _s16_seconds(fig, size, digests["rules"], setting, name, left, third, 2.60, 1.50)
        handles = [Line2D([0], [0], label=name, **{"ms": 3.0, "lw": 0.9, "mew": 0.6, **style}) for _, name, style in S16_RULE]
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.55 / size[0], 1 - (third + 1.50 + 0.36) / size[1]), ncol=5, frameon=False, fontsize=NOTE_PT, columnspacing=1.2, handletextpad=0.4)
        for x, y, letter in ((0.0, first - 0.10, "a"), (3.50, first - 0.10, "b"), (0.0, second, "c"), (3.42, second, "d"), (0.0, third - 0.10, "e"), (3.42, third - 0.10, "f")):
            _letter(fig, size, x, y - 0.14, letter)
        return third + 1.50 + 0.60

    save(_fit(build), str(path))


# ------------------------------------------------------------------------------------ S17
# The source ledger where mainly one source changes, and spellers of equal accuracy.
S17_CHANGE = (("amount_of_eeg", "More EEG", "Flash\nsequences", 1.05), ("position_in_word", "More context", "Letter of\nthe word", 1.20),
              ("electrodes_own_temperature", "Electrodes", "", 0.60), ("digits", "Text", "", 0.60))
S17_LEVEL_NAME = {"Dry": "dry", "Wet": "wet", "letters": "word", "digits": "digit"}


def _s17_change(fig, size, contrasts, top, height):
    """The ledger with the 5-gram where mainly one source changes: solid, without targets; dotted, by ablation."""
    left, of = 0.50, contrasts["contrasts"]["ngram5_kn"]
    for index, (name, title, xlabel, width) in enumerate(S17_CHANGE):
        ax = _axes_in(fig, size, left, top + 0.13, width, height - 0.13)
        levels = of[name]["levels"]
        x = np.arange(len(levels))
        for value, colour, style in (("posterior_entropy", MUTED, dict(ls=(0, (4, 2)), lw=0.9)), ("unique_neural", KEY, dict(marker="o", ms=2.8)), ("true_neural", KEY, dict(ls=":", marker="o", ms=2.8, mfc="white", mew=0.6)),
                                     ("unique_model", ACCENT3, dict(marker="o", ms=2.8)), ("true_model", ACCENT3, dict(ls=":", marker="o", ms=2.8, mfc="white", mew=0.6))):
            ax.plot(x, [v[value]["estimate"] for v in levels], color=colour, zorder=2 if value.startswith("post") else 3, **{"lw": 0.9, **style})[0].set_gid(f"s17-change-{name}-{value}")
        ax.set_xlim(-0.35, len(levels) - 0.65)
        ax.set_ylim(-0.15, 4.95)
        ax.set_yticks(range(5))
        ax.set_xticks(x, [S17_LEVEL_NAME.get(v["level"], v["level"]) for v in levels])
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


def _s17_alike(fig, size, digests, top, height):
    """Fused accuracy against the unique-model fraction, coloured by the choices lost with another trial's context."""
    ax = _axes_in(fig, size, 4.80, top, 1.45, height)
    models = digests["account"]["models"]
    ngram = np.array([m.startswith("ngram") for m in models])
    for split in "AB":
        e = {k: 100 * np.array(v) for k, v in digests["ledger"]["equal_accuracy"][split]["points"].items()}
        kind = np.tile(ngram, len(e["accuracy"]) // len(models))
        for name, keep, marker, area in (("neural", ~kind, "o", 4), ("ngram", kind, "^", 7)):
            drawn = ax.scatter(e["accuracy"][keep], e["fraction"][keep], c=e["overturned"][keep], s=area, marker=marker, cmap="viridis", vmin=0, vmax=20, lw=0, alpha=0.85, zorder=2, rasterized=True)
            drawn.set_gid(f"s17-alike-{split}-{name}")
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
def figure_s17(digests: dict, path) -> None:
    """Figure S17: the ledger where mainly one source changes, and fused accuracy against the unique-model fraction."""

    def build(fig, size):
        top, height = 0.16, 1.50
        _s17_change(fig, size, digests["contrasts"], top, height)
        _s17_alike(fig, size, digests, top, height)
        for x, letter in ((0.0, "a"), (4.28, "b")):
            _letter(fig, size, x, top - 0.14, letter)
        return top + height + 0.66

    save(_fit(build), str(path))


# ------------------------------------------------------------------------------------ S10
# Replay outcomes of the free-composition analysis (results/digests/free_composition_digest.json):
# the closed-loop replay in which the speller's own output is the next character's context.
WORD_BOUNDARY_KEY = "word_boundary_aware"
S10_DECODER = "swlda8"
S10_TARGET_SETS = ("conversational", "rare_names", "random_strings", "digit_strings")
TARGET_SET_NAME = {
    "conversational": "Conversational\nmessages",
    "rare_names": "Rare names",
    "random_strings": "Random strings",
    "digit_strings": "Digit strings",
}
S10_POLICIES = ("none", "p0.8", "immediate")
POLICY_NAME = {
    "none": "No correction",
    "p0.8": "Each error noticed\nwith probability 0.8",
    "immediate": "Immediate correction",
}
S10_POSITIONS = ("space", "word_start", "within_word")
POSITION_NAME = {"space": "Space", "word_start": "Word start", "within_word": "Within word"}
PROPAGATION = "capture_after_uncorrected_minus_after_correct"

# One entry per series a panel can carry, in drawing order. The word-boundary-aware replay of the
# reference prior is the same prior with a hollow mark; its summaries are read from the digest's
# `word_boundary_aware` block, which has the shape of the primary `results` and `secondary`.
S10_SERIES = {
    "reference": dict(prior=REFERENCE_PRIOR, variant=False, color=ACCENT3, marker="o", filled=True,
                      label=PRIOR_NAME[REFERENCE_PRIOR]),
    "word_boundary": dict(prior=REFERENCE_PRIOR, variant=True, color=ACCENT3, marker="o",
                          filled=False,
                          label=f"{PRIOR_NAME[REFERENCE_PRIOR]}, word-boundary-aware"),
    "ngram": dict(prior="ngram5_kn", variant=False, color=MUTED, marker="D", filled=True,
                  label=PRIOR_NAME["ngram5_kn"].replace("KN", "Kneser-Ney (KN)")),
}
S10_SPACING = {2: 0.32, 3: 0.27}   # distance between the series of one group, in rows
S10_ROW_PITCH = 0.31               # inches per row
S10_MARKER = 3.8


def _s10_slots(free: dict, draft: bool) -> tuple:
    """(slots, drawn): every series that holds a place in a group, and those that are drawn.

    The word-boundary-aware series sits beside the reference prior. Without its block it holds
    no place and nothing is drawn; in a draft build it holds an empty place (and says pending)
    so that the others do not move when the block arrives."""
    present = WORD_BOUNDARY_KEY in free
    slots = ["reference"] + (["word_boundary"] if present or draft else []) + ["ngram"]
    return slots, [s for s in slots if s != "word_boundary" or present]


def _s10_cell(free: dict, series: str, target_set: str, policy: str):
    """One fixed-decision cell of a series, or None for a cell of the word-boundary-aware replay
    that holds no participants."""
    spec = S10_SERIES[series]
    if spec["variant"]:
        root = free[WORD_BOUNDARY_KEY]["results"]
        cell = root.get(target_set, {}).get(spec["prior"], {}).get(S10_DECODER, {}).get(policy)
        return cell if cell and cell.get("n_participants", 1) else None
    return free["results"][target_set][spec["prior"]][S10_DECODER][policy]


def _s10_stopping(free: dict, series: str, contrast: str = "P2v_minus_P1"):
    """The stopping contrast (rule minus the language prior, immediate correction) of a series,
    or None for the 5-gram (whose stopping rules are not drawn) and for a word-boundary-aware
    replay without the secondary analysis."""
    spec = S10_SERIES[series]
    if spec["prior"] != REFERENCE_PRIOR:
        return None
    root = (free[WORD_BOUNDARY_KEY].get("secondary") or {}) if spec["variant"] else free["secondary"]
    cell = root.get(spec["prior"], {}).get(S10_DECODER, {}).get("immediate", {})
    return cell.get("contrasts", {}).get(contrast) if spec["variant"] else cell["contrasts"][contrast]


def _s10_interval(block, scale: float = 100.0):
    """(estimate, low, high) times `scale`, or None where the digest holds no interval (no
    participant could be estimated). A missing interval is left blank, never drawn as zero."""
    if not isinstance(block, dict):
        return None
    values = [block.get(key) for key in ("estimate", "ci_low", "ci_high")]
    if any(v is None or (isinstance(v, float) and math.isnan(v)) for v in values):
        return None
    estimate, low, high = (scale * v for v in values)
    slack = 1e-9 * max(1.0, abs(scale))
    if not low - slack <= estimate <= high + slack:
        raise ValueError(f"an estimate of {estimate:g} lies outside its interval "
                         f"({low:g} to {high:g})")
    return estimate, low, high


def _s10_style(series: str) -> dict:
    spec = S10_SERIES[series]
    size = S10_MARKER * MARKER_AREA_SCALE[spec["marker"]]
    filled = spec["filled"]
    return dict(
        fmt=spec["marker"], ms=size if filled else size - OPEN_EXTENT_SHRINK, color=spec["color"],
        ecolor=spec["color"], elinewidth=0.8, capsize=1.5, capthick=0.8,
        mfc=spec["color"] if filled else "white", mec="white" if filled else spec["color"],
        mew=FILLED_EDGE if filled else OPEN_EDGE, zorder=4 if filled else 5,
    )


def _s10_offset(slots: list, series: str) -> float:
    """Vertical offset of a series within its group (the first series sits highest)."""
    return ((len(slots) - 1) / 2 - slots.index(series)) * S10_SPACING[len(slots)]


def _s10_draw(ax, slots, drawn, n_groups, intervals) -> list:
    """Draw each series as one error-bar container over the rows of `ax` (first row on top);
    `intervals(series)` lists one (estimate, low, high) or None per row. Returns every value
    drawn, for the axis limits."""
    rows = np.arange(n_groups)[::-1].astype(float)
    seen = []
    for series in drawn:
        points = [(y + _s10_offset(slots, series), iv) for y, iv in zip(rows, intervals(series))
                  if iv is not None]
        if not points:
            continue
        y = np.array([p[0] for p in points])
        est, low, high = (np.array([p[1][i] for p in points]) for i in range(3))
        ax.errorbar(est, y, xerr=np.vstack([est - low, high - est]), label=series,
                    **_s10_style(series))
        seen += list(low) + list(high)
    ax.set_ylim(-0.55, n_groups - 0.45)
    return seen


def _s10_frame(ax, gid, values, title, xlabel, labels=None, zero=True, floor=None, first=True):
    """Limits, grid, ticks, title and labels shared by every S10 axes."""
    ax.set_gid(gid)
    low, high = min(values), max(values)
    if zero:
        low, high = min(low, 0.0), max(high, 0.0)
    pad = 0.06 * ((high - low) or 1.0)
    # an axis that starts at its floor still leaves room for the half of a mark that sits on it
    ax.set_xlim(floor - 0.5 * pad if floor is not None else low - pad, high + pad)
    ax.xaxis.set_major_locator(plt.MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    if zero and low < 0.0 < high:
        ax.axvline(0, color=MUTED, lw=0.7, ls=(0, (3, 2)), zorder=2)
    n = len(labels) if labels else 1
    ax.set_yticks(np.arange(n)[::-1])
    ax.set_yticklabels(labels if (labels and first) else [], linespacing=0.95)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    _grid(ax, "x")
    ax.set_xlabel(xlabel)
    if title:
        ax.set_title(title, loc="left", fontsize=NOTE_PT, fontweight="bold", pad=3.0)


def _s10_pending(ax, slots, n_groups, text="word-boundary-aware: pending"):
    """Draft builds only: say where the reserved series will go (the top group)."""
    y = (n_groups - 1) + _s10_offset(slots, "word_boundary")
    ax.text(0.03, y, text, transform=ax.get_yaxis_transform(), ha="left", va="center",
            fontsize=NOTE_PT, style="italic", color=MUTED, zorder=6)


def _s10_heading(fig, size, y_in, letter, text, x_in=0.0):
    _letter(fig, size, x_in, y_in - 0.02, letter)
    fig.text((x_in + 0.20) / size[0], 1 - (y_in - 0.01) / size[1], text, fontsize=LABEL_PT,
             fontweight="bold", color=INK, ha="left", va="top")


def _s10_panel_a(fig, size, free, slots, drawn, draft, top_in):
    n = len(S10_TARGET_SETS)
    top, left, width, gap = top_in + 0.34, 1.12, 1.72, 0.28
    height = S10_ROW_PITCH * n
    labels = [TARGET_SET_NAME[t] for t in S10_TARGET_SETS]
    columns = (
        ("phantom_agreement", "Phantom agreement", "% of characters", 0.0),
        ("prior_capture", "Prior capture", "% of characters", 0.0),
        ("accuracy_change_from_prior", "Accuracy change from the prior",
         "Percentage points", None),
    )
    _s10_heading(fig, size, top_in, "a", "Character outcomes by target set, no correction")
    for index, (measure, title, xlabel, floor) in enumerate(columns):
        ax = _axes_in(fig, size, left + index * (width + gap), top, width, height)

        def by_target(series, m=measure):
            cells = [_s10_cell(free, series, t, "none") for t in S10_TARGET_SETS]
            return [_s10_interval(c["character"][m]) if c else None for c in cells]

        seen = _s10_draw(ax, slots, drawn, n, by_target)
        _s10_frame(ax, f"s10-a-{measure}", seen, title, xlabel, labels, zero=floor is None,
                   floor=floor, first=index == 0)
        if draft and index == 0 and "word_boundary" not in drawn:
            _s10_pending(ax, slots, n)
    defined = _note(
        fig, size, 0.0, top + height + 0.50,
        "Phantom agreement: the fused emission is the target character although the neural "
        "choice is wrong. Prior capture: the neural choice is right but the fused emission is "
        "wrong.", "s10-definitions", 150)
    return defined + 0.10


def _s10_panel_bd(fig, size, free, slots, drawn, draft, top_in):
    """Panels b (position of the intended character, double spaces) and c (error propagation,
    overall and within each position), side by side."""
    n = len(S10_POSITIONS)
    top = top_in + 0.34
    _s10_heading(fig, size, top_in, "b", "Conversational messages, no correction, by position")
    ax = _axes_in(fig, size, 0.82, top, 1.50, S10_ROW_PITCH * n)

    def position(series):
        cell = _s10_cell(free, series, "conversational", "none")
        return [_s10_interval(cell["character_by_position"][p]["accuracy_change_from_prior"])
                if cell else None for p in S10_POSITIONS]

    seen = _s10_draw(ax, slots, drawn, n, position)
    _s10_frame(ax, "s10-b-position", seen, "Accuracy change", "Percentage points",
               [POSITION_NAME[p] for p in S10_POSITIONS])
    if draft and "word_boundary" not in drawn:
        _s10_pending(ax, slots, n, "pending")
    ax2 = _axes_in(fig, size, 2.62, top, 1.05, S10_ROW_PITCH)

    def double(series):
        cell = _s10_cell(free, series, "conversational", "none")
        return [_s10_interval(cell["space_after_space"]["double_space_share"]) if cell else None]

    seen = _s10_draw(ax2, slots, drawn, 1, double)
    _s10_frame(ax2, "s10-b-double_space", seen, "Double spaces", "% of emissions", None,
               zero=False, floor=0.0)
    ax2.set_yticks([])
    ax2.xaxis.set_major_locator(plt.MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
    if draft and "word_boundary" not in drawn:
        _s10_pending(ax2, slots, 1, "pending")
    counts = []
    for series in ("reference", "ngram"):
        cell = _s10_cell(free, series, "conversational", "none")["space_after_space"]
        counts.append(f"{cell['n_double_space']:,} of {cell['n_emissions']:,} "
                      f"({PRIOR_NAME[S10_SERIES[series]['prior']]})")
    _note(fig, size, 2.62, top + S10_ROW_PITCH + 0.55,
          "Double spaces among emissions: " + "; ".join(counts) + ".", "s10-double-counts", 30)

    rows = ("All\ncharacters",) + tuple(POSITION_NAME[p] for p in S10_POSITIONS)
    left_d = 3.86
    _s10_heading(fig, size, top_in, "c", "Conversational messages, no correction", x_in=left_d)
    axd = _axes_in(fig, size, left_d + 0.98, top, 1.95, S10_ROW_PITCH * len(rows))

    def propagation(series):
        cell = _s10_cell(free, series, "conversational", "none")
        if not cell:
            return [None] * len(rows)
        blocks = [cell["error_propagation"][PROPAGATION]] + [
            cell["character_by_position"][p]["error_propagation"][PROPAGATION]
            for p in S10_POSITIONS]
        return [_s10_interval(b) for b in blocks]

    seen = _s10_draw(axd, slots, drawn, len(rows), propagation)
    _s10_frame(axd, "s10-c-propagation", seen, "Error propagation: prior capture",
               "After an uncorrected error minus after\na correct character (percentage points)",
               rows)
    if draft and "word_boundary" not in drawn:
        _s10_pending(axd, slots, len(rows), "pending")
    # each comparison needs a participant with a first attempt after an uncorrected error and one
    # after a correct character, so it rests on fewer participants than the 47
    blocks = []
    for series in drawn:
        cell = _s10_cell(free, series, "conversational", "none")
        if cell:
            blocks += [cell["error_propagation"][PROPAGATION]] + [
                cell["character_by_position"][p]["error_propagation"][PROPAGATION]
                for p in S10_POSITIONS]
    counted = [b["n_participants"] for b in blocks if _s10_interval(b) is not None]
    total = free["sample"]["conversational"]["n_participants"]
    note_bottom = _note(
        fig, size, left_d + 0.98, top + S10_ROW_PITCH * len(rows) + 0.46,
        f"Each point rests on the {min(counted)} to {max(counted)} of {total} participants who "
        "have a first attempt both after an uncorrected error and after a correct character.",
        "s10-propagation-n", 46)
    return note_bottom + 0.06


def _s10_panel_c(fig, size, free, slots, drawn, draft, top_in):
    n = len(S10_POLICIES)
    top, left, width, gap = top_in + 0.34, 1.45, 1.62, 0.26
    height = S10_ROW_PITCH * n
    columns = (
        ("delivered_exactly", "Delivered exactly", "% of messages", 100.0),
        ("any_prior_decided", "At least one prior-decided character", "% of messages", 100.0),
        ("selections_per_message", "Selections", "Selections per message", 1.0),
    )
    _s10_heading(fig, size, top_in, "d",
                 "Message outcomes by correction policy, conversational messages")
    for index, (measure, title, xlabel, scale) in enumerate(columns):
        ax = _axes_in(fig, size, left + index * (width + gap), top, width, height)

        def by_policy(series, m=measure, k=scale):
            cells = [_s10_cell(free, series, "conversational", p) for p in S10_POLICIES]
            return [_s10_interval(c["message"][m], k) if c else None for c in cells]

        seen = _s10_draw(ax, slots, drawn, n, by_policy)
        _s10_frame(ax, f"s10-d-{measure}", seen, title, xlabel,
                   [POLICY_NAME[p] for p in S10_POLICIES], zero=False, floor=0.0,
                   first=index == 0)
        if scale == 100.0:
            ax.set_xlim(-2, 102)
            ax.set_xticks([0, 50, 100])
        if draft and index == 0 and "word_boundary" not in drawn:
            _s10_pending(ax, slots, n)
    return top + height + 0.48


def _s10_panel_e(fig, size, free, slots, drawn, draft, top_in, note):
    """Panel e, the stopping rule's contrast with the language prior (one small axes per
    outcome), with the figure's note beside it."""
    left, width, gap = 0.55, 0.72, 0.26
    top, height = top_in + 0.34, S10_ROW_PITCH * 1.2
    _s10_heading(fig, size, top_in, "e",
                 f"Stopping rule, immediate correction: {RULE_NAME['P2v']} minus "
                 f"{RULE_NAME['P1']}")
    columns = (
        ("accuracy", "Accuracy\n(percentage points)", 100.0, 1),
        ("n_flashes", "Flashes per\nemission", 1.0, 1),
        ("selections", "Selections\nper message", 1.0, 1),
        ("seconds", "Seconds\nper message", 1.0, 0),
    )
    for index, (key, xlabel, scale, digits) in enumerate(columns):
        ax = _axes_in(fig, size, left + index * (width + gap), top, width, height)

        def contrast(series, k=key, c=scale):
            block = _s10_stopping(free, series)
            return [_s10_interval(block[k], c) if block else None]

        seen = _s10_draw(ax, slots, drawn, 1, contrast)
        _s10_frame(ax, f"s10-e-{key}", seen, None, xlabel, None)
        ax.set_yticks([])
        ax.xaxis.set_major_locator(plt.MaxNLocator(nbins=3, steps=[1, 2, 5, 10]))
        shown = contrast("reference")[0]
        ax.annotate(("+" if shown[0] > 0 else "") + signed(shown[0], digits),
                    (shown[0], _s10_offset(slots, "reference")),
                    xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                    fontsize=NOTE_PT, color=INK, annotation_clip=False,
                    bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
        if draft and index == 0 and "word_boundary" not in drawn:
            _s10_pending(ax, slots, 1, "pending")
    bottom = top + height + 0.62
    return max(bottom, _note(fig, size, 4.40, top, note, "s10-note", 56) + 0.04)


@_styled
def figure_s10(digests: dict, path, draft: bool = False) -> None:
    """Figure S10, replay outcomes (five panels, observed results).

    `draft=True` also marks the place of the word-boundary-aware series that is still running
    ("pending"); the default build leaves that place out whether or not the digest has the
    block, and draws the series from the block when it has one."""
    free = digests["free"]
    slots, drawn = _s10_slots(free, draft)
    sample = free["sample"]
    first = sample["conversational"]
    secondary = free["secondary_scope"][S10_DECODER]["n_participants"]

    def described(target_set, name):
        block = sample[target_set]
        distinct = ("" if block["n_distinct_messages"] == block["n_messages"]
                    else f" ({block['n_distinct_messages']:,} distinct)")
        return f"{block['n_messages']:,} {name}{distinct}"

    counts = ", ".join(described(t, name) for t, name in (
        ("conversational", "conversational messages"), ("rare_names", "rare names"),
        ("random_strings", "random strings"), ("digit_strings", "digit-string messages")))
    passes = first["n_passes"]
    seconds = _s10_interval(_s10_stopping(free, "reference")["seconds"], 1.0)
    crossing = "includes zero" if seconds[1] <= 0.0 <= seconds[2] else "does not include zero"
    note = (
        f"Neural decoder: {DECODER_NAME[S10_DECODER]}. Points are participant-weighted means "
        f"over {first['n_participants']} participants; bars are 95% CI (participant bootstrap, "
        f"{free['bootstrap']['n_replicates']:,} replicates). The "
        f"{PRIOR_NAME[REFERENCE_PRIOR]} was replayed over {passes[REFERENCE_PRIOR]} passes and "
        f"the {PRIOR_NAME['ngram5_kn']} over {passes['ngram5_kn']}. Target sets: {counts}. "
        f"Panel e replays static-collection recordings only ({secondary} participants) and "
        f"shows the {PRIOR_NAME[REFERENCE_PRIOR]} only. Net time per message: "
        f"{signed(seconds[0], 0)} s (95% CI {signed(seconds[1], 0)} to +{seconds[2]:.0f}), which "
        f"{crossing}.")

    def build(fig, size):
        handles = []
        for series in slots:
            spec, style = S10_SERIES[series], _s10_style(series)
            label = spec["label"] + ("" if series in drawn else " (pending)")
            handles.append(Line2D([], [], color=spec["color"], lw=0.8, marker=spec["marker"],
                                  ls="-", ms=style["ms"], mew=style["mew"], mfc=style["mfc"],
                                  mec=style["mec"], label=label))
        fig.legend(handles=handles, loc="upper left", ncol=len(handles), frameon=False,
                   bbox_to_anchor=(0.0, 1.0), fontsize=NOTE_PT, columnspacing=1.6,
                   handletextpad=0.5, borderaxespad=0)
        after = _s10_panel_a(fig, size, free, slots, drawn, draft, 0.30)
        after = _s10_panel_bd(fig, size, free, slots, drawn, draft, after + 0.06)
        after = _s10_panel_c(fig, size, free, slots, drawn, draft, after + 0.06)
        return _s10_panel_e(fig, size, free, slots, drawn, draft, after + 0.06, note)

    save(_fit(build), str(path))


# ------------------------------------------------------------------------------------ Figure 7
# The conversational accuracy-speed frontiers (results/digests/conversational_frontier_digest.json,
# digest key "frontier"). Panel a is the reference prior, panel b the 5-gram. Each rule's curve joins its
# measured thresholds in order and stops at the first and last of them: nothing is drawn beyond a measured
# point. The reference prior's block is merged into the digest after its GPU session; until then panel a
# says pending. Its first-character curves for the language prior and the prior as accelerator are read
# from the frontier digest's curves under FIRST_CHARACTER_PRIOR, the prior name a first-character run of
# those two rules is merged under; until that block exists panel a says that part is pending.
F7_RULES = ("P0", "P1", "P2v", "P3v", "P4v", "P6v")
PLUM = "#8E3B8E"
OCHRE = "#9A6B00"
# Six rules on one panel: colour and marker both differ for every pair, every colour keeps 3:1 against
# white and every pair is at least 17 apart in CIEDE2000 (tests/test_make_r2_figures.py). Neural only keeps
# the decoder's blue, the language prior the prior's vermilion and the accelerator the charcoal of Figure 5.
F7_STYLE = {
    "P0": dict(color=KEY, marker="o", ms=2.6),
    "P1": dict(color=ACCENT3, marker="s", ms=2.4),
    "P2v": dict(color=ACCENT2, marker="^", ms=2.9),
    "P3v": dict(color=INK, marker="D", ms=2.2),
    "P4v": dict(color=PLUM, marker="v", ms=2.9),
    "P6v": dict(color=OCHRE, marker="h", ms=2.8),
}
# The first-character projection is drawn for the language prior and the accelerator only: with every rule's
# dashed curve the cluster at 55 to 90 flashes no longer reads (all rules are in Table S52), and neural-only
# stopping reads no prior, so its two curves are the same.
F7_FIRST_CHARACTER_RULES = ("P1", "P3v")
# An emitted-context point is drawn (a cross) only where it moves off its correct-prefix point by at least
# this much in accuracy (points) or in flashes; nearer than that the cross would sit on the hollow marker,
# and the note says that those rules moved by less.
F7_EMITTED_VISIBLE = 0.5


def f7_emitted_shown(node) -> bool:
    """Whether a rule's emitted-context transferred point is drawn beside its correct-prefix point."""
    if not node.get("emitted"):
        return False
    dx = node["emitted"]["flashes_per_attempt"]["estimate"] - node["correct_prefix"]["flashes_per_attempt"]["estimate"]
    dy = 100 * (node["emitted"]["accuracy_per_attempt"]["estimate"]
                - node["correct_prefix"]["accuracy_per_attempt"]["estimate"])
    return abs(dx) >= F7_EMITTED_VISIBLE or abs(dy) >= F7_EMITTED_VISIBLE
FIRST_CHARACTER_PRIOR = f"{REFERENCE_PRIOR} (first-character)"
# The same frontier replayed with the emitted text left in the context after a cap failure is merged under the
# prior's name plus this suffix; panel b draws it dashed beside the correct-prefix frontier (both reported, neither
# primary). Panel a keeps its design: dashed there is the first-character projection.
EMITTED_SUFFIX = " (emitted context)"
F7_PANELS = (("a", REFERENCE_PRIOR), ("b", "ngram5_kn"))
F7_AXES = dict(width=2.85, height=2.30, lefts=(0.50, 3.95))


def _f7_has(frontier: dict, prior: str) -> bool:
    return prior in (frontier.get("curves") or {}) and prior in (frontier.get("priors") or [])


def _f7_projection(frontier: dict, prior: str) -> str:
    if prior == "ngram5_kn":
        return "character-level, no projection"
    meta = ((frontier.get("settings") or {}).get(prior) or {}).get("prior_meta") or {}
    return "word-boundary projection" if meta.get("word_boundary_aware") else "first-character projection"


def _f7_limits(frontier: dict) -> tuple:
    """Shared axis limits over everything drawn on either panel, rounded outwards to 10 flashes and
    5 points of accuracy."""
    xs, ys = [], []
    for prior in [REFERENCE_PRIOR, "ngram5_kn", FIRST_CHARACTER_PRIOR, "ngram5_kn" + EMITTED_SUFFIX]:
        for rows in (frontier.get("curves") or {}).get(prior, {}).values():
            xs += [row["flashes_per_attempt"] for row in rows]
            ys += [100 * row["accuracy_per_attempt"] for row in rows]
        for node in (frontier.get("transferred_points") or {}).get(prior, {}).values():
            for mode in ("correct_prefix", "emitted"):
                if node.get(mode):
                    xs.append(node[mode]["flashes_per_attempt"]["estimate"])
                    ys.append(100 * node[mode]["accuracy_per_attempt"]["estimate"])
    return ((10 * math.floor(min(xs) / 10), 10 * math.ceil(max(xs) / 10)),
            (5 * math.floor((min(ys) - 2) / 5), 5 * math.ceil((max(ys) + 2) / 5)))


def _f7_frame(ax, xlim, ylim, first):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel("Flashes per attempt")
    ax.set_ylabel("Accuracy per attempt (%)" if first else "")
    _grid(ax)


def _f7_emitted_block(frontier, prior, letter):
    """The emitted-context frontier drawn beside a prior's correct-prefix one (panel b only), or None."""
    key = prior + EMITTED_SUFFIX
    if letter != "b" or key not in (frontier.get("priors") or []) or key not in (frontier.get("curves") or {}):
        return None
    return key


def _f7_prior(ax, frontier, prior, letter):
    """One prior's curves (both contexts where the digest holds both), transferred points, emitted-context
    points and targets."""
    curves = frontier["curves"][prior]
    for rule in F7_RULES:
        style, rows = F7_STYLE[rule], curves[rule]
        line, = ax.plot([row["flashes_per_attempt"] for row in rows],
                        [100 * row["accuracy_per_attempt"] for row in rows],
                        color=style["color"], ls="-", lw=0.9, marker=style["marker"], ms=style["ms"],
                        mfc=style["color"], mec="white", mew=0.3, zorder=3, solid_capstyle="round")
        line.set_gid(f"f7-{letter}-curve-{rule}")
    emitted_key = _f7_emitted_block(frontier, prior, letter)
    if emitted_key:
        for rule in F7_RULES:
            rows = frontier["curves"][emitted_key].get(rule)
            if not rows:
                continue
            line, = ax.plot([row["flashes_per_attempt"] for row in rows],
                            [100 * row["accuracy_per_attempt"] for row in rows],
                            color=F7_STYLE[rule]["color"], ls="--", lw=0.8, zorder=2)
            line.set_gid(f"f7-{letter}-emitted-curve-{rule}")
    points = (frontier.get("transferred_points") or {}).get(prior, {})
    for rule in F7_RULES:
        node = points.get(rule)
        if not node:
            continue
        style = F7_STYLE[rule]
        correct = (node["correct_prefix"]["flashes_per_attempt"]["estimate"],
                   100 * node["correct_prefix"]["accuracy_per_attempt"]["estimate"])
        hollow, = ax.plot([correct[0]], [correct[1]], ls="", marker=style["marker"], ms=style["ms"] + 2.8,
                          mfc="none", mec=style["color"], mew=0.9, zorder=6)
        hollow.set_gid(f"f7-{letter}-transferred-correct_prefix-{rule}")
        # panel a has no emitted-context frontier, so every rule's emitted-context point is overlaid there
        if (letter == "a" and node.get("emitted")) or f7_emitted_shown(node):
            emitted = (node["emitted"]["flashes_per_attempt"]["estimate"],
                       100 * node["emitted"]["accuracy_per_attempt"]["estimate"])
            cross, = ax.plot([emitted[0]], [emitted[1]], ls="", marker="x", ms=4.0, mec=style["color"],
                             mew=0.9, zorder=7)
            cross.set_gid(f"f7-{letter}-transferred-emitted-{rule}")
            if abs(emitted[1] - correct[1]) >= 1.0:
                ax.annotate("", xy=emitted, xytext=correct, zorder=5,
                            arrowprops=dict(arrowstyle="-|>", lw=0.6, color=style["color"], shrinkA=4,
                                            shrinkB=3, mutation_scale=5))
    targets = frontier["targets"][prior]
    flashes = targets["P1_flashes_per_attempt"]["estimate"]
    accuracy = 100 * targets["P0_accuracy_per_attempt"]["estimate"]
    guide = ax.axvline(flashes, color=MUTED, lw=0.6, ls=(0, (1, 1.6)), zorder=1)
    guide.set_gid(f"f7-{letter}-target-flashes")
    guide = ax.axhline(accuracy, color=MUTED, lw=0.6, ls=(0, (1, 1.6)), zorder=1)
    guide.set_gid(f"f7-{letter}-target-accuracy")
    if emitted_key:
        # the emitted context's own targets, drawn only where they would not sit on the correct-prefix lines
        other = frontier["targets"][emitted_key]
        x_other = other["P1_flashes_per_attempt"]["estimate"]
        y_other = 100 * other["P0_accuracy_per_attempt"]["estimate"]
        if abs(x_other - flashes) >= F7_EMITTED_VISIBLE:
            ax.axvline(x_other, color=MUTED, lw=0.6, ls=(0, (1, 1.6)), zorder=1).set_gid(
                f"f7-{letter}-emitted-target-flashes")
        if abs(y_other - accuracy) >= F7_EMITTED_VISIBLE:
            ax.axhline(y_other, color=MUTED, lw=0.6, ls=(0, (1, 1.6)), zorder=1).set_gid(
                f"f7-{letter}-emitted-target-accuracy")
    rows = curves["P1"]
    for row, offset, ha, va in ((rows[0], (4, -2), "left", "top"), (rows[-1], (0, 5), "center", "bottom")):
        ax.annotate(f"τ = {row['tau']:.2f}", (row["flashes_per_attempt"], 100 * row["accuracy_per_attempt"]),
                    xytext=offset, textcoords="offset points", fontsize=NOTE_PT, color=ACCENT3, ha=ha, va=va,
                    zorder=8, bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none"))


@_styled
def figure7(digests: dict, path) -> None:
    """Figure 7, the conversational accuracy-speed frontiers (two panels)."""
    frontier = digests["frontier"]
    xlim, ylim = _f7_limits(frontier)
    # the caption (context modes, the language prior's loss under the emitted text, the targets) is the
    # manuscript legend's; the art carries the titles, the threshold labels and the key
    both = _f7_emitted_block(frontier, "ngram5_kn", "b") is not None
    first_block = (frontier.get("curves") or {}).get(FIRST_CHARACTER_PRIOR) or {}

    def build(fig, size):
        # the caption is the manuscript legend's; the art keeps the titles, labels and the key
        top = 0.48
        width, height, lefts = F7_AXES["width"], F7_AXES["height"], F7_AXES["lefts"]
        for index, (letter, prior) in enumerate(F7_PANELS):
            ax = _axes_in(fig, size, lefts[index], top, width, height)
            ax.set_gid(f"f7-{letter}")
            _f7_frame(ax, xlim, ylim, index == 0)
            _letter(fig, size, lefts[index] - 0.48, top - 0.30, letter)
            name = PRIOR_NAME[prior].replace("KN", "Kneser-Ney (KN)")
            if _f7_has(frontier, prior):
                if prior != "ngram5_kn" and first_block and _f7_projection(frontier, prior) == "word-boundary projection":
                    title = (f"Reference prior ({name.replace(' prior', '')}): word-boundary (solid)\n"
                             "and first-character (dashed) projections")
                elif prior != "ngram5_kn":
                    title = f"{name}, {_f7_projection(frontier, prior)}"
                else:
                    title = f"{name}, both contexts" if both else name
                ax.set_title(title, loc="left", fontsize=LABEL_PT, fontweight="bold")
                _f7_prior(ax, frontier, prior, letter)
            else:
                ax.set_title(name, loc="left", fontsize=LABEL_PT, fontweight="bold")
                pending = ax.text(0.5, 0.5, f"{name}: pending\n(word-boundary scores of the correct\n"
                                  "prefixes that end in a space)", transform=ax.transAxes, ha="center",
                                  va="center", fontsize=NOTE_PT, style="italic", color=MUTED)
                pending.set_gid(f"f7-{letter}-pending")
            if prior == REFERENCE_PRIOR and _f7_has(frontier, prior) \
                    and _f7_projection(frontier, prior) == "word-boundary projection":
                first = (frontier.get("curves") or {}).get(FIRST_CHARACTER_PRIOR) or {}
                for rule in F7_FIRST_CHARACTER_RULES:
                    rows = first.get(rule)
                    if rows:
                        line, = ax.plot([row["flashes_per_attempt"] for row in rows],
                                        [100 * row["accuracy_per_attempt"] for row in rows],
                                        color=F7_STYLE[rule]["color"], ls="--", lw=0.8, zorder=2)
                        line.set_gid(f"f7-a-first-character-{rule}")
                    node = (((frontier.get("transferred_points") or {}).get(FIRST_CHARACTER_PRIOR) or {})
                            .get(rule) or {}).get("correct_prefix")
                    if rows and node:
                        # the rule at its copy-spelling thresholds under the first-character projection
                        style = F7_STYLE[rule]
                        mark, = ax.plot([node["flashes_per_attempt"]["estimate"]],
                                        [100 * node["accuracy_per_attempt"]["estimate"]], ls="",
                                        marker=style["marker"], ms=style["ms"] + 2.8, mfc="none",
                                        mec=style["color"], mew=0.9, zorder=6)
                        mark.set_gid(f"f7-a-first-character-transferred-{rule}")
                if not all(first.get(rule) for rule in F7_FIRST_CHARACTER_RULES):
                    pending = ax.text(0.98, 0.03, "First-character projection: pending", transform=ax.transAxes,
                                      ha="right", va="bottom", fontsize=NOTE_PT, style="italic", color=MUTED)
                    pending.set_gid("f7-a-first-character-pending")
        handles = [Line2D([], [], color=F7_STYLE[r]["color"], ls="-", lw=0.9, marker=F7_STYLE[r]["marker"],
                          ms=F7_STYLE[r]["ms"] + 0.8, mfc=F7_STYLE[r]["color"], mec="white", mew=0.3,
                          label=RULE_NAME[r]) for r in F7_RULES]
        markers = [
            Line2D([], [], ls="", marker="o", ms=5.0, mfc="none", mec=MUTED, mew=0.9,
                   label="Copy-spelling thresholds, correct prefix"),
            Line2D([], [], ls="", marker="x", ms=4.0, mec=MUTED, mew=0.9,
                   label="Same thresholds, emitted text as context"),
        ]
        if both:
            # three columns of four: rules, then rules and markers, then the line styles
            handles += markers + [
                Line2D([], [], color=MUTED, ls="-", lw=0.9, label="Correct prefix after a cap failure"),
                Line2D([], [], color=MUTED, ls="--", lw=0.8, label="Emitted text after a cap failure, panel b"),
                Line2D([], [], color=MUTED, ls="--", lw=0.8, label="First-character projection, panel a"),
                Line2D([], [], color=MUTED, ls=(0, (1, 1.6)), lw=0.6, label="Targets of readouts (a) and (b)"),
            ]
        else:
            handles += markers + [
                Line2D([], [], color=MUTED, ls="--", lw=0.8, label="First-character projection (panel a)"),
                Line2D([], [], color=MUTED, ls=(0, (1, 1.6)), lw=0.6, label="Targets of readouts (a) and (b)"),
            ]
        legend_top = top + height + 0.42
        fig.legend(handles=handles, loc="upper left", ncol=3, frameon=False, fontsize=NOTE_PT,
                   bbox_to_anchor=(lefts[0] / size[0], 1 - legend_top / size[1]), borderaxespad=0,
                   handletextpad=0.5, columnspacing=1.2, labelspacing=0.45)
        rows = math.ceil(len(handles) / 3)
        return legend_top + 0.155 * rows + 0.04

    save(_fit(build), str(path))


# ------------------------------------------------------------------------------------ S11
# Figure S11 (file eFigure11), the temporal NCF early-warning test (results/digests/
# ncf_early_warning_digest.json, digest key "early_warning"). A warning policy hands an attempt of
# language-prior stopping to neural-only stopping; its threshold sweep runs from no warning (language-prior
# stopping at its own threshold) to every attempt handed off. The digest holds those two ends and each arm's
# reading at the target speed (the mean flashes of the prior as accelerator, neural fallback), not the sweep
# between them, so only those points are drawn. Panel b, the conversational primary, says pending until the
# digest's primary block exists, and so does its row in panel c.
S11_CELLS = (("true", REFERENCE_PRIOR), ("true", "ngram5_kn"), ("permuted", REFERENCE_PRIOR),
             ("permuted", "ngram5_kn"))
S11_CONTEXT_NAME = {"true": "Correct context", "permuted": "Permuted context"}
S11_ARMS = ("baseline", "ncf", "divergence")
S11_STYLE = {
    "baseline": dict(color=LEARNED, marker="o", filled=True, label="Baseline warning policy"),
    "ncf": dict(color=LEARNED, marker="o", filled=False, label="NCF warning policy"),
    "divergence": dict(color=LEARNED, marker="^", filled=False, label="Divergence warning policy"),
    "P3v": dict(color=INK, marker="D", filled=True, label=RULE_NAME["P3v"] + ", sets the target speed"),
    "P2v-at-target": dict(color=ACCENT2, marker="^", filled=False,
                          label=RULE_NAME["P2v"] + ", read at the target speed"),
    "P1-at-target": dict(color=ACCENT3, marker="s", filled=False,
                         label=RULE_NAME["P1"] + ", read at the target speed"),
    "P1": dict(color=ACCENT3, marker="s", filled=True, label="No warning: language-prior stopping alone"),
    "handoff_all": dict(color=KEY, marker="o", filled=False,
                        label="Every attempt handed to neural-only stopping"),
}
# Left to right at the target speed: the three simple rules, then the three warning policies.
S11_AT_TARGET = ("P3v", "P2v-at-target", "P1-at-target", "baseline", "ncf", "divergence")
S11_DODGE_PT = 3.4
S11_SIZE = 3.4


def _s11_key(context: str, prior: str) -> str:
    return f"{context}-{'reference' if prior == REFERENCE_PRIOR else 'ngram'}"


def _s11_mark(fig, ax, gid, x, y, style, dodge=0.0, interval=None):
    """One point (and its vertical 95% CI), moved sideways by `dodge` points on the page only: the data
    coordinates stay the digest's own."""
    from matplotlib.transforms import ScaledTranslation

    shift = ax.transData + ScaledTranslation(dodge / 72, 0, fig.dpi_scale_trans)
    filled = style["filled"]
    size = S11_SIZE * MARKER_AREA_SCALE.get(style["marker"], 1.0)
    point, = ax.plot([x], [y], ls="", marker=style["marker"], ms=size if filled else size - 0.6,
                     mfc=style["color"] if filled else "white", mec="white" if filled else style["color"],
                     mew=FILLED_EDGE if filled else OPEN_EDGE, transform=shift, zorder=5 if filled else 6)
    point.set_gid(gid)
    if interval is not None:
        bar, = ax.plot([x, x], list(interval), color=style["color"], lw=0.7, transform=shift, zorder=4)
        bar.set_gid(f"{gid}-ci")
    return [y] + (list(interval) if interval else [])


S11_SWEEP_STYLE = {"baseline": "-", "ncf": "--", "divergence": ":"}


def _s11_cell(fig, ax, cell, key):
    """The points a setting holds on the speed-accuracy plane, and each policy's full warning-threshold sweep
    where the digest holds it (the readings at the target speed then sit on their sweeps, not moved sideways);
    returns every y drawn."""
    target = cell["target"]["mean_flashes"]["estimate"]
    seen = []
    swept = all(cell["arms"][arm].get("sweep") for arm in S11_ARMS)
    if swept:
        for arm in S11_ARMS:
            sweep = cell["arms"][arm]["sweep"]
            line, = ax.plot(list(sweep["mean_flashes"]), [100 * a for a in sweep["accuracy"]], color=LEARNED,
                            ls=S11_SWEEP_STYLE[arm], lw=0.7, zorder=3)
            line.set_gid(f"s11-{key}-sweep-{arm}")
            seen += [100 * a for a in sweep["accuracy"]]
    for name in ("P1", "handoff_all"):
        ref = cell["references"][name]
        seen += _s11_mark(fig, ax, f"s11-{key}-{name}", ref["mean_flashes"]["estimate"],
                          100 * ref["accuracy"]["estimate"], S11_STYLE[name])
    ax.axvline(target, color=MUTED, lw=0.6, ls=(0, (1, 1.6)), zorder=1)
    offsets = {name: (i - (len(S11_AT_TARGET) - 1) / 2) * S11_DODGE_PT for i, name in enumerate(S11_AT_TARGET)}
    ref = cell["references"]["P3v"]
    seen += _s11_mark(fig, ax, f"s11-{key}-P3v", ref["mean_flashes"]["estimate"], 100 * ref["accuracy"]["estimate"],
                      S11_STYLE["P3v"], offsets["P3v"])
    for rule in ("P2v", "P1"):
        node = cell["simple_rules_at_target"][rule]["accuracy"]
        seen += _s11_mark(fig, ax, f"s11-{key}-{rule}-at-target", target, 100 * node["estimate"],
                          S11_STYLE[f"{rule}-at-target"], offsets[f"{rule}-at-target"])
    for arm in S11_ARMS:
        # point estimates only: the participant-level intervals would hide that the policies are compared on
        # the same attempts; panel c gives the paired differences with their intervals
        node = cell["arms"][arm]["accuracy"]
        seen += _s11_mark(fig, ax, f"s11-{key}-{arm}", target, 100 * node["estimate"], S11_STYLE[arm],
                          0.0 if swept else offsets[arm])
    return seen


S11_MIN_SPAN = 4.0  # percentage points: a panel's vertical range never shrinks below this


def _s11_frame(ax, seen, xlim, xlabel, ylabel):
    low, high = min(seen), max(seen)
    if high - low < S11_MIN_SPAN:
        middle = (low + high) / 2
        low, high = middle - S11_MIN_SPAN / 2, middle + S11_MIN_SPAN / 2
    pad = 0.08 * (high - low)
    ax.set_ylim(low - pad, high + pad)
    ax.set_xlim(*xlim)
    ax.xaxis.set_major_locator(plt.MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
    ax.yaxis.set_major_locator(plt.MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
    ax.set_xlabel("Flashes per attempt" if xlabel else "")
    ax.set_ylabel("Accuracy per attempt (%)" if ylabel else "")
    _grid(ax)


def _s11_xlim(cells) -> tuple:
    xs = []
    for cell in cells:
        xs += [cell["references"][name]["mean_flashes"]["estimate"] for name in ("P1", "handoff_all", "P3v")]
    return 10 * math.floor(min(xs) / 10) - 2, 10 * math.ceil(max(xs) / 10) + 2


def _s11_forest(fig, size, early, left, top, width, height, labels):
    """Panel c: the paired differences at the target speed, one row per setting (the primary last)."""
    cs = early["secondary"]["copy_spelling"]
    rows = [(_s11_key(c, p), cs[c][p]) for c, p in S11_CELLS]
    primary = early.get("primary")
    rows.append(("primary", primary["setting"] if primary else None))
    n = len(rows)
    ys = {key: n - 1 - i for i, (key, _) in enumerate(rows)}
    columns = (("ncf_minus_baseline", "NCF minus baseline policy"),
               ("divergence_minus_baseline", "Divergence minus baseline policy"),
               ("minus_best", "Each policy minus the best simple rule"))
    gap = 0.22
    for index, (column, title) in enumerate(columns):
        ax = _axes_in(fig, size, left + index * (width + gap), top, width, height)
        ax.set_gid(f"s11-c-{column}")
        seen = []
        for key, cell in rows:
            if cell is None:
                continue
            if column == "minus_best":
                for arm, dy in (("baseline", 0.14), ("ncf", -0.14)):
                    node = cell["arms"][arm].get("minus_best_simple_rule_accuracy")
                    if not node or node.get("estimate") is None:
                        continue
                    seen += _s11_hmark(ax, f"s11-c-minus_best-{arm}-{key}", node, ys[key] + dy, S11_STYLE[arm])
            else:
                node = cell["contrasts"][column]["accuracy"]
                seen += _s11_hmark(ax, f"s11-c-{column}-{key}", node, ys[key],
                                   S11_STYLE["ncf" if column.startswith("ncf") else "divergence"])
        low, high = min(seen + [0.0]), max(seen + [0.0])
        pad = 0.08 * (high - low)
        ax.set_xlim(low - pad, high + pad)
        ax.set_ylim(-0.6, n - 0.4)
        ax.axvline(0, color=MUTED, lw=0.7, ls=(0, (3, 2)), zorder=1)
        ax.xaxis.set_major_locator(plt.MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
        ax.set_yticks([ys[key] for key, _ in rows])
        ax.set_yticklabels(labels if index == 0 else [])
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        _grid(ax, "x")
        ax.set_xlabel("Accuracy, percentage points")
        ax.set_title(title, loc="left", fontsize=NOTE_PT, fontweight="bold", pad=3.0)
        if primary is None and index == 0:
            pending = ax.text(0.03, ys["primary"], "pending", transform=ax.get_yaxis_transform(), ha="left",
                              va="center", fontsize=NOTE_PT, style="italic", color=MUTED)
            pending.set_gid("s11-c-pending")


def _s11_hmark(ax, gid, node, y, style):
    """A horizontal 95% CI and its point, in percentage points."""
    x, low, high = (100 * node[k] for k in ("estimate", "ci_low", "ci_high"))
    bar, = ax.plot([low, high], [y, y], color=style["color"], lw=0.7, zorder=3)
    bar.set_gid(f"{gid}-ci")
    filled = style["filled"]
    size = S11_SIZE * MARKER_AREA_SCALE.get(style["marker"], 1.0)
    point, = ax.plot([x], [y], ls="", marker=style["marker"], ms=size if filled else size - 0.6,
                     mfc=style["color"] if filled else "white", mec="white" if filled else style["color"],
                     mew=FILLED_EDGE if filled else OPEN_EDGE, zorder=4)
    point.set_gid(gid)
    return [low, high]


@_styled
def figure_s11(digests: dict, path) -> None:
    """Figure S11, the temporal NCF early-warning readings (three panels)."""
    early = digests["early_warning"]
    cs = early["secondary"]["copy_spelling"]
    primary = early.get("primary")
    cells = [cs[c][p] for c, p in S11_CELLS] + ([primary["setting"]] if primary else [])
    xlim = _s11_xlim(cells)
    # the caption (what each panel shows of the sweeps, the sideways spread, the intervals) is the Supplement
    # legend's; the art carries the titles, labels and the key

    def build(fig, size):
        col_lefts, width, height = (0.62, 2.45), 1.52, 1.22
        top0 = 0.56
        row_tops = (top0, top0 + height + 0.52)
        _letter(fig, size, 0.0, 0.02, "a")
        fig.text(0.24 / size[0], 1 - 0.04 / size[1], "Copy-spelling", fontsize=LABEL_PT, fontweight="bold",
                 color=INK, ha="left", va="top")
        for c, prior in enumerate((REFERENCE_PRIOR, "ngram5_kn")):
            name = PRIOR_NAME[prior].replace("KN", "Kneser-Ney (KN)")
            fig.text((col_lefts[c]) / size[0], 1 - (top0 - 0.22) / size[1], name, fontsize=NOTE_PT,
                     fontweight="bold", color=INK, ha="left", va="bottom")
        for r, context in enumerate(("true", "permuted")):
            for c, prior in enumerate((REFERENCE_PRIOR, "ngram5_kn")):
                ax = _axes_in(fig, size, col_lefts[c], row_tops[r], width, height)
                key = _s11_key(context, prior)
                ax.set_gid(f"s11-a-{key}")
                seen = _s11_cell(fig, ax, cs[context][prior], key)
                _s11_frame(ax, seen, xlim, r == 1, c == 0)
                ax.set_title(S11_CONTEXT_NAME[context], loc="left", fontsize=NOTE_PT, pad=2.0)
        left_b = 4.92
        _letter(fig, size, left_b - 0.52, 0.02, "b")
        fig.text((left_b - 0.28) / size[0], 1 - 0.04 / size[1], "Conversational primary", fontsize=LABEL_PT,
                 fontweight="bold", color=INK, ha="left", va="top")
        ax = _axes_in(fig, size, left_b, row_tops[0], width, height)
        ax.set_gid("s11-b")
        if primary:
            projection = EW_PROJECTION_NAME.get(((early.get("projection_used") or {}).get("primary") or {})
                                                .get("projection"), "projection not recorded")
            seen = _s11_cell(fig, ax, primary["setting"], "primary")
            _s11_frame(ax, seen, xlim, True, False)
            ax.set_title(f"{PRIOR_NAME[REFERENCE_PRIOR]}, {projection}", loc="left", fontsize=NOTE_PT, pad=2.0)
        else:
            ax.set_xlim(*xlim)
            ax.set_yticks([])
            ax.set_xlabel("Flashes per attempt")
            _grid(ax, "x")
            pending = ax.text(0.5, 0.5, "Pending: simulated conversational\nspelling, "
                              f"{PRIOR_NAME[REFERENCE_PRIOR]}", transform=ax.transAxes, ha="center",
                              va="center", fontsize=NOTE_PT, style="italic", color=MUTED)
            pending.set_gid("s11-b-pending")
        handles = []
        for name in ("P1", "handoff_all", "P3v", "P2v-at-target", "P1-at-target", "baseline", "ncf", "divergence"):
            style = S11_STYLE[name]
            size_ = S11_SIZE * MARKER_AREA_SCALE.get(style["marker"], 1.0)
            handles.append(Line2D([], [], ls="", marker=style["marker"], ms=size_,
                                  mfc=style["color"] if style["filled"] else "white",
                                  mec="white" if style["filled"] else style["color"],
                                  mew=FILLED_EDGE if style["filled"] else OPEN_EDGE,
                                  label=textwrap.fill(style["label"], 40)))
        if primary and all(primary["setting"]["arms"][arm].get("sweep") for arm in S11_ARMS):
            handles.append(Line2D([], [], color=LEARNED, lw=0.7,
                                  label="Full sweep of each policy (panel b)"))
        fig.legend(handles=handles, loc="upper left", ncol=1, frameon=False, fontsize=NOTE_PT,
                   bbox_to_anchor=((left_b - 0.30) / size[0], 1 - (row_tops[1] - 0.12) / size[1]),
                   borderaxespad=0, handletextpad=0.4, labelspacing=0.35)
        top_c = row_tops[1] + height + 0.80
        _letter(fig, size, 0.0, top_c - 0.36, "c")
        fig.text(0.24 / size[0], 1 - (top_c - 0.34) / size[1], "Paired differences at the target speed",
                 fontsize=LABEL_PT, fontweight="bold", color=INK, ha="left", va="top")
        labels = [f"{PRIOR_NAME[p]}, {S11_CONTEXT_NAME[c].lower()}" for c, p in S11_CELLS] + ["Conversational primary"]
        height_c = 0.26 * len(labels)
        _s11_forest(fig, size, early, 1.78, top_c, 1.46, height_c, labels)
        # the caption is the Supplement legend's; the art keeps the titles, labels and the key
        return top_c + height_c + 0.42

    save(_fit(build), str(path))


# ----------------------------------------------------------------------------------- S12
S12_PANELS = (("all", "All selections"), ("static", "Static collection"), ("dynamic", "Dynamic stopping"))


@_styled
def figure_s12(digests: dict, path) -> None:
    """Figure S12: reliability of the SWLDA posterior against the target character, before and after the held-out
    temperature, with the number of selections in each bin."""
    cells = digests["reconstruction"]["by_decoder"]["swlda8"]["calibration"]

    def build(fig, size):
        left0, width, gap, height, top = 0.62, 1.82, 0.40, 1.82, 0.42
        bottom = top
        for index, (collection, name) in enumerate(S12_PANELS):
            left = left0 + index * (width + gap)
            ax = _axes_in(fig, size, left, top, width, height)
            ax.plot([0, 1], [0, 1], color=MUTED, lw=0.7, ls=(0, (3, 2)), zorder=1)
            for kind, color, marker in (("raw", MUTED, "o"), ("scaled", KEY, "D")):
                bins = [b for b in cells[collection]["reliability"][kind] if b["n"]]
                x = [b["mean_confidence"] for b in bins]
                y = [b["accuracy"] for b in bins]
                line, = ax.plot(x, y, color=color, lw=0.9, zorder=2)
                line.set_gid(f"s12-{collection}-{kind}")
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


# ----------------------------------------------------------------------------------- S13
S13_PANELS = (("prior_share", "Prior share, %"), ("rescue", "Phantom agreement, %"), ("capture", "Prior capture, %"))
S13_GROUPS = (("high", "High agreement"), ("low", "Low agreement"), ("difference", "Difference, points"))
S13_EVIDENCE = (("archived", "Archived online choices, nothing rebuilt"), ("swlda8_choices", "SWLDA's choices, read in the same way"),
                ("swlda8", "SWLDA's posterior"))
S13_MARK = {"archived": dict(marker="D", ms=4.4, open=True), "swlda8_choices": dict(marker="s", ms=4.2, open=True), "swlda8": dict(marker="D", ms=4.4, open=False)}
S13_DECODER = {"swlda8": "SWLDA, 8 channels", "swlda16": "SWLDA, 16 channels", "logistic": "Logistic", "xdawn_riemann": "xDAWN-Riemannian",
               "eegnet": "EEGNet-8,2", "pool": "Pool of these three"}


def s13_shares(archived: dict) -> dict:
    """(group, evidence) -> prior share in percent with its interval; the difference of the groups in points."""
    r = archived["result"]
    out = {(g, e): r["groups"][f"static_{g}"]["evidence"][e]["prior_share"] for g in ("high", "low") for e, _ in S13_EVIDENCE}
    return {**out, **{("difference", e): r["low_minus_high"]["swlda8"]["evidence"][e]["prior_share"] for e, _ in S13_EVIDENCE}}


@_styled
def figure_s13(digests: dict, path) -> None:
    """Figure S13: prior influence against neural accuracy as the high-agreement sessions lose flashes, with the
    low-agreement sessions at full length; prior share when the archived online choice is the only neural evidence; and
    the two rates in 30 rebuilt spellers, read at the accuracy of the archived choices."""
    main = digests["evidence_matched"]["result"]["main"]
    archived = digests["archived_choice"]

    def build(fig, size):
        left0, width, gap, height, top = 0.62, 1.82, 0.40, 1.82, 0.42
        x = [100 * v for v in main["curve"]["accuracy"]]
        for index, (outcome, label) in enumerate(S13_PANELS):
            left = left0 + index * (width + gap)
            ax = _axes_in(fig, size, left, top, width, height)
            y = [100 * v for v in main["curve"][outcome]]
            low = [100 * b["ci_low"] for b in main["curve_ci"][outcome]]
            high = [100 * b["ci_high"] for b in main["curve_ci"][outcome]]
            ax.fill_between(x, low, high, color=MUTED, alpha=0.18, lw=0, zorder=1)
            line, = ax.plot(x, y, color=MUTED, lw=0.9, marker="o", ms=2.6, zorder=2)
            line.set_gid(f"s13-{outcome}-curve")
            ax.plot([x[-1]], [y[-1]], ls="", marker="s", ms=4.6, mfc="white", mec=MUTED, mew=0.9, zorder=3)
            point = main["outcomes"][outcome]["low"]
            px, py = 100 * main["target"], 100 * point["estimate"]
            across = main["low_ci"]["accuracy"]
            ax.errorbar([px], [py], xerr=[[px - 100 * across["ci_low"]], [100 * across["ci_high"] - px]],
                        yerr=[[py - 100 * point["ci_low"]], [100 * point["ci_high"] - py]], color=KEY, lw=0.9, marker="D",
                        ms=4.4, zorder=4).lines[0].set_gid(f"s13-{outcome}-low")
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
        shares = s13_shares(archived)
        for y, (group, _) in enumerate(S13_GROUPS):
            color = {"high": MUTED, "low": KEY, "difference": INK}[group]
            for shift, (evidence, _) in zip((-0.24, 0.0, 0.24), S13_EVIDENCE):
                v, mark = shares[group, evidence], S13_MARK[evidence]
                ax.errorbar([v["estimate"]], [y + shift], xerr=[[v["estimate"] - v["ci_low"]], [v["ci_high"] - v["estimate"]]], color=color, lw=0.9,
                            marker=mark["marker"], ms=mark["ms"], mfc="white" if mark["open"] else color, mec=color, mew=0.9,
                            zorder=3).lines[0].set_gid(f"s13-archived-{group}-{evidence}")
        ax.set_ylim(2.55, -0.55)
        ax.set_yticks(range(3), [name for _, name in S13_GROUPS])
        ax.set_xlim(0, 25)
        ax.set_xlabel("Prior share, %; difference in points", fontsize=LABEL_PT)
        ax.set_title("With and without a rebuilt decoder", loc="left", fontsize=LABEL_PT, fontweight="bold")
        _grid(ax, "x")
        _letter(fig, size, left0 - 0.5, row - 0.40, "d")

        priors = archived["result"]["priors"]["values"].values()
        left = left0 + 2 * (width + gap)
        ax = _axes_in(fig, size, left, row, low_height, low_height)
        points = {e: [v[e]["prior_share"] for v in priors] for e, _ in S13_EVIDENCE}
        end = 5 * math.ceil(max(map(max, points.values())) / 5)
        ax.plot([0, end], [0, end], color=MUTED, lw=0.7, ls=(0, (3, 2)), zorder=1)
        for evidence in ("swlda8", "swlda8_choices"):
            line, = ax.plot(points["archived"], points[evidence], ls="", marker=S13_MARK[evidence]["marker"], ms=3.4, mec=KEY, mew=0.7, zorder=3,
                            mfc="white" if S13_MARK[evidence]["open"] else KEY)
            line.set_gid(f"s13-archived-priors-{evidence}")
        ax.set_xlim(0, end)
        ax.set_ylim(0, end)
        ax.set_xlabel("Prior share, archived choices, %", fontsize=LABEL_PT)
        ax.set_ylabel("Prior share, SWLDA, %", fontsize=LABEL_PT)
        ax.set_title("Each language model", loc="left", fontsize=LABEL_PT, fontweight="bold")
        _grid(ax)
        _letter(fig, size, left - 0.42, row - 0.40, "e")

        legend_top = row + low_height + 0.52
        handles = [Line2D([0], [0], color=INK, lw=0.9, marker=S13_MARK[e]["marker"], ms=S13_MARK[e]["ms"], mfc="white" if S13_MARK[e]["open"] else INK, label=name)
                   for e, name in S13_EVIDENCE]
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(left0 / size[0], 1 - (legend_top - 0.1) / size[1]),
                   ncol=3, frameon=False, fontsize=NOTE_PT, handlelength=1.8, columnspacing=1.4)

        row, wide = legend_top + 0.62, 2.18
        read = archived["result"]["at_archived_accuracy"]["without_online_model"]
        at = read["archived_accuracy"]["estimate"]
        for index, (outcome, label) in enumerate(S13_PANELS[1:]):
            left = left0 + index * (wide + 0.42)
            ax = _axes_in(fig, size, left, row, wide, low_height)
            rate = read["rates"][outcome]
            line, = ax.plot(grid := np.linspace(30, 86, 60), np.polyval(rate["curve"], grid), color=MUTED, lw=0.9, zorder=1)
            line.set_gid(f"s13-spellers-{outcome}-curve")
            for decoder in S13_DECODER:
                mine = [p for p in read["points"] if p["decoder"] == decoder]
                color, hollow = (KEY if decoder == "swlda8" else MUTED), decoder in DECODER_OPEN
                ax.plot([p["accuracy"] for p in mine], [p[outcome] for p in mine], ls="", marker=DECODER_MARKER[decoder], ms=3.4, mec=color, mew=0.7,
                        mfc="white" if hollow else color, zorder=3 if decoder == "swlda8" else 2)[0].set_gid(f"s13-spellers-{outcome}-{decoder}")
            v = rate["read"]
            ax.axvline(at, color=INK, lw=0.7, ls=(0, (3, 2)), zorder=1)
            ax.errorbar([at], [v["estimate"]], yerr=[[v["estimate"] - v["ci_low"]], [v["ci_high"] - v["estimate"]]], color=INK, lw=0.9, marker="*", ms=6,
                        zorder=4).lines[0].set_gid(f"s13-spellers-{outcome}-read")
            ax.set_xlim(30, 90)
            ax.set_ylim(bottom=0)
            ax.set_xlabel("Neural accuracy, %", fontsize=LABEL_PT)
            ax.set_title(label, loc="left", fontsize=LABEL_PT, fontweight="bold")
            _grid(ax)
            _letter(fig, size, left - (0.5 if index == 0 else 0.30), row - 0.40, "fg"[index])
        handles = [Line2D([0], [0], ls="", marker=DECODER_MARKER[d], ms=3.8, mec=KEY if d == "swlda8" else MUTED, mew=0.7,
                          mfc="white" if d in DECODER_OPEN else KEY if d == "swlda8" else MUTED, label=name) for d, name in S13_DECODER.items()]
        handles += [Line2D([0], [0], color=MUTED, lw=0.9, label="Curve over the 30"),
                    Line2D([0], [0], color=INK, lw=0.9, marker="*", ms=6, label="At the accuracy of\nthe archived choices")]
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=((left0 + 2 * wide + 0.42 + 0.12) / size[0], 1 - (row - 0.05) / size[1]),
                   ncol=1, frameon=False, fontsize=NOTE_PT, handlelength=1.6, labelspacing=0.55)
        return row + low_height + 0.45

    save(_fit(build), str(path))


EW_PROJECTION_NAME = {"word_boundary": "word-boundary projection", "first_character": "first-character projection"}


# ------------------------------------------------------------------------------------ main
DRAW = {
    "Figure5": ("figure5", None), "eFigure7": ("figure_s7", None), "eFigure8": ("figure_s8", None),
    "eFigure9": ("figure_s9", None), "Figure6": ("figure6", "attention"), "eFigure10": ("figure_s10", "free"),
    "Figure7": ("figure7", "frontier"), "eFigure11": ("figure_s11", "early_warning"),
    "eFigure12": ("figure_s12", "reconstruction"), "eFigure13": ("figure_s13", "archived_choice"),
    "eFigure14": ("figure_s14", None), "eFigure15": ("figure_s15", "level"), "eFigure16": ("figure_s16", "typed"), "eFigure17": ("figure_s17", "contrasts"),
}


def main(argv: list | None = None) -> None:
    """Draw every figure, or only the ones named (for example `Figure7 eFigure11`)."""
    names = list(argv if argv is not None else sys.argv[1:]) or list(DRAW)
    unknown = [n for n in names if n not in DRAW]
    if unknown:
        raise SystemExit(f"unknown figures {unknown}; known: {list(DRAW)}")
    digests = load_digests()
    FIGURES.mkdir(parents=True, exist_ok=True)
    for name in names:
        function, needs = DRAW[name]
        if needs is None or needs in digests:
            globals()[function](digests, FIGURES / name)
    print("figures written to", FIGURES)


if __name__ == "__main__":
    main()
