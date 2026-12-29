"""Figure 1 panel d's rows, and supplementary figures S5 and S6.

eFigure 5 profiles the confirmation-triage question: what a reversal's margin band
contains (helped by the prior, harmed by it, or neither), and what a confirmation policy built
on that margin, or on NCF directly, would catch. eFigure 6 profiles the decoder-strength
question: whether a stronger neural decoder changes how much the prior displaces
the fused posterior. figure1_panel_d_rows() feeds Figure 1 panel d itself,
which scripts/make_figures.py imports and draws; it does not draw anything on its own.

Colour grammar throughout, matching every other figure in this study: KEY (blue) is the
neural decoder, ACCENT3 (vermilion) is the language-model prior and anything the prior is
responsible for (phantom agreement, prior share, prior capture), INK (charcoal) is the fused
decision, and CONTEXT (grey) is reference material the panel did not set out to estimate
(a tertile computed a different way, a ceiling implied by another measure). eFigure 5's
"prior capture" bar is the one quantity in either figure that is a genuine negative outcome
(the prior overturning a neural pick that would have been correct), so it alone uses the kit's
reserved ERROR red rather than reusing ACCENT3 for both a good and a bad outcome in the same
bar; ERROR sits only 12.8 CIEDE2000 units and a 1.2:1 WCAG luminance ratio from ACCENT3 (both
checked against tests/test_make_figures_palette.py's own reference implementation of each
measure), too close to trust on hue or luminance alone, so that bar segment is additionally
hatched.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

PROJECT = Path(__file__).resolve().parents[1]
KIT = Path(__file__).resolve().parent / "figure_style"
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(KIT))

import make_figures  # noqa: E402
import make_r2_figures as r2  # noqa: E402
from figure_kit import (  # noqa: E402
    ACCENT3,
    CONTEXT,
    ERROR,
    INK,
    MUTED,
    apply_style,
    panel,
    save,
)

OUTPUT = make_figures.OUTPUT
FIGURES = make_figures.FIGURES

# The four priors the calibrated ladder carries that are not a neural language model (a
# uniform null and three classical n-grams). Figure 3's own LADDER_ORDER lists all 25; the
# panel d range row and its recomputation guard below both need just the 21 that are left.
NON_NEURAL_PRIORS = frozenset({"uniform", "ngram5", "ngram5_kn", "ngram5_wiki_kn"})


def _neural_ladder_summary(stats_digest: dict) -> dict:
    """Recompute the calibrated ladder's median/min/max across the 21 neural language models
    directly from output/stats_digest.json's own per-prior digest (sensitivity.
    prior_ladder_calibrated), independent of whatever revision_digest.json's decoder_strength.
    original.ladder_summary stores. The same recompute-and-compare pattern every other figure
    in this file already uses on its own inputs (see the eFigure 1 and Figure 2 tertile
    guards): a hand-carried summary can drift from the source it was computed from without
    either file's own schema change catching it.
    """
    per_prior = stats_digest["sensitivity"]["prior_ladder_calibrated"]
    neural = [name for name in per_prior if name not in NON_NEURAL_PRIORS]
    if len(neural) != 21:
        raise RuntimeError(
            "Figure 1 panel d's ladder range expects 21 neural language models in the "
            f"calibrated prior ladder; output/stats_digest.json's sensitivity."
            f"prior_ladder_calibrated has {len(neural)}: {sorted(neural)}."
        )
    summary = {}
    for measure in ("ncf", "phantom_agreement"):
        values = [per_prior[name][measure]["estimate"] for name in neural]
        summary[measure] = {
            "median": float(np.median(values)),
            "min": float(min(values)),
            "max": float(max(values)),
        }
    return summary


def figure1_panel_d_rows(stats_digest: dict, revision_digest: dict,
                         ladder_digest: dict) -> list[dict]:
    """The rows Figure 1 panel d plots, per co-primary measure (prior share, phantom
    agreement): the logistic decoder's reference-prior estimate in the full cohort, the same
    prior and cohort under the SWLDA reconstruction of the archived online classifier (the
    headline decoder of the decoder-ladder digest), and the range across the full 21-model
    neural ladder under the logistic decoder.

    Returns one dict per row: measure ("prior_share" | "phantom_agreement"), label, estimate,
    low, high, kind ("ci" for a point with a 95% interval, "range" for a median with a
    min-max bar). Prior share is not a digest key on the logistic decoder's reference row; it
    is NCF's complement, so its interval ends swap (low = 1 - ncf's ci_high) the way any
    complement's do. The decoder-ladder block already carries prior_share as its own key (the
    ladder analysis computes it once, the same way), so no swap is needed there; the range
    row's source (ladder_summary) only carries ncf, so it swaps again.
    """
    calibrated_primary = stats_digest["calibrated_primary_analysis"]
    ncf = calibrated_primary["ncf"]
    phantom = calibrated_primary["phantom_agreement"]

    headline = ladder_digest["headline_decoder"]
    reconstruction = ladder_digest["by_decoder"][headline]["strata"]["full"]["reference_prior"]

    ladder = revision_digest["decoder_strength"]["original"]["ladder_summary"]
    if "sensitivity" in stats_digest and "prior_ladder_calibrated" in stats_digest.get(
        "sensitivity", {}
    ):
        recomputed = _neural_ladder_summary(stats_digest)
        for measure in ("ncf", "phantom_agreement"):
            for stat in ("median", "min", "max"):
                stored = ladder[measure][stat]
                found = recomputed[measure][stat]
                if not math.isclose(stored, found, rel_tol=0, abs_tol=1e-9):
                    raise RuntimeError(
                        f"Figure 1 panel d's ladder range recomputed {measure} {stat} as "
                        f"{found:.6g} from output/stats_digest.json's own per-prior ladder, "
                        f"but output/revision_digest.json's decoder_strength.original."
                        f"ladder_summary reports {stored:.6g}."
                    )

    # The decoders carry the plain names every other new figure uses (r2.DECODER_NAME); a long
    # name wraps at its bracket so that both rows are two bold lines.
    reference_label = f"{r2.DECODER_NAME['logistic']}\n(decoder in Figures 2 to 4)"
    reconstruction_label = r2.DECODER_NAME[headline].replace(" (", "\n(", 1)
    range_label = f"{r2.DECODER_NAME['logistic']}, median of 21 neural language models"  # the range is printed at its right

    rows: list[dict] = []
    for measure, complement, headline_block in (
        ("prior_share", True, ncf),
        ("phantom_agreement", False, phantom),
    ):
        rows.append({
            "measure": measure,
            "label": reference_label,
            "kind": "ci",
            "estimate": (1 - headline_block["estimate"]) if complement
            else headline_block["estimate"],
            "low": (1 - headline_block["ci_high"]) if complement else headline_block["ci_low"],
            "high": (1 - headline_block["ci_low"]) if complement else headline_block["ci_high"],
        })

        reconstruction_block = reconstruction[measure]
        rows.append({
            "measure": measure,
            "label": reconstruction_label,
            "kind": "ci",
            "estimate": reconstruction_block["estimate"],
            "low": reconstruction_block["ci_low"],
            "high": reconstruction_block["ci_high"],
        })

        ladder_block = ladder["ncf"] if measure == "prior_share" else ladder[measure]
        if complement:
            estimate = 1 - ladder_block["median"]
            low, high = 1 - ladder_block["max"], 1 - ladder_block["min"]
        else:
            estimate = ladder_block["median"]
            low, high = ladder_block["min"], ladder_block["max"]
        rows.append({
            "measure": measure,
            "label": range_label,
            "kind": "range",
            "estimate": estimate,
            "low": low,
            "high": high,
        })

    return rows


# ---------------------------------------------------------------------------- eFigure 5
EFIGURE5_SIZE = (7.2, 3.55)
BAND_ORDER = ("near_tie", "moderate", "strong")
BAND_LABEL = {"near_tie": "Near tie", "moderate": "Moderate", "strong": "Strong"}


def efigure5(revision_digest: dict, path) -> None:
    """Confirmation-triage profile of prior-mediated reversals.

    Panel a: what each reversal-margin band contains -- the phantom agreements the prior's
    disagreement with neural evidence helped (correct only because the prior overruled a wrong
    neural pick), the prior captures it harmed (wrong only because the prior overruled a
    correct neural pick), and the reversals where the fused pick was wrong either way. The
    three counts sum to the band's own n_reversals exactly (reversal_strength.bands in
    output/revision_digest.json), so the three bars stack to 100% by construction.

    Panel b: a confirmation policy's operating curve -- what share of selections it would
    flag for human confirmation (flag_rate) against what share of the actual prior captures
    that catches (fraction_of_prior_captures_flagged), one point per policy in
    output/revision_digest.json's flag_policies. The reversal-margin family (the margin
    between the prior's favoured symbol and the neural posterior's own top choice) is drawn as
    a solid line of filled circles; the NCF family (thresholding the neural contribution
    fraction directly, ignoring reversal margin) as a dashed line of open squares, so the two
    policy families are never read as one curve.
    """
    apply_style()
    bands = revision_digest["reversal_strength"]["bands"]
    policies = revision_digest["flag_policies"]

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=EFIGURE5_SIZE)
    panel(ax_a, "a")
    panel(ax_b, "b")

    x = np.arange(len(BAND_ORDER))
    helped = np.array([100 * bands[b]["phantom_agreement"] / bands[b]["n_reversals"] for b in BAND_ORDER])
    harmed = np.array([100 * bands[b]["prior_capture"] / bands[b]["n_reversals"] for b in BAND_ORDER])
    neither = np.array([100 * bands[b]["both_wrong"] / bands[b]["n_reversals"] for b in BAND_ORDER])

    ax_a.bar(x, helped, width=0.62, color=ACCENT3, zorder=2,
             label="corrected (helped)")
    ax_a.bar(x, harmed, width=0.62, bottom=helped, color=ERROR, hatch="///",
             edgecolor="white", linewidth=0.5, zorder=2, label="overturned (harmed)")
    ax_a.bar(x, neither, width=0.62, bottom=helped + harmed, color=CONTEXT, zorder=2,
             label="both wrong")
    for index, b in enumerate(BAND_ORDER):
        ax_a.text(index, 103.5, f"n={bands[b]['n_reversals']}", ha="center", va="bottom",
                   fontsize=6.4, color=MUTED)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([
        f"{BAND_LABEL[b]}\n[{bands[b]['margin_low']:.2f} to {bands[b]['margin_high']:.2f}"
        + ("]" if b == "strong" else ")")
        for b in BAND_ORDER
    ], fontsize=6.6)
    ax_a.set_ylim(0, 116)
    ax_a.set_yticks([0, 25, 50, 75, 100])
    ax_a.set_ylabel("share of the band's reversals (%)", fontsize=7.6)
    ax_a.set_xlabel("reversal margin band", fontsize=7.6, labelpad=4.0)
    ax_a.grid(axis="y", color="#E5E7EB", lw=0.6, zorder=0)
    ax_a.set_axisbelow(True)
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=1, fontsize=6.4,
                frameon=False)

    margin_policies = [p for p in policies if p["policy"].startswith("reversal_margin_ge_")]
    ncf_policies = [p for p in policies if p["policy"].startswith("ncf_lt_")]

    mx = [100 * p["flag_rate"] for p in margin_policies]
    my = [100 * p["fraction_of_prior_captures_flagged"] for p in margin_policies]
    ax_b.plot(mx, my, color=INK, lw=1.1, marker="o", ms=5.2, mfc=INK, mec="white", mew=0.7,
              zorder=3, label="reversal-margin policy")
    # The lowest-flag-rate point of each family sits within a couple of points of the origin,
    # on top of the other family's own lowest point, of the x-axis tick labels, and of the
    # line's own steep early climb toward the next point up: a fixed small offset that reads
    # cleanly for the other 4-5 points on each curve puts the text directly across the line's
    # path there (an offset such as (-2, 11) still has the solid line bisecting the "0" in
    # "0.50"). Both families' closest-to-origin threshold is 0.50, so that one gets a
    # short leader arrow into genuinely empty space between the two curves instead of a flush
    # label, rather than trying to find a flush offset small enough to stay near the point and
    # large enough to clear the line.
    for p, xx, yy in zip(margin_policies, mx, my):
        threshold = p["policy"].rsplit("_ge_", 1)[1]
        if threshold == "0.50":
            ax_b.annotate(
                f"≥{threshold}", (xx, yy), xytext=(20, 22), textcoords="offset points",
                fontsize=6.0, color=INK, ha="left", va="bottom",
                arrowprops=dict(arrowstyle="-", lw=0.6, color=INK, shrinkA=1, shrinkB=3),
            )
        else:
            ax_b.annotate(f"≥{threshold}", (xx, yy), textcoords="offset points",
                          xytext=(4, 3), fontsize=6.0, color=INK)

    nx = [100 * p["flag_rate"] for p in ncf_policies]
    ny = [100 * p["fraction_of_prior_captures_flagged"] for p in ncf_policies]
    order = np.argsort(nx)
    nx, ny, ncf_policies = (np.asarray(nx)[order], np.asarray(ny)[order],
                             [ncf_policies[i] for i in order])
    ax_b.plot(nx, ny, color=INK, lw=0.9, ls=(0, (3, 2)), marker="s", ms=5.2, mfc="white",
              mec=INK, mew=1.0, zorder=3, label="NCF policy")
    for p, xx, yy in zip(ncf_policies, nx, ny):
        threshold = p["policy"].rsplit("_lt_", 1)[1]
        offset = (9, -3) if threshold == "0.50" else (4, -8)
        ax_b.annotate(f"NCF<{threshold}", (xx, yy), textcoords="offset points",
                      xytext=offset, fontsize=6.0, color=INK)

    ax_b.set_xlim(0, max(list(mx) + list(nx)) * 1.18)
    ax_b.set_ylim(0, 108)
    ax_b.set_xlabel("selections flagged for confirmation (%)", fontsize=7.6)
    ax_b.set_ylabel("overturned selections surfaced (%)", fontsize=7.6)
    ax_b.grid(color="#E5E7EB", lw=0.6, zorder=0)
    ax_b.set_axisbelow(True)
    ax_b.legend(loc="lower right", fontsize=6.4, frameon=False)

    fig.subplots_adjust(wspace=0.42, bottom=0.30, top=0.94, left=0.09, right=0.98)
    save(fig, str(path))


# ---------------------------------------------------------------------------- eFigure 6
@r2._styled
def efigure6(ladder_digest: dict, validity_digest: dict, path) -> None:
    """Every neural decoder's prior influence, against its own neural-only accuracy.

    One point per decoder (logistic, xDAWN-Riemannian, EEGNet-8,2, the pool of the three, and
    SWLDA with 8 and with 16 channels) at its own reference-prior neural-only accuracy,
    participant-weighted (decoder_ladder_digest.by_decoder.<name>.strata.full.reference_prior):
    panel a plots the prior's share of posterior displacement, panel b phantom agreement, panel
    c the rescue rate and panel d the capture rate, each with its 95% interval. Phantom
    agreement and prior capture are rates over every selection; the rescue rate is phantom
    agreement per neural error and the capture rate is prior capture per neural-correct
    selection, so neither is bounded by the neural error rate the way phantom agreement is. The
    dashed line in panel b is that bound (phantom agreement cannot exceed 1 minus the neural
    accuracy), a ceiling implied by arithmetic and not a fitted trend. The archived online
    system's own accuracy, with its 95% interval, is the vertical reference in every panel.

    Marker shape carries the decoder (the legend names all six); marker colour carries the
    measure: ACCENT3 for the prior's own contribution in panels a and b, INK for the two
    conditional rates in panels c and d. Overlapping marginal intervals are not a test of a
    decoder difference (every decoder is scored on the same participants and selections); the
    participant-paired contrasts in the decoder-ladder digest are. Six decoders do not define a
    trend, so no line connects them. Plain decoder names are r2.DECODER_NAME.
    """
    points = r2.ladder_points(ladder_digest)
    online = r2.online_accuracy(validity_digest)

    def build(fig, size):
        left, width, height, pitch = 0.78, 5.95, 1.34, 1.78
        specs = [
            ("prior_share", ACCENT3, "Prior share of posterior\ndisplacement (%)"),
            ("phantom_agreement", ACCENT3, "Corrected\n(% of selections)"),
            ("rescue_rate", INK, "Correction rate\n(% of neural errors)"),
            ("capture_rate", INK, "Overturn rate\n(% of neural-correct)"),
        ]
        xmin, xmax = 68.0, 88.0
        for index, (measure, colour, ylabel) in enumerate(specs):
            top = 0.30 + index * pitch
            ax = r2._axes_in(fig, size, left, top, width, height)
            for decoder in r2.DECODER_ORDER:
                x = points[decoder]["neural_correct"][0]
                est, low, high = points[decoder][measure]
                ax.errorbar([x], [est], yerr=[[est - low], [high - est]],
                            **r2._marker_kwargs(colour, decoder, 4.4))
            ax.axvspan(online[1], online[2], color=CONTEXT, alpha=0.10, lw=0, zorder=1)
            ax.axvline(online[0], color=MUTED, lw=0.8, ls=(0, (3, 2)), zorder=2)
            ax.set_xlim(xmin, xmax)
            ax.set_xticks([70, 75, 80, 85])
            top_limit = max(p[measure][2] for p in points.values()) * 1.18
            if measure == "phantom_agreement":
                line_x = np.linspace(xmin, xmax, 50)
                ax.plot(line_x, 100 - line_x, ls=(0, (4, 3)), lw=0.9, color=MUTED, zorder=1)
                ax.text(0.985, 0.93, "ceiling: corrected selections cannot exceed\n"
                        "the neural error rate", transform=ax.transAxes, fontsize=6.3,
                        color=MUTED, ha="right", va="top")
                top_limit = 100 - xmin + 2
            ax.set_ylim(0, top_limit)
            ax.set_ylabel(ylabel)
            if index == len(specs) - 1:
                ax.set_xlabel("Neural-only accuracy (%), participant-weighted")
            else:
                ax.tick_params(labelbottom=False)
            r2._grid(ax)
            r2._letter(fig, size, 0.02, top - 0.06, "abcd"[index])
        # Marker shape names the decoder and colour names the measure, which differs between
        # panels (vermilion in a and b, charcoal in c and d), so the legend's markers are
        # neutral grey, as in Figure 5, and match no panel's measure colour.
        handles = [
            Line2D([], [], marker=r2.DECODER_MARKER[d], color=MUTED, ls="",
                   ms=r2.marker_size(d, 4.4),
                   mfc="none" if d in r2.DECODER_OPEN else MUTED, mec=MUTED,
                   mew=0.9 if d in r2.DECODER_OPEN else 0.4,
                   label=r2.DECODER_NAME[d])
            for d in r2.DECODER_ORDER
        ] + [Line2D([], [], color=MUTED, lw=0.8, ls=(0, (3, 2)),
                    label=f"Archived online system (accuracy {online[0]:.1f}%, "
                          f"95% CI {online[1]:.1f} to {online[2]:.1f})")]
        legend_y = 0.30 + (len(specs) - 1) * pitch + height + 0.52
        fig.legend(handles=handles, loc="upper left", ncol=3, frameon=False,
                   fontsize=r2.NOTE_PT, bbox_to_anchor=(left / size[0], 1 - legend_y / size[1]),
                   columnspacing=1.6, handletextpad=0.5, labelspacing=0.4, borderaxespad=0)
        return legend_y + 0.62

    save(r2._fit(build), str(path))


def main(out_dir=None) -> None:
    """Write eFigure 5 and eFigure 6. With no argument eFigure 5 goes to output/figures, as
    before, and eFigure 6 to results/figures, where its committed copy lives; `out_dir`
    (a folder, or --out-dir on the command line) puts both in one place instead."""
    revision_digest = json.loads((OUTPUT / "revision_digest.json").read_text())
    ladder_digest = json.loads((r2.DIGESTS / "decoder_ladder_digest.json").read_text())
    validity_digest = json.loads((r2.DIGESTS / "decoder_validity_digest.json").read_text())
    folder5 = Path(out_dir) if out_dir else FIGURES
    folder6 = Path(out_dir) if out_dir else r2.FIGURES
    folder5.mkdir(parents=True, exist_ok=True)
    folder6.mkdir(parents=True, exist_ok=True)
    efigure5(revision_digest, folder5 / "eFigure5")
    efigure6(ladder_digest, validity_digest, folder6 / "eFigure6")
    print("eFigure5 written to", folder5, "and eFigure6 to", folder6)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--out-dir", default=None, help="write both figures to this folder")
    main(parser.parse_args().out_dir)
