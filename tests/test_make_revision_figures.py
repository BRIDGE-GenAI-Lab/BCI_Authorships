import json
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
import make_revision_figures  # noqa: E402
from make_revision_figures import efigure5, efigure6, figure1_panel_d_rows  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT / "output"
STATS_DIGEST = OUTPUT / "stats_digest.json"
REVISION_DIGEST = OUTPUT / "revision_digest.json"
LADDER_DIGEST = PROJECT / "results" / "digests" / "decoder_ladder_digest.json"
VALIDITY_DIGEST = PROJECT / "results" / "digests" / "decoder_validity_digest.json"


@pytest.fixture(autouse=True)
def _house_style():
    """Measure inside the figures' own style: a generic font family resolves when text is
    measured, so outside it the same text is laid out in the default font."""
    with r2.house_style():
        yield


def _ladder(estimates=None):
    """A minimal decoder-ladder digest: only the headline decoder's reference-prior block."""
    block = estimates or {
        "prior_share": {"estimate": 0.078, "ci_low": 0.050, "ci_high": 0.112},
        "phantom_agreement": {"estimate": 0.032, "ci_low": 0.021, "ci_high": 0.044},
    }
    return {"headline_decoder": "swlda8",
            "by_decoder": {"swlda8": {"strata": {"full": {"reference_prior": block}}}}}


def _stats():
    return {"calibrated_primary_analysis": {
        "ncf": {"estimate": 0.914, "ci_low": 0.896, "ci_high": 0.934},
        "phantom_agreement": {"estimate": 0.044, "ci_low": 0.035, "ci_high": 0.053}}}


def _revision():
    return {"decoder_strength": {"original": {"ladder_summary": {
        "ncf": {"median": 0.919, "min": 0.895, "max": 0.971},
        "phantom_agreement": {"median": 0.043, "min": 0.021, "max": 0.052}}}}}


def test_panel_d_rows_cover_the_logistic_reference_the_swlda_reconstruction_and_the_range():
    rows = figure1_panel_d_rows(_stats(), _revision(), _ladder())
    prior_share = [r for r in rows if r["measure"] == "prior_share"]
    assert [r["kind"] for r in prior_share] == ["ci", "ci", "range"]
    assert abs(prior_share[0]["estimate"] - 0.086) < 1e-9
    assert abs(prior_share[2]["low"] - 0.029) < 1e-9 and abs(prior_share[2]["high"] - 0.105) < 1e-9
    # the middle row is the SWLDA reconstruction's own block, passed through unswapped
    assert prior_share[1]["estimate"] == pytest.approx(0.078)
    assert prior_share[1]["low"] == pytest.approx(0.050)
    assert prior_share[1]["high"] == pytest.approx(0.112)
    assert "SWLDA" in prior_share[1]["label"] and "rebuilt" in prior_share[1]["label"]
    assert "Logistic" in prior_share[0]["label"] and "Figures 2 to 4" in prior_share[0]["label"]
    assert "archive agreement" not in " ".join(r["label"] for r in rows)
    assert not any("headline" in r["label"].lower() for r in rows)


def test_panel_d_rows_phantom_agreement_bounds_are_not_swapped():
    """Phantom agreement is not a complement of anything stored in the digest, unlike prior
    share (NCF's complement): its own ci_low/ci_high already bracket its own estimate, so the
    row builder must pass them through unswapped."""
    rows = figure1_panel_d_rows(_stats(), _revision(), _ladder())
    phantom = [r for r in rows if r["measure"] == "phantom_agreement"]
    assert [r["kind"] for r in phantom] == ["ci", "ci", "range"]
    reference = phantom[0]
    assert reference["estimate"] == pytest.approx(0.044)
    assert reference["low"] == pytest.approx(0.035) and reference["high"] == pytest.approx(0.053)
    assert phantom[1]["estimate"] == pytest.approx(0.032)
    range_row = phantom[2]
    assert range_row["low"] == pytest.approx(0.021) and range_row["high"] == pytest.approx(0.052)
    for row in phantom:
        assert row["low"] < row["estimate"] < row["high"]


def test_panel_d_reads_the_headline_decoder_the_ladder_digest_names():
    """The reconstruction row follows the ladder digest's own headline_decoder key rather than a
    decoder name typed here: point it at another decoder's block and the row follows."""
    ladder = _ladder()
    ladder["headline_decoder"] = "swlda16"
    ladder["by_decoder"]["swlda16"] = {"strata": {"full": {"reference_prior": {
        "prior_share": {"estimate": 0.068, "ci_low": 0.046, "ci_high": 0.094},
        "phantom_agreement": {"estimate": 0.033, "ci_low": 0.022, "ci_high": 0.045}}}}}
    rows = figure1_panel_d_rows(_stats(), _revision(), ladder)
    assert [r["estimate"] for r in rows if r["label"].startswith("SWLDA")] == pytest.approx(
        [0.068, 0.033])


NEURAL_21 = [
    "gpt2", "gpt2-large", "Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-3B",
    "Qwen/Qwen2.5-14B", "Qwen/Qwen3.5-27B", "Qwen/Qwen2.5-32B",
    "Qwen/Qwen3.6-35B-A3B", "meta-llama/Llama-3.1-8B-Instruct",
    "google/gemma-2-2b-it", "google/gemma-2-9b", "google/gemma-2-27b",
    "google/gemma-4-12b-it", "mistralai/Mistral-7B-v0.3",
    "mistralai/Mixtral-8x7B-v0.1", "deepseek-ai/DeepSeek-V2-Lite",
    "allenai/OLMo-2-1124-7B-Instruct", "openai/gpt-oss-20b",
    "EleutherAI/pythia-12b", "state-spaces/mamba-2.8b-hf",
    "google/recurrentgemma-2b",
]


def test_panel_d_rows_reject_a_stale_ladder_summary():
    """The ladder-range row is a recomputation guard (see _neural_ladder_summary), not a
    blind read of decoder_strength.original.ladder_summary: if that stored summary no longer
    matches stats_digest's own per-prior ladder, the row builder must refuse to render rather
    than draw a Figure 1 range the underlying digest disagrees with."""
    stats = {
        "calibrated_primary_analysis": {
            "ncf": {"estimate": 0.914, "ci_low": 0.896, "ci_high": 0.934},
            "phantom_agreement": {"estimate": 0.044, "ci_low": 0.035, "ci_high": 0.053}},
        "sensitivity": {"prior_ladder_calibrated": {
            name: {"ncf": {"estimate": 0.92}, "phantom_agreement": {"estimate": 0.04}}
            for name in NEURAL_21
        }},
    }
    # Deliberately stale: every per-prior estimate above is 0.92/0.04, so the true median
    # is 0.92/0.04, not the 0.919/0.043 this stored summary claims.
    revision = _revision()
    with pytest.raises(RuntimeError, match="ladder range recomputed"):
        figure1_panel_d_rows(stats, revision, _ladder())


def test_panel_d_rows_accept_the_real_digest_pair():
    """The one check that matters beyond the fixtures above: the row builder runs clean, with
    its recomputation guard active, against the actual committed digests."""
    if not STATS_DIGEST.exists() or not REVISION_DIGEST.exists() or not LADDER_DIGEST.exists():
        pytest.skip("output digests have not been generated")
    stats = json.loads(STATS_DIGEST.read_text())
    revision = json.loads(REVISION_DIGEST.read_text())
    ladder = json.loads(LADDER_DIGEST.read_text())
    rows = figure1_panel_d_rows(stats, revision, ladder)
    assert len(rows) == 6
    middle = [r for r in rows if r["label"].startswith("SWLDA")]
    assert len(middle) == 2
    block = ladder["by_decoder"][ladder["headline_decoder"]]["strata"]["full"]["reference_prior"]
    assert middle[0]["estimate"] == pytest.approx(block["prior_share"]["estimate"])
    assert middle[1]["estimate"] == pytest.approx(block["phantom_agreement"]["estimate"])
    for row in rows:
        assert row["low"] <= row["estimate"] <= row["high"]
        assert row["kind"] in ("ci", "range")


@pytest.fixture(scope="module")
def digests():
    if not STATS_DIGEST.exists() or not REVISION_DIGEST.exists():
        pytest.skip("output digests have not been generated")
    return json.loads(STATS_DIGEST.read_text()), json.loads(REVISION_DIGEST.read_text())


@pytest.fixture(scope="module")
def ladder_digests():
    if not LADDER_DIGEST.exists() or not VALIDITY_DIGEST.exists():
        pytest.skip("results/digests has not been populated")
    return json.loads(LADDER_DIGEST.read_text()), json.loads(VALIDITY_DIGEST.read_text())


def _measure(fig):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    tight = fig.get_tightbbox(renderer)
    sizes = [float(t.get_fontsize()) for t in fig.findobj(Text)
             if t.get_visible() and t.get_text().strip()]
    width_mm = (tight.width + 2 * 0.08) * 25.4
    return sizes, width_mm


def _capture(monkeypatch):
    captured = {}

    def fake_save(fig, path_no_ext, dpi=600):
        captured["fig"] = fig
        return f"{path_no_ext}.png"

    monkeypatch.setattr(make_revision_figures, "save", fake_save)
    return captured


def test_efigure5_clears_the_double_column_and_the_font_floor(digests, monkeypatch):
    stats, revision = digests
    captured = _capture(monkeypatch)
    efigure5(revision, "unused")
    sizes, width_mm = _measure(captured["fig"])
    plt.close(captured["fig"])
    assert width_mm <= 183.0, f"eFigure5 renders {width_mm:.1f} mm wide"
    assert min(sizes) >= 6.0, f"eFigure5's smallest type is {min(sizes):.2f} pt"


def test_efigure6_clears_the_double_column_and_the_font_floor(ladder_digests, monkeypatch):
    captured = _capture(monkeypatch)
    efigure6(*ladder_digests, "unused")
    sizes, width_mm = _measure(captured["fig"])
    plt.close(captured["fig"])
    assert width_mm <= 180.0, f"eFigure6 renders {width_mm:.1f} mm wide"
    assert min(sizes) >= 6.0, f"eFigure6's smallest type is {min(sizes):.2f} pt"


def _decoder_x_positions(ladder):
    return sorted(
        100 * ladder["by_decoder"][name]["strata"]["full"]["reference_prior"][
            "neural_correct"]["estimate"]
        for name in r2.DECODER_ORDER
    )


def test_efigure6_draws_no_line_connecting_the_decoders(ladder_digests, monkeypatch):
    """The decoders' intervals overlap, so this figure must not imply a monotonic trend across
    them. A connecting `ax.plot` line across the decoder x-positions would draw exactly that
    trend; decoder points here are drawn only through `errorbar`, whose own zero-length
    connector never spans more than one x. This checks the rendered figure directly: no Line2D
    in any panel visits more than one of the decoder x-positions in sequence."""
    ladder, _ = ladder_digests
    captured = _capture(monkeypatch)
    efigure6(*ladder_digests, "unused")
    fig = captured["fig"]
    decoder_x = _decoder_x_positions(ladder)
    for axes in fig.axes:
        for line in axes.get_lines():
            xdata = np.asarray(line.get_xdata(), dtype=float)
            if xdata.size < 2:
                continue
            hits = sum(any(abs(x - dx) < 1e-6 for x in xdata) for dx in decoder_x)
            assert hits < 2, (
                f"a line in {axes} visits {hits} of the {len(decoder_x)} decoder x-positions "
                "in sequence, which draws a trend across decoders"
            )
    plt.close(fig)


def test_efigure6_plots_all_six_decoders_in_each_panel_from_the_ladder_digest(
        ladder_digests, monkeypatch):
    """Every decoder of the ladder digest is a point with its own interval in each of the four
    panels, at the digest's own estimate (nothing typed here), and CONTEXT grey never appears as
    a marker or line colour."""
    ladder, _ = ladder_digests
    captured = _capture(monkeypatch)
    efigure6(*ladder_digests, "unused")
    fig = captured["fig"]
    assert len(fig.axes) == 4, f"expected 4 panels, found {len(fig.axes)}"
    measures = ("prior_share", "phantom_agreement", "rescue_rate", "capture_rate")
    for axes, measure in zip(fig.axes, measures):
        assert len(axes.containers) == len(r2.DECODER_ORDER) == 6
        for container, name in zip(axes.containers, r2.DECODER_ORDER):
            block = ladder["by_decoder"][name]["strata"]["full"]["reference_prior"]
            x, y = (float(v[0]) for v in container[0].get_data())
            assert x == pytest.approx(100 * block["neural_correct"]["estimate"])
            assert y == pytest.approx(100 * block[measure]["estimate"])
    from make_revision_figures import CONTEXT

    for axes in fig.axes:
        for container in axes.containers:
            assert container[0].get_color() != CONTEXT
    plt.close(fig)


def _figure_texts(fig):
    fig.canvas.draw()
    texts = [t.get_text() for t in fig.findobj(Text) if t.get_visible()]
    for ax in fig.axes:
        texts += [t.get_text() for t in ax.get_xticklabels() + ax.get_yticklabels()]
    return texts


def test_revision_figures_carry_no_en_or_em_dash(digests, ladder_digests, monkeypatch):
    """No en or em dashes in figure artwork (ranges read "to" or use a hyphen)."""
    stats, revision = digests
    ladder, validity = ladder_digests
    assert not any(ch in row["label"]
                   for row in figure1_panel_d_rows(stats, revision, ladder) for ch in "–—")
    drawings = (("efigure5", lambda: efigure5(revision, "unused")),
                ("efigure6", lambda: efigure6(ladder, validity, "unused")))
    for name, draw in drawings:
        captured = _capture(monkeypatch)
        draw()
        texts = _figure_texts(captured["fig"])
        plt.close(captured["fig"])
        dashed = [t for t in texts if "–" in t or "—" in t]
        assert not dashed, f"{name} has dashed text: {dashed}"


def test_efigure6_names_every_decoder_in_plain_words_in_its_legend(ladder_digests, monkeypatch):
    """The legend uses the names the manuscript uses ("EEGNet-8,2", "SWLDA, 8 channels") and
    never a decoder key ("swlda8") or the retired "Original decoder"."""
    captured = _capture(monkeypatch)
    efigure6(*ladder_digests, "unused")
    fig = captured["fig"]
    texts = _figure_texts(fig)
    for name in r2.DECODER_ORDER:
        assert r2.DECODER_NAME[name] in texts
    assert "EEGNet" not in texts
    assert not any("Original decoder" in t or "swlda" in t for t in texts)
    plt.close(fig)


def test_efigure6_legend_markers_match_no_panel_colour(ladder_digests, monkeypatch):
    """Marker shape names the decoder and colour names the measure, which differs between the
    panels, so the legend's markers are neutral grey and cannot be read as one panel's colour."""
    captured = _capture(monkeypatch)
    efigure6(*ladder_digests, "unused")
    fig = captured["fig"]
    (legend,) = fig.legends
    panel_colours = {make_revision_figures.ACCENT3, make_revision_figures.INK}
    for handle in legend.get_lines():
        if handle.get_marker() in (None, "None", ""):
            continue
        assert handle.get_markeredgecolor() == make_revision_figures.MUTED
        assert handle.get_markerfacecolor() in (make_revision_figures.MUTED, "none")
        assert handle.get_markeredgecolor() not in panel_colours
    names = {t.get_text().replace("\n", " ") for t in legend.get_texts()}
    assert r2.DECODER_NAME["swlda8"] in names
    plt.close(fig)


def test_main_writes_efigure6_where_its_committed_copy_lives(tmp_path, monkeypatch):
    """main() with no argument writes eFigure 6 to results/figures (the folder the committed
    copy is in) and eFigure 5 to output/figures as before; with an output folder it writes both
    there. Run against temporary folders so nothing committed is touched."""
    if not REVISION_DIGEST.exists() or not LADDER_DIGEST.exists():
        pytest.skip("digests have not been generated")
    output_folder, results_folder = tmp_path / "output_figures", tmp_path / "results_figures"
    monkeypatch.setattr(make_revision_figures, "FIGURES", output_folder)
    monkeypatch.setattr(r2, "FIGURES", results_folder)
    make_revision_figures.main()
    assert (results_folder / "eFigure6.png").exists() and (results_folder / "eFigure6.pdf").exists()
    assert (output_folder / "eFigure5.png").exists()
    assert not (output_folder / "eFigure6.png").exists()
    both = tmp_path / "both"
    make_revision_figures.main(both)
    for name in ("eFigure5.png", "eFigure5.pdf", "eFigure6.png", "eFigure6.pdf"):
        assert (both / name).exists(), name


def test_panel_d_row_labels_use_the_plain_decoder_names():
    """Figure 1d names the two decoder rows with the words every other new figure uses."""
    rows = figure1_panel_d_rows(_stats(), _revision(), _ladder())
    labels = [r["label"] for r in rows if r["measure"] == "prior_share"]
    assert labels[0].replace("\n", " ").startswith(r2.DECODER_NAME["logistic"])
    assert labels[1].replace("\n", " ") == r2.DECODER_NAME["swlda8"]
    assert labels[1].replace("\n", " ") == "SWLDA 8 channels (online classifier rebuilt)"
    assert len(labels[0].split("\n")) == len(labels[1].split("\n")) == 2


def test_panel_d_names_the_decoder_of_the_range_over_language_models():
    """The third row is a median over 21 language models, all with the logistic decoder: the label says so, on one line that ends before the axis."""
    rows = figure1_panel_d_rows(_stats(), _revision(), _ladder())
    ranges = [r["label"] for r in rows if r["kind"] == "range"]
    assert ranges == [f"{r2.DECODER_NAME['logistic']}, median of 21 neural language models"] * 2
