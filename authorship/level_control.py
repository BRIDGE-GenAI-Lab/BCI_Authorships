"""One weight of the language model per speller, set so that a quantity read from unlabelled letters reaches a level.

``type_messages`` gives sums per speller, weight, set of letters and participant. The quantity (a dial) is read in one
set of letters, without targets; harm (EEG alone right, output wrong) and gain (output right minus EEG alone right),
both in shares of all letters, are read in other letters. Weights between those typed are interpolated on the logarithm of
the weight. The level of a dial is the one at which harm, averaged over the spellers that set it, equals an aim.
"""

from __future__ import annotations

import numpy as np

from authorship.free_text import MEASURES
from authorship.information_share import summed_share, three_entropy_share

FINE = 160
DIALS = {
    "ncf_share": lambda m: summed_share(m["prior_bits"], m["neural_bits"]),
    "fixed_weight": None,
    "model_bits": lambda m: m["prior_bits"],
    "entropy_drop": lambda m: m["neural_entropy"] - m["fused_entropy"],
    "three_entropy_share": lambda m: three_entropy_share(m["neural_entropy"], m["prior_entropy"], m["fused_entropy"]),
    "disagreement": lambda m: m["changed"],
    "posterior_entropy": lambda m: -m["fused_entropy"],  # falls as the weight grows
}


def rates(sums):
    """Means per letter [.., participant, measure]; NaN for a participant without letters in the set."""
    letters = sums[..., MEASURES.index("letters")][..., None]
    return np.divide(sums, letters, out=np.full_like(sums, np.nan), where=letters > 0)


def weighted(means, people=None):
    """Participant-weighted means over the participants (second axis from the end) that have letters."""
    w = np.ones(means.shape[-2]) if people is None else np.asarray(people, float)
    ok = np.isfinite(means[..., 0]) * w
    return np.einsum("...pm,...p->...m", np.nan_to_num(means), ok) / ok.sum(-1)[..., None]


def curves(read, scored, weights):
    """Dials from ``read`` and outcomes from ``scored`` [speller, weight, measure] on a fine grid of weights."""
    log = np.log(weights)
    fine = np.linspace(log[0], log[-1], FINE)
    step = np.stack([np.interp(fine, log, e) for e in np.eye(len(log))], 1)

    def on_grid(x):
        return dict(zip(MEASURES, np.moveaxis(np.einsum("fw,swm->sfm", step, x), -1, 0)))

    r, s = on_grid(read), on_grid(scored)
    out = {k: np.tile(fine, (len(read), 1)) if f is None else np.maximum.accumulate(f(r), 1) for k, f in DIALS.items()}
    return {"weight": np.exp(fine), "dial": out, "harm": s["harm"], "gain": s["correct"] - s["neural_correct"],
            "read_harm": np.maximum.accumulate(r["harm"], 1), "eeg_correct": s["neural_correct"]}


def picks(values, levels):
    """Grid position at which each speller's dial reaches each level (the last one if it never does)."""
    levels = np.atleast_1d(np.asarray(levels, float))
    return np.minimum(np.stack([np.searchsorted(v, levels) for v in values]), values.shape[1] - 1)


def last_within(values, levels):
    """Last grid position at which each speller's dial is at or below each level; -1 where it lies above it from the start."""
    levels = np.atleast_1d(np.asarray(levels, float))
    return np.stack([np.searchsorted(v, levels, side="right") for v in values]) - 1


def fit_level(c, dial, aims, steps: int = 200):
    """Level of a dial at which mean harm over the spellers is nearest each aim."""
    v = c["dial"][dial]
    levels = np.linspace(*np.quantile(v, [0.002, 0.998]), steps)
    harm = np.take_along_axis(c["harm"], picks(v, levels), 1).mean(0)
    return np.array([levels[np.abs(harm - a).argmin()] for a in aims])


def outcome(c, position, aim=None):
    """Spread of harm and gain over spellers at one grid position per speller; harm also among the letters the EEG alone had
    right (``eeg_correct``), and its mean distance from an aim."""
    i = np.arange(len(position))
    harm, gain = c["harm"][i, position], c["gain"][i, position]
    out = {"mean": harm.mean(), "sd": harm.std(), "worst": harm.max(), "gain": gain.mean(), "lowest_gain": gain.min(),
           "below_eeg": (gain < 0).mean()}
    if "eeg_correct" in c:
        of_right = harm / c["eeg_correct"][i, position]
        out.update(mean_of_right=of_right.mean(), sd_of_right=of_right.std(), worst_of_right=of_right.max(), least_of_right=of_right.min())
    if aim is not None:
        out["distance"] = np.abs(harm - aim).mean()
    return out
