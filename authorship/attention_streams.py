"""Running text from a speller whose user attends to all, some or none of the letters.

A stream is a run of attempts by one participant. Each attempt has evidence recorded while that participant attended to a
symbol, relabelled to the wanted one by exchanging the two symbols, or evidence without attention, rebuilt from the
participant's responses to flashes that did not light the target (``no_attention``). Whatever is typed, right or wrong, is
the language model's context for the next letter; the wanted text is used only to relabel evidence and to score.

``type_streams`` returns one value per attempt for every measure that can be read without targets. ``DIRECTION`` says
how each is read in everyday use: +1 if a high value is taken to mean that all is well, -1 if a low one is.

If a letter ends as soon as the fused posterior is confident, its shared bits are read at a moment chosen by looking at
them, and 36Z need not average 1 without information. ``stepwise`` bits do: every step of the EEG is scored by itself against
the fused posterior before it, log2 of 36 times the sum of their product, and the steps read are added up. They also count
agreement between the steps, so they answer whether the EEG carries information, not whether it agrees with the language model.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

from authorship.information_share import FLOOR, bits_moved, entropy_bits, fuse, shared_bits, summed_share
from authorship.message_cells import exchange
from authorship.no_attention import no_attention_scores

DIRECTION = {"shared": 1, "fused_confidence": 1, "posterior_entropy": -1, "text_probability": 1, "neural_confidence": 1,
             "disagreement": -1, "ncf": 1, "unique_model": -1}
PER_LETTER = ("shared", "fused_confidence", "posterior_entropy", "text_probability", "neural_confidence", "disagreement",
              "unique_neural", "unique_model")


def wanted_text(texts: Sequence[str], letters: int, rng) -> str:
    """Messages in random order, joined by single spaces, cut at a number of letters."""
    out = ""
    while len(out) <= letters:
        out += " ".join(texts[i] for i in rng.permutation(len(texts))) + " "
    return out[:letters]


def summed_evidence(scores, member, sequence, amounts: Sequence[int]) -> np.ndarray:
    """Evidence for every symbol, summed over the first sequences of a letter, (amounts, symbols)."""
    evidence = np.zeros((sequence.max() + 1, member.shape[1]))
    np.add.at(evidence, sequence, member * scores[:, None])
    return evidence.cumsum(0)[np.minimum(amounts, len(evidence)) - 1]


def idle_evidence(selections: Dict[str, List[dict]], letters: int, rng, mode: str, amounts: Sequence[int]):
    """Evidence without attention for some letters of every participant: logarithms of neural posteriors, not normalised.

    ``selections`` holds each participant's recorded selections: ``scores`` of the flashes, ``member`` (flashes, symbols),
    ``onset`` in seconds, ``sequence`` (0, 1, ...) and the position of the ``target``. Returns {participant: (amounts, letters,
    36)}, by the number of sequences used, and the participants for whom at least one selection has enough flashes."""
    out = {}
    for person, own in selections.items():
        usable = [s for s in own if no_attention_scores(s["scores"], s["member"][:, s["target"]] > 0, s["onset"], np.random.default_rng(0), mode) is not None]
        if not usable:
            continue
        rows = np.empty((len(amounts), letters, usable[0]["member"].shape[1]))
        for i, k in enumerate(rng.integers(0, len(usable), letters)):
            s = usable[k]
            scores = no_attention_scores(s["scores"], s["member"][:, s["target"]] > 0, s["onset"], rng, mode)
            rows[:, i] = summed_evidence(scores, s["member"], s["sequence"], amounts)
        out[person] = rows
    return out, list(out)


def type_streams(evidence, recorded, wanted, language, exponent, stop: float | None = None, steps=None) -> dict:
    """Type every stream; {measure: (streams, attempts)}.

    ``evidence`` (steps, streams, attempts, 36) are calibrated neural posteriors after growing amounts of EEG, ``recorded``
    (streams, attempts) the symbol each attempt was recorded for (-1 without attention), ``wanted`` (streams, letters) the
    text, ``exponent`` (streams,) the language model's weight over its temperature. With ``stop``, an attempt ends at the
    first step at which the fused confidence reaches it, and types nothing if no step does; without it, the last step is
    typed. The wanted letter moves on when something is typed. ``steps``, of the shape of ``evidence``, holds the posterior of
    every step by itself and adds the measure ``stepwise``."""
    evidence, recorded, wanted = np.asarray(evidence, float), np.asarray(recorded, int), np.asarray(wanted, int)
    amounts, streams, attempts, symbols = evidence.shape
    every, exponent = np.arange(streams), np.broadcast_to(np.asarray(exponent, float), (streams,))
    out = {k: np.empty((streams, attempts)) for k in PER_LETTER}
    out.update({k: np.empty((streams, attempts), kind) for k, kind in dict(symbol=int, wanted=int, step=int, typed=bool, correct=bool).items()})
    if steps is not None:
        out["stepwise"] = np.empty((streams, attempts))
    states, at = language.start(streams), np.zeros(streams, int)
    for j in range(attempts):
        target = wanted[every, np.minimum(at, wanted.shape[1] - 1)]
        source = np.where(recorded[:, j] >= 0, recorded[:, j], target)  # exchanging a symbol with itself changes nothing
        log_prior = language.log_lookup(states) * exponent[:, None]
        p = np.exp2(log_prior - log_prior.max(-1, keepdims=True))
        p /= p.sum(-1, keepdims=True)
        q = np.stack([exchange(evidence[s, :, j], source, target) for s in range(amounts)])
        confident = (q * p).max(-1) / (q * p).sum(-1) >= (2.0 if stop is None else stop)
        step = np.where(confident.any(0), confident.argmax(0), amounts - 1)
        if steps is not None:
            before = np.concatenate([p[None], fuse(q, p[None])[:-1]])
            bets = np.stack([shared_bits(exchange(np.asarray(steps[s, :, j], float), source, target), before[s]) for s in range(amounts)])
            out["stepwise"][:, j] = np.where(np.arange(amounts)[:, None] <= step, bets, 0.0).sum(0)
        q = q[step, every]
        f = fuse(q, p)
        symbol, own = f.argmax(-1), q.argmax(-1)
        neural_bits, model_bits = bits_moved(f, q, p)
        typed = np.ones(streams, bool) if stop is None else confident.any(0)
        values = dict(shared=shared_bits(q, p), fused_confidence=f.max(-1), posterior_entropy=entropy_bits(f),
                      text_probability=np.log2(np.maximum(p[every, symbol], FLOOR)), neural_confidence=q.max(-1), disagreement=symbol != own,
                      unique_neural=neural_bits, unique_model=model_bits, symbol=symbol, wanted=target, step=step, typed=typed,
                      correct=typed & (symbol == target))
        for k, v in values.items():
            out[k][:, j] = v
        states = np.where(typed, language.advance(states, symbol), states)
        at += typed
    return out


def windows(values: dict, letters: int, typed_only: bool = True) -> dict:
    """Means over successive windows of ``letters`` typed letters (or attempts): {measure: list of arrays, one per stream}.
    ``ncf`` is the EEG's part of the bits summed over the window."""
    out = {k: [] for k in values if k not in ("typed", "symbol", "wanted", "step")}
    for s, typed in enumerate(values["typed"]):
        keep = np.flatnonzero(typed) if typed_only else np.arange(len(typed))
        keep = keep[:len(keep) // letters * letters].reshape(-1, letters)
        for k in out:
            out[k].append(values[k][s][keep].mean(1))
    if len({len(v) for v in out["shared"]}) == 1:
        out = {k: np.array(v) for k, v in out.items()}
        out["ncf"] = summed_share(out["unique_neural"], out["unique_model"])
    else:
        out["ncf"] = [summed_share(n, m) for n, m in zip(out["unique_neural"], out["unique_model"])]
    return out


def pair_matrix(attended: Sequence[np.ndarray], idle: Sequence[np.ndarray], direction: int) -> np.ndarray:
    """Chance that a window of participant i with attention reads better than one of participant j without it (ties count
    half), (participants, participants); NaN where one of them has no window."""
    out = np.full((len(attended), len(idle)), np.nan)
    for j, none in enumerate(idle):
        low = np.sort(direction * np.asarray(none, float))
        for i, some in enumerate(attended):
            if len(low) and len(some):
                x = direction * np.asarray(some, float)
                out[i, j] = (np.searchsorted(low, x, "left") + np.searchsorted(low, x, "right")).mean() / (2 * len(low))
    return out


def pooled_auroc(matrix, weights=None) -> float:
    """AUROC with one cut-off for everybody, every participant counting the same (or ``weights`` times)."""
    w = np.ones(len(matrix)) if weights is None else np.asarray(weights, float)
    pair, ok = np.outer(w, w), np.isfinite(matrix)
    return float((np.where(ok, matrix, 0.0) * pair).sum() / (pair * ok).sum())
