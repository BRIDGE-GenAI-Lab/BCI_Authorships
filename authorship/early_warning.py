"""Temporal NCF early warning: whether the neural contribution fraction, followed flash by flash, tells when
language-prior stopping is about to commit an error that the EEG would have avoided.

Unit, action and label
----------------------
The unit is one emission attempt of language-prior stopping (P1: commit at the first flash whose fused top
probability reaches tau, else at the last recorded flash, emitting the fused argmax), read at the flash t where P1
commits. A warning hands the attempt to neural-only stopping (P0) from flash t on the same flash sequence: it
commits at the first flash s >= t whose neural top probability reaches P0's threshold, else at the last recorded
flash (the cap every replayed rule has), and emits the neural argmax there. Each attempt is labelled by that
counterfactual on the same evidence:

* harm: P1 wrong and the hand-off right;
* benefit: P1 right and the hand-off wrong;
* neutral: both right or both wrong.

A policy warns on every attempt whose warning score, p(harm) - p(benefit), reaches a threshold; every other attempt
keeps P1's commit. On one attempt the policy's correctness minus P1's is +1 for a warned harm, -1 for a warned
benefit and 0 otherwise, so accuracy gain over P1 = harms averted - benefits lost exactly, under any weighting of
the attempts. A hand-off never commits before t, so warning more attempts never lowers the mean flashes.

Features (``ARM_COLUMNS``), read at flash t from flashes 1..t and the previous three characters
--------------------------------------------------------------------------------------------------
* Baseline arm (``BASELINE_COLUMNS``):
  - the ten conventional summaries at t (``stopping_models.FEATURES``, the same values): fused top probability
    and entropy, neural top probability, entropy and support, disagreement, prior support, prior top probability
    and entropy, and the flash index t;
  - the fused and neural margins (top minus second probability);
  - the position class, one-hot, read from what the speller knows at the commit: ``space`` when the character
    P1 is about to emit is a space, ``word_start`` when the context is empty or ends in a space, ``within_word``
    otherwise (the target is never read);
  - the attempt number of the character (1 in copy-spelling);
  - for fused and neural top probability, both margins, neural entropy and disagreement: the change over the last
    flash sequence (the value at t minus the value at flash t - L, L the flashes of one sequence of the recording,
    or minus the value at flash 1 when t <= L) and the running maximum over flashes 1..t;
  - the number of changes of the neural argmax over flashes 1..t and the flashes since its last change;
  - the mean fused top probability and disagreement at the commits of the previous three characters, with an
    indicator for an attempt that has no previous character (its means are entered as 0).
* NCF arm: the baseline arm plus the prior share (1 - NCF) at t; its change over the last sequence (same rule);
  its persistence, the number of consecutive flashes ending at t with a prior share below 0.5 (the flashes since
  it fell below 0.5; 0 when the share at t is at least 0.5); its mean over flashes 1..t; its crossings of 0.5
  over flashes 1..t; its mean at the commits of the previous three characters; and one indicator for a share
  that could not be computed. The prior share is undefined when both divergence terms are at most 1e-12
  (``source_shares``); every undefined value is entered as 0 with the indicator set, never as 0 alone, and the
  raw value is kept beside it (``prior_share_at_commit``).
* Divergence arm: the baseline arm plus D(f||q) and D(f||p) at t in bits, the two terms NCF is a function of.

Model and readout
-----------------
For each outer fold the model is fitted on the attempts of the fold's training participants only, from the
version of the attempt table calibrated for that fold. The learner is an L2 multinomial logistic regression on
standardised features, fitted to its optimum by Newton's method (``C_GRID`` searched by an inner
participant-grouped cross-validation over the training participants, the C with the lowest held-out weighted log
loss, the smaller C on a tie), the same search for every arm; gradient boosting (fixed settings) is the learner
sensitivity. Held-out participants are scored by their own fold's model. Each arm's policy curve sweeps the
warning threshold over the held-out scores; accuracy per attempt and mean flashes per attempt are
participant-weighted (mean of participant means). The curve is read by linear interpolation at the mean flashes
per attempt of P3v (fused threshold plus agreement with the neural argmax, neural argmax at the cap) on the same
participants, and never beyond its ends. Intervals come from participant-cluster bootstrap replicates in which
every fold model is fitted again on the drawn participants at the C its fold chose for the point estimate (a drawn
participant keeps its folds and carries its multiplicity as a weight). P1 and P2v are read at the same speed along
their threshold sweeps (``SWEEP_TAUS``) on the same attempts and weights; the best of them and P3v is the best simple
rule at that speed.

``conversational_attempts`` builds the attempts of the closed-loop replay under immediate correction with keyed
draws and the context continued from the correct prefix after a cap (``authorship.replay``): every rule sees the
same recording for the same (pass, participant, message, position, attempt), so P1's attempts and those of the
reference rules come from one set of draws.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from authorship.attribution import N_SYMBOLS, PROBABILITY_FLOOR
from authorship.calibration import apply_temperature
from authorship.flashes import posterior_path, sequence_index_from_membership, unpack_membership
from authorship.grid import SYMBOLS, symbol_index
from authorship.replay import MAX_ATTEMPTS, draw_key, keyed_generator
from authorship.sequential import calibrate_paths, replay_selection
from authorship.source_shares import source_shares
from authorship.stopping_models import FEATURES as TEN_SUMMARIES
from authorship.stopping_models import MATMUL_WARNING

LABELS = ("harm", "benefit", "neutral")
HARM, BENEFIT, NEUTRAL = 0, 1, 2
ARMS = ("baseline", "ncf", "divergence")
LEARNERS = ("logistic", "boosting")
C_GRID = (0.01, 0.1, 1.0, 10.0)
# Newton's method on the penalised multinomial log loss reaches its optimum in a few iterations; lbfgs at its
# default tolerance stops visibly short of it on these collinear features.
SOLVER = "newton-cholesky"
SOLVER_TOL = 1e-10
MAX_ITER = 1000
LOSS_FLOOR = 1e-15
REFIT_REPLICATES = 200
REACH_SHARE = 0.95
SHARE_HALF = 0.5
TARGET_RULE = "P3v"
REFERENCE_RULES = ("P0", "P2v", "P3v")
# Threshold sweeps of the simple rules read at the target speed (the conversational frontier grid of design 3);
# P2v keeps its tau_n at the fold's choice.
SWEEP_TAUS = (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.97, 0.99)
SWEEP_RULES = ("P1", "P2v")
BOOSTING = {"max_iter": 100, "learning_rate": 0.1, "early_stopping": False, "random_state": 0}

TEMPORAL_SIGNALS = ("fused_top_p", "neural_top_p", "fused_margin", "neural_margin", "neural_entropy_bits",
                    "disagreement")
POSITION_COLUMNS = ("position_space", "position_word_start", "position_within_word")
BASELINE_COLUMNS = (
    tuple(TEN_SUMMARIES)
    + ("fused_margin", "neural_margin")
    + POSITION_COLUMNS
    + ("attempt",)
    + tuple(f"{name}_change" for name in TEMPORAL_SIGNALS)
    + tuple(f"{name}_max" for name in TEMPORAL_SIGNALS)
    + ("neural_argmax_changes", "flashes_since_neural_argmax_change",
       "fused_top_p_mean3", "disagreement_mean3", "no_previous_character")
)
NCF_COLUMNS = ("prior_share", "prior_share_change", "prior_share_persistence", "prior_share_cumulative_mean",
               "prior_share_crossings", "prior_share_mean3", "prior_share_missing")
DIVERGENCE_COLUMNS = ("d_fused_reference_bits", "d_fused_prior_bits")
ARM_COLUMNS = {
    "baseline": BASELINE_COLUMNS,
    "ncf": BASELINE_COLUMNS + NCF_COLUMNS,
    "divergence": BASELINE_COLUMNS + DIVERGENCE_COLUMNS,
}
ALL_COLUMNS = BASELINE_COLUMNS + NCF_COLUMNS + DIVERGENCE_COLUMNS
_ARM_INDEX = {arm: np.array([ALL_COLUMNS.index(c) for c in columns]) for arm, columns in ARM_COLUMNS.items()}


class Thresholds(NamedTuple):
    """The thresholds of one participant (or fold): P1's tau, P0's tau, P2v's tau and tau_n, and P3v's tau."""

    p1: float
    p0: float
    p2v: float
    p2v_tau_n: float
    p3v: float


# ---------------------------------------------------------------- per-flash signals


def _entropy_bits(rows: np.ndarray) -> np.ndarray:
    return -np.sum(rows * np.log2(rows), axis=-1)


def flash_signals(path, priors, beta: float = 1.0) -> dict:
    """Per-flash signals of one recording under K priors, each (K, R) unless noted.

    The ten conventional summaries are computed exactly as ``stopping_models.flash_signals`` computes them
    (probabilities floored at 1e-12); ``commit_*`` are the quantities the replay engine
    (``sequential.replay_selection``) commits on, read from the unfloored rows.
    """
    neural = np.asarray(path, dtype=float)
    if neural.ndim != 2 or neural.shape[1] != N_SYMBOLS or len(neural) < 1:
        raise ValueError(f"path must have shape (n_flashes >= 1, {N_SYMBOLS})")
    prior_rows = np.asarray(priors, dtype=float)
    if prior_rows.ndim == 1:
        prior_rows = prior_rows[None, :]
    if prior_rows.ndim != 2 or prior_rows.shape[1] != N_SYMBOLS:
        raise ValueError(f"priors must have shape (36,) or (K, {N_SYMBOLS})")
    n_priors, n_rows = len(prior_rows), len(neural)
    shares = source_shares(np.tile(neural, (n_priors, 1)), np.repeat(prior_rows, n_rows, axis=0), beta)
    fused = shares["fused"].reshape(n_priors, n_rows, N_SYMBOLS)
    reference = np.asarray(shares["reference"]).reshape(n_priors, n_rows, N_SYMBOLS)[0]
    f = np.maximum(fused, PROBABILITY_FLOOR)
    q = np.maximum(reference, PROBABILITY_FLOOR)
    p = np.maximum(prior_rows, PROBABILITY_FLOOR)
    fused_argmax = f.argmax(axis=-1)
    neural_argmax = q.argmax(axis=-1)
    shape = (n_priors, n_rows)
    f_sorted = np.sort(f, axis=-1)
    q_sorted = np.sort(q, axis=-1)
    commit_fused_argmax = fused.argmax(axis=-1)
    return {
        "fused_top_p": np.take_along_axis(f, fused_argmax[..., None], axis=-1)[..., 0],
        "fused_entropy_bits": _entropy_bits(f),
        "neural_top_p": np.broadcast_to(q.max(axis=-1), shape),
        "neural_entropy_bits": np.broadcast_to(_entropy_bits(q), shape),
        "neural_support": q[np.arange(n_rows)[None, :], fused_argmax],
        "disagreement": (fused_argmax != neural_argmax[None, :]).astype(float),
        "prior_support": np.take_along_axis(p, fused_argmax, axis=1),
        "prior_top_p": np.broadcast_to(p.max(axis=-1)[:, None], shape),
        "prior_entropy_bits": np.broadcast_to(_entropy_bits(p)[:, None], shape),
        "flash_index": np.broadcast_to(np.arange(1, n_rows + 1, dtype=float), shape),
        "fused_margin": f_sorted[..., -1] - f_sorted[..., -2],
        "neural_margin": np.broadcast_to(q_sorted[:, -1] - q_sorted[:, -2], shape),
        "prior_share": shares["prior_share"].reshape(shape),
        "d_fused_reference_bits": shares["d_fused_reference_bits"].reshape(shape),
        "d_fused_prior_bits": shares["d_fused_prior_bits"].reshape(shape),
        "fused_argmax": fused_argmax,
        "neural_argmax": neural_argmax,
        "commit_fused_top": fused.max(axis=-1),
        "commit_fused_argmax": commit_fused_argmax,
        "commit_neural_top": neural.max(axis=-1),
        "commit_neural_argmax": neural.argmax(axis=-1),
        "commit_neural_support": neural[np.arange(n_rows)[None, :], commit_fused_argmax],
    }


def _first_index(satisfied: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Zero-based first satisfying flash of every row of a (K, R) array, else R - 1, and whether it was capped."""
    reached = satisfied.any(axis=-1)
    return np.where(reached, satisfied.argmax(axis=-1), satisfied.shape[-1] - 1), ~reached


def _next_index(satisfied: np.ndarray) -> np.ndarray:
    """For every flash i of an (R,) array, the first flash j >= i that satisfies, else R."""
    n = len(satisfied)
    positions = np.where(satisfied, np.arange(n), n)
    return np.minimum.accumulate(positions[::-1])[::-1]


def sequence_change(values: np.ndarray, t_index: np.ndarray, sequence_length: int) -> np.ndarray:
    """values[k, t] - values[k, max(0, t - L)] for every row k of a (K, R) array (zero-based t)."""
    rows = np.arange(len(t_index))
    base = np.maximum(0, np.asarray(t_index) - int(sequence_length))
    return values[rows, t_index] - values[rows, base]


def share_history(share: np.ndarray, t_index: int) -> tuple[int, int, float]:
    """(persistence, crossings, cumulative mean) of the prior share over flashes 1..t (zero-based ``t_index``).

    Persistence: consecutive flashes ending at t with a share below 0.5 (a missing share ends the run).
    Crossings: changes of side of 0.5 between consecutive defined shares. Cumulative mean: over defined shares,
    NaN when none is defined."""
    window = np.asarray(share[: int(t_index) + 1], dtype=float)
    defined = np.isfinite(window)
    values = window[defined]
    cumulative = float(np.mean(values)) if len(values) else float("nan")
    sides = values >= SHARE_HALF
    crossings = int(np.count_nonzero(sides[1:] != sides[:-1]))
    below = np.where(defined, window < SHARE_HALF, False)
    persistence = 0
    for flag in below[::-1]:
        if not flag:
            break
        persistence += 1
    return persistence, crossings, cumulative


def argmax_history(argmax: np.ndarray, t_index: int) -> tuple[int, int]:
    """(changes of the argmax over flashes 1..t, flashes since its last change; t if it never changed)."""
    window = np.asarray(argmax[: int(t_index) + 1])
    changed = np.flatnonzero(window[1:] != window[:-1]) + 1
    last = int(changed[-1]) if len(changed) else 0
    return int(len(changed)), int(t_index) - last


def label_of(p1_correct: bool, handoff_correct: bool) -> int:
    """harm (P1 wrong, hand-off right), benefit (P1 right, hand-off wrong) or neutral."""
    if not p1_correct and handoff_correct:
        return HARM
    if p1_correct and not handoff_correct:
        return BENEFIT
    return NEUTRAL


def _position(emitted: str, context: str) -> tuple[float, float, float]:
    if emitted == " ":
        return 1.0, 0.0, 0.0
    if context == "" or context.endswith(" "):
        return 0.0, 1.0, 0.0
    return 0.0, 0.0, 1.0


def unit_rows(path, priors, target: int, thresholds: Thresholds, *, sequence_length: int, contexts: Sequence[str],
              attempt: int = 1, beta: float = 1.0, references: bool = True, emitted_references: bool = False) -> List[dict]:
    """One attempt row per prior (context) of one recording: P1's commit, the hand-off, the label and the
    features at the commit (without the previous-character means, which ``attempt_table`` adds).

    ``path`` is the calibrated (R, 36) neural posterior after each flash and ``priors`` the (K, 36) calibrated
    priors, one per context. With ``references`` the commits of P0, P2v and P3v on the same flashes are added
    (``p0_flashes``, ``p0_correct`` and so on), and the commits of P1 and P2v at every threshold of ``SWEEP_TAUS``
    (``sweep_P1_<i>_flashes``, ``sweep_P1_<i>_correct``, ``sweep_P2v_<i>_...``; P2v at the given tau_n). With
    ``emitted_references`` (needs ``references``) the symbol each reference commit emits is added as well
    (``p0_emitted``, ``p3v_emitted``, ``p2v_emitted``); off by default, so no other row changes."""
    s = flash_signals(path, priors, beta)
    n_priors, n_rows = s["fused_top_p"].shape
    if len(contexts) != n_priors:
        raise ValueError("one context per prior")
    if int(sequence_length) < 1:
        raise ValueError("sequence_length must be at least 1")
    target = int(target)
    rows_k = np.arange(n_priors)
    t_index, p1_capped = _first_index(s["commit_fused_top"] >= thresholds.p1)
    p1_emit = s["commit_fused_argmax"][rows_k, t_index]
    neural_ok = s["commit_neural_top"] >= thresholds.p0
    following = _next_index(neural_ok)[t_index]
    handoff_capped = following >= n_rows
    handoff_index = np.where(handoff_capped, n_rows - 1, following)
    handoff_emit = s["commit_neural_argmax"][handoff_index]
    extra = {}
    if references:
        p0_index, p0_capped = _first_index(neural_ok[None, :])
        agree = s["commit_fused_argmax"] == s["commit_neural_argmax"][None, :]
        p3_index, p3_capped = _first_index((s["commit_fused_top"] >= thresholds.p3v) & agree)
        p2_index, p2_capped = _first_index((s["commit_fused_top"] >= thresholds.p2v)
                                           & (s["commit_neural_support"] >= thresholds.p2v_tau_n))
        neural_argmax = s["commit_neural_argmax"]
        p0_emit = neural_argmax[p0_index[0]]
        p3_emit = np.where(p3_capped, neural_argmax[p3_index], s["commit_fused_argmax"][rows_k, p3_index])
        p2_emit = np.where(p2_capped, neural_argmax[p2_index], s["commit_fused_argmax"][rows_k, p2_index])
        extra = {"p0": (np.full(n_priors, p0_index[0]), np.full(n_priors, p0_emit)),
                 "p3v": (p3_index, p3_emit), "p2v": (p2_index, p2_emit)}
        taus = np.asarray(SWEEP_TAUS)
        reached = s["commit_fused_top"][:, None, :] >= taus[None, :, None]
        support = (s["commit_neural_support"] >= thresholds.p2v_tau_n)[:, None, :]
        for rule, satisfied, fallback in (("P1", reached, "fused"), ("P2v", reached & support, "neural")):
            index, capped = _first_index(satisfied)
            fused_emit = np.take_along_axis(s["commit_fused_argmax"], index, axis=1)
            emit = fused_emit if fallback == "fused" else np.where(capped, neural_argmax[index], fused_emit)
            for i in range(len(taus)):
                extra[f"sweep_{rule}_{i}"] = (index[:, i], emit[:, i])

    changes = {name: sequence_change(np.asarray(s[name]), t_index, sequence_length) for name in TEMPORAL_SIGNALS}
    maxima = {name: np.maximum.accumulate(np.asarray(s[name]), axis=-1)[rows_k, t_index] for name in TEMPORAL_SIGNALS}
    share_change = sequence_change(s["prior_share"], t_index, sequence_length)
    out = []
    for k in range(n_priors):
        t = int(t_index[k])
        p1_correct = bool(p1_emit[k] == target)
        handoff_correct = bool(handoff_emit[k] == target)
        label = label_of(p1_correct, handoff_correct)
        emitted = SYMBOLS[int(p1_emit[k])]
        persistence, crossings, cumulative = share_history(s["prior_share"][k], t)
        n_changes, since = argmax_history(s["neural_argmax"], t)
        share_at = float(s["prior_share"][k, t])
        row = {
            "context_index": k,
            "context": str(contexts[k]),
            "attempt": float(attempt),
            "target": SYMBOLS[target],
            "sequence_length": int(sequence_length),
            "n_flashes_recorded": n_rows,
            "p1_flashes": t + 1,
            "p1_capped": bool(p1_capped[k]),
            "p1_emitted": emitted,
            "p1_correct": p1_correct,
            "handoff_flashes": int(handoff_index[k]) + 1,
            "handoff_capped": bool(handoff_capped[k]),
            "handoff_emitted": SYMBOLS[int(handoff_emit[k])],
            "handoff_correct": handoff_correct,
            "label": label,
            "label_name": LABELS[label],
        }
        for name in TEN_SUMMARIES:
            row[name] = float(s[name][k, t])
        row["fused_margin"] = float(s["fused_margin"][k, t])
        row["neural_margin"] = float(s["neural_margin"][k, t])
        row.update(zip(POSITION_COLUMNS, _position(emitted, str(contexts[k]))))
        for name in TEMPORAL_SIGNALS:
            row[f"{name}_change"] = float(changes[name][k])
            row[f"{name}_max"] = float(maxima[name][k])
        row["neural_argmax_changes"] = float(n_changes)
        row["flashes_since_neural_argmax_change"] = float(since)
        missing = not (np.isfinite(share_at) and np.isfinite(share_change[k]) and np.isfinite(cumulative))
        row.update({
            "prior_share_at_commit": share_at,
            "prior_share": share_at if np.isfinite(share_at) else 0.0,
            "prior_share_change": float(share_change[k]) if np.isfinite(share_change[k]) else 0.0,
            "prior_share_persistence": float(persistence),
            "prior_share_cumulative_mean": cumulative if np.isfinite(cumulative) else 0.0,
            "prior_share_crossings": float(crossings),
            "prior_share_missing": 1.0 if missing else 0.0,
            "d_fused_reference_bits": float(s["d_fused_reference_bits"][k, t]),
            "d_fused_prior_bits": float(s["d_fused_prior_bits"][k, t]),
        })
        for name, (index, emit) in extra.items():
            row[f"{name}_flashes"] = int(index[k]) + 1
            row[f"{name}_correct"] = bool(emit[k] == target)
            if emitted_references and not name.startswith("sweep_"):
                row[f"{name}_emitted"] = SYMBOLS[int(emit[k])]
        out.append(row)
    return out


def _previous_means(values: np.ndarray, starts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean of the defined values among the previous three rows of each row's group, and how many rows precede it
    (at most three). ``starts`` holds, for every row, the position of its group's first row."""
    n = len(values)
    means = np.full(n, np.nan)
    previous = np.zeros(n, dtype=int)
    for i in range(n):
        low = max(int(starts[i]), i - 3)
        previous[i] = i - low
        window = values[low:i]
        window = window[np.isfinite(window)]
        if len(window):
            means[i] = float(np.mean(window))
    return means, previous


def attempt_table(rows: Sequence[dict], *, history_group: Sequence[str], history_order: Sequence[str]) -> pd.DataFrame:
    """One row per P1 attempt, with the previous-three-character means added.

    The previous characters of an attempt are the attempts before it in its ``history_group`` (a recording run
    under one context in copy-spelling, a message of one pass in the conversational replay), ordered by
    ``history_order``. Returns the rows in their given order."""
    frame = pd.DataFrame(list(rows))
    if frame.empty:
        raise ValueError("no attempts")
    group, order = list(history_group), list(history_order)
    ordered = frame.sort_values(group + order, kind="mergesort")
    codes = ordered.groupby(group, sort=False).ngroup().to_numpy()
    first = np.r_[True, codes[1:] != codes[:-1]]
    starts = np.maximum.accumulate(np.where(first, np.arange(len(codes)), 0))
    top, previous = _previous_means(ordered["fused_top_p"].to_numpy(dtype=float), starts)
    disagreement, _ = _previous_means(ordered["disagreement"].to_numpy(dtype=float), starts)
    share, _ = _previous_means(ordered["prior_share_at_commit"].to_numpy(dtype=float), starts)
    none = previous == 0
    added = pd.DataFrame({
        "fused_top_p_mean3": np.where(none, 0.0, top),
        "disagreement_mean3": np.where(none, 0.0, disagreement),
        "no_previous_character": none.astype(float),
        "prior_share_mean3": np.where(np.isfinite(share), share, 0.0),
        "_share_mean3_missing": (~none & ~np.isfinite(share)).astype(float),
        "n_previous_characters": previous,
    }, index=ordered.index)
    frame = frame.join(added)
    frame["prior_share_missing"] = np.maximum(frame["prior_share_missing"], frame.pop("_share_mean3_missing"))
    return frame


def features(table: pd.DataFrame, arm: str) -> np.ndarray:
    """The (attempts, k) feature matrix of one arm (``ARM_COLUMNS``); refuses a missing value."""
    if arm not in ARM_COLUMNS:
        raise ValueError(f"arm must be one of {ARMS}, got {arm!r}")
    matrix = table[list(ARM_COLUMNS[arm])].to_numpy(dtype=float)
    if not np.isfinite(matrix).all():
        raise ValueError(f"the {arm} features hold a missing value: code it with its indicator first")
    return matrix


def references_from_table(table: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """The reference rules committed on the recordings of the table's own attempts (P0, P2v and P3v), as the
    (participant, correct, n_flashes) frames ``prepare`` takes."""
    return {rule: pd.DataFrame({"participant": table["participant"].to_numpy(),
                                "correct": table[f"{rule.lower()}_correct"].to_numpy(dtype=float),
                                "n_flashes": table[f"{rule.lower()}_flashes"].to_numpy(dtype=float)})
            for rule in REFERENCE_RULES}


# ---------------------------------------------------------------- conversational attempts


def recording_sequence_length(masks) -> int:
    """Flashes in the first sequence of a recording (every symbol lit twice per sequence)."""
    index = sequence_index_from_membership(unpack_membership(np.asarray(masks, dtype=np.int64)))
    return int(np.count_nonzero(index == index[0]))


def _rule_spec(rule: str, thresholds: Thresholds) -> dict:
    if rule == "P0":
        return {"rule": "P0", "tau": thresholds.p0}
    if rule == "P3v":
        return {"rule": "P3", "tau": thresholds.p3v, "cap_fallback": "neural"}
    if rule == "P2v":
        return {"rule": "P2", "tau": thresholds.p2v, "tau_n": thresholds.p2v_tau_n, "cap_fallback": "neural"}
    raise ValueError(f"no reference rule {rule!r}")


def conversational_attempts(messages, banks: Mapping, prior_of: Callable, thresholds_of: Mapping,
                            partial_temperatures, prior_temperature: Mapping, *, passes: Sequence[int],
                            max_attempts: int = MAX_ATTEMPTS, beta: float = 1.0,
                            reference_rules: Sequence[str] = REFERENCE_RULES):
    """P1's attempts (an ``attempt_table``) and the reference rules' attempts of the closed-loop replay.

    Immediate correction, keyed draws and the context continued from the correct prefix after a cap: the
    context of position i is ``text[:i]``, a wrong commit is reselected with the keyed draw of the next attempt
    (never a recording the character already had) until it is right or ``max_attempts`` is reached. The draws,
    the partial-flash calibration and the commit are those of ``replay.replay_batch`` with
    ``draw_keying="keyed"``, ``policy="immediate"`` and ``cap_context="correct_prefix"``.

    ``messages`` are (participant, message_id, text); ``prior_of(contexts)`` returns raw priors (a
    ``replay.PriorCache`` without a scorer raises on a context it lacks); ``thresholds_of`` and
    ``prior_temperature`` map each participant to its ``Thresholds`` and prior temperature. Returns
    (table, {rule: DataFrame of its attempts with n_flashes, correct, capped}). The table also holds P0, P2v
    and P3v committed on the recording of each of P1's attempts (``references_from_table``), the comparators read
    on the same attempts as the warning policies; the returned rule attempts are each rule's own closed-loop
    attempts."""
    rows: List[dict] = []
    reference_rows: Dict[str, List[dict]] = {rule: [] for rule in reference_rules}

    def attempt_evidence(bank, key, target, used, participant):
        draw = bank.draw(target, exclude=used, rng=keyed_generator(key, "draws"))
        path = posterior_path(draw.scores, unpack_membership(draw.masks), draw.use)
        calibrated = calibrate_paths([path], np.array([participant]), partial_temperatures)[0]
        return draw, calibrated

    for pass_index in passes:
        for participant, message_id, text in messages:
            thresholds = thresholds_of[participant]
            temperature = float(prior_temperature[participant])
            bank = banks[participant]
            for position in range(len(text)):
                context = text[:position]
                prior = apply_temperature(np.asarray(prior_of([context])[0], dtype=float), temperature)
                target = symbol_index(text[position])
                keys = {"pass_index": int(pass_index), "participant": participant, "message_id": str(message_id),
                        "position": position}
                used: List[int] = []
                for attempt in range(1, int(max_attempts) + 1):
                    key = draw_key(pass_index, participant, message_id, position, attempt)
                    draw, calibrated = attempt_evidence(bank, key, target, used, participant)
                    row = unit_rows(calibrated, prior[None, :], target, thresholds,
                                    sequence_length=recording_sequence_length(draw.masks), contexts=[context],
                                    attempt=attempt, beta=beta, references=True)[0]
                    row.update(keys, attempt=attempt, relabeled=bool(draw.relabeled),
                               source_relative_path=draw.relative_path, source_trial_number=int(draw.trial_number))
                    rows.append(row)
                    if row["p1_correct"] or attempt == max_attempts:
                        break
                    used.append(int(draw.source_index))
                for rule in reference_rules:
                    spec = _rule_spec(rule, thresholds)
                    used = []
                    for attempt in range(1, int(max_attempts) + 1):
                        key = draw_key(pass_index, participant, message_id, position, attempt)
                        draw, calibrated = attempt_evidence(bank, key, target, used, participant)
                        commit = replay_selection(calibrated, prior, **spec)
                        correct = bool(commit.emitted == target)
                        reference_rows[rule].append({**keys, "attempt": attempt, "n_flashes": int(commit.n_flashes),
                                                     "correct": correct, "capped": bool(commit.capped)})
                        if correct or attempt == max_attempts:
                            break
                        used.append(int(draw.source_index))
    table = attempt_table(rows, history_group=["pass_index", "participant", "message_id"],
                          history_order=["position", "attempt"])
    return table, {rule: pd.DataFrame(values) for rule, values in reference_rows.items()}


# ---------------------------------------------------------------- the warning model


@dataclass
class WarningModel:
    """A fitted warning model: probabilities of harm, benefit and neutral, and the score p(harm) - p(benefit)."""

    learner: str
    classes: np.ndarray
    C: Optional[float] = None
    losses: Dict[float, float] = field(default_factory=dict)
    mean: Optional[np.ndarray] = None
    scale: Optional[np.ndarray] = None
    coef: Optional[np.ndarray] = None
    intercept: Optional[np.ndarray] = None
    estimator: object = None
    n_iter: Optional[int] = None
    fold: Optional[int] = None
    training_participants: tuple = ()
    test_participants: tuple = ()
    inner_folds_used: list = field(default_factory=list)
    n_rows: int = 0
    class_counts: Dict[str, float] = field(default_factory=dict)

    def probabilities(self, x) -> np.ndarray:
        matrix = np.asarray(x, dtype=float)
        out = np.zeros((len(matrix), len(LABELS)))
        if len(self.classes) == 1:
            out[:, int(self.classes[0])] = 1.0
            return out
        if self.learner == "boosting":
            out[:, self.classes.astype(int)] = self.estimator.predict_proba(matrix)
            return out
        scaled = (matrix - self.mean) / self.scale
        logits = np.einsum("nd,cd->nc", scaled, self.coef, optimize=False) + self.intercept
        if self.coef.shape[0] == 1:
            positive = 1.0 / (1.0 + np.exp(-logits[:, 0]))
            out[:, int(self.classes[0])] = 1.0 - positive
            out[:, int(self.classes[1])] = positive
            return out
        logits = logits - logits.max(axis=1, keepdims=True)
        weights = np.exp(logits)
        out[:, self.classes.astype(int)] = weights / weights.sum(axis=1, keepdims=True)
        return out

    def score(self, x) -> np.ndarray:
        probabilities = self.probabilities(x)
        return probabilities[:, HARM] - probabilities[:, BENEFIT]


def _fit(x: np.ndarray, y: np.ndarray, w: np.ndarray, learner: str, c: Optional[float]) -> WarningModel:
    classes = np.unique(y)
    counts = {LABELS[int(label)]: float(w[y == label].sum()) for label in classes}
    if len(classes) == 1:
        return WarningModel(learner, classes, C=c, n_rows=len(y), class_counts=counts)
    if learner == "boosting":
        estimator = HistGradientBoostingClassifier(**BOOSTING)
        estimator.fit(x, y, sample_weight=w)
        return WarningModel(learner, np.asarray(estimator.classes_), estimator=estimator, n_rows=len(y),
                            class_counts=counts)
    classifier = LogisticRegression(C=float(c), solver=SOLVER, tol=SOLVER_TOL, max_iter=MAX_ITER)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=MATMUL_WARNING, category=RuntimeWarning)
        scaler = StandardScaler().fit(x, sample_weight=w)
        classifier.fit((x - scaler.mean_) / scaler.scale_, y, sample_weight=w)
    return WarningModel(learner, np.asarray(classifier.classes_), C=float(c), mean=scaler.mean_.copy(),
                        scale=scaler.scale_.copy(), coef=classifier.coef_.copy(),
                        intercept=classifier.intercept_.copy(), n_iter=int(np.max(classifier.n_iter_)),
                        n_rows=len(y), class_counts=counts)


def choose_c(x, y, w, inner_folds, c_grid: Sequence[float] = C_GRID) -> tuple[float, Dict[float, float]]:
    """The C of ``c_grid`` with the lowest weighted log loss on the held-out inner folds (the smaller on a tie)."""
    folds = sorted(set(np.asarray(inner_folds).tolist()))
    if len(folds) < 2:
        raise ValueError("the inner cross-validation needs at least two inner folds")
    losses = {}
    for c in c_grid:
        total, weight = 0.0, 0.0
        for fold in folds:
            train, test = inner_folds != fold, inner_folds == fold
            model = _fit(x[train], y[train], w[train], "logistic", c)
            probabilities = model.probabilities(x[test])[np.arange(int(test.sum())), y[test]]
            total += float(np.sum(w[test] * -np.log(np.maximum(probabilities, LOSS_FLOOR))))
            weight += float(np.sum(w[test]))
        losses[float(c)] = total / weight
    chosen = min(c_grid, key=lambda c: (losses[float(c)], c))
    return float(chosen), losses


def fit_warning_model(x, y, w, inner_folds, *, learner: str = "logistic", fixed_c: Optional[float] = None) -> WarningModel:
    """A warning model on one training set: C by ``choose_c`` (or ``fixed_c``) for the logistic learner."""
    if learner not in LEARNERS:
        raise ValueError(f"learner must be one of {LEARNERS}, got {learner!r}")
    x, y, w = np.asarray(x, dtype=float), np.asarray(y, dtype=int), np.asarray(w, dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("training features must be finite")
    if learner == "boosting":
        return _fit(x, y, w, learner, None)
    losses: Dict[float, float] = {}
    c = fixed_c
    if c is None:
        c, losses = choose_c(x, y, w, np.asarray(inner_folds))
    model = _fit(x, y, w, learner, c)
    model.losses = losses
    return model


# ---------------------------------------------------------------- folds, versions and readout


@dataclass
class Version:
    """The attempts of every participant under one outer fold's calibration, grouped by participant."""

    X: np.ndarray
    label: np.ndarray
    p1_correct: np.ndarray
    handoff_correct: np.ndarray
    p1_flashes: np.ndarray
    handoff_flashes: np.ndarray
    start: np.ndarray
    stop: np.ndarray
    inner_fold: np.ndarray
    references: Dict[str, tuple]
    sweeps: Dict[str, tuple] = field(default_factory=dict)


@dataclass
class Prepared:
    participants: np.ndarray
    folds: np.ndarray
    versions: Dict[int, Version]


def prepare(versions: Mapping[int, pd.DataFrame], references: Mapping[int, Mapping[str, pd.DataFrame]],
            folds: Mapping[str, int], inner_folds: Mapping[int, Mapping[str, int]]) -> Prepared:
    """Arrays of every version: ``versions[k]`` holds every participant's attempts under fold k's calibration,
    ``references[k][rule]`` the reference rules' attempts (participant, correct, n_flashes), ``folds`` each
    participant's outer fold and ``inner_folds[k]`` the inner fold of each of fold k's training participants."""
    participants = np.array(sorted(folds, key=str), dtype=object)
    fold = np.array([int(folds[p]) for p in participants])
    position = {p: i for i, p in enumerate(participants)}
    out = {}
    for k, table in versions.items():
        owner = table["participant"].map(position)
        if owner.isna().any():
            raise ValueError(f"version {k} holds a participant without a fold")
        order = np.argsort(owner.to_numpy(dtype=int), kind="mergesort")
        sorted_owner = owner.to_numpy(dtype=int)[order]
        start = np.searchsorted(sorted_owner, np.arange(len(participants)), side="left")
        stop = np.searchsorted(sorted_owner, np.arange(len(participants)), side="right")
        if (stop == start).any():
            raise ValueError(f"version {k} lacks attempts of {list(participants[stop == start])[:5]}")
        ordered = table.iloc[order]
        matrix = ordered[list(ALL_COLUMNS)].to_numpy(dtype=float)
        if not np.isfinite(matrix).all():
            raise ValueError(f"version {k} holds a missing feature value")
        inner = np.full(len(participants), -1, dtype=int)
        for i, p in enumerate(participants):
            if fold[i] != k:
                if p not in inner_folds[k]:
                    raise ValueError(f"training participant {p} of fold {k} has no inner fold")
                inner[i] = int(inner_folds[k][p])
        refs = {}
        for rule, frame in references[k].items():
            means = frame.groupby("participant")[["correct", "n_flashes"]].mean()
            missing = [p for p in participants if p not in means.index]
            if missing:
                raise ValueError(f"rule {rule} of version {k} lacks {missing[:5]}")
            means = means.loc[list(participants)]
            refs[rule] = (means["correct"].to_numpy(dtype=float), means["n_flashes"].to_numpy(dtype=float))
        sweeps = {}
        for rule in SWEEP_RULES:
            names = [f"sweep_{rule}_{i}_{kind}" for kind in ("correct", "flashes") for i in range(len(SWEEP_TAUS))]
            if not set(names) <= set(table.columns):
                continue
            means = table.groupby("participant")[names].mean().loc[list(participants)]
            correct = means[names[: len(SWEEP_TAUS)]].to_numpy(dtype=float)
            flashes = means[names[len(SWEEP_TAUS):]].to_numpy(dtype=float)
            sweeps[rule] = (correct, flashes)
        out[int(k)] = Version(
            X=np.ascontiguousarray(matrix), label=ordered["label"].to_numpy(dtype=int),
            p1_correct=ordered["p1_correct"].to_numpy(dtype=float),
            handoff_correct=ordered["handoff_correct"].to_numpy(dtype=float),
            p1_flashes=ordered["p1_flashes"].to_numpy(dtype=float),
            handoff_flashes=ordered["handoff_flashes"].to_numpy(dtype=float),
            start=start, stop=stop, inner_fold=inner, references=refs, sweeps=sweeps)
    return Prepared(participants, fold, out)


def _rows(version: Version, members: np.ndarray) -> np.ndarray:
    return np.concatenate([np.arange(version.start[i], version.stop[i]) for i in members])


def fit_fold_models(prep: Prepared, arm: str, multiplicity, *, learner: str = "logistic",
                    fixed_c: Optional[Mapping[int, float]] = None) -> Dict[int, WarningModel]:
    """One model per outer fold that holds a drawn participant, fitted on fold k's version of the drawn training
    participants' attempts only (a participant drawn m times weighs m)."""
    m = np.asarray(multiplicity, dtype=float)
    columns = _ARM_INDEX[arm]
    models = {}
    for k in sorted(prep.versions):
        test = np.flatnonzero((prep.folds == k) & (m > 0))
        train = np.flatnonzero((prep.folds != k) & (m > 0))
        if not len(test):
            continue
        version = prep.versions[k]
        rows = _rows(version, train)
        owner = np.concatenate([np.full(version.stop[i] - version.start[i], i) for i in train])
        model = fit_warning_model(version.X[rows][:, columns], version.label[rows], m[owner],
                                  version.inner_fold[owner], learner=learner,
                                  fixed_c=None if fixed_c is None else fixed_c[k])
        model.fold = k
        model.training_participants = tuple(prep.participants[train].tolist())
        model.test_participants = tuple(prep.participants[prep.folds == k].tolist())
        model.inner_folds_used = sorted(set(version.inner_fold[train].tolist()))
        models[k] = model
    return models


def fit_records(models: Mapping[int, WarningModel]) -> dict:
    """What every fold model was fitted on and chose, for the digest."""
    return {
        str(k): {
            "learner": model.learner,
            "C": model.C,
            "inner_log_loss_by_C": {str(c): v for c, v in model.losses.items()},
            "n_training_rows": model.n_rows,
            "n_training_participants": len(set(model.training_participants)),
            "n_test_participants_in_training": len(set(model.training_participants) & set(model.test_participants)),
            "training_class_weight": model.class_counts,
            "n_iter": model.n_iter,
            "inner_folds_used": model.inner_folds_used,
        }
        for k, model in models.items()
    }


def policy_curve(scores, p1_correct, handoff_correct, p1_flashes, handoff_flashes, weights) -> dict:
    """The warning policy at every threshold over the scores (warn when score >= threshold), from no warning
    (threshold +inf) to every attempt warned. ``weights`` weigh the attempts (participant-weighted means: each
    participant's attempts share its weight). Returns arrays over the thresholds: accuracy, mean_flashes,
    harms_averted, benefits_lost and warned_share."""
    s = np.asarray(scores, dtype=float)
    p1, handoff = np.asarray(p1_correct, dtype=float), np.asarray(handoff_correct, dtype=float)
    f1, fh = np.asarray(p1_flashes, dtype=float), np.asarray(handoff_flashes, dtype=float)
    w = np.asarray(weights, dtype=float)
    if not np.isfinite(s).all():
        raise ValueError("scores must be finite")
    if (fh < f1).any():
        raise ValueError("a hand-off commits before P1")
    order = np.argsort(-s, kind="mergesort")
    ranked = s[order]
    ends = np.r_[np.flatnonzero(ranked[1:] != ranked[:-1]), len(ranked) - 1] if len(ranked) else np.array([], int)
    harm = ((p1 == 0) & (handoff == 1)).astype(float)
    benefit = ((p1 == 1) & (handoff == 0)).astype(float)

    def cumulative(values):
        return np.r_[0.0, np.cumsum((w * values)[order])[ends]]

    return {
        "threshold": np.r_[np.inf, ranked[ends]],
        "accuracy": float(np.sum(w * p1)) + cumulative(handoff - p1),
        "mean_flashes": float(np.sum(w * f1)) + cumulative(fh - f1),
        "harms_averted": cumulative(harm),
        "benefits_lost": cumulative(benefit),
        "warned_share": cumulative(np.ones_like(s)),
    }


def _bracket(x: np.ndarray, target: float):
    """(low, high, weight) to read a non-decreasing curve at ``target``, or None outside it; on a flat stretch
    the first point reaching the target is read."""
    if target < x[0] or target > x[-1]:
        return None
    high = int(np.searchsorted(x, target, side="left"))
    if x[high] == target:
        return high, high, 0.0
    low = high - 1
    return low, high, float((target - x[low]) / (x[high] - x[low]))


CURVE_VALUES = ("accuracy", "mean_flashes", "harms_averted", "benefits_lost", "warned_share")


def read_curve(curve: dict, target: float) -> Optional[dict]:
    """A policy curve read at mean flashes ``target`` by linear interpolation; None outside its range."""
    if not np.isfinite(target):
        return None
    bracket = _bracket(curve["mean_flashes"], float(target))
    if bracket is None:
        return None
    low, high, weight = bracket
    return {name: float(curve[name][low] + weight * (curve[name][high] - curve[name][low])) for name in CURVE_VALUES}


def _auroc(positive: np.ndarray, scores: np.ndarray, weights: np.ndarray) -> float:
    if positive.all() or not positive.any():
        return float("nan")
    return float(roc_auc_score(positive.astype(int), scores, sample_weight=weights))


ARM_METRICS = ("accuracy", "harms_averted", "benefits_lost", "warned_share", "auroc_harm_vs_rest",
               "auroc_harm_vs_benefit")


def evaluate(prep: Prepared, multiplicity, *, arms: Sequence[str] = ARMS, learner: str = "logistic",
             fixed_c: Optional[Mapping[str, Mapping[int, float]]] = None, target_rule: str = TARGET_RULE,
             keep_models: bool = False, keep_curves: bool = False) -> dict:
    """Every readout of one participant draw (``multiplicity[i]`` copies of participant i; all ones for the
    point estimate): references, each arm read at the target rule's mean flashes, and the arm contrasts. With
    ``keep_curves`` each arm's whole threshold sweep on the held-out attempts is returned too (``curves``); the
    readout does not depend on it."""
    m = np.asarray(multiplicity, dtype=float)
    drawn = np.flatnonzero(m > 0)
    total = float(m.sum())
    values: Dict[str, float] = {}
    first = next(iter(prep.versions.values()))
    for rule in sorted(first.references):
        correct = np.array([prep.versions[prep.folds[i]].references[rule][0][i] for i in drawn])
        flashes = np.array([prep.versions[prep.folds[i]].references[rule][1][i] for i in drawn])
        values[f"{rule}.accuracy"] = float(np.sum(m[drawn] * correct) / total)
        values[f"{rule}.mean_flashes"] = float(np.sum(m[drawn] * flashes) / total)
    target = values[f"{target_rule}.mean_flashes"]
    values["target.mean_flashes"] = target
    # the simple rules read at the target speed along their threshold sweeps, on the same attempts and weights
    at_target = {}
    for rule in SWEEP_RULES:
        if rule not in first.sweeps:
            continue
        correct = np.stack([prep.versions[prep.folds[i]].sweeps[rule][0][i] for i in drawn])
        flashes = np.stack([prep.versions[prep.folds[i]].sweeps[rule][1][i] for i in drawn])
        curve = {"accuracy": np.sum(m[drawn, None] * correct, axis=0) / total,
                 "mean_flashes": np.sum(m[drawn, None] * flashes, axis=0) / total}
        bracket = _bracket(curve["mean_flashes"], float(target)) if np.isfinite(target) else None
        if bracket is None:
            reading = float("nan")
        else:
            low, high, weight = bracket
            reading = float(curve["accuracy"][low] + weight * (curve["accuracy"][high] - curve["accuracy"][low]))
        values[f"{rule}_at_target.accuracy"] = reading
        values[f"{rule}.sweep_low_mean_flashes"] = float(curve["mean_flashes"][0])
        values[f"{rule}.sweep_high_mean_flashes"] = float(curve["mean_flashes"][-1])
        at_target[rule] = reading
    if at_target:
        values["best_rule_at_target.accuracy"] = float(np.nanmax([*at_target.values(), values[f"{target_rule}.accuracy"]]))

    pieces = {name: [] for name in ("p1", "handoff", "f1", "fh", "label", "row_weight", "pooled_weight")}
    for i in drawn:
        version = prep.versions[prep.folds[i]]
        rows = slice(version.start[i], version.stop[i])
        n = version.stop[i] - version.start[i]
        pieces["p1"].append(version.p1_correct[rows])
        pieces["handoff"].append(version.handoff_correct[rows])
        pieces["f1"].append(version.p1_flashes[rows])
        pieces["fh"].append(version.handoff_flashes[rows])
        pieces["label"].append(version.label[rows])
        pieces["row_weight"].append(np.full(n, m[i] / (n * total)))
        pieces["pooled_weight"].append(np.full(n, m[i]))
    held = {name: np.concatenate(parts) for name, parts in pieces.items()}
    w = held["row_weight"]
    values["P1.accuracy"] = float(np.sum(w * held["p1"]))
    values["P1.mean_flashes"] = float(np.sum(w * held["f1"]))
    values["handoff_all.accuracy"] = float(np.sum(w * held["handoff"]))
    values["handoff_all.mean_flashes"] = float(np.sum(w * held["fh"]))
    harm = held["label"] == HARM
    benefit = held["label"] == BENEFIT
    counts = {
        "attempts": float(np.sum(held["pooled_weight"])),
        "harm": float(np.sum(held["pooled_weight"] * harm)),
        "benefit": float(np.sum(held["pooled_weight"] * benefit)),
        "neutral": float(np.sum(held["pooled_weight"] * (held["label"] == NEUTRAL))),
    }
    values["harm_share"] = float(np.sum(w * harm))
    values["benefit_share"] = float(np.sum(w * benefit))

    records, curves = {}, {}
    for arm in arms:
        models = fit_fold_models(prep, arm, m, learner=learner, fixed_c=None if fixed_c is None else fixed_c[arm])
        columns = _ARM_INDEX[arm]
        scores = np.concatenate([
            models[prep.folds[i]].score(
                prep.versions[prep.folds[i]].X[prep.versions[prep.folds[i]].start[i]:
                                               prep.versions[prep.folds[i]].stop[i]][:, columns])
            for i in drawn])
        curve = policy_curve(scores, held["p1"], held["handoff"], held["f1"], held["fh"], w)
        read = read_curve(curve, target)
        if keep_curves:
            curves[arm] = {name: [float(v) for v in values] for name, values in curve.items()}
        for name in ("accuracy", "harms_averted", "benefits_lost", "warned_share"):
            values[f"{arm}.{name}"] = float("nan") if read is None else read[name]
        values[f"{arm}.curve_low_mean_flashes"] = float(curve["mean_flashes"][0])
        values[f"{arm}.curve_high_mean_flashes"] = float(curve["mean_flashes"][-1])
        values[f"{arm}.auroc_harm_vs_rest"] = _auroc(harm, scores, held["pooled_weight"])
        pair = harm | benefit
        values[f"{arm}.auroc_harm_vs_benefit"] = _auroc(harm[pair], scores[pair], held["pooled_weight"][pair])
        values[f"{arm}_minus_P3v.accuracy"] = values[f"{arm}.accuracy"] - values["P3v.accuracy"]
        values[f"{arm}_minus_P1.accuracy"] = values[f"{arm}.accuracy"] - values["P1.accuracy"]
        if at_target:
            values[f"{arm}_minus_best_rule.accuracy"] = values[f"{arm}.accuracy"] - values["best_rule_at_target.accuracy"]
            for rule, reading in at_target.items():
                values[f"{arm}_minus_{rule}_at_target.accuracy"] = values[f"{arm}.accuracy"] - reading
        if keep_models:
            records[arm] = fit_records(models)
    if "baseline" in arms:
        for arm in arms:
            if arm == "baseline":
                continue
            for name in ARM_METRICS:
                values[f"{arm}_minus_baseline.{name}"] = values[f"{arm}.{name}"] - values[f"baseline.{name}"]
    out = {"values": values, "event_counts": counts}
    if keep_models:
        out["models"] = records
    if keep_curves:
        out["curves"] = curves
    return out


def chosen_c(models_record: Mapping[str, Mapping[str, dict]]) -> Dict[str, Dict[int, float]]:
    """{arm: {fold: C}} from the ``models`` block of a point-estimate ``evaluate``."""
    return {arm: {int(k): record["C"] for k, record in by_fold.items()} for arm, by_fold in models_record.items()}


def interval_block(estimate: float, draws, n_replicates: int) -> dict:
    """Point estimate and percentile interval over the replicates in which the reading exists, with how many
    replicates reached it."""
    values = np.asarray(draws, dtype=float)
    finite = values[np.isfinite(values)]
    needed = math.ceil(REACH_SHARE * n_replicates)
    return {
        "estimate": float(estimate) if np.isfinite(estimate) else None,
        "ci_low": float(np.percentile(finite, 2.5)) if len(finite) else None,
        "ci_high": float(np.percentile(finite, 97.5)) if len(finite) else None,
        "replicates": int(n_replicates),
        "replicates_reaching": int(len(finite)),
        "reached_in_at_least_95_percent": bool(len(finite) >= needed),
    }
