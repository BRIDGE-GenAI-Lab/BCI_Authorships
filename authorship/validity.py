"""Measures that compare a replayed decoder with the decisions the online system made.

The online P300 spellers of the source studies left two records per selection: the symbol they
selected and, under Bayesian dynamic stopping, the number of flashes they presented before they
stopped. These helpers score a replayed decoder against both records, compare two decoders with
each other, and replay one decoder's stopping rule while scoring another (the informative-stopping
control). They are pure functions of arrays; scripts/decoder_validity.py applies them to the data.

Conventions shared with the rest of the package: a posterior path is the (n_flashes, 36) posterior
after each flash (``authorship.flashes.posterior_path``); flash counts are 1-based; the argmax of a
tie is the lowest symbol index (numpy ``argmax``).
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from authorship.flashes import N_SYMBOLS

STATIC_CELLS = (("StudyB", "CB"), ("StudyF", "Static"), ("StudyL", "CB"), ("StudyL", "CBCol"), ("StudyL", "RC"))
DYNAMIC_CELLS = (("StudyF", "Dyn"), ("StudyF", "DynBigram"), ("StudyN", "Dry"), ("StudyN", "Wet"))
HEADLINE_CANDIDATES = ("logistic", "xdawn_riemann", "eegnet", "pool", "swlda8")
STOP_THRESHOLD = 0.9

# The online classifier scores a flash from the 800 ms after its onset, and flashes start every
# 250 ms, so by the time the posterior that includes flash t exists, flashes t+1, t+2 and t+3 have
# started (onsets at +250, +500 and +750 ms). A selection that stopped on the posterior after
# flash t therefore holds t + 3 recorded flashes.
FLASH_ONSET_INTERVAL_MS = 250
EPOCH_MS = 800
DECISION_LAG_FLASHES = EPOCH_MS // FLASH_ONSET_INTERVAL_MS

NEAR_CEILING_AGREEMENT = 0.90
ONLINE_ACCURACY_BANDS = (("online_lt_80", -np.inf, 0.80), ("online_80_to_90", 0.80, 0.90), ("online_ge_90", 0.90, np.inf))
_UNIFORM_SPREAD = 1e-12


def collection_stratum(study: str, condition: str) -> str:
    """``"static"`` for fixed-length collection, ``"dynamic"`` for online Bayesian dynamic stopping."""
    cell = (study, condition)
    if cell in STATIC_CELLS:
        return "static"
    if cell in DYNAMIC_CELLS:
        return "dynamic"
    raise ValueError(f"unknown study x condition cell: {cell}")


def _indicator(values, name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 1 or len(array) == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional array")
    if array.dtype != bool:
        as_float = array.astype(float)
        if not np.isin(as_float, (0.0, 1.0)).all():
            raise ValueError(f"{name} must hold only 0/1 or booleans (missing values are not zero)")
        array = as_float.astype(bool)
    return array


def phi_coefficient(x, y) -> float:
    """Pearson correlation of two 0/1 indicators; NaN when either has no variance."""
    a = np.asarray(x, dtype=float)
    b = np.asarray(y, dtype=float)
    sa, sb = a.std(), b.std()
    if sa == 0.0 or sb == 0.0:
        return float("nan")
    return float(np.mean((a - a.mean()) * (b - b.mean())) / (sa * sb))


def pairwise_agreement(correct_a, correct_b, symbol_a, symbol_b) -> dict:
    """Agreement of two decision makers on the same selections, next to what their accuracies imply.

    ``expected_agreement_independent`` is the agreement two independent deciders with these
    accuracies would reach when every wrong choice falls uniformly on the 35 wrong symbols:
    ``a*b + (1-a)(1-b)/35``. ``phi`` is the correlation of the correctness indicators (NaN when
    one of them never varies), ``both_wrong`` the share of selections both got wrong and
    ``same_wrong_given_both_wrong`` the share of those where they chose the same wrong symbol
    (NaN when there is none).
    """
    ca = _indicator(correct_a, "correct_a")
    cb = _indicator(correct_b, "correct_b")
    sa = np.asarray(symbol_a)
    sb = np.asarray(symbol_b)
    if not len(ca) == len(cb) == len(sa) == len(sb):
        raise ValueError("correctness indicators and symbols must have the same length")
    a, b = float(ca.mean()), float(cb.mean())
    same = sa == sb
    both_wrong = ~ca & ~cb
    n_both_wrong = int(both_wrong.sum())
    return {
        "n": int(len(ca)),
        "accuracy_a": a,
        "accuracy_b": b,
        "agreement": float(same.mean()),
        "expected_agreement_independent": a * b + (1.0 - a) * (1.0 - b) / (N_SYMBOLS - 1),
        "phi": phi_coefficient(ca, cb),
        "both_wrong": float(both_wrong.mean()),
        "n_both_wrong": n_both_wrong,
        "same_wrong_given_both_wrong": float(same[both_wrong].mean()) if n_both_wrong else float("nan"),
    }


def _as_path(path, name: str) -> np.ndarray:
    array = np.asarray(path, dtype=float)
    if array.ndim != 2 or array.shape[0] < 1 or array.shape[1] != N_SYMBOLS:
        raise ValueError(f"{name} must have shape (n_flashes >= 1, {N_SYMBOLS})")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite")
    return array


def count_values(values) -> list[list[int]]:
    """Complete histogram of integer values as ``[[value, count], ...]`` in ascending value order."""
    array = np.asarray(values)
    if array.size and not np.array_equal(array, np.round(array)):
        raise ValueError("count_values needs integer values")
    unique, counts = np.unique(array.astype(np.int64), return_counts=True)
    return [[int(v), int(n)] for v, n in zip(unique, counts)]


def top_two_tied(posteriors) -> np.ndarray:
    """Per row, whether the two largest probabilities are exactly equal (argmax then takes the lower index)."""
    array = np.asarray(posteriors, dtype=float)
    if array.ndim != 2 or array.shape[1] != N_SYMBOLS:
        raise ValueError(f"posteriors must have shape (n, {N_SYMBOLS})")
    top_two = np.sort(array, axis=1)[:, -2:]
    return top_two[:, 0] == top_two[:, 1]


def first_crossing(path: np.ndarray, threshold: float = STOP_THRESHOLD) -> int | None:
    """1-based count of the first flash whose top posterior probability reaches ``threshold``."""
    hits = np.flatnonzero(path.max(axis=1) >= threshold)
    return int(hits[0]) + 1 if hits.size else None


def stopping_concordance(
    path: np.ndarray, recorded_n: int, cap_n: int, threshold: float = STOP_THRESHOLD, *, lag: int = DECISION_LAG_FLASHES
) -> dict:
    """Compare the flash at which a replayed posterior first reaches ``threshold`` with the online stop.

    ``path`` is the replayed posterior after each recorded flash (``recorded_n`` rows). A selection
    whose recorded count is at least ``cap_n`` is a cap hit: the online system ran to its flash
    limit and took the most probable symbol there. Cap hits get no exact or within-one verdict;
    ``cap_concordant`` says whether the replay also stays below the threshold long enough for the
    recording to reach the cap (no crossing, or a crossing at a flash t with t + lag >= cap_n).

    For the other selections the online decision used the posterior after ``recorded_n - lag``
    flashes (``lag`` flashes were already under way when the decision was made). ``offset`` is that
    flash minus the replayed crossing (positive: the replay would have stopped earlier); ``exact``
    is offset 0 and ``within_one`` |offset| <= 1, both False when the replay never crosses.
    ``recorded_minus_predicted`` is the lag-free difference. ``replay_symbol`` is the argmax at the
    replayed stop (the crossing, else the last flash the online rule could reach) and
    ``symbol_at_online_decision`` the argmax at the online decision flash.
    """
    values = _as_path(path, "path")
    if len(values) != recorded_n:
        raise ValueError(f"path has {len(values)} flashes but recorded_n is {recorded_n}")
    if cap_n < 1 or lag < 0:
        raise ValueError("cap_n must be positive and lag non-negative")
    predicted = first_crossing(values, threshold)
    capped = recorded_n >= cap_n
    reachable = min(cap_n, recorded_n)
    if capped:
        online_decision = reachable
        offset = exact = within_one = None
        cap_concordant = predicted is None or predicted + lag >= cap_n
    else:
        online_decision = max(1, recorded_n - lag)
        offset = None if predicted is None else online_decision - predicted
        exact = offset == 0
        within_one = offset is not None and abs(offset) <= 1
        cap_concordant = None
    replay_decision = predicted if predicted is not None and predicted <= reachable else reachable
    return {
        "predicted_n": predicted,
        "capped": bool(capped),
        "exact": None if exact is None else bool(exact),
        "within_one": None if within_one is None else bool(within_one),
        "offset": offset,
        "recorded_minus_predicted": None if predicted is None else recorded_n - predicted,
        "cap_concordant": None if cap_concordant is None else bool(cap_concordant),
        "online_decision_n": int(online_decision),
        "replay_decision_n": int(replay_decision),
        "replay_symbol": int(values[replay_decision - 1].argmax()),
        "symbol_at_online_decision": int(values[online_decision - 1].argmax()),
    }


def informative_stopping_gap(path_a, path_b, target: int, threshold: float = STOP_THRESHOLD) -> dict:
    """Score decoder B at decoder A's stopping flash, at B's own stopping flash and at full length.

    Both paths cover the same flashes. A stops at its first flash with top probability at least
    ``threshold`` (``t_a``, else the last flash, ``a_capped``); B likewise (``t_b``). Pass B's
    path as its stopping rule sees it (calibrated); a temperature does not move an argmax, so the
    accuracies at ``t_a`` and at full length are those of B's raw posterior.
    ``b_no_evidence_at_t_a`` flags a B posterior that is still uniform at ``t_a`` (no usable flash).
    """
    a = _as_path(path_a, "path_a")
    b = _as_path(path_b, "path_b")
    if a.shape != b.shape:
        raise ValueError("path_a and path_b must cover the same flashes")
    if int(target) != target or not 0 <= target < N_SYMBOLS:
        raise ValueError(f"target must be a symbol index in [0, {N_SYMBOLS})")
    crossing_a, crossing_b = first_crossing(a, threshold), first_crossing(b, threshold)
    t_a = crossing_a if crossing_a is not None else len(a)
    t_b = crossing_b if crossing_b is not None else len(b)
    row = b[t_a - 1]
    return {
        "t_a": int(t_a),
        "a_capped": crossing_a is None,
        "a_correct_at_t_a": bool(a[t_a - 1].argmax() == target),
        "a_correct_full": bool(a[-1].argmax() == target),
        "b_correct_at_t_a": bool(row.argmax() == target),
        "b_no_evidence_at_t_a": bool(row.max() - row.min() <= _UNIFORM_SPREAD),
        "t_b": int(t_b),
        "b_capped": crossing_b is None,
        "b_correct_at_t_b": bool(b[t_b - 1].argmax() == target),
        "b_correct_full": bool(b[-1].argmax() == target),
    }


def headline_decoder(static_agreement: dict[str, float]) -> str:
    """The candidate with the highest static-collection selection agreement; ties to the earlier name."""
    best, best_value = None, -np.inf
    for name in HEADLINE_CANDIDATES:
        if name not in static_agreement:
            raise ValueError(f"no static agreement for {name}")
        value = float(static_agreement[name])
        if not np.isfinite(value):
            raise ValueError(f"static agreement of {name} is not finite")
        if value > best_value:
            best, best_value = name, value
    return best


def session_near_ceiling(
    frame: pd.DataFrame, correct_column: str, agree_column: str, *, cluster: str, online_column: str = "online_correct"
) -> dict:
    """Per session (participant and session id): archive agreement against the lower of the two accuracies.

    Returns the Pearson correlation of session agreement with min(online accuracy, decoder
    accuracy), the number of sessions with agreement of at least 0.90 and, for each online-accuracy
    band (< 0.80, 0.80 to < 0.90, >= 0.90), how many sessions it holds and how many of them reach
    that agreement.
    """
    sessions = frame.groupby([cluster, "session_id"]).agg(
        online=(online_column, "mean"), decoder=(correct_column, "mean"), agreement=(agree_column, "mean")
    )
    lower = np.minimum(sessions["online"], sessions["decoder"])
    high = sessions["agreement"] >= NEAR_CEILING_AGREEMENT
    bands = {}
    for name, low, upper in ONLINE_ACCURACY_BANDS:
        members = (sessions["online"] >= low) & (sessions["online"] < upper)
        bands[name] = {"n_sessions": int(members.sum()), "n_agreement_ge_90": int((members & high).sum())}
    return {
        "n_sessions": int(len(sessions)),
        "pearson_r_agreement_vs_lower_accuracy": float(np.corrcoef(sessions["agreement"], lower)[0, 1]),
        "pearson_r_agreement_vs_online_accuracy": float(np.corrcoef(sessions["agreement"], sessions["online"])[0, 1]),
        "n_sessions_agreement_ge_90": int(high.sum()),
        "median_online_accuracy_agreement_ge_90": float(sessions.loc[high, "online"].median()) if high.any() else float("nan"),
        "agreement_ge_90_by_online_band": bands,
    }


def bootstrap_statistics(
    frame: pd.DataFrame,
    statistic: Callable[[pd.DataFrame], dict],
    *,
    cluster_bootstrap: Callable,
    n_replicates: int,
    seed: int,
) -> dict[str, dict]:
    """Several statistics from one participant-cluster bootstrap.

    ``statistic`` maps a frame to ``{name: value}``. ``cluster_bootstrap`` (run_stats) draws the
    replicates and calls the statistic once per replicate and then once on the full frame, so every
    statistic sees the same resampled participants (a paired contrast) and each interval equals the
    one a separate ``cluster_bootstrap`` call on that statistic alone would give.
    """
    collected: list[dict] = []

    def collect(resampled: pd.DataFrame) -> float:
        collected.append(statistic(resampled))
        return 0.0

    cluster_bootstrap(frame, collect, n_replicates=n_replicates, seed=seed)
    if len(collected) != n_replicates + 1:
        raise RuntimeError("cluster_bootstrap did not call the statistic once per replicate plus once")
    point, draws = collected[-1], collected[:-1]
    out = {}
    for name, estimate in point.items():
        values = np.array([float(draw[name]) for draw in draws])
        finite = values[np.isfinite(values)]
        out[name] = {
            "estimate": float(estimate),
            "ci_low": float(np.percentile(finite, 2.5)) if finite.size else float("nan"),
            "ci_high": float(np.percentile(finite, 97.5)) if finite.size else float("nan"),
            "bootstrap_replicates": int(finite.size),
        }
    return out
