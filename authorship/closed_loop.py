"""Closed-loop replay of warning policies in simulated conversational spelling.

``early_warning.conversational_attempts`` reads a warning policy on the attempts of language-prior stopping (P1): the
attempt after a P1 success never exists there, so a policy that turns a P1 success into a wrong emission has no retry to
read. This module lets each policy use its own history. Under immediate correction with keyed draws the draw of attempt j
of a character depends only on the key (pass, participant, message, position, j) and on the recordings the earlier attempts
used, and every policy that reaches attempt j failed attempts 1 to j - 1 and so used all of them. Attempt j is therefore the
same recording for every policy, and a policy's path through a character is a prefix of one shared bank of attempts.

``banked_attempts`` builds that bank: every attempt of a character until P1, the hand-off to neural-only stopping and the
agreement accelerator (P3v) have each been right in the same attempt, or the retry cap. A warning policy hands an attempt to
the neural-only commit when its score reaches the policy's threshold, so in an attempt it emits the hand-off's symbol, otherwise
P1's. Both are on the attempt, so the policy's correct flag and flash count are read off the bank row and its path ends at its
first correct attempt.

The warning model sees only what is known inside the attempt: the features of ``early_warning`` without the means over the
previous three attempts (``HISTORY_COLUMNS``), whose values depend on the policy's own earlier path. The context of a position
is the correct prefix, also after a character failed at the cap (the bridge setting of the replay).
"""

from __future__ import annotations

import time
from typing import Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from authorship import early_warning as ew

CHARACTER = ["pass_index", "participant", "message_id", "position"]
HISTORY_COLUMNS = ("fused_top_p_mean3", "disagreement_mean3", "no_previous_character", "prior_share_mean3")
LOCAL_BASELINE = tuple(c for c in ew.BASELINE_COLUMNS if c not in HISTORY_COLUMNS)
LOCAL_COLUMNS = {"baseline": LOCAL_BASELINE,
                 "ncf": LOCAL_BASELINE + tuple(c for c in ew.NCF_COLUMNS if c not in HISTORY_COLUMNS)}
# What a warning model can read when only the fused posterior is available.
FUSED_ONLY = ("fused_top_p", "fused_entropy_bits", "flash_index", "fused_margin", *ew.POSITION_COLUMNS, "attempt",
              "fused_top_p_change", "fused_margin_change", "fused_top_p_max", "fused_margin_max")
LOCAL_COLUMNS["fused_only"] = FUSED_ONLY
THETA_GRID = tuple(round(float(t), 2) for t in np.arange(-0.30, 0.7001, 0.05))
CANDIDATES = THETA_GRID + (float("inf"),)
SECONDS_PER_FLASH = 0.25
PAUSE_SECONDS = 3.5
ACCURACY_TIE = 1e-12


def banked_attempts(messages, banks: Mapping, prior_of: Callable, thresholds_of: Mapping, partial_temperatures,
                    prior_temperature: Mapping, *, passes: Sequence[int], max_attempts: int = ew.MAX_ATTEMPTS,
                    beta: float = 1.0, emitted_references: bool = False, sweep: Sequence[str] = ()) -> pd.DataFrame:
    """Every attempt of every character until P1, the hand-off and P3v were each right in one attempt (or the cap).

    The draws, the partial-flash calibration and the commits are those of ``early_warning.conversational_attempts``;
    only the stopping of a character's attempts differs. Rows keep the keys of ``CHARACTER`` and ``attempt``. With
    ``emitted_references`` the rows also carry the symbols the reference commits emit (``p3v_emitted`` and so on); no
    other value changes. With ``sweep`` (names such as ``sweep_P1_6``) the rows
    keep those commits too and a character's attempts go on until each was right as well, so the bank only gains rows
    and columns."""
    rows: List[dict] = []
    for pass_index in passes:
        for participant, message_id, text in messages:
            thresholds = thresholds_of[participant]
            temperature = float(prior_temperature[participant])
            bank = banks[participant]
            for position in range(len(text)):
                context = text[:position]
                prior = ew.apply_temperature(np.asarray(prior_of([context])[0], dtype=float), temperature)
                target = ew.symbol_index(text[position])
                keys = {"pass_index": int(pass_index), "participant": participant, "message_id": str(message_id),
                        "position": position}
                used: List[int] = []
                for attempt in range(1, int(max_attempts) + 1):
                    key = ew.draw_key(pass_index, participant, message_id, position, attempt)
                    draw = bank.draw(target, exclude=used, rng=ew.keyed_generator(key, "draws"))
                    path = ew.posterior_path(draw.scores, ew.unpack_membership(draw.masks), draw.use)
                    calibrated = ew.calibrate_paths([path], np.array([participant]), partial_temperatures)[0]
                    row = ew.unit_rows(calibrated, prior[None, :], target, thresholds,
                                       sequence_length=ew.recording_sequence_length(draw.masks), contexts=[context],
                                       attempt=attempt, beta=beta, references=True,
                                       emitted_references=emitted_references)[0]
                    row = {name: value for name, value in row.items()
                           if not name.startswith("sweep_") or name.rsplit("_", 1)[0] in sweep}
                    row.update(keys, attempt=attempt)
                    rows.append(row)
                    done = (row["p1_correct"] and row["handoff_correct"] and row["p3v_correct"]
                            and all(row[f"{name}_correct"] for name in sweep))
                    if done or attempt == max_attempts:
                        break
                    used.append(int(draw.source_index))
    bank = pd.DataFrame(rows)
    bank["participant"] = bank["participant"].astype(str)
    return bank.sort_values(CHARACTER + ["attempt"], kind="mergesort").reset_index(drop=True)


def local_features(bank: pd.DataFrame, arm: str) -> np.ndarray:
    """The attempt-local feature matrix of an arm; refuses a missing value."""
    if arm not in LOCAL_COLUMNS:
        raise ValueError(f"arm must be one of {sorted(LOCAL_COLUMNS)}, got {arm!r}")
    matrix = bank[list(LOCAL_COLUMNS[arm])].to_numpy(dtype=float)
    if not np.isfinite(matrix).all():
        raise ValueError(f"the {arm} features hold a missing value")
    return matrix


def _groups(bank: pd.DataFrame):
    """Group code of every row and the first row of each group; the bank must be sorted by character and attempt."""
    keys = bank[CHARACTER].to_numpy()
    new = np.r_[True, (keys[1:] != keys[:-1]).any(axis=1)]
    starts = np.flatnonzero(new)
    return np.cumsum(new) - 1, starts


def character_outcomes(bank: pd.DataFrame, correct, flashes) -> pd.DataFrame:
    """One row per character: the attempts a policy made until it was first right (or the bank ended at the cap).

    ``correct`` and ``flashes`` give, for every bank row, whether the policy's emission in that attempt is the target and
    its flash count. Each wrong attempt that is followed by another is corrected with a backspace selection of the same
    length. Seconds: the pause plus 0.25 s per flash for every selection."""
    correct = np.asarray(correct, dtype=bool)
    flashes = np.asarray(flashes, dtype=float)
    code, starts = _groups(bank)
    n = len(bank)
    index = np.arange(n)
    first = np.minimum.reduceat(np.where(correct, index, n + 1), starts)
    used = index <= first[code]
    delivered = first <= np.r_[starts[1:], n] - 1
    attempts = np.add.reduceat(used.astype(int), starts)
    flash_total = np.add.reduceat(np.where(used, flashes, 0.0), starts)
    last_used = used & ~np.r_[used[1:] & (code[1:] == code[:-1]), False]
    corrected = used & ~correct & ~last_used
    selection_seconds = PAUSE_SECONDS + SECONDS_PER_FLASH * flashes
    seconds = (np.add.reduceat(np.where(used, selection_seconds, 0.0), starts)
               + np.add.reduceat(np.where(corrected, selection_seconds, 0.0), starts))
    out = bank.iloc[starts][CHARACTER].reset_index(drop=True)
    out["attempts"] = attempts
    out["delivered_correct"] = delivered.astype(int)
    out["flashes"] = flash_total
    out["seconds"] = seconds
    return out


def policy_rows(bank: pd.DataFrame, kind: str, score: Optional[np.ndarray] = None, theta: float = float("inf")):
    """(correct, flashes, warned) of every bank row under a policy: ``P1``, ``P3v``, ``P0`` (hand off every attempt) or
    ``warning`` (hand off an attempt whose score reaches ``theta``)."""
    if kind == "P1":
        return bank["p1_correct"].to_numpy(bool), bank["p1_flashes"].to_numpy(float), np.zeros(len(bank), bool)
    if kind == "P3v":
        return bank["p3v_correct"].to_numpy(bool), bank["p3v_flashes"].to_numpy(float), np.zeros(len(bank), bool)
    if kind == "P0":
        return bank["handoff_correct"].to_numpy(bool), bank["handoff_flashes"].to_numpy(float), np.ones(len(bank), bool)
    if kind != "warning":
        raise ValueError(f"unknown policy {kind!r}")
    warned = np.zeros(len(bank), bool) if not np.isfinite(theta) else np.asarray(score) >= theta
    correct = np.where(warned, bank["handoff_correct"], bank["p1_correct"]).astype(bool)
    flashes = np.where(warned, bank["handoff_flashes"], bank["p1_flashes"]).astype(float)
    return correct, flashes, warned


def participant_summary(chars: pd.DataFrame, warned_attempts: Optional[pd.Series] = None) -> pd.DataFrame:
    """Per participant: delivered accuracy, accuracy and flashes per attempt, seconds per character, exact messages."""
    g = chars.groupby("participant", sort=True)
    summary = pd.DataFrame({
        "characters": g.size(),
        "delivered_accuracy": g["delivered_correct"].mean(),
        "attempts_per_character": g["attempts"].mean(),
        "accuracy_per_attempt": g["delivered_correct"].sum() / g["attempts"].sum(),
        "flashes_per_attempt": g["flashes"].sum() / g["attempts"].sum(),
        "seconds_per_character": g["seconds"].mean(),
    })
    messages = chars.groupby(["participant", "pass_index", "message_id"])["delivered_correct"].min()
    summary["exact_message_rate"] = messages.groupby("participant").mean()
    if warned_attempts is not None:
        summary["warning_rate"] = warned_attempts / g["attempts"].sum()
    return summary


def _path_rows(bank: pd.DataFrame, correct) -> np.ndarray:
    """Rows a policy with these per-row correct flags actually reaches."""
    correct = np.asarray(correct, dtype=bool)
    code, starts = _groups(bank)
    index = np.arange(len(bank))
    first = np.minimum.reduceat(np.where(correct, index, len(bank) + 1), starts)
    return index <= first[code]


def fit_models(bank: pd.DataFrame, participants_by_inner: Mapping[str, int], train: Sequence[str], arm: str):
    """The fold's warning model, fitted on the attempts of P1's own path of the training participants, and the five
    models whose training excludes one inner fold (at the outer model's penalty), for out-of-fold scores of the
    training participants. Returns (model, {inner fold: model})."""
    on_path = _path_rows(bank, bank["p1_correct"])
    mask = on_path & bank["participant"].isin(set(train)).to_numpy()
    x = local_features(bank, arm)[mask]
    y = bank["label"].to_numpy(int)[mask]
    people = bank["participant"].to_numpy()[mask]
    inner = np.array([participants_by_inner[p] for p in people])
    weights = np.ones(len(y))
    model = ew.fit_warning_model(x, y, weights, inner)
    folds = {}
    for j in sorted(set(inner.tolist())):
        keep = inner != j
        folds[j] = ew.fit_warning_model(x[keep], y[keep], weights[keep], inner[keep], fixed_c=model.C)
    return model, folds


def out_of_fold_scores(bank: pd.DataFrame, inner_models: Mapping[int, "ew.WarningModel"],
                       participants_by_inner: Mapping[str, int], train: Sequence[str], arm: str) -> np.ndarray:
    """Score of every bank row of a training participant by the model that did not train on its inner fold (NaN for
    any other participant)."""
    x = local_features(bank, arm)
    score = np.full(len(bank), np.nan)
    people = bank["participant"].to_numpy()
    for p in train:
        rows = np.flatnonzero(people == p)
        if len(rows):
            score[rows] = inner_models[participants_by_inner[p]].score(x[rows])
    return score


def _participant_means(flashes_row: np.ndarray, correct_row: np.ndarray, bank: pd.DataFrame):
    """Participant-weighted accuracy per attempt and flashes per attempt of a policy over the bank's participants."""
    path = _path_rows(bank, correct_row)
    people = bank["participant"].to_numpy()
    frame = pd.DataFrame({"participant": people[path], "correct": correct_row[path].astype(float),
                          "flashes": flashes_row[path]})
    per = frame.groupby("participant").agg(accuracy=("correct", "mean"), flashes=("flashes", "mean"))
    return per


def choose_threshold(bank: pd.DataFrame, score: np.ndarray, train: Sequence[str], budget_flashes: float) -> dict:
    """The warning threshold of a fold: the candidate with the highest participant-mean accuracy per attempt among those whose
    participant-mean flashes per attempt do not exceed ``budget_flashes``, on the training participants' replays with
    their out-of-fold scores. Candidates are ``THETA_GRID`` and never warning (infinity). Ties go to fewer flashes, then to
    fewer warned attempts. When no candidate fits the budget the one with the fewest flashes is taken and the
    budget is recorded as infeasible."""
    people = bank["participant"].to_numpy()
    in_train = np.isin(people, list(train))
    sub = bank[in_train].reset_index(drop=True)
    sub_score = score[in_train]
    table = []
    for theta in CANDIDATES:
        correct, flashes, warned = policy_rows(sub, "warning", sub_score, theta)
        per = _participant_means(flashes, correct, sub)
        path = _path_rows(sub, correct)
        table.append({"theta": theta, "accuracy_per_attempt": float(per["accuracy"].mean()),
                      "flashes_per_attempt": float(per["flashes"].mean()), "warned_attempts": int((warned & path).sum())})
    feasible = [row for row in table if row["flashes_per_attempt"] <= budget_flashes + 1e-12]
    pool = feasible if feasible else [min(table, key=lambda r: (r["flashes_per_attempt"], r["warned_attempts"]))]
    best = pool[0]
    for row in pool[1:]:
        key = (row["accuracy_per_attempt"], -row["flashes_per_attempt"], -row["warned_attempts"])
        best_key = (best["accuracy_per_attempt"], -best["flashes_per_attempt"], -best["warned_attempts"])
        if key[0] > best_key[0] + ACCURACY_TIE or (abs(key[0] - best_key[0]) <= ACCURACY_TIE and key[1:] > best_key[1:]):
            best = row
    return {"theta": best["theta"], "feasible": bool(feasible), "budget_flashes_per_attempt": budget_flashes,
            "training_accuracy_per_attempt": best["accuracy_per_attempt"],
            "training_flashes_per_attempt": best["flashes_per_attempt"], "candidates": table}


def summarize_policy(held: pd.DataFrame, correct, flashes, warned) -> pd.DataFrame:
    """Per-participant summary of one policy replayed on ``held`` (one row per participant)."""
    chars = character_outcomes(held, correct, flashes)
    path = _path_rows(held, correct)
    warned_by_person = pd.Series((np.asarray(warned) & path).astype(int)).groupby(held["participant"].to_numpy()).sum()
    return participant_summary(chars, warned_by_person)


def replay_fold(bank: pd.DataFrame, folds: Mapping[str, int], k: int, inner: Mapping[str, int],
                arms: Sequence[str] = ("baseline", "ncf")) -> dict:
    """Fit, choose thresholds on the training participants and replay fold ``k``'s participants under every policy.

    ``bank`` holds every participant's attempts under fold k's calibration; the model and threshold of each arm come from
    the participants outside fold k, and only fold k's participants are returned. Returns {policy: per-participant summary} and
    a record of the choices."""
    people = sorted(folds)
    train = [p for p in people if folds[p] != k]
    test = [p for p in people if folds[p] == k]
    p3v_correct, p3v_flashes, _ = policy_rows(bank, "P3v")
    train_rows = bank["participant"].isin(set(train)).to_numpy()
    budget = float(_participant_means(p3v_flashes[train_rows], p3v_correct[train_rows],
                                      bank[train_rows].reset_index(drop=True))["flashes"].mean())
    held = bank[bank["participant"].isin(set(test)).to_numpy()].reset_index(drop=True)
    out, record = {}, {"fold": k, "n_training_participants": len(train), "n_test_participants": len(test), "arms": {}}
    fitted = {}
    for kind in ("P1", "P3v", "P0"):
        out[kind] = summarize_policy(held, *policy_rows(held, kind))
    for arm in arms:
        model, inner_models = fit_models(bank, inner, train, arm)
        oof = out_of_fold_scores(bank, inner_models, inner, train, arm)
        choice = choose_threshold(bank, oof, train, budget)
        score = model.score(local_features(held, arm))
        out[f"warning_{arm}"] = summarize_policy(held, *policy_rows(held, "warning", score, choice["theta"]))
        record["arms"][arm] = {"C": model.C, "n_training_rows": model.n_rows, **choice}
        fitted[arm] = {"model": model, "theta": choice["theta"]}
    return {"summaries": out, "record": record, "fitted": fitted}
