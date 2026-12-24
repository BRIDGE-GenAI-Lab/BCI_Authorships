"""Closed-loop replay in which the language model sees the emitted text after a character failed at the cap.

``closed_loop`` continues from the correct prefix after a character that no attempt got right within the retry cap (the bridge
setting of the replay). Here every policy keeps its own delivered text: a character delivered wrong enters the context of the
characters that follow it in the same message, as in the replay's emitted-context mode.

The fold's warning models and thresholds are those the bridge replay fitted on the training participants; they are taken as
given and applied to the held-out participants' paths (the transfer the stored emitted-context frontiers use). A policy's path
through a message equals its bridge path up to its first cap failure, because the draws are keyed and the context is the correct
prefix until then, so those characters are read from the bridge bank. From the first wrong delivery on, each character of the
message is built again for that policy: the keyed draw of attempt j is the same recording, the prior is the language model's
score of the policy's own delivered text, and the calibration, thresholds and commits are those of the bridge bank. The
policy ends a character at its first right attempt or at the cap and delivers the symbol it emitted in its last attempt.

A context that the prior cache does not hold raises ``MissingContextError`` (a cache without a scorer never falls back to
the target text).
"""

from __future__ import annotations

from typing import Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from authorship import closed_loop as cl
from authorship import early_warning as ew

CHARACTER = cl.CHARACTER
EMITTED = {"P1": "p1_emitted", "P0": "handoff_emitted", "P3v": "p3v_emitted"}
FLASHES = {"P1": "p1_flashes", "P0": "handoff_flashes", "P3v": "p3v_flashes"}


class Policy(NamedTuple):
    """A policy of the closed-loop replay: ``P1``, ``P3v``, ``P0`` or a ``warning`` policy with its arm's fitted model."""

    name: str
    kind: str
    arm: Optional[str] = None
    model: object = None
    theta: float = float("inf")


def policies_of_fold(fitted: Mapping[str, Mapping]) -> List[Policy]:
    """The five policies of a fold in the order of ``closed_loop_warning.POLICIES``; ``fitted`` is the ``fitted`` entry
    ``closed_loop.replay_fold`` returns ({arm: {"model", "theta"}})."""
    out = [Policy("P1", "P1"), Policy("P3v", "P3v")]
    for arm in ("baseline", "ncf"):
        out.append(Policy(f"warning_{arm}", "warning", arm, fitted[arm]["model"], float(fitted[arm]["theta"])))
    out.append(Policy("P0", "P0"))
    return out


def row_features(row: Mapping, arm: str) -> np.ndarray:
    """The attempt-local feature row of an arm (``closed_loop.local_features`` of one row); refuses a missing value."""
    vector = np.array([[row[name] for name in cl.LOCAL_COLUMNS[arm]]], dtype=float)
    if not np.isfinite(vector).all():
        raise ValueError(f"the {arm} features hold a missing value")
    return vector


def decide(policy: Policy, row: Mapping, score: Optional[float]) -> Tuple[str, float, bool]:
    """(emitted symbol, flashes, handed off) of a policy in one attempt of the bank."""
    if policy.kind == "warning":
        warned = bool(np.isfinite(policy.theta) and score >= policy.theta)
        key = "P0" if warned else "P1"
        return row[EMITTED[key]], float(row[FLASHES[key]]), warned
    return row[EMITTED[policy.kind]], float(row[FLASHES[policy.kind]]), policy.kind == "P0"


class Regenerator:
    """Builds the attempts of a character under a context the bridge bank does not hold.

    The steps are those of ``closed_loop.banked_attempts`` for one attempt (the keyed draw, the participant's calibrated
    posterior path, the prior of the context at the participant's prior temperature, the commits), plus the symbols the
    reference commits emit. ``thresholds_of`` and ``prior_temperature`` are per participant; ``banks`` hold each participant's
    selections."""

    def __init__(self, banks: Mapping, prior_of: Callable, thresholds_of: Mapping, partial_temperatures,
                 prior_temperature: Mapping, beta: float = 1.0):
        self.banks, self.prior_of, self.thresholds_of = banks, prior_of, thresholds_of
        self.partial, self.prior_temperature, self.beta = partial_temperatures, prior_temperature, beta
        self.n_built = 0

    def __call__(self, pass_index: int, participant: str, message_id: str, position: int, target_character: str,
                 context: str, attempt: int, used: Sequence[int]) -> Tuple[dict, int]:
        prior = ew.apply_temperature(np.asarray(self.prior_of([context])[0], dtype=float),
                                     float(self.prior_temperature[participant]))
        target = ew.symbol_index(target_character)
        key = ew.draw_key(pass_index, participant, message_id, position, attempt)
        draw = self.banks[participant].draw(target, exclude=list(used), rng=ew.keyed_generator(key, "draws"))
        path = ew.posterior_path(draw.scores, ew.unpack_membership(draw.masks), draw.use)
        calibrated = ew.calibrate_paths([path], np.array([participant]), self.partial)[0]
        row = ew.unit_rows(calibrated, prior[None, :], target, self.thresholds_of[participant],
                           sequence_length=ew.recording_sequence_length(draw.masks), contexts=[context], attempt=attempt,
                           beta=self.beta, references=True, emitted_references=True)[0]
        row = {name: value for name, value in row.items() if not name.startswith("sweep_")}
        row.update({"pass_index": int(pass_index), "participant": participant, "message_id": str(message_id),
                    "position": position, "attempt": attempt})
        self.n_built += 1
        return row, int(draw.source_index)


def bridge_groups(held: pd.DataFrame, scores: Mapping[str, np.ndarray]) -> Dict[tuple, List[dict]]:
    """{(pass, participant, message, position): attempt rows} of the bridge bank, each row with the warning score of every arm
    (``score_<arm>``) as ``closed_loop.replay_fold`` computes it."""
    frame = held.copy()
    for arm, values in scores.items():
        frame[f"score_{arm}"] = np.asarray(values, dtype=float)
    groups: Dict[tuple, List[dict]] = {}
    for row in frame.to_dict("records"):
        groups.setdefault((int(row["pass_index"]), row["participant"], str(row["message_id"]), int(row["position"])),
                          []).append(row)
    for rows in groups.values():
        rows.sort(key=lambda r: r["attempt"])
    return groups


def walk_message(policy: Policy, pass_index: int, participant: str, message_id: str, text: str, groups: Mapping,
                 regenerate: Callable, max_attempts: int) -> Tuple[List[dict], dict]:
    """The attempts one policy makes through one message, with the emitted text as the language model's context.

    Returns the attempt rows (the keys of ``CHARACTER``, ``attempt``, ``correct``, ``flashes``, ``warned``) and a record:
    the delivered text and the position of the first wrong delivery (None when there is none)."""
    seen, out, first_failure = "", [], None
    for position, target in enumerate(text):
        bridge = seen == text[:position]
        rows = groups[(int(pass_index), participant, str(message_id), position)] if bridge else None
        used: List[int] = []
        attempt = 0
        while True:
            attempt += 1
            if bridge:
                if attempt > len(rows):
                    raise RuntimeError(f"{participant} {message_id}[{position}]: the bridge bank ends before the policy "
                                       "is right")
                row = rows[attempt - 1]
            else:
                row, source = regenerate(pass_index, participant, message_id, position, target, seen, attempt, used)
            score = None
            if policy.kind == "warning":
                score = row[f"score_{policy.arm}"] if bridge else float(policy.model.score(row_features(row, policy.arm))[0])
            symbol, flashes, warned = decide(policy, row, score)
            correct = symbol == target
            entry = {"pass_index": int(pass_index), "participant": participant, "message_id": str(message_id),
                     "position": position, "attempt": attempt, "correct": correct, "flashes": flashes, "warned": warned,
                     "context_correct": bridge, "symbol": symbol, "bridge_symbol": None, "bridge_flashes": np.nan}
            if not bridge:
                # the same attempt in the correct prefix, when the bridge bank holds it (it ends where all commits were right)
                shown = groups[(int(pass_index), participant, str(message_id), position)]
                if attempt <= len(shown):
                    ref = shown[attempt - 1]
                    ref_score = ref[f"score_{policy.arm}"] if policy.kind == "warning" else None
                    entry["bridge_symbol"], entry["bridge_flashes"], _ = decide(policy, ref, ref_score)
            out.append(entry)
            if correct or attempt == max_attempts:
                break
            if not bridge:
                used.append(source)
        seen += target if correct else symbol
        if not correct and first_failure is None:
            first_failure = position
    return out, {"delivered": seen, "first_wrong_delivery": first_failure}


def replay_policy(policy: Policy, messages: Sequence[tuple], groups: Mapping, regenerate: Callable,
                  max_attempts: int, passes: Sequence[int]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Every message of ``messages`` (participant, message_id, text) in every pass under one policy: the walked attempts
    (sorted like the bank) and one row per message with its delivered text."""
    rows, records = [], []
    for pass_index in passes:
        for participant, message_id, text in messages:
            walked, record = walk_message(policy, pass_index, participant, message_id, text, groups, regenerate, max_attempts)
            rows.extend(walked)
            records.append({"pass_index": int(pass_index), "participant": participant, "message_id": str(message_id),
                            "text": text, **record})
    walk = pd.DataFrame(rows).sort_values(CHARACTER + ["attempt"], kind="mergesort").reset_index(drop=True)
    return walk, pd.DataFrame(records)


def summarize_walk(walk: pd.DataFrame) -> pd.DataFrame:
    """Per-participant summary of a policy's walk, as ``closed_loop.summarize_policy`` gives for the bridge bank."""
    return cl.summarize_policy(walk, walk["correct"].to_numpy(bool), walk["flashes"].to_numpy(float),
                               walk["warned"].to_numpy(bool))
