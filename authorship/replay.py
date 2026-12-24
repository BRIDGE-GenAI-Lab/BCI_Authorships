"""Closed-loop replay of new text on each participant's recorded selections.

A participant "types" a message the archive never asked for. Every character is decided from a
real recorded selection of that participant: a selection whose target was the same symbol when
the participant has one, otherwise a checkerboard selection relabelled by a single swap (the real
target and the new target exchange their flash memberships, nothing else moves). The language
model sees the speller's own output so far as its context, across words and spaces, so a wrong
emission changes every later prior of that message. Three correction policies model the user:

* ``none``       every emission stays in the text, wrong or not;
* ``immediate``  a wrong emission is deleted and the character reselected with a fresh draw,
                 costing two extra selections (the wrong one and its deletion), so the context
                 stays correct; a reselection never reuses a recording that character already
                 had (``SelectionBank.draw(exclude=...)``), so it brings new evidence;
* ``p0.8``       as ``immediate`` for each wrong emission with probability 0.8 (decided by the
                 generator), otherwise the error stays.

The decision for a character is the fused argmax of the full-length neural posterior (calibrated
with a held-out neural temperature) and the calibrated prior, scored with
``attribution.attribution_row`` so that neural contribution, phantom agreement and prior capture
mean exactly what they mean in the copy-spelling analysis. A ``StoppingRule`` replaces that
fixed-length decision with ``sequential.replay_selection`` on the partial-flash calibrated path.

All messages advance in lockstep: at each step every unfinished message emits one selection, and
the contexts of the step are handed to the language model in one call.

Four options of ``replay_batch`` change the replay; each default leaves it exactly as it was:

* ``temperature_mode`` labels the temperatures the caller passed: ``"pooled"`` (one prior
  temperature for every participant) or ``"out_of_fold"`` (each participant's own, a mapping);
* ``draw_keying="keyed"`` seeds every draw from (pass, participant, message, position, attempt)
  instead of the participant's stream, so every rule sees the same evidence for the same attempt;
* ``cap_context="correct_prefix"``: a character still wrong at the attempt cap is delivered wrong,
  but the language model's context continues from the correct prefix;
* ``backspace_success="neural_accuracy"``: a deletion can fail. Each backspace attempt succeeds
  with the participant's own per-attempt neural-only accuracy and every failure is one wasted
  selection; the text, the context and the draws are unchanged.

With any option set, the rows carry ``EXTENSION_COLUMNS`` after the stored columns.
"""

from __future__ import annotations

import hashlib
from typing import Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Union

import numpy as np
import pandas as pd

from authorship.attribution import N_SYMBOLS, attribution_row, fuse
from authorship.calibration import apply_temperature
from authorship.flashes import posterior_path, unpack_membership
from authorship.grid import SYMBOLS, symbol_index
from authorship.sequential import (
    RULES,
    PartialTemperatures,
    calibrate_paths,
    effective_prior,
    replay_selection,
)

CLUSTER = "study_participant_id"
POLICIES = ("none", "immediate", "p0.8")
NOTICE_PROBABILITY = 0.8
# A character still wrong after this many attempts keeps its last emission (uncorrected).
MAX_ATTEMPTS = 20
# Row-column selections are not relabelled: a swap would move the target out of its row and
# column, whose confusions are not exchangeable the way checkerboard groups nearly are.
RELABEL_EXCLUDED_CONDITIONS = ("RC",)
STATUSES = ("first", "correct", "uncorrected_error", "corrected")
_SUM_TOLERANCE = 1e-6
SPACE = symbol_index(" ")

ROW_COLUMNS = (
    "participant",
    "message_id",
    "message_length",
    "position",
    "attempt",
    "decision",
    "target",
    "emitted",
    "correct",
    "neural_argmax",
    "neural_correct",
    "prior_argmax",
    "prior_correct",
    "phantom_agreement",
    "prior_capture",
    "ncf",
    "prior_share",
    "neural_displacement_bits",
    "prior_displacement_bits",
    "p_fused_emitted",
    "p_neural_emitted",
    "p_prior_emitted",
    "p_fused_target",
    "p_neural_target",
    "p_prior_target",
    "neural_top_p",
    "prior_top_p",
    "preceding_status",
    "deleted",
    "final",
    "correction_capped",
    "selections",
    "relabeled",
    "source_condition",
    "source_relative_path",
    "source_trial_number",
    "source_target",
    "n_flashes",
    "n_flashes_used",
    "capped",
    "prior_hastened",
    "neural_fallback",
    "context",
    "context_correct",
)
# Written only when an option of replay_batch is set, after ROW_COLUMNS, so default rows stay as stored.
EXTENSION_COLUMNS = ("temperature_mode", "draw_key", "backspace_failures")
TEMPERATURE_MODES = ("pooled", "out_of_fold")
DRAW_KEYINGS = ("stream", "keyed")
CAP_CONTEXTS = ("emitted", "correct_prefix")
BACKSPACE_SUCCESS = ("always", "neural_accuracy")


# ---------------------------------------------------------------- relabelling and the bank


def swap_relabel_masks(masks: np.ndarray, a: int, b: int) -> np.ndarray:
    """Exchange bits ``a`` and ``b`` in every flash mask (bit i = symbol index i).

    Every flash that lit ``a`` now lights ``b`` and vice versa; every other symbol keeps its
    flashes. The posterior of ``b`` after the swap is therefore the posterior of ``a`` before it,
    and every other symbol keeps its own. Returns a new int64 array.
    """
    for symbol in (a, b):
        if not 0 <= int(symbol) < N_SYMBOLS:
            raise ValueError(f"symbol index out of range: {symbol}")
    values = np.asarray(masks, dtype=np.int64)
    if values.ndim != 1:
        raise ValueError("flash masks must be a one-dimensional array")
    a, b = int(a), int(b)
    if a == b:
        return values.copy()
    one = np.int64(1)
    differ = ((values >> a) & one) ^ ((values >> b) & one)
    return values ^ ((differ << a) | (differ << b))


class Draw(NamedTuple):
    """One recorded selection handed out for a character.

    ``scores``, ``masks`` and ``use`` are the per-flash evidence (masks already relabelled when
    ``relabeled``), ``source_target`` the symbol index the participant was really spelling, and
    the remaining fields identify the recording.
    """

    scores: np.ndarray
    masks: np.ndarray
    use: np.ndarray
    relabeled: bool
    source_target: int = -1
    condition: str = ""
    relative_path: str = ""
    trial_number: int = -1
    source_index: int = -1


class SelectionBank:
    """The recorded selections of one participant, handed out per requested symbol.

    A symbol the participant has recorded selections of is served from those (any condition),
    without replacement and refilled when exhausted. Any other symbol is served by a single-swap
    relabel of one of the participant's checkerboard selections (conditions other than ``RC``),
    also without replacement and refilled when exhausted. Selections are held in a canonical order
    (relative path, trial number), so a bank depends only on its records and its generator.

    ``exclude`` (bank indices, ``Draw.source_index``) serves reselections of one character: an
    excluded selection is skipped, so a retry never reuses evidence that character already had.
    When every same-symbol selection is excluded the symbol is served by a relabel; when every
    relabel candidate is excluded too, the exclusion is dropped (the participant has no unused
    selection left).
    """

    def __init__(
        self,
        records: pd.DataFrame,
        participant: str,
        rng: np.random.Generator,
        relabel_excluded: Sequence[str] = RELABEL_EXCLUDED_CONDITIONS,
    ):
        own = records[records[CLUSTER] == participant]
        if own.empty:
            raise ValueError(f"no recorded selections for participant {participant!r}")
        own = own.sort_values(["relative_path", "trial_number"], kind="mergesort").reset_index(drop=True)
        self.participant = participant
        self._rng = rng
        self._scores = [np.asarray(values, dtype=float) for values in own["flash_scores"]]
        self._masks = [np.asarray(values, dtype=np.int64) for values in own["flash_masks"]]
        self._use = [np.asarray(values, dtype=bool) for values in own["artifact_free"]]
        for scores, masks, use in zip(self._scores, self._masks, self._use):
            if not len(scores) == len(masks) == len(use):
                raise ValueError(f"flash columns of participant {participant!r} do not align")
        self._targets = np.array([symbol_index(symbol) for symbol in own["target_symbol"]], dtype=int)
        self._conditions = own["condition"].astype(str).tolist()
        self._paths = own["relative_path"].astype(str).tolist()
        self._trials = own["trial_number"].astype(int).tolist()
        self._same = {int(symbol): np.flatnonzero(self._targets == symbol) for symbol in np.unique(self._targets)}
        excluded = own["condition"].astype(str).isin(list(relabel_excluded)).to_numpy()
        self._relabel_pool = np.flatnonzero(~excluded)
        self._queues: Dict[object, List[int]] = {}

    @property
    def symbols(self) -> frozenset:
        """Symbol indices this participant has recorded selections of."""
        return frozenset(self._same)

    def _take(self, key, pool: np.ndarray, exclude: frozenset = frozenset()) -> int:
        """Next index of ``pool`` from its without-replacement queue, skipping ``exclude``.

        The caller guarantees that ``pool`` has an index outside ``exclude``. When the rest of the
        queue holds only excluded indices, the queue is refilled with a fresh permutation.
        """
        for refill in (False, True):
            queue = self._queues.get(key)
            if refill or not queue:
                queue = [int(index) for index in self._rng.permutation(pool)]
                self._queues[key] = queue
            for position, index in enumerate(queue):
                if index not in exclude:
                    return queue.pop(position)
        raise AssertionError("pool has no index outside exclude")

    @staticmethod
    def _pick(pool: np.ndarray, exclude: frozenset, rng: np.random.Generator) -> int:
        """One index of ``pool`` outside ``exclude``, uniformly, from ``rng`` alone (no queue)."""
        candidates = [int(index) for index in pool if int(index) not in exclude]
        return candidates[int(rng.integers(len(candidates)))]

    def draw(self, symbol: Union[int, str], exclude: Sequence[int] = (), rng: Optional[np.random.Generator] = None) -> Draw:
        """A recorded selection for ``symbol``. With ``rng`` (a keyed draw) the selection is chosen
        uniformly by ``rng`` among the same candidates, and the bank's queues are neither read nor
        advanced: the draw depends on ``rng``, ``symbol`` and ``exclude`` only."""
        if isinstance(symbol, str):
            symbol = symbol_index(symbol)
        symbol = int(symbol)
        if not 0 <= symbol < N_SYMBOLS:
            raise ValueError(f"symbol index out of range: {symbol}")
        excluded = frozenset(int(index) for index in exclude)
        same = self._same.get(symbol)
        if same is not None and (not set(same.tolist()) <= excluded or not len(self._relabel_pool)):
            # with no checkerboard selection to relabel, a reselection reuses a recording
            usable = excluded if not set(same.tolist()) <= excluded else frozenset()
            index = self._take(("same", symbol), same, usable) if rng is None else self._pick(same, usable, rng)
            masks = self._masks[index].copy()
            relabeled = False
        else:
            if not len(self._relabel_pool):
                raise ValueError(
                    f"participant {self.participant!r} has no selection of {SYMBOLS[symbol]!r} and no "
                    "checkerboard selection to relabel"
                )
            if set(self._relabel_pool.tolist()) <= excluded:
                excluded = frozenset()
            if rng is None:
                index = self._take(("relabel",), self._relabel_pool, excluded)
            else:
                index = self._pick(self._relabel_pool, excluded, rng)
            if int(self._targets[index]) == symbol:
                masks = self._masks[index].copy()  # a checkerboard selection of the symbol itself
            else:
                masks = swap_relabel_masks(self._masks[index], int(self._targets[index]), symbol)
            relabeled = int(self._targets[index]) != symbol
        return Draw(
            scores=self._scores[index],
            masks=masks,
            use=self._use[index],
            relabeled=relabeled,
            source_target=int(self._targets[index]),
            condition=self._conditions[index],
            relative_path=self._paths[index],
            trial_number=self._trials[index],
            source_index=int(index),
        )


# ---------------------------------------------------------------- prior access


def _check_prior_rows(rows: np.ndarray, n_rows: int) -> np.ndarray:
    array = np.asarray(rows, dtype=float)
    if array.shape != (n_rows, N_SYMBOLS):
        raise ValueError(f"prior_batch_fn must return shape ({n_rows}, {N_SYMBOLS}), got {array.shape}")
    if not np.isfinite(array).all() or (array < 0).any():
        raise ValueError("prior rows must be finite and non-negative")
    if not np.allclose(array.sum(axis=1), 1.0, atol=_SUM_TOLERANCE):
        raise ValueError("prior rows must each sum to 1")
    return array


class MissingContextError(LookupError):
    """A replay that may not score new contexts reached one its prior cache does not hold."""

    def __init__(self, context: str, n_missing: int = 1):
        self.context = context
        self.n_missing = int(n_missing)
        super().__init__(
            f"the context {context!r} is not in the prior cache and this replay has no scorer "
            f"({self.n_missing} missing context(s) in this step); it was not scored and no placeholder was used"
        )


class PriorCache:
    """Wrap ``prior_batch_fn(contexts) -> (n, 36)`` so that each context string is scored once.

    A call scores only the distinct contexts it has not seen, in one call to the wrapped function,
    and returns one row per requested context (duplicates included). ``initial`` preloads
    ``{context: prior}``; ``cache`` exposes the store, ``n_scored`` the contexts scored so far.
    With ``prior_batch_fn=None`` the cache only looks contexts up: a context it lacks raises
    ``MissingContextError`` and is never scored or filled in.
    """

    def __init__(self, prior_batch_fn: Optional[Callable[[List[str]], np.ndarray]], initial: Optional[Mapping[str, np.ndarray]] = None):
        self._fn = prior_batch_fn
        self.cache: Dict[str, np.ndarray] = {}
        for context, row in (initial or {}).items():
            self.cache[str(context)] = _check_prior_rows(np.asarray(row)[None, :], 1)[0]
        self.n_scored = 0
        self.n_calls = 0

    def __call__(self, contexts: Sequence[str]) -> np.ndarray:
        contexts = [str(context) for context in contexts]
        missing = [context for context in dict.fromkeys(contexts) if context not in self.cache]
        if missing and self._fn is None:
            raise MissingContextError(missing[0], len(missing))
        if missing:
            rows = _check_prior_rows(self._fn(missing), len(missing))
            for context, row in zip(missing, rows):
                self.cache[context] = row
            self.n_scored += len(missing)
            self.n_calls += 1
        if not contexts:
            return np.empty((0, N_SYMBOLS))
        return np.stack([self.cache[context] for context in contexts])


# ---------------------------------------------------------------- interface rules


def no_space_after_space(prior: np.ndarray, context: str) -> np.ndarray:
    """The calibrated prior with the space disallowed when the context ends in a space.

    The space gets probability 0 and the other 35 symbols are renormalised. Because the prior
    temperature is a power, this equals the raw prior renormalised over the other 35 symbols at
    the same held-out temperature. A context that does not end in a space keeps its prior.
    """
    if not context.endswith(" "):
        return prior
    ruled = np.array(prior, dtype=float)
    ruled[SPACE] = 0.0
    return ruled / ruled.sum()


# ---------------------------------------------------------------- keyed draws


def draw_key(pass_index: int, participant: str, message_id: str, position: int, attempt: int) -> str:
    """The key of one emission attempt: ``pass|participant|message_id|position|attempt``."""
    return f"{int(pass_index)}|{participant}|{message_id}|{int(position)}|{int(attempt)}"


def keyed_generator(key: str, purpose: str) -> np.random.Generator:
    """A generator seeded by the SHA-256 of ``purpose`` and an attempt's key, and nothing else.

    ``purpose`` ("draws", "correction" or "backspace") separates the streams of one attempt, so that
    the recording, the p0.8 notice and the backspace outcome never shift one another.
    """
    digest = hashlib.sha256(f"{purpose}|{key}".encode("utf-8")).digest()
    return np.random.default_rng(np.random.SeedSequence(np.frombuffer(digest, dtype=np.uint32).tolist()))


def _backspace_failures(rng: np.random.Generator, accuracy: float) -> int:
    """Failed backspace attempts before the first success, each attempt succeeding with ``accuracy``."""
    failures = 0
    while not rng.random() < accuracy:
        failures += 1
    return failures


# ---------------------------------------------------------------- replay


class StoppingRule(NamedTuple):
    """A dynamic-stopping rule for ``sequential.replay_selection`` (see its docstring).

    ``cap_fallback="neural"`` gives the neural-fallback twins (P2v, P3v, P4v, P6v): a selection that
    reaches its last flash without meeting the rule emits the neural argmax instead of the fused
    argmax. Rows of such a rule carry the decision label ``rule + "v"``. ``delta`` is P6's cap in bits
    on the prior's pull; it is last and defaults to None, so every other rule is built as before.
    """

    rule: str
    tau: float
    tau_n: Optional[float] = None
    kappa: Optional[float] = None
    min_flashes: int = 0
    cap_fallback: str = "fused"
    delta: Optional[float] = None

    @property
    def label(self) -> str:
        return self.rule + ("v" if self.cap_fallback == "neural" else "")


def _per_participant(spec, participant: str, name: str):
    if isinstance(spec, Mapping):
        if participant not in spec:
            raise ValueError(f"no {name} for participant {participant!r}")
        return spec[participant]
    return spec


def _temperature(spec, participant: str, name: str) -> float:
    value = float(_per_participant(spec, participant, name))
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite, got {value}")
    return value


class _Message:
    __slots__ = ("participant", "message_id", "text", "position", "attempt", "status", "emitted", "seen", "used")

    def __init__(self, participant: str, message_id: str, text: str):
        self.participant = participant
        self.message_id = message_id
        self.text = text
        self.position = 0
        self.attempt = 1
        self.status = "first"
        self.emitted: List[str] = []  # the delivered text
        self.seen: List[str] = []  # the language model's context: the delivered text, unless a cap is continued
        self.used: List[int] = []  # bank indices already drawn for the current character

    @property
    def context(self) -> str:
        return "".join(self.seen)


def replay_batch(
    messages: Sequence[tuple],
    banks: Mapping[str, SelectionBank],
    prior_batch_fn: Callable[[List[str]], np.ndarray],
    policy: str,
    rng: Union[np.random.Generator, Mapping[str, np.random.Generator]],
    *,
    neural_temperature: Union[None, float, Mapping[str, float]],
    prior_temperature: Union[float, Mapping[str, float]],
    message_ids: Optional[Sequence[str]] = None,
    stopping: Union[None, StoppingRule, Mapping[str, StoppingRule]] = None,
    partial_temperatures: Optional[PartialTemperatures] = None,
    max_attempts: int = MAX_ATTEMPTS,
    prior_transform: Optional[Callable[[np.ndarray, str], np.ndarray]] = None,
    temperature_mode: Optional[str] = None,
    draw_keying: str = "stream",
    pass_index: Optional[int] = None,
    cap_context: str = "emitted",
    backspace_success: str = "always",
    backspace_rng: Union[None, np.random.Generator, Mapping[str, np.random.Generator]] = None,
    continuation_prefixes: Optional[Mapping[tuple, str]] = None,
    record_prospective: bool = False,
) -> pd.DataFrame:
    """Type every ``(participant, text)`` message with that participant's bank; one row per emission.

    ``prior_batch_fn(contexts)`` returns the raw (uncalibrated) prior of each context, one
    ``(n, 36)`` array per step; wrap it in ``PriorCache`` to score each context once.
    ``rng`` decides the ``p0.8`` corrections: one generator, or one per participant. The held-out
    temperatures have no default and must be passed: each is a scalar or a
    ``{participant: temperature}`` mapping. Without ``stopping`` the decision uses the full-length
    posterior calibrated with ``neural_temperature``; with it, the partial-flash path calibrated
    with ``partial_temperatures`` and the rule (one, or one per participant), ``n_flashes`` is the
    commit flash, and ``neural_temperature`` is not used (pass the full-length value or None).

    Messages advance in lockstep, so a participant's draws are interleaved across its own messages
    in step order. With one generator per participant (as the free-composition script passes), a
    participant's rows depend only on its own messages, bank and generator, never on another
    participant's; a single shared generator would couple participants through the ``p0.8``
    decisions. Within a participant the result equals typing the messages one at a
    time in distribution (every draw comes from the same without-replacement bank), not draw for
    draw: which recording serves which message depends on the interleaving.

    Each row is one emission (one selection). ``position`` is the character's index in the
    message and ``attempt`` counts its emissions; ``deleted`` marks a wrong emission removed by a
    correction (it costs ``selections = 2``: itself and the deletion), ``final`` the emission that
    stays in the text. ``preceding_status`` is the status of the previous character of the message
    (``first`` for the first character): ``correct`` (right at its first attempt), ``corrected``
    (right after at least one deletion) or ``uncorrected_error``. ``context`` is the emitted text
    the prior saw and ``context_correct`` whether it equals the message prefix.

    ``prior_transform(prior, context)`` (fixed-length decision only) changes the calibrated prior
    of each emission before fusion, for an interface rule such as ``no_space_after_space``. A
    symbol it sets to 0 is impossible: its fused probability is 0 too (the fusion's floor would
    otherwise let a near-certain neural posterior emit it), and the rows report the changed prior.

    ``continuation_prefixes`` maps every (participant, message_id) to the already emitted
    prefix and resumes at its length. It is restricted to keyed, fixed-length, no-correction
    replay; the prefix must leave at least one character. Rows include only the continuation.

    Options (each default reproduces the rows above exactly, with ``ROW_COLUMNS`` only):

    * ``temperature_mode`` names the temperatures passed: ``"pooled"`` needs one prior temperature,
      ``"out_of_fold"`` a ``{participant: temperature}`` mapping for the prior (and for the neural
      temperature of the fixed-length decision). It is written to the rows; ``None`` writes nothing.
    * ``draw_keying="keyed"`` (needs ``pass_index``): the recording of each attempt is drawn by
      ``keyed_generator(draw_key(pass_index, participant, message_id, position, attempt), "draws")``
      among the same candidates as a stream draw (same symbol first, else a relabel; never a
      recording the character already had), so it does not depend on any earlier draw of the
      participant. The p0.8 notice and the backspace outcome are keyed the same way ("correction",
      "backspace") and ``rng`` and ``backspace_rng`` are not used. Across characters the draws are
      with replacement.
    * ``cap_context="correct_prefix"``: a character still wrong at ``max_attempts`` is delivered
      wrong (``final``, ``correction_capped``), but the next context holds its target, so under
      immediate correction every context is a correct prefix. An unnoticed error under p0.8 still
      enters the context.
    * ``backspace_success="neural_accuracy"``: each deletion is followed by backspace attempts until
      one succeeds; an attempt succeeds with the participant's per-attempt neural-only accuracy in
      this replay (the mean of ``neural_correct`` over its emissions, every attempt included), drawn
      from ``backspace_rng`` (one generator or one per participant, consumed in row order) or keyed.
      A failure is a wasted selection: ``selections`` is ``2 + backspace_failures`` for a deleted
      emission. It consumes no recording and changes no text or context, so every other column is
      the same as with ``"always"``.
    """
    if continuation_prefixes is not None and (policy != "none" or draw_keying != "keyed" or stopping is not None):
        raise ValueError("continuations require keyed fixed-length replay without correction")
    if policy not in POLICIES:
        raise ValueError(f"policy must be one of {POLICIES}, got {policy!r}")
    if temperature_mode is not None and temperature_mode not in TEMPERATURE_MODES:
        raise ValueError(f"temperature_mode must be one of {TEMPERATURE_MODES} or None, got {temperature_mode!r}")
    if draw_keying not in DRAW_KEYINGS:
        raise ValueError(f"draw_keying must be one of {DRAW_KEYINGS}, got {draw_keying!r}")
    if cap_context not in CAP_CONTEXTS:
        raise ValueError(f"cap_context must be one of {CAP_CONTEXTS}, got {cap_context!r}")
    if backspace_success not in BACKSPACE_SUCCESS:
        raise ValueError(f"backspace_success must be one of {BACKSPACE_SUCCESS}, got {backspace_success!r}")
    keyed = draw_keying == "keyed"
    if keyed and pass_index is None:
        raise ValueError("keyed draws need the pass_index of their key")
    if backspace_success == "neural_accuracy" and not keyed and backspace_rng is None:
        raise ValueError("imperfect backspace with stream draws needs backspace_rng")
    if temperature_mode == "out_of_fold":
        if not isinstance(prior_temperature, Mapping):
            raise ValueError("out-of-fold temperatures need one prior temperature per participant")
        if stopping is None and not isinstance(neural_temperature, Mapping):
            raise ValueError("out-of-fold temperatures need one neural temperature per participant")
    if temperature_mode == "pooled" and isinstance(prior_temperature, Mapping):
        raise ValueError("a pooled prior temperature is one value, not a mapping")
    extended = temperature_mode is not None or (draw_keying, cap_context, backspace_success) != (
        "stream",
        "emitted",
        "always",
    )
    if stopping is not None and partial_temperatures is None:
        raise ValueError("a stopping rule needs the partial-flash temperatures (partial_temperatures)")
    if stopping is None and neural_temperature is None:
        raise ValueError("the fixed-length decision needs the held-out neural temperature")
    if prior_temperature is None:
        raise ValueError("the held-out prior temperature is required")
    if prior_transform is not None and stopping is not None:
        raise ValueError("prior_transform applies to the fixed-length decision only")
    if int(max_attempts) < 1:
        raise ValueError("max_attempts must be at least 1")
    messages = [tuple(message) for message in messages]
    if message_ids is None:
        message_ids = [str(index) for index in range(len(messages))]
    message_ids = [str(message_id) for message_id in message_ids]
    if len(message_ids) != len(messages):
        raise ValueError("message_ids must align with messages")
    if len(set(zip((m[0] for m in messages), message_ids))) != len(messages):
        raise ValueError("a participant's message ids must be unique")

    if continuation_prefixes is not None and set(continuation_prefixes) != set(zip((m[0] for m in messages), message_ids)):
        raise ValueError("continuation prefixes must match all participant and message keys")
    states: List[_Message] = []
    for (participant, text), message_id in zip(messages, message_ids):
        text = str(text)
        if not text or any(character not in SYMBOLS for character in text):
            raise ValueError(f"message {message_id!r} must be non-empty grid text, got {text!r}")
        if participant not in banks:
            raise ValueError(f"no selection bank for participant {participant!r}")
        state = _Message(participant, message_id, text)
        if continuation_prefixes is not None:
            prefix = continuation_prefixes[(participant, message_id)]
            if not isinstance(prefix, str) or not prefix or len(prefix) >= len(text) or any(c not in SYMBOLS for c in prefix):
                raise ValueError("continuation prefix must contain valid symbols and leave a subsequent character")
            state.position = len(prefix)
            state.emitted = list(prefix)
            state.seen = list(prefix)
            state.status = "correct" if prefix[-1] == text[len(prefix) - 1] else "uncorrected_error"
        states.append(state)

    def generator_for(participant: str) -> np.random.Generator:
        return _per_participant(rng, participant, "generator") if isinstance(rng, Mapping) else rng

    rows: List[dict] = []
    while True:
        active = [state for state in states if state.position < len(state.text)]
        if not active:
            break
        contexts = [state.context for state in active]
        raw_priors = _check_prior_rows(prior_batch_fn(contexts), len(contexts))
        for state, raw_prior, context in zip(active, raw_priors, contexts):
            participant = state.participant
            target_symbol = state.text[state.position]
            target = symbol_index(target_symbol)
            if keyed:
                key = draw_key(pass_index, participant, state.message_id, state.position, state.attempt)
                draw = banks[participant].draw(target, exclude=state.used, rng=keyed_generator(key, "draws"))
            else:
                key = None
                draw = banks[participant].draw(target, exclude=state.used)
            prior = apply_temperature(raw_prior, _temperature(prior_temperature, participant, "prior temperature"))
            if prior_transform is not None:
                prior = prior_transform(prior, context)
            path = posterior_path(draw.scores, unpack_membership(draw.masks), draw.use)

            if stopping is None:
                decision = "fixed"
                neural = apply_temperature(
                    path[-1], _temperature(neural_temperature, participant, "neural temperature")
                )
                used_prior = prior
                n_flashes, capped, hastened = len(path), False, False
            else:
                rule = _per_participant(stopping, participant, "stopping rule")
                if rule.rule not in RULES:
                    raise ValueError(f"unknown stopping rule {rule.rule!r}")
                decision = rule.label
                calibrated = calibrate_paths([path], np.array([participant]), partial_temperatures)[0]
                commit = replay_selection(
                    calibrated,
                    prior,
                    rule=rule.rule,
                    tau=rule.tau,
                    tau_n=rule.tau_n,
                    kappa=rule.kappa,
                    delta=rule.delta,
                    min_flashes=rule.min_flashes,
                    cap_fallback=rule.cap_fallback,
                )
                neural = calibrated[commit.n_flashes - 1]
                used_prior = effective_prior(prior, rule.rule)
                n_flashes, capped, hastened = commit.n_flashes, commit.capped, commit.prior_hastened

            fused = fuse(neural, used_prior)
            if prior_transform is not None:
                fused = np.where(used_prior > 0.0, fused, 0.0)
                fused = fused / fused.sum()
            measures = attribution_row(neural, used_prior, fused, target)
            emitted = int(measures["fused_argmax"])
            # A neural-fallback rule that reached the last flash emits the neural argmax there.
            neural_fallback = bool(
                stopping is not None and commit.capped and rule.cap_fallback == "neural" and rule.rule != "P0"
            )
            if neural_fallback:
                emitted = int(measures["neural_argmax"])
            if stopping is not None and emitted != commit.emitted:
                raise RuntimeError("the stopping engine and the attribution disagree on the emitted symbol")
            correct = emitted == target
            if neural_fallback:
                # the emission is the neural argmax: the prior neither rescued nor captured it
                measures = dict(
                    measures,
                    emitted_symbol=SYMBOLS[emitted],
                    phantom_agreement=False,
                    prior_capture=False,
                    p_fused_emitted=float(fused[emitted]),
                    p_neural_emitted=float(neural[emitted]),
                    p_prior_emitted=float(used_prior[emitted]),
                )

            deleted = False
            correction_capped = False
            if not correct and policy != "none":
                coin = keyed_generator(key, "correction") if keyed else generator_for(participant)
                noticed = policy == "immediate" or coin.random() < NOTICE_PROBABILITY
                if noticed and state.attempt < max_attempts:
                    deleted = True
                elif noticed:
                    correction_capped = True
            final = not deleted
            # NCF and the prior share describe the fused posterior; a neural-fallback emission was
            # decided by the neural evidence alone, so both are missing for it, not zero
            ncf = np.nan if neural_fallback else measures["ncf"]
            row = {
                "participant": participant,
                "message_id": state.message_id,
                "message_length": len(state.text),
                "position": state.position,
                "attempt": state.attempt,
                "decision": decision,
                "target": target_symbol,
                "emitted": SYMBOLS[emitted],
                "correct": bool(correct),
                "neural_argmax": measures["neural_only_symbol"],
                "neural_correct": measures["neural_correct"],
                "prior_argmax": measures["prior_only_symbol"],
                "prior_correct": measures["prior_correct"],
                "phantom_agreement": measures["phantom_agreement"],
                "prior_capture": measures["prior_capture"],
                "ncf": ncf,
                "prior_share": 1.0 - ncf if np.isfinite(ncf) else np.nan,
                "neural_displacement_bits": measures["neural_displacement_bits"],
                "prior_displacement_bits": measures["prior_displacement_bits"],
                "p_fused_emitted": measures["p_fused_emitted"],
                "p_neural_emitted": measures["p_neural_emitted"],
                "p_prior_emitted": measures["p_prior_emitted"],
                "p_fused_target": measures["p_fused_target"],
                "p_neural_target": measures["neural_p_target"],
                "p_prior_target": float(used_prior[target]),
                "neural_top_p": float(np.max(neural)),
                "prior_top_p": float(np.max(used_prior)),
                "preceding_status": state.status,
                "deleted": deleted,
                "final": final,
                "correction_capped": correction_capped,
                "selections": 2 if deleted else 1,
                "relabeled": bool(draw.relabeled),
                "source_condition": draw.condition,
                "source_relative_path": draw.relative_path,
                "source_trial_number": int(draw.trial_number),
                "source_target": SYMBOLS[draw.source_target] if draw.source_target >= 0 else "",
                "n_flashes": int(n_flashes),
                "n_flashes_used": int(np.count_nonzero(np.asarray(draw.use)[: int(n_flashes)])),
                "capped": bool(capped),
                "prior_hastened": bool(hastened),
                "neural_fallback": neural_fallback,
                "context": context,
                "context_correct": context == state.text[: state.position],
            }
            if extended:
                row.update(temperature_mode=temperature_mode, draw_key=key, backspace_failures=0)
            if record_prospective:
                ordered = np.sort(neural)
                positive = fused[fused > 0]
                row.update(neural_margin=float(ordered[-1] - ordered[-2]),
                           fused_entropy=float(-np.sum(positive * np.log2(positive))),
                           disagreement=bool(measures["neural_argmax"] != measures["fused_argmax"]))
            rows.append(row)

            if final:
                state.emitted.append(SYMBOLS[emitted])
                continued = correction_capped and cap_context == "correct_prefix"
                state.seen.append(target_symbol if continued else SYMBOLS[emitted])
                if correct:
                    state.status = "corrected" if state.attempt > 1 else "correct"
                else:
                    state.status = "uncorrected_error"
                state.position += 1
                state.attempt = 1
                state.used = []
            else:
                state.attempt += 1
                if draw.source_index >= 0:
                    state.used.append(int(draw.source_index))

    if backspace_success == "neural_accuracy":
        _imperfect_backspace(rows, keyed, backspace_rng)
    return pd.DataFrame(rows, columns=list(ROW_COLUMNS) + (list(EXTENSION_COLUMNS) if extended else [])
                        + (["neural_margin", "fused_entropy", "disagreement"] if record_prospective else []))


def _imperfect_backspace(rows: List[dict], keyed: bool, backspace_rng) -> None:
    """Draw the failed backspace attempts of every deletion, in row order, and charge each failure
    as one more selection. A participant's success probability is its per-attempt neural-only
    accuracy in these rows; it must be positive, or no backspace would ever succeed."""
    totals: Dict[str, List[int]] = {}
    for row in rows:
        counts = totals.setdefault(row["participant"], [0, 0])
        counts[0] += bool(row["neural_correct"])
        counts[1] += 1
    accuracy = {participant: correct / total for participant, (correct, total) in totals.items()}
    for row in rows:
        if not row["deleted"]:
            continue
        participant = row["participant"]
        if not accuracy[participant] > 0.0:
            raise ValueError(f"participant {participant!r} has a neural-only accuracy of 0: no backspace could succeed")
        if keyed:
            rng = keyed_generator(row["draw_key"], "backspace")
        else:
            rng = _per_participant(backspace_rng, participant, "backspace generator") if isinstance(backspace_rng, Mapping) else backspace_rng
        failures = _backspace_failures(rng, accuracy[participant])
        row["backspace_failures"] = failures
        row["selections"] = 2 + failures
