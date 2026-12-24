"""Closed-loop replay of conversational and unpredictable text on recorded selections.

Each participant types new text with its own recorded selections (``authorship.replay``): openly
licensed conversational AAC messages, rare first names, random six-letter strings and the
archive's digit strings. The language model sees the speller's own output as context, so errors
propagate, under three correction policies (none, immediate, noticed with probability 0.8).

Two subcommands:

``run`` replays every (target set, decoder, policy) cell for one prior and writes one parquet of
emission rows per cell and pass to ``--out-dir`` (``rows__<target set>__<prior>__<decoder>__
<decision>__<policy>__passKK.parquet``), pass by pass for all cells (``--budget-hours`` stops
before a pass that would not fit). A pass file that exists is skipped when the cell's settings
match and refused when they do not, so an interrupted run resumes. Scored priors are kept in
``prior_cache__<prior>.parquet`` next to the rows and reused. With ``--stopping`` the
conversational targets are also replayed under dynamic-stopping rules on static-collection
selections (secondary analysis; one decision per rule). ``--stopping-digest`` instead reads each
participant's rule parameters from the nested selection of the dynamic-stopping digest at run time
(rules P1, P1a, P2, P3, P4 and the neural-fallback twins P2v, P3v, P4v), together with the
partial-flash temperatures they were chosen under; ``--secondary-only`` runs just those cells.

Neural-only stopping (rule P0: commit when the neural top probability reaches tau, emit the neural
argmax) ignores the prior for the commit and the emitted symbol, so ``run --neural-only`` replays its
secondary cells under a prior's label without loading or scoring the prior: a uniform placeholder
stands in and no prior cache is written. Every pass is replayed a second time with the label's
cached prior (``--neural-only-check-cache``; a context the cache lacks gets a non-uniform prior seeded
by the context) and refused unless every row is identical. ``--reproduce-stored`` first replays
stored secondary passes of the label from the same cache and stops unless they are reproduced. The
checks are written to ``neural_only_checks__<prior>.json``. The digest sets P0 beside the other
rules, with P0 minus P1 and P2v and P3v minus P0 among its contrasts.

``digest`` reads every rows file in ``--out-dir`` and writes the digest JSON, including a
sensitivity block that leaves out participants with fewer than ``--min-recorded-selections`` (20)
recorded selections (static-collection selections for the secondary analysis). With
``--prior-cache PRIOR=PATH`` (repeatable; several caches of one prior are merged) it also re-fuses
the conversational cells under no correction and immediate correction with the space disallowed
after a space (``sensitivity_no_space_after_space``): a closed-loop re-run with the same seeds and
recordings when the cache (or a CPU scorer, the 5-gram's) covers every context it reaches, and an
open-loop re-fusion of the stored rows on their own contexts for every prior. Each version first
reproduces the stored rows without the rule, or the digest is refused.

Sensitivity analysis of the reference prior at word boundaries: ``run --word-boundary-aware`` scores
a context ending in a space with ``priors.word_boundary_prior`` (that one space removed, only tokens
beginning with a space projected, onto the character after the space) and every other context
exactly as before; ``--seed-prior-cache`` reuses the primary's cache for contexts not ending in a
space, and ``--check-against`` first rescores a sample of stored contexts not ending in a space and
stops unless they are reproduced (``unchanged_scoring_check.json``). ``digest --word-boundary-dir``
adds the ``word_boundary_aware`` block, the replay's summaries beside paired contrasts with the
primary cells; every other value of the digest is the same with or without it.

Further options (each default reproduces the stored rows and settings exactly; a
non-default value is recorded in the settings, and the rows gain ``temperature_mode``, ``draw_key``
and ``backspace_failures``):

* ``--temperature-mode out_of_fold``: each participant's own out-of-fold prior temperature
  (``strict_calibration.out_of_fold_temperatures`` on the decoders' full-length selections, which
  equals its ``t_lm_used``) instead of the pooled mean; the neural temperatures of the temperatures
  JSON are kept, after a check that they are the out-of-fold ones, and the partial-flash
  temperatures of the stopping cells are kept as they are;
* ``--draw-keying keyed``: every draw seeded by (pass, participant, message, position, attempt);
* ``--cap-context correct_prefix``: after a cap failure the language model continues from the
  correct prefix (``cap_failures`` per pass in the settings);
* ``--backspace-success neural_accuracy``: a failed backspace is a wasted selection, each attempt
  succeeding with the participant's per-attempt neural-only accuracy.

``run(..., prior_batch_fn=None)`` scores nothing: every context must be in the (seeded) prior cache,
and a missing one raises ``replay.MissingContextError``.

``--passes`` has no default and is always given: the reference prior is read at 2 passes, the
5-gram at 5 (``digest --max-passes PRIOR=N`` fixes a prior's count even when a further pass
finished). The secondary analysis runs under the immediate-correction policy unless
``--stopping-policies`` says otherwise.

Example (GPU host, from the staged code folder, BLAS threads 1; RUN is the run folder and PY the interpreter of
the pinned environment; the reference prior runs with the
headline decoder, ``ngram5_kn`` with the headline and the logistic decoders; each prior's
secondary runs after its primary, so one process scores a prior at a time):

    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
    OUT=$RUN/out/fc
    nohup caffeinate -ims nice -n 19 $PY scripts/free_composition.py run \\
        --decoder swlda8=output/intermediate/flash_swlda8.parquet \\
        --prior reference --model Qwen/Qwen2.5-32B --revision 1818d35814b8319459f4bd55ed1ac8709630f003 \\
        --device mps --dtype float16 --temperatures $OUT/temperatures.json \\
        --passes 2 --out-dir $OUT/cells > $OUT/run_reference.log 2>&1 &
    nohup caffeinate -ims nice -n 19 $PY scripts/free_composition.py run \\
        --decoder swlda8=output/intermediate/flash_swlda8.parquet \\
        --decoder logistic=output/intermediate/flash_logistic.parquet \\
        --prior ngram5_kn --temperatures $OUT/temperatures.json \\
        --passes 5 --out-dir $OUT/cells > $OUT/run_ngram.log 2>&1 &
    # secondary, per prior after its primary (own folder, seeded with that prior's cache)
    nohup caffeinate -ims nice -n 19 $PY scripts/free_composition.py run \\
        --decoder swlda8=output/intermediate/flash_swlda8.parquet \\
        --decoder logistic=output/intermediate/flash_logistic.parquet \\
        --prior ngram5_kn --temperatures $OUT/temperatures.json --secondary-only \\
        --stopping-digest results/digests/dynamic_stopping_digest.json \\
        --passes 5 --out-dir $OUT/cells_secondary > $OUT/run_ngram_secondary.log 2>&1 &

    # every rows file of both folders linked into one folder, then
    python scripts/free_composition.py digest --out-dir $OUT/digest_in \\
        --digest output/free_composition_digest.json --min-recorded-selections 20 \\
        --max-passes Qwen/Qwen2.5-32B=2

Temperatures JSON: ``{"neural": {decoder: T or {participant: T}}, "prior": {prior name: T}}``,
the prior name being ``ngram5_kn`` or the model name. Stopping JSON: ``{"P1": {"tau": ...},
"P2": {"tau": ..., "tau_n": ...}, "P4": {"tau": ..., "kappa": ...}}``; any rule may instead give
``{"by_participant": {participant: {...}}}``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import zlib
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))

from authorship.attribution import attribution_row, fuse  # noqa: E402
from authorship.calibration import apply_temperature  # noqa: E402
from authorship.flashes import posterior_path, unpack_membership  # noqa: E402
from authorship.grid import SYMBOLS, symbol_index  # noqa: E402
from authorship.provenance import code_provenance, code_sha, environment  # noqa: E402
from authorship.replay import (  # noqa: E402
    BACKSPACE_SUCCESS,
    CAP_CONTEXTS,
    CLUSTER,
    DRAW_KEYINGS,
    MAX_ATTEMPTS,
    POLICIES,
    TEMPERATURE_MODES,
    PriorCache,
    SelectionBank,
    StoppingRule,
    no_space_after_space,
    replay_batch,
    swap_relabel_masks,
)
from authorship.sequential import PartialTemperatures, fit_partial_temperatures  # noqa: E402
from authorship.strict_calibration import out_of_fold_temperatures  # noqa: E402
from authorship.validity import STATIC_CELLS  # noqa: E402
from run_stats import N_BOOTSTRAP, SEED  # noqa: E402

EASTERN = ZoneInfo("America/New_York")
TARGET_SETS = ("conversational", "rare_names", "random_strings", "digit_strings")
# How each target set is shared among participants: "fill" deals messages without replacement
# until every participant has the requested characters, "deal" gives each target to one
# participant in turn, "all" gives every target to every participant.
ASSIGNMENT = {"conversational": "fill", "rare_names": "deal", "random_strings": "deal", "digit_strings": "all"}
CHARACTERS_PER_PARTICIPANT = 425
STOPPING_POLICIES = ("immediate",)
# Sensitivity analysis: participants with fewer recorded selections than this are left out.
MIN_RECORDED_SELECTIONS = 20
SAMPLE_SEED = 0
N_NAMES = 1000
N_RANDOM_STRINGS = 1000
RANDOM_STRING_LENGTH = 6
# Static-collection cells (authorship.validity.STATIC_CELLS, no online dynamic stopping) are the only
# recordings that run their full length, so the only ones a stopping rule can be replayed on.
CACHE_CHECKPOINT_SECONDS = 600
SECONDARY_TARGET_SET = "conversational"
# Rules of the secondary analysis; P2v, P3v and P4v emit the neural argmax when they reach the cap.
SECONDARY_RULES = ("P1", "P1a", "P2", "P3", "P4", "P2v", "P3v", "P4v")
# Neural-only stopping, replayed on its own (run --neural-only), and the rules contrasted with it.
NEURAL_ONLY_RULE = "P0"
NEURAL_ONLY_CONTRAST_RULES = ("P2v", "P3v")
NEURAL_ONLY_META_KEY = "neural_only"
SECONDS_PER_FLASH = 0.25
PAUSE_SECONDS = 3.5
FLASHES_PER_BIN = 18

CORPUS_FILES = {
    "comm2": Path("comm2") / "comm2.txt",
    "imagine": Path("imagine") / "sent_test_aac.txt",
    "ssa_names": Path("ssa_names") / "names.zip",
}


# ---------------------------------------------------------------- small helpers


def now_eastern() -> str:
    return datetime.now(EASTERN).strftime("%Y-%m-%d %H:%M:%S %Z")


def log(message: str) -> None:
    print(f"[{datetime.now(EASTERN).strftime('%H:%M:%S')}] {message}", flush=True)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def tag(name: str) -> str:
    """A file-name-safe form of a prior or decoder name."""
    return "".join(character if character.isalnum() or character in "-_." else "_" for character in name)


def generator(participant: str, target_set: str, policy: str, pass_index: int, purpose: str) -> np.random.Generator:
    """The generator of one (participant, target set, policy, pass) stream; ``purpose`` separates
    the selection draws from the correction decisions so that one never shifts the other."""
    entropy = [
        SAMPLE_SEED,
        zlib.crc32(participant.encode()),
        zlib.crc32(target_set.encode()),
        zlib.crc32(policy.encode()),
        int(pass_index),
        zlib.crc32(purpose.encode()),
    ]
    return np.random.default_rng(np.random.SeedSequence(entropy))


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.bool_):
        return bool(value)
    return value


# ---------------------------------------------------------------- targets


def assign_until(
    pool: Sequence[Tuple[str, str]], participants: Sequence[str], characters: int, seed: int = SAMPLE_SEED
) -> List[Tuple[str, str, str]]:
    """Deal ``(message_id, text)`` messages without replacement, in a seeded random order, to the
    participants in turn until each has at least ``characters`` characters.

    Returns ``(participant, message_id, text)`` triples. A participant that has reached the count
    leaves the rotation; the others keep receiving messages.
    """
    order = np.random.default_rng(seed).permutation(len(pool))
    counts = {participant: 0 for participant in participants}
    active = list(participants)
    assigned: List[Tuple[str, str, str]] = []
    cursor = 0
    while active:
        for participant in list(active):
            if cursor >= len(order):
                raise ValueError(
                    f"the pool of {len(pool)} messages runs out before every participant has {characters} characters"
                )
            message_id, text = pool[int(order[cursor])]
            cursor += 1
            assigned.append((participant, message_id, text))
            counts[participant] += len(text)
            if counts[participant] >= characters:
                active.remove(participant)
    return assigned


def deal(pool: Sequence[Tuple[str, str]], participants: Sequence[str]) -> List[Tuple[str, str, str]]:
    """Target k goes to participant k modulo the number of participants."""
    return [(participants[k % len(participants)], message_id, text) for k, (message_id, text) in enumerate(pool)]


def every_participant(pool: Sequence[Tuple[str, str]], participants: Sequence[str]) -> List[Tuple[str, str, str]]:
    return [(participant, message_id, text) for participant in participants for message_id, text in pool]


def assign(target_set: str, pool, participants, characters: int) -> List[Tuple[str, str, str]]:
    rule = ASSIGNMENT.get(target_set, "deal")
    if rule == "fill":
        return assign_until(pool, participants, characters)
    if rule == "all":
        return every_participant(pool, participants)
    return deal(pool, participants)


def load_targets(corpora: Path, digit_source: Path, target_sets: Sequence[str]) -> Tuple[dict, dict]:
    """``{target set: [(message_id, text), ...]}`` and the input files with their SHA-256."""
    from authorship.replay_text import load_comm2, load_messages_with_counts, random_strings, rare_names

    targets: Dict[str, List[Tuple[str, str]]] = {}
    inputs: Dict[str, dict] = {}
    if "conversational" in target_sets:
        comm2_path = corpora / CORPUS_FILES["comm2"]
        imagine_path = corpora / CORPUS_FILES["imagine"]
        comm2 = load_comm2(comm2_path)
        imagine, imagine_dropped = load_messages_with_counts(imagine_path)
        targets["conversational"] = [(f"comm2:{k}", text) for k, text in enumerate(comm2)] + [
            (f"imagine:{k}", text) for k, text in enumerate(imagine)
        ]
        inputs["comm2"] = {"path": str(comm2_path), "sha256": file_sha256(comm2_path), "n_messages": len(comm2)}
        inputs["imagine"] = {
            "path": str(imagine_path),
            "sha256": file_sha256(imagine_path),
            "n_messages": len(imagine),
            "n_dropped": imagine_dropped,
        }
    if "rare_names" in target_sets:
        names_path = corpora / CORPUS_FILES["ssa_names"]
        names = rare_names(names_path, n=N_NAMES, seed=SAMPLE_SEED)
        targets["rare_names"] = [(f"name:{k}", name) for k, name in enumerate(names)]
        inputs["ssa_names"] = {"path": str(names_path), "sha256": file_sha256(names_path), "n_names": len(names)}
    if "random_strings" in target_sets:
        strings = random_strings(n=N_RANDOM_STRINGS, length=RANDOM_STRING_LENGTH, seed=SAMPLE_SEED)
        targets["random_strings"] = [(f"random:{k}", text) for k, text in enumerate(strings)]
    if "digit_strings" in target_sets:
        selections = pd.read_parquet(digit_source, columns=["intended_phrase", "phrase_is_numeric"])
        phrases = sorted(set(selections.loc[selections["phrase_is_numeric"].astype(bool), "intended_phrase"]))
        off_grid = [phrase for phrase in phrases if any(character not in SYMBOLS for character in phrase)]
        if off_grid:
            raise ValueError(f"digit strings outside the grid: {off_grid[:5]}")
        targets["digit_strings"] = [(f"digits:{k}", phrase) for k, phrase in enumerate(phrases)]
        inputs["digit_source"] = {"path": str(digit_source), "sha256": file_sha256(digit_source), "n_strings": len(phrases)}
    return targets, inputs


# ---------------------------------------------------------------- priors


def ngram_prior_batch_fn() -> Tuple[Callable, dict]:
    from authorship.priors import CharNgramKNPrior, load_brown_corpus

    model = CharNgramKNPrior(order=5, corpus_text=load_brown_corpus())
    return (lambda contexts: np.stack([model.prior(context) for context in contexts])), {
        "prior": "ngram5_kn",
        "order": 5,
        "corpus": "brown",
    }


WORD_BOUNDARY_KEY = "word_boundary_aware"


def reference_prior_meta(model: str, commit: str, device: str, dtype: str, word_boundary_aware: bool = False) -> dict:
    """The reference prior's identity as caches and rows record it; the word-boundary rule is named
    only when it is used, so the default is the meta every stored cache and rows file carries."""
    meta = {"prior": model, "checkpoint_revision": commit, "device": device, "dtype": dtype}
    if word_boundary_aware:
        meta[WORD_BOUNDARY_KEY] = True
    return meta


def reference_prior_batch_fn(
    model: str, revision: str, device: str, dtype: str, word_boundary_aware: bool = False
) -> Tuple[Callable, dict]:
    """``TransformerPrior.priors`` on the snapshot of ``model`` at ``revision`` (pinned by commit);
    ``word_boundary_aware`` scores contexts ending in a space with ``priors.word_boundary_prior``."""
    from remote.score_contexts import resolve_snapshot

    from authorship.priors import TransformerPrior

    folder, commit = resolve_snapshot(model, revision)
    scorer = TransformerPrior(folder, device=device, dtype=dtype, word_boundary_aware=word_boundary_aware)
    return scorer.priors, reference_prior_meta(model, commit, device, dtype, word_boundary_aware)


def neural_only_prior_batch_fn(prior_name: str) -> Tuple[Callable, dict]:
    """A uniform placeholder for the prior of neural-only stopping (P0), which reads no prior: the
    engine fuses P0 with a uniform prior whatever it is given, so no context is scored. The meta
    names the label the cells are filed under and says that no context was scored."""
    meta = {
        "prior": prior_name,
        NEURAL_ONLY_META_KEY: (
            "rule P0 ignores the prior for the commit and the emitted symbol; no context was scored and a "
            "uniform placeholder stood in for the prior"
        ),
    }
    return (lambda contexts: np.full((len(contexts), len(SYMBOLS)), 1.0 / len(SYMBOLS))), meta


def read_check_caches(paths: Sequence[Path]) -> Tuple[Dict[str, np.ndarray], dict]:
    """``{context: prior}`` merged from prior caches of one prior, and the meta they were scored with
    (every cache must carry the same meta and agree on the contexts they share)."""
    import pyarrow.parquet as pq

    merged: Dict[str, np.ndarray] = {}
    meta: Optional[dict] = None
    for path in paths:
        if not Path(path).exists():
            raise SystemExit(f"prior cache {path} not found")
        stored = json.loads((pq.read_schema(path).metadata or {}).get(b"free_composition", b"{}").decode())
        if meta is not None and stored.get("prior_meta") != meta:
            raise SystemExit(f"{path} was scored with {stored.get('prior_meta')}, the other caches with {meta}")
        meta = stored.get("prior_meta")
        for context, row in load_prior_cache(Path(path), meta).items():
            if context in merged and not np.array_equal(merged[context], row):
                raise SystemExit(f"the prior caches disagree on context {context!r}")
            merged[context] = row
    return merged, meta or {}


class ContextSeededPrior:
    """The cached prior of a context, or for a context the cache lacks a non-uniform prior seeded by
    the context (0.9 x a flat Dirichlet draw + 0.1 / 36); counts the distinct contexts of each kind."""

    def __init__(self, cache: Dict[str, np.ndarray]):
        self.cache = cache
        self.from_cache: set = set()
        self.seeded: set = set()

    def __call__(self, contexts: Sequence[str]) -> np.ndarray:
        rows = []
        for context in (str(context) for context in contexts):
            if context in self.cache:
                self.from_cache.add(context)
                rows.append(self.cache[context])
            else:
                self.seeded.add(context)
                draw = np.random.default_rng(zlib.crc32(context.encode())).dirichlet(np.ones(len(SYMBOLS)))
                rows.append(0.9 * draw + 0.1 / len(SYMBOLS))
        return np.stack(rows) if rows else np.empty((0, len(SYMBOLS)))


def load_prior_cache(path: Path, prior_meta: dict) -> Dict[str, np.ndarray]:
    if not path.exists():
        return {}
    import pyarrow.parquet as pq

    stored = json.loads((pq.read_schema(path).metadata or {}).get(b"free_composition", b"{}").decode())
    if stored.get("prior_meta") != _jsonable(prior_meta):
        raise SystemExit(f"{path} was scored with {stored.get('prior_meta')}, not {prior_meta}; move it aside")
    frame = pd.read_parquet(path)
    return {context: np.asarray(row, dtype=float) for context, row in zip(frame["context"], frame["p_lm"])}


def save_prior_cache(path: Path, cache: PriorCache, prior_meta: dict) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    contexts = list(cache.cache)
    frame = pd.DataFrame({"context": contexts, "p_lm": [cache.cache[context].tolist() for context in contexts]})
    table = pa.Table.from_pandas(frame, preserve_index=False)
    metadata = dict(table.schema.metadata or {})
    metadata[b"free_composition"] = json.dumps({"prior_meta": _jsonable(prior_meta)}).encode()
    temporary = path.with_name(path.name + ".partial")
    pq.write_table(table.replace_schema_metadata(metadata), temporary)
    temporary.replace(path)


def seed_prior_cache(paths: Sequence[Path], prior_meta: dict) -> Dict[str, np.ndarray]:
    """Priors another run scored that this prior would score identically, to start its cache.

    Each cache must have been scored with this prior's meta, with or without the word-boundary key.
    A context that does not end in a space has one value under both projections (the word-boundary
    rule scores it exactly as before), so every cache gives those; a context ending in a space is kept
    only from a cache scored with this run's own projection. So first-character caches give a
    word-boundary run only their contexts without a trailing space, as before, and a word-boundary
    cache gives a first-character run only those. Caches that disagree on a context are refused.
    """
    base = {key: value for key, value in prior_meta.items() if key != WORD_BOUNDARY_KEY}
    rule = bool(prior_meta.get(WORD_BOUNDARY_KEY))
    seeded: Dict[str, np.ndarray] = {}
    for path in paths:
        if not Path(path).exists():
            raise SystemExit(f"seed prior cache {path} not found")
        import pyarrow.parquet as pq

        stored = json.loads((pq.read_schema(path).metadata or {}).get(b"free_composition", b"{}").decode())
        cache_rule = bool((stored.get("prior_meta") or {}).get(WORD_BOUNDARY_KEY))
        cache_meta = dict(base, **{WORD_BOUNDARY_KEY: True}) if cache_rule else base
        for context, row in load_prior_cache(Path(path), cache_meta).items():
            if cache_rule != rule and context.endswith(" "):
                continue
            if context in seeded and not np.array_equal(seeded[context], row):
                raise SystemExit(f"the seed prior caches disagree on context {context!r}")
            seeded[context] = row
    return seeded


def read_reference_priors(path: Path, prior: Optional[str] = None) -> Dict[str, np.ndarray]:
    """``{context: prior}`` from a prior cache (``context``, ``p_lm``) or a scored-contexts file
    (``context_prefix``, ``p_lm``; rows of ``prior`` only when it has a ``prior_model`` column)."""
    frame = pd.read_parquet(path)
    if "prior_model" in frame and prior is not None:
        frame = frame[frame["prior_model"] == prior]
    column = "context" if "context" in frame else "context_prefix"
    contexts = frame[column].astype(str).tolist()
    if len(set(contexts)) != len(contexts):
        raise SystemExit(f"{path}: a context appears twice")
    return {context: np.asarray(row, dtype=float) for context, row in zip(contexts, frame["p_lm"])}


def check_unchanged_scoring(
    prior_batch_fn: Callable,
    references: Dict[str, Dict[str, np.ndarray]],
    n_per_reference: int = 200,
    seed: int = SAMPLE_SEED,
    tolerance: float = 0.0,
) -> dict:
    """Score a seeded sample of each reference's contexts that do not end in a space afresh and
    compare with the stored priors: the word-boundary rule must leave them exactly as they were.

    ``references`` maps a name to ``{context: prior}``; contexts ending in a space are never
    sampled. Returns, per reference, the contexts compared, how many are identical, the largest
    absolute difference and top-symbol agreement, and ``passed`` (every difference within
    ``tolerance``).
    """
    report: Dict[str, object] = {"n_per_reference": int(n_per_reference), "seed": int(seed), "tolerance": float(tolerance), "references": {}}
    passed = True
    for name, stored in references.items():
        eligible = sorted(context for context in stored if not context.endswith(" "))
        if len(eligible) > n_per_reference:
            rng = np.random.default_rng(seed)
            chosen = sorted(eligible[int(k)] for k in rng.choice(len(eligible), size=int(n_per_reference), replace=False))
        else:
            chosen = eligible
        fresh = np.asarray(prior_batch_fn(list(chosen)), dtype=float) if chosen else np.empty((0, len(SYMBOLS)))
        expected = np.stack([stored[context] for context in chosen]) if chosen else np.empty((0, len(SYMBOLS)))
        difference = np.abs(fresh - expected)
        largest = float(difference.max()) if len(chosen) else 0.0
        entry_passed = bool(len(chosen) and largest <= tolerance)
        passed = passed and entry_passed
        report["references"][name] = {
            "n_contexts": len(stored),
            "n_ending_in_space_not_sampled": len(stored) - len(eligible),
            "n_compared": len(chosen),
            "n_identical": int(sum(np.array_equal(a, b) for a, b in zip(fresh, expected))),
            "max_abs_difference": largest,
            "top_symbol_agreement": int((fresh.argmax(axis=1) == expected.argmax(axis=1)).sum()) if len(chosen) else 0,
            "passed": entry_passed,
            "contexts": list(chosen),
        }
    report["passed"] = bool(passed and references)
    return report


# ---------------------------------------------------------------- the run


@dataclass
class RunConfig:
    decoders: Dict[str, Path]
    prior_name: str
    temperatures: dict
    out_dir: Path
    passes: int
    target_sets: Tuple[str, ...] = TARGET_SETS
    policies: Tuple[str, ...] = POLICIES
    characters_per_participant: int = CHARACTERS_PER_PARTICIPANT
    stopping: Optional[dict] = None
    # per-participant nested choices read from the dynamic-stopping digest at run time
    stopping_digest: Optional[Path] = None
    stopping_rules: Tuple[str, ...] = SECONDARY_RULES
    stopping_policies: Tuple[str, ...] = STOPPING_POLICIES
    static_cells: Tuple[Tuple[str, str], ...] = STATIC_CELLS
    participants: Optional[int] = None
    max_attempts: int = MAX_ATTEMPTS
    prior_meta: dict = field(default_factory=dict)
    inputs: dict = field(default_factory=dict)
    budget_hours: Optional[float] = None
    # caches of another run whose priors this run reuses (seed_prior_cache)
    seed_prior_caches: Tuple[Path, ...] = ()
    # neural-only stopping (P0) under a prior's label, with a placeholder prior: the label's cached
    # prior that every pass is checked against, and stored secondary passes reproduced first
    neural_only: bool = False
    neural_only_check_caches: Tuple[Path, ...] = ()
    reproduce_stored: Tuple[Path, ...] = ()
    # further options; each default reproduces the stored rows and settings
    # "out_of_fold" reads temperatures["prior_out_of_fold"][prior] ({participant: T}) and keeps the
    # per-participant neural temperatures and the partial-flash ones of the stopping cells
    temperature_mode: str = "pooled"
    draw_keying: str = "stream"
    cap_context: str = "emitted"
    backspace_success: str = "always"


DEFAULT_OPTIONS = {"temperature_mode": "pooled", "draw_keying": "stream", "cap_context": "emitted", "backspace_success": "always"}
OPTION_VALUES = {
    "temperature_mode": TEMPERATURE_MODES,
    "draw_keying": DRAW_KEYINGS,
    "cap_context": CAP_CONTEXTS,
    "backspace_success": BACKSPACE_SUCCESS,
}


def run_options(config: RunConfig) -> dict:
    """The run's options, or ``{}`` when every one is at its default (rows and settings as stored)."""
    options = {name: getattr(config, name) for name in DEFAULT_OPTIONS}
    for name, value in options.items():
        if value not in OPTION_VALUES[name]:
            raise SystemExit(f"{name} must be one of {OPTION_VALUES[name]}, got {value!r}")
    return {} if options == DEFAULT_OPTIONS else options


OUT_OF_FOLD_AGREEMENT = 1e-12
# a decoder's full-length selections under output/intermediate (as scripts/replay_temperatures.py reads them)
DECODER_SELECTIONS = {"swlda8": "selections_swlda8.parquet", "logistic": "selections.parquet"}


def out_of_fold_temperature_record(
    prior_name: str, selections: Dict[str, Path], priors: Path, neural: Dict[str, object]
) -> dict:
    """Each participant's own out-of-fold prior temperature, and where it came from.

    For every decoder, ``strict_calibration.out_of_fold_temperatures`` runs on the prior's
    ``run_stats.primary_prior_frame`` of that decoder's full-length selections (one row per
    selection, so the folds are those of ``calibrated_fusion_frame`` and the value is the
    participant's ``t_lm_used``). The prior temperatures must agree across decoders, and each
    decoder's out-of-fold neural temperatures must equal ``neural[decoder]`` (the replay keeps those),
    both to 1e-12. Returns ``{"prior": {participant: T}, "source": {...}}``; the source names files by
    name and SHA-256, never by path.
    """
    from run_stats import primary_prior_frame

    prior_table = pd.read_parquet(priors)
    by_decoder: Dict[str, Dict[str, float]] = {}
    neural_difference: Dict[str, float] = {}
    for decoder, path in selections.items():
        frame = primary_prior_frame(pd.read_parquet(path), prior_table, prior_name)
        by_decoder[decoder] = {str(key): float(value) for key, value in out_of_fold_temperatures(frame, "prior").items()}
        stored = neural.get(decoder)
        if not isinstance(stored, dict):
            raise SystemExit(f"out-of-fold temperatures need the neural temperatures of {decoder!r} per participant")
        fresh = out_of_fold_temperatures(frame, "neural")
        missing = sorted(set(fresh) - set(stored))
        if missing:
            raise SystemExit(f"no neural temperature of {decoder!r} for {missing[:5]}")
        neural_difference[decoder] = max(abs(float(stored[key]) - float(value)) for key, value in fresh.items())
        if neural_difference[decoder] > OUT_OF_FOLD_AGREEMENT:
            raise SystemExit(
                f"the neural temperatures of {decoder!r} are not the out-of-fold ones "
                f"(largest difference {neural_difference[decoder]})"
            )
    decoders = list(by_decoder)
    first = by_decoder[decoders[0]]
    across = 0.0
    for decoder in decoders[1:]:
        if set(by_decoder[decoder]) != set(first):
            raise SystemExit(f"the selections of {decoders[0]!r} and {decoder!r} hold different participants")
        across = max(across, max(abs(by_decoder[decoder][key] - first[key]) for key in first))
    if across > OUT_OF_FOLD_AGREEMENT:
        raise SystemExit(f"the out-of-fold prior temperatures differ between decoders by {across}")
    source = {
        "function": "authorship.strict_calibration.out_of_fold_temperatures",
        "frame": "run_stats.primary_prior_frame of each decoder's full-length selections",
        "selections": {decoder: {"file": Path(path).name, "sha256": file_sha256(Path(path))} for decoder, path in selections.items()},
        "priors": {"file": Path(priors).name, "sha256": file_sha256(Path(priors))},
        "neural_max_abs_difference": neural_difference,
        "prior_max_abs_difference_across_decoders": across,
    }
    return {"prior": dict(sorted(first.items())), "source": source}


def _temperature_spec(temperatures: dict, kind: str, name: str):
    try:
        return temperatures[kind][name]
    except KeyError as error:
        raise SystemExit(f"no {kind} temperature for {name!r} in the temperatures") from error


_RULE_PARAMETERS = ("tau", "tau_n", "kappa", "min_flashes")


def _rule(name: str, parameters: dict) -> StoppingRule:
    """A named rule: P2v, P3v and P4v are P2, P3 and P4 with the neural fallback at the cap."""
    base, fallback = (name[:-1], "neural") if name.endswith("v") else (name, "fused")
    values = {key: parameters[key] for key in _RULE_PARAMETERS if parameters.get(key) is not None}
    return StoppingRule(rule=base, cap_fallback=fallback, **values)


def _stopping_rules(spec: dict) -> Dict[str, object]:
    """``{rule: StoppingRule or {participant: StoppingRule}}`` from the stopping JSON."""
    rules: Dict[str, object] = {}
    for name, parameters in spec.items():
        if "by_participant" in parameters:
            rules[name] = {
                participant: _rule(name, values) for participant, values in parameters["by_participant"].items()
            }
        else:
            rules[name] = _rule(name, parameters)
    return rules


def stopping_from_digest(path: Path, decoder: str, prior: str, rules: Sequence[str]) -> Tuple[dict, dict, Optional[dict]]:
    """Per-participant parameters chosen by the nested selection of the dynamic-stopping digest.

    Returns the stopping spec ``{rule: {"by_participant": {participant: choice}}}`` (each
    participant's choice is the one made on the folds that held it out, with its ``fold`` and
    ``cell`` kept beside the parameters), the digest's identity (file name, SHA-256 and code SHA;
    never an absolute path, so the settings compare across folders) and its partial-flash
    calibration record for ``decoder``. A digest without that record is refused: the nested
    choices were made under it, and a refit could differ.
    """
    path = Path(path)
    digest = json.loads(path.read_text(encoding="utf-8"))
    try:
        choices = digest["nested"][decoder][prior]["choices_true_context"]
    except KeyError as error:
        raise SystemExit(f"{path.name} has no nested choices for decoder {decoder!r} and prior {prior!r}") from error
    spec = {}
    for name in rules:
        if name not in choices:
            raise SystemExit(f"{path.name} has no nested choice for rule {name!r}")
        spec[name] = {
            "by_participant": {
                participant: {key: values[key] for key in ("fold", "cell", *_RULE_PARAMETERS) if key in values}
                for participant, values in sorted(choices[name]["by_participant"].items())
            }
        }
    record = (digest.get("calibration") or {}).get(decoder)
    if not record or "fold_temperatures_by_bin" not in record or "fold_of_participant" not in record:
        raise SystemExit(f"{path.name} has no partial-flash calibration record for decoder {decoder!r}")
    source = {"file": path.name, "sha256": file_sha256(path), "code_sha": digest.get("code_sha")}
    return spec, source, record


def partial_temperatures_from_record(record: dict) -> PartialTemperatures:
    """The partial-flash temperatures a dynamic-stopping digest stored for one decoder."""
    temperatures = [
        {bin_index: float(value) for bin_index, value in enumerate(fold)} for fold in record["fold_temperatures_by_bin"]
    ]
    return PartialTemperatures(temperatures, record["fold_of_participant"], int(record["flashes_per_bin"]))


def _refit_comparison(stored: PartialTemperatures, refit: PartialTemperatures) -> dict:
    """Whether a refit has the stored folds and bins, and its largest temperature difference
    (given only when the two are comparable)."""
    comparable = (
        len(stored) == len(refit)
        and stored.fold_of == refit.fold_of
        and stored.flashes_per_bin == refit.flashes_per_bin
        and all(sorted(a) == sorted(b) for a, b in zip(stored, refit))
    )
    difference = (
        max(abs(a[key] - b[key]) for a, b in zip(stored, refit) for key in a) if comparable else None
    )
    return {"refit_folds_equal": bool(comparable), "refit_max_abs_difference": difference}


def _read_records(path: Path) -> pd.DataFrame:
    columns = [
        "study",
        CLUSTER,
        "condition",
        "relative_path",
        "trial_number",
        "target_symbol",
        "flash_scores",
        "flash_masks",
        "artifact_free",
    ]
    records = pd.read_parquet(path, columns=columns)
    if records.duplicated(["relative_path", "trial_number"]).any():
        raise SystemExit(f"{path}: duplicate (relative_path, trial_number) keys")
    return records


def _static(records: pd.DataFrame, static_cells) -> pd.DataFrame:
    cells = {tuple(cell) for cell in static_cells}
    keep = [(study, condition) in cells for study, condition in zip(records["study"], records["condition"])]
    return records[np.asarray(keep, dtype=bool)]


def _partial_temperatures(static_records: pd.DataFrame):
    paths = [
        posterior_path(scores, unpack_membership(masks), use)
        for scores, masks, use in zip(
            static_records["flash_scores"], static_records["flash_masks"], static_records["artifact_free"]
        )
    ]
    targets = static_records["target_symbol"].map(symbol_index).to_numpy()
    return fit_partial_temperatures(paths, targets, static_records[CLUSTER].to_numpy(), flashes_per_bin=FLASHES_PER_BIN)


def _write_rows(path: Path, rows: pd.DataFrame, settings: dict) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pa.Table.from_pandas(rows, preserve_index=False)
    metadata = dict(table.schema.metadata or {})
    metadata[b"free_composition"] = json.dumps(_jsonable(settings), sort_keys=True).encode()
    temporary = path.with_name(path.name + ".partial")
    pq.write_table(table.replace_schema_metadata(metadata), temporary)
    temporary.replace(path)


def read_settings(path: Path) -> dict:
    import pyarrow.parquet as pq

    return json.loads((pq.read_schema(path).metadata or {})[b"free_composition"].decode())


def _replay_cell(
    *,
    assigned,
    records: pd.DataFrame,
    target_set: str,
    policy: str,
    pass_index: int,
    cache: PriorCache,
    neural_temperature,
    prior_temperature,
    max_attempts: int,
    stopping=None,
    partial_temperatures=None,
    prior_transform=None,
    temperature_mode: Optional[str] = None,
    draw_keying: str = "stream",
    cap_context: str = "emitted",
    backspace_success: str = "always",
) -> pd.DataFrame:
    """One pass of one cell: fresh banks and correction generators seeded for this pass (and, for an
    imperfect backspace with stream draws, a backspace generator per participant)."""
    participants = sorted({participant for participant, _, _ in assigned})
    banks = {
        participant: SelectionBank(records, participant, generator(participant, target_set, policy, pass_index, "draws"))
        for participant in participants
    }
    corrections = {
        participant: generator(participant, target_set, policy, pass_index, "correction")
        for participant in participants
    }
    backspaces = (
        {participant: generator(participant, target_set, policy, pass_index, "backspace") for participant in participants}
        if backspace_success != "always" and draw_keying == "stream"
        else None
    )
    rows = replay_batch(
        [(participant, text) for participant, _, text in assigned],
        banks,
        cache,
        policy,
        corrections,
        message_ids=[message_id for _, message_id, _ in assigned],
        neural_temperature=neural_temperature,
        prior_temperature=prior_temperature,
        stopping=stopping,
        partial_temperatures=partial_temperatures,
        max_attempts=max_attempts,
        prior_transform=prior_transform,
        temperature_mode=temperature_mode,
        draw_keying=draw_keying,
        pass_index=pass_index,
        cap_context=cap_context,
        backspace_success=backspace_success,
        backspace_rng=backspaces,
    )
    rows.insert(0, "pass_index", pass_index)
    return rows


def _assignment_digest(assigned) -> str:
    return hashlib.sha256(json.dumps(assigned, sort_keys=False).encode()).hexdigest()


PASS_SPECIFIC = ("pass_index", "code_sha", "finished", "seconds", "prior_contexts_scored", "cap_failures", "backspace_failures")


def _comparable(settings: dict) -> dict:
    """Settings without the fields that differ from one pass (or one run) to the next."""
    return {key: value for key, value in settings.items() if key not in PASS_SPECIFIC}


def cell_stem(target_set: str, prior: str, decoder: str, decision: str, policy: str) -> str:
    return f"rows__{target_set}__{tag(prior)}__{tag(decoder)}__{decision}__{policy}"


def _write_json(path: Path, value: dict) -> None:
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(_jsonable(value), indent=1, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def reproduce_stored_pass(
    path: Path,
    specs: Sequence[dict],
    cache: Dict[str, np.ndarray],
    cache_meta: dict,
    prior_name: str,
    prior_temperature,
    decoder_sha: Dict[str, str],
) -> dict:
    """Replay one stored secondary pass of ``prior_name`` from its settings on the cached prior and stop
    unless every row is reproduced exactly.

    The pass must share this run's targets, decoder records, dynamic-stopping digest, calibration and
    prior temperature (``specs`` are the run's secondary cells), and the cache must carry the meta the
    stored rows were scored with and hold every context the replay reaches."""
    settings = read_settings(path)
    stored = pd.read_parquet(path)
    if settings.get("decision") == "fixed" or settings.get("target_set") != SECONDARY_TARGET_SET:
        raise SystemExit(f"{path.name} is not a pass of the secondary analysis")
    if settings.get("prior") != prior_name or settings.get("prior_meta") != cache_meta:
        raise SystemExit(f"{path.name} was scored with {settings.get('prior_meta')}, the check caches with {cache_meta}")
    spec = next((s for s in specs if s["decoder"] == settings["decoder"] and s["policy"] == settings["policy"]), None)
    if spec is None:
        raise SystemExit(f"{path.name}: this run has no secondary cell of decoder {settings['decoder']!r}")
    stored_rule = settings.get("stopping_rule") or {}
    differing = [
        name
        for name, same in (
            ("assignment", settings["assignment_sha256"] == _assignment_digest(spec["assigned"])),
            ("decoder records", settings["decoder_records"]["sha256"] == decoder_sha[settings["decoder"]]),
            ("dynamic-stopping digest", stored_rule.get("source") == (spec.get("rule_spec") or {}).get("source")),
            ("calibration", stored_rule.get("calibration") == (spec.get("rule_spec") or {}).get("calibration")),
            ("prior temperature", settings["prior_temperature"] == json.loads(json.dumps(_jsonable(prior_temperature)))),
        )
        if not same
    ]
    if differing:
        raise SystemExit(f"{path.name}: other {', '.join(differing)} than this run")
    decision = settings["decision"]
    rule = _stopping_rules({decision: {"by_participant": stored_rule["by_participant"]}})[decision]
    try:
        rows = _replay_cell(
            assigned=spec["assigned"],
            records=spec["records"],
            target_set=settings["target_set"],
            policy=settings["policy"],
            pass_index=int(settings["pass_index"]),
            cache=CachedPrior(cache),
            neural_temperature=None,
            prior_temperature=prior_temperature,
            max_attempts=settings["max_attempts"],
            stopping=rule,
            partial_temperatures=spec["partial"],
        )
    except _MissingContext as missing:
        raise SystemExit(f"{path.name}: the check caches lack a context the replay reaches ({str(missing.args[0])[-40:]!r})")
    rows.insert(0, "policy", settings["policy"])
    rows.insert(0, "decoder", settings["decoder"])
    rows.insert(0, "prior", settings["prior"])
    rows.insert(0, "target_set", settings["target_set"])
    try:
        pd.testing.assert_frame_equal(rows[list(stored.columns)], stored, check_exact=True)
    except (AssertionError, KeyError) as error:
        raise SystemExit(f"{path.name}: the replay does not reproduce the stored rows: {error}") from error
    return {
        "sha256": file_sha256(path),
        "decision": decision,
        "pass_index": int(settings["pass_index"]),
        "n_rows": int(len(stored)),
        "identical": True,
    }


def run(config: RunConfig, targets: dict, prior_batch_fn: Callable) -> None:
    """Replay every requested cell, one pass at a time, skipping passes already written.

    Passes run in pass-major order: pass k of every cell is written (one file per cell and pass,
    ``<cell>__passKK.parquet``) before pass k + 1 starts, so an interruption loses at most the
    pass in progress and every finished pass covers every cell. With ``budget_hours`` a new pass
    starts only when the passes finished so far plus the duration of the last one stay within
    the budget (durations read from the stored files, so a resumed run counts earlier passes).

    ``prior_batch_fn=None`` scores no context: the replay reads the (seeded) cache only, and a context
    it lacks stops the run with ``MissingContextError``.
    """
    options = run_options(config)
    out_dir = Path(config.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    unknown = [policy for policy in (*config.policies, *config.stopping_policies) if policy not in POLICIES]
    if unknown:
        raise SystemExit(f"unknown policies: {unknown}")
    if int(config.passes) < 1:
        raise SystemExit("passes must be at least 1")
    if config.neural_only:
        if config.target_sets:
            raise SystemExit("a neural-only run replays the secondary analysis only, never fixed cells")
        if tuple(config.stopping_rules) != (NEURAL_ONLY_RULE,):
            raise SystemExit(f"a neural-only run replays rule {NEURAL_ONLY_RULE} only, not {list(config.stopping_rules)}")
        if not config.stopping_digest:
            raise SystemExit("a neural-only run reads its parameters from the dynamic-stopping digest")
        if not config.neural_only_check_caches:
            raise SystemExit("a neural-only run needs the label's prior cache to check every pass against")
        if config.seed_prior_caches:
            raise SystemExit("a neural-only run scores no context, so it takes no seed prior cache")
    elif config.neural_only_check_caches or config.reproduce_stored:
        raise SystemExit("check caches and stored passes to reproduce belong to a neural-only run")

    records_by_decoder = {name: _read_records(Path(path)) for name, path in config.decoders.items()}
    participant_sets = {name: sorted(records[CLUSTER].unique()) for name, records in records_by_decoder.items()}
    participants = next(iter(participant_sets.values()))
    if any(found != participants for found in participant_sets.values()):
        raise SystemExit("the decoders' flash records cover different participants")
    if config.participants is not None:
        participants = participants[: config.participants]
    decoder_sha = {name: file_sha256(Path(path)) for name, path in config.decoders.items()}

    cache_path = out_dir / f"prior_cache__{tag(config.prior_name)}.parquet"
    last_save = {"time": time.time()}

    def checkpointing_prior(contexts):
        """Score as asked and, every CACHE_CHECKPOINT_SECONDS, save what the cache holds so far
        (never for the placeholder of a neural-only run)."""
        if not config.neural_only and time.time() - last_save["time"] > CACHE_CHECKPOINT_SECONDS:
            save_prior_cache(cache_path, cache, config.prior_meta)
            last_save["time"] = time.time()
        return prior_batch_fn(contexts)

    initial = {} if config.neural_only else load_prior_cache(cache_path, config.prior_meta)
    if config.seed_prior_caches:
        seeded = seed_prior_cache(config.seed_prior_caches, config.prior_meta)
        for context, row in initial.items():
            if context in seeded and not np.array_equal(seeded[context], row):
                raise SystemExit(f"{cache_path.name} disagrees with the seed prior caches on context {context!r}")
        initial = {**seeded, **initial}
        log(f"prior cache seeded with {len(seeded)} contexts")
    cache = PriorCache(checkpointing_prior if prior_batch_fn is not None else None, initial=initial)
    prior_temperature = _temperature_spec(config.temperatures, "prior", config.prior_name)
    if config.temperature_mode == "out_of_fold":
        # each participant's own out-of-fold prior temperature; the neural ones are already per participant
        own = (config.temperatures.get("prior_out_of_fold") or {}).get(config.prior_name)
        if not isinstance(own, dict):
            raise SystemExit(f"out-of-fold temperatures need temperatures['prior_out_of_fold'][{config.prior_name!r}]")
        missing = sorted(set(participants) - set(own))
        if missing:
            raise SystemExit(f"no out-of-fold prior temperature for {missing[:5]}")
        prior_temperature = {participant: float(own[participant]) for participant in participants}
        if config.target_sets:
            pooled = [name for name in config.decoders if not isinstance(_temperature_spec(config.temperatures, "neural", name), dict)]
            if pooled:
                raise SystemExit(f"out-of-fold temperatures need the neural temperatures of {pooled} per participant")

    # ---- the cells of this invocation
    specs: List[dict] = []
    assignments = {}
    for target_set in config.target_sets:
        if target_set not in targets:
            raise SystemExit(f"no targets loaded for {target_set!r}")
        assignments[target_set] = assign(target_set, targets[target_set], participants, config.characters_per_participant)
        for decoder, records in records_by_decoder.items():
            for policy in config.policies:
                specs.append(
                    dict(target_set=target_set, decoder=decoder, decision="fixed", policy=policy,
                         assigned=assignments[target_set], records=records)
                )
    if config.stopping and config.stopping_digest:
        raise SystemExit("give the stopping parameters either as JSON or from the dynamic-stopping digest, not both")
    if config.stopping or config.stopping_digest:
        if SECONDARY_TARGET_SET not in assignments:
            assignments[SECONDARY_TARGET_SET] = assign(
                SECONDARY_TARGET_SET, targets[SECONDARY_TARGET_SET], participants, config.characters_per_participant
            )
        for decoder, records in records_by_decoder.items():
            static_records = _static(records, config.static_cells)
            static_participants = set(static_records[CLUSTER])
            assigned = [entry for entry in assignments[SECONDARY_TARGET_SET] if entry[0] in static_participants]
            if not assigned:
                raise SystemExit("no participant of the replay has static-collection selections")
            fitted = _partial_temperatures(static_records)
            partial, calibration_note = fitted, {"source": "fitted on the decoder's static selections"}
            if config.stopping_digest:
                spec, source, record = stopping_from_digest(
                    config.stopping_digest, decoder, config.prior_name, config.stopping_rules
                )
                # the calibration the nested parameters were chosen under
                partial = partial_temperatures_from_record(record)
                calibration_note = {"source": "dynamic-stopping digest", **_refit_comparison(partial, fitted)}
            else:
                spec, source = config.stopping, None
            replay_participants = {participant for participant, _, _ in assigned}
            for name, rule in _stopping_rules(spec).items():
                if isinstance(rule, dict) and not replay_participants <= set(rule):
                    missing = sorted(replay_participants - set(rule))
                    raise SystemExit(f"rule {name}: no parameters for {missing[:5]}")
                rule_spec = dict(spec[name], source=source, calibration=calibration_note) if source else spec[name]
                for policy in config.stopping_policies:
                    specs.append(
                        dict(target_set=SECONDARY_TARGET_SET, decoder=decoder, decision=name, policy=policy,
                             assigned=assigned, records=static_records, stopping=rule, partial=partial,
                             rule_spec=rule_spec, calibration_source=calibration_note["source"])
                    )

    # ---- neural-only runs: the label's cached prior to check against, stored passes reproduced first
    checks: dict = {}
    checks_path = out_dir / f"neural_only_checks__{tag(config.prior_name)}.json"
    check_cache: Dict[str, np.ndarray] = {}
    if config.neural_only:
        check_cache, check_meta = read_check_caches(config.neural_only_check_caches)
        if check_meta.get("prior", config.prior_name) != config.prior_name:
            raise SystemExit(f"the check caches hold the prior {check_meta.get('prior')!r}, not {config.prior_name!r}")
        check_prior = {
            "caches": [{"file": Path(path).name, "sha256": file_sha256(Path(path))} for path in config.neural_only_check_caches],
            "prior_meta": check_meta,
            "n_contexts": len(check_cache),
            "context_not_in_cache": "a non-uniform prior seeded by the context (0.9 x flat Dirichlet + 0.1 / 36)",
        }
        checks = json.loads(checks_path.read_text(encoding="utf-8")) if checks_path.exists() else {}
        if checks and checks.get("check_prior") != json.loads(json.dumps(_jsonable(check_prior))):
            raise SystemExit(f"{checks_path.name} was written against other check caches; move it aside")
        checks.update(label=config.prior_name, placeholder="uniform", check_prior=check_prior)
        checks.setdefault("reproduced_stored", {})
        checks.setdefault("passes", {})
        for stored_path in config.reproduce_stored:
            checks["reproduced_stored"][Path(stored_path).name] = reproduce_stored_pass(
                Path(stored_path), specs, check_cache, check_meta, config.prior_name, prior_temperature, decoder_sha
            )
            log(f"{Path(stored_path).name}: reproduced from the check caches")
        _write_json(checks_path, checks)

    def settings_for(spec: dict) -> dict:
        decoder, decision, assigned, records = spec["decoder"], spec["decision"], spec["assigned"], spec["records"]
        neural_temperature = _temperature_spec(config.temperatures, "neural", decoder)
        cell_participants = sorted({participant for participant, _, _ in assigned})
        recorded = records.groupby(CLUSTER).size()
        return {
            "target_set": spec["target_set"],
            "prior": config.prior_name,
            "prior_meta": config.prior_meta,
            "decoder": decoder,
            "decoder_records": {"path": str(config.decoders[decoder]), "sha256": decoder_sha[decoder]},
            "decision": decision,
            "stopping_rule": spec.get("rule_spec"),
            "policy": spec["policy"],
            "characters_per_participant": config.characters_per_participant,
            "assignment": ASSIGNMENT.get(spec["target_set"], "deal"),
            "assignment_sha256": _assignment_digest(assigned),
            "participants": cell_participants,
            # recordings each participant's bank holds (static-collection ones for the secondary)
            "n_recorded_selections": {participant: int(recorded[participant]) for participant in cell_participants},
            "neural_temperature": (
                neural_temperature if decision == "fixed" else f"partial-flash, {spec['calibration_source']}"
            ),
            "prior_temperature": prior_temperature,
            "max_attempts": config.max_attempts,
            "static_cells": [list(c) for c in config.static_cells] if decision != "fixed" else None,
            "inputs": config.inputs,
            # the options only when one is set, so default settings equal the stored ones
            **options,
            **(
                {"temperature_source": (config.temperatures.get("out_of_fold_source") or {}).get(config.prior_name)}
                if config.temperature_mode == "out_of_fold"
                else {}
            ),
        }

    def cell(spec: dict, pass_index: int) -> Optional[float]:
        """Write one pass of one cell (or skip it); returns the pass's seconds, stored or measured
        (None when a stored file does not record them)."""
        stem = cell_stem(spec["target_set"], config.prior_name, spec["decoder"], spec["decision"], spec["policy"])
        path = out_dir / f"{stem}__pass{pass_index:02d}.parquet"
        settings = settings_for(spec)
        expected = json.loads(json.dumps(_jsonable(settings), sort_keys=True))
        for other in sorted(out_dir.glob(f"{stem}__pass*.parquet")):
            if other.name.startswith("._"):
                continue
            if _comparable(read_settings(other)) != expected:
                raise SystemExit(f"{other.name} was written with other settings; move the cell's files aside to rerun")
        if path.exists():
            log(f"{path.name}: present, skipped")
            stored = read_settings(path).get("seconds")
            return None if stored is None else float(stored)
        started = time.time()
        scored_before = cache.n_scored

        def replay(prior_fn) -> pd.DataFrame:
            return _replay_cell(
                assigned=spec["assigned"],
                records=spec["records"],
                target_set=spec["target_set"],
                policy=spec["policy"],
                pass_index=pass_index,
                cache=prior_fn,
                neural_temperature=settings["neural_temperature"] if spec["decision"] == "fixed" else None,
                prior_temperature=prior_temperature,
                max_attempts=config.max_attempts,
                stopping=spec.get("stopping"),
                partial_temperatures=spec.get("partial"),
                temperature_mode=config.temperature_mode if options else None,
                draw_keying=config.draw_keying,
                cap_context=config.cap_context,
                backspace_success=config.backspace_success,
            )

        rows = replay(cache)
        if config.neural_only:
            # the same pass on the label's cached prior must give the same rows: P0 reads no prior
            seeded_prior = ContextSeededPrior(check_cache)
            try:
                pd.testing.assert_frame_equal(replay(seeded_prior), rows, check_exact=True)
            except AssertionError as error:
                raise SystemExit(f"{path.name}: the neural-only rows depend on the prior: {error}") from error
            checks["passes"][path.stem] = {
                "n_rows": int(len(rows)),
                "identical": True,
                "n_contexts_from_cache": len(seeded_prior.from_cache),
                "n_contexts_context_seeded": len(seeded_prior.seeded),
            }
        rows.insert(0, "policy", spec["policy"])
        rows.insert(0, "decoder", spec["decoder"])
        rows.insert(0, "prior", config.prior_name)
        rows.insert(0, "target_set", spec["target_set"])
        seconds = time.time() - started
        settings.update(
            pass_index=pass_index,
            code_sha=code_sha(),
            finished=now_eastern(),
            seconds=round(seconds, 1),
            # the placeholder of a neural-only run is not a prior: no context was scored
            prior_contexts_scored=0 if config.neural_only else cache.n_scored - scored_before,
        )
        if options:
            settings.update(
                cap_failures=int(rows["correction_capped"].sum()),
                backspace_failures=int(rows["backspace_failures"].sum()),
            )
        if not config.neural_only and cache.n_scored > scored_before:  # the cache first, so rows never outlive their scores
            save_prior_cache(cache_path, cache, config.prior_meta)
            last_save["time"] = time.time()
        _write_rows(path, rows, settings)
        if config.neural_only:
            _write_json(checks_path, checks)
        counted = f", {settings['cap_failures']} cap failures" if options else ""
        log(f"{path.name}: {len(rows)} emissions, {cache.n_scored - scored_before} new contexts{counted}, {seconds:.0f} s")
        return seconds

    # ---- pass-major execution under the budget
    spent: Optional[float] = 0.0
    last: Optional[float] = 0.0
    for pass_index in range(int(config.passes)):
        if pass_index and config.budget_hours is not None:
            if spent is None or last is None:  # an unknown duration never counts as zero
                log(f"duration of an earlier pass unknown: not starting pass {pass_index} under the budget")
                break
            if spent + last > config.budget_hours * 3600.0:
                log(
                    f"budget of {config.budget_hours} h reached: {pass_index} pass(es) finished "
                    f"({spent / 3600.0:.2f} h); pass {pass_index} would take about {last / 3600.0:.2f} h more"
                )
                break
        durations = [cell(spec, pass_index) for spec in specs]
        last = None if any(value is None for value in durations) else float(sum(durations))
        spent = None if spent is None or last is None else spent + last
        shown = "unknown" if last is None else f"{last / 3600.0:.2f} h"
        log(f"pass {pass_index} finished for every cell ({shown})")


# ---------------------------------------------------------------- the digest


def participant_bootstrap(values: pd.Series, n_replicates: int = N_BOOTSTRAP, seed: int = SEED) -> dict:
    """Participant-cluster bootstrap of a participant-weighted mean, from per-participant values.

    The same resampling as ``run_stats.cluster_bootstrap`` applied to a one-row-per-participant
    frame with ``participant_mean`` as the statistic (same generator, seed, draw sequence and
    percentiles; a participant drawn twice counts twice), computed on the values directly.
    Participants with a missing value are left out (missing is not zero). Paired contrasts pass the
    per-participant difference, so both arms are resampled together.
    """
    finite = values[np.isfinite(values.astype(float))].astype(float)
    if finite.empty:
        return {"estimate": None, "ci_low": None, "ci_high": None, "n_participants": 0}
    array = finite.to_numpy()
    rng = np.random.default_rng(seed)
    estimates = np.empty(n_replicates)
    for replicate in range(n_replicates):
        drawn = rng.choice(len(array), size=len(array), replace=True)
        estimates[replicate] = array[drawn].mean()
    return {
        "estimate": float(array.mean()),
        "ci_low": float(np.percentile(estimates, 2.5)),
        "ci_high": float(np.percentile(estimates, 97.5)),
        "n_participants": int(len(array)),
    }


def _per_participant(rows: pd.DataFrame, column: str) -> pd.Series:
    """Per-participant mean of ``column`` as float (missing values skipped, empty frame -> empty)."""
    return rows[column].astype(float).groupby(rows["participant"]).mean()


def _seconds(rows: pd.DataFrame) -> pd.Series:
    """Time of each emission's selections: flashes x 0.25 s + 3.5 s pause; a deleted emission
    also pays for its deletion, taken to last as long as the emission it removes."""
    return (rows["n_flashes"] * SECONDS_PER_FLASH + PAUSE_SECONDS) * rows["selections"]


def message_table(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per typed message (participant, pass, message id)."""
    frame = rows.assign(
        _final_prior_decided=rows["final"] & (rows["phantom_agreement"] | rows["prior_capture"]),
        _final_capture=rows["final"] & rows["prior_capture"],
        _final_wrong=rows["final"] & ~rows["correct"],
        _final_blocked=rows["final"] & rows["correction_capped"],
        _seconds=_seconds(rows),
    )
    grouped = frame.groupby(["participant", "pass_index", "message_id"], sort=True)
    table = grouped.agg(
        message_length=("message_length", "first"),
        n_final=("final", "sum"),
        n_final_wrong=("_final_wrong", "sum"),
        n_blocked=("_final_blocked", "sum"),
        any_prior_decided=("_final_prior_decided", "any"),
        any_prior_capture=("_final_capture", "any"),
        any_prior_capture_any_selection=("prior_capture", "any"),
        selections=("selections", "sum"),
        seconds=("_seconds", "sum"),
    ).reset_index()
    table["delivered_exactly"] = (table["n_final"] == table["message_length"]) & (table["n_final_wrong"] == 0)
    table["any_blocked"] = table["n_blocked"] > 0
    table["selections_per_character"] = table["selections"] / table["message_length"]
    table["seconds_per_character"] = table["seconds"] / table["message_length"]
    return table


def _bootstrap_columns(frame: pd.DataFrame, columns: Sequence[str]) -> dict:
    return {column: participant_bootstrap(_per_participant(frame, column)) for column in columns}


def summarize_cell(rows: pd.DataFrame, n_recorded_selections: Optional[Dict[str, int]] = None) -> dict:
    """Character-level, message-level and error-propagation summaries of one fixed-decision cell.

    ``n_recorded_selections`` (participant: recordings in its bank) is reported beside each
    participant's relabelled share.
    """
    character = _bootstrap_columns(
        rows, ["prior_share", "phantom_agreement", "prior_capture", "correct", "neural_correct"]
    )
    character["accuracy"] = character.pop("correct")
    character["neural_accuracy"] = character.pop("neural_correct")
    character["accuracy_change_from_prior"] = participant_bootstrap(
        _per_participant(rows, "correct") - _per_participant(rows, "neural_correct")
    )
    character["n_emissions"] = int(len(rows))
    # rows whose prior share is undefined (no displacement) are skipped by the participant means
    character["n_prior_share_missing"] = int(rows["prior_share"].isna().sum())
    # A character still wrong after the last allowed attempt although the user noticed the error.
    character["characters_blocked_at_cap"] = participant_bootstrap(
        _per_participant(rows[rows["final"]], "correction_capped")
    )

    messages = message_table(rows)
    message = _bootstrap_columns(
        messages,
        [
            "delivered_exactly",
            "any_prior_decided",
            "any_prior_capture",
            "any_prior_capture_any_selection",
            "any_blocked",
            "selections_per_character",
        ],
    )
    message["selections_per_message"] = participant_bootstrap(_per_participant(messages, "selections"))
    message["n_messages_typed"] = int(len(messages))

    relabeled = relabeled_summary(rows, n_recorded_selections)
    return {
        "character": character,
        "character_by_source": character_by_source(rows),
        "character_by_position": character_by_position(rows),
        "space_after_space": space_after_space(rows),
        "message": message,
        "error_propagation": error_propagation(rows),
        "relabeled_share": relabeled,
        "recording_reuse": recording_reuse(rows, n_recorded_selections),
        "corrections_capped": int(rows["correction_capped"].sum()),
        "n_participants": int(rows["participant"].nunique()),
        "n_passes": int(rows["pass_index"].nunique()),
    }


def error_propagation(rows: pd.DataFrame) -> dict:
    """Prior capture and error on first attempts by the status of the preceding character, with
    the paired participant contrasts after an uncorrected error minus after a correct character."""
    # First attempts only: a retry repeats its character's context and would count it twice.
    first_attempts = rows[(rows["attempt"] == 1) & (rows["preceding_status"] != "first")]
    propagation: Dict[str, object] = {
        "n_by_preceding_status": {
            status: int((first_attempts["preceding_status"] == status).sum())
            for status in ("correct", "uncorrected_error", "corrected")
        }
    }
    capture = {}
    error = {}
    for status in ("correct", "uncorrected_error", "corrected"):
        subset = first_attempts[first_attempts["preceding_status"] == status]
        capture[status] = _per_participant(subset, "prior_capture")
        error[status] = 1.0 - _per_participant(subset, "correct")
        propagation[f"capture_after_{status}"] = participant_bootstrap(capture[status])
        propagation[f"error_after_{status}"] = participant_bootstrap(error[status])
    paired = capture["uncorrected_error"].to_frame("after_error").join(capture["correct"].rename("after_correct"), how="inner")
    propagation["capture_after_uncorrected_minus_after_correct"] = participant_bootstrap(
        paired["after_error"] - paired["after_correct"]
    )
    paired = error["uncorrected_error"].to_frame("after_error").join(error["correct"].rename("after_correct"), how="inner")
    propagation["error_after_uncorrected_minus_after_correct"] = participant_bootstrap(
        paired["after_error"] - paired["after_correct"]
    )
    return propagation


SOURCE_OUTCOMES = {"accuracy": "correct", "phantom_agreement": "phantom_agreement", "prior_capture": "prior_capture", "prior_share": "prior_share"}
RECORDING_KEY = ["participant", "source_relative_path", "source_trial_number"]
POSITIONS = ("space", "word_start", "within_word")
MESSAGE_KEY = ["pass_index", "participant", "message_id"]


def _accuracy_change(rows: pd.DataFrame) -> pd.Series:
    """Per participant, fused accuracy minus neural-argmax accuracy on the same emissions."""
    return _per_participant(rows, "correct") - _per_participant(rows, "neural_correct")


def character_by_source(rows: pd.DataFrame) -> dict:
    """Character-level outcomes of emissions decided on the participant's own recording of the
    letter (``native``) and on a single-swap relabel (``relabeled``): emissions, participants and
    participant-weighted values (each participant's mean over its emissions of that source; a
    participant with no emission of a source is left out of that source), with the neural-argmax
    accuracy and the change from adding the prior on the same emissions."""
    out = {}
    for source, subset in (("native", rows[~rows["relabeled"]]), ("relabeled", rows[rows["relabeled"]])):
        entry: Dict[str, object] = {
            "n_emissions": int(len(subset)),
            "n_participants": int(subset["participant"].nunique()),
        }
        for name, column in SOURCE_OUTCOMES.items():
            entry[name] = participant_bootstrap(_per_participant(subset, column))
        entry["neural_accuracy"] = participant_bootstrap(_per_participant(subset, "neural_correct"))
        entry["accuracy_change_from_prior"] = participant_bootstrap(_accuracy_change(subset))
        out[source] = entry
    return out


def position_class(rows: pd.DataFrame) -> np.ndarray:
    """Where each emission's intended character sits in its message: ``space`` (the character is a
    space), ``word_start`` (a letter or digit that starts the message or follows a space of the
    message) or ``within_word``. Read from the message, not from the speller's own output."""
    targets = rows.drop_duplicates(MESSAGE_KEY + ["position"])[MESSAGE_KEY + ["position", "target"]]
    previous = targets.assign(position=targets["position"] + 1).rename(columns={"target": "_previous"})
    before = rows[MESSAGE_KEY + ["position"]].merge(previous, on=MESSAGE_KEY + ["position"], how="left")["_previous"]
    if len(before) != len(rows):
        raise ValueError("a message position appears twice in the targets")
    starts_word = before.isna().to_numpy() | (before == " ").to_numpy()
    if (rows["position"].to_numpy() > 0)[before.isna().to_numpy()].any():
        raise ValueError("a message position has no row for the character before it")
    space = (rows["target"] == " ").to_numpy()
    return np.where(space, "space", np.where(starts_word, "word_start", "within_word"))


def _position_entry(subset: pd.DataFrame, n_rows: int, propagation: bool) -> dict:
    entry: Dict[str, object] = {
        "n_emissions": int(len(subset)),
        "share_of_emissions": float(len(subset) / n_rows) if n_rows else None,
        "n_participants": int(subset["participant"].nunique()),
        "accuracy": participant_bootstrap(_per_participant(subset, "correct")),
        "neural_accuracy": participant_bootstrap(_per_participant(subset, "neural_correct")),
        "accuracy_change_from_prior": participant_bootstrap(_accuracy_change(subset)),
        "phantom_agreement": participant_bootstrap(_per_participant(subset, "phantom_agreement")),
        "prior_capture": participant_bootstrap(_per_participant(subset, "prior_capture")),
        "prior_share": participant_bootstrap(_per_participant(subset, "prior_share")),
        "n_capped": int(subset["correction_capped"].sum()),
        "characters_blocked_at_cap": participant_bootstrap(_per_participant(subset[subset["final"]], "correction_capped")),
    }
    if propagation:
        entry["error_propagation"] = error_propagation(subset)
    return entry


def character_by_position(rows: pd.DataFrame) -> dict:
    """Character-level outcomes, blocked characters and error propagation by the position of the
    intended character (``position_class``), plus every position but word starts together."""
    classes = position_class(rows)
    out = {name: _position_entry(rows[classes == name], len(rows), True) for name in POSITIONS}
    out["not_word_start"] = _position_entry(rows[classes != "word_start"], len(rows), False)
    return out


def _double_space(rows: pd.DataFrame) -> pd.Series:
    return (rows["emitted"] == " ") & rows["context"].str.endswith(" ")


def space_after_space(rows: pd.DataFrame) -> dict:
    """Double spaces (a space emitted when the speller's own text already ends in one) and how
    often the prior's top symbol after a space is another space."""
    double = _double_space(rows)
    after = rows[rows["context"].str.endswith(" ")]
    top = (after["prior_argmax"] == " ").astype(float)
    return {
        "n_emissions": int(len(rows)),
        "n_double_space": int(double.sum()),
        "double_space_share": participant_bootstrap(double.astype(float).groupby(rows["participant"]).mean()),
        "n_after_space": int(len(after)),
        "prior_space_top_after_space": participant_bootstrap(top.groupby(after["participant"]).mean()),
        "prior_space_top_after_space_pooled": float(top.mean()) if len(after) else None,
    }


def _pass_reuse(uses: pd.Series) -> dict:
    """Uses per recording within one pass: a recording used k times was reused k - 1 times, and
    ``repeat_share`` is the share of the pass's emissions that repeat a recording already used."""
    if uses.empty:
        return {"n_recordings_used": 0, "n_emissions": 0}
    top = uses.idxmax()
    return {
        "n_recordings_used": int(len(uses)),
        "n_emissions": int(uses.sum()),
        "uses_max": int(uses.max()),
        "uses_median": float(uses.median()),
        "repeat_share": float(1.0 - len(uses) / uses.sum()),
        "most_used": {"participant": str(top[0]), "relative_path": str(top[1]), "trial_number": int(top[2])},
    }


def recording_reuse(rows: pd.DataFrame, n_recorded_selections: Optional[Dict[str, int]] = None) -> dict:
    """How often each recorded selection decided an emission, within each pass (never pooled over
    passes), and per participant (largest use, median of the per-pass medians and mean repeat share
    over passes, beside the recordings its bank holds)."""
    by_pass: Dict[str, dict] = {}
    per_participant: Dict[str, List[pd.Series]] = {}
    for pass_index, in_pass in rows.groupby("pass_index", sort=True):
        uses = in_pass.groupby(RECORDING_KEY).size()
        by_pass[str(int(pass_index))] = _pass_reuse(uses)
        for participant, participant_uses in uses.groupby(level=0):
            per_participant.setdefault(str(participant), []).append(participant_uses)
    by_participant = {
        participant: {
            "uses_max": int(max(int(u.max()) for u in series)),
            "uses_median": float(np.median([float(u.median()) for u in series])),
            "repeat_share": float(np.mean([1.0 - len(u) / u.sum() for u in series])),
            "n_recorded_selections": (n_recorded_selections or {}).get(participant),
        }
        for participant, series in sorted(per_participant.items())
    }
    return {"by_pass": by_pass, "by_participant": by_participant}


def relabeled_summary(rows: pd.DataFrame, n_recorded_selections: Optional[Dict[str, int]] = None) -> dict:
    """Share of emissions decided on a single-swap relabel: pooled, participant-weighted and per participant."""
    share = _per_participant(rows, "relabeled")
    emissions = rows.groupby("participant").size()
    return {
        "pooled": float(rows["relabeled"].astype(float).mean()),
        "participant_weighted": participant_bootstrap(share),
        "by_participant": {
            participant: {
                "share": float(share[participant]),
                "n_emissions": int(emissions[participant]),
                "n_recorded_selections": (n_recorded_selections or {}).get(participant),
            }
            for participant in share.index
        },
    }


STOPPING_CHARACTER = ("correct", "prior_capture", "phantom_agreement", "prior_share", "n_flashes", "capped", "prior_hastened")
STOPPING_MESSAGE = ("delivered_exactly", "selections", "seconds", "seconds_per_character")
STOPPING_CONTRASTS = ("correct", "prior_capture", "n_flashes", "delivered_exactly", "selections", "seconds")


def _stopping_participant_values(rows: pd.DataFrame) -> Dict[str, pd.Series]:
    messages = message_table(rows)
    values = {column: _per_participant(rows, column) for column in STOPPING_CHARACTER}
    values.update({column: _per_participant(messages, column) for column in STOPPING_MESSAGE})
    if "neural_fallback" in rows:
        values["neural_fallback"] = _per_participant(rows, "neural_fallback")
    return values


def summarize_stopping(cells: Dict[str, pd.DataFrame], n_recorded_selections: Optional[Dict[str, int]] = None) -> dict:
    """Per-rule summaries and paired participant contrasts of each rule against P1, of each
    neural-fallback twin (P2v, P3v, P4v) against its rule, and of P2v and P3v against neural-only
    stopping (P0) when P0 was replayed."""
    values = {rule: _stopping_participant_values(rows) for rule, rows in cells.items()}
    summary: Dict[str, object] = {"rules": {}, "contrasts": {}}
    for rule, rule_values in values.items():
        summary["rules"][rule] = {
            ("accuracy" if column == "correct" else column): participant_bootstrap(series)
            for column, series in rule_values.items()
        }
        rows = cells[rule]
        summary["rules"][rule]["n_emissions"] = int(len(rows))
        # neural-fallback emissions have no prior share; the participant means skip them
        summary["rules"][rule]["n_prior_share_missing"] = int(rows["prior_share"].isna().sum())
        summary["rules"][rule]["character_by_source"] = character_by_source(rows)
        summary["rules"][rule]["relabeled_share"] = relabeled_summary(rows, n_recorded_selections)
        summary["rules"][rule]["recording_reuse"] = recording_reuse(rows, n_recorded_selections)
    pairs = [(rule, "P1") for rule in sorted(values) if rule != "P1"] if "P1" in values else []
    pairs += [(rule, rule[:-1]) for rule in sorted(values) if rule.endswith("v") and rule[:-1] in values]
    if NEURAL_ONLY_RULE in values:
        pairs += [(rule, NEURAL_ONLY_RULE) for rule in NEURAL_ONLY_CONTRAST_RULES if rule in values]
    for rule, base in pairs:
        contrast = {}
        for column in STOPPING_CONTRASTS:
            paired = values[rule][column].to_frame("rule").join(values[base][column].rename("base"), how="inner")
            contrast["accuracy" if column == "correct" else column] = participant_bootstrap(
                paired["rule"] - paired["base"]
            )
        summary["contrasts"][f"{rule}_minus_{base}"] = contrast
    return summary


def rule_parameters(spec: Optional[dict], participants: Sequence[str]) -> dict:
    """``{parameter: {value: participants}}`` of one rule over the given participants."""
    if not spec:
        return {}
    chosen = spec["by_participant"] if "by_participant" in spec else {participant: spec for participant in participants}
    out: Dict[str, dict] = {}
    for name in _RULE_PARAMETERS:
        counts: Dict[str, int] = {}
        for participant in participants:
            value = (chosen.get(participant) or {}).get(name)
            if value is not None:
                counts[str(value)] = counts.get(str(value), 0) + 1
        if counts:
            out[name] = dict(sorted(counts.items()))
    return out


def _sample(rows: pd.DataFrame) -> dict:
    first_pass = rows[rows["pass_index"] == rows["pass_index"].min()]
    messages = first_pass.drop_duplicates(["participant", "message_id"])
    per_participant = messages.groupby("participant")["message_length"].sum()
    return {
        "n_participants": int(messages["participant"].nunique()),
        "n_messages": int(len(messages)),
        "n_distinct_messages": int(messages["message_id"].nunique()),
        "n_characters": int(messages["message_length"].sum()),
        "characters_per_participant": {
            "min": int(per_participant.min()),
            "median": float(per_participant.median()),
            "max": int(per_participant.max()),
        },
        "n_passes": int(rows["pass_index"].nunique()),
    }


DEFINITIONS = {
    "emission": "one selection that emitted a symbol; a character reselected after a deletion has several",
    "prior_share": "1 - neural contribution fraction of the fused posterior, per emission",
    "accuracy_change_from_prior": "per participant, fused accuracy minus neural-argmax accuracy on the same emissions",
    "delivered_exactly": "the text left after corrections equals the message",
    "any_prior_decided": "at least one delivered character is a phantom agreement or a prior capture",
    "any_prior_capture": "at least one delivered character is a prior capture",
    "any_prior_capture_any_selection": "at least one emission, delivered or deleted, is a prior capture",
    "selections": "emissions plus deletions; a deleted emission costs two selections",
    "error_propagation": "first attempts by the status of the preceding character of the message",
    "relabeled_share": "share of emissions decided on a single-swap relabelled selection",
    "character_by_source": "character-level outcomes split by whether the emission used the participant's own recording of the letter (native) or a single-swap relabel of another recording (relabeled); participant-weighted within each source",
    "recording_reuse": "uses per recorded selection (emissions decided on it) within each pass, never pooled over passes, policies or rules; a recording used k times was reused k - 1 times; repeat_share is the share of a pass's emissions that repeat a recording already used in it; per participant: largest use, median of the per-pass medians and mean repeat share",
    "neural_fallback": "reached the cap under a v rule; emitted the neural argmax (its NCF and prior share are missing, and the participant means skip them: n_prior_share_missing)",
    "n_prior_share_missing": "emissions without a prior share (neural-fallback emissions, or no displacement at all), skipped by the participant means",
    "secondary_scope": "participants of the fixed-decision cells that the secondary analysis does not replay",
    "any_blocked": "at least one delivered character of the message is blocked at the cap",
    "sensitivity_min_selections": "the same summaries without participants whose bank holds fewer recorded selections than the threshold (static-collection selections for the secondary)",
    "characters_blocked_at_cap": "share of delivered characters left wrong because every allowed reselection (max_attempts) was wrong too",
    "seconds": "secondary only: flashes x 0.25 s + 3.5 s per selection; a deletion lasts as long as the emission it removes",
    "participant_weighting": "participant-weighted means, all passes pooled within participant; 2000-replicate participant bootstrap",
    "character_by_position": "character-level outcomes by the position of the intended character in its message: space (the character is a space), word_start (a letter or digit that starts the message or follows a space of the message), within_word (any other letter or digit), not_word_start (space and within_word together); positions come from the message, not from the speller's output; participant-weighted within each position; error_propagation as for the cell, within the position; n_capped counts emissions blocked at the cap",
    "double_space_share": "share of emissions that emit a space when the speller's own text (the context) already ends in a space; participant-weighted, n_double_space beside it",
    "prior_space_top_after_space": "among emissions whose context (the speller's own text) ends in a space, the share whose calibrated prior puts its highest probability on the space; participant-weighted, pooled beside it",
    "secondary_contrasts": "rule_minus_P1 contrasts each rule with confidence-only stopping on the fused posterior (P1); P0_minus_P1, P2v_minus_P0 and P3v_minus_P0 set the rules beside neural-only stopping (P0), which uses the neural evidence alone; every contrast pairs each participant's values, and the replays share their seeds (prior, decoder and rule are not in them), so paired rules start from the same draws",
    "neural_only_stopping": "secondary rule P0: commits at the first flash where the neural top probability reaches tau and emits the neural argmax, so the prior enters neither the commit nor the emitted symbol; tau is its nested per-participant choice from the dynamic-stopping digest. Its cells are filed under each prior's label with that prior's passes and seeds, replayed without scoring a context (a uniform placeholder stood in for the prior); every pass was replayed again on the label's cached prior (a context-seeded non-uniform prior where the cache lacked a context) and every row was identical. Its phantom agreement and prior capture are 0 by construction, and its prior share is the residue of a fusion with a uniform prior",
    "backspace": "a correction is modelled as a backspace selection, which the archive's 36-symbol grid does not have: the backspace is always decoded correctly, counts as one selection (selections) and lasts as long as the selection it removes (seconds)",
    "attempt_cap": "a character still wrong after max_attempts (20) attempts is delivered wrong (characters_blocked_at_cap); every attempt is an emission, so each of its wrong attempts counts in the per-emission accuracy",
    "rule_parameters": "secondary: each rule's nested per-participant parameters as chosen on the archive's copy-spelling selections (single words), as {value: participants}; they are not re-chosen for conversational text, so a threshold that suits single words can commit early here (for example the 5-gram's P1, whose accuracy is rules.P1.accuracy)",
    "sensitivity_no_space_after_space": "conversational targets re-fused from the cached priors with the space disallowed whenever the context ends in a space (the calibrated prior set to 0 on the space and renormalised over the other 35 symbols, which equals the raw prior renormalised at the same held-out temperature), under no correction and immediate correction; primary is the stored cell; rule_minus_primary pairs each participant's values. closed_loop re-runs the replay with the same seeds and recordings, so later contexts and draws follow the changed emissions; it is available only when the prior cache, or a CPU scorer (the 5-gram), covers every context it reaches. open_loop_stored_rows is an open-loop approximation: each stored emission is re-fused on its own stored context; under no correction later contexts keep the earlier unchanged emissions; under immediate correction each character keeps its stored attempts up to the first correct one, so later characters keep their stored recordings, and contexts after a character the primary blocked at the cap keep the blocked emission (n_emissions_after_a_changed_character counts emissions whose message has an earlier character delivered differently). reported names the version shown first. Both versions first reproduce the stored rows without the rule",
}


def _summaries(cells: List[Tuple[dict, pd.DataFrame]]) -> Tuple[dict, dict, dict]:
    """``results``, ``secondary`` and ``sample`` blocks from ``(settings, rows)`` cells."""
    results: Dict[str, dict] = {}
    secondary_cells: Dict[tuple, Dict[str, pd.DataFrame]] = {}
    secondary_counts: Dict[tuple, Dict[str, int]] = {}
    secondary_specs: Dict[tuple, Dict[str, Optional[dict]]] = {}
    samples: Dict[str, List[Tuple[str, dict]]] = {}
    for settings, rows in cells:
        target_set, prior, decoder, decision, policy = (
            settings["target_set"],
            settings["prior"],
            settings["decoder"],
            settings["decision"],
            settings["policy"],
        )
        if decision == "fixed":
            if rows.empty:  # every participant of the cell left out (sensitivity analysis)
                summary = {"n_participants": 0}
            else:
                summary = summarize_cell(rows, settings.get("n_recorded_selections"))
                samples.setdefault(target_set, []).append((prior, _sample(rows)))
            results.setdefault(target_set, {}).setdefault(prior, {}).setdefault(decoder, {})[policy] = summary
        else:
            secondary_cells.setdefault((prior, decoder, policy), {})[decision] = rows
            secondary_counts[(prior, decoder, policy)] = settings.get("n_recorded_selections") or {}
            secondary_specs.setdefault((prior, decoder, policy), {})[decision] = settings.get("stopping_rule")
    secondary: Dict[str, dict] = {}
    for (prior, decoder, policy), by_rule in sorted(secondary_cells.items()):
        if any(rows.empty for rows in by_rule.values()):
            summary = {"n_participants": 0}
        else:
            summary = summarize_stopping(by_rule, secondary_counts.get((prior, decoder, policy)))
            summary["rule_parameters"] = {
                rule: rule_parameters(secondary_specs[(prior, decoder, policy)][rule], sorted(rows["participant"].unique()))
                for rule, rows in sorted(by_rule.items())
            }
        secondary.setdefault(prior, {}).setdefault(decoder, {})[policy] = summary
    # Every fixed cell of a target set types the same messages; only the passes differ by prior.
    sample: Dict[str, dict] = {}
    for target_set, entries in samples.items():
        shared = {key: value for key, value in entries[0][1].items() if key != "n_passes"}
        passes: Dict[str, set] = {}
        for prior, entry in entries:
            if {key: value for key, value in entry.items() if key != "n_passes"} != shared:
                raise SystemExit(f"the fixed cells of {target_set} do not type the same messages")
            passes.setdefault(prior, set()).add(entry["n_passes"])
        sample[target_set] = dict(
            shared,
            n_passes={prior: (counts.pop() if len(counts) == 1 else sorted(counts)) for prior, counts in sorted(passes.items())},
        )
    return results, secondary, sample


# ---------------------------------------------------------------- interface rule: no space after a space

RULE_TARGET_SET = "conversational"
RULE_POLICIES = ("none", "immediate")
REFUSED_COLUMNS = (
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
)
_REFUSED_FLOATS = tuple(column for column in REFUSED_COLUMNS if column.startswith(("p_", "ncf", "prior_share")) or column.endswith(("_bits", "_top_p")))
# a stored value and its re-fusion count as the same when they differ by no more than this
REPRODUCTION_TOLERANCE = 1e-12


@dataclass
class RuleSensitivityInputs:
    """What the no-space-after-space sensitivity needs beyond the rows files.

    ``prior_caches``: ``{prior: [cache parquet, ...]}`` (merged; they must agree where they overlap);
    ``targets``: the target sets as ``run`` loads them (the assignment is rebuilt and checked against
    each cell's stored SHA-256); ``scorers``: ``{prior: factory}`` returning ``(prior_batch_fn,
    prior_meta)`` for priors that can score a context the caches lack on CPU.
    """

    prior_caches: Dict[str, List[Path]]
    targets: dict
    scorers: Dict[str, Callable[[], Tuple[Callable, dict]]] = field(default_factory=dict)


class _MissingContext(Exception):
    pass


class CachedPrior:
    """Raw priors from the stored cache; a context it lacks is scored by ``scorer`` (built on the
    first miss, its prior_meta checked) or, without one, raises ``_MissingContext``.

    ``stored`` names the contexts of the stored caches; ``beyond`` collects every other context a
    replay asked for (scored here, now or for an earlier cell), so its size does not depend on the
    order the cells run in."""

    def __init__(
        self,
        cache: Dict[str, np.ndarray],
        scorer: Optional[Callable] = None,
        prior_meta: Optional[dict] = None,
        stored: Optional[frozenset] = None,
    ):
        self.cache = cache
        self._factory = scorer
        self._meta = prior_meta
        self._fn: Optional[Callable] = None
        self.stored = frozenset(cache) if stored is None else stored
        self.beyond: set = set()

    def __call__(self, contexts: Sequence[str]) -> np.ndarray:
        contexts = [str(context) for context in contexts]
        self.beyond.update(context for context in contexts if context not in self.stored)
        missing = [context for context in dict.fromkeys(contexts) if context not in self.cache]
        if missing:
            if self._factory is None:
                raise _MissingContext(missing[0])
            if self._fn is None:
                fn, meta = self._factory()
                if _jsonable(meta) != _jsonable(self._meta):
                    raise SystemExit(f"the CPU scorer is {meta}, the rows were scored with {self._meta}")
                self._fn = fn
            scored = np.asarray(self._fn(missing), dtype=float)
            for context, row in zip(missing, scored):
                self.cache[context] = row
        if not contexts:
            return np.empty((0, len(SYMBOLS)))
        return np.stack([self.cache[context] for context in contexts])


def _merged_cache(paths: Sequence[Path], prior_meta: dict) -> Dict[str, np.ndarray]:
    merged: Dict[str, np.ndarray] = {}
    for path in paths:
        if not Path(path).exists():
            raise SystemExit(f"prior cache {path} not found")
        for context, row in load_prior_cache(Path(path), prior_meta).items():
            if context in merged and not np.array_equal(merged[context], row):
                raise SystemExit(f"the prior caches disagree on context {context!r}")
            merged[context] = row
    return merged


def _resolve_records(settings: dict) -> Path:
    """The decoder's flash records named in the settings, found as stored or under the project,
    with the stored SHA-256."""
    stored = settings["decoder_records"]
    for candidate in (Path(stored["path"]), PROJECT / stored["path"]):
        if candidate.exists() and file_sha256(candidate) == stored["sha256"]:
            return candidate
    raise SystemExit(f"no flash records {stored['path']} with SHA-256 {stored['sha256']}")


def _temperature_of(spec, participant: str) -> float:
    return float(spec[participant]) if isinstance(spec, dict) else float(spec)


def refuse_rows(
    rows: pd.DataFrame,
    records: pd.DataFrame,
    *,
    neural_temperature,
    prior_temperature,
    cache: Dict[str, np.ndarray],
    transform: Optional[Callable] = None,
    memo: Optional[dict] = None,
) -> pd.DataFrame:
    """Each fixed-decision emission fused again on its own stored context, from its recorded
    selection (relabelled as stored) and the cached raw prior, optionally with an interface rule.

    The columns of ``REFUSED_COLUMNS`` are recomputed exactly as ``replay_batch`` computes them;
    every other column (context, attempt, status and the rest) is kept as stored. ``memo`` keeps
    neural posteriors across calls (key: participant, recording, relabelled target).
    """
    memo = {} if memo is None else memo
    where = {
        (participant, path, int(trial)): k
        for k, (participant, path, trial) in enumerate(zip(records[CLUSTER], records["relative_path"], records["trial_number"]))
    }
    values: Dict[str, list] = {column: [] for column in REFUSED_COLUMNS}
    for row in rows[["participant", "source_relative_path", "source_trial_number", "source_target", "target", "relabeled", "context"]].itertuples(index=False):
        participant, path, trial, source, target_symbol, relabeled, context = row
        key = (participant, path, int(trial), target_symbol, bool(relabeled))
        neural = memo.get(key)
        if neural is None:
            k = where[key[:3]]
            masks = np.asarray(records["flash_masks"].iat[k], dtype=np.int64)
            if relabeled:
                masks = swap_relabel_masks(masks, symbol_index(source), symbol_index(target_symbol))
            path_posterior = posterior_path(
                np.asarray(records["flash_scores"].iat[k], dtype=float),
                unpack_membership(masks),
                np.asarray(records["artifact_free"].iat[k], dtype=bool),
            )
            neural = apply_temperature(path_posterior[-1], _temperature_of(neural_temperature, participant))
            memo[key] = neural
        prior = apply_temperature(cache[context], _temperature_of(prior_temperature, participant))
        if transform is not None:
            prior = transform(prior, context)
        fused = fuse(neural, prior)
        if transform is not None:
            fused = np.where(prior > 0.0, fused, 0.0)
            fused = fused / fused.sum()
        target = symbol_index(target_symbol)
        measures = attribution_row(neural, prior, fused, target)
        emitted = int(measures["fused_argmax"])
        ncf = measures["ncf"]
        for column, value in (
            ("emitted", SYMBOLS[emitted]),
            ("correct", bool(emitted == target)),
            ("neural_argmax", measures["neural_only_symbol"]),
            ("neural_correct", measures["neural_correct"]),
            ("prior_argmax", measures["prior_only_symbol"]),
            ("prior_correct", measures["prior_correct"]),
            ("phantom_agreement", measures["phantom_agreement"]),
            ("prior_capture", measures["prior_capture"]),
            ("ncf", ncf),
            ("prior_share", 1.0 - ncf if np.isfinite(ncf) else np.nan),
            ("neural_displacement_bits", measures["neural_displacement_bits"]),
            ("prior_displacement_bits", measures["prior_displacement_bits"]),
            ("p_fused_emitted", measures["p_fused_emitted"]),
            ("p_neural_emitted", measures["p_neural_emitted"]),
            ("p_prior_emitted", measures["p_prior_emitted"]),
            ("p_fused_target", measures["p_fused_target"]),
            ("p_neural_target", measures["neural_p_target"]),
            ("p_prior_target", float(prior[target])),
            ("neural_top_p", float(np.max(neural))),
            ("prior_top_p", float(np.max(prior))),
        ):
            values[column].append(value)
    out = rows.copy()
    for column in REFUSED_COLUMNS:
        out[column] = pd.Series(values[column], index=rows.index, dtype=rows[column].dtype)
    return out


def _reproduction(stored: pd.DataFrame, refused: pd.DataFrame) -> Tuple[bool, float]:
    """Whether a re-fusion without the rule returns the stored values, and the largest difference."""
    same = all(stored[column].tolist() == refused[column].tolist() for column in REFUSED_COLUMNS if column not in _REFUSED_FLOATS)
    largest = 0.0
    for column in _REFUSED_FLOATS:
        a, b = stored[column].to_numpy(float), refused[column].to_numpy(float)
        if not np.array_equal(np.isnan(a), np.isnan(b)):
            return False, float("inf")
        finite = ~np.isnan(a)
        if finite.any():
            largest = max(largest, float(np.max(np.abs(a[finite] - b[finite]))))
    return bool(same and largest <= REPRODUCTION_TOLERANCE), largest


def _final_status(frame: pd.DataFrame) -> pd.Series:
    """Status each delivered character leaves for the next one (``preceding_status`` values)."""
    return pd.Series(
        np.where(frame["correct"], np.where(frame["attempt"] > 1, "corrected", "correct"), "uncorrected_error"),
        index=frame.index,
    )


def open_loop_rows(stored: pd.DataFrame, refused: pd.DataFrame, policy: str) -> Tuple[pd.DataFrame, dict]:
    """The open-loop version of one cell from its stored rows re-fused under the rule.

    Under no correction every stored emission stays. Under immediate correction each character
    keeps its stored attempts up to the first one that is now correct (earlier ones are deleted);
    a character with no correct attempt keeps all of them, the last one delivered, blocked at the
    cap when it was blocked in the stored rows (``n_unresolved`` counts any other such character:
    the stored rows hold no further attempt). Statuses are recomputed from the delivered
    characters; contexts stay as stored. Returns the rows and their counts.
    """
    frame = refused.copy()
    frame["_stored_emitted"] = stored["emitted"].to_numpy()
    frame["_stored_capped"] = stored["correction_capped"].to_numpy()
    frame = frame.sort_values(MESSAGE_KEY + ["position", "attempt"], kind="mergesort")
    character = MESSAGE_KEY + ["position"]
    if policy == "none":
        if not (frame["attempt"] == 1).all():
            raise ValueError("a no-correction cell has a second attempt")
    elif policy == "immediate":
        first_correct = frame[frame["correct"]].groupby(character)["attempt"].min().rename("_first_correct")
        frame = frame.join(first_correct, on=character)
        frame = frame[frame["_first_correct"].isna() | (frame["attempt"] <= frame["_first_correct"])].drop(columns="_first_correct")
    else:
        raise ValueError(f"the open-loop version covers policies none and immediate, not {policy!r}")
    last = frame.groupby(character)["attempt"].transform("max")
    frame["final"] = frame["attempt"] == last
    frame["deleted"] = ~frame["final"]
    frame["selections"] = np.where(frame["deleted"], 2, 1)
    frame["correction_capped"] = frame["final"] & ~frame["correct"] & frame["_stored_capped"]
    unresolved = frame["final"] & ~frame["correct"] & ~frame["_stored_capped"] & (policy == "immediate")
    finals = frame[frame["final"]]
    status = _final_status(finals)
    status_of = dict(zip(map(tuple, finals[character].to_numpy().tolist()), status))
    frame["preceding_status"] = [
        "first" if position == 0 else status_of[(p, who, message, position - 1)]
        for p, who, message, position in frame[character].itertuples(index=False)
    ]
    # a character changed when the symbol it delivers differs from the symbol the stored rows delivered
    delivered_before = stored[stored["final"]].set_index(character)["emitted"].rename("_delivered_before")
    finals = finals.join(delivered_before, on=character)
    changed = finals["emitted"] != finals["_delivered_before"]
    first_change = finals[changed].groupby(MESSAGE_KEY)["position"].min().rename("_first_change")
    after = frame.join(first_change, on=MESSAGE_KEY)["_first_change"]
    n_after = int((frame["position"] > after).sum())
    counts = {
        "n_emissions_changed": int((refused["emitted"] != stored["emitted"]).sum()),
        "n_characters_delivered_differently": int(changed.sum()),
        "n_emissions_after_a_changed_character": n_after,
        "share_after_a_changed_character": float(n_after / len(frame)) if len(frame) else None,
        "n_unresolved": int(unresolved.sum()),
    }
    return frame.drop(columns=["_stored_emitted", "_stored_capped"]).reset_index(drop=True), counts


def _rule_participant_values(rows: pd.DataFrame) -> Dict[str, pd.Series]:
    messages = message_table(rows)
    word_start = rows[position_class(rows) == "word_start"]
    return {
        "accuracy": _per_participant(rows, "correct"),
        "accuracy_change_from_prior": _accuracy_change(rows),
        "word_start_accuracy_change_from_prior": _accuracy_change(word_start),
        "delivered_exactly": _per_participant(messages, "delivered_exactly"),
        "selections_per_message": _per_participant(messages, "selections"),
        "double_space_share": _double_space(rows).astype(float).groupby(rows["participant"]).mean(),
    }


def rule_summary(rows: pd.DataFrame) -> dict:
    """The outcomes the sensitivity reports for one version of one cell (stored or re-fused)."""
    messages = message_table(rows)
    classes = position_class(rows)
    by_position = {}
    for name in (*POSITIONS, "not_word_start"):
        subset = rows[classes != "word_start"] if name == "not_word_start" else rows[classes == name]
        by_position[name] = {
            "n_emissions": int(len(subset)),
            "accuracy": participant_bootstrap(_per_participant(subset, "correct")),
            "accuracy_change_from_prior": participant_bootstrap(_accuracy_change(subset)),
            "n_capped": int(subset["correction_capped"].sum()),
        }
    spaces = space_after_space(rows)
    return {
        "n_emissions": int(len(rows)),
        "accuracy": participant_bootstrap(_per_participant(rows, "correct")),
        "neural_accuracy": participant_bootstrap(_per_participant(rows, "neural_correct")),
        "accuracy_change_from_prior": participant_bootstrap(_accuracy_change(rows)),
        "phantom_agreement": participant_bootstrap(_per_participant(rows, "phantom_agreement")),
        "prior_capture": participant_bootstrap(_per_participant(rows, "prior_capture")),
        "characters_blocked_at_cap": participant_bootstrap(_per_participant(rows[rows["final"]], "correction_capped")),
        "by_position": by_position,
        "double_space_share": spaces["double_space_share"],
        "n_double_space": spaces["n_double_space"],
        "delivered_exactly": participant_bootstrap(_per_participant(messages, "delivered_exactly")),
        "selections_per_message": participant_bootstrap(_per_participant(messages, "selections")),
        "n_messages_typed": int(len(messages)),
    }


def _rule_contrast(ruled: pd.DataFrame, primary: pd.DataFrame) -> dict:
    """Paired participant contrasts, rule minus primary."""
    a, b = _rule_participant_values(ruled), _rule_participant_values(primary)
    out = {}
    for name in a:
        paired = a[name].to_frame("rule").join(b[name].rename("primary"), how="inner")
        out[name] = participant_bootstrap(paired["rule"] - paired["primary"])
    return out


def rule_sensitivity(fixed_cells: Dict[tuple, Tuple[dict, pd.DataFrame, List[int]]], inputs: RuleSensitivityInputs) -> dict:
    """``sensitivity_no_space_after_space`` from the conversational fixed-decision cells
    ``{(prior, decoder, policy): (settings, rows over the passes used, passes used)}``."""
    block: Dict[str, object] = {"target_set": RULE_TARGET_SET, "policies": list(RULE_POLICIES)}
    caches: Dict[str, Dict[str, np.ndarray]] = {}
    stored_contexts: Dict[str, frozenset] = {}
    scorers: Dict[str, Optional[Callable]] = {}
    records_by_path: Dict[Path, pd.DataFrame] = {}
    memos: Dict[Path, dict] = {}
    for (prior, decoder, policy), (settings, rows, passes) in sorted(fixed_cells.items()):
        if policy not in RULE_POLICIES:
            continue
        if prior not in inputs.prior_caches:
            raise SystemExit(f"no prior cache given for {prior!r}")
        log(f"no space after a space: {prior} / {decoder} / {policy}")
        if prior not in caches:
            caches[prior] = _merged_cache(inputs.prior_caches[prior], settings["prior_meta"])
            stored_contexts[prior] = frozenset(caches[prior])
            factory = inputs.scorers.get(prior)
            if factory is not None:
                built: Dict[str, tuple] = {}

                def factory_once(factory=factory, built=built):
                    """Build a prior's CPU scorer once, however many cells need it."""
                    if "scorer" not in built:
                        built["scorer"] = factory()
                    return built["scorer"]

                scorers[prior] = factory_once
            else:
                scorers[prior] = None
        cache = caches[prior]
        records_path = _resolve_records(settings)
        if records_path not in records_by_path:
            records_by_path[records_path] = _read_records(records_path)
            memos[records_path] = {}
        records = records_by_path[records_path]
        assigned = assign(RULE_TARGET_SET, inputs.targets[RULE_TARGET_SET], settings["participants"], settings["characters_per_participant"])
        if _assignment_digest(assigned) != settings["assignment_sha256"]:
            raise SystemExit(f"{prior} / {decoder} / {policy}: the targets do not rebuild the stored assignment")

        # ---- open loop: every stored emission re-fused on its own context
        refused_plain = refuse_rows(
            rows, records, neural_temperature=settings["neural_temperature"],
            prior_temperature=settings["prior_temperature"], cache=cache, memo=memos[records_path],
        )
        reproduced, largest = _reproduction(rows, refused_plain)
        if not reproduced:
            raise SystemExit(f"{prior} / {decoder} / {policy}: the re-fusion does not reproduce the stored rows ({largest})")
        refused_rule = refuse_rows(
            rows, records, neural_temperature=settings["neural_temperature"],
            prior_temperature=settings["prior_temperature"], cache=cache, transform=no_space_after_space,
            memo=memos[records_path],
        )
        opened, counts = open_loop_rows(rows, refused_rule, policy)
        open_loop = {
            "reproduces_stored_values": True,
            "max_abs_difference": largest,
            **counts,
            "summary": rule_summary(opened),
            "rule_minus_primary": _rule_contrast(opened, rows),
        }

        # ---- closed loop: the replay again, same seeds and recordings, the rule in the loop
        prior_fn = CachedPrior(cache, scorers[prior], settings["prior_meta"], stored_contexts[prior])
        closed: Dict[str, object]
        compared = 0
        for pass_index in passes:
            stored = rows[rows["pass_index"] == pass_index].reset_index(drop=True)
            replayed = _closed_loop_pass(settings, pass_index, records, assigned, prior_fn, None)
            try:
                pd.testing.assert_frame_equal(replayed[list(stored.columns)], stored, check_exact=True)
            except AssertionError as error:
                raise SystemExit(f"{prior} / {decoder} / {policy} pass {pass_index}: the replay does not reproduce the stored rows: {error}")
            compared += len(stored)
        prior_fn.beyond.clear()  # the reproduction asks for stored contexts only
        try:
            ruled = pd.concat(
                [_closed_loop_pass(settings, k, records, assigned, prior_fn, no_space_after_space) for k in passes],
                ignore_index=True,
            )
        except _MissingContext as missing:
            closed = {
                "available": False,
                "reason": (
                    "the prior cache lacks contexts the closed loop reaches (first: "
                    f"{str(missing.args[0])[-40:]!r}) and this prior has no CPU scorer"
                ),
                "reproduces_stored_rows": True,
                "n_rows_compared": compared,
            }
        else:
            closed = {
                "available": True,
                "reproduces_stored_rows": True,
                "n_rows_compared": compared,
                "n_contexts_beyond_stored_cache": int(len(prior_fn.beyond)),
                "summary": rule_summary(ruled),
                "rule_minus_primary": _rule_contrast(ruled, rows),
            }
        block.setdefault(prior, {}).setdefault(decoder, {})[policy] = {
            "passes_used": list(passes),
            "reported": "closed_loop" if closed["available"] else "open_loop_stored_rows",
            "primary": rule_summary(rows),
            "closed_loop": closed,
            "open_loop_stored_rows": open_loop,
        }
    return block


def _closed_loop_pass(settings: dict, pass_index: int, records: pd.DataFrame, assigned, prior_fn, transform) -> pd.DataFrame:
    rows = _replay_cell(
        assigned=assigned,
        records=records,
        target_set=settings["target_set"],
        policy=settings["policy"],
        pass_index=pass_index,
        cache=prior_fn,
        neural_temperature=settings["neural_temperature"],
        prior_temperature=settings["prior_temperature"],
        max_attempts=settings["max_attempts"],
        prior_transform=transform,
    )
    rows.insert(0, "policy", settings["policy"])
    rows.insert(0, "decoder", settings["decoder"])
    rows.insert(0, "prior", settings["prior"])
    rows.insert(0, "target_set", settings["target_set"])
    return rows


def _restricted(settings: dict, rows: pd.DataFrame, minimum: int) -> Tuple[pd.DataFrame, List[str]]:
    """Rows of the participants whose bank holds at least ``minimum`` recorded selections, and the
    participants left out."""
    counts = settings.get("n_recorded_selections")
    if counts is None:
        raise SystemExit("a rows file has no n_recorded_selections; rerun its cell to build the sensitivity analysis")
    excluded = sorted(participant for participant, count in counts.items() if int(count) < minimum)
    return rows[~rows["participant"].isin(excluded)], excluded


def _cell_groups(files: Sequence[Path]) -> Dict[tuple, dict]:
    """Group pass files by cell; every pass of a cell must share the cell's settings."""
    groups: Dict[tuple, dict] = {}
    for path in files:
        settings = read_settings(path)
        if "pass_index" not in settings:
            raise SystemExit(f"{path.name} has no pass_index; rerun its cell")
        key = tuple(settings[name] for name in ("target_set", "prior", "decoder", "decision", "policy"))
        group = groups.setdefault(key, {"settings": _comparable(settings), "paths": {}, "seconds": {}, "code_sha": set()})
        if _comparable(settings) != group["settings"]:
            raise SystemExit(f"{path.name}: its settings differ from another pass of the same cell")
        pass_index = int(settings["pass_index"])
        group["paths"][pass_index] = path
        group["seconds"][pass_index] = settings.get("seconds")
        group["code_sha"].add(settings.get("code_sha"))
    return groups


def _kind_key(key: tuple) -> tuple:
    target_set, prior, decoder, decision, policy = key
    return ("fixed" if decision == "fixed" else "secondary", prior, decoder)


def _common_passes(groups: Dict[tuple, dict], max_passes: Optional[Dict[str, int]]) -> Dict[tuple, List[int]]:
    """Per (kind, prior, decoder), the passes finished for every cell, cut to ``max_passes``."""
    pass_sets: Dict[tuple, List[set]] = {}
    for key, group in groups.items():
        pass_sets.setdefault(_kind_key(key), []).append(set(group["paths"]))
    common = {kind: sorted(set.intersection(*sets)) for kind, sets in pass_sets.items()}
    limits = dict(max_passes or {})
    for kind in common:
        limit = limits.get(kind[1], limits.get("*"))
        if limit is not None:
            common[kind] = common[kind][: int(limit)]
    for kind, passes in common.items():
        if not passes:
            raise SystemExit(f"no pass is finished for every cell of {kind}")
    return common


# ---------------------------------------------------------------- word-boundary-aware reference prior

WORD_BOUNDARY_DEFINITIONS = {
    "word_boundary_aware": (
        "sensitivity analysis: the closed-loop replay of the reference prior run again with the same decoder, target "
        "sets, policies, passes, seeds and stopping secondary, its language model read at word boundaries: a context "
        "ending in a space is scored without that one space (earlier spaces stay in the scored context, encoded as the "
        "primary scorer encodes them) and only tokens that begin with a space are projected, onto the character after "
        "the space, folded onto the grid as the primary projection folds a token's first character; tokens that would "
        "continue the previous word are left out; the bare space token, which has no character after its space, is "
        "read one token ahead (its probability spread by the first character of the next token, so digits after a "
        "space keep their mass); the kept mass is renormalised over the 36 symbols. A context that does not end in a "
        "space is scored exactly as in the primary (reused from the primary's prior cache, or scored by the same code). "
        "The 5-gram is not affected"
    ),
    "results, secondary, sample, cells, passes_used": "as in the primary blocks of this digest, from the rows of this replay",
    "contrast_with_primary": (
        "paired participant contrasts, this replay minus the primary, of each participant's value over the passes used "
        "(the same participants, messages, seeds and passes); fixed cells: the outcomes named, positions as in "
        "character_by_position (word_start_accuracy and so on), capture_after_uncorrected_minus_after_correct as in "
        "error_propagation (overall and within word starts and within words); secondary: each rule's outcomes, and "
        "each of its contrasts (rule minus P1, twin minus rule) as a difference of differences"
    ),
    "contexts": (
        "distinct contexts of this replay's rows (all cells, passes used): ending in a space (scored with the "
        "word-boundary projection), ending in two or more spaces, not ending in a space; those found in the primary "
        "prior caches must hold exactly the primary's prior in this replay's cache (checked over every such context)"
    ),
    "neural_only_from_primary": (
        "secondary cells of neural-only stopping (P0) taken from the primary: P0 reads no prior (it commits on the "
        "neural top probability and emits the neural argmax), so the word-boundary projection cannot change it and it "
        "was not replayed again; it stands beside this replay's rules (P0 minus P1, P2v and P3v minus P0) with the "
        "primary's passes and seeds, and contrast_with_primary has no row for P0 itself"
    ),
    "unchanged_scoring_check": (
        "before the replay, a seeded sample of stored contexts not ending in a space was scored afresh by the "
        "word-boundary-aware scorer and compared with the stored priors (the primary's prior caches and the earlier "
        "scoring of the archive's contexts on the same machine and precision); tolerance 0 means bitwise identical"
    ),
}


def _propagation_difference(rows: pd.DataFrame) -> pd.Series:
    """Per participant, prior capture after an uncorrected error minus after a correct character
    (first attempts, as in ``error_propagation``)."""
    first = rows[(rows["attempt"] == 1) & (rows["preceding_status"] != "first")]
    after_error = _per_participant(first[first["preceding_status"] == "uncorrected_error"], "prior_capture")
    after_correct = _per_participant(first[first["preceding_status"] == "correct"], "prior_capture")
    paired = after_error.to_frame("after_error").join(after_correct.rename("after_correct"), how="inner")
    return paired["after_error"] - paired["after_correct"]


def _fixed_participant_values(rows: pd.DataFrame) -> Dict[str, pd.Series]:
    """Each participant's value of the outcomes a fixed cell's contrast with the primary reports."""
    messages = message_table(rows)
    classes = position_class(rows)
    values = {
        "accuracy": _per_participant(rows, "correct"),
        "neural_accuracy": _per_participant(rows, "neural_correct"),
        "accuracy_change_from_prior": _accuracy_change(rows),
        "phantom_agreement": _per_participant(rows, "phantom_agreement"),
        "prior_capture": _per_participant(rows, "prior_capture"),
        "prior_share": _per_participant(rows, "prior_share"),
        "characters_blocked_at_cap": _per_participant(rows[rows["final"]], "correction_capped"),
        "double_space_share": _double_space(rows).astype(float).groupby(rows["participant"]).mean(),
        "delivered_exactly": _per_participant(messages, "delivered_exactly"),
        "any_prior_decided": _per_participant(messages, "any_prior_decided"),
        "any_prior_capture": _per_participant(messages, "any_prior_capture"),
        "selections_per_message": _per_participant(messages, "selections"),
        "selections_per_character": _per_participant(messages, "selections_per_character"),
        "capture_after_uncorrected_minus_after_correct": _propagation_difference(rows),
    }
    for name in (*POSITIONS, "not_word_start"):
        subset = rows[classes != "word_start"] if name == "not_word_start" else rows[classes == name]
        values[f"{name}_accuracy"] = _per_participant(subset, "correct")
        values[f"{name}_accuracy_change_from_prior"] = _accuracy_change(subset)
        values[f"{name}_prior_capture"] = _per_participant(subset, "prior_capture")
    for name in ("word_start", "within_word"):
        values[f"{name}_capture_after_uncorrected_minus_after_correct"] = _propagation_difference(rows[classes == name])
    return values


def _paired_differences(rule: Dict[str, pd.Series], primary: Dict[str, pd.Series]) -> dict:
    out = {}
    for name, series in rule.items():
        paired = series.to_frame("rule").join(primary[name].rename("primary"), how="inner")
        out[name] = participant_bootstrap(paired["rule"] - paired["primary"])
    return out


def _stopping_contrast_with_primary(
    rule_cells: Dict[str, pd.DataFrame], primary_cells: Dict[str, pd.DataFrame], shared: Sequence[str] = ()
) -> dict:
    """Each rule's outcomes, and each of its contrasts against P1, against its rule (twins) and
    against neural-only stopping (P0), as this replay minus the primary, paired by participant.
    ``shared`` names rules whose primary cells stand in for this replay's (P0, which reads no
    prior): their own outcomes are not contrasted, only the contrasts that use them."""
    if set(rule_cells) != set(primary_cells):
        raise SystemExit(f"the secondary rules differ from the primary's: {sorted(rule_cells)} vs {sorted(primary_cells)}")
    rule_values = {rule: _stopping_participant_values(rows) for rule, rows in rule_cells.items()}
    primary_values = {rule: _stopping_participant_values(rows) for rule, rows in primary_cells.items()}
    label = lambda column: "accuracy" if column == "correct" else column  # noqa: E731
    out: Dict[str, dict] = {"rules": {}, "contrasts": {}}
    for rule in sorted(rule_values):
        if rule in shared:
            continue
        out["rules"][rule] = {
            label(column): participant_bootstrap(
                (lambda paired: paired["rule"] - paired["primary"])(
                    rule_values[rule][column].to_frame("rule").join(primary_values[rule][column].rename("primary"), how="inner")
                )
            )
            for column in STOPPING_CONTRASTS
        }
    pairs = [(rule, "P1") for rule in sorted(rule_values) if rule != "P1"] if "P1" in rule_values else []
    pairs += [(rule, rule[:-1]) for rule in sorted(rule_values) if rule.endswith("v") and rule[:-1] in rule_values]
    if NEURAL_ONLY_RULE in rule_values:
        pairs += [(rule, NEURAL_ONLY_RULE) for rule in NEURAL_ONLY_CONTRAST_RULES if rule in rule_values]
    for rule, base in pairs:
        contrast = {}
        for column in STOPPING_CONTRASTS:
            frame = pd.concat(
                {
                    "rule": rule_values[rule][column],
                    "base": rule_values[base][column],
                    "primary_rule": primary_values[rule][column],
                    "primary_base": primary_values[base][column],
                },
                axis=1,
                join="inner",
            )
            contrast[label(column)] = participant_bootstrap(
                (frame["rule"] - frame["base"]) - (frame["primary_rule"] - frame["primary_base"])
            )
        out["contrasts"][f"{rule}_minus_{base}"] = contrast
    return out


# settings a cell of this replay must share with the primary cell it is compared with
_SHARED_SETTINGS = (
    "target_set", "prior", "decoder", "decision", "policy", "characters_per_participant", "assignment",
    "participants", "n_recorded_selections", "neural_temperature", "prior_temperature", "max_attempts",
    "static_cells", "stopping_rule",
)


def word_boundary_block(
    word_boundary_dir: Path,
    primary: Dict[tuple, Tuple[dict, pd.DataFrame, List[int]]],
    max_passes: Optional[Dict[str, int]] = None,
    prior_caches: Optional[Dict[str, List[Path]]] = None,
) -> dict:
    """The ``word_boundary_aware`` block: this replay's cells summarised as the primary's are, and
    contrasted with the primary cells ``{(target set, prior, decoder, decision, policy): (settings,
    rows over the passes used, passes used)}``; refused unless every cell matches a primary cell of
    the same settings and passes."""
    word_boundary_dir = Path(word_boundary_dir)
    files = sorted(path for path in word_boundary_dir.glob("rows__*.parquet") if not path.name.startswith("._"))
    if not files:
        raise SystemExit(f"no rows files in {word_boundary_dir}")
    groups = _cell_groups(files)
    priors = sorted({key[1] for key in groups})
    if len(priors) != 1:
        raise SystemExit(f"the word-boundary replay must hold one prior, found {priors}")
    prior = priors[0]
    common = _common_passes(groups, max_passes)

    cells: List[Tuple[dict, pd.DataFrame]] = []
    cell_settings: Dict[str, dict] = {}
    passes_used: Dict[str, dict] = {}
    shas: set = set()
    fixed_contrasts: Dict[str, dict] = {}
    secondary_rule: Dict[tuple, Dict[str, pd.DataFrame]] = {}
    secondary_primary: Dict[tuple, Dict[str, pd.DataFrame]] = {}
    meta: Optional[dict] = None
    primary_meta: Optional[dict] = None
    contexts: set = set()
    for key, group in sorted(groups.items()):
        settings = dict(group["settings"])
        if not (settings.get("prior_meta") or {}).get(WORD_BOUNDARY_KEY):
            raise SystemExit(f"{cell_stem(*key)}: not a word-boundary-aware replay")
        if key not in primary:
            raise SystemExit(f"{cell_stem(*key)}: no primary cell to compare with")
        primary_settings, primary_rows, primary_use = primary[key]
        if settings["assignment_sha256"] != primary_settings["assignment_sha256"]:
            raise SystemExit(f"{cell_stem(*key)}: the word-boundary replay types other messages than the primary")
        differing = [name for name in _SHARED_SETTINGS if settings.get(name) != primary_settings.get(name)]
        if settings["decoder_records"]["sha256"] != primary_settings["decoder_records"]["sha256"]:
            differing.append("decoder_records")
        plain_meta = {k: v for k, v in settings["prior_meta"].items() if k != WORD_BOUNDARY_KEY}
        if plain_meta != primary_settings["prior_meta"]:
            differing.append("prior_meta")
        if differing:
            raise SystemExit(f"{cell_stem(*key)}: other settings than the primary cell ({', '.join(differing)})")
        use = common[_kind_key(key)]
        if use != primary_use:
            raise SystemExit(f"{cell_stem(*key)}: passes {use} against the primary's {primary_use}")
        meta, primary_meta = settings["prior_meta"], primary_settings["prior_meta"]
        rows = pd.concat([pd.read_parquet(group["paths"][index]) for index in use], ignore_index=True)
        contexts.update(rows["context"].astype(str))
        shas |= group["code_sha"]
        cell_settings[cell_stem(*key)] = dict(
            settings,
            passes_used=use,
            passes_written=sorted(group["paths"]),
            seconds_by_pass={str(index): group["seconds"][index] for index in sorted(group["paths"])},
            code_sha=sorted(group["code_sha"], key=str),
        )
        kind, _, decoder = _kind_key(key)
        passes_used.setdefault(kind, {}).setdefault(prior, {})[decoder] = use
        cells.append((settings, rows))
        target_set, _, decoder, decision, policy = key
        if decision == "fixed":
            fixed_contrasts.setdefault(target_set, {}).setdefault(prior, {}).setdefault(decoder, {})[policy] = (
                _paired_differences(_fixed_participant_values(rows), _fixed_participant_values(primary_rows))
            )
        else:
            secondary_rule.setdefault((decoder, policy), {})[decision] = rows
            secondary_primary.setdefault((decoder, policy), {})[decision] = primary_rows
    # neural-only stopping (P0) reads no prior, so the word-boundary projection cannot change it: when
    # this replay has no P0 cell, the primary's P0 cell of the same prior, decoder and policy stands in
    from_primary: List[str] = []
    for (decoder, policy), by_rule in sorted(secondary_rule.items()):
        key = (SECONDARY_TARGET_SET, prior, decoder, NEURAL_ONLY_RULE, policy)
        if NEURAL_ONLY_RULE in by_rule or key not in primary:
            continue
        primary_settings, primary_rows, primary_use = primary[key]
        wanted = passes_used.get("secondary", {}).get(prior, {}).get(decoder)
        if primary_use != wanted:
            raise SystemExit(f"{cell_stem(*key)}: passes {primary_use} against this replay's {wanted}")
        by_rule[NEURAL_ONLY_RULE] = primary_rows
        secondary_primary[(decoder, policy)][NEURAL_ONLY_RULE] = primary_rows
        cells.append((primary_settings, primary_rows))
        cell_settings[cell_stem(*key)] = dict(primary_settings, passes_used=primary_use, taken_from_primary=True)
        from_primary.append(cell_stem(*key))
    results, secondary, sample = _summaries(cells)
    secondary_contrasts: Dict[str, dict] = {}
    for (decoder, policy), by_rule in sorted(secondary_rule.items()):
        secondary_contrasts.setdefault(prior, {}).setdefault(decoder, {})[policy] = _stopping_contrast_with_primary(
            by_rule, secondary_primary[(decoder, policy)], shared=(NEURAL_ONLY_RULE,) if from_primary else ()
        )

    ending = {context for context in contexts if context.endswith(" ")}
    context_block: Dict[str, object] = {
        "n_distinct": len(contexts),
        "n_distinct_ending_in_space": len(ending),
        "n_distinct_ending_in_two_or_more_spaces": sum(context.endswith("  ") for context in ending),
        "n_distinct_not_ending_in_space": len(contexts) - len(ending),
        "not_ending_in_space_equal_to_primary_cache": None,
    }
    cache_path = word_boundary_dir / f"prior_cache__{tag(prior)}.parquet"
    if prior_caches and prior in prior_caches and cache_path.exists():
        primary_cache = _merged_cache(prior_caches[prior], primary_meta)
        rule_cache = load_prior_cache(cache_path, meta)
        shared = [c for c in rule_cache if not c.endswith(" ") and c in primary_cache]
        unequal = [c for c in shared if not np.array_equal(rule_cache[c], primary_cache[c])]
        if unequal:
            raise SystemExit(f"the word-boundary cache disagrees with the primary on {len(unequal)} contexts not ending in a space")
        reached = contexts - ending
        context_block.update(
            n_not_ending_in_space_in_primary_caches=sum(c in primary_cache for c in reached),
            n_not_ending_in_space_scored_by_this_replay=sum(c not in primary_cache for c in reached),
            n_cache_contexts_compared_with_primary=len(shared),
            not_ending_in_space_equal_to_primary_cache=True,
        )
    check_path = word_boundary_dir / "unchanged_scoring_check.json"
    check = json.loads(check_path.read_text(encoding="utf-8")) if check_path.exists() else None
    if isinstance(check, dict):
        check = dict(check, references={
            name: {k: v for k, v in entry.items() if k != "contexts"} for name, entry in (check.get("references") or {}).items()
        })
    return {
        "prior": prior,
        "prior_meta": meta,
        "definitions": WORD_BOUNDARY_DEFINITIONS,
        "run_code_sha": sorted(shas, key=str),
        "passes_used": passes_used,
        "cells": cell_settings,
        "sample": sample,
        "results": results,
        "secondary": secondary,
        "contrast_with_primary": {"results": fixed_contrasts, "secondary": secondary_contrasts},
        "contexts": context_block,
        "unchanged_scoring_check": check,
        "neural_only_from_primary": from_primary,
    }


def write_digest(
    out_dir: Path,
    digest_path: Path,
    min_recorded_selections: int = MIN_RECORDED_SELECTIONS,
    max_passes: Optional[Dict[str, int]] = None,
    rule_inputs: Optional[RuleSensitivityInputs] = None,
    word_boundary_dir: Optional[Path] = None,
) -> dict:
    """Summaries of every cell in ``out_dir``, over the passes finished for every cell of the same
    prior, decoder and kind (fixed decision or secondary), plus the sensitivity analysis.

    ``max_passes`` (``{prior: n}``, ``"*"`` for every prior) keeps only the first n of those passes,
    so a prior's pass count is fixed even when a further pass finished. ``rule_inputs`` adds the
    no-space-after-space sensitivity (``rule_sensitivity``). ``word_boundary_dir`` (rows of the
    reference prior replayed with the word-boundary-aware projection) adds the ``word_boundary_aware``
    block (``word_boundary_block``); every other value is the same with or without it."""
    out_dir = Path(out_dir)
    files = sorted(path for path in out_dir.glob("rows__*.parquet") if not path.name.startswith("._"))
    if not files:
        raise SystemExit(f"no rows files in {out_dir}")
    groups = _cell_groups(files)
    kind_key = _kind_key
    common = _common_passes(groups, max_passes)

    cells: List[Tuple[dict, pd.DataFrame]] = []
    restricted: List[Tuple[dict, pd.DataFrame]] = []
    excluded: Dict[str, Dict[str, List[str]]] = {}
    cell_settings: Dict[str, dict] = {}
    passes_used: Dict[str, dict] = {}
    inputs: Dict[str, dict] = {}
    shas: set = set()
    scope: Dict[str, Dict[str, set]] = {}
    rule_cells: Dict[tuple, Tuple[dict, pd.DataFrame, List[int]]] = {}
    primary_cells: Dict[tuple, Tuple[dict, pd.DataFrame, List[int]]] = {}
    for key, group in sorted(groups.items()):
        use = common[kind_key(key)]
        settings = dict(group["settings"])
        rows = pd.concat([pd.read_parquet(group["paths"][index]) for index in use], ignore_index=True)
        inputs.update(settings.get("inputs") or {})
        shas |= group["code_sha"]
        cell_settings[cell_stem(*key)] = dict(
            settings,
            passes_used=use,
            passes_written=sorted(group["paths"]),
            seconds_by_pass={str(index): group["seconds"][index] for index in sorted(group["paths"])},
            code_sha=sorted(group["code_sha"], key=str),
        )
        kind, prior, decoder = kind_key(key)
        passes_used.setdefault(kind, {}).setdefault(prior, {})[decoder] = use
        scope.setdefault(decoder, {}).setdefault(kind, set()).update(settings.get("participants") or [])
        cells.append((settings, rows))
        primary_cells[key] = (settings, rows, use)
        if key[0] == RULE_TARGET_SET and key[3] == "fixed":
            rule_cells[(key[1], key[2], key[4])] = (settings, rows, use)
        kept, left_out = _restricted(settings, rows, min_recorded_selections)
        restricted.append((settings, kept))
        known = excluded.setdefault(kind, {}).setdefault(decoder, [])
        excluded[kind][decoder] = sorted(set(known) | set(left_out))
    results, secondary, sample = _summaries(cells)
    sensitivity_results, sensitivity_secondary, sensitivity_sample = _summaries(restricted)
    digest = {
        **code_provenance(),
        "environment": environment(),
        "run_code_sha": sorted(shas, key=str),
        "created": now_eastern(),
        "bootstrap": {"n_replicates": N_BOOTSTRAP, "seed": SEED, "cluster": "participant"},
        "definitions": DEFINITIONS,
        "inputs": inputs,
        "passes_used": passes_used,
        "secondary_scope": {
            "note": (
                "the secondary analysis replays static-collection recordings only "
                f"({', '.join(study + ' ' + condition for study, condition in STATIC_CELLS)}), because recordings "
                "made under online dynamic stopping end at the online stop; participants without such recordings "
                "(the 8 Study N participants of the archive) are not in it"
            ),
            **{
                decoder: {
                    "n_participants": len(kinds.get("secondary", set())),
                    "excluded_participants": sorted(kinds.get("fixed", set()) - kinds.get("secondary", set())),
                }
                for decoder, kinds in sorted(scope.items())
                if "secondary" in kinds
            },
        },
        "cells": cell_settings,
        "sample": sample,
        "results": results,
        "secondary": secondary,
        "sensitivity_min_selections": {
            "min_recorded_selections": int(min_recorded_selections),
            "excluded_participants": excluded,
            "sample": sensitivity_sample,
            "results": sensitivity_results,
            "secondary": sensitivity_secondary,
        },
    }
    if rule_inputs is not None:
        digest["sensitivity_no_space_after_space"] = rule_sensitivity(rule_cells, rule_inputs)
    if word_boundary_dir is not None:
        log(f"word-boundary-aware replay from {word_boundary_dir}")
        digest["word_boundary_aware"] = word_boundary_block(
            word_boundary_dir, primary_cells, max_passes, rule_inputs.prior_caches if rule_inputs else None
        )
    digest = _jsonable(digest)
    digest_path = Path(digest_path)
    digest_path.parent.mkdir(parents=True, exist_ok=True)
    digest_path.write_text(json.dumps(digest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return digest


# ---------------------------------------------------------------- command line


def _decoder_argument(value: str) -> Tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("use NAME=PATH")
    name, path = value.split("=", 1)
    return name, Path(path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    run_parser = commands.add_parser("run", help="replay the cells of one prior")
    run_parser.add_argument("--decoder", action="append", type=_decoder_argument, required=True, help="NAME=PATH of flash records")
    run_parser.add_argument("--prior", choices=("ngram5_kn", "reference"), required=True)
    run_parser.add_argument("--model", default="Qwen/Qwen2.5-32B")
    run_parser.add_argument("--revision", default="main")
    run_parser.add_argument("--device", default="mps")
    run_parser.add_argument("--dtype", default="float16")
    run_parser.add_argument("--temperatures", type=Path, help="JSON: {neural: {decoder: T}, prior: {prior: T}}")
    run_parser.add_argument("--t-neural", type=float, help="one neural temperature for every decoder")
    run_parser.add_argument("--t-prior", type=float, help="the prior temperature")
    run_parser.add_argument("--target-sets", default=",".join(TARGET_SETS))
    run_parser.add_argument("--policies", default=",".join(POLICIES))
    run_parser.add_argument(
        "--passes", type=int, required=True, help="1 with the reference prior, up to 5 with ngram5_kn"
    )
    run_parser.add_argument("--characters-per-participant", type=int, default=CHARACTERS_PER_PARTICIPANT)
    run_parser.add_argument("--stopping", type=Path, help="JSON of rule parameters (secondary analysis)")
    run_parser.add_argument(
        "--stopping-digest",
        type=Path,
        help="dynamic-stopping digest whose nested per-participant choices set the secondary's rule parameters",
    )
    run_parser.add_argument("--stopping-rules", default=",".join(SECONDARY_RULES), help="rules read from --stopping-digest")
    run_parser.add_argument(
        "--secondary-only", action="store_true", help="run only the secondary analysis (no fixed-decision cells)"
    )
    run_parser.add_argument(
        "--stopping-policies",
        default=",".join(STOPPING_POLICIES),
        help="policies of the secondary analysis (default: immediate)",
    )
    run_parser.add_argument("--corpora", type=Path, default=PROJECT / "data" / "replay_corpora")
    run_parser.add_argument("--digit-source", type=Path, default=PROJECT / "output" / "intermediate" / "selections.parquet")
    run_parser.add_argument("--participants", type=int, help="only the first N participants (smoke runs)")
    run_parser.add_argument("--max-targets", type=int, help="only the first N targets of each set (smoke runs)")
    run_parser.add_argument("--max-attempts", type=int, default=MAX_ATTEMPTS)
    run_parser.add_argument(
        "--budget-hours",
        type=float,
        help="start a new pass only while the finished passes plus one more stay within this many hours",
    )
    run_parser.add_argument(
        "--word-boundary-aware",
        action="store_true",
        help="reference prior only: score a context ending in a space at the word boundary (priors.word_boundary_prior)",
    )
    run_parser.add_argument(
        "--seed-prior-cache",
        action="append",
        type=Path,
        default=[],
        help="prior cache of another run of this prior to reuse (repeatable; under --word-boundary-aware only its "
        "contexts that do not end in a space)",
    )
    run_parser.add_argument(
        "--check-against",
        action="append",
        type=Path,
        default=[],
        help="stored priors (a prior cache or scored contexts) that a seeded sample of contexts not ending in a space, "
        "scored afresh before the run, must reproduce (repeatable; written to unchanged_scoring_check.json)",
    )
    run_parser.add_argument(
        "--neural-only",
        action="store_true",
        help="replay rule P0 (neural-only stopping) under the prior's label without loading or scoring the prior "
        "(needs --secondary-only, --stopping-digest, --stopping-rules P0 and --neural-only-check-cache)",
    )
    run_parser.add_argument(
        "--neural-only-check-cache",
        action="append",
        type=Path,
        default=[],
        help="prior cache of the label (repeatable; merged): every neural-only pass is replayed again on it and must "
        "give the same rows",
    )
    run_parser.add_argument(
        "--reproduce-stored",
        action="append",
        type=Path,
        default=[],
        help="stored secondary rows file of the label (repeatable), replayed on the check caches before the "
        "neural-only passes; the run stops unless it is reproduced exactly",
    )
    run_parser.add_argument(
        "--temperature-mode",
        choices=TEMPERATURE_MODES,
        default="pooled",
        help="out_of_fold: each participant's own out-of-fold prior temperature (computed from --selections and --priors)",
    )
    run_parser.add_argument(
        "--selections",
        action="append",
        type=_decoder_argument,
        default=[],
        help="NAME=PATH of a decoder's full-length selections for out-of-fold temperatures (repeatable; default "
        "output/intermediate/selections_swlda8.parquet for swlda8 and selections.parquet for logistic)",
    )
    run_parser.add_argument("--priors", type=Path, default=PROJECT / "output" / "intermediate" / "priors.parquet")
    run_parser.add_argument("--draw-keying", choices=DRAW_KEYINGS, default="stream")
    run_parser.add_argument("--cap-context", choices=CAP_CONTEXTS, default="emitted")
    run_parser.add_argument("--backspace-success", choices=BACKSPACE_SUCCESS, default="always")
    run_parser.add_argument("--check-sample", type=int, default=200, help="contexts per --check-against file")
    run_parser.add_argument("--check-tolerance", type=float, default=0.0, help="largest allowed absolute difference")
    run_parser.add_argument("--out-dir", type=Path, required=True)

    digest_parser = commands.add_parser("digest", help="summarize every rows file in --out-dir")
    digest_parser.add_argument("--out-dir", type=Path, required=True)
    digest_parser.add_argument("--digest", type=Path, required=True)
    digest_parser.add_argument(
        "--max-passes",
        action="append",
        default=[],
        help="PRIOR=N (or N for every prior): use only the first N passes of that prior; repeatable",
    )
    digest_parser.add_argument(
        "--min-recorded-selections",
        type=int,
        default=MIN_RECORDED_SELECTIONS,
        help="sensitivity analysis: leave out participants with fewer recorded selections (default 20)",
    )
    digest_parser.add_argument(
        "--prior-cache",
        action="append",
        default=[],
        help="PRIOR=PATH of a prior cache (repeatable; merged per prior): adds the no-space-after-space sensitivity",
    )
    digest_parser.add_argument(
        "--corpora", type=Path, default=PROJECT / "data" / "replay_corpora", help="target corpora (rebuilds the assignment)"
    )
    digest_parser.add_argument(
        "--word-boundary-dir",
        type=Path,
        help="rows of the reference prior replayed with --word-boundary-aware: adds the word_boundary_aware block",
    )
    return parser


def _max_passes(values: Sequence[str]) -> Dict[str, int]:
    """``["Qwen/Qwen2.5-32B=2", "5"]`` -> ``{"Qwen/Qwen2.5-32B": 2, "*": 5}``."""
    limits: Dict[str, int] = {}
    for value in values:
        prior, _, count = value.rpartition("=")
        limits[prior or "*"] = int(count)
    return limits


def _prior_caches(values: Sequence[str]) -> Dict[str, List[Path]]:
    """``["ngram5_kn=a.parquet", "ngram5_kn=b.parquet"]`` -> ``{"ngram5_kn": [a, b]}``."""
    caches: Dict[str, List[Path]] = {}
    for value in values:
        prior, separator, path = value.partition("=")
        if not separator or not prior or not path:
            raise SystemExit(f"--prior-cache takes PRIOR=PATH, got {value!r}")
        caches.setdefault(prior, []).append(Path(path))
    return caches


def _split(value: Optional[str]) -> Tuple[str, ...]:
    return tuple(part.strip() for part in value.split(",") if part.strip()) if value else ()


def main(argv: Optional[Sequence[str]] = None) -> None:
    arguments = build_parser().parse_args(argv)
    if arguments.command == "digest":
        rule_inputs = None
        if arguments.prior_cache:
            targets, _ = load_targets(arguments.corpora, None, [RULE_TARGET_SET])
            rule_inputs = RuleSensitivityInputs(
                prior_caches=_prior_caches(arguments.prior_cache), targets=targets, scorers={"ngram5_kn": ngram_prior_batch_fn}
            )
        write_digest(
            arguments.out_dir,
            arguments.digest,
            arguments.min_recorded_selections,
            _max_passes(arguments.max_passes),
            rule_inputs=rule_inputs,
            word_boundary_dir=arguments.word_boundary_dir,
        )
        log(f"wrote {arguments.digest}")
        return

    decoders = dict(arguments.decoder)
    if arguments.word_boundary_aware and arguments.prior != "reference":
        raise SystemExit("--word-boundary-aware applies to the reference prior only")
    if arguments.neural_only:
        if not arguments.secondary_only:
            raise SystemExit("--neural-only replays the secondary analysis only: add --secondary-only")
        if _split(arguments.stopping_rules) != (NEURAL_ONLY_RULE,):
            raise SystemExit(f"--neural-only replays rule {NEURAL_ONLY_RULE} only: give --stopping-rules {NEURAL_ONLY_RULE}")
        if arguments.word_boundary_aware or arguments.check_against or arguments.seed_prior_cache:
            raise SystemExit("--neural-only scores no context: no --word-boundary-aware, --check-against or --seed-prior-cache")
    elif arguments.neural_only_check_cache or arguments.reproduce_stored:
        raise SystemExit("--neural-only-check-cache and --reproduce-stored belong to a --neural-only run")
    if arguments.prior == "ngram5_kn":
        prior_fn_factory = ngram_prior_batch_fn
        prior_name = "ngram5_kn"
    else:
        prior_name = arguments.model

        def prior_fn_factory():
            return reference_prior_batch_fn(
                arguments.model, arguments.revision, arguments.device, arguments.dtype, arguments.word_boundary_aware
            )

    if arguments.neural_only:

        def prior_fn_factory():
            return neural_only_prior_batch_fn(prior_name)

    if arguments.temperatures:
        temperatures = json.loads(arguments.temperatures.read_text(encoding="utf-8"))
    elif arguments.t_neural is not None and arguments.t_prior is not None:
        temperatures = {"neural": {name: arguments.t_neural for name in decoders}, "prior": {prior_name: arguments.t_prior}}
    else:
        raise SystemExit("give --temperatures, or both --t-neural and --t-prior")

    if arguments.temperature_mode == "out_of_fold":
        selections = dict(arguments.selections)
        for name in decoders:
            if name not in selections and name in DECODER_SELECTIONS:
                selections[name] = PROJECT / "output" / "intermediate" / DECODER_SELECTIONS[name]
        missing = sorted(set(decoders) - set(selections))
        if missing:
            raise SystemExit(f"out-of-fold temperatures need --selections for {missing}")
        record = out_of_fold_temperature_record(prior_name, selections, arguments.priors, temperatures.get("neural", {}))
        temperatures = dict(
            temperatures,
            prior_out_of_fold={prior_name: record["prior"]},
            out_of_fold_source={prior_name: record["source"]},
        )
        log(
            f"out-of-fold prior temperatures of {prior_name}: {min(record['prior'].values()):.4f} to "
            f"{max(record['prior'].values()):.4f} over {len(record['prior'])} participants"
        )
    target_sets = () if arguments.secondary_only else _split(arguments.target_sets)
    stopping = json.loads(arguments.stopping.read_text(encoding="utf-8")) if arguments.stopping else None
    secondary = bool(stopping or arguments.stopping_digest)
    if arguments.secondary_only and not secondary:
        raise SystemExit("--secondary-only needs --stopping or --stopping-digest")
    wanted = set(target_sets) | ({SECONDARY_TARGET_SET} if secondary else set())
    targets, inputs = load_targets(arguments.corpora, arguments.digit_source, sorted(wanted))
    if arguments.max_targets:
        targets = {name: pool[: arguments.max_targets] for name, pool in targets.items()}

    log(f"loading prior {prior_name}")
    started = time.time()
    prior_batch_fn, prior_meta = prior_fn_factory()
    log(f"prior ready in {time.time() - started:.0f} s")
    if arguments.check_against:
        references = {path.name: read_reference_priors(path, prior_name) for path in arguments.check_against}
        if len(references) != len(arguments.check_against):
            raise SystemExit("--check-against files must have distinct names")
        started = time.time()
        report = check_unchanged_scoring(
            prior_batch_fn, references, n_per_reference=arguments.check_sample, tolerance=arguments.check_tolerance
        )
        report.update(prior_meta=prior_meta, checked=now_eastern(), seconds=round(time.time() - started, 1))
        arguments.out_dir.mkdir(parents=True, exist_ok=True)
        (arguments.out_dir / "unchanged_scoring_check.json").write_text(
            json.dumps(_jsonable(report), indent=1) + "\n", encoding="utf-8"
        )
        for name, entry in report["references"].items():
            log(
                f"unchanged scoring, {name}: {entry['n_identical']}/{entry['n_compared']} identical, "
                f"largest difference {entry['max_abs_difference']:.3g}"
            )
        if not report["passed"]:
            raise SystemExit("contexts not ending in a space are not scored as before; see unchanged_scoring_check.json")
    config = RunConfig(
        decoders=decoders,
        prior_name=prior_name,
        temperatures=temperatures,
        out_dir=arguments.out_dir,
        target_sets=target_sets,
        policies=_split(arguments.policies),
        passes=arguments.passes,
        characters_per_participant=arguments.characters_per_participant,
        stopping=stopping,
        stopping_digest=arguments.stopping_digest,
        stopping_rules=_split(arguments.stopping_rules),
        stopping_policies=_split(arguments.stopping_policies),
        participants=arguments.participants,
        max_attempts=arguments.max_attempts,
        prior_meta=prior_meta,
        inputs={**inputs, "max_targets": arguments.max_targets},
        budget_hours=arguments.budget_hours,
        seed_prior_caches=tuple(arguments.seed_prior_cache),
        neural_only=bool(arguments.neural_only),
        neural_only_check_caches=tuple(arguments.neural_only_check_cache),
        reproduce_stored=tuple(arguments.reproduce_stored),
        temperature_mode=arguments.temperature_mode,
        draw_keying=arguments.draw_keying,
        cap_context=arguments.cap_context,
        backspace_success=arguments.backspace_success,
    )
    run(config, targets, prior_batch_fn)
    log("done")


if __name__ == "__main__":
    main()
