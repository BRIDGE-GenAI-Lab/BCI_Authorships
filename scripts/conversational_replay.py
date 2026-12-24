"""Conversational replay digest: the reference model's word-boundary and first-character projections side
by side under each participant's own out-of-fold prior temperature, the 5-gram under that temperature
beside its stored pooled-temperature cells, and the realism checks of the simulated conversational spelling.

Blocks of ``conversational_replay_digest.json`` (cells are keyed prior, projection, decoder, policy):

* ``cells``: the conversational closed-loop cells under each participant's out-of-fold prior temperature,
  summarised by ``free_composition.summarize_cell`` (the metric set of ``free_composition_digest.results``)
  plus delivered-character accuracy, each with its temperature mode, projection, draw keying and passes;
* ``stored_cells``: the stored pooled-temperature conversational cells, summarised again from their rows
  by the same function; every value must equal ``free_composition_digest.results.conversational`` or the
  digest is refused;
* ``strict_minus_stored``: out-of-fold minus pooled prior temperature, paired by participant on the same
  seeds, with the cap failures of both and the change within each calibration fold's temperature;
* ``keyed_cells``: the reference model's immediate-correction cells under keyed draws, both projections;
* ``projection_contrast.<policy>.<metric>``: word-boundary minus first-character, paired by draw (same
  participants, messages, passes, seeds and temperatures): under no correction from the stream cells, whose
  draws then agree at every attempt; under immediate correction from the keyed cells only, which agree at
  every attempt both reach. ``projection_pairing.<policy>`` holds the draw check and the cap failures;
* ``backspace_sensitivity.<prior>.<decoder>``: immediate correction with an imperfect backspace (each
  failure one wasted selection, success at the participant's per-attempt neural-only accuracy), drawn on
  the cell's own rows with the generators of the run and checked against the run where one exists;
* ``non_relabelled``: character-level outcomes over a selected subset, the emissions decided on the
  participant's own recording of the target character, for every cell with rows (spaces drop out);
* ``space_ending_contexts.<target set>.<policy>``: emissions and distinct contexts ending in a space in
  the reference model's cells that keep the first-character projection;
* ``latency_seconds_per_context`` and ``latency_source``: seconds of the reference model's closed-loop
  passes over the contexts newly scored in them, from the rows files' metadata.
* ``random_strings``: the 5-gram's random-string cells under out-of-fold prior temperatures beside the stored
  pooled-temperature cells (checked value for value) and the paired change, as for the conversational cells
  (``build --strict-random-strings-rows``). ``build --compare-to DIGEST`` refuses to write unless every value
  of that digest is kept.

The reference model's out-of-fold cells are run on a GPU and stand in four folders: each projection with no
correction and with immediate correction under stream draws, and each with immediate correction under keyed
draws. ``fill`` adds them to a written digest (any of the four folders, in any order) and refuses to change
any other value; a block without its folder is null and listed in ``pending``. A contrast is never formed
from cells of different keying.

Usage (pinned environment, at background priority; PY is the interpreter of the pinned environment):

    PYTHONPATH="$PWD" OMP_NUM_THREADS=1 taskpolicy -b nice -n 20 $PY \\
        scripts/conversational_replay.py build \\
        --stored-digest results/digests/free_composition_digest.json \\
        --stored-rows output/free_composition/cells \\
        --strict-rows output/free_composition/strict_5gram/strict \\
        --backspace-rows output/free_composition/strict_5gram/backspace \\
        --latency-rows output/free_composition/cells --latency-rows output/free_composition/cells_secondary
    # the reference model's cells, run on a GPU:
    ... scripts/conversational_replay.py fill --word-boundary-rows output/g2 --first-character-rows output/g3 \\
        --word-boundary-keyed-rows output/g2k --first-character-keyed-rows output/g3k

Both write ``output/conversational_replay_digest.json`` and copy it to ``results/digests/``.
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))

import free_composition as fc  # noqa: E402
from authorship.provenance import (  # noqa: E402
    OVERRIDE_FLAG,
    code_provenance,
    environment,
    require_pinned_environment,
    sha256_file,
)
from authorship.replay import POLICIES, _imperfect_backspace  # noqa: E402
from run_stats import N_BOOTSTRAP, SEED  # noqa: E402

KIND = "conversational_replay"
REFERENCE_PRIOR = "Qwen/Qwen2.5-32B"
REFERENCE_DECODER = "swlda8"
CHARACTER_PRIORS = ("ngram5_kn",)
TARGET_SET = "conversational"
# the reference model's out-of-fold cells: no correction and immediate correction under stream draws,
# immediate correction under keyed draws
REFERENCE_POLICIES = ("none", "immediate")
KEYED_POLICIES = ("immediate",)
# the keying each projection contrast is built from: the stream cells agree at every attempt without
# correction; under immediate correction only keyed cells agree at every attempt both reach
CONTRAST_KEYING = {"none": "stream", "immediate": "keyed"}
# fill's folders: (projection, keying, block, the name that ``pending`` gives the folder)
FOLDERS = {
    "word_boundary": ("word_boundary", "stream", "cells", "word_boundary"),
    "first_character": ("first_character", "stream", "cells", "first_character"),
    "word_boundary_keyed": ("word_boundary", "keyed", "keyed_cells", "word_boundary_keyed"),
    "first_character_keyed": ("first_character", "keyed", "keyed_cells", "first_character_keyed"),
}
NON_RELABELLED_SELECTION = (
    "selected subset: only emissions decided on the participant's own recording of the target character "
    "(no spaces, no relabelled evidence); not the replay's accuracy on recorded data"
)
# reference-model cells that keep the first-character projection: their contexts ending in a space are counted
SPACE_CELLS = (
    ("rare_names", POLICIES),
    ("random_strings", POLICIES),
    ("digit_strings", POLICIES),
    ("conversational", ("p0.8",)),
)
DEFAULT_DIGEST = PROJECT / "output" / "conversational_replay_digest.json"
DEFAULT_COPY = PROJECT / "results" / "digests" / "conversational_replay_digest.json"
ATTEMPT_KEY = ["pass_index", "participant", "message_id", "position", "attempt"]
SOURCE = ["source_relative_path", "source_trial_number", "relabeled"]
NON_RELABELLED_METRICS = {
    "accuracy": "correct",
    "neural_accuracy": "neural_correct",
    "phantom_agreement": "phantom_agreement",
    "prior_capture": "prior_capture",
    "prior_share": "prior_share",
}
BACKSPACE_METRICS = {
    "selections_per_message": "selections",
    "selections_per_character": "selections_per_character",
    "seconds_per_character": "seconds_per_character",
}
BOOKKEEPING = ("pending", "fills", "inputs_sha256")
# settings two paired cells must share (the messages typed, as the word-boundary block checks them, and the rest)
SHARED_SETTINGS = ("assignment_sha256",) + tuple(fc._SHARED_SETTINGS)

DESCRIPTION = (
    "Simulated conversational spelling (closed-loop replay of conversational AAC messages on each participant's "
    "recorded selections): the reference model's word-boundary and first-character projections side by side under "
    "each participant's own out-of-fold prior temperature, with their paired difference; the 5-gram under that "
    "temperature beside its stored pooled-temperature cells, with the paired change; and the realism checks: an "
    "imperfect backspace, the emissions decided on the participant's own recording of the target character, the "
    "contexts ending in a space in the cells that keep the first-character projection, and the language model's "
    "scoring time per context"
)

PENDING_REASONS = {
    "word_boundary": "waits for the reference model's closed-loop cells under the word-boundary projection and out-of-fold prior temperatures",
    "first_character": "waits for the reference model's closed-loop cells under the first-character projection and out-of-fold prior temperatures",
    "word_boundary and first_character": "waits for both projections of the reference model under out-of-fold prior temperatures",
    "word_boundary_keyed": "waits for the reference model's immediate-correction cells under the word-boundary projection, keyed draws and out-of-fold prior temperatures",
    "first_character_keyed": "waits for the reference model's immediate-correction cells under the first-character projection, keyed draws and out-of-fold prior temperatures",
    "word_boundary_keyed and first_character_keyed": "waits for both projections' immediate-correction cells under keyed draws and out-of-fold prior temperatures",
}

DEFINITIONS = {
    "cells": (
        "conversational closed-loop cells under each participant's own out-of-fold prior temperature, keyed prior, "
        "projection, decoder, correction policy; each holds the summaries of free_composition_digest.results computed "
        "by the same function on its rows, delivered_accuracy, and its labels (temperature_mode, projection, "
        "draw_keying, cap_context, backspace_success, passes, prior_temperature, the code of the run and its rows files); "
        "every cell here is under stream draws"
    ),
    "keyed_cells": (
        "the reference model's immediate-correction cells under keyed draws and each participant's own out-of-fold "
        "prior temperature, both projections, summarised and labelled as the cells are; they form the immediate-"
        "correction projection_contrast and are compared with keyed cells only"
    ),
    "stored_cells": (
        "the conversational cells of free_composition_digest (one pooled prior temperature per prior), summarised from "
        "their stored rows by the same function and labelled as the cells are; every value equals "
        "free_composition_digest.results.conversational, which is checked value for value whenever this digest is built"
    ),
    "projection": (
        "word_boundary: the reference model scores a context ending in a space without that one space and projects only "
        "tokens beginning with a space onto the character after the space; first_character: every token is projected "
        "onto its first character, as in the stored cells; character: the 5-gram predicts characters, so no projection "
        "applies. A context that does not end in a space is scored the same way under both projections"
    ),
    "temperature_mode": (
        "out_of_fold: each participant's own out-of-fold prior temperature (one value per calibration fold, fitted "
        "without the participant); pooled: one prior temperature per prior. The neural temperatures are held out "
        "by participant in both"
    ),
    "draw_keying": (
        "stream: one draw generator per participant, target set, policy and pass, seeded alike in every cell (prior, "
        "projection and temperature are not in the seed), so two cells share their draws up to each participant's "
        "first emission that differs; keyed: every draw seeded by (pass, participant, message, position, attempt)"
    ),
    "delivered_accuracy": (
        "participant mean, over delivered characters (the final emission of each character), of the share equal to "
        "the target character; per-emission accuracy (character.accuracy) counts every attempt, so under correction "
        "each character blocked at the cap adds up to 20 wrong emissions to it"
    ),
    "participant_weighting": (
        "participant-weighted means, all passes pooled within participant; 2000-replicate participant-cluster "
        "bootstrap (the free-composition digest's participant_bootstrap); a paired contrast resamples each "
        "participant's difference, so both arms are resampled together"
    ),
    "strict_minus_stored": (
        "out-of-fold minus pooled prior temperature in the same cell otherwise (participants, messages, seeds, passes, "
        "neural temperatures, projection, draw keying and cap context): contrast holds each outcome's per-participant "
        "difference as in projection_contrast; cap_failures counts characters still wrong at the 20th attempt in each "
        "cell, summed over participants and passes; pairing.draws is the draw check of projection_pairing; "
        "by_own_prior_temperature repeats accuracy, delivered_accuracy and characters_blocked_at_cap within the "
        "participants that share one out-of-fold prior temperature (one value per calibration fold; the pooled value "
        "is in the subtrahend's labels)"
    ),
    "projection_contrast": (
        "word-boundary minus first-character, per policy, reference model and headline decoder under out-of-fold prior "
        "temperatures: each participant's value over the passes used in one cell minus its value in the other, the two "
        "cells sharing participants, messages, passes, seeds and temperatures. none: the stream cells (cells), whose "
        "draws agree at every attempt, since each character has one attempt; immediate: the keyed cells (keyed_cells), "
        "whose draws agree at every attempt both cells reach; the stream immediate-correction cells, whose draws part "
        "at each participant's first emission that differs, form no contrast. The interval is the participant "
        "bootstrap of the differences. Outcomes: those of "
        "free_composition_digest.word_boundary_aware.contrast_with_primary (accuracy, neural_accuracy, "
        "accuracy_change_from_prior, phantom_agreement, prior_capture, prior_share, characters_blocked_at_cap, "
        "double_space_share, delivered_exactly, any_prior_decided, any_prior_capture, selections_per_message, "
        "selections_per_character, capture_after_uncorrected_minus_after_correct, and the position-class outcomes) plus "
        "delivered_accuracy"
    ),
    "projection_pairing": (
        "per policy, the draw check of projection_contrast: draw_keying, n_participant_passes, first_draw_identical "
        "(participant-passes whose first emission used the same recording in both cells), n_common_attempts (attempt "
        "keys pass, participant, message, position, attempt reached in both cells) and n_same_recording among them; "
        "the contrast is refused unless every first draw agrees, every shared attempt agrees under keyed draws, and "
        "without correction every attempt of both cells agrees; with the projection, keying, temperature mode, "
        "emissions and cap failures of each cell"
    ),
    "backspace_sensitivity": (
        "immediate correction with an imperfect backspace: after each deletion, backspace attempts follow until one "
        "succeeds, each succeeding with the participant's per-attempt neural-only accuracy in that pass of the cell, "
        "and each failure is one wasted selection, so a deleted emission costs 2 + failures selections; no context or "
        "recording changes, so every other column equals the cell with an always-correct backspace. The failures are "
        "drawn on the cell's own rows with the run's generators (the 5-gram cells also have the run, and must equal "
        "it). A misselected backspace that typed a symbol would cost more, so these costs are a lower bound for such "
        "a speller (cost_bound: lower). success_probability: participants' per-attempt neural-only accuracy (all "
        "passes); always and "
        "imperfect: participant-weighted message outcomes; imperfect_minus_always: paired by participant; "
        "relative_change: ratio of the participant-weighted means minus 1, with the same participant bootstrap; "
        "seconds_per_character: flashes x 0.25 s + 3.5 s per selection, a deletion lasting as long as the emission it removes"
    ),
    "non_relabelled": (
        "character-level outcomes over a selected subset, not the replay's accuracy on recorded data: the emissions "
        "decided on the participant's own recording of the target character (relabeled == False), for every cell with "
        "rows (cells, keyed_cells and stored_cells), labelled as its cell. The archive holds no recorded space, so "
        "every space is decided on a single-swap relabel and spaces drop out (n_target_spaces counts any that remain, "
        "n_target_spaces_all_rows those of the whole cell); the subset also drops the letters decided on swapped "
        "recordings. Its difference from all emissions therefore depends on correction: without correction the "
        "dropped emissions include the spaces, which the prior decides well on their one attempt, so the subset is "
        "less accurate than all emissions; under correction the dropped letters are mostly retries of hard "
        "characters, so for the 5-gram the subset is more accurate (minus_all_rows gives the size per cell). "
        "character: as character_by_source.native of the cell; minus_all_rows: per participant, the non-relabelled "
        "value minus the value over every emission of the cell, participant bootstrap"
    ),
    "space_ending_contexts": (
        "reference-model cells that keep the first-character projection (names, random strings and digit strings "
        "under every policy, and the conversational cell under correction noticed with probability 0.8), stored rows, "
        "pooled prior temperature: emissions whose context (the speller's delivered text before the emission) ends in "
        "a space, and the distinct such contexts; name and string targets hold no space, so each of their spaces was "
        "emitted in error; all_policies sums the emissions and pools the distinct contexts over the policies"
    ),
    "random_strings": (
        "random six-letter strings, 5-gram: cells under each participant's own out-of-fold prior temperature (cells), "
        "the stored pooled-temperature cells they replay, rebuilt from their rows and equal to "
        "free_composition_digest.results.random_strings value for value (stored_cells), and the paired change "
        "(strict_minus_stored), each as defined for the conversational blocks of the same names; no correction and "
        "immediate correction, both decoders, stream draws"
    ),
    "latency_seconds_per_context": (
        "seconds of the reference model's closed-loop passes divided by the contexts newly scored in them, from the "
        "seconds and prior_contexts_scored settings in each rows file's metadata (latency_source); throughput of "
        "batched scoring (one call per lockstep step over all active messages) in float16 on a GPU "
        "that other programs used at the same time, the replay's own computation in those passes included; the replay's "
        "time per selection (flashes x 0.25 s + 3.5 s) does not include it"
    ),
    "pending": (
        "paths whose value is null until the rows of the reference model's out-of-fold cells are given (waits_for "
        "names the folder or the pair of folders); the fill step adds them and leaves every other value of the digest as it is (fills "
        "records each, with the folders it read)"
    ),
}


# ---------------------------------------------------------------- cells of a rows folder


@dataclass(frozen=True, eq=False)
class Cell:
    """One (target set, prior, decoder, decision, policy) cell of a rows folder over its passes used."""

    key: Tuple[str, str, str, str, str]
    settings: dict
    passes: List[int]
    paths: Dict[int, Path] = field(default_factory=dict)
    code_sha: Tuple = ()
    frame: Optional[pd.DataFrame] = None  # rows given directly; otherwise read from ``paths``

    @property
    def files(self) -> List[Path]:
        return [self.paths[index] for index in self.passes if index in self.paths]

    def read(self) -> pd.DataFrame:
        if self.frame is not None:
            return self.frame.copy()
        missing = [index for index in self.passes if index not in self.paths]
        if missing:
            raise SystemExit(f"{fc.cell_stem(*self.key)}: no rows file for passes {missing}")
        return pd.concat([pd.read_parquet(self.paths[index]) for index in self.passes], ignore_index=True)


def load_cells(folder: Path, max_passes: Optional[Mapping[str, int]] = None) -> Dict[tuple, Cell]:
    """Every cell of a rows folder over the passes finished for every cell of its kind, prior and decoder
    (``free_composition._common_passes``), cut to ``max_passes`` ({prior: n})."""
    folder = Path(folder)
    files = sorted(path for path in folder.glob("rows__*.parquet") if not path.name.startswith("._"))
    if not files:
        raise SystemExit(f"no rows files in {folder}")
    groups = fc._cell_groups(files)
    common = fc._common_passes(groups, dict(max_passes or {}))
    return {
        key: Cell(key, dict(group["settings"]), list(common[fc._kind_key(key)]), dict(group["paths"]),
                  tuple(sorted(group["code_sha"], key=str)))
        for key, group in groups.items()
    }


def option(settings: dict, name: str):
    """A replay option of a cell: its recorded value, or the default under which stored rows were written."""
    return settings.get(name, fc.DEFAULT_OPTIONS[name])


def projection_of(settings: dict, character_priors: Sequence[str] = CHARACTER_PRIORS) -> str:
    if (settings.get("prior_meta") or {}).get(fc.WORD_BOUNDARY_KEY):
        return "word_boundary"
    if settings.get("prior") in tuple(character_priors):
        return "character"
    return "first_character"


def _name(path: Path) -> str:
    """A path relative to the project when it lies inside it, else absolute."""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(PROJECT.resolve()).as_posix()
    except ValueError:
        return str(resolved)


def _resolve(name: str) -> Path:
    path = Path(name)
    return path if path.is_absolute() else PROJECT / path


def _plain(value):
    """JSON-plain form (numpy scalars, tuples and non-finite floats as the digest stores them)."""
    return json.loads(json.dumps(fc._jsonable(value), allow_nan=False))


def _temperature_label(value):
    if isinstance(value, dict):
        return {"per_participant": True, "n_participants": len(value),
                "distinct_values": sorted({float(item) for item in value.values()})}
    return value


def cell_labels(cell: Cell, projection: str) -> dict:
    settings = cell.settings
    return {
        "temperature_mode": option(settings, "temperature_mode"),
        "projection": projection,
        "draw_keying": option(settings, "draw_keying"),
        "passes": list(cell.passes),
        "cap_context": option(settings, "cap_context"),
        "backspace_success": option(settings, "backspace_success"),
        "prior_temperature": _temperature_label(settings.get("prior_temperature")),
        "run_code_sha": list(cell.code_sha),
        "rows_files": [_name(path) for path in cell.files],
    }


def delivered_accuracy(rows: pd.DataFrame) -> pd.Series:
    return fc._per_participant(rows[rows["final"]], "correct")


def cell_entry(cell: Cell, projection: str, rows: Optional[pd.DataFrame] = None) -> dict:
    """A cell's labels, the summaries of ``free_composition.summarize_cell`` and its delivered accuracy."""
    rows = cell.read() if rows is None else rows
    summary = fc.summarize_cell(rows, cell.settings.get("n_recorded_selections"))
    entry = {**cell_labels(cell, projection), **summary}
    entry["delivered_accuracy"] = fc.participant_bootstrap(delivered_accuracy(rows))
    return _plain(entry)


# ---------------------------------------------------------------- stored cells, value for value


def _first_difference(stored, value, path: Tuple[str, ...] = ()) -> Optional[Tuple[Tuple[str, ...], object, object]]:
    if isinstance(stored, dict):
        if not isinstance(value, dict) or set(stored) != set(value):
            return path, stored, value
        for key in stored:
            found = _first_difference(stored[key], value[key], path + (str(key),))
            if found:
                return found
        return None
    if isinstance(stored, list):
        if not isinstance(value, list) or len(stored) != len(value):
            return path, stored, value
        for index, (left, right) in enumerate(zip(stored, value)):
            found = _first_difference(left, right, path + (str(index),))
            if found:
                return found
        return None
    if stored != value or isinstance(stored, bool) != isinstance(value, bool):
        return path, stored, value
    return None


def check_unchanged(entry: dict, stored: dict, where: str) -> None:
    """Refuse unless every value of the stored cell is in ``entry`` unchanged (labels may be added)."""
    missing = [key for key in stored if key not in entry]
    if missing:
        raise SystemExit(f"{where}: the rebuilt cell has no {missing}")
    found = _first_difference(stored, {key: entry[key] for key in stored})
    if found:
        path, left, right = found
        raise SystemExit(f"{where}: {'.'.join(path)} differs from the stored digest ({left!r} stored, {right!r} from the rows)")


def stored_cell_entry(cell: Cell, stored_digest: dict, character_priors: Sequence[str] = CHARACTER_PRIORS) -> dict:
    """A stored fixed cell rebuilt from its rows, refused unless it equals the stored digest's cell value for value."""
    target_set, prior, decoder, _, policy = cell.key
    where = f"stored cell {fc.cell_stem(*cell.key)}"
    if option(cell.settings, "temperature_mode") != "pooled":
        raise SystemExit(f"{where}: not a pooled-temperature cell")
    try:
        stored = stored_digest["results"][target_set][prior][decoder][policy]
        passes = stored_digest["passes_used"]["fixed"][prior][decoder]
    except KeyError:
        raise SystemExit(f"{where}: not in the stored digest") from None
    if list(cell.passes) != list(passes):
        raise SystemExit(f"{where}: passes {cell.passes} against the stored digest's {passes}")
    entry = cell_entry(cell, projection_of(cell.settings, character_priors))
    check_unchanged(entry, stored, where)
    return entry


def stored_cells_block(cells: Mapping[tuple, Cell], stored_digest: dict,
                       character_priors: Sequence[str] = CHARACTER_PRIORS) -> dict:
    """The stored conversational fixed cells, rebuilt from their rows and checked against the stored digest."""
    block: Dict[str, dict] = {}
    built = set()
    for key, cell in sorted(cells.items()):
        target_set, prior, decoder, decision, policy = key
        if target_set != TARGET_SET or decision != "fixed":
            continue
        entry = stored_cell_entry(cell, stored_digest, character_priors)
        block.setdefault(prior, {}).setdefault(entry["projection"], {}).setdefault(decoder, {})[policy] = entry
        built.add((prior, decoder, policy))
    expected = {
        (prior, decoder, policy)
        for prior, by_decoder in stored_digest["results"].get(TARGET_SET, {}).items()
        for decoder, by_policy in by_decoder.items()
        for policy in by_policy
    }
    if built != expected:
        raise SystemExit(f"stored conversational cells without rows: {sorted(expected - built)}; without a stored cell: {sorted(built - expected)}")
    return block


# ---------------------------------------------------------------- paired contrasts


def participant_values(rows: pd.DataFrame) -> Dict[str, pd.Series]:
    """Each participant's value of the outcomes a fixed cell's contrast reports (free composition's set)
    and its delivered-character accuracy."""
    values = fc._fixed_participant_values(rows)
    values["delivered_accuracy"] = delivered_accuracy(rows)
    return values


def paired_contrast(minuend: pd.DataFrame, subtrahend: pd.DataFrame) -> dict:
    return _plain(fc._paired_differences(participant_values(minuend), participant_values(subtrahend)))


def draw_agreement(minuend: pd.DataFrame, subtrahend: pd.DataFrame, keying: str, every_attempt: bool = False) -> dict:
    """Are the two cells paired by draw? Every participant-pass must start from the same recording (stream
    draws share their seed); under keyed draws every attempt both cells reach must use the same recording; with
    ``every_attempt`` (no correction: one attempt per character) both cells must hold the same attempts, each on
    the same recording."""
    columns = ATTEMPT_KEY + SOURCE
    firsts = [frame.groupby(["pass_index", "participant"], sort=False).head(1)[columns] for frame in (minuend, subtrahend)]
    merged = firsts[0].merge(firsts[1], on=["pass_index", "participant"], how="outer", suffixes=("_a", "_b"), indicator=True)
    same_first = merged["_merge"] == "both"
    for column in ["message_id", "position", "attempt"] + SOURCE:
        same_first &= merged[f"{column}_a"] == merged[f"{column}_b"]
    if not same_first.all():
        first = merged.loc[~same_first].iloc[0]
        raise SystemExit(
            f"the two cells do not share the first draw of pass {first['pass_index']}, participant {first['participant']}: "
            "they are not paired by draw"
        )
    common = minuend[columns].merge(subtrahend[columns], on=ATTEMPT_KEY, suffixes=("_a", "_b"))
    same = np.ones(len(common), dtype=bool)
    for column in SOURCE:
        same &= (common[f"{column}_a"] == common[f"{column}_b"]).to_numpy()
    if keying == "keyed" and not same.all():
        raise SystemExit(f"keyed draws differ at {int((~same).sum())} attempts both cells reach: they are not paired by draw")
    if every_attempt and not (len(common) == len(minuend) == len(subtrahend) and same.all()):
        raise SystemExit(
            f"without correction both cells must use the same recording at every attempt; {int((~same).sum())} of "
            f"{len(common)} shared attempts differ ({len(minuend)} and {len(subtrahend)} emissions): a seed is broken"
        )
    return {
        "draw_keying": keying,
        "n_participant_passes": int(len(merged)),
        "first_draw_identical": int(same_first.sum()),
        "n_common_attempts": int(len(common)),
        "n_same_recording": int(same.sum()),
        "share_same_recording": float(same.mean()) if len(common) else None,
    }


def _settings_differences(minuend: dict, subtrahend: dict, names: Iterable[str]) -> List[str]:
    differing = [name for name in names if minuend.get(name) != subtrahend.get(name)]
    if (minuend.get("decoder_records") or {}).get("sha256") != (subtrahend.get("decoder_records") or {}).get("sha256"):
        differing.append("decoder_records")
    return differing


def _arm(cell: Cell, rows: pd.DataFrame, projection: str) -> dict:
    return {
        "projection": projection,
        "temperature_mode": option(cell.settings, "temperature_mode"),
        "draw_keying": option(cell.settings, "draw_keying"),
        "passes": list(cell.passes),
        "n_emissions": int(len(rows)),
        "cap_failures": int(rows["correction_capped"].sum()),
    }


def projection_contrast(word_boundary: Cell, first_character: Cell, keying: Optional[str] = None) -> Tuple[dict, dict]:
    """Word-boundary minus first-character on the same draws: (outcome contrasts, pairing record). ``keying``
    (``CONTRAST_KEYING`` of the policy) refuses a pair whose cells are not both under that keying."""
    projections = (projection_of(word_boundary.settings, ()), projection_of(first_character.settings, ()))
    if projections != ("word_boundary", "first_character"):
        raise SystemExit(f"projection: the contrast is word-boundary minus first-character, got {projections[0]} minus {projections[1]}")
    keyings = (option(word_boundary.settings, "draw_keying"), option(first_character.settings, "draw_keying"))
    if keying is not None and keyings != (keying, keying):
        raise SystemExit(f"this contrast is built from {keying} draws in both cells, got {keyings[0]} and {keyings[1]}")
    if list(word_boundary.passes) != list(first_character.passes):
        raise SystemExit(f"passes {word_boundary.passes} against {first_character.passes}: the cells are not paired")
    a, b = word_boundary.settings, first_character.settings
    differing = _settings_differences(a, b, SHARED_SETTINGS)
    if {k: v for k, v in (a.get("prior_meta") or {}).items() if k != fc.WORD_BOUNDARY_KEY} != (b.get("prior_meta") or {}):
        differing.append("prior_meta")
    differing += [name for name in fc.DEFAULT_OPTIONS if option(a, name) != option(b, name)]
    if differing:
        raise SystemExit(f"the two projections' cells differ in more than the projection: {', '.join(differing)}")
    rows_a, rows_b = word_boundary.read(), first_character.read()
    draws = draw_agreement(rows_a, rows_b, option(a, "draw_keying"), every_attempt=word_boundary.key[4] == "none")
    pairing = {
        "draws": draws,
        "minuend": _arm(word_boundary, rows_a, "word_boundary"),
        "subtrahend": _arm(first_character, rows_b, "first_character"),
    }
    return paired_contrast(rows_a, rows_b), pairing


def _temperature_groups(temperatures: Mapping[str, float]) -> Dict[str, List[str]]:
    """Participants by their own prior temperature, keyed by the value at 4 decimals (more if needed)."""
    by_value: Dict[float, List[str]] = {}
    for participant, value in temperatures.items():
        by_value.setdefault(float(value), []).append(participant)
    for digits in (4, 6, 17):
        keys = {f"{value:.{digits}f}" for value in by_value}
        if len(keys) == len(by_value):
            return {f"{value:.{digits}f}": sorted(members) for value, members in sorted(by_value.items())}
    raise SystemExit("two out-of-fold prior temperatures cannot be told apart")


def strict_minus_stored(strict: Cell, stored: Cell, projection: Optional[str] = None) -> dict:
    """Out-of-fold minus pooled prior temperature in one cell otherwise the same, paired by participant."""
    if option(strict.settings, "temperature_mode") != "out_of_fold" or option(stored.settings, "temperature_mode") != "pooled":
        raise SystemExit("temperature: the contrast is out-of-fold minus pooled prior temperature")
    if list(strict.passes) != list(stored.passes):
        raise SystemExit(f"passes {strict.passes} against {stored.passes}: the cells are not paired")
    a, b = strict.settings, stored.settings
    differing = _settings_differences(a, b, [name for name in SHARED_SETTINGS if name != "prior_temperature"])
    if (a.get("prior_meta") or {}) != (b.get("prior_meta") or {}):
        differing.append("prior_meta")
    differing += [name for name in ("draw_keying", "cap_context", "backspace_success") if option(a, name) != option(b, name)]
    if differing:
        raise SystemExit(f"the two cells differ in more than the prior temperature: {', '.join(differing)}")
    own = a.get("prior_temperature")
    if not isinstance(own, dict):
        raise SystemExit("an out-of-fold cell without per-participant prior temperatures")
    rows_a, rows_b = strict.read(), stored.read()
    draws = draw_agreement(rows_a, rows_b, option(a, "draw_keying"), every_attempt=strict.key[4] == "none")
    values_a, values_b = participant_values(rows_a), participant_values(rows_b)
    groups = {}
    for label, members in _temperature_groups(own).items():
        entry: Dict[str, object] = {"n_participants": len(members)}
        for name in ("accuracy", "delivered_accuracy", "characters_blocked_at_cap"):
            paired = values_a[name].to_frame("a").join(values_b[name].rename("b"), how="inner")
            paired = paired[paired.index.isin(members)]
            entry[name] = fc.participant_bootstrap(paired["a"] - paired["b"])
        entry["cap_failures"] = {
            "out_of_fold": int(rows_a.loc[rows_a["participant"].isin(members), "correction_capped"].sum()),
            "pooled": int(rows_b.loc[rows_b["participant"].isin(members), "correction_capped"].sum()),
        }
        groups[label] = entry
    projection = projection or projection_of(a)
    return _plain({
        "minuend": _arm(strict, rows_a, projection),
        "subtrahend": dict(_arm(stored, rows_b, projection), prior_temperature=b.get("prior_temperature")),
        "contrast": fc._paired_differences(values_a, values_b),
        "cap_failures": {"out_of_fold": int(rows_a["correction_capped"].sum()), "pooled": int(rows_b["correction_capped"].sum())},
        "pairing": {"draws": draws},
        "by_own_prior_temperature": groups,
    })


def target_set_block(folder: Path, target_set: str, stored: Mapping[tuple, Cell], stored_digest: dict,
                     max_passes: Mapping[str, int], character_priors: Sequence[str] = CHARACTER_PRIORS) -> Tuple[dict, List[Path]]:
    """Out-of-fold cells of one target set beside the stored pooled-temperature cells they replay: ``cells``,
    ``stored_cells`` (checked against the stored digest value for value) and ``strict_minus_stored``."""
    block: Dict[str, dict] = {"cells": {}, "stored_cells": {}, "strict_minus_stored": {}}
    files: List[Path] = []
    for key, cell in sorted(load_cells(folder, max_passes).items()):
        found_set, prior, decoder, decision, policy = key
        if found_set != target_set or decision != "fixed" or option(cell.settings, "temperature_mode") != "out_of_fold":
            raise SystemExit(f"{fc.cell_stem(*key)} in {folder}: the folder holds {target_set} fixed cells under "
                             "out-of-fold temperatures only")
        if key not in stored:
            raise SystemExit(f"{fc.cell_stem(*key)}: no stored cell to compare with")
        projection = projection_of(cell.settings, character_priors)
        rows = cell.read()
        path = (prior, projection, decoder, policy)
        _put(block["cells"], path, cell_entry(cell, projection, rows))
        _put(block["stored_cells"], path, stored_cell_entry(stored[key], stored_digest, character_priors))
        _put(block["strict_minus_stored"], path, strict_minus_stored(cell, stored[key], projection))
        files += cell.files + stored[key].files
    return block, files


# fields that describe a build rather than its values: refuse_changes does not compare them
UNCOMPARED = ("code_sha", "code_dirty", "code_dirty_files", "code_files_sha256", "environment", "pinned_environment",
              "created", "description", "definitions", "build", "fills", "pending", "inputs_sha256")


def changed_values(old: dict, new: dict) -> List[Tuple[str, ...]]:
    """Paths of every value of ``old`` that ``new`` changes or lacks (a list compares whole), outside the fields
    that describe the build; the pending paths, and the SHA-256 of every input ``old`` records, must be the same."""
    found: List[Tuple[str, ...]] = []

    def walk(left, right, path):
        if isinstance(left, dict):
            if not isinstance(right, dict):
                found.append(path)
                return
            for key, value in left.items():
                if key not in right:
                    found.append(path + (key,))
                else:
                    walk(value, right[key], path + (key,))
        elif left != right or isinstance(left, bool) != isinstance(right, bool):
            found.append(path)

    for key, value in old.items():
        if key in UNCOMPARED:
            continue
        if key not in new:
            found.append((key,))
        else:
            walk(value, new[key], (key,))
    pending = lambda digest: sorted((tuple(e["path"]), e["waits_for"]) for e in digest.get("pending") or [])  # noqa: E731
    if pending(old) != pending(new):
        found.append(("pending",))
    for name, sha in (old.get("inputs_sha256") or {}).items():
        if (new.get("inputs_sha256") or {}).get(name) != sha:
            found.append(("inputs_sha256", name))
    return found


def refuse_changes(old: dict, new: dict) -> None:
    """Stop unless ``new`` keeps every value of ``old`` (``changed_values``); it may add values."""
    found = changed_values(old, new)
    if found:
        listed = "; ".join(".".join(path) for path in found[:5])
        raise SystemExit(f"{len(found)} values of the earlier digest would change: {listed}")


# ---------------------------------------------------------------- imperfect backspace


def derive_backspace(cell: Cell) -> pd.DataFrame:
    """The cell's rows with an imperfect backspace drawn on them pass by pass, with the generators the run
    uses (``free_composition.generator(..., "backspace")`` per participant, or keyed by the attempt)."""
    rows = cell.read()
    target_set, _, _, _, policy = cell.key
    keyed = option(cell.settings, "draw_keying") == "keyed"
    columns = list(rows.columns) + ([] if "backspace_failures" in rows.columns else ["backspace_failures"])
    pieces = []
    for pass_index in cell.passes:
        part = rows[rows["pass_index"] == pass_index]
        records = part.to_dict("records")
        for record in records:
            record.setdefault("backspace_failures", 0)
        generators = None if keyed else {
            participant: fc.generator(participant, target_set, policy, int(pass_index), "backspace")
            for participant in sorted(part["participant"].unique())
        }
        _imperfect_backspace(records, keyed, generators)
        pieces.append(pd.DataFrame(records, columns=columns))
    return pd.concat(pieces, ignore_index=True)


def participant_bootstrap_ratio(numerator: pd.Series, denominator: pd.Series,
                                n_replicates: int = N_BOOTSTRAP, seed: int = SEED) -> dict:
    """Ratio of two participant-weighted means minus 1, with the participant bootstrap of
    ``free_composition.participant_bootstrap`` (same generator, seed and draws) applied to both together."""
    frame = pd.concat({"n": numerator.astype(float), "d": denominator.astype(float)}, axis=1, join="inner")
    frame = frame[np.isfinite(frame["n"]) & np.isfinite(frame["d"])]
    if frame.empty:
        return {"estimate": None, "ci_low": None, "ci_high": None, "n_participants": 0}
    top, bottom = frame["n"].to_numpy(), frame["d"].to_numpy()
    rng = np.random.default_rng(seed)
    estimates = np.empty(n_replicates)
    for replicate in range(n_replicates):
        drawn = rng.choice(len(top), size=len(top), replace=True)
        estimates[replicate] = top[drawn].mean() / bottom[drawn].mean() - 1.0
    return {
        "estimate": float(top.mean() / bottom.mean() - 1.0),
        "ci_low": float(np.percentile(estimates, 2.5)),
        "ci_high": float(np.percentile(estimates, 97.5)),
        "n_participants": int(len(top)),
    }


def backspace_block(always: Cell, run: Optional[Cell], projection: Optional[str] = None) -> dict:
    """The imperfect backspace beside the always-correct one in the same cell."""
    if option(always.settings, "backspace_success") != "always":
        raise SystemExit(f"{fc.cell_stem(*always.key)}: the comparison cell must have an always-correct backspace")
    projection = projection or projection_of(always.settings)
    derived = derive_backspace(always)
    base = always.read()
    derived_equals_run = None
    if run is not None:
        if option(run.settings, "backspace_success") != "neural_accuracy":
            raise SystemExit(f"{fc.cell_stem(*run.key)}: not an imperfect-backspace cell")
        if run.key != always.key or list(run.passes) != list(always.passes):
            raise SystemExit(f"the imperfect-backspace cell {fc.cell_stem(*run.key)} {run.passes} is not the always cell's")
        differing = [name for name in sorted(set(run.settings) | set(always.settings))
                     if name != "backspace_success" and run.settings.get(name) != always.settings.get(name)]
        if differing:
            raise SystemExit(f"the imperfect-backspace cell differs from the always cell in {differing}")
        rows = run.read()
        if not derived.equals(rows):
            raise SystemExit("the imperfect-backspace rows differ from the backspace drawn on the always cell's rows")
        derived_equals_run = True
    else:
        rows = derived
    others = [column for column in base.columns if column not in ("selections", "backspace_failures")]
    if not rows[others].reset_index(drop=True).equals(base[others].reset_index(drop=True)):
        raise SystemExit("the imperfect backspace changed a column other than selections")
    deleted = rows["deleted"].to_numpy(dtype=bool)
    charged = (rows.loc[deleted, "selections"] == 2 + rows.loc[deleted, "backspace_failures"]).all()
    kept = (rows.loc[~deleted, "selections"].to_numpy() == base.loc[~deleted, "selections"].to_numpy()).all()
    if not (charged and kept and (rows.loc[~deleted, "backspace_failures"] == 0).all()):
        raise SystemExit("a deleted emission does not cost 2 + its failed backspaces, or another emission changed")
    accuracy = fc._per_participant(rows, "neural_correct")
    lowest = accuracy.idxmin()
    messages = {"imperfect": fc.message_table(rows), "always": fc.message_table(base)}
    values = {
        arm: {metric: fc._per_participant(table, column) for metric, column in BACKSPACE_METRICS.items()}
        for arm, table in messages.items()
    }
    failures = int(rows["backspace_failures"].sum())
    labels = cell_labels(always, projection)
    labels["backspace_success"] = "neural_accuracy"
    if run is not None:
        labels.update(run_code_sha=list(run.code_sha), rows_files=[_name(path) for path in run.files])
    return _plain({
        **labels,
        "policy": always.key[4],
        "cost_bound": "lower",
        "derived_from": "run" if run is not None else "the cell's rows",
        "n_deletions": int(deleted.sum()),
        "n_backspace_failures": failures,
        "failures_per_deletion": float(failures / deleted.sum()) if deleted.any() else None,
        "success_probability": {
            "n_participants": int(len(accuracy)),
            "median": float(accuracy.median()),
            "min": float(accuracy.min()),
            "max": float(accuracy.max()),
            "n_below_one_half": int((accuracy < 0.5).sum()),
            "lowest_participant": {"participant": str(lowest), "value": float(accuracy[lowest])},
        },
        "always": {metric: fc.participant_bootstrap(series) for metric, series in values["always"].items()},
        "imperfect": {metric: fc.participant_bootstrap(series) for metric, series in values["imperfect"].items()},
        "imperfect_minus_always": {
            metric: fc.participant_bootstrap(
                (lambda paired: paired["a"] - paired["b"])(
                    values["imperfect"][metric].to_frame("a").join(values["always"][metric].rename("b"), how="inner")))
            for metric in BACKSPACE_METRICS
        },
        "relative_change": {
            metric: participant_bootstrap_ratio(values["imperfect"][metric], values["always"][metric])
            for metric in BACKSPACE_METRICS
        },
        "checks": {
            "derived_equals_run": derived_equals_run,
            "other_columns_equal_always_cell": True,
            "selections_equal_two_plus_failures": True,
        },
    })


# ---------------------------------------------------------------- non-relabelled emissions, spaces, latency


def non_relabelled(rows: pd.DataFrame) -> dict:
    """Character-level outcomes over the emissions decided on the participant's own recording of the target
    character, beside those of every emission of the cell."""
    relabeled = rows["relabeled"].astype(bool)
    kept = rows[~relabeled]
    values = {}
    for name, column in NON_RELABELLED_METRICS.items():
        values[name] = (fc._per_participant(kept, column), fc._per_participant(rows, column))
    values["accuracy_change_from_prior"] = (fc._accuracy_change(kept), fc._accuracy_change(rows))
    return _plain({
        "n_emissions": int(len(kept)),
        "n_emissions_all_rows": int(len(rows)),
        "share_of_emissions": float(len(kept) / len(rows)) if len(rows) else None,
        "n_participants": int(kept["participant"].nunique()),
        "n_target_spaces": int((kept["target"] == " ").sum()),
        "n_target_spaces_all_rows": int((rows["target"] == " ").sum()),
        "character": fc.character_by_source(rows)["native"],
        "minus_all_rows": {
            name: fc.participant_bootstrap(
                (lambda paired: paired["kept"] - paired["all"])(own.to_frame("kept").join(every.rename("all"), how="inner")))
            for name, (own, every) in values.items()
        },
    })


def labelled_non_relabelled(cell: Cell, projection: str, rows: Optional[pd.DataFrame] = None) -> dict:
    """``non_relabelled`` of a cell's rows with the cell's labels and the selection it makes."""
    rows = cell.read() if rows is None else rows
    return {
        "temperature_mode": option(cell.settings, "temperature_mode"),
        "projection": projection,
        "draw_keying": option(cell.settings, "draw_keying"),
        "passes": list(cell.passes),
        "selection": NON_RELABELLED_SELECTION,
        **non_relabelled(rows),
    }


def space_ending_counts(rows: pd.DataFrame) -> dict:
    ending = rows["context"].astype(str).str.endswith(" ")
    contexts = set(rows["context"].astype(str))
    return {
        "n_emissions": int(len(rows)),
        "n_emissions_context_ending_in_space": int(ending.sum()),
        "share_of_emissions": float(ending.mean()) if len(rows) else None,
        "n_distinct_contexts": len(contexts),
        "n_distinct_contexts_ending_in_space": sum(context.endswith(" ") for context in contexts),
        "n_target_spaces": int((rows["target"] == " ").sum()),
    }


def space_ending_block(cells: Mapping[tuple, Cell], prior: str, decoder: str,
                       space_cells: Sequence[Tuple[str, Sequence[str]]],
                       character_priors: Sequence[str] = CHARACTER_PRIORS) -> Tuple[dict, List[Path]]:
    out: Dict[str, dict] = {}
    used: List[Path] = []
    for target_set, policies in space_cells:
        entry: Dict[str, dict] = {}
        contexts: set = set()
        emissions = ending = 0
        for policy in policies:
            key = (target_set, prior, decoder, "fixed", policy)
            if key not in cells:
                raise SystemExit(f"no stored rows for {fc.cell_stem(*key)}")
            cell = cells[key]
            rows = cell.read()
            used += cell.files
            counts = space_ending_counts(rows)
            entry[policy] = {
                **counts,
                "projection": projection_of(cell.settings, character_priors),
                "temperature_mode": option(cell.settings, "temperature_mode"),
                "draw_keying": option(cell.settings, "draw_keying"),
                "passes": list(cell.passes),
            }
            contexts |= set(rows["context"].astype(str))
            emissions += counts["n_emissions"]
            ending += counts["n_emissions_context_ending_in_space"]
        entry["all_policies"] = {
            "n_emissions": emissions,
            "n_emissions_context_ending_in_space": ending,
            "share_of_emissions": float(ending / emissions) if emissions else None,
            "n_distinct_contexts": len(contexts),
            "n_distinct_contexts_ending_in_space": sum(context.endswith(" ") for context in contexts),
        }
        out[target_set] = entry
    return out, used


def latency_block(folders: Sequence[Path], prior: str) -> dict:
    """Seconds of the prior's passes over the contexts they newly scored, from the rows files' metadata."""
    files = sorted({path for folder in folders for path in Path(folder).glob("rows__*.parquet") if not path.name.startswith("._")})
    used = []
    for path in files:
        settings = fc.read_settings(path)
        if settings.get("prior") != prior:
            continue
        scored = int(settings.get("prior_contexts_scored") or 0)
        if scored > 0 and settings.get("seconds") is not None:
            used.append((path, settings))
    if not used:
        raise SystemExit(f"no rows file of {prior} records scored contexts")
    seconds = float(sum(float(settings["seconds"]) for _, settings in used))
    contexts = int(sum(int(settings["prior_contexts_scored"]) for _, settings in used))
    metas = {json.dumps(settings.get("prior_meta"), sort_keys=True) for _, settings in used}
    return {
        "value": round(seconds / contexts, 3),
        "source": {
            "value": seconds / contexts,
            "seconds": seconds,
            "contexts_scored": contexts,
            "n_rows_files": len(used),
            "fields": "seconds and prior_contexts_scored in each rows file's parquet metadata (free_composition settings)",
            "prior_meta": [json.loads(meta) for meta in sorted(metas)],
            "rows_files": [_name(path) for path, _ in used],
        },
        "files": [path for path, _ in used],
    }


# ---------------------------------------------------------------- the digest


class Inputs:
    """SHA-256 of every input file, by its name relative to the project."""

    def __init__(self):
        self.sha: Dict[str, str] = {}

    def add(self, paths: Iterable[Path]) -> None:
        for path in paths:
            name = _name(path)
            if name not in self.sha:
                self.sha[name] = sha256_file(Path(path))


def _put(tree: dict, path: Sequence[str], value) -> None:
    node = tree
    for key in path[:-1]:
        node = node.setdefault(key, {})
    node[path[-1]] = value


def _get(tree: dict, path: Sequence[str]):
    node = tree
    for key in path:
        node = node[key]
    return node


def pending_entries(reference_prior: str, decoder: str) -> List[dict]:
    entries = []
    for projection, keying, block, step in FOLDERS.values():
        for policy in (REFERENCE_POLICIES if keying == "stream" else KEYED_POLICIES):
            entries.append({"path": [block, reference_prior, projection, decoder, policy], "waits_for": step})
            entries.append({"path": ["non_relabelled", block, reference_prior, projection, decoder, policy], "waits_for": step})
    for policy in REFERENCE_POLICIES:
        entries.append({"path": ["strict_minus_stored", reference_prior, "first_character", decoder, policy], "waits_for": "first_character"})
    for policy, keying in CONTRAST_KEYING.items():
        steps = "word_boundary and first_character" if keying == "stream" else "word_boundary_keyed and first_character_keyed"
        entries.append({"path": ["projection_contrast", policy], "waits_for": steps})
        entries.append({"path": ["projection_pairing", policy], "waits_for": steps})
    entries.append({"path": ["backspace_sensitivity", reference_prior, decoder], "waits_for": "word_boundary"})
    return [dict(entry, reason=PENDING_REASONS[entry["waits_for"]]) for entry in entries]


def _max_passes(stored_digest: dict) -> Dict[str, int]:
    limits: Dict[str, int] = {}
    for prior, by_decoder in stored_digest["passes_used"]["fixed"].items():
        counts = {len(passes) for passes in by_decoder.values()}
        if len(counts) != 1:
            raise SystemExit(f"the stored digest uses different pass counts for the decoders of {prior}")
        limits[prior] = counts.pop()
    return limits


def build_digest(
    *,
    stored_digest_path: Path,
    stored_rows: Path,
    strict_rows: Path,
    backspace_rows: Path,
    latency_rows: Sequence[Path] = (),
    word_boundary_rows: Optional[Path] = None,
    first_character_rows: Optional[Path] = None,
    word_boundary_keyed_rows: Optional[Path] = None,
    first_character_keyed_rows: Optional[Path] = None,
    strict_random_strings_rows: Optional[Path] = None,
    reference_prior: str = REFERENCE_PRIOR,
    reference_decoder: str = REFERENCE_DECODER,
    character_priors: Sequence[str] = CHARACTER_PRIORS,
    space_cells: Sequence[Tuple[str, Sequence[str]]] = SPACE_CELLS,
    pinned: Optional[dict] = None,
) -> dict:
    """Every block that the rows available give; the reference model's out-of-fold blocks are null and
    pending unless their folders are given (then added by ``fill_digest``, exactly as a later fill would)."""
    stored_digest_path = Path(stored_digest_path)
    stored_digest = json.loads(stored_digest_path.read_text(encoding="utf-8"))
    max_passes = _max_passes(stored_digest)
    inputs = Inputs()
    inputs.add([stored_digest_path])
    stored = load_cells(stored_rows, max_passes)
    strict = load_cells(strict_rows, max_passes)
    backspace = load_cells(backspace_rows, max_passes)

    fc.log("stored cells: rebuilt from their rows and checked against the stored digest")
    stored_conversational = {key: cell for key, cell in stored.items() if key[0] == TARGET_SET and key[3] == "fixed"}
    stored_block = stored_cells_block(stored_conversational, stored_digest, character_priors)
    for cell in stored_conversational.values():
        inputs.add(cell.files)
    non_relabelled_block: Dict[str, dict] = {"cells": {}, "keyed_cells": {}, "stored_cells": {}}
    for key, cell in sorted(stored_conversational.items()):
        _, prior, decoder, _, policy = key
        projection = projection_of(cell.settings, character_priors)
        _put(non_relabelled_block["stored_cells"], (prior, projection, decoder, policy), labelled_non_relabelled(cell, projection))

    fc.log("out-of-fold cells and their change from the stored cells")
    cells: Dict[str, dict] = {}
    change: Dict[str, dict] = {}
    for key, cell in sorted(strict.items()):
        target_set, prior, decoder, decision, policy = key
        if target_set != TARGET_SET or decision != "fixed" or option(cell.settings, "temperature_mode") != "out_of_fold":
            raise SystemExit(f"{fc.cell_stem(*key)}: the strict folder holds conversational fixed cells under out-of-fold temperatures only")
        if key not in stored:
            raise SystemExit(f"{fc.cell_stem(*key)}: no stored cell to compare with")
        projection = projection_of(cell.settings, character_priors)
        rows = cell.read()
        inputs.add(cell.files)
        _put(cells, (prior, projection, decoder, policy), cell_entry(cell, projection, rows))
        _put(non_relabelled_block["cells"], (prior, projection, decoder, policy), labelled_non_relabelled(cell, projection, rows))
        _put(change, (prior, projection, decoder, policy), strict_minus_stored(cell, stored[key], projection))

    fc.log("imperfect backspace")
    backspace_sensitivity: Dict[str, dict] = {}
    for key, cell in sorted(backspace.items()):
        _, prior, decoder, _, policy = key
        if key not in strict:
            raise SystemExit(f"{fc.cell_stem(*key)}: no out-of-fold cell with an always-correct backspace to compare with")
        if decoder in backspace_sensitivity.get(prior, {}):
            raise SystemExit(f"two imperfect-backspace cells for {prior} {decoder}")
        inputs.add(cell.files)
        projection = projection_of(cell.settings, character_priors)
        _put(backspace_sensitivity, (prior, decoder), backspace_block(strict[key], cell, projection))

    fc.log("contexts ending in a space, and the scoring time per context")
    spaces, space_files = space_ending_block(stored, reference_prior, reference_decoder, space_cells, character_priors)
    inputs.add(space_files)
    latency = latency_block(latency_rows, reference_prior) if latency_rows else None
    if latency:
        inputs.add(latency["files"])
    random_strings = None
    if strict_random_strings_rows is not None:
        fc.log("random strings: out-of-fold cells beside the stored cells")
        random_strings, random_files = target_set_block(
            strict_random_strings_rows, "random_strings", stored, stored_digest, max_passes, character_priors)
        inputs.add(random_files)

    digest = {
        "kind": KIND,
        "description": DESCRIPTION,
        **code_provenance(),
        "environment": environment(),
        "pinned_environment": pinned,
        "created": fc.now_eastern(),
        "bootstrap": {"n_replicates": N_BOOTSTRAP, "seed": SEED, "cluster": "participant"},
        "definitions": DEFINITIONS,
        "build": {
            "reference_prior": reference_prior,
            "reference_decoder": reference_decoder,
            "reference_policies": list(REFERENCE_POLICIES),
            "keyed_policies": list(KEYED_POLICIES),
            "contrast_keying": dict(CONTRAST_KEYING),
            "character_priors": list(character_priors),
            "stored_digest": _name(stored_digest_path),
            "stored_rows": _name(stored_rows),
            "strict_rows": _name(strict_rows),
            "backspace_rows": _name(backspace_rows),
            "latency_rows": [_name(path) for path in latency_rows],
            "strict_random_strings_rows": _name(strict_random_strings_rows) if strict_random_strings_rows is not None else None,
            "max_passes": max_passes,
        },
        "inputs_sha256": {},
        "cells": cells,
        "keyed_cells": {},
        "stored_cells": stored_block,
        "strict_minus_stored": change,
        "projection_contrast": {},
        "projection_pairing": {},
        "backspace_sensitivity": backspace_sensitivity,
        "non_relabelled": non_relabelled_block,
        "space_ending_contexts": spaces,
        **({"random_strings": random_strings} if random_strings is not None else {}),
        "latency_seconds_per_context": latency["value"] if latency else None,
        "latency_source": latency["source"] if latency else None,
        "pending": pending_entries(reference_prior, reference_decoder),
        "fills": [],
    }
    for entry in digest["pending"]:
        _put(digest, entry["path"], None)
    digest["inputs_sha256"] = dict(sorted(inputs.sha.items()))
    digest = _plain(digest)
    folders = {"word_boundary_rows": word_boundary_rows, "first_character_rows": first_character_rows,
               "word_boundary_keyed_rows": word_boundary_keyed_rows, "first_character_keyed_rows": first_character_keyed_rows}
    if any(folder is not None for folder in folders.values()):
        digest = fill_digest(digest, pinned=pinned, **folders)
    return digest


def load_complete_cells(folder: Path, expected_passes: Mapping[str, int]) -> Dict[tuple, Cell]:
    """Every cell of a rows folder over passes 0 to n - 1 (n = ``expected_passes[prior]``), each cell on its own:
    a cell missing any of them is refused, and no cell is cut to the passes another cell shares."""
    folder = Path(folder)
    files = sorted(path for path in folder.glob("rows__*.parquet") if not path.name.startswith("._"))
    if not files:
        raise SystemExit(f"no rows files in {folder}")
    cells: Dict[tuple, Cell] = {}
    for key, group in fc._cell_groups(files).items():
        prior = key[1]
        if prior not in expected_passes:
            raise SystemExit(f"{fc.cell_stem(*key)} in {folder}: no expected pass count for {prior}")
        need = list(range(int(expected_passes[prior])))
        written = sorted(group["paths"])
        if not set(need) <= set(written):
            raise SystemExit(
                f"{fc.cell_stem(*key)} in {folder}: passes {written} written, {need} expected; the folder is not "
                "complete, so nothing is filled and the digest is unchanged"
            )
        cells[key] = Cell(key, dict(group["settings"]), need, dict(group["paths"]), tuple(sorted(group["code_sha"], key=str)))
    return cells


def _reference_cells(folder: Path, build: dict, projection: str, keying: str, policies: Sequence[str]) -> Dict[str, Cell]:
    """The reference model's out-of-fold cells of one projection and keying, by policy, each over every expected
    pass (``load_complete_cells``); a cell under the other keying is refused, so cells of the two keyings never mix."""
    cells = load_complete_cells(folder, build["max_passes"])
    found: Dict[str, Cell] = {}
    for key, cell in cells.items():
        target_set, prior, decoder, decision, policy = key
        if (target_set, prior, decoder, decision) != (TARGET_SET, build["reference_prior"], build["reference_decoder"], "fixed"):
            continue
        stem = fc.cell_stem(*key)
        found_keying = option(cell.settings, "draw_keying")
        if found_keying != keying:
            raise SystemExit(f"{stem} in {folder}: under {found_keying} draws, where the {keying} cells belong; "
                             "cells of the two keyings are never mixed")
        if option(cell.settings, "temperature_mode") != "out_of_fold":
            raise SystemExit(f"{stem} in {folder}: not under out-of-fold prior temperatures")
        if projection_of(cell.settings, build["character_priors"]) != projection:
            raise SystemExit(f"{stem} in {folder}: not the {projection} projection")
        if policy in policies:
            found[policy] = cell
    missing = [policy for policy in policies if policy not in found]
    if missing:
        raise SystemExit(f"{folder}: no {projection} cell under {keying} draws for policies {missing}")
    return {policy: found[policy] for policy in policies}


def fill_digest(
    digest: dict,
    word_boundary_rows: Optional[Path] = None,
    first_character_rows: Optional[Path] = None,
    word_boundary_keyed_rows: Optional[Path] = None,
    first_character_keyed_rows: Optional[Path] = None,
    pinned: Optional[dict] = None,
) -> dict:
    """Add the pending blocks that the given folders allow: stream draws (no correction and immediate
    correction) and keyed draws (immediate correction), under each projection. A folder given to an earlier fill is read
    again from where that fill recorded it, after a check of its SHA-256. Every cell of a folder must hold all
    the expected passes, or the fill is refused and the digest left as it was. The no-correction contrast is built
    from the stream pair only and the immediate-correction contrast from the keyed pair only. Every other value
    of the digest is kept as it is, and an input whose SHA-256 changed since it was recorded is refused."""
    if not digest.get("pending"):
        raise SystemExit("nothing is pending in this digest")
    given = {"word_boundary": word_boundary_rows, "first_character": first_character_rows,
             "word_boundary_keyed": word_boundary_keyed_rows, "first_character_keyed": first_character_keyed_rows}
    if all(folder is None for folder in given.values()):
        raise SystemExit("give at least one of the four rows folders")
    build = digest["build"]
    prior, decoder = build["reference_prior"], build["reference_decoder"]
    keyed_policies = build.get("keyed_policies", list(KEYED_POLICIES))
    contrast_keying = build.get("contrast_keying", dict(CONTRAST_KEYING))
    pending = {tuple(entry["path"]): entry for entry in digest["pending"]}
    inputs = Inputs()
    values: Dict[tuple, object] = {}

    def wanted(*path) -> bool:
        return tuple(path) in pending

    def unchanged_since_build(paths: Iterable[Path]) -> None:
        for path in paths:
            recorded = digest["inputs_sha256"].get(_name(path))
            if recorded is None or recorded != sha256_file(path):
                raise SystemExit(f"{_name(path)}: its SHA-256 is not the one this digest was built from")

    folders: Dict[str, Optional[Path]] = {}
    cells: Dict[str, Optional[Dict[str, Cell]]] = {}
    for name, (projection, keying, _, _) in FOLDERS.items():
        folder, earlier = given[name], False
        if folder is None:
            recorded = [entry.get(f"{name}_rows") for entry in digest.get("fills") or [] if entry.get(f"{name}_rows")]
            if not recorded:
                folders[name], cells[name] = None, None
                continue
            folder, earlier = _resolve(recorded[-1]), True
        policies = build["reference_policies"] if keying == "stream" else keyed_policies
        folders[name] = Path(folder)
        cells[name] = _reference_cells(Path(folder), build, projection, keying, policies)
        if earlier:
            unchanged_since_build(path for cell in cells[name].values() for path in cell.files)

    for name, (projection, _, block, _) in FOLDERS.items():
        for policy, cell in (cells[name] or {}).items():
            if not wanted(block, prior, projection, decoder, policy):
                continue
            rows = cell.read()
            inputs.add(cell.files)
            values[(block, prior, projection, decoder, policy)] = cell_entry(cell, projection, rows)
            values[("non_relabelled", block, prior, projection, decoder, policy)] = labelled_non_relabelled(cell, projection, rows)
    word_boundary, first_character = cells["word_boundary"], cells["first_character"]
    if word_boundary and wanted("backspace_sensitivity", prior, decoder):
        immediate = word_boundary.get("immediate")
        if immediate is not None:
            values[("backspace_sensitivity", prior, decoder)] = backspace_block(immediate, None, "word_boundary")
    if first_character and any(wanted("strict_minus_stored", prior, "first_character", decoder, p) for p in first_character):
        stored = load_cells(_resolve(build["stored_rows"]), build["max_passes"])
        for policy, cell in first_character.items():
            key = (TARGET_SET, prior, decoder, "fixed", policy)
            if key not in stored:
                raise SystemExit(f"no stored cell {fc.cell_stem(*key)} to compare the first-character cell with")
            unchanged_since_build(stored[key].files)
            values[("strict_minus_stored", prior, "first_character", decoder, policy)] = strict_minus_stored(
                cell, stored[key], "first_character")
    for policy, keying in contrast_keying.items():
        if not wanted("projection_contrast", policy):
            continue
        suffix = "" if keying == "stream" else "_keyed"
        pair = (cells[f"word_boundary{suffix}"], cells[f"first_character{suffix}"])
        if not all(pair) or any(policy not in by_policy for by_policy in pair):
            continue
        minuend, subtrahend = pair[0][policy], pair[1][policy]
        inputs.add([path for cell in (minuend, subtrahend) for path in cell.files])
        contrast, pairing = projection_contrast(minuend, subtrahend, keying=keying)
        values[("projection_contrast", policy)] = contrast
        values[("projection_pairing", policy)] = pairing
    if not values:
        raise SystemExit("these folders fill no pending path")

    stray = [path for path in values if path not in pending]
    if stray:
        raise SystemExit(f"not pending, so not filled again: {[list(path) for path in stray]}")
    result = copy.deepcopy(digest)
    for path, value in values.items():
        _put(result, path, _plain(value))
    result["pending"] = [entry for path, entry in pending.items() if path not in values]
    for name, sha in inputs.sha.items():
        recorded = result["inputs_sha256"].get(name)
        if recorded is not None and recorded != sha:
            raise SystemExit(f"{name}: SHA-256 {sha} against {recorded} when the digest was built")
        result["inputs_sha256"][name] = sha
    result["inputs_sha256"] = dict(sorted(result["inputs_sha256"].items()))
    result["fills"] = list(result.get("fills") or []) + [{
        "filled": [list(path) for path in values],
        **{f"{name}_rows": (_name(folder) if folder is not None else None) for name, folder in folders.items()},
        **code_provenance(),
        "environment": environment(),
        "pinned_environment": pinned,
        "created": fc.now_eastern(),
        "inputs_sha256": dict(sorted(inputs.sha.items())),
    }]
    # every value outside the filled paths is the one the digest held
    masked_before, masked_after = copy.deepcopy(digest), copy.deepcopy(result)
    for tree in (masked_before, masked_after):
        for key in BOOKKEEPING:
            tree.pop(key, None)
        for path in values:
            _put(tree, path, "<filled>")
    if masked_before != masked_after:
        raise SystemExit("filling the pending blocks would change another value of the digest")
    return _plain(result)


def write_digest(digest: dict, path: Path, copy_to: Optional[Path]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(digest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)
    if copy_to is not None and Path(copy_to).resolve() != path.resolve():
        Path(copy_to).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, copy_to)


# ---------------------------------------------------------------- command line


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="build the digest from the rows available")
    build.add_argument("--stored-digest", type=Path, default=PROJECT / "results" / "digests" / "free_composition_digest.json")
    build.add_argument("--stored-rows", type=Path, default=PROJECT / "output" / "free_composition" / "cells")
    build.add_argument("--strict-rows", type=Path, default=PROJECT / "output" / "free_composition" / "strict_5gram" / "strict")
    build.add_argument("--backspace-rows", type=Path, default=PROJECT / "output" / "free_composition" / "strict_5gram" / "backspace")
    build.add_argument("--latency-rows", type=Path, action="append", default=None,
                       help="rows folders whose reference-model files give the scoring time (repeatable)")
    build.add_argument("--strict-random-strings-rows", type=Path, default=None,
                       help="the 5-gram random-string cells under out-of-fold prior temperatures")
    build.add_argument("--compare-to", type=Path, default=None,
                       help="a digest whose every value the build must keep (refused otherwise)")
    fill = commands.add_parser("fill", help="add the pending blocks of a written digest")
    for sub in (build, fill):
        sub.add_argument("--word-boundary-rows", type=Path, default=None, help="rows folder, word-boundary projection, stream draws")
        sub.add_argument("--first-character-rows", type=Path, default=None, help="rows folder, first-character projection, stream draws")
        sub.add_argument("--word-boundary-keyed-rows", type=Path, default=None, help="rows folder, word-boundary projection, keyed draws")
        sub.add_argument("--first-character-keyed-rows", type=Path, default=None, help="rows folder, first-character projection, keyed draws")
        sub.add_argument("--digest", type=Path, default=DEFAULT_DIGEST)
        sub.add_argument("--copy-to", type=Path, default=DEFAULT_COPY)
        sub.add_argument(OVERRIDE_FLAG, dest="allow_unpinned", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    arguments = build_parser().parse_args(argv)
    pinned = require_pinned_environment(allow=arguments.allow_unpinned)
    if arguments.command == "build":
        latency = arguments.latency_rows or [PROJECT / "output" / "free_composition" / "cells",
                                             PROJECT / "output" / "free_composition" / "cells_secondary"]
        digest = build_digest(
            stored_digest_path=arguments.stored_digest,
            stored_rows=arguments.stored_rows,
            strict_rows=arguments.strict_rows,
            backspace_rows=arguments.backspace_rows,
            latency_rows=latency,
            word_boundary_rows=arguments.word_boundary_rows,
            first_character_rows=arguments.first_character_rows,
            word_boundary_keyed_rows=arguments.word_boundary_keyed_rows,
            first_character_keyed_rows=arguments.first_character_keyed_rows,
            strict_random_strings_rows=arguments.strict_random_strings_rows,
            pinned=pinned,
        )
        if arguments.compare_to is not None:
            refuse_changes(json.loads(Path(arguments.compare_to).read_text(encoding="utf-8")), digest)
            fc.log(f"every value of {arguments.compare_to} is kept")
    else:
        existing = json.loads(Path(arguments.digest).read_text(encoding="utf-8"))
        if existing.get("kind") != KIND:
            raise SystemExit(f"{arguments.digest} is not a conversational replay digest")
        digest = fill_digest(existing, word_boundary_rows=arguments.word_boundary_rows,
                             first_character_rows=arguments.first_character_rows,
                             word_boundary_keyed_rows=arguments.word_boundary_keyed_rows,
                             first_character_keyed_rows=arguments.first_character_keyed_rows, pinned=pinned)
    write_digest(digest, arguments.digest, arguments.copy_to)
    fc.log(f"wrote {arguments.digest} ({len(digest['pending'])} pending paths)")


if __name__ == "__main__":
    main()
