"""Tests of the conversational replay digest: the reference model's two projections side by side under
each participant's own out-of-fold prior temperature, the 5-gram under that temperature beside its stored
pooled-temperature cells, and the realism checks (imperfect backspace, non-relabelled emissions,
contexts ending in a space, scoring time per context)."""

from __future__ import annotations

import copy
import dataclasses
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from authorship.flashes import pack_membership
from authorship.grid import SYMBOLS, symbol_index

PROJECT = Path(__file__).resolve().parents[1]
N = len(SYMBOLS)
CLUSTER = "study_participant_id"
SOURCE = ["source_relative_path", "source_trial_number", "relabeled"]
PARTICIPANTS = [f"StudyB:B_0{k}" for k in range(1, 6)]
OWN_T = {"StudyB:B_01": 0.5, "StudyB:B_02": 0.8, "StudyB:B_03": 1.3, "StudyB:B_04": 2.0, "StudyB:B_05": 0.8}
REFERENCE, CHARACTER, DECODER = "toy_prior", "toy_char", "toy"
STORED_DIGEST = PROJECT / "results" / "digests" / "free_composition_digest.json"
STORED_ROWS = PROJECT / "output" / "free_composition" / "cells"
REAL_REFERENCE = "Qwen/Qwen2.5-32B"


def _cr():
    from scripts import conversational_replay

    return conversational_replay


# ---------------------------------------------------------------- synthetic cohort and priors


def _flashes(rng, evidence_symbol, n_flashes=36, signal=3.0):
    membership = np.zeros((n_flashes, N), dtype=int)
    for flash in range(n_flashes):
        membership[flash, rng.choice(N, size=6, replace=False)] = 1
    membership[: n_flashes // 6, evidence_symbol] = 1
    scores = rng.normal(0.0, 0.3, n_flashes) + signal * membership[:, evidence_symbol]
    return scores, pack_membership(membership)


def _records(seed=2, signal=0.4):
    """Letters only, as in the archive: no participant has a recorded space, so a space is always
    decided on a single-swap relabel. Two letters also have a recording whose evidence points at Z. The
    evidence is weak enough for the prior to decide some characters."""
    rng = np.random.default_rng(seed)
    specs = []
    for participant in PARTICIPANTS:
        specs += [(participant, letter, None) for letter in "HELOAT"]
        specs += [(participant, letter, "Z") for letter in "HE"]
    rows = []
    for trial, (participant, target, evidence) in enumerate(specs, start=1):
        scores, masks = _flashes(rng, symbol_index(target if evidence is None else evidence), signal=signal)
        rows.append({
            "study": participant.split(":")[0], CLUSTER: participant, "condition": "CB",
            "relative_path": f"{participant}/CB/file.edf", "trial_number": trial, "target_symbol": target,
            "flash_scores": scores, "flash_masks": masks, "artifact_free": np.ones(len(scores), dtype=bool),
        })
    return pd.DataFrame(rows)


def _first_character_prior(contexts):
    """The reference model's stand-in under the first-character projection: after a space it favours
    another space."""
    rows = []
    for context in contexts:
        weights = np.ones(N)
        weights[(len(context) * 7) % N] += 4.0
        weights[symbol_index("E")] += 2.0
        if context.endswith(" "):
            weights[symbol_index(" ")] += 40.0
        rows.append(weights / weights.sum())
    return np.stack(rows)


def _word_boundary_prior(contexts):
    """The same prior read at word boundaries: after a space it favours H and T and all but rules out
    a second space; every other context is scored exactly as under the first-character projection."""
    rows = _first_character_prior(contexts)
    for k, context in enumerate(contexts):
        if context.endswith(" "):
            weights = np.ones(N)
            weights[symbol_index(" ")] = 1e-6
            weights[symbol_index("H")] += 30.0
            weights[symbol_index("T")] += 30.0
            rows[k] = weights / weights.sum()
    return rows


def _character_prior(contexts):
    rows = []
    for context in contexts:
        weights = np.ones(N)
        weights[(len(context) * 5 + 3) % N] += 6.0
        weights[symbol_index("A")] += 1.5
        rows.append(weights / weights.sum())
    return np.stack(rows)


TARGETS = {
    "conversational": [(f"c{k}", text) for k, text in enumerate(["HELLO", "AT THE HALL", "THE HAT", "LATE"] * 5)],
    "rare_names": [(f"name:{k}", text) for k, text in enumerate(["HAL", "THEO", "ELLA", "TOLA", "HATE", "LEAH", "OTTO", "ALE"])],
    "random_strings": [(f"random:{k}", text) for k, text in enumerate(
        ["HLOTAE", "TEAHLO", "OALEHT", "LHTOEA", "ETHALO", "AOTLEH", "HHELTO", "TOLAEE", "LEATOH", "OHTLAE"])],
}


@dataclasses.dataclass
class Toy:
    root: Path
    flash: Path
    stored: Path
    stored_digest: Path
    strict: Path
    backspace: Path
    g2: Path
    g3: Path
    g2k: Path
    g3k: Path
    strict_rs: Path


def _config(fc, toy_root, flash, out_dir, prior, **changes):
    config = fc.RunConfig(
        decoders={DECODER: flash},
        prior_name=prior,
        temperatures={
            "neural": {DECODER: {p: 1.0 + 0.1 * k for k, p in enumerate(PARTICIPANTS)}},
            "prior": {REFERENCE: 1.0, CHARACTER: 1.2},
            "prior_out_of_fold": {REFERENCE: OWN_T, CHARACTER: OWN_T},
        },
        out_dir=out_dir,
        passes=2,
        target_sets=("conversational",),
        policies=("none", "immediate", "p0.8"),
        characters_per_participant=12,
        prior_meta={"prior": prior},
    )
    return dataclasses.replace(config, **changes)


def _build_toy(root: Path) -> Toy:
    fc = _cr().fc
    root.mkdir(parents=True, exist_ok=True)
    flash = root / "flash_toy.parquet"
    _records().to_parquet(flash)
    stored = root / "stored"
    # the stored cells: one pooled prior temperature per prior, stream draws
    fc.run(_config(fc, root, flash, stored, REFERENCE, target_sets=("conversational", "rare_names")),
           targets=TARGETS, prior_batch_fn=_first_character_prior)
    fc.run(_config(fc, root, flash, stored, CHARACTER, target_sets=("conversational", "random_strings")),
           targets=TARGETS, prior_batch_fn=_character_prior)
    stored_digest = root / "free_composition_digest.json"
    fc.write_digest(stored, stored_digest, min_recorded_selections=0)
    # the character prior under each participant's out-of-fold prior temperature, and its imperfect backspace
    strict = root / "strict"
    fc.run(_config(fc, root, flash, strict, CHARACTER, temperature_mode="out_of_fold"),
           targets=TARGETS, prior_batch_fn=_character_prior)
    backspace = root / "backspace"
    fc.run(_config(fc, root, flash, backspace, CHARACTER, temperature_mode="out_of_fold", policies=("immediate",),
                   backspace_success="neural_accuracy"), targets=TARGETS, prior_batch_fn=_character_prior)
    # the reference prior's two projections under out-of-fold temperatures
    g2 = root / "g2"
    fc.run(_config(fc, root, flash, g2, REFERENCE, temperature_mode="out_of_fold", policies=("none", "immediate"),
                   prior_meta={"prior": REFERENCE, "word_boundary_aware": True}),
           targets=TARGETS, prior_batch_fn=_word_boundary_prior)
    g3 = root / "g3"
    fc.run(_config(fc, root, flash, g3, REFERENCE, temperature_mode="out_of_fold", policies=("none", "immediate")),
           targets=TARGETS, prior_batch_fn=_first_character_prior)
    # the same projections' immediate-correction cells under keyed draws
    g2k = root / "g2k"
    fc.run(_config(fc, root, flash, g2k, REFERENCE, temperature_mode="out_of_fold", policies=("immediate",),
                   draw_keying="keyed", prior_meta={"prior": REFERENCE, "word_boundary_aware": True}),
           targets=TARGETS, prior_batch_fn=_word_boundary_prior)
    g3k = root / "g3k"
    fc.run(_config(fc, root, flash, g3k, REFERENCE, temperature_mode="out_of_fold", policies=("immediate",),
                   draw_keying="keyed"), targets=TARGETS, prior_batch_fn=_first_character_prior)
    # the character prior's random-string cells under out-of-fold temperatures
    strict_rs = root / "strict_rs"
    fc.run(_config(fc, root, flash, strict_rs, CHARACTER, temperature_mode="out_of_fold", target_sets=("random_strings",),
                   policies=("none", "immediate")), targets=TARGETS, prior_batch_fn=_character_prior)
    return Toy(root, flash, stored, stored_digest, strict, backspace, g2, g3, g2k, g3k, strict_rs)


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    return _build_toy(tmp_path_factory.mktemp("toy"))


@pytest.fixture(scope="module")
def base_digest(toy):
    """The digest built without the reference model's out-of-fold folders (every one of them pending)."""
    return _cr().build_digest(**_build_arguments(toy))


def _build_arguments(toy: Toy, **changes):
    arguments = dict(
        stored_digest_path=toy.stored_digest,
        stored_rows=toy.stored,
        strict_rows=toy.strict,
        backspace_rows=toy.backspace,
        latency_rows=(toy.stored,),
        reference_prior=REFERENCE,
        reference_decoder=DECODER,
        character_priors=(CHARACTER,),
        space_cells=(("rare_names", ("none", "immediate", "p0.8")), ("conversational", ("p0.8",))),
    )
    arguments.update(changes)
    return arguments


def _key(policy, prior=REFERENCE, target_set="conversational"):
    return (target_set, prior, DECODER, "fixed", policy)


def _participant_mean(rows, column):
    return rows[column].astype(float).groupby(rows["participant"]).mean()


# ---------------------------------------------------------------- the three named tests


def test_projection_contrast_is_paired_by_draw(toy):
    cr = _cr()
    word_boundary = cr.load_cells(toy.g2)[_key("immediate")]
    first_character = cr.load_cells(toy.g3)[_key("immediate")]
    contrast, pairing = cr.projection_contrast(word_boundary, first_character)
    a, b = word_boundary.read(), first_character.read()
    # the projection changed some decisions after a space, so the two cells differ ...
    assert not a["emitted"].reset_index(drop=True).equals(b["emitted"].reset_index(drop=True))
    # ... and the contrast is each participant's word-boundary value minus its first-character value over
    # the same passes, both arms resampled together (one participant bootstrap of the differences)
    difference = _participant_mean(a, "correct") - _participant_mean(b, "correct")
    assert contrast["accuracy"] == cr.fc.participant_bootstrap(difference)
    assert contrast["accuracy"]["estimate"] == pytest.approx(float(difference.mean()), abs=1e-15)
    final_a, final_b = a[a["final"]], b[b["final"]]
    assert contrast["delivered_accuracy"] == cr.fc.participant_bootstrap(
        _participant_mean(final_a, "correct") - _participant_mean(final_b, "correct"))
    # the metric set is the free-composition contrast set, plus delivered-character accuracy
    assert set(contrast) == set(cr.fc._fixed_participant_values(a)) | {"delivered_accuracy"}
    # the draws are shared: every participant-pass starts from the same recording in both cells
    draws = pairing["draws"]
    assert draws["draw_keying"] == "stream"
    assert draws["first_draw_identical"] == draws["n_participant_passes"] == len(PARTICIPANTS) * 2
    assert 0 < draws["n_same_recording"] <= draws["n_common_attempts"]
    assert pairing["minuend"]["projection"] == "word_boundary"
    assert pairing["subtrahend"]["projection"] == "first_character"
    assert pairing["minuend"]["cap_failures"] == int(a["correction_capped"].sum())
    assert (pairing["minuend"]["draw_keying"], pairing["minuend"]["temperature_mode"]) == ("stream", "out_of_fold")

    # refused: the arms the wrong way round, other passes, other temperatures, or other first draws
    with pytest.raises(SystemExit, match="projection"):
        cr.projection_contrast(first_character, word_boundary)
    with pytest.raises(SystemExit, match="passes"):
        cr.projection_contrast(dataclasses.replace(word_boundary, passes=[0]), first_character)
    pooled = dict(first_character.settings, temperature_mode="pooled")
    with pytest.raises(SystemExit, match="temperature_mode"):
        cr.projection_contrast(word_boundary, dataclasses.replace(first_character, settings=pooled))
    tampered = b.copy()
    first = tampered.groupby(["pass_index", "participant"], sort=False).head(1).index[0]
    tampered.loc[first, "source_trial_number"] = -1
    with pytest.raises(SystemExit, match="first draw"):
        cr.projection_contrast(word_boundary, dataclasses.replace(first_character, frame=tampered))

    # keyed draws: every attempt both cells share is decided on the same recording, or the contrast stops
    keyed_a = cr.load_cells(toy.g2k)[_key("immediate")]
    keyed_b = cr.load_cells(toy.g3k)[_key("immediate")]
    _, keyed_pairing = cr.projection_contrast(keyed_a, keyed_b, keying="keyed")
    assert keyed_pairing["draws"]["draw_keying"] == "keyed"
    assert keyed_pairing["draws"]["n_same_recording"] == keyed_pairing["draws"]["n_common_attempts"] > 0
    assert keyed_pairing["minuend"]["draw_keying"] == keyed_pairing["subtrahend"]["draw_keying"] == "keyed"
    frame, other = keyed_b.read(), keyed_a.read()
    key = ["pass_index", "participant", "message_id", "position", "attempt"]
    shared = frame.reset_index().merge(other[key], on=key)["index"]
    firsts = set(frame.groupby(["pass_index", "participant"], sort=False).head(1).index)
    late = next(index for index in shared if index not in firsts)
    frame.loc[late, "source_trial_number"] = -1
    with pytest.raises(SystemExit, match="keyed"):
        cr.projection_contrast(keyed_a, dataclasses.replace(keyed_b, frame=frame))

    # the keying a contrast asks for: a stream pair is refused where keyed draws are needed, and the reverse,
    # and two cells of different keying never form a pair
    with pytest.raises(SystemExit, match="keyed"):
        cr.projection_contrast(word_boundary, first_character, keying="keyed")
    with pytest.raises(SystemExit, match="stream"):
        cr.projection_contrast(keyed_a, keyed_b, keying="stream")
    with pytest.raises(SystemExit, match="draw_keying"):
        cr.projection_contrast(keyed_a, first_character)

    # without correction every character has one attempt, so stream draws agree at every attempt; a seed
    # that broke after the first draw is refused
    none_a = cr.load_cells(toy.g2)[_key("none")]
    none_b = cr.load_cells(toy.g3)[_key("none")]
    _, none_pairing = cr.projection_contrast(none_a, none_b, keying="stream")
    assert none_pairing["draws"]["n_same_recording"] == none_pairing["draws"]["n_common_attempts"] == len(none_a.read())
    broken = none_b.read()
    later = broken.index[~broken.index.isin(broken.groupby(["pass_index", "participant"], sort=False).head(1).index)][0]
    broken.loc[later, "source_trial_number"] = -1
    with pytest.raises(SystemExit, match="every attempt"):
        cr.projection_contrast(none_a, dataclasses.replace(none_b, frame=broken))


def test_non_relabelled_excludes_spaces(toy):
    cr = _cr()
    rows = cr.load_cells(toy.strict)[_key("immediate", CHARACTER)].read()
    spaces = rows["target"] == " "
    assert spaces.any() and rows.loc[spaces, "relabeled"].all()  # no recorded space: every space is a relabel
    block = cr.non_relabelled(rows)
    kept = rows[~rows["relabeled"]]
    assert block["n_target_spaces"] == 0
    assert block["n_target_spaces_all_rows"] == int(spaces.sum()) > 0
    assert block["n_emissions"] == len(kept) and block["n_emissions_all_rows"] == len(rows)
    assert block["character"]["accuracy"] == cr.fc.participant_bootstrap(_participant_mean(kept, "correct"))
    assert block["character"] == cr.fc.character_by_source(rows)["native"]
    assert block["minus_all_rows"]["accuracy"] == cr.fc.participant_bootstrap(
        _participant_mean(kept, "correct") - _participant_mean(rows, "correct"))
    # a space decided on a recording of its own would be counted, never hidden
    recorded = rows.copy()
    recorded.loc[recorded.index[spaces.to_numpy()][0], "relabeled"] = False
    assert cr.non_relabelled(recorded)["n_target_spaces"] == 1

    if not (STORED_DIGEST.exists() and STORED_ROWS.exists()):
        pytest.skip("stored rows not available")
    stored = json.loads(STORED_DIGEST.read_text())
    cell = cr.load_cells(STORED_ROWS, max_passes={REAL_REFERENCE: 2})[("conversational", REAL_REFERENCE, "swlda8", "fixed", "none")]
    real = cr.non_relabelled(cell.read())
    assert real["n_target_spaces"] == 0 < real["n_target_spaces_all_rows"]
    assert real["character"] == stored["results"]["conversational"][REAL_REFERENCE]["swlda8"]["none"]["character_by_source"]["native"]


def test_unchanged_cells_equal_stored_digest(toy):
    cr = _cr()
    stored = json.loads(toy.stored_digest.read_text())
    block = cr.stored_cells_block(cr.load_cells(toy.stored), stored, character_priors=(CHARACTER,))
    for prior, projection in ((REFERENCE, "first_character"), (CHARACTER, "character")):
        for policy in ("none", "immediate", "p0.8"):
            entry = block[prior][projection][DECODER][policy]
            expected = stored["results"]["conversational"][prior][DECODER][policy]
            assert {key: entry[key] for key in expected} == expected
            assert (entry["temperature_mode"], entry["projection"], entry["draw_keying"]) == ("pooled", projection, "stream")
            assert entry["passes"] == [0, 1]
    # a stored value that the rows do not give is refused, and the refusal names where
    tampered = copy.deepcopy(stored)
    tampered["results"]["conversational"][REFERENCE][DECODER]["none"]["character"]["accuracy"]["estimate"] += 1e-12
    with pytest.raises(SystemExit, match="character.accuracy.estimate"):
        cr.stored_cells_block(cr.load_cells(toy.stored), tampered, character_priors=(CHARACTER,))

    if not (STORED_DIGEST.exists() and STORED_ROWS.exists()):
        pytest.skip("stored rows not available")
    real = json.loads(STORED_DIGEST.read_text())
    cells = cr.load_cells(STORED_ROWS, max_passes={REAL_REFERENCE: 2})
    cell = cells[("conversational", REAL_REFERENCE, "swlda8", "fixed", "immediate")]
    entry = cr.cell_entry(cell, "first_character")
    cr.check_unchanged(entry, real["results"]["conversational"][REAL_REFERENCE]["swlda8"]["immediate"], "stored immediate")
    assert entry["passes"] == real["passes_used"]["fixed"][REAL_REFERENCE]["swlda8"]


# ---------------------------------------------------------------- the digest, its pending blocks and their fill


def _strip_paths(value, paths):
    value = copy.deepcopy(value)
    for path in paths:
        node = value
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = "<filled>"
    return value


BOOKKEEPING = ("pending", "fills", "inputs_sha256")


def test_digest_writes_pending_blocks_and_fill_adds_them_without_changing_the_others(toy, base_digest, tmp_path):
    cr = _cr()
    digest = base_digest
    json.dumps(digest, allow_nan=False)
    entries = {tuple(entry["path"]): entry["waits_for"] for entry in digest["pending"]}
    pending = set(entries)
    assert entries[("cells", REFERENCE, "word_boundary", DECODER, "none")] == "word_boundary"
    assert entries[("cells", REFERENCE, "first_character", DECODER, "immediate")] == "first_character"
    # the keyed immediate-correction cells have places of their own; the immediate contrast waits for them,
    # the no-correction contrast for the stream cells
    assert entries[("keyed_cells", REFERENCE, "word_boundary", DECODER, "immediate")] == "word_boundary_keyed"
    assert entries[("keyed_cells", REFERENCE, "first_character", DECODER, "immediate")] == "first_character_keyed"
    assert entries[("non_relabelled", "keyed_cells", REFERENCE, "first_character", DECODER, "immediate")] == "first_character_keyed"
    assert entries[("projection_contrast", "immediate")] == entries[("projection_pairing", "immediate")] == "word_boundary_keyed and first_character_keyed"
    assert entries[("projection_contrast", "none")] == entries[("projection_pairing", "none")] == "word_boundary and first_character"
    assert entries[("strict_minus_stored", REFERENCE, "first_character", DECODER, "immediate")] == "first_character"
    assert entries[("backspace_sensitivity", REFERENCE, DECODER)] == "word_boundary"
    assert ("keyed_cells", REFERENCE, "word_boundary", DECODER, "none") not in pending
    for path in pending:
        assert cr._get(digest, path) is None
    assert digest["build"]["contrast_keying"] == {"none": "stream", "immediate": "keyed"}
    # what is available now is built: the character prior's strict cells beside the stored ones
    strict = digest["cells"][CHARACTER]["character"][DECODER]["immediate"]
    assert (strict["temperature_mode"], strict["projection"], strict["draw_keying"], strict["passes"]) == (
        "out_of_fold", "character", "stream", [0, 1])
    assert digest["stored_cells"][REFERENCE]["first_character"][DECODER]["p0.8"]["temperature_mode"] == "pooled"
    change = digest["strict_minus_stored"][CHARACTER]["character"][DECODER]["immediate"]
    assert change["contrast"]["accuracy"]["n_participants"] == len(PARTICIPANTS)
    assert set(change["cap_failures"]) == {"out_of_fold", "pooled"}
    assert (change["minuend"]["draw_keying"], change["subtrahend"]["temperature_mode"]) == ("stream", "pooled")
    # every entry carries its labels, the non-relabelled ones their selection too
    relabelled = digest["non_relabelled"]["cells"][CHARACTER]["character"][DECODER]["none"]
    assert relabelled["n_target_spaces"] == 0
    assert (relabelled["temperature_mode"], relabelled["projection"], relabelled["draw_keying"], relabelled["passes"]) == (
        "out_of_fold", "character", "stream", [0, 1])
    assert "selected" in relabelled["selection"]
    assert digest["non_relabelled"]["stored_cells"][REFERENCE]["first_character"][DECODER]["p0.8"]["temperature_mode"] == "pooled"
    assert "selected" in digest["definitions"]["non_relabelled"]
    backspace = digest["backspace_sensitivity"][CHARACTER][DECODER]
    assert backspace["checks"]["derived_equals_run"] is True and backspace["cost_bound"] == "lower"
    assert set(digest["space_ending_contexts"]) == {"rare_names", "conversational"}
    assert digest["space_ending_contexts"]["rare_names"]["none"]["draw_keying"] == "stream"
    assert digest["latency_seconds_per_context"] >= 0  # toy passes can round to 0.0 s
    assert digest["latency_source"]["n_rows_files"] > 0
    for key in ("code_sha", "code_dirty", "code_files_sha256", "environment", "inputs_sha256", "created", "bootstrap"):
        assert key in digest
    assert any(name.endswith("free_composition_digest.json") for name in digest["inputs_sha256"])

    # the keyed pair alone fills the keyed cells and the immediate-correction contrast, paired draw for draw
    keyed = cr.fill_digest(digest, word_boundary_keyed_rows=toy.g2k, first_character_keyed_rows=toy.g3k)
    cell = keyed["keyed_cells"][REFERENCE]["word_boundary"][DECODER]["immediate"]
    assert (cell["draw_keying"], cell["projection"], cell["temperature_mode"]) == ("keyed", "word_boundary", "out_of_fold")
    draws = keyed["projection_pairing"]["immediate"]["draws"]
    assert draws["draw_keying"] == "keyed" and draws["n_same_recording"] == draws["n_common_attempts"]
    keyed_a = cr.load_cells(toy.g2k)[_key("immediate")].read()
    keyed_b = cr.load_cells(toy.g3k)[_key("immediate")].read()
    assert keyed["projection_contrast"]["immediate"]["accuracy"] == cr.fc.participant_bootstrap(
        _participant_mean(keyed_a, "correct") - _participant_mean(keyed_b, "correct"))
    assert ("projection_contrast", "none") in {tuple(entry["path"]) for entry in keyed["pending"]}
    assert keyed["cells"][REFERENCE]["word_boundary"][DECODER]["immediate"] is None
    # then the stream pair, one folder at a time: the no-correction contrast comes from it
    half = cr.fill_digest(keyed, word_boundary_rows=toy.g2)
    still = {tuple(entry["path"]) for entry in half["pending"]}
    assert ("projection_contrast", "none") in still and ("cells", REFERENCE, "word_boundary", DECODER, "none") not in still
    assert half["cells"][REFERENCE]["word_boundary"][DECODER]["none"]["projection"] == "word_boundary"
    filled = cr.fill_digest(half, first_character_rows=toy.g3)
    assert filled["pending"] == []
    assert filled["projection_pairing"]["none"]["draws"]["draw_keying"] == "stream"
    assert filled["projection_pairing"]["none"]["draws"]["first_draw_identical"] == len(PARTICIPANTS) * 2
    assert filled["projection_contrast"]["immediate"] == keyed["projection_contrast"]["immediate"]
    assert filled["strict_minus_stored"][REFERENCE]["first_character"][DECODER]["none"]["contrast"]["accuracy"] is not None
    assert len(filled["fills"]) == 3
    # every value the build wrote is kept as it was
    before = {key: value for key, value in digest.items() if key not in BOOKKEEPING}
    after = {key: value for key, value in filled.items() if key not in BOOKKEEPING}
    assert _strip_paths(before, pending) == _strip_paths(after, pending)
    for name, sha in digest["inputs_sha256"].items():
        assert filled["inputs_sha256"][name] == sha
    # one build with all four folders gives the same blocks as a build and its fills
    whole = cr.build_digest(**_build_arguments(toy, word_boundary_rows=toy.g2, first_character_rows=toy.g3,
                                               word_boundary_keyed_rows=toy.g2k, first_character_keyed_rows=toy.g3k))
    for key in ("cells", "keyed_cells", "projection_contrast", "projection_pairing", "strict_minus_stored", "non_relabelled",
                "backspace_sensitivity", "stored_cells", "space_ending_contexts"):
        assert whole[key] == filled[key], key
    # nothing left to fill: refused
    with pytest.raises(SystemExit, match="pending"):
        cr.fill_digest(filled, word_boundary_rows=toy.g2)

    # a stored input that changed since the build is refused
    moved = tmp_path / "stored"
    shutil.copytree(toy.stored, moved)
    digest_moved = cr.build_digest(**_build_arguments(toy, stored_rows=moved))
    name = "rows__conversational__toy_prior__toy__fixed__none__pass00.parquet"
    frame = pd.read_parquet(moved / name)
    settings = cr.fc.read_settings(moved / name)
    frame.loc[0, "prior_share"] = 0.123
    cr.fc._write_rows(moved / name, frame, settings)
    with pytest.raises(SystemExit, match="SHA-256"):
        cr.fill_digest(digest_moved, first_character_rows=toy.g3)


def test_fill_refuses_a_projection_contrast_from_mismatched_keying(toy, base_digest):
    cr = _cr()
    # a stream folder given where the keyed cells belong, or a keyed folder where the stream cells belong
    with pytest.raises(SystemExit, match="stream draws, where the keyed cells belong; cells of the two keyings are never mixed"):
        cr.fill_digest(base_digest, word_boundary_keyed_rows=toy.g2, first_character_keyed_rows=toy.g3k)
    with pytest.raises(SystemExit, match="stream draws, where the keyed cells belong; cells of the two keyings are never mixed"):
        cr.fill_digest(base_digest, word_boundary_keyed_rows=toy.g2k, first_character_keyed_rows=toy.g3)
    with pytest.raises(SystemExit, match="keyed draws, where the stream cells belong; cells of the two keyings are never mixed"):
        cr.fill_digest(base_digest, word_boundary_rows=toy.g2k)
    with pytest.raises(SystemExit, match="keyed draws, where the stream cells belong; cells of the two keyings are never mixed"):
        cr.fill_digest(base_digest, first_character_rows=toy.g3k)
    # each contrast is built from its own keying only: the stream immediate cells never form the immediate
    # contrast, and the keyed cells never form the no-correction one
    stream_only = cr.fill_digest(base_digest, word_boundary_rows=toy.g2, first_character_rows=toy.g3)
    assert stream_only["projection_contrast"]["immediate"] is None
    assert stream_only["projection_pairing"]["none"]["draws"]["draw_keying"] == "stream"
    keyed_only = cr.fill_digest(base_digest, word_boundary_keyed_rows=toy.g2k, first_character_keyed_rows=toy.g3k)
    assert keyed_only["projection_contrast"]["none"] is None
    assert keyed_only["projection_pairing"]["immediate"]["draws"]["draw_keying"] == "keyed"
    # neither fill changed any value outside the paths it filled
    for result in (stream_only, keyed_only):
        filled = [tuple(path) for path in result["fills"][-1]["filled"]]
        before = {key: value for key, value in base_digest.items() if key not in BOOKKEEPING}
        after = {key: value for key, value in result.items() if key not in BOOKKEEPING}
        assert _strip_paths(before, filled) == _strip_paths(after, filled)


def test_random_string_cells_beside_their_stored_cells_and_every_other_value_kept(toy, base_digest):
    cr = _cr()
    digest = cr.build_digest(**_build_arguments(toy, strict_random_strings_rows=toy.strict_rs))
    block = digest["random_strings"]
    stored = json.loads(toy.stored_digest.read_text())
    for policy in ("none", "immediate"):
        # the stored cells, rebuilt from their rows, equal the stored digest's random-string cells
        entry = block["stored_cells"][CHARACTER]["character"][DECODER][policy]
        expected = stored["results"]["random_strings"][CHARACTER][DECODER][policy]
        assert {key: entry[key] for key in expected} == expected
        assert (entry["temperature_mode"], entry["draw_keying"]) == ("pooled", "stream")
        # the out-of-fold cells carry the same metric set and their labels
        strict = block["cells"][CHARACTER]["character"][DECODER][policy]
        assert set(expected) <= set(strict)
        assert (strict["temperature_mode"], strict["projection"], strict["draw_keying"], strict["passes"]) == (
            "out_of_fold", "character", "stream", [0, 1])
        # the change, paired by participant, including the accuracy change from the prior the text cites
        change = block["strict_minus_stored"][CHARACTER]["character"][DECODER][policy]
        a = cr.load_cells(toy.strict_rs)[_key(policy, CHARACTER, "random_strings")].read()
        b = cr.load_cells(toy.stored)[_key(policy, CHARACTER, "random_strings")].read()
        own = _participant_mean(a, "correct") - _participant_mean(a, "neural_correct")
        pooled = _participant_mean(b, "correct") - _participant_mean(b, "neural_correct")
        assert change["contrast"]["accuracy_change_from_prior"] == cr.fc.participant_bootstrap(own - pooled)
        assert change["pairing"]["draws"]["first_draw_identical"] == change["pairing"]["draws"]["n_participant_passes"]
    assert set(block["cells"][CHARACTER]["character"][DECODER]) == {"none", "immediate"}
    assert "random_strings" in digest["definitions"]
    # every value of the digest without the block is kept; a changed or removed value is named
    assert "random_strings" not in base_digest
    assert cr.changed_values(base_digest, digest) == []
    tampered = copy.deepcopy(digest)
    tampered["cells"][CHARACTER]["character"][DECODER]["none"]["character"]["accuracy"]["estimate"] += 1e-12
    path = ("cells", CHARACTER, "character", DECODER, "none", "character", "accuracy", "estimate")
    assert cr.changed_values(digest, tampered) == [path]
    with pytest.raises(SystemExit, match="character.accuracy.estimate"):
        cr.refuse_changes(digest, tampered)
    assert any(found[0] == "random_strings" for found in cr.changed_values(digest, base_digest))
    # a strict folder of another target set is refused
    with pytest.raises(SystemExit, match="random_strings"):
        cr.build_digest(**_build_arguments(toy, strict_random_strings_rows=toy.strict))


def test_fill_refuses_a_folder_with_missing_passes_and_never_cuts_a_complete_cell(toy, base_digest, tmp_path):
    cr = _cr()
    partial = tmp_path / "g2_partial"
    shutil.copytree(toy.g2, partial)
    (partial / "rows__conversational__toy_prior__toy__fixed__immediate__pass01.parquet").unlink()
    before = copy.deepcopy(base_digest)
    with pytest.raises(SystemExit, match="not complete"):
        cr.fill_digest(base_digest, word_boundary_rows=partial)
    assert base_digest == before
    # through the command line, a refused fill leaves the written digest and its copy as they were
    path, copied = tmp_path / "digest.json", tmp_path / "copy.json"
    path.write_text(json.dumps(base_digest, indent=2) + "\n", encoding="utf-8")
    written = path.read_bytes()
    with pytest.raises(SystemExit, match="not complete"):
        cr.main(["fill", "--digest", str(path), "--copy-to", str(copied), "--word-boundary-rows", str(partial)])
    assert path.read_bytes() == written and not copied.exists()
    # the refusal names the incomplete cell; its complete sibling is never cut to the passes the two share
    # (the free-composition loader would cut it to [0])
    with pytest.raises(SystemExit, match="immediate in .*passes \\[0\\] written, \\[0, 1\\] expected"):
        cr.load_complete_cells(partial, {REFERENCE: 2})
    assert cr.load_cells(partial, {REFERENCE: 2})[_key("none")].passes == [0]
    for count in (1, 2):
        loaded = cr.load_complete_cells(toy.g2, {REFERENCE: count})
        assert {cell.passes == list(range(count)) for cell in loaded.values()} == {True}
    complete = cr._reference_cells(toy.g2, base_digest["build"], "word_boundary", "stream", ["none", "immediate"])
    assert sorted(complete["none"].read()["pass_index"].unique()) == [0, 1]
    # a keyed folder missing a pass is refused the same way
    keyed = tmp_path / "g3k_partial"
    shutil.copytree(toy.g3k, keyed)
    (keyed / "rows__conversational__toy_prior__toy__fixed__immediate__pass00.parquet").unlink()
    with pytest.raises(SystemExit, match="not complete"):
        cr.fill_digest(base_digest, word_boundary_keyed_rows=toy.g2k, first_character_keyed_rows=keyed)
    assert base_digest == before


def test_strict_minus_stored_pairs_participants_and_reads_each_own_temperature(toy):
    cr = _cr()
    strict = cr.load_cells(toy.strict)[_key("immediate", CHARACTER)]
    stored = cr.load_cells(toy.stored)[_key("immediate", CHARACTER)]
    change = cr.strict_minus_stored(strict, stored)
    a, b = strict.read(), stored.read()
    assert change["contrast"]["accuracy"] == cr.fc.participant_bootstrap(
        _participant_mean(a, "correct") - _participant_mean(b, "correct"))
    assert change["cap_failures"] == {"out_of_fold": int(a["correction_capped"].sum()), "pooled": int(b["correction_capped"].sum())}
    groups = change["by_own_prior_temperature"]
    assert sorted(groups) == sorted({f"{value:.4f}" for value in OWN_T.values()})
    assert groups[f"{0.8:.4f}"]["n_participants"] == 2
    assert change["pairing"]["draws"]["first_draw_identical"] == change["pairing"]["draws"]["n_participant_passes"]
    # refused: the same temperature mode in both, or other messages
    with pytest.raises(SystemExit, match="temperature"):
        cr.strict_minus_stored(strict, strict)
    other = dict(stored.settings, assignment_sha256="0" * 64)
    with pytest.raises(SystemExit, match="assignment_sha256"):
        cr.strict_minus_stored(strict, dataclasses.replace(stored, settings=other))


def test_backspace_block_derives_the_run_and_charges_each_failure(toy):
    cr = _cr()
    always = cr.load_cells(toy.strict)[_key("immediate", CHARACTER)]
    run = cr.load_cells(toy.backspace)[_key("immediate", CHARACTER)]
    derived = cr.derive_backspace(always)
    pd.testing.assert_frame_equal(derived, run.read())
    block = cr.backspace_block(always, run)
    rows = run.read()
    deleted = rows[rows["deleted"]]
    assert block["n_deletions"] == len(deleted)
    assert block["n_backspace_failures"] == int(rows["backspace_failures"].sum())
    assert (deleted["selections"] == 2 + deleted["backspace_failures"]).all()
    assert block["checks"] == {"derived_equals_run": True, "other_columns_equal_always_cell": True,
                               "selections_equal_two_plus_failures": True}
    assert block["cost_bound"] == "lower" and block["draw_keying"] == "stream"
    messages = cr.fc.message_table(rows)
    assert block["imperfect"]["selections_per_message"] == cr.fc.participant_bootstrap(_participant_mean(messages, "selections"))
    base = cr.fc.message_table(always.read())
    ratio = _participant_mean(messages, "selections").mean() / _participant_mean(base, "selections").mean() - 1.0
    assert block["relative_change"]["selections_per_message"]["estimate"] == pytest.approx(ratio, abs=1e-12)
    accuracy = _participant_mean(rows, "neural_correct")
    assert block["success_probability"]["median"] == pytest.approx(float(accuracy.median()), abs=1e-15)
    assert block["success_probability"]["n_below_one_half"] == int((accuracy < 0.5).sum())
    # derived from the always cell alone (the reference prior has no backspace run): the same block
    assert cr.backspace_block(always, None)["imperfect"] == block["imperfect"]
    # a run that does not equal the derivation is refused
    tampered = rows.copy()
    tampered.loc[deleted.index[0], "backspace_failures"] += 1
    tampered.loc[deleted.index[0], "selections"] += 1
    with pytest.raises(SystemExit, match="backspace"):
        cr.backspace_block(always, dataclasses.replace(run, frame=tampered))


def test_space_ending_contexts_counts_emissions_and_distinct_contexts():
    cr = _cr()
    rows = pd.DataFrame({
        "participant": ["a", "a", "a", "b", "b"],
        "context": ["", "H ", "H ", "HA ", "HAT"],
        "target": ["H", "A", "A", "T", "E"],
    })
    counts = cr.space_ending_counts(rows)
    assert counts == {
        "n_emissions": 5, "n_emissions_context_ending_in_space": 3, "share_of_emissions": 0.6,
        "n_distinct_contexts": 4, "n_distinct_contexts_ending_in_space": 2, "n_target_spaces": 0,
    }


def test_latency_is_seconds_over_contexts_scored_from_the_rows_metadata(toy):
    cr = _cr()
    block = cr.latency_block([toy.stored], REFERENCE)
    files = sorted(path for path in toy.stored.glob("rows__*toy_prior*.parquet"))
    settings = [cr.fc.read_settings(path) for path in files]
    used = [s for s in settings if s["prior_contexts_scored"] > 0]
    seconds = sum(s["seconds"] for s in used)
    contexts = sum(s["prior_contexts_scored"] for s in used)
    assert block["source"]["seconds"] == pytest.approx(seconds) and block["source"]["contexts_scored"] == contexts
    assert block["source"]["n_rows_files"] == len(used)
    assert block["source"]["value"] == pytest.approx(seconds / contexts)
    assert block["value"] == round(seconds / contexts, 3)


