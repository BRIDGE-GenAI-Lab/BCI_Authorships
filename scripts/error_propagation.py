"""Paired replay with and without the correction of one known error.

The intervals are computed by summarize_error_propagation.py.
"""
from __future__ import annotations

import hashlib
import math
import numpy as np
import pandas as pd

KEYS = ("participant", "message_id", "position", "attempt")
SOURCE = ("target", "draw_key", "source_relative_path", "source_trial_number", "relabeled")
FEATURE_DIRECTIONS = {"prior_share": 1, "neural_top_p": -1, "neural_margin": -1,
                      "fused_entropy": 1, "disagreement": 1}


def branch_prefixes(baseline: pd.DataFrame, index: int) -> tuple[str, str]:
    """Return emitted-prefix branches, correcting exactly the indexed error."""
    rows = baseline.sort_values("position")
    if rows.duplicated(list(KEYS)).any() or rows[list(KEYS)].isna().any().any():
        raise ValueError("duplicate or missing attempt keys")
    if len(rows[["participant", "message_id"]].drop_duplicates()) != 1:
        raise ValueError("expected exactly one message")
    if rows["position"].tolist() != list(range(len(rows))):
        raise ValueError("positions must be complete and begin at zero")
    if index < 0 or index >= len(rows) - 1:
        raise ValueError("index must leave at least one future character")
    row = rows.iloc[index]
    if row["target"] == row["emitted"] or row["attempt"] != 1:
        raise ValueError("index must be a first-attempt error")
    prefix = "".join(rows.iloc[:index + 1]["emitted"])
    return prefix, prefix[:-1] + row["target"]


def pair_continuations(uncorrected: pd.DataFrame, corrected: pd.DataFrame, *, start: int, end: int) -> pd.DataFrame:
    """Validate matching target positions and recording identities before computing D."""
    for frame in (uncorrected, corrected):
        if "correct" not in frame or frame["correct"].isna().any() or not frame["correct"].map(lambda x: isinstance(x, (bool, np.bool_))).all() or not (frame["correct"] == (frame["emitted"] == frame["target"])).all():
            raise ValueError("invalid or inconsistent correct values")
        if frame[list(KEYS) + list(SOURCE)].isna().any().any():
            raise ValueError("missing pairing values")
        if frame.duplicated(list(KEYS)).any():
            raise ValueError("duplicate attempt keys")
        if len(frame[["participant", "message_id"]].drop_duplicates()) != 1:
            raise ValueError("expected one message")
        if sorted(frame.position.tolist()) != list(range(start, end)):
            raise ValueError("incomplete downstream positions")
    paired = uncorrected.merge(corrected, on=list(KEYS), suffixes=("_u", "_c"), validate="one_to_one")
    if len(paired) != len(uncorrected) or len(paired) != len(corrected):
        raise ValueError("unmatched attempt keys")
    for name in SOURCE:
        if not paired[f"{name}_u"].equals(paired[f"{name}_c"]):
            raise ValueError(f"mismatched {name}")
    paired["downstream_effect"] = (~paired.correct_u.astype(bool)).astype(int) - (~paired.correct_c.astype(bool)).astype(int)
    return paired.sort_values("position").reset_index(drop=True)


def ranked_indices(events: pd.DataFrame, feature: str, budget: float, seed: int) -> list:
    """Return deterministic selected indices using only prospective features."""
    if feature not in FEATURE_DIRECTIONS:
        raise ValueError("feature is not a prospective predictor")
    if not 0 < budget <= 1 or not events.index.is_unique:
        raise ValueError("invalid budget or duplicate dataframe index")
    identity = ["pass_index", "participant", "message_id", "position"]
    if events[identity + [feature]].isna().any().any() or events.duplicated(identity).any():
        raise ValueError("missing or duplicate event identity or score")
    def tie(row):
        key = repr((seed, row["pass_index"], row.get("_original_participant", row["participant"]), row["message_id"], row["position"])).encode()
        return hashlib.sha256(key).hexdigest()
    work = events.copy()
    work["_tie"] = work.apply(tie, axis=1)
    work["_rank"] = FEATURE_DIRECTIONS[feature] * work[feature]
    return work.sort_values(["_rank", "_tie"], ascending=[False, True]).index[:math.ceil(budget * len(work))].tolist()


def simulate_message(participant, message_id, text, bank, prior_fn, *, pass_index,
                     neural_temperature, prior_temperature):
    """Generate baseline and counterfactual continuations using supplied replay inputs.

    The caller supplies the validated model scorer and calibrated temperatures. Each
    returned pair contains the baseline index row and aligned downstream rows.
    """
    from authorship.replay import replay_batch
    args = dict(messages=[(participant, text)], banks={participant: bank}, prior_batch_fn=prior_fn,
                policy="none", rng=np.random.default_rng(0), neural_temperature=neural_temperature,
                prior_temperature=prior_temperature, message_ids=[message_id], draw_keying="keyed",
                pass_index=pass_index, record_prospective=True)
    baseline = replay_batch(**args).sort_values("position").reset_index(drop=True)
    if baseline.position.tolist() != list(range(len(text))):
        raise ValueError("baseline does not cover target message")
    pairs = []
    for index in range(len(text) - 1):
        if baseline.iloc[index].correct:
            continue
        u, c = branch_prefixes(baseline, index)
        old = replay_batch(**args, continuation_prefixes={(participant, message_id): u})
        new = replay_batch(**args, continuation_prefixes={(participant, message_id): c})
        expected = baseline[baseline.position > index].reset_index(drop=True)
        # This also checks target and neural draw identity against the baseline.
        reproduced = pair_continuations(old, expected, start=index + 1, end=len(text))
        if (reproduced.emitted_u != reproduced.emitted_c).any():
            raise ValueError("uncorrected continuation does not reproduce baseline")
        pairs.append((baseline.iloc[index].to_dict(),
                      pair_continuations(old, new, start=index + 1, end=len(text))))
    return baseline, pairs


def ranking_utilities(events: pd.DataFrame, *, roster: pd.DataFrame, budget: float, seed: int, random_replicates: int = 1000) -> dict:
    """Event-budgeted utilities, averaged across passes within participant.

    The caller supplies held-out fold labels; a separate budget is applied within
    each fold. Random policies use the same eligible events and budget.
    """
    if events.empty or events[["fold", "participant", "pass_index", "effect"]].isna().any().any():
        raise ValueError("events must contain folds, participants, passes and outcomes")
    roster = roster[["participant", "pass_index"]].drop_duplicates()
    if roster.empty or roster.isna().any().any():
        raise ValueError("complete participant-pass roster required")
    work = events.reset_index(drop=True).copy()
    if work.groupby("participant").fold.nunique().max() != 1:
        raise ValueError("participants must not span folds")
    if not pd.MultiIndex.from_frame(events[["participant", "pass_index"]]).isin(pd.MultiIndex.from_frame(roster)).all():
        raise ValueError("event participant-pass missing from roster")
    selections = {name: np.zeros(len(work), dtype=float) for name in FEATURE_DIRECTIONS}
    selections["random"] = np.zeros(len(work), dtype=float)
    for _, fold in work.groupby("fold", sort=True):
        for feature in FEATURE_DIRECTIONS:
            selected = ranked_indices(fold, feature, budget, seed)
            selections[feature][selected] = 1
        k = math.ceil(len(fold) * budget)
        selections["random"][fold.index.to_numpy()] = k / len(fold)
    result = {}
    for name, indicator in selections.items():
        contribution = work.assign(_contribution=indicator * work.effect.to_numpy())
        by_pass = contribution.groupby(["participant", "pass_index"])._contribution.sum()
        complete = roster.set_index(["participant", "pass_index"]).join(by_pass.rename("value"))
        result[name] = float(complete.value.fillna(0).groupby(level=0).mean().mean())
    return result


def paired_cluster_bootstrap(events: pd.DataFrame, *, roster: pd.DataFrame, budget: float, seed: int,
                             replicates: int = 2000, random_replicates: int = 1000) -> dict:
    """Resample participants intact, using common draws for all utility contrasts."""
    participants = sorted(roster.participant.unique())
    if not participants or replicates < 1 or random_replicates < 1:
        raise ValueError("bootstrap needs participants and positive replicate counts")
    point = ranking_utilities(events, roster=roster, budget=budget, seed=seed, random_replicates=random_replicates)
    rng = np.random.default_rng(seed)
    distributions = {name: [] for name in point if name != "prior_share"}
    for replicate in range(replicates):
        blocks = []
        roster_blocks = []
        for index, person in enumerate(rng.choice(participants, size=len(participants), replace=True)):
            block = events[events.participant == person].copy()
            block["_original_participant"] = person
            block["participant"] = f"{person}#bootstrap{index}"
            blocks.append(block)
            roster_block = roster[roster.participant == person].copy()
            roster_block["participant"] = f"{person}#bootstrap{index}"
            roster_blocks.append(roster_block)
        sample = pd.concat(blocks, ignore_index=True)
        if sample.empty:
            continue
        utility = ranking_utilities(sample, roster=pd.concat(roster_blocks, ignore_index=True), budget=budget, seed=seed, random_replicates=random_replicates)
        for comparator in distributions:
            distributions[comparator].append(utility["prior_share"] - utility[comparator])
    return {name: {"estimate": point["prior_share"] - point[name],
                   "ci_low": float(np.percentile(values, 2.5)) if values else None,
                   "ci_high": float(np.percentile(values, 97.5)) if values else None,
                   "valid_replicates": len(values), "requested_replicates": replicates}
            for name, values in distributions.items()}


def recover_incomplete_message(path):
    """Discard only uncommitted output for one message; never touch a completed one."""
    done = path.with_suffix(".done")
    if done.exists():
        raise ValueError("cannot recover a completed message")
    for incomplete in path.parent.glob(path.stem + "_*.parquet"):
        incomplete.unlink()
    temporary_marker = done.with_suffix(".done.tmp")
    if temporary_marker.exists():
        temporary_marker.unlink()


def prune_committed_caches(folder, retained):
    """Keep the current committed cache; call only after its marker is durable."""
    for candidate in folder.glob("pass*_message*_cache.parquet"):
        if candidate != retained:
            candidate.unlink()


def main():
    import argparse
    import json
    import sys
    from pathlib import Path

    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Run paired error-propagation replay (raw rows only)")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model", choices=("ngram5_kn", "Qwen/Qwen2.5-32B"), required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-messages", type=int, default=None, help="pilot only; subset of assignment")
    parser.add_argument("--passes", type=int, default=None, help="pilot only; at most the configured pass count")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--seed-cache", type=Path, action="append", default=[])
    args = parser.parse_args()
    sys.path.insert(0, str(project))
    sys.path.insert(0, str(project / "scripts"))
    import free_composition as fc
    from authorship.replay import SelectionBank, PriorCache

    raw = args.config.read_bytes()
    config = json.loads(raw)
    required = {"policy": "none", "decoder": "swlda8", "draw_keying": "keyed", "temperature_mode": "out_of_fold", "horizon": "message_end"}
    if any(config.get(key) != value for key, value in required.items()):
        raise ValueError("unsupported configuration")
    expected_projection = "character" if args.model == "ngram5_kn" else "word_boundary"
    if config["prior_specs"][args.model].get("projection") != expected_projection:
        raise ValueError("unsupported projection")
    if args.model != "ngram5_kn" and config["prior_specs"][args.model].get("revision") != "1818d35814b8319459f4bd55ed1ac8709630f003":
        raise ValueError("unsupported model revision")
    for path, expected in config["inputs_sha256"].items():
        if fc.file_sha256(project / path) != expected:
            raise ValueError(f"input checksum mismatch: {path}")
    passes = args.passes or config["prior_specs"][args.model]["passes"]
    if passes < 1 or passes > config["prior_specs"][args.model]["passes"]:
        raise ValueError("pass count outside the configuration")
    records = fc._read_records(project / "output/intermediate/flash_swlda8.parquet")
    participants = sorted(records[fc.CLUSTER].unique())
    if participants != config["participants"]:
        raise ValueError("participant cohort differs from the configuration")
    targets, _ = fc.load_targets(project / "data/replay_corpora", project / "output/intermediate/selections_swlda8.parquet", ("conversational",))
    assigned = fc.assign("conversational", targets["conversational"], participants, fc.CHARACTERS_PER_PARTICIPANT)
    if fc._assignment_digest(assigned) != config["assignment_sha256"]:
        raise ValueError("assignment hash differs from the configuration")
    if args.max_messages is not None:
        if args.max_messages < 1:
            raise ValueError("max messages must be positive")
        assigned = assigned[:args.max_messages]
    if args.model == "ngram5_kn":
        prior, meta = fc.ngram_prior_batch_fn()
    else:
        prior, meta = fc.reference_prior_batch_fn(args.model, config["prior_specs"][args.model]["revision"], args.device, "float16", word_boundary_aware=True)
    seeded = fc.seed_prior_cache(args.seed_cache, meta) if args.seed_cache else {}
    cache = PriorCache(prior, initial=seeded)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    from authorship.provenance import environment
    code_files = ["scripts/error_propagation.py", "scripts/free_composition.py", "authorship/replay.py", "authorship/priors.py", "authorship/attribution.py", "authorship/flashes.py"]
    manifest = {"code_sha256": {name: fc.file_sha256(project / name) for name in code_files}, "environment": environment(), "config_sha256": hashlib.sha256(raw).hexdigest(), "model": args.model, "prior_meta": meta,
                "seed_caches": {str(path): fc.file_sha256(path) for path in args.seed_cache},
                "messages": len(assigned), "passes": passes, "pilot": args.max_messages is not None or args.passes is not None,
                "note": "raw paired rows only; no inferential digest"}
    manifest_path = args.out_dir / "manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            raise ValueError("existing output manifest differs from requested run")
    elif any(args.out_dir.iterdir()):
        raise FileExistsError("nonempty output directory without matching manifest")
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    done_files = sorted(args.out_dir.glob("pass*_message*.done"))
    if done_files:
        last_checkpoint = json.loads(done_files[-1].read_text())
        cache_path = args.out_dir / last_checkpoint["cache_file"]
        if not cache_path.exists() or fc.file_sha256(cache_path) != last_checkpoint.get("cache_sha256"):
            raise ValueError("latest checkpoint cache checksum mismatch")
        restored = fc.load_prior_cache(cache_path, meta)
        for context, row in restored.items():
            if context in seeded and not np.array_equal(seeded[context], row):
                raise ValueError("checkpoint cache disagrees with seed cache")
        cache = PriorCache(prior, initial={**seeded, **restored})
        prune_committed_caches(args.out_dir, cache_path)
    for pass_index in range(passes):
        for ordinal, (participant, message_id, text) in enumerate(assigned):
            path = args.out_dir / f"pass{pass_index:02d}_message{ordinal:04d}.parquet"
            done = path.with_suffix(".done")
            if done.exists():
                checkpoint = json.loads(done.read_text())
                expected_files = [path.stem + "_baseline.parquet"] + [
                    path.stem + f"_event{i:03d}.parquet" for i in range(checkpoint["eligible"])]
                if sorted(checkpoint["files"]) != sorted(expected_files):
                    raise ValueError(f"checkpoint file list mismatch: {done}")
                for name, digest in checkpoint["files"].items():
                    if not (args.out_dir / name).exists() or fc.file_sha256(args.out_dir / name) != digest:
                        raise ValueError(f"checkpoint checksum mismatch: {name}")
                continue
            # Incomplete files may be remnants of interruption; fail rather than
            # silently overwriting or accepting them.
            # No marker means the message was never committed. Recover by removing
            # only this message's own incomplete artifacts, then replay it.
            recover_incomplete_message(path)
            temporary_marker = done.with_suffix(".done.tmp")
            bank = SelectionBank(records, participant, fc.generator(participant, "conversational", "none", pass_index, "draws"))
            baseline, pairs = simulate_message(participant, message_id, text, bank, cache, pass_index=pass_index,
                  neural_temperature=config["neural_temperatures"][participant],
                  prior_temperature=config["prior_temperature_records"][args.model]["prior"][participant])
            baseline.to_parquet(path.with_name(path.stem + "_baseline.parquet"), index=False)
            for index, (event, paired) in enumerate(pairs):
                paired.insert(0, "index_position", event["position"])
                paired.insert(0, "pass_index", pass_index)
                paired.to_parquet(path.with_name(path.stem + f"_event{index:03d}.parquet"), index=False)
            files = [path.with_name(path.stem + "_baseline.parquet")] + [
                path.with_name(path.stem + f"_event{i:03d}.parquet") for i in range(len(pairs))]
            cache_path = path.with_name(path.stem + "_cache.parquet")
            fc.save_prior_cache(cache_path, cache, meta)
            temporary_marker.write_text(json.dumps({"cache_file": cache_path.name,
                                        "cache_sha256": fc.file_sha256(cache_path), "eligible": len(pairs),
                                        "files": {f.name: fc.file_sha256(f) for f in files}}) + "\n")
            temporary_marker.replace(done)
            prune_committed_caches(args.out_dir, cache_path)
            print(f"pass={pass_index} message={ordinal} eligible={len(pairs)}", flush=True)


if __name__ == "__main__":
    main()
