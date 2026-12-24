"""Run the paired oracle-correction replay for an explicit list of (pass, message) units.

`scripts/error_propagation.py` replays every unit in order in one process. Each unit
depends only on its pass index, participant and message (keyed neural draws; the prior
cache only memoizes a deterministic scorer), so units can run in separate processes and
hosts. This driver runs one shard with the same validation, scoring and file format;
`merge` assembles the shards into one checkpoint folder that the summarizer reads, and
checks every unit computed in more than one place for equality.

    plan  --done DIR ... --messages 655 --passes 5 --shards 8 --out-dir UNITS
    run   --config CFG --model ngram5_kn --out-dir DIR --units UNITS/shard00.txt
    merge --source DIR ... --dest DIR --manifest MANIFEST
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
CODE_FILES = ["scripts/error_propagation.py", "scripts/free_composition.py", "authorship/replay.py",
              "authorship/priors.py", "authorship/attribution.py", "authorship/flashes.py"]


def unit_stem(pass_index: int, ordinal: int) -> str:
    return f"pass{pass_index:02d}_message{ordinal:04d}"


def completed_units(folder: Path) -> set:
    """Units with a durable marker whose listed files all exist with matching hashes."""
    units = set()
    for marker in folder.glob("pass*_message*.done"):
        done = json.loads(marker.read_text())
        if all((folder / name).is_file() and sha256(folder / name) == digest for name, digest in done["files"].items()):
            units.add((int(marker.stem[4:6]), int(marker.stem[14:18])))
    return units


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def plan(done_dirs, *, messages: int, passes: int, shards: int, out_dir: Path) -> list:
    """Round-robin the units no folder has completed; each shard keeps its units in order."""
    done = set().union(*(completed_units(d) for d in done_dirs)) if done_dirs else set()
    remaining = [(p, i) for p in range(passes) for i in range(messages) if (p, i) not in done]
    out_dir.mkdir(parents=True, exist_ok=True)
    files = []
    for k in range(shards):
        path = out_dir / f"shard{k:02d}.txt"
        path.write_text("".join(f"{p} {i}\n" for p, i in remaining[k::shards]))
        files.append(path)
    return remaining


def read_units(path: Path) -> list:
    units = [tuple(int(x) for x in line.split()) for line in path.read_text().splitlines() if line.strip()]
    if len(units) != len(set(units)) or units != sorted(units):
        raise ValueError("unit list must be sorted and unique")
    return units


def run(args) -> None:
    sys.path.insert(0, str(PROJECT))
    sys.path.insert(0, str(PROJECT / "scripts"))
    import free_composition as fc
    from authorship.replay import SelectionBank, PriorCache
    from authorship.provenance import environment
    from error_propagation import simulate_message, recover_incomplete_message, prune_committed_caches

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
        if fc.file_sha256(PROJECT / path) != expected:
            raise ValueError(f"input checksum mismatch: {path}")
    passes = config["prior_specs"][args.model]["passes"]
    records = fc._read_records(PROJECT / "output/intermediate/flash_swlda8.parquet")
    participants = sorted(records[fc.CLUSTER].unique())
    if participants != config["participants"]:
        raise ValueError("participant cohort differs from the configuration")
    targets, _ = fc.load_targets(PROJECT / "data/replay_corpora", PROJECT / "output/intermediate/selections_swlda8.parquet", ("conversational",))
    assigned = fc.assign("conversational", targets["conversational"], participants, fc.CHARACTERS_PER_PARTICIPANT)
    if fc._assignment_digest(assigned) != config["assignment_sha256"]:
        raise ValueError("assignment hash differs from the configuration")
    units = read_units(args.units)
    if any(not (0 <= p < passes and 0 <= i < len(assigned)) for p, i in units):
        raise ValueError("unit outside the configured passes or assignment")
    if args.model == "ngram5_kn":
        prior, meta = fc.ngram_prior_batch_fn()
    else:
        prior, meta = fc.reference_prior_batch_fn(args.model, config["prior_specs"][args.model]["revision"], args.device, "float16", word_boundary_aware=True)
    seeded = fc.seed_prior_cache(args.seed_cache, meta) if args.seed_cache else {}
    cache = PriorCache(prior, initial=seeded)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    # Same manifest as the single-process runner, so merged folders can be compared field by field.
    manifest = {"code_sha256": {name: fc.file_sha256(PROJECT / name) for name in CODE_FILES}, "environment": environment(),
                "config_sha256": hashlib.sha256(raw).hexdigest(), "model": args.model, "prior_meta": meta,
                "seed_caches": {str(path): fc.file_sha256(path) for path in args.seed_cache},
                "messages": len(assigned), "passes": passes, "pilot": False,
                "note": "raw paired rows only; no inferential digest"}
    manifest_path = args.out_dir / "manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            raise ValueError("existing output manifest differs from requested run")
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    (args.out_dir / "shard_units.txt").write_text(args.units.read_text())
    finished = completed_units(args.out_dir)
    for pass_index, ordinal in units:
        if (pass_index, ordinal) in finished:
            continue
        participant, message_id, text = assigned[ordinal]
        path = args.out_dir / f"{unit_stem(pass_index, ordinal)}.parquet"
        done = path.with_suffix(".done")
        if done.exists():
            raise ValueError(f"marker with missing or changed files: {done}")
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
    print("shard complete", flush=True)


def same_unit(a: Path, b: Path, stem: str) -> dict:
    """Compare one unit's rows in two folders; returns byte and value agreement."""
    import pandas as pd
    da, db = json.loads((a / f"{stem}.done").read_text()), json.loads((b / f"{stem}.done").read_text())
    if da["eligible"] != db["eligible"] or sorted(da["files"]) != sorted(db["files"]):
        return {"bytes": False, "values": False}
    values = all(pd.read_parquet(a / name).equals(pd.read_parquet(b / name)) for name in da["files"])
    return {"bytes": da["files"] == db["files"], "values": values}


def _without_device(prior_meta: dict) -> dict:
    return {key: value for key, value in prior_meta.items() if key != "device"}


def merge(sources, dest: Path, manifest_path: Path, *, messages: int, passes: int,
          allow_device_change: bool = False) -> dict:
    """Copy each unit once into dest; every unit present in several sources must agree in value.

    A source whose reference prior was scored on another device (and so could not use the canonical
    seed cache) differs from the canonical manifest in ``prior_meta.device`` and ``seed_caches``. Those two
    differences are accepted only with ``allow_device_change`` and are written to shard_provenance.json
    for every source; any other manifest difference, and any unit computed in two places that differs in
    value, still stops the merge.
    """
    canonical = json.loads(manifest_path.read_text())
    for source in sources:
        other = json.loads((source / "manifest.json").read_text())
        for key in canonical:
            if key == "environment" or other[key] == canonical[key]:
                continue
            if allow_device_change and key == "seed_caches":
                continue
            if allow_device_change and key == "prior_meta" and _without_device(other[key]) == _without_device(canonical[key]):
                continue
            raise ValueError(f"{source}: manifest field {key} differs")
    owners = {}
    for source in sources:
        for unit in completed_units(source):
            owners.setdefault(unit, []).append(source)
    grid = {(p, i) for p in range(passes) for i in range(messages)}
    missing = sorted(grid - set(owners))
    if missing:
        raise ValueError(f"{len(missing)} units missing, first {missing[:3]}")
    if set(owners) - grid:
        raise ValueError("units outside the grid")
    overlap = {"units": 0, "bytes_equal": 0, "values_equal": 0}
    for unit, places in owners.items():
        for other in places[1:]:
            result = same_unit(places[0], other, unit_stem(*unit))
            overlap["units"] += 1
            overlap["bytes_equal"] += result["bytes"]
            overlap["values_equal"] += result["values"]
            if not result["values"]:
                raise ValueError(f"unit {unit} differs between {places[0]} and {other}")
    dest.mkdir(parents=True, exist_ok=False)
    last = max(grid)
    for unit in sorted(grid):
        source, stem = owners[unit][0], unit_stem(*unit)
        done = json.loads((source / f"{stem}.done").read_text())
        for name in done["files"]:
            shutil.copy2(source / name, dest / name)
        if unit == last:
            shutil.copy2(source / done["cache_file"], dest / done["cache_file"])
        shutil.copy2(source / f"{stem}.done", dest / f"{stem}.done")
    shutil.copy2(manifest_path, dest / "manifest.json")
    provenance = {"sources": {str(s): {"units": sum(1 for places in owners.values() if places[0] == s),
                                        "environment": json.loads((s / "manifest.json").read_text())["environment"],
                                        "device": json.loads((s / "manifest.json").read_text())["prior_meta"].get("device"),
                                        "seed_caches": json.loads((s / "manifest.json").read_text())["seed_caches"]}
                              for s in sources},
                  "device_change_allowed": allow_device_change,
                  "overlap": overlap}
    (dest / "shard_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return provenance


def main() -> None:
    parser = argparse.ArgumentParser(description="Run, plan or merge (pass, message) unit shards")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--done", type=Path, action="append", default=[])
    p.add_argument("--messages", type=int, required=True)
    p.add_argument("--passes", type=int, required=True)
    p.add_argument("--shards", type=int, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    r = sub.add_parser("run")
    r.add_argument("--config", type=Path, required=True)
    r.add_argument("--model", choices=("ngram5_kn", "Qwen/Qwen2.5-32B"), required=True)
    r.add_argument("--out-dir", type=Path, required=True)
    r.add_argument("--units", type=Path, required=True)
    r.add_argument("--device", default="mps")
    r.add_argument("--seed-cache", type=Path, action="append", default=[])
    m = sub.add_parser("merge")
    m.add_argument("--source", type=Path, action="append", required=True)
    m.add_argument("--dest", type=Path, required=True)
    m.add_argument("--manifest", type=Path, required=True)
    m.add_argument("--messages", type=int, required=True)
    m.add_argument("--passes", type=int, required=True)
    m.add_argument("--allow-device-change", action="store_true",
                   help="accept sources whose prior was scored on another device (prior_meta.device, seed_caches)")
    args = parser.parse_args()
    if args.command == "plan":
        remaining = plan(args.done, messages=args.messages, passes=args.passes, shards=args.shards, out_dir=args.out_dir)
        print(f"{len(remaining)} units in {args.shards} shards")
    elif args.command == "run":
        run(args)
    else:
        print(json.dumps(merge(args.source, args.dest, args.manifest, messages=args.messages, passes=args.passes,
                               allow_device_change=args.allow_device_change), indent=2))


if __name__ == "__main__":
    main()
