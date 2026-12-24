"""Synthetic tests for planning and merging (pass, message) unit shards."""
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from propagation_shards import completed_units, merge, plan, read_units, unit_stem  # noqa: E402

MANIFEST = {"code_sha256": {"a": "1"}, "environment": {"platform": "Darwin"}, "config_sha256": "c",
            "model": "ngram5_kn", "prior_meta": {}, "seed_caches": {}, "messages": 2, "passes": 2,
            "pilot": False, "note": "raw paired rows only; no inferential digest"}


def write_unit(folder: Path, unit, *, value=0, events=1):
    folder.mkdir(parents=True, exist_ok=True)
    stem = unit_stem(*unit)
    names = [f"{stem}_baseline.parquet"] + [f"{stem}_event{i:03d}.parquet" for i in range(events)]
    for name in names:
        pd.DataFrame({"position": [0, 1], "value": [value, value]}).to_parquet(folder / name, index=False)
    cache = folder / f"{stem}_cache.parquet"
    pd.DataFrame({"context": ["x"]}).to_parquet(cache, index=False)
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    (folder / f"{stem}.done").write_text(json.dumps({"cache_file": cache.name, "cache_sha256": digest(cache),
                                                     "eligible": events,
                                                     "files": {n: digest(folder / n) for n in names}}))


def write_manifest(folder: Path, **changes):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "manifest.json").write_text(json.dumps({**MANIFEST, **changes}))
    return folder / "manifest.json"


def test_plan_skips_completed_units_and_round_robins(tmp_path):
    done = tmp_path / "done"
    write_unit(done, (0, 0))
    write_unit(done, (1, 1))
    remaining = plan([done], messages=2, passes=2, shards=2, out_dir=tmp_path / "units")
    assert remaining == [(0, 1), (1, 0)]
    assert read_units(tmp_path / "units" / "shard00.txt") == [(0, 1)]
    assert read_units(tmp_path / "units" / "shard01.txt") == [(1, 0)]


def test_unit_with_changed_file_is_not_complete(tmp_path):
    write_unit(tmp_path, (0, 0))
    write_unit(tmp_path, (0, 1))
    pd.DataFrame({"position": [9]}).to_parquet(tmp_path / "pass00_message0001_event000.parquet", index=False)
    assert completed_units(tmp_path) == {(0, 0)}


def test_read_units_rejects_unsorted_or_duplicate(tmp_path):
    path = tmp_path / "u.txt"
    path.write_text("1 0\n0 1\n")
    with pytest.raises(ValueError):
        read_units(path)
    path.write_text("0 1\n0 1\n")
    with pytest.raises(ValueError):
        read_units(path)


def test_merge_copies_each_unit_once_and_checks_overlap(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    canonical = write_manifest(a)
    write_manifest(b, environment={"platform": "Linux"})
    for unit in [(0, 0), (0, 1), (1, 0)]:
        write_unit(a, unit)
    write_unit(b, (1, 0))
    write_unit(b, (1, 1), events=2)
    result = merge([a, b], tmp_path / "dest", canonical, messages=2, passes=2)
    assert result["overlap"] == {"units": 1, "bytes_equal": 1, "values_equal": 1}
    assert completed_units(tmp_path / "dest") == {(0, 0), (0, 1), (1, 0), (1, 1)}
    # The summarizer checks the cache of the last unit only.
    assert (tmp_path / "dest" / "pass01_message0001_cache.parquet").is_file()
    assert not (tmp_path / "dest" / "pass00_message0000_cache.parquet").exists()
    assert json.loads((tmp_path / "dest" / "manifest.json").read_text()) == MANIFEST


def test_merge_rejects_disagreeing_overlap(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    canonical = write_manifest(a)
    write_manifest(b)
    for unit in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        write_unit(a, unit)
    write_unit(b, (1, 1), value=1)
    with pytest.raises(ValueError, match="differs"):
        merge([a, b], tmp_path / "dest", canonical, messages=2, passes=2)


def test_merge_rejects_missing_unit_and_manifest_mismatch(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    canonical = write_manifest(a)
    write_unit(a, (0, 0))
    with pytest.raises(ValueError, match="missing"):
        merge([a], tmp_path / "dest", canonical, messages=2, passes=2)
    write_manifest(b, config_sha256="other")
    with pytest.raises(ValueError, match="config_sha256"):
        merge([a, b], tmp_path / "dest2", canonical, messages=2, passes=2)


META = {"prior": "m", "checkpoint_revision": "r", "device": "mps", "dtype": "float16"}


def test_merge_accepts_another_device_only_when_allowed_and_records_it(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    canonical = write_manifest(a, prior_meta=META, seed_caches={"seed.parquet": "h"})
    write_manifest(b, prior_meta={**META, "device": "cuda"}, seed_caches={})
    for unit in [(0, 0), (0, 1)]:
        write_unit(a, unit)
    for unit in [(1, 0), (1, 1)]:
        write_unit(b, unit)
    with pytest.raises(ValueError, match="prior_meta"):
        merge([a, b], tmp_path / "dest_strict", canonical, messages=2, passes=2)
    result = merge([a, b], tmp_path / "dest", canonical, messages=2, passes=2, allow_device_change=True)
    assert result["device_change_allowed"] is True
    assert {path: source["device"] for path, source in result["sources"].items()} == {str(a): "mps", str(b): "cuda"}
    assert result["sources"][str(a)]["seed_caches"] == {"seed.parquet": "h"}
    assert result["sources"][str(b)]["seed_caches"] == {}
    assert result["sources"][str(a)]["units"] == 2 and result["sources"][str(b)]["units"] == 2
    assert completed_units(tmp_path / "dest") == {(0, 0), (0, 1), (1, 0), (1, 1)}
    # The merged folder keeps the canonical manifest; the per-source devices live in shard_provenance.json.
    assert json.loads((tmp_path / "dest" / "manifest.json").read_text())["prior_meta"]["device"] == "mps"
    assert json.loads((tmp_path / "dest" / "shard_provenance.json").read_text())["device_change_allowed"] is True


def test_device_allowance_does_not_cover_other_manifest_differences(tmp_path):
    a, b, c = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    canonical = write_manifest(a, prior_meta=META)
    for unit in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        write_unit(a, unit)
    write_manifest(b, prior_meta={**META, "device": "cuda", "checkpoint_revision": "other"})
    with pytest.raises(ValueError, match="prior_meta"):
        merge([a, b], tmp_path / "dest_b", canonical, messages=2, passes=2, allow_device_change=True)
    write_manifest(c, prior_meta={**META, "device": "cuda"}, config_sha256="other")
    with pytest.raises(ValueError, match="config_sha256"):
        merge([a, c], tmp_path / "dest_c", canonical, messages=2, passes=2, allow_device_change=True)
