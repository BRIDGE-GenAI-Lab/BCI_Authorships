from scripts.check_digest_reproduces import compare_digests


def test_identical_digests_have_no_mismatch():
    digest = {"a": {"b": 0.9143557487099897, "c": [1, 2]}, "d": "x"}
    assert compare_digests(digest, digest) == []


def test_changed_float_is_reported_with_its_path():
    expected = {"a": {"b": 0.9143557487099897}}
    actual = {"a": {"b": 0.9143557487099898 + 1e-6}}
    assert compare_digests(expected, actual) == ["a.b"]


def test_missing_and_extra_keys_are_reported():
    assert sorted(compare_digests({"a": 1}, {"b": 1})) == ["a", "b"]


def test_list_length_change_is_reported():
    assert compare_digests({"a": [1, 2]}, {"a": [1]}) == ["a"]


def test_provenance_fields_are_skipped_only_when_asked():
    from scripts.check_digest_reproduces import compare_digests, drop_provenance

    old = {"code_sha": "a", "environment": {"python": "3.9.6"}, "created": "t1", "seconds": 5.0,
           "cells": {"x": {"seconds_by_pass": {"0": 1.0}, "value": 0.5}}, "result": {"estimate": 0.25}}
    new = {"code_sha": "b", "code_files_sha256": {"f": "00"}, "code_dirty": False, "environment": {"python": "3.9.6", "pyarrow": "21"},
           "created": "t2", "seconds": 9.0,
           "cells": {"x": {"seconds_by_pass": {"0": 2.0}, "value": 0.5}}, "result": {"estimate": 0.25}}
    old["cells"]["x"]["bootstrap_seconds"], new["cells"]["x"]["bootstrap_seconds"] = 65.5, 66.6
    old["policy_seconds"], new["policy_seconds"] = [5.3, 35.2], [5.4, 35.0]
    assert compare_digests(old, new)  # differs in provenance
    assert compare_digests(drop_provenance(old), drop_provenance(new)) == []
    # a value is never skipped
    changed = {**new, "result": {"estimate": 0.26}}
    assert compare_digests(drop_provenance(old), drop_provenance(changed)) == ["result.estimate"]
    # a value under a key that merely contains a provenance word is still compared
    assert compare_digests(drop_provenance({"seconds_per_flash": 0.25}), drop_provenance({"seconds_per_flash": 0.3})) == [
        "seconds_per_flash"]
