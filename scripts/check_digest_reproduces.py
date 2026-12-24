"""Compare a freshly regenerated stats digest with the reference one.

Usage: python scripts/check_digest_reproduces.py results/digests/stats_digest.json output/stats_digest.json
       [--ignore-provenance]
Exits 1 and prints every mismatching JSON path if they differ. ``--ignore-provenance`` leaves out the
fields that record where a run happened rather than what it found: the top-level commit, file hashes,
dirty-tree flag, environment, thread settings, worker count, creation time and total run time, and any
``seconds``, ``seconds_by_pass``, ``bootstrap_seconds`` or ``policy_seconds`` entry. Every value is still compared.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path


PROVENANCE_KEYS = ("code_sha", "code_dirty", "code_dirty_files", "code_files_sha256", "environment",
                   "environment_pinned", "blas_threads", "workers", "created", "seconds", "task_seconds_total",
                   "script_sha256")
TIMING_KEYS = ("seconds", "seconds_by_pass", "bootstrap_seconds", "policy_seconds")


def drop_provenance(digest):
    """The digest without its top-level provenance fields and without any timing entry."""
    if not isinstance(digest, dict):
        return digest

    def clean(node):
        if isinstance(node, dict):
            return {key: clean(value) for key, value in node.items() if key not in TIMING_KEYS}
        if isinstance(node, list):
            return [clean(value) for value in node]
        return node

    return clean({key: value for key, value in digest.items() if key not in PROVENANCE_KEYS})


def compare_digests(expected, actual, rtol: float = 1e-12, path: str = "") -> list[str]:
    if isinstance(expected, dict) and isinstance(actual, dict):
        mismatches: list[str] = []
        for key in sorted(set(expected) | set(actual)):
            child = f"{path}.{key}" if path else str(key)
            if key not in expected or key not in actual:
                mismatches.append(child)
            else:
                mismatches.extend(compare_digests(expected[key], actual[key], rtol, child))
        return mismatches
    if isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            return [path]
        mismatches = []
        for index, (left, right) in enumerate(zip(expected, actual)):
            mismatches.extend(compare_digests(left, right, rtol, f"{path}[{index}]"))
        return mismatches
    if isinstance(expected, float) or isinstance(actual, float):
        try:
            if math.isclose(float(expected), float(actual), rel_tol=rtol, abs_tol=1e-15):
                return []
        except (TypeError, ValueError):
            pass
        return [path]
    return [] if expected == actual else [path]


def main() -> None:
    arguments = [a for a in sys.argv[1:] if a != "--ignore-provenance"]
    expected = json.loads(Path(arguments[0]).read_text())
    actual = json.loads(Path(arguments[1]).read_text())
    if "--ignore-provenance" in sys.argv[1:]:
        expected, actual = drop_provenance(expected), drop_provenance(actual)
    mismatches = compare_digests(expected, actual)
    if mismatches:
        print(f"{len(mismatches)} mismatching paths:")
        for item in mismatches[:200]:
            print("  ", item)
        sys.exit(1)
    print("digest reproduces exactly")


if __name__ == "__main__":
    main()
