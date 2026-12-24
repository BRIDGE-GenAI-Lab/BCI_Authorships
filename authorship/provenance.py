"""Where a digest came from: the commit, the files that ran, and the software environment.

A digest records ``code_sha`` (the commit of the code that produced it), ``code_files_sha256``
(the SHA-256 of every repository file that was loaded to produce it) and ``environment``. A digest
built from a working tree with uncommitted changes to those files would carry a commit that does
not contain the code that ran, so the helper refuses to name a commit in that case. Setting
``ALLOW_DIRTY_CODE=1`` (or passing ``allow_dirty=True``) records the digest as ``code_dirty: true``
with the list of changed files instead; the file hashes then describe the code that actually ran.

On a staged copy (a ``git archive`` of one commit, with its SHA in ``STAGED_SHA`` and no ``.git``),
the commit is read from that file and the state of the tree cannot be checked (``code_dirty: null``);
the file hashes can be compared with the commit's own files.
"""

from __future__ import annotations

import hashlib
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Iterable, Optional, Sequence

PROJECT = Path(__file__).resolve().parents[1]
ALLOW_DIRTY_ENV = "ALLOW_DIRTY_CODE"
CODE_DIRECTORIES = ("authorship", "scripts")
THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS")


# The libraries whose versions the reported numbers depend on (the calibrated frames drift in newer
# releases; see README, "Requirements"). requirements-pinned.txt names the same versions.
PINNED_VERSIONS = {"numpy": "2.0.2", "scipy": "1.13.1", "scikit-learn": "1.6.1", "pandas": "2.3.3"}
OVERRIDE_FLAG = "--allow-unpinned-environment"


class DirtyCodeError(RuntimeError):
    """The files that produced a digest have uncommitted changes."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _relative(project: Path, path: Path) -> Optional[str]:
    try:
        return path.resolve().relative_to(project.resolve()).as_posix()
    except (OSError, ValueError):
        return None


def loaded_code_files(project: Path = PROJECT, extra: Iterable[str] = ()) -> list:
    """Repository files (``authorship/`` and ``scripts/``) of every module loaded in this process, the
    running script, and ``extra`` (paths relative to the project), sorted, as posix paths."""
    found = set()
    for module in list(sys.modules.values()):
        name = getattr(module, "__file__", None)
        if not name or Path(name).name.startswith("._"):
            continue
        relative = _relative(project, Path(name))
        if relative and relative.split("/")[0] in CODE_DIRECTORIES and relative.endswith(".py"):
            found.add(relative)
    for name in extra:
        found.add(Path(name).as_posix())
    return sorted(found)


def head_commit(project: Path = PROJECT) -> Optional[str]:
    """The commit of the code that ran: ``STAGED_SHA`` on a staged copy, else ``git rev-parse HEAD``."""
    staged = project / "STAGED_SHA"
    if staged.exists():
        return staged.read_text().strip()
    try:
        return subprocess.run(
            ["git", "-C", str(project), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def dirty_code_files(project: Path = PROJECT, files: Optional[Sequence[str]] = None) -> Optional[list]:
    """The listed files (default: every loaded repository file) that differ from the committed tree,
    including new untracked ones; ``None`` when git cannot say (a staged copy)."""
    if (project / "STAGED_SHA").exists():
        return None
    files = list(loaded_code_files(project) if files is None else files)
    if not files:
        return []
    try:
        output = subprocess.run(
            ["git", "-C", str(project), "status", "--porcelain", "--untracked-files=all", "--", *files],
            capture_output=True, text=True, check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    changed = set()
    for line in output.splitlines():
        entry = line[3:]
        if " -> " in entry:
            entry = entry.split(" -> ", 1)[1]
        changed.add(entry.strip().strip('"'))
    return sorted(changed)


def _allowed(allow_dirty: Optional[bool]) -> bool:
    if allow_dirty is not None:
        return bool(allow_dirty)
    return os.environ.get(ALLOW_DIRTY_ENV, "") not in ("", "0")


def code_files_sha256(project: Path = PROJECT, files: Optional[Sequence[str]] = None) -> dict:
    """SHA-256 of each producing file (default: every loaded repository file)."""
    names = loaded_code_files(project) if files is None else sorted(set(files))
    return {name: sha256_file(project / name) for name in names if (project / name).is_file()}


def _refuse(dirty: list) -> None:
    raise DirtyCodeError(
        "uncommitted changes in the files that produce this digest: " + ", ".join(dirty)
        + f". Commit them first, or set {ALLOW_DIRTY_ENV}=1 to record the digest as dirty."
    )


def code_sha(project: Path = PROJECT, files: Optional[Sequence[str]] = None,
             allow_dirty: Optional[bool] = None) -> Optional[str]:
    """The commit of the code that ran. Refuses (``DirtyCodeError``) when a file that produced the
    digest has uncommitted changes; with the override the commit is returned with ``-dirty`` appended."""
    sha = head_commit(project)
    dirty = dirty_code_files(project, files)
    if dirty:
        if not _allowed(allow_dirty):
            _refuse(dirty)
        return f"{sha}-dirty"
    return sha


def code_provenance(project: Path = PROJECT, files: Optional[Sequence[str]] = None,
                    allow_dirty: Optional[bool] = None) -> dict:
    """``code_sha``, ``code_dirty`` (False, True, or None when unknown) and ``code_files_sha256`` of the
    files that produced a digest; ``code_dirty_files`` too when the override was used."""
    names = loaded_code_files(project) if files is None else sorted(set(files))
    dirty = dirty_code_files(project, names)
    if dirty and not _allowed(allow_dirty):
        _refuse(dirty)
    record = {
        "code_sha": head_commit(project),
        "code_dirty": None if dirty is None else bool(dirty),
        "code_files_sha256": code_files_sha256(project, names),
    }
    if dirty:
        record["code_dirty_files"] = dirty
    return record


def environment() -> dict:
    """Python and package versions, the machine type and the BLAS thread variables. No host name and no
    interpreter path."""
    from importlib import metadata

    versions = {}
    for key, package in (("numpy", "numpy"), ("pandas", "pandas"), ("scipy", "scipy"),
                         ("scikit_learn", "scikit-learn"), ("statsmodels", "statsmodels"),
                         ("pyarrow", "pyarrow")):
        try:
            versions[key] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[key] = None
    return {
        "python": platform.python_version(),
        **versions,
        "machine": platform.machine(),
        "platform": platform.system(),
        "threads": {name: os.environ.get(name) for name in THREAD_VARIABLES},
    }


def _installed_version(package: str) -> Optional[str]:
    from importlib import metadata

    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def environment_mismatches(installed: Optional[dict] = None, pinned: Optional[dict] = None) -> dict:
    """{package: {"pinned": ..., "installed": ...}} for every pinned library that is missing or has
    another version. ``installed`` ({package: version}) defaults to the running environment."""
    pinned = PINNED_VERSIONS if pinned is None else pinned
    found = {}
    for package, wanted in pinned.items():
        have = _installed_version(package) if installed is None else installed.get(package)
        if have != wanted:
            found[package] = {"pinned": wanted, "installed": have}
    return found


def require_pinned_environment(allow: bool = False, installed: Optional[dict] = None,
                               pinned: Optional[dict] = None) -> dict:
    """Stop (``SystemExit``) unless the numeric libraries are the pinned versions, or ``allow`` is set.
    Returns the record a digest keeps: the pinned versions, the mismatches and whether an override was
    needed."""
    pinned = PINNED_VERSIONS if pinned is None else pinned
    mismatches = environment_mismatches(installed, pinned)
    if mismatches and not allow:
        listed = ", ".join(
            f"{package} {entry['installed']} (pinned {entry['pinned']})" if entry["installed"]
            else f"{package} not installed (pinned {entry['pinned']})"
            for package, entry in mismatches.items()
        )
        raise SystemExit(
            f"this environment is not the pinned one: {listed}. The reported numbers come from the pinned "
            f"versions (requirements-pinned.txt); run there, or give {OVERRIDE_FLAG} to record the run "
            f"as made in another environment."
        )
    return {"pinned": dict(pinned), "mismatches": mismatches, "override": bool(mismatches)}
