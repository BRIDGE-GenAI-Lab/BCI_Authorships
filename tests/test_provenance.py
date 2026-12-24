"""The provenance helper: the commit that produced a digest, whether the files that produced it were
committed, the SHA-256 of each of them, and the software environment."""

import hashlib
import platform
import subprocess
import sys
import types
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from authorship import provenance  # noqa: E402


def _git(root: Path, *arguments: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@example.org", *arguments],
        capture_output=True, text=True, check=True,
    ).stdout.strip()


@pytest.fixture()
def repo(tmp_path, monkeypatch):
    monkeypatch.delenv(provenance.ALLOW_DIRTY_ENV, raising=False)
    (tmp_path / "authorship").mkdir()
    (tmp_path / "scripts").mkdir()
    (tmp_path / "authorship" / "a.py").write_text("A = 1\n")
    (tmp_path / "scripts" / "s.py").write_text("S = 1\n")
    (tmp_path / "scripts" / "other.py").write_text("O = 1\n")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "first")
    return tmp_path


FILES = ["authorship/a.py", "scripts/s.py"]


def test_a_clean_tree_gives_the_head_commit_and_no_dirty_files(repo):
    head = _git(repo, "rev-parse", "HEAD")
    assert provenance.code_sha(repo, FILES) == head
    assert provenance.dirty_code_files(repo, FILES) == []
    record = provenance.code_provenance(repo, FILES)
    assert record["code_sha"] == head
    assert record["code_dirty"] is False
    assert "code_dirty_files" not in record


def test_every_producing_file_is_hashed_with_its_sha256(repo):
    hashes = provenance.code_files_sha256(repo, FILES)
    assert sorted(hashes) == sorted(FILES)
    for name in FILES:
        assert hashes[name] == hashlib.sha256((repo / name).read_bytes()).hexdigest()


def test_an_edited_tracked_file_makes_the_helper_refuse_and_names_the_file(repo):
    (repo / "scripts" / "s.py").write_text("S = 2\n")
    assert provenance.dirty_code_files(repo, FILES) == ["scripts/s.py"]
    with pytest.raises(provenance.DirtyCodeError) as error:
        provenance.code_sha(repo, FILES)
    assert "scripts/s.py" in str(error.value)
    with pytest.raises(provenance.DirtyCodeError):
        provenance.code_provenance(repo, FILES)


def test_an_override_flags_the_digest_instead_of_refusing(repo):
    head = _git(repo, "rev-parse", "HEAD")
    (repo / "scripts" / "s.py").write_text("S = 2\n")
    assert provenance.code_sha(repo, FILES, allow_dirty=True) == head + "-dirty"
    record = provenance.code_provenance(repo, FILES, allow_dirty=True)
    assert record["code_sha"] == head
    assert record["code_dirty"] is True
    assert record["code_dirty_files"] == ["scripts/s.py"]
    # the hash recorded is the hash of the edited file that actually ran
    assert record["code_files_sha256"]["scripts/s.py"] == hashlib.sha256(b"S = 2\n").hexdigest()


def test_the_override_can_come_from_the_environment(repo, monkeypatch):
    (repo / "authorship" / "a.py").write_text("A = 2\n")
    monkeypatch.setenv(provenance.ALLOW_DIRTY_ENV, "1")
    assert provenance.code_provenance(repo, FILES)["code_dirty"] is True
    monkeypatch.setenv(provenance.ALLOW_DIRTY_ENV, "0")
    with pytest.raises(provenance.DirtyCodeError):
        provenance.code_provenance(repo, FILES)


def test_an_edit_to_a_file_that_did_not_produce_the_digest_is_not_dirty(repo):
    (repo / "scripts" / "other.py").write_text("O = 2\n")
    assert provenance.dirty_code_files(repo, FILES) == []
    assert provenance.code_provenance(repo, FILES)["code_dirty"] is False


def test_a_new_untracked_producing_file_counts_as_dirty(repo):
    (repo / "authorship" / "new.py").write_text("N = 1\n")
    assert provenance.dirty_code_files(repo, FILES + ["authorship/new.py"]) == ["authorship/new.py"]


def test_staged_copy_without_git_reports_its_commit_and_an_unknown_state(tmp_path, monkeypatch):
    monkeypatch.delenv(provenance.ALLOW_DIRTY_ENV, raising=False)
    (tmp_path / "authorship").mkdir()
    (tmp_path / "authorship" / "a.py").write_text("A = 1\n")
    (tmp_path / "STAGED_SHA").write_text("0123abcd\n")
    record = provenance.code_provenance(tmp_path, ["authorship/a.py"])
    assert record["code_sha"] == "0123abcd"
    assert record["code_dirty"] is None
    assert record["code_files_sha256"]["authorship/a.py"] == hashlib.sha256(b"A = 1\n").hexdigest()


def test_no_git_and_no_staged_commit_gives_no_sha(tmp_path, monkeypatch):
    monkeypatch.delenv(provenance.ALLOW_DIRTY_ENV, raising=False)
    (tmp_path / "authorship").mkdir()
    (tmp_path / "authorship" / "a.py").write_text("A = 1\n")
    record = provenance.code_provenance(tmp_path, ["authorship/a.py"])
    assert record["code_sha"] is None and record["code_dirty"] is None


def test_loaded_repository_modules_are_the_producing_files(repo, monkeypatch):
    inside = types.ModuleType("fake_inside")
    inside.__file__ = str(repo / "authorship" / "a.py")
    outside = types.ModuleType("fake_outside")
    outside.__file__ = str(Path(platform.__file__))
    sidecar = types.ModuleType("fake_sidecar")
    sidecar.__file__ = str(repo / "authorship" / "._a.py")
    no_file = types.ModuleType("fake_builtin")
    for module in (inside, outside, sidecar, no_file):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    files = provenance.loaded_code_files(repo, extra=["scripts/s.py"])
    assert "authorship/a.py" in files and "scripts/s.py" in files
    assert all(not Path(name).name.startswith("._") for name in files)
    assert all((repo / name).exists() for name in files)


def test_the_environment_record_has_versions_and_no_host_name():
    environment = provenance.environment()
    assert environment["python"] == platform.python_version()
    for package in ("numpy", "pandas", "scipy", "scikit_learn", "statsmodels", "pyarrow"):
        assert environment[package]
    assert environment["machine"] == platform.machine()
    assert platform.node() not in " ".join(str(value) for value in environment.values()) or not platform.node()
    assert "node" not in environment and "interpreter" not in environment


def test_the_environment_record_notes_the_blas_thread_variables(monkeypatch):
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "1")
    monkeypatch.delenv("MKL_NUM_THREADS", raising=False)
    threads = provenance.environment()["threads"]
    assert threads["OPENBLAS_NUM_THREADS"] == "1"
    assert threads["MKL_NUM_THREADS"] is None


# ---------------------------------------------------------------- the pinned-environment guard

PINNED = {"numpy": "2.0.2", "scipy": "1.13.1", "scikit-learn": "1.6.1", "pandas": "2.3.3"}


def test_the_pinned_versions_are_the_ones_the_reported_numbers_come_from():
    assert provenance.PINNED_VERSIONS == PINNED


def test_a_matching_environment_has_no_mismatch_and_passes_the_guard():
    assert provenance.environment_mismatches(installed=dict(PINNED)) == {}
    record = provenance.require_pinned_environment(installed=dict(PINNED))
    assert record == {"pinned": PINNED, "mismatches": {}, "override": False}


def test_a_different_version_is_a_mismatch_and_the_guard_refuses_naming_it():
    installed = dict(PINNED, numpy="2.5.4", **{"scikit-learn": "1.9.1"})
    assert provenance.environment_mismatches(installed=installed) == {
        "numpy": {"pinned": "2.0.2", "installed": "2.5.4"},
        "scikit-learn": {"pinned": "1.6.1", "installed": "1.9.1"},
    }
    with pytest.raises(SystemExit) as error:
        provenance.require_pinned_environment(installed=installed)
    message = str(error.value)
    assert "numpy 2.5.4 (pinned 2.0.2)" in message and "scikit-learn 1.9.1 (pinned 1.6.1)" in message
    assert "--allow-unpinned-environment" in message


def test_a_missing_package_is_a_mismatch():
    installed = {name: version for name, version in PINNED.items() if name != "scipy"}
    assert provenance.environment_mismatches(installed=installed)["scipy"] == {"pinned": "1.13.1", "installed": None}
    with pytest.raises(SystemExit, match="scipy not installed"):
        provenance.require_pinned_environment(installed=installed)


def test_the_override_records_the_mismatch_instead_of_refusing():
    installed = dict(PINNED, pandas="3.0.0")
    record = provenance.require_pinned_environment(allow=True, installed=installed)
    assert record["override"] is True
    assert record["mismatches"] == {"pandas": {"pinned": "2.3.3", "installed": "3.0.0"}}
    # an override that is not needed is not recorded as one
    assert provenance.require_pinned_environment(allow=True, installed=dict(PINNED))["override"] is False


def test_the_installed_versions_are_read_from_the_running_environment_by_default():
    mismatches = provenance.environment_mismatches()
    for package, entry in mismatches.items():
        assert entry["pinned"] == PINNED[package] and entry["installed"] != entry["pinned"]


def test_the_pinned_requirements_file_names_the_same_versions():
    text = (PROJECT / "requirements-pinned.txt").read_text()
    lines = {line.split("==")[0].strip().lower(): line.split("==")[1].split()[0]
             for line in text.splitlines() if "==" in line and not line.lstrip().startswith("#")}
    for package, version in PINNED.items():
        assert lines[package] == version


def test_no_digest_script_records_the_host_name_or_the_interpreter_path():
    """A digest is published with the repository; where it ran is told by the versions and the machine
    type, not by a host name or a path in someone's home folder."""
    for path in sorted((PROJECT / "scripts").glob("*.py")):
        if path.name.startswith("._"):
            continue
        source = path.read_text()
        assert "platform.node()" not in source, path.name
        assert '"interpreter"' not in source, path.name
