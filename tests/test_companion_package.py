"""The EDF and trial helpers in bigp3_als/: complete for this repository, importable on their own, equal to the companion project's."""
import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

from authorship.paths import companion_root

REPO = Path(__file__).resolve().parents[1]
PACKAGE = REPO / "bigp3_als"


def _definitions(path):
    """Top-level names of a module, each with its code without docstring."""
    found = {}
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            if ast.get_docstring(node) is not None:
                node.body = node.body[1:]
            found[node.name] = ast.dump(node)
        elif isinstance(node, ast.Assign):
            found.update({target.id: ast.dump(node.value) for target in node.targets if isinstance(target, ast.Name)})
    return found


def _imported(module_prefix):
    """(file, module, name) for every `from bigp3_als.x import name` of the repository."""
    for folder in ("authorship", "scripts", "tests", "bigp3_als"):
        for path in sorted((REPO / folder).rglob("*.py")):
            if path.name.startswith("._"):
                continue
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith(module_prefix):
                    yield from ((path.relative_to(REPO).as_posix(), node.module, alias.name) for alias in node.names)


def test_every_name_taken_from_the_package_is_defined_in_it():
    wanted = list(_imported("bigp3_als."))
    assert len({name for _, _, name in wanted}) >= 10
    for file, module, name in wanted:
        source = PACKAGE / f"{module.split('.')[1]}.py"
        assert source.is_file(), (file, module)
        assert name in _definitions(source), (file, module, name)


def test_the_decoders_import_with_no_other_project_present(tmp_path):
    libraries = Path(pytest.importorskip("mne").__file__).parents[1]
    code = ("import importlib, sys\n"
            "sys.path[:] = [p for p in sys.path if 'study_bigp3_als_calibration' not in p]\n"
            f"sys.path.insert(0, {str(REPO)!r}); sys.path.append({str(libraries)!r})\n"
            "for m in ('authorship.decoder', 'authorship.neural_posterior', 'authorship.swlda'):\n"
            "    importlib.import_module(m)\n"
            "import bigp3_als.edf, bigp3_als.features, bigp3_als.trials\n"
            "print(bigp3_als.features.__file__)\n")
    env = {**os.environ, "P3X_COMPANION": str(tmp_path / "recordings only")}
    run = subprocess.run([sys.executable, "-I", "-c", code], env=env, capture_output=True, text=True, timeout=300)
    assert run.returncode == 0, run.stderr[-1500:]
    assert Path(run.stdout.strip().splitlines()[-1]).resolve() == (PACKAGE / "features.py").resolve()


@pytest.mark.parametrize("module", ["edf", "features", "trials"])
def test_the_code_equals_that_of_the_companion_project(module):
    other = companion_root() / "src" / "bigp3_als" / f"{module}.py"
    if not other.is_file():
        pytest.skip("companion project not available")
    here, there = _definitions(PACKAGE / f"{module}.py"), _definitions(other)
    assert here and set(here) <= set(there)
    assert {name for name in here if here[name] != there[name]} == set()
