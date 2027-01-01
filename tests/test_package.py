"""Checks that hold at every stage, whatever the package contains."""

import ast
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

ALLOWED = {"adaptfem", "numpy", "scipy"} | sys.stdlib_module_names


def imported_packages(source):
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            yield from (alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            yield node.module.split(".")[0]


def test_installed_package_imports(tmp_path):
    # Isolated mode in an empty directory, so that only an installed package can be found.
    subprocess.run([sys.executable, "-I", "-c", "import adaptfem"], cwd=tmp_path, check=True)


def test_core_imports_only_numpy_and_scipy():
    # Reading the source also finds imports inside functions, which importing the package would miss.
    modules = list(Path(find_spec("adaptfem").origin).parent.rglob("*.py"))
    assert modules
    foreign = {
        (module.name, package)
        for module in modules
        for package in imported_packages(module.read_text())
        if package not in ALLOWED
    }
    assert not foreign
