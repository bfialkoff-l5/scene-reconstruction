from __future__ import annotations

import ast
from pathlib import Path

FORBIDDEN_MODULES = frozenset(
    {
        "scene_recon.record",
        "scene_recon.poses",
        "scene_recon.geometry.terrain",
        "scene_recon.selection",
        "scene_recon.matching",
        "scene_recon.build",
    }
)


def _imported_modules(tree: ast.AST) -> set[str]:
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                modules.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
    return modules


def _is_forbidden(module_name: str) -> bool:
    return any(
        module_name == forbidden or module_name.startswith(f"{forbidden}.")
        for forbidden in FORBIDDEN_MODULES
    )


def test_calibration_package_has_no_production_imports() -> None:
    package_dir = Path(__file__).resolve().parents[2] / "src" / "scene_recon" / "calibration"
    violations: list[str] = []

    for py_file in sorted(package_dir.rglob("*.py")):
        modules = _imported_modules(ast.parse(py_file.read_text()))
        for module_name in sorted(modules):
            if _is_forbidden(module_name):
                violations.append(f"{py_file.relative_to(package_dir)} imports {module_name}")

    assert violations == []
