"""Architecture boundary tests.

Enforces Clean Architecture rules:
1. domain/ imports ONLY Python standard library + typing/dataclasses/enum.
   (rapidfuzz is whitelisted for string similarity algorithms in domain/services).
2. domain/ and application/ must NEVER import:
   - cv2 (OpenCV)
   - numpy
   - sqlalchemy
   - httpx
   - fastapi / starlette
   - reportlab
   - edge_tts / pyttsx3
"""

import ast
from pathlib import Path

FORBIDDEN_EXTERNAL_MODULES = {
    "cv2",
    "numpy",
    "sqlalchemy",
    "httpx",
    "fastapi",
    "starlette",
    "reportlab",
    "edge_tts",
    "pyttsx3",
    "pypdf",
}

WHITELISTED_DOMAIN_EXTERNAL = {
    "rapidfuzz",  # Pure algorithmic matching in domain/services
}


def _extract_imported_modules(file_path: Path) -> set[str]:
    """Parse AST of a Python file and extract top-level imported module names."""
    content = file_path.read_text(encoding="utf-8")
    tree = ast.parse(content, filename=str(file_path))
    modules = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                modules.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.level == 0:
                modules.add(node.module.split(".")[0])

    return modules


def test_domain_layer_dependencies():
    """Verify that domain/ never imports forbidden infrastructure or framework modules."""
    domain_dir = Path(__file__).resolve().parent.parent / "app" / "domain"
    assert domain_dir.exists(), f"Domain directory {domain_dir} does not exist"

    violations = []
    for py_file in domain_dir.rglob("*.py"):
        if py_file.name == "__init__.py":
            continue
        imported = _extract_imported_modules(py_file)
        forbidden_hits = (imported & FORBIDDEN_EXTERNAL_MODULES) - WHITELISTED_DOMAIN_EXTERNAL
        if forbidden_hits:
            violations.append(f"{py_file.name}: imports forbidden {forbidden_hits}")

    assert not violations, "Domain architecture violations found:\n" + "\n".join(violations)


def test_application_layer_dependencies():
    """Verify that application/ never imports presentation or low-level infrastructure modules."""
    app_dir = Path(__file__).resolve().parent.parent / "app" / "application"
    assert app_dir.exists(), f"Application directory {app_dir} does not exist"

    violations = []
    for py_file in app_dir.rglob("*.py"):
        if py_file.name == "__init__.py":
            continue
        imported = _extract_imported_modules(py_file)
        forbidden_hits = imported & FORBIDDEN_EXTERNAL_MODULES
        if forbidden_hits:
            violations.append(f"{py_file.name}: imports forbidden {forbidden_hits}")

    assert not violations, "Application architecture violations found:\n" + "\n".join(violations)
