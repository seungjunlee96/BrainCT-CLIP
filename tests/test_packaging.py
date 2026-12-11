"""Packaging, Docker allowlist, and release hygiene invariants."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYPROJECT = ROOT / "pyproject.toml"
REQUIREMENTS = ROOT / "environments" / "requirements.txt"
LOCK = ROOT / "environments" / "requirements-lock.txt"
DOCKERIGNORE = ROOT / ".dockerignore"
DOCKERFILE = ROOT / "environments" / "Dockerfile"


def _pyproject_dependencies() -> list[str]:
    block = re.search(r"^dependencies = \[(.*?)^\]", PYPROJECT.read_text(), re.S | re.M)
    assert block, "pyproject.toml has no dependencies array"
    return re.findall(r'"([^"]+)"', block.group(1))


def _requirements() -> list[str]:
    return [
        line.strip()
        for line in REQUIREMENTS.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]


def test_requirements_matches_pyproject():
    assert _requirements() == _pyproject_dependencies()


def test_every_dependency_is_bounded_above():
    unbounded = [dep for dep in _pyproject_dependencies() if "<" not in dep]
    assert not unbounded, f"unbounded dependencies: {unbounded}"


def test_lock_file_covers_declared_dependencies():
    lock_norm = re.sub(r"[._]", "-", LOCK.read_text().lower())
    missing = [
        spec
        for spec in _pyproject_dependencies()
        if re.sub(r"[._]", "-", re.split(r"[<>=!~\[]", spec)[0].strip().lower())
        not in lock_norm
    ]
    assert not missing, f"declared but absent from lock file: {missing}"


def test_dockerignore_is_a_strict_allowlist():
    patterns = [
        line.strip()
        for line in DOCKERIGNORE.read_text().splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert patterns[0] == "*"
    allowed = {p[1:].rstrip("/") for p in patterns if p.startswith("!")}
    for forbidden in ("data", "experiments", "outputs", ".logs", ".git"):
        assert not any(a == forbidden or a.startswith(forbidden + "/") for a in allowed), (
            forbidden
        )


def test_dockerfile_copied_files_are_in_allowlist():
    patterns = [
        line.strip()
        for line in DOCKERIGNORE.read_text().splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    allowed = {p[1:].rstrip("/") for p in patterns if p.startswith("!")}
    for line in DOCKERFILE.read_text().splitlines():
        if line.startswith("COPY ") and " . ." not in line:
            for source in line.split()[1:-1]:
                assert source in allowed or source.split("/")[0] in allowed, source


def test_readme_assets_exist_and_no_todo_placeholders_remain():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "TODO(" not in readme, "README still contains a TODO placeholder"
    if not (ROOT / "assets").exists() and not (ROOT / ".git").exists():
        # Docker images intentionally exclude README PNGs (.dockerignore).
        return
    for src in re.findall(r'src="(assets/[^"]+)"', readme):
        assert (ROOT / src).is_file(), f"README image missing: {src}"
