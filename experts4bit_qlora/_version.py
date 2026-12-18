"""The package version, written in one place: ``pyproject.toml``'s ``[project] version``.

Until 0.58.1, ``__version__`` was a literal in ``__init__.py``, so every release changed the ``experts4bit_qlora/``
tree. A lane box that had installed main's tree was then void, and so was a finished box whose results had not merged
(AGENTS.md section 10). From 0.59.0 the version is read, never written, here, and a release changes only
``pyproject.toml`` (with the changelog and the documents) outside the package tree.

``resolve_version`` answers, in order:

1. **A source tree.** When the imported package sits beside a ``pyproject.toml`` whose ``[project] name`` is this
   distribution (a git checkout, an editable install, an unpacked sdist, a tree on ``PYTHONPATH``), that file's version.
   It describes the code actually imported; the installed metadata may describe another build (an editable install
   made before the bump, or a different version in site-packages shadowed by the tree).
2. **An installed distribution.** ``importlib.metadata.version("experts4bit-qlora")``: what a wheel install reports.
   A wheel carries no ``pyproject.toml`` beside the package, so this is the answer for every user install.
3. **Neither.** ``"0+unknown"``: a valid PEP 440 local version that sorts below every release and is never mistaken
   for one in a receipt.
"""
from __future__ import annotations

import re
from pathlib import Path

DISTRIBUTION = "experts4bit-qlora"
UNKNOWN = "0+unknown"


def _project_table(text: str) -> dict:
    """``[project]`` of a pyproject.toml: tomllib where it exists (3.11+), else the two string keys read by a
    minimal parser (3.10 has no tomllib, and this module may not add a dependency)."""
    try:
        import tomllib
    except ModuleNotFoundError:                     # Python 3.10
        tomllib = None
    if tomllib is not None:
        try:
            return dict(tomllib.loads(text).get("project", {}))
        except tomllib.TOMLDecodeError:
            return {}
    out: dict = {}
    in_project = False
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("["):
            in_project = s == "[project]"
            continue
        m = re.match(r'^(name|version)\s*=\s*"([^"]*)"\s*(#.*)?$', s) if in_project else None
        if m:
            out[m.group(1)] = m.group(2)
    return out


def source_tree_version(pkg_dir: Path) -> str | None:
    """The version of the ``pyproject.toml`` beside ``pkg_dir`` when it is this distribution's, else None."""
    py = pkg_dir.parent / "pyproject.toml"
    try:
        text = py.read_text(encoding="utf-8")
    except OSError:
        return None
    project = _project_table(text)
    name = str(project.get("name", "")).replace("_", "-").lower()
    version = project.get("version")
    if name == DISTRIBUTION and isinstance(version, str) and version:
        return version
    return None


def resolve_version(pkg_dir: Path | None = None, metadata_version=None) -> str:
    """The version this import of the package is (see the module docstring for the order)."""
    pkg_dir = Path(__file__).resolve().parent if pkg_dir is None else Path(pkg_dir)
    found = source_tree_version(pkg_dir)
    if found is not None:
        return found
    if metadata_version is None:
        from importlib.metadata import version as metadata_version
    try:
        return metadata_version(DISTRIBUTION)
    except Exception:                               # PackageNotFoundError, or unreadable metadata
        return UNKNOWN
