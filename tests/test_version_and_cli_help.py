"""Guards for two defects found by running the stack on a rented RTX 5090.

1. __version__ had drifted to 0.6.3 while the distribution shipped 0.6.4.
   Nothing tested it, so anything logging __version__ into a receipt recorded
   the wrong version -- a provenance bug, not a cosmetic one.

From 0.59.0 the version is written only in pyproject.toml: `experts4bit_qlora/_version.py` reads it at
import, so a release changes no file in the package tree (a tree change voids lane boxes in flight, AGENTS.md
section 10). The tests below hold both halves: the version reported is pyproject's and the metadata's, and no
version literal is back in the package.

2. `python -m experts4bit_qlora.train --help` had no argparse at all, so argv
   was ignored and it fell through into a real run: model load, CUDA init and
   32 inductor compile workers. ~10 min and 6.2 GB of VRAM to learn there is
   no such flag. --help must answer without LOADING A MODEL or initialising
   CUDA. (It still imports torch/bitsandbytes: the package __init__ is eager.
   That costs seconds, not minutes, and is out of scope here.)
"""
import subprocess
import sys


def test_version_matches_distribution_metadata():
    import importlib.metadata as md
    import experts4bit_qlora
    assert experts4bit_qlora.__version__ == md.version("experts4bit-qlora")


def test_help_exits_without_loading_a_model():
    for mod in ("experts4bit_qlora.train", "experts4bit_qlora.infer"):
        import os
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
        r = subprocess.run([sys.executable, "-m", mod, "--help"],
                           capture_output=True, text=True, timeout=300, env=env)
        assert r.returncode == 0, f"{mod} --help rc={r.returncode}: {r.stderr[-400:]}"
        assert "ENVIRONMENT VARIABLE" in r.stdout, f"{mod} --help printed no usage"
        # the tell-tale of the old behaviour: a real run logs the load line
        assert "streaming 4-bit loader" not in r.stdout, f"{mod} --help still loads a model"


def test_changelog_documents_the_released_version():
    """The shipped `__version__` must have its own CHANGELOG section.

    0.14.0 and 0.15.0 both shipped with no entry — the changelog stopped at 0.13.0
    and nothing complained, so the release notes silently described a two-versions-old
    package. Unreleased work is one file per change in `changelog.d/` until the release
    writes it into its section (`scripts/changelog_fragments.py --release`); bumping
    the version without giving it a section fails here instead of at publish time.
    """
    import pathlib
    import experts4bit_qlora

    v = experts4bit_qlora.__version__
    text = (pathlib.Path(__file__).resolve().parents[1] / "CHANGELOG.md").read_text()
    heads = [ln.strip() for ln in text.splitlines() if ln.startswith("## ")]
    # Compare the version TOKEN, not a prefix: `startswith("## 0.15.0")` also accepts
    # "## 0.15.0-notaversion", and a version of "0.1" would match "## 0.15.0".
    versions = [h.split()[1] for h in heads if len(h.split()) > 1]
    assert v in versions, (
        f"__version__ is {v} but CHANGELOG.md has no '## {v}' section. Sections "
        f"present: {versions[:5]}. Add the release notes, or keep in-flight work in "
        f"changelog.d/ until the version is bumped."
    )

def test_pyproject_and_package_version_agree():
    """`experts4bit_qlora.__version__` is pyproject.toml's version. Until 0.58.1 these were two literals, and a
    release that bumped one and not the other failed the metadata test only when the package was INSTALLED from
    that tree (release 0.30.0: pyproject said 0.30.0, the package said 0.29.0). Now the package reads pyproject;
    this holds the reading."""
    import pathlib
    import tomllib

    import experts4bit_qlora
    root = pathlib.Path(__file__).resolve().parent.parent
    declared = tomllib.load(open(root / "pyproject.toml", "rb"))["project"]["version"]
    assert experts4bit_qlora.__version__ == declared, (
        f"__version__ {experts4bit_qlora.__version__} != pyproject {declared}")


def test_the_package_tree_carries_no_version_literal():
    """A release must not change `experts4bit_qlora/`: no module assigns `__version__` a literal, and the
    pyproject version string appears nowhere in the package's Python files."""
    import pathlib
    import re
    import tomllib

    root = pathlib.Path(__file__).resolve().parent.parent
    declared = tomllib.load(open(root / "pyproject.toml", "rb"))["project"]["version"]
    literal = re.compile(r"""^\s*__version__\s*(:[^=]*)?=\s*["']""", re.M)
    for py in sorted((root / "experts4bit_qlora").rglob("*.py")):
        text = py.read_text(encoding="utf-8")
        assert not literal.search(text), f"{py.relative_to(root)} assigns __version__ a literal"
        assert f'"{declared}"' not in text and f"'{declared}'" not in text, (
            f"{py.relative_to(root)} carries the release version {declared} as a string")


def test_resolve_version_order(tmp_path):
    """A source tree's pyproject.toml (this distribution's only), then the installed metadata, then 0+unknown."""
    import importlib.metadata as md

    from experts4bit_qlora._version import UNKNOWN, resolve_version

    pkg = tmp_path / "tree" / "experts4bit_qlora"
    pkg.mkdir(parents=True)

    def meta(name):
        assert name == "experts4bit-qlora"
        return "7.7.7"

    def missing(name):
        raise md.PackageNotFoundError(name)

    # no pyproject beside the package (a wheel in site-packages): the metadata, else the non-release value
    assert resolve_version(pkg, meta) == "7.7.7"
    assert resolve_version(pkg, missing) == UNKNOWN == "0+unknown"
    # another project's pyproject beside it is not ours
    (pkg.parent / "pyproject.toml").write_text('[project]\nname = "something-else"\nversion = "1.2.3"\n')
    assert resolve_version(pkg, meta) == "7.7.7"
    # this distribution's pyproject wins over metadata that describes another build
    (pkg.parent / "pyproject.toml").write_text(
        '[build-system]\nrequires = ["setuptools"]\n\n[project]\nname = "experts4bit_qlora"\nversion = "9.9.9"\n')
    assert resolve_version(pkg, meta) == "9.9.9"
    assert resolve_version(pkg, missing) == "9.9.9"
    # an unreadable pyproject falls through to the metadata
    (pkg.parent / "pyproject.toml").write_text("[project\nname = \n")
    assert resolve_version(pkg, meta) == "7.7.7"


def test_the_minimal_pyproject_reader_matches_tomllib():
    """Python 3.10 has no tomllib; the fallback reader must read this repository's pyproject as tomllib does."""
    import pathlib
    import tomllib
    from unittest import mock

    from experts4bit_qlora import _version

    text = (pathlib.Path(__file__).resolve().parent.parent / "pyproject.toml").read_text(encoding="utf-8")
    want = tomllib.loads(text)["project"]
    with mock.patch.dict("sys.modules", {"tomllib": None}):
        got = _version._project_table(text)
    assert got == {"name": want["name"], "version": want["version"]}
