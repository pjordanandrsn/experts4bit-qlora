"""``manifest_guard.holds``: a later keyword with a default passes; any change to what the lane guarded fails."""
import hashlib
import pathlib

import pytest
from manifest_guard import holds, sha_as_registered

GUARD = "def step(model, batches, handles=None, group=1):"


@pytest.mark.parametrize("line", [
    GUARD, "def step(model, batches, handles=None, group=1, routes=1):", "def step(model, batches, handles=None, group=1, routes=1, mode='a'):"])
def test_the_same_line_or_a_later_keyword_with_a_default_holds(line):
    assert holds(GUARD, f"import x\n\n\n{line}\n    pass\n")


@pytest.mark.parametrize("line", [
    "def step(model, batches, handles=None, group=10):",                   # another default that starts the same
    "def step(model, batches, handles=None, group=2, routes=1):",          # another default
    "def step(model, batches, group=1, routes=1):",                        # one removed
    "def step(model, batches, handles=None, groups=1, routes=1):",         # one renamed
    "def step(model, batches, handles=None, routes=1, group=1):",          # a new one before a guarded one
    "def step(model, batches, handles=None, group=1, routes):",            # a new one without a default
    "def other_step(model, batches, handles=None, group=1, routes=1):",
    "def step(model, batches, handles=None, group=1, routes=1)"])
def test_any_other_change_does_not(line):
    assert not holds(GUARD, f"import x\n\n\n{line}\n    pass\n")


def test_a_pattern_that_is_no_def_line_is_plain_text():
    assert holds("LICENSED = 1.03", "S_LICENSED = 1.03, 1.01") and not holds("LICENSED = 1.03", "LICENSED = 1.02")
    assert not holds("call(a, b):", "call(a, b, c=1):")


NOW = (b"import xnf_reduce  # noqa: E402\nfrom manifest_guard import holds  # noqa: E402\n\n"
       b'        assert g["repo"] == "e4b" and holds(g["pattern"], _read(g["path"])), g\n')
THEN = b'import xnf_reduce  # noqa: E402\n\n        assert g["repo"] == "e4b" and g["pattern"] in _read(g["path"]), g\n'


def test_a_kit_test_hashes_to_its_registered_bytes_and_any_other_change_shows(tmp_path):
    def sha(data):
        (tmp_path / "f.py").write_bytes(data)
        return sha_as_registered(tmp_path / "f.py")
    want = hashlib.sha256(THEN).hexdigest()
    assert sha(NOW) == sha(THEN) == want
    for a, b in ((b"xnf_reduce", b"xnf_reducer"), (b'"e4b"', b'"e4c"'), (b'g["path"]', b'g["repo"]'), (b" and ", b" or "), (b"\n\n", b"\n")):
        assert a in NOW and sha(NOW.replace(a, b, 1)) != want, a
    assert sha(NOW + b"#") != want


def test_every_other_file_is_hashed_as_it_is():
    here = pathlib.Path(__file__)
    assert sha_as_registered(here.with_name("conftest.py")) == hashlib.sha256(here.with_name("conftest.py").read_bytes()).hexdigest()
