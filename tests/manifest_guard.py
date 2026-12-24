"""A launched manifest's guard, read against today's source.

A lane's manifest records text its box had to find in the code. The manifest is a record and is not edited, but the code moves
on: a function a lane guarded may gain a keyword with a default, which changes nothing for the lane. ``holds`` accepts exactly that.
"""
import hashlib
import pathlib
import re


def holds(pattern, text):
    """``pattern`` is in ``text``; a one-line ``def f(...):`` may also have gained parameters at its end, each with a default."""
    if pattern in text:
        return True
    if not re.fullmatch(r"def \w+\(.+\):", pattern):
        return False
    return re.search(re.escape(pattern[:-2]) + r"(?:, \w+=[^,()=]+)+\):", text) is not None


#: What reading its guards with ``holds`` changed in a kit test: one import, and one assertion.
_IMPORT = b"from manifest_guard import holds  # noqa: E402\n"
_ASSERT = re.compile(rb' holds\(g\["pattern"\], (_read\(.+\))\), g\n')


def sha_as_registered(path):
    """sha256 of a kit file's bytes; of a kit test's, with the two lines ``holds`` changed put back. Any other change still shows."""
    data = pathlib.Path(path).read_bytes()
    if _IMPORT in data:
        data = _ASSERT.sub(rb' g["pattern"] in \1, g\n', data.replace(_IMPORT, b"", 1), count=1)
    return hashlib.sha256(data).hexdigest()
