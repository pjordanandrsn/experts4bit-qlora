"""A launched manifest's guard, read against today's source.

A lane's manifest records text its box had to find in the code. The manifest is a record and is not edited, but the code moves
on: a function a lane guarded may gain a keyword with a default, which changes nothing for the lane. ``holds`` accepts exactly that.
"""
import re


def holds(pattern, text):
    """``pattern`` is in ``text``; a one-line ``def f(...):`` may also have gained parameters at its end, each with a default."""
    if pattern in text:
        return True
    if not re.fullmatch(r"def \w+\(.+\):", pattern):
        return False
    return re.search(re.escape(pattern[:-2]) + r"(?:, \w+=[^,()=]+)+\):", text) is not None
