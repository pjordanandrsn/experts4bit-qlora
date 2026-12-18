# RDH, Amendment 1 (2026-12-18): the controller reads a lightweight release tag; the launch-time package diff

Dated amendment to `bench/rdh/RDH-PREREG.md`, pushed alone on `registration/rdh` before the run it affects
(`rdh-5090-2`). The predictions, the bars, the arms, the order of the eight processes, the box and the guards do not
move.

## What happened to `rdh-5090-1`

`rdh-5090-1` was launched at 14:02Z on 2026-12-18 from launch commit `642a735b3e42ef628a40fe8a2ba4a8a3b46da4de`
(`registration/rdh` with `main` at `40fe40169f7f5a3dd93bbef988fd74c5e4de6bfd`, the 0.59.0 release, merged in). On the
controller, before anything was staged, `rdh_drive.sh` refused (exit 78): "v0.59.0 peels to 'nothing'". The launcher
recorded HARNESS_ERROR, 0.014 USD, teardown complete. Nothing was installed or measured on the box.

The tag is right: `refs/tags/v0.59.0` is the commit `40fe40169f7f5a3dd93bbef988fd74c5e4de6bfd`, the release commit on
`main`. It is a **lightweight** tag, as the GitHub release created it, and `git ls-remote` lists a peeled `^{}` line
only for an annotated tag. `rdh_drive.sh` asked only for `refs/tags/v0.59.0^{}`, so it read nothing. The kit's tests
never reached that check: the driver's dry-run mode exits before it.

Under the registration's flicker rule (Runs, cost and the guards), an id refused before any measurement is consumed and
is not an attempt. `rdh-5090-1` is consumed; it does not count toward "two consecutive VOID or HARNESS_ERROR results".
The reading moves to the spare `rdh-5090-2`.

## The change

- `rdh_drive.sh` resolves the release tag in a function, `tag_commit`, that reads both lines `git ls-remote` gives for
  `refs/tags/v<version>` and takes the peeled `^{}` commit when there is one (an annotated tag), else the tag's own
  object (a lightweight tag, which names the commit directly). Only exact ref names count. The comparison against
  `RDH_NEW_TAG_COMMIT` and the refusal are unchanged. The box's own checks are unchanged: `rdh_drive.sh` is not staged
  and is not in `staged.sha256`.
- `tests/test_rdh_kit.py` runs that function, as the driver's bytes hold it, against a stand-in `git` that prints a
  lightweight tag, an annotated tag, a near-miss name (`v0.59.01`) and no tag.

## The launch-time package diff (the registration's Launch paragraph)

`git diff 2dfb396a81c962d8bec0f9bf58283f2b14a70688 40fe40169f7f5a3dd93bbef988fd74c5e4de6bfd -- experts4bit_qlora/`
touches two files: `experts4bit_qlora/__init__.py` (5 lines) and the new `experts4bit_qlora/_version.py` (79 lines).
Both decide `__version__` once, at import: the source tree's `pyproject.toml`, else the installed distribution's
metadata, else `0+unknown`. Neither is among the files the step reaches ("What differs between the releases on this
path"), so no step-path change is added to that list and the predictions and bars stand. The diff was not listed before
`rdh-5090-1`'s launch; that run measured nothing, and it is listed here before `rdh-5090-2`'s.
