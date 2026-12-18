# RPA amendment 1 (2026-12-17): the package tree is `main`'s at the launch commit, not a hash

An amendment to `bench/rpa/RPA-PREREG.md` (registered at `476d75ae`), written before any RPA box, dry run or kit commit.
That file is unchanged; where the two differ, this one governs. Issue #2271.

## What changes

The registration's first line names the commit it was written against and that commit's package tree
(`04cbff24`, tree `5a782e95`). Those name the registration's base only. **They are not a pin.**

- The box installs the lane head on `registration/rpa`, with current `main` merged in at launch. Its package tree is
  therefore `main`'s at the launch commit, whatever that tree's hash is. A release that changes the package between
  this registration and the launch (a version bump in `experts4bit_qlora/__init__.py`, for one) does not void the lane
  and needs no further amendment, as long as `main` is merged into the lane head before the launch.
- Nothing in the kit or the rule reads the tree hash. Rule 1 compares the installed e4b commit with the run's
  `E4B_SHA`, and the runner's tripwire checks the code the variants wrap (`rpa_box.check_source()`), not a hash. The
  premise (92 tests, none skipped) runs at the launch commit.
- What the registration says under "Launch before merge" stands: a result is cited only once this registration and the
  package tree the box installed are on `main` with green CI.

Nothing else changes: the arms, the design, the bars, the predictions, the run ids, the box and the cost stay as
registered.
