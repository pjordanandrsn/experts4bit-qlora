### CI's full test suite runs in four shards at once

- **The full path of `lint-and-test` now splits `tests/` four ways by test file** (`scripts/ci_shard.py`): shard 1 runs in
  `lint-and-test`, shards 2 to 4 in a new `test-shard` matrix job at the same time, and `lint-and-test`'s last step fails
  unless all three `test-shard` jobs finished and passed. The suite took about 67 minutes in one process on one runner;
  split this way, a main push or a package pull request waits for the slowest shard instead.
- **Whole files, in name order, one process per shard.** Some tests still read state an earlier file left (#2283), so
  nothing runs files in parallel inside a process or splits a file across shards. The split balances by the per-file
  seconds in `scripts/ci_test_durations.json`; a file with no entry costs the median and a stale entry is ignored, so
  the durations file can only cost time, never drop a file (`tests/test_ci_shard.py` checks every test file lands in
  exactly one shard).
- **The required checks are unchanged.** `lint-and-test`, `wheel-smoke` and `discoverability` keep their names and their
  gate; `test-shard` is not required, because `lint-and-test` carries its result (a required job may not `needs:`
  another, since a skipped dependency would pass it). `test-shard` installs the same kernel pin and torch as
  `lint-and-test` (held equal by `tests/test_ci_workflow_shape.py`). The fast path for bench-only pull requests is
  unchanged.
