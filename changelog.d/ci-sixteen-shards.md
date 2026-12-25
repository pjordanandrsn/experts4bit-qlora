### CI: the full test suite runs in 16 parallel jobs instead of eight

- Every test still runs, split by whole files as before. The slowest job of a full run took about 23 minutes; from the times and machine speeds
  of eight full runs, about 12 is expected.
- The stored times are now the median of those eight runs, because runners differ by half or more in speed, and the first job gets fewer tests
  because it also does the checks. A `bench/`-only pull request that would run more than about seven minutes of tests now takes the full suite.
