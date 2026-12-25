### CI: the full test suite runs in eight parallel jobs instead of four

- Every test still runs, split by whole files as before. The four jobs took 26 to 32 minutes each; by the recorded times the longest of the
  eight is about half as long. A pull request that touches only `bench/` or tests takes the full suite when that is quicker, as before.
