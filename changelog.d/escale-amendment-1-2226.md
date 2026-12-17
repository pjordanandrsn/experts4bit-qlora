### ESCALE Amendment 1: the kernel time is read from the records the profiler delivered (bench and tests only; #2226)

- `escale-5090-1` finished whole but read P0 VOID: torch.profiler delivered 19 of 20 records of the served kernel in every
  E = 128 cell after the process's first profile session, and the registered read demanded exactly 20.
  `bench/escale/ESCALE-PREREG-AMENDMENT-1.md` reads the median of the delivered records when there are at least 10 and at most
  20, computed by `bench/escale/escale_reduce.py` from each arm's raw per-kernel record; every bar, rule and the box's terms are
  unchanged, `escale-5090-1`'s descriptive numbers are stated as known, and `escale-5090-2` is the re-ask, read on its own box.
- `tests/test_escale_reduce.py` covers the read (including `escale-5090-1`'s E = 128 records) with four more wrong-reducer
  mutants; the box rehearsal's stand-in profiler now loses a record after each process's first session, as that box's did.
