### HTG's harness runs Amendment 5's 4,096-token fixture from a staged file (bench only; #2191)

- `bench/htg/htg_run.sh` reads a staged `htg_fixture.env` (`HTG_BATCH=8` or `32`, nothing else; a bad file is refused
  before the install); without it the registration's 1,024-token fixture runs unchanged. `bench/htg/fixture-4k/` holds
  the file Amendment 5's boxes stage.
- `bench/htg/htg_reduce.py` scales P4's bar with the fixture the receipts record and voids a run whose receipts disagree
  on it. No other bar moves.
