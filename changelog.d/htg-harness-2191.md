### HTG's Level 2 harness, reducer and Amendment 1 (bench only; #2191)

- `bench/htg/htg_measure.py` runs one registered process per call (capture, standalone, step) and writes one receipt;
  `bench/htg/htg_run.sh` is the box side, in the registration's order; `bench/htg/htg_reduce.py` turns the receipts into P1 to P5
  and what they license.
- `tests/test_htg_reduce.py` self-tests the reducer on synthetic receipts, the registration's named cases included, before any
  real receipt exists.
- `bench/htg/HTG-PREREG-AMENDMENT-1.md` fixes placement B (`placement_b.json`, hashed), the box's pins and the cost screen. No bar
  moves. No run has happened.
