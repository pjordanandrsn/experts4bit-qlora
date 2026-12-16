# HTG, Amendment 3 (2026-12-16, before its box starts): a replication box on another machine

A sibling of `HTG-PREREG.md` and `HTG-PREREG-AMENDMENT-1.md`, neither of which is edited. Amendment 2 is in review as
#2196 and does not apply to this box. No bar moves.

Box `htg-5090-1` read P1 to P5 all HELD (`RESULTS-htg.md`). One box on one machine cannot separate the change from that
machine. This amendment registers one more box, `htg-5090-2`, before it starts.

- **The kit is box 1's.** experts4bit-qlora at the launch commit, a `main` commit whose `bench/htg/` kit
  (`htg_run.sh`, `htg_measure.py`, `htg_reduce.py`, `placement_b.json`) and package are byte-identical to box 1's
  (`575fa66b`); only receipts and the results document were added since. grouped-nf4-gemm at Amendment 1's pin, the same
  model revision, the same fixture, the same ten processes, the same reducer.
- **Another machine.** The launch names box 1's receipt as a machine not to reuse.
- **The predictions are the registration's, read on box 2 alone,** with the same bars and the same verdict rules.
- **What it licenses.** If box 2 reads P1 to P5 all HELD, a pull request proposing `tokens` as the default may cite both
  boxes. If box 2 reads any prediction FALSIFIED, the default stays `rows`, and the difference between the boxes is
  published at full volume. If box 2 reads any prediction UNTESTED or VOID and none FALSIFIED, box 1's reading stands
  alone and nothing new is licensed.
- **Cost.** Box 2's worst case is Amendment 1's, 4.10 USD; with box 1's 0.473 USD the work item stays under the 5 USD
  owner line on #2191. This replaces Amendment 1's rule that a second box starts only after a harness failure, for
  this one replication box.
