### RFM's box kit, reducer and Amendment 1 (bench only; #2199)

- `bench/rfm/rfm_measure.py` runs one registered process per call (`route --arm R|C --draw 1|2`): a full pass of Qwen3-30B-A3B's
  decoder stack and two local passes that feed R1's saved layer inputs to every other layer, recording each router's top-8 sets,
  logit hashes and, in R1, the margins. `bench/rfm/rfm_run.sh` is the box side, started by `bench/tc1/tc1_drive.sh`, in the
  registration's order R1 C1 R2 C2; `bench/rfm/rfm_reduce.py` turns the receipts into P1 to P4 and what they license, with the
  standard library only.
- `tests/test_rfm_reduce.py` self-tests the reducer on synthetic receipts, every registered verdict case included;
  `tests/test_rfm_measure_smoke.py` rehearses the box script on a CPU with a tiny Qwen3-MoE, real NF4 experts and every exit code.
- `bench/rfm/RFM-PREREG-AMENDMENT-1.md`, before any run: an arm R difference is P3's (FALSIFIED), never a binding failure; P2's
  4-ulp clause also needs the flip rate within 4 ulps to be at least 5 times the rate beyond them; P1's and P2's FALSIFIED
  licences follow the clause that failed; the missing licence rows. No registered bar moves. No run has happened.
