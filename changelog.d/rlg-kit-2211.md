### RLG's box kit, reducer and Stage 0 gate (bench only; #2211)

- `bench/rlg/rlg_measure.py` runs one registered process per call: R0's unlocked capture (the lock), a locked training step of
  arm R, C, F or FS under Variant A or B with its local replay, or the single-site swaps; `bench/rlg/rlg_run.sh` is the box side,
  started by `bench/tc1/tc1_drive.sh`, in the registration's order, with the swaps only after a gate failure and the shipped
  defaults' knob toggles only when they are beyond the envelope; `bench/rlg/rlg_reduce.py` turns the receipts into P1 to P6 and
  what they license, with the standard library only.
- `tests/test_rlg_stage0.py` is the Stage 0 gate on a CPU: a tiny Qwen3-MoE through the kit's own lock and rule, the fused path
  with only its kernel stood in for, passing on the correct code and failing, localised to the mutated layer, on nine mutants.
- `tests/test_rlg_reduce.py` self-tests the reducer on synthetic receipts, every registered verdict case included;
  `tests/test_rlg_measure_smoke.py` rehearses the box script on a CPU with a tiny Qwen3-MoE, real NF4 experts and every exit
  code, with the gate holding and with a failing draw that sends the box to the swaps, and runs the swaps stage itself.
