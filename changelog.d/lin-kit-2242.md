### LIN kit: does LoRA's `A` draw change how a Qwen3.6-35B-A3B adapter trains? (bench and tests only; #2242)

The harness for lane LIN's registration (`bench/lin/LIN-PREREG.md`) and its Amendments 1 and 2, cut before any box. Nothing
in the package changes.

- `bench/lin/lin_measure.py` runs the package trainer, `experts4bit_qlora/train.py`, unchanged for one arm and records
  beside it: the pre-clip gradient norm (a wrapper on `clip_grad_norm_`), the learning rate, loss and wall time of each
  step (optimizer step hooks), the first backward's `B`-gradient RMS, `B`'s update and `||dW||_F` at the first step with
  a non-zero learning rate, `A`'s drift at the end, the held-out losses, the peak memory, the clip factors at steps 1
  and 2, and the process's load, step and evaluation times.
- `bench/lin/lin_run.sh` is one box under `bench/tc1/tc1_drive.sh`, named by its run id: a seed's twelve processes,
  half of them (ranks {2, 4} or {8, 16}), one rank's three, or the one-process pre-flight. The pins, the guard fit before the install, a
  tripwire that the installed package is the lane head's and that the lane head holds current `main`, the model and
  Alpaca fetched once, then the processes in the registration's rotated order.
- `bench/lin/lin_plan.py` reads the pre-flight's receipt and prints Amendment 2's box plan: three boxes, six, twelve
  or stop, each box's deadline under the 6 h cap and the 15 USD rail, and the lane's total worst case.
- `bench/lin/lin_reduce.py` is the registration's rule table as Amendment 1 amends it (P1 to P7; P2 and P3 graded where
  the clip-factor ratios agree; P5's halves as conjunctions; VOID, DIVERGED, UNTESTED; data digests) over every box's receipts, written byte for byte
  the same from the same receipts.
- `bench/lin/lin_manifest_template.json` and `lin_preflight_manifest.json`: H100 NVL boxes.
- Tests: the reducer and the plan on synthetic receipts with mutants (`tests/test_lin_reduce.py`,
  `tests/test_lin_plan.py`), the kit's static checks and house guards (`tests/test_lin_kit.py`), and a CPU rehearsal
  through the real trainer on a tiny Qwen3.5-MoE (`tests/test_lin_measure_smoke.py`), which confirms that the first
  optimizer step with a non-zero learning rate under the trainer's warmup is the second.
