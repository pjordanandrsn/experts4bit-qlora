### LIN kit: does LoRA's `A` draw change how a Qwen3.6-35B-A3B adapter trains? (bench and tests only; #2242)

The harness for lane LIN's registration (`bench/lin/LIN-PREREG.md`), cut before any box. Nothing in the package changes.

- `bench/lin/lin_measure.py` runs the package trainer, `experts4bit_qlora/train.py`, unchanged for one arm and records
  beside it: the pre-clip gradient norm (a wrapper on `clip_grad_norm_`), the learning rate, loss and wall time of each
  step (optimizer step hooks), the first backward's `B`-gradient RMS, `B`'s update and `||dW||_F` at the first step with
  a non-zero learning rate, `A`'s drift at the end, the held-out losses and the peak memory.
- `bench/lin/lin_run.sh` is one box, one seed, under `bench/tc1/tc1_drive.sh`: the pins, the guard fit before the
  install, a tripwire that the installed package is the lane head's and that the lane head holds current `main`, the
  model and Alpaca fetched once, then the twelve draw-by-rank processes in the registration's rotated order.
- `bench/lin/lin_reduce.py` is the registration's rule table (P1 to P7, VOID, DIVERGED, UNTESTED) over the three boxes'
  receipts, written byte for byte the same from the same receipts.
- `bench/lin/lin_manifest_template.json`: one box per seed; the card is a placeholder until its amendment.
- Tests: the reducer on synthetic receipts with mutants (`tests/test_lin_reduce.py`), the kit's static checks and house
  guards (`tests/test_lin_kit.py`), and a CPU rehearsal through the real trainer on a tiny Qwen3.5-MoE
  (`tests/test_lin_measure_smoke.py`), which confirms that the first optimizer step with a non-zero learning rate under
  the trainer's warmup is the second.
