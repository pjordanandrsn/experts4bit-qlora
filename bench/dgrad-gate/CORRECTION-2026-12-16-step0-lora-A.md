# Correction (2026-12-16): the step-0 gradient comparison covers LoRA B only

`RESULTS-dgrad-gate.md` is left as published. This sibling records a gap in what its step-0 gradient comparison could show,
found on 2026-12-16 while a routing-locked parity gate was being designed.

## What the page says

"composed gradient parity (every trainable tensor, all layers, step 0)" (`RESULTS-dgrad-gate.md`, line 16), with a
"grad mean" and a "grad worst" column per arm. The claim row `e4b.train.fast-train-dgrad` (`docs/claims.json`) quotes the
48-layer means, 4.97e-2 -> 4.99e-2.

## What the comparison could see

- `dgrad_gate.py` captures every gradient at step 0, before the first optimizer step (`run_arm`, lines 105-109).
- The expert adapters come from `load_moe_4bit_streaming`, which builds LoRA B as zeros
  (`experts4bit_qlora/lora.py`, lines 515 and 517). Every arm starts from that state, restored from one snapshot
  (`dgrad_gate.py`, lines 67-75 and 167). Nothing in the script seeds B.
- The gradient to LoRA A passes through B. At step 0, therefore, every `*_lora_A` gradient is exactly zero in every arm.
- `rel()` scores 0 against 0 as 0.0 (`dgrad_gate.py`, lines 83-86).

So half of the compared tensors entered the statistics as exact agreement without testing anything: 96 of 192 at 48 layers
and 32 of 64 at 16 layers. `tests/test_chunked_loss_qlora_golden.py` (lines 10-11) names the same trap and perturbs B for it.

## What changes

- **Scope.** The step-0 comparison tested the LoRA B gradients and did not test the A gradients. In all four receipts the
  worst tensor of every arm is a `lora_B`.
- **The means.** Each "grad mean" is exactly half the mean over the B tensors. The B-only means, twice the recorded values:

| receipt | arm | recorded mean | B-only mean | worst (a `lora_B`) |
|---|---|---|---|---|
| `gate_48L_qwen30b_a6000.json` | fast_train | 4.97e-2 | 9.95e-2 | 2.04e-1 |
| | fast_train_dgrad | 4.99e-2 | 9.97e-2 | 2.03e-1 |
| | batched | 3.79e-3 | 7.57e-3 | 3.02e-2 |
| `gate_48L_qwen30b_truth_a6000.json` | truth_fp32 | 5.16e-2 | 1.03e-1 | 2.04e-1 |
| | fast_train | 5.05e-2 | 1.01e-1 | 2.09e-1 |
| | fast_train_dgrad | 5.04e-2 | 1.01e-1 | 2.18e-1 |
| | batched | 3.71e-3 | 7.43e-3 | 2.28e-2 |
| `gate_16L_olmoe_a5000.json` | fast_train | 3.34e-2 | 6.69e-2 | 1.18e-1 |
| | fast_train_dgrad | 3.34e-2 | 6.68e-2 | 1.17e-1 |
| | batched | 2.81e-3 | 5.63e-3 | 1.21e-2 |
| `gate_16L_olmoe_truth_a6000.json` | truth_fp32 | 3.40e-2 | 6.79e-2 | 1.26e-1 |
| | fast_train | 3.41e-2 | 6.82e-2 | 1.23e-1 |
| | fast_train_dgrad | 3.41e-2 | 6.83e-2 | 1.23e-1 |
| | batched | 2.80e-3 | 5.60e-3 | 1.22e-2 |

## What stands

- Every arm in a receipt is halved by the same factor, so the page's comparisons between arms stand: dgrad adds no composed
  gradient error over the lane it extends, and every lane, the reference's fp32 truth arm included, sits on the same
  composed floor. The absolute floor is twice the quoted value. The worst-tensor column and the 16-to-48-layer growth are
  unchanged.
- The 8-step loss trajectories, the frozen-storage checks and the timings are unaffected. B is non-zero after the first
  optimizer step, so the trajectories do exercise the A side, though not tensor by tensor.

## What a gate does instead

Seed LoRA B non-zero before the comparison (as `tests/test_chunked_loss_qlora_golden.py` does), or compare after the first
optimizer step. Refuse a comparison in which both norms are zero instead of scoring it as agreement.
