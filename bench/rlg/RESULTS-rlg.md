# RLG read: Blackwell, Hopper and Ada (`rlg-5090-2`, `rlg-h100nvl-1`, `rlg-l40s-2`), and two boxes that read nothing

Registered in [`RLG-PREREG.md`](RLG-PREREG.md) (#2217) with [Amendment 1](RLG-PREREG-AMENDMENT-1.md) (#2222),
[Amendment 2](RLG-PREREG-AMENDMENT-2.md) and [Amendment 3](RLG-PREREG-AMENDMENT-3.md); work item #2211. Each was pushed
on a protected branch before the box it governs started. Three boxes read the registration's predictions, one per GPU
architecture, each read alone against its own reference: `rlg-5090-2` (RTX 5090, Blackwell, under Amendment 1),
`rlg-h100nvl-1` (H100 NVL, Hopper, Amendment 2) and `rlg-l40s-2` (L40S, Ada, Amendment 2's box re-rented under
Amendment 3). Two boxes read nothing: `rlg-5090-1` stopped in its first process on a kit fault
([below](#rlg-5090-1-the-kit-fault-not-a-strike)), and `rlg-l40s-1` was refused at the launcher's pre-flight
([below](#rlg-l40s-1-not-run-a-host-fault-at-the-launchers-pre-flight)).

The question: when every layer of Qwen3-30B-A3B routes each token to the experts the reference chose, with the
reference's routing weights, is e4b's fused training path (`enable_fast_train`) as close to the reference's training
step as a more precise evaluation of the same quantized function is? The step is one forward and one backward of the
expert LoRA at step 0, on 512 tokens of text. Arm R is the per-expert reference in bf16, arm C the same with fp32
expert compute, arm F the fused path with the four non-MoE fusions off, and arm FS the fused path as shipped. For
each statistic, `d(X, R1) = ||X - R1|| / ||R1||` in fp64; the envelope is `e = d(C1, R1)`, and the rule is
`d(F, R1) <= 2e`.

**On all three architectures P1 and P2 read HELD, P3, P4 and P6 are descriptions and read REPORTED, and P5 reads
UNTESTED: the swaps run only after a P1 failure. Nothing is VOID, and no receipt was refused by a binding check.** Each
box's reducer wrote its verdict, and `bench/rlg/rlg_reduce.py` at `main`, byte-identical to the copy every box staged,
writes the same file, byte for byte, from each box's receipts committed here.

## The three readings side by side

Each box captured its own lock (R0) and is judged against its own reference and envelope; the adapters and the token
ids are the same bytes on all three. "Ratio" is `d(F, R1) / e`, the bar is 2, and rho is `d(F, C1) / e`. On every box
F2 repeats F1 byte for byte, so the two draws read the same numbers.

| | `rlg-5090-2` | `rlg-h100nvl-1` | `rlg-l40s-2` |
|---|---|---|---|
| registered by | Amendment 1 | Amendment 2 | Amendments 2 and 3 |
| experts4bit-qlora (launch commit) | `ad9b44b5` | `b3ca0f93` | `fef36f1d` |
| GPU, memory | RTX 5090, 32,607 MiB | H100 NVL, 95,830 MiB | L40S, 46,068 MiB |
| architecture | Blackwell, sm_120 | Hopper, sm_90 | Ada, sm_89 |
| driver | 615.71.09 | 595.91.07 | 610.57.04 |
| host CPU | AMD EPYC 7713 | Intel Xeon Gold 6548Y+ | Intel Xeon Gold 6430 |
| receipts | 11 of 11 | 11 of 11 | 11 of 11 |
| P1(a), inside the bar end to end, each draw | 337 of 337 | 337 of 337 | 337 of 337 |
| worst end to end, each draw: ratio (rho) | 1.597 (1.282), layer 12 dL/d(gate_up_lora_B) | 1.555 (1.202), layer 4 dL/d(gate_up_lora_A) | 1.103 (0.971), layer 6 MoE output |
| P1(b), inside the bar in the replay, each draw | 336 of 336 | 336 of 336 | 336 of 336 |
| worst in the replay, each draw: ratio (rho) | 1.283 (1.347), layer 2 dL/d(gate_up_lora_B) | 0.774 (0.692), layer 46 MoE output | 1.197 (1.230), layer 6 dL/d(gate_up_lora_B) |
| median ratio, end to end / replay | 1.000 / 0.997 | 1.074 / 0.004 | 0.782 / 0.991 |
| unrouted adapter slices with a gradient | 0 | 0 | 0 |
| the loss, reported: ratio (rho) | 0.395 (0.605) | 0.852 (1.852) | 0.727 (0.273) |
| **P1** | **HELD** | **HELD** | **HELD** |
| P2: R2's 434 tensors equal R1's; C2 equals C1 | equal; equal | equal; equal | equal; equal |
| **P2** | **HELD** | **HELD** | **HELD** |
| P3 (Variant B): beyond `2 x d(CB, RB)`; worst ratio (rho) | 0 of 337; 1.325 (0.785), layer 33 MoE output | 0 of 337; 1.246 (1.091), layer 20 dL/d(gate_up_lora_B) | 0 of 337; 1.648 (1.148), layer 12 dL/d(gate_up_lora_A) |
| P3's loss: ratio (rho) | 0.848 (1.848) | 3.246 (4.246) | 1.856 (0.856) |
| P4: own top-8 differs from the forced one, per router call, C1 / F1 | 6.83% / 6.86% (1,678 / 1,686) | 6.88% / 7.03% (1,691 / 1,728) | 6.80% / 6.86% (1,670 / 1,687) |
| P5 | UNTESTED | UNTESTED | UNTESTED |
| P6 (FS): beyond `2 x d(C1, R1)`; worst ratio (rho) | 0 of 337; 1.444 (1.169), layer 31 MoE output | 0 of 337; 1.323 (0.964), layer 34 MoE output | 0 of 337; 1.284 (1.010), layer 40 dL/d(down_lora_A) |
| P6's loss: ratio (rho) | 0.042 (1.042) | 0.279 (1.279) | 0.859 (0.141) |
| verdict file's sha256 (the box's, rewritten here byte for byte) | `28168482...` | `0a9764cc...` | `b5246807...` |
| cost, USD (worst case) | 1.013 (3.60) | 0.94 (8.60) | 0.31 (3.60) |

The P4 share is of 24,576 decisions per call (48 layers x 512 tokens); R1 reads zero on every box, as it must. The
losses are reported and never gated. A single number's ratio does not concentrate the way a tensor's does: the
registration's Stage 0 read 0.86 to 30 times the envelope on the correct code across adapter draws. P3's 3.246 on
Hopper is such a reading, under Variant B, which has no bar.

The five boxes cost USD 3.570 together: `rlg-5090-1` 1.241, `rlg-5090-2` 1.013, `rlg-h100nvl-1` 0.94, `rlg-l40s-1`
0.066 and `rlg-l40s-2` 0.31. Amendment 1's GPU pre-flight, about USD 0.54, is not among them.

## `rlg-5090-2`: Blackwell, in detail

The first reading, given in full. The other two ran the same processes, checks and reducer; their sections below
give what differs.

**The run.**
- One rented RTX 5090 (32,607 MiB, driver 615.71.09, a PCIe link of at most gen 4 x16) on an AMD EPYC 7713 host with
  128 logical CPUs visible and 527,971,880 kB of memory (`forensics.txt`, the process logs).
- experts4bit-qlora 0.58.1 at `ad9b44b5`, the head of `registration/rlg-a1`, and grouped-nf4-gemm 0.51.0 at
  `30adb1bf`; torch 2.8.0+cu128, transformers 5.18.0, bitsandbytes 0.50.2 (each receipt's `versions`). #2222 merged
  that head as `0ed5aec8` with the same `bench/rlg/` tree. The launch commit's package tree is `main`'s before #2220,
  so the package fix for #2218 was not installed; the kit's start-up order (Amendment 1) enabled the deterministic mode
  before bitsandbytes was imported, and every receipt records `bitsandbytes_imported_at_enable` and
  `cuda_initialized_at_enable` as false.
- Qwen3-30B-A3B at revision `ad44e777`, loaded resident: NF4 experts at blocksize 64, bf16 elsewhere, bf16 expert
  adapters. The adapters are the registered draw (A seed 2211, B seed 77 at std 1e-2), the same bytes in all eleven
  processes (`prep.adapters_sha256`, `1726baa0...`).
- The fixture is real text: the first 512 token ids of `ds_alpaca.json` (sha256 `5324987a...`, the registered value) as
  2 sequences of 256. Their sha256 is `c4927f58ea741a1d7bdea2228361f7cf050de271b0cccfa47bca2a1f29632fe6` in all eleven
  receipts.
- The registered processes in order, each its own process with its own receipt: R0 (the capture, which writes the
  lock), then R1, C1, F1, R2, C2, F2 under Variant A, RB, CB, FB under Variant B, and FS. Every one exited 0
  (`summary.txt`). The runner's log starts at 19:58:48Z on 2026-12-16; the fetch ran from 19:59:28Z to 20:04:45Z and
  the eleven processes from 20:04:45Z, the last starting at 20:17:27Z (`outer.log`). Then the reducer's `--next` read
  `swaps=0 knobs=0 P1=HELD`, so neither follow-up ran, and the reducer wrote the verdict: `RLG done: 11 of 11 receipts`.
- **USD 1.013**, against the registration's worst case of USD 3.60 and the owner line on #2211, for 1,275 s from launch
  to the launcher's finish (19:57:48Z to 20:19:03Z; the instance was destroyed at 20:18:56Z). The cost, the times and
  the teardown proof are in the launcher's receipt, which is only in the receipt store.

Receipts: [`receipts/rlg-5090-2/`](receipts/rlg-5090-2/README.md): `receipts/*.json` (`rlg-proc/1`), `rlg_verdict.json`,
`summary.txt`, `forensics.txt`, `outer.log`, the process logs, `registration.json`.

### The predictions

| id | prediction | bar | measured | verdict |
|---|---|---|---|---|
| P1(a) | end to end: d(F, R1) against the envelope, on the 337 gated statistics, both draws | each at most 2e | 337 of 337 inside in each draw; the largest is 1.597e | HELD |
| P1(b) | each layer's local replay, on the 336 statistics, both draws | each at most 2e | 336 of 336 inside in each draw; the largest is 1.283e | HELD |
| P1 | adapter slices of unrouted experts with a gradient, arm F | none | none, at all 48 layers | HELD |
| P2 | R2's recorded tensors have R1's bytes | equal | 434 of 434 equal | HELD |
| P3 | Variant B: d(FB, RB) against `2 x d(CB, RB)` | none | 0 of 337 beyond; the largest is 1.325 | REPORTED |
| P4 | the would-be log for R1, C1 and F1 | none | below | REPORTED |
| P5 | the swaps' additivity | none | the swaps did not run (no P1 failure) | UNTESTED |
| P6 | the shipped defaults: d(FS, R1) against the same envelope | none | 0 of 337 beyond; the largest is 1.444; no knob toggle ran | REPORTED |

The lane's conditions for P1 held: P2 is HELD, and arm C repeats itself (C2 equals C1), so the envelope is one function.
No statistic was VOID: no reference norm is zero and no envelope is empty.

### P1: the gate

F1 and F2 read the same numbers: F2's 434 recorded tensors have F1's bytes (this was not registered; it is below
under P2). So every P1 figure here is both draws'.

- **End to end, 337 of 337 statistics are inside the bar.** The largest, as a multiple of its envelope, is layer 12's
  dL/d(gate_up_lora_B): `d = 0.02273` against `e = 0.01424`, 1.597e, with rho 1.282. The median over the 337 is
  1.000; 167 read above 1e and one above 1.5e. dL/d(embeddings), which carries every layer's backward, reads 0.930e
  (rho 1.061).
- **In the local replay, 336 of 336 are inside the bar.** The largest is layer 2's dL/d(gate_up_lora_B):
  `d = 6.466e-3` against `e = 5.041e-3`, 1.283e, with rho 1.347. The median is 0.997; 162 read above 1e, none above
  1.5e. R1's own replay equals its step byte for byte at every layer (`replay.equals_step` is empty), so clause (b) is
  readable.
- **No unrouted expert has a gradient.** Over the 48 layers, 897 (layer, expert) pairs received no token; arm F's
  adapter slices for all of them read zero (`unrouted_nonzero` is 0 at every layer).
- **rho.** rho is above 1 on 277 of the 337 end-to-end statistics (at most 1.573) and on 106 of the 336 replay
  statistics (at most 1.347). By the registration, a statistic inside the bar passes whatever its rho is, and its rho
  is reported: a path no further from C than R is cannot fail, and every statistic inside the bar with rho above 1 is
  one where the fused path is further from the fp32 arm than the reference is, by less than the bar allows.
- **The loss, reported and not gated:** `d = 3.497e-4` against `e = 8.843e-4`, 0.395e, rho 0.605. R1's loss is
  1.8813567, C1's 1.8830204 and F1's 1.8820146.
- **The localisation is empty:** no replay layer, no unrouted layer, no refused layer and no end-to-end layer fails
  (`numbers.P1.localisation`).

The largest multiple of the envelope per statistic, over the 48 layers:

| statistic | end to end | at layer | rho there | local replay | at layer | rho there |
|---|---|---|---|---|---|---|
| the MoE block's output | 1.282 | 31 | 1.011 | 1.036 | 46 | 0.699 |
| dL/d(MoE block's input) | 1.119 | 34 | 1.349 | 1.041 | 33 | 0.829 |
| dL/d(routing weights) | 1.212 | 37 | 1.573 | 1.098 | 30 | 0.953 |
| dL/d(gate_up_lora_A) | 1.454 | 12 | 1.000 | 1.082 | 46 | 0.912 |
| dL/d(gate_up_lora_B) | 1.597 | 12 | 1.282 | 1.283 | 2 | 1.347 |
| dL/d(down_lora_A) | 1.299 | 3 | 1.088 | 1.130 | 46 | 1.183 |
| dL/d(down_lora_B) | 1.141 | 35 | 1.321 | 1.039 | 46 | 1.103 |

The envelopes themselves (arm C's distance from R1) run from 3.44e-3 (a MoE output) to 8.57e-2 end to end, and from
2.74e-3 to 1.04e-2 in the replay, where the drift every layer below carries is removed.

### P2: the reference repeats itself

R2's 434 recorded tensors (the loss, dL/d(embeddings), and per layer the MoE input and output, dL/d(MoE input),
dL/d(MoE output), dL/d(routing weights) and the four adapter gradients) have R1's bytes, every one
(`numbers.P2_differing` is empty). Under `E4B_TRAIN_DETERMINISTIC=1` the reference's training step, gradients included,
repeated itself on this box.

- **Arm C repeats itself the same way:** C2's 434 equal C1's (`numbers.C_differing` is empty).
- **R reproduces R0:** R1's forward bytes (the loss and every layer's MoE output) equal R0's, and so do RB's. That is a
  binding check, and it passed.
- **Also seen, not registered:** F2's 434 equal F1's, and the losses of the repeats are the same numbers (R1, R2 and RB
  1.8813567; C1 and C2 1.8830204; F1 and F2 1.8820146).

### P3: Variant B, reported

Under Variant B the weights are the step's own router probabilities gathered at R0's indices, so the router's branch
of dL/d(MoE input) is in the step. FB against `2 x d(CB, RB)`: **0 of 337 statistics beyond.** The largest is layer
33's MoE output at 1.325 times CB's distance (rho 0.785); dL/d(embeddings) reads 1.155 (rho 1.112). The median is 1.035,
and 253 of the 337 read above 1. The loss reads 0.848 (rho 1.848). RB reproduced R0's forward, so the variant binds.
No licence: a description.

### P4: the would-be log, reported

Per router call, the tokens whose own top-8 set differs from the forced one, summed over the 48 layers (512 tokens
each, so 24,576 decisions per call). Each layer's router ran twice in each step, once in the forward and once in the
checkpoint's recompute, and the two calls read the same in every arm and layer (the own sets' sha256 agree).

| arm | tokens whose own set differs, per call | share | forced experts outside the own top-8, per call | the two calls together |
|---|---|---|---|---|
| R1 | 0 | 0 | 0 | 0 |
| C1 | 1,678 | 6.83% | 1,687 | 3,356 |
| F1 | 1,686 | 6.86% | 1,693 | 3,372 |

- R1 reads zero, as it must: the lock is its own choice.
- In C1 and F1, 47 of the 48 layers have a token whose own choice differs; layer 0, whose router reads the embeddings,
  has none. The most in one layer is 52 (C1, layer 30) and 57 (F1, layer 44).
- Every forced expert outside an own top-8 sits at the own order's ranks 9 to 16.
- The own bf16 margin `l(8) - l(9)` of those tokens is at most 0.078 in C1 and 0.0625 in F1, with a median of 0.0156;
  763 of C1's 1,678 and 772 of F1's 1,686 are exact ties.
- Not registered, for reference: FS reads 1,708 per call, CB 1,803 and FB 1,821.

So in this step, about one decision in fifteen would have been routed differently by the arm's own router, from drift
alone; the lock routes them the reference's way. No licence: a description.

### P5: untested

The swaps (48 single-site steps per arm) run only after a gate failure, to localise it. P1 held, the reducer's
`--next` read `swaps=0` (`summary.txt`), and no swaps receipt exists, so P5 reads UNTESTED, which is the registered
outcome of a clean run (the stop rules' self-test list).

### P6: the shipped defaults, reported

FS is `enable_fast_train` with the four non-MoE fusions at their defaults, against the same envelope as P1:
**0 of 337 statistics beyond `2 x d(C1, R1)`.** The largest is layer 31's MoE output at 1.444 (rho 1.169); dL/d(embeddings)
reads 0.986 (rho 1.107). The median is 1.032, and 228 read above 1. The loss reads 0.042 (rho 1.042): FS's loss,
1.8812865, is the nearest of any arm to R1's. Since FS is nowhere beyond the envelope, the knob toggles did not run
(`knobs=0`; `numbers.P6.knobs` is empty).

What FS's counters show of the four fusions on this load (`kernel_stats`): the fused RMSNorm patched 193 modules and
ran 385 calls with no fallback; the fused q/k/v refused all 48 attention layers ("q/k/v are not all LoRALinear": only
the experts carry adapters here); the chunked loss counted one small-logits call and no chunked call (the logits are
under its 1 GiB threshold, as registered); the rotary fusion keeps no counter in the receipt. No licence: a description.

### Binding: clean

The reducer's `run_void` is empty: every check in the registration's binding list passed in every process. Among them:

- **The environment:** `E4B_TRAIN_DETERMINISTIC=1`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, the deterministic token gather
  on, `E4B_ABSMAX_DQ=0`, every other e4b knob unset, TF32 off and fp32 matmul precision `highest` at the start and at
  the receipt; in arm F the four fusions at 0, in FS at their defaults.
- **The arm took:** arm C switched all 48 expert bases to fp32 and arm R none; in every layer the reference's
  projections ran in the arm's dtype only and arm F ran none. `enable_fast_train` patched 48 and skipped none in F and
  FS, compressed no absmax and routed all 48 checkpointed layers (`ckpt_offload`: 48, reentrant). Arm F ran 4 kernel
  calls per layer, 2 per experts call.
- **The lock took:** every process read R0's lock (sha256 `d0dca1bf...`); in every layer the router ran, the experts
  ran to the end at least once, saw the forced indices and weights in every call, and their rows per expert equalled
  `bincount` of the forced indices; each leaf and each captured gradient arrived once.
- **The reference's recompute equals its forward** in arms R and C, and R1 and RB reproduce R0's forward.
- **The adapters** are R0's bytes, B non-zero, unchanged through every step; the token ids and the versions block
  equal R0's in every process.

### Also recorded, with no bar

These were not predicted and license nothing. The steps are instrumented (hooks, captures, hashing), so their times
are not a speed reading.

- **Peak allocation** (`peak_bytes`, `torch.cuda.max_memory_allocated`): 20.03 GiB (R1, R2) to 21.29 GiB (CB); F1 and
  F2 20.22 GiB, FS 20.20 GiB; R0 21.25 GiB. Every process fit the card's 32 GB.
- **Times** (`timings`): each load took 19.8 to 22.7 s. The step took 39.4 s (R1) and 25.5 s (R2), 40.0 s (C1) and
  25.2 s (C2), 21.1 s (F1) and 3.9 s (F2), 4.8 s (FS); each arm's first process ran slower than its repeat. Each
  replay took 12.5 to 24.2 s. The eleven processes took about 13 to 14 minutes of the box (`outer.log`), against the
  registration's estimate of about 15.

## `rlg-h100nvl-1`: Hopper

[Amendment 2](RLG-PREREG-AMENDMENT-2.md)'s Hopper box. Receipts: [`receipts/rlg-h100nvl-1/`](receipts/rlg-h100nvl-1/README.md).

- **The run.** One rented H100 NVL (95,830 MiB, driver 595.91.07, a PCIe link of at most gen 5 x16) on an Intel Xeon
  Gold 6548Y+ host with 128 logical CPUs visible and 527,823,060 kB of memory (`forensics.txt`, the process logs).
  experts4bit-qlora 0.58.1 at `b3ca0f93`, grouped-nf4-gemm 0.51.0 at `30adb1bf`, torch 2.8.0+cu128, transformers
  5.18.0, bitsandbytes 0.50.2 (each receipt's `versions`).
- **Registered first.** The protected branch `registration/rlg-a2` was created at 21:36:56Z with `b3ca0f93`, which is
  `ad9b44b5` plus Amendment 2's text and no other file (GitHub's record of the branch). The runner's log starts at
  21:39:09Z (`outer.log`). The staged `rlg_measure.py`, `rlg_reduce.py` and `rlg_run.sh`, and the shared driver's
  files, are the launch commit's bytes and `main`'s.
- **Timeline** (`outer.log`): the fetch ran from 21:39:42Z to 21:49:01Z and the eleven processes from 21:49:02Z, the
  last starting at 21:56:10Z. Every process exited 0, `--next` read `swaps=0 knobs=0 P1=HELD`, and the reducer wrote
  the verdict: `RLG done: 11 of 11 receipts`.
- **The reading:** in the table above. In the local replay, the fused path sits far nearer the reference than the fp32
  arm does on most statistics (median ratio 0.004); end to end, rho is above 1 on 20 of the 337. R1's loss is
  1.8996646, C1's 1.9039556 and F1's 1.8960102; R2 and RB repeat R1's, and C2 C1's.
- **Binding:** clean (`run_void` is empty), with the same checks as on `rlg-5090-2`. Every receipt records
  `bitsandbytes_imported_at_enable` and `cuda_initialized_at_enable` as false.
- **USD 0.94**, against Amendment 2's worst case of USD 8.60 for this box, for 1,165 s from launch to the launcher's
  finish (21:37:53Z to 21:57:18Z). The launcher's receipt, only in the receipt store, records both.

## `rlg-l40s-2`: Ada

[Amendment 3](RLG-PREREG-AMENDMENT-3.md)'s box: exactly Amendment 2's L40S box, rented again after `rlg-l40s-1`'s host
was refused. Receipts: [`receipts/rlg-l40s-2/`](receipts/rlg-l40s-2/README.md).

- **The run.** One rented L40S (46,068 MiB, driver 610.57.04, a PCIe link of at most gen 4 x16) on an Intel Xeon Gold
  6430 host with 128 logical CPUs visible and 527,938,628 kB of memory (`forensics.txt`, the process logs).
  experts4bit-qlora 0.58.1 at `fef36f1d`, grouped-nf4-gemm 0.51.0 at `30adb1bf`, torch 2.8.0+cu128, transformers
  5.18.0, bitsandbytes 0.50.2 (each receipt's `versions`).
- **Registered first.** The protected branch `registration/rlg-a3` was created at 21:46:02Z with `fef36f1d`, which is
  `b3ca0f93` plus Amendment 3's text and no other file (GitHub's record of the branch). The runner's log starts at
  21:47:42Z (`outer.log`). The staged kit files are the launch commit's bytes and `main`'s.
- **Timeline** (`outer.log`): the fetch ran from 21:48:26Z to 21:59:28Z and the eleven processes from 21:59:31Z, the
  last starting at 22:10:46Z. Every process exited 0, `--next` read `swaps=0 knobs=0 P1=HELD`, and the reducer wrote
  the verdict: `RLG done: 11 of 11 receipts`.
- **The reading:** in the table above. Its worst end-to-end statistic is the lowest of the three boxes' (1.103); in the
  replay its worst is 1.197. R1's loss is 1.8978873, C1's 1.9026065 and F1's 1.9013181; R2 and RB repeat R1's, and C2 C1's.
- **Binding:** clean (`run_void` is empty), with the same checks as on `rlg-5090-2`. Every receipt records
  `bitsandbytes_imported_at_enable` and `cuda_initialized_at_enable` as false.
- **The second strike, used.** By Amendment 3 this box was the L40S reading's second strike. It finished with its
  eleven receipts, so the strike rule did not stop the reading.
- **USD 0.31**, against Amendment 3's worst case of USD 3.60, for 1,582 s from launch to the launcher's finish
  (21:46:19Z to 22:12:41Z). The launcher's receipt, only in the receipt store, records both.

## `rlg-l40s-1`: not run, a host fault at the launcher's pre-flight

Amendment 2's first L40S box. Receipts: [`receipts/rlg-l40s-1/`](receipts/rlg-l40s-1/README.md).

- **What happened.** The launcher rented an L40S at 21:38:39Z from `b3ca0f93`. Its pre-flight measured the host's
  download rate from the model hub's CDN at 5.4 MB/s against the 20 MB/s gate, refused the host, never ran the lane's
  command and destroyed the instance at 21:45:23Z. The launcher records the run as NOT_RUN.
- **Nothing was installed or measured.** The runner's directory was never created: there is no tripwire line, no
  receipt and no verdict. The store holds only the launcher's files, and only its `registration.json` is public.
- **Cost: USD 0.066** (the launcher's receipt, only in the receipt store).
- **A strike.** A box that ends without its eleven receipts for a reason outside the kit is one of the registration's
  two strikes. Amendment 3, pushed at 21:46:02Z, named the one further rental the rule allows, `rlg-l40s-2`, before it
  started.

## `rlg-5090-1`: the kit fault, not a strike

The lane's first box. Receipts: [`receipts/rlg-5090-1/`](receipts/rlg-5090-1/README.md).

- **What happened.** One RTX 5090 (driver 595.91.07) on an AMD Ryzen 9 9950X host, launched from the registration's
  head `b73ead40` (pushed on `registration/rlg`; #2217 merged it as `303be915` with the same `bench/rlg/` tree). The
  tripwire, the model fetch and the dataset passed. `capture_R0` then exited 1 at its start-up, in `_load` ->
  `_environment` -> `enable_training_determinism()`: "E4B_TRAIN_DETERMINISTIC=1 must be enabled before any CUDA work:
  CUDA is already initialized" (`logs/capture_R0.log`). R0 failing stops the box, so the runner exited 32, which the
  launcher sees as 26 and recorded as HARNESS_ERROR.
- **No measurement exists.** It wrote no receipt and no verdict.
- **AGENTS.md section 10 also voids this run** (noted 2026-12-24, #2340): it installed package tree `f71b312b`, and
  `303be915` merged the lane on `95f594cf`, after #2207. Nothing rests on it.
- **Cost: USD 1.241**, most of it the model download, for 2,325 s from launch to the launcher's finish (17:46:03Z
  to 18:24:48Z; the instance was destroyed at 18:24:45Z). The launcher's receipt, only in the receipt store, records
  both.
- **A kit fault, not a strike.** `_load` imported transformers and experts4bit_qlora before it enabled the mode, and
  on a CUDA host importing the package imports bitsandbytes, whose import initialises CUDA (Amendment 1, "The cause";
  the package's side is #2218, fixed by #2220). The registration's two strikes are for a box that ends early for a
  reason outside the kit, so this box is not one.
- **Named before the next box.** Amendment 1, pushed on `registration/rlg-a1` with its text at 19:55:44Z, named the
  cause and changed the kit's start-up order (and hardened its model download) before `rlg-5090-2`'s runner log
  starts at 19:58:48Z. Nothing the registration measures moved.

## A GPU pre-flight between the first two boxes

Between `rlg-5090-1` and `rlg-5090-2` a shake rental ran the fixed kit on one RTX 5090 with a tiny random-weight stand-in for the
model. It was not a reading and measured nothing about Qwen3-30B-A3B; [Amendment 1](RLG-PREREG-AMENDMENT-1.md) ("The
pre-flight on a GPU") reports it: every main process exited 0 and bound, and each receipt recorded the two start-up
flags as false on CUDA. Its receipts are not published here.

## What it licenses

Each box is read alone. Each box's reducer `licence` lists P2's, P1's and the descriptions' rows. In the words of the
registration's licence table (`RLG-PREREG.md`, "What a result licenses") and of Amendment 2:

- **P1 HELD** (registration): "Under the lock, the fused training path (the MoE fusion alone) is within twice the
  fp32-expert envelope of the reference on every registered statistic, end to end and layer by layer: it may be cited
  as matching the reference's step-0 gradients on Qwen3-30B-A3B at this fixture, to the reference's own precision."
  Not licensed: "Training quality over steps, the live routing, other fixtures, models or families, the shipped
  defaults (P6), a defect smaller than the floors."
- **A HELD on another architecture** (Amendment 2): "P1 HELD on a box adds that architecture to the licence that the
  fused path matches the reference's gradients to the reference's own precision at this fixture, step 0." Amendment 3
  makes `rlg-l40s-2` exactly Amendment 2's L40S box, so the same sentence governs it.
- **P2 HELD** (registration): "The reference's training step repeats itself byte for byte on this box under
  `E4B_TRAIN_DETERMINISTIC=1`: a repeat of it is a valid control." Not licensed: "Determinism of any other path or
  card."
- **P3, P4, P5, P6 REPORTED** (registration): "No licence: descriptions." P3, P4 and P6 are REPORTED on every box.
- **Any UNTESTED or VOID** (registration): "Nothing is licensed by that prediction. One re-ask of the affected
  measurement may be registered by amendment, naming what made it UNTESTED or VOID." P5 is UNTESTED on every box
  because the gate passed, which is what the swaps wait for; there is nothing for them to localise.

Per box, then:

| box | architecture | P1 | what P1 licenses | P2 | what P2 licenses |
|---|---|---|---|---|---|
| `rlg-5090-2` | Blackwell (RTX 5090) | HELD | the registration's P1 licence, on Blackwell | HELD | a repeat of the reference's step is a valid control on this box |
| `rlg-h100nvl-1` | Hopper (H100 NVL) | HELD | Amendment 2: adds Hopper | HELD | the same, on this box |
| `rlg-l40s-2` | Ada (L40S) | HELD | Amendment 2 (by Amendment 3): adds Ada | HELD | the same, on this box |

So the licence that the fused path matches the reference's step-0 gradients on Qwen3-30B-A3B at this fixture, to the
reference's own precision, holds on Blackwell, Hopper and Ada, one card each. Each licence is a proposal a later pull
request may cite. This one changes no gate, no default and no code.

## What it does not show

- **One step, at step 0.** One forward and one backward with the registered adapter draw (B non-zero at std 1e-2). No
  optimizer step, no training over steps, no held-out evaluation.
- **A forced routing.** Every layer is handed R0's choice. The live routing, where the arms' own routers disagree on
  about 7% of decisions here (P4), is not what P1 reads. Under Variant A the router's branch of the gradient is cut in
  every arm; Variant B carries it and is reported only.
- **One card per architecture, one model, one fixture.** One RTX 5090, one H100 NVL and one L40S, each on one host;
  Qwen3-30B-A3B at one revision, 512 tokens of Alpaca text, one software stack (grouped-nf4-gemm at its pin, its
  default dgrad and delta routes). Nothing was read on another card of an architecture, another family or another text.
- **Each box against its own reference.** Each box captured its own lock, and its references' losses differ (R1 reads
  1.8813567, 1.8996646 and 1.8978873). The reading says the fused path is within the envelope on each card; it does not
  compare the cards with each other.
- **The MoE fusion alone is gated.** Arm F turns the four non-MoE fusions off. The shipped defaults (FS) were read
  against the same envelope and reported, not gated; on this load the q/k/v fusion did not engage.
- **Small defects.** Stage 0 measured the floors on its tiny CPU model: end to end, a one-layer LoRA-scaling error of 1%
  is not resolved and one of 2% is; in the local replay, 1% is and 0.5% is not. A smaller defect could pass.
- **Bugs in code every arm shares** are not seen: the epilogue, the router, and attention under arm F.
- **The envelope is not the truth.** Arm C is a more precise evaluation of the same quantized function; the rule asks
  that F be no further from R than twice C's distance from R. It does not say which arm is nearest exact arithmetic.
- **The package without #2220.** All three boxes installed the package tree from before the package fix; the kit's
  own start-up order did the enabling, and the deterministic mode is the registered one.
- **The MoEFactory reproduction** that motivated the lane was not run or compared.

## Where each number comes from

Every number above was recomputed from the receipts committed here by a script separate from the reducer, and agrees
with each box's `rlg_verdict.json`. The fields are the same in each reading box's directory (`receipts/rlg-5090-2/`,
`receipts/rlg-h100nvl-1/`, `receipts/rlg-l40s-2/`); `rlg-5090-2`'s are named here:

- **The verdict:** `rlg_verdict.json` (`verdicts`, `run_void`, `licence`); `bench/rlg/rlg_reduce.py` at `main` (sha256
  `bc42aafe...`, the same as the box's staged copy) run on a copy of the eleven receipts writes it byte for byte
  (sha256 `28168482...`; `rlg-h100nvl-1`'s `0a9764cc...`, `rlg-l40s-2`'s `b5246807...`), and its stdout equals each
  box's `logs/reduce.log`. `rlg_measure.py` and `rlg_run.sh` staged on each box are `main`'s too and the launch
  commit's (`STORE-ONLY.sha256`, "same bytes").
- **P1:** `receipts/step_F_A_{1,2}.json` and `receipts/step_C_A_1.json`: `stats.emb_grad` and `stats.layers[L].<stat>`
  (`d_R`, `d_C`, `ref_norm`) end to end, `replay.stats[L].<stat>` in the replay, `stats.loss` for the loss;
  `evidence.layers[L].unrouted` and `.unrouted_nonzero`; `receipts/step_R_A_1.json` `replay.equals_step`. The
  reducer's cells: `numbers.P1.draws.step_F_A_{1,2}` (`n_a`, `n_b`, `worst_a`, `worst_b`, `loss_reported`) and
  `numbers.P1.localisation`.
- **P2:** `hashes` (`loss`, `emb_grad`, `layers[L]`) of `receipts/step_R_A_{1,2}.json`, `step_C_A_{1,2}.json` and
  `step_F_A_{1,2}.json`; R0's in `receipts/capture_R0.json`; `numbers.P2_differing` and `numbers.C_differing`.
- **P3:** `receipts/step_F_B_1.json` against `receipts/step_C_B_1.json`, the same fields; `numbers.P3`.
- **P4:** `evidence.layers[L].would_be[call]` (`tokens`, `flipped`, `outside`, `rank_hist`, `own_sets_sha256`,
  `margins_flipped`) in `receipts/step_{R,C,F}_A_1.json`; `numbers.P4`.
- **P5:** `summary.txt` (`next: RLG_NEXT swaps=0 knobs=0 P1=HELD`); no `swaps_*.json` receipt.
- **P6:** `receipts/step_FS_A_1.json` against `receipts/step_C_A_1.json`, the same fields; `kernel_stats` for the
  counters; `numbers.P6`.
- **Binding:** `env`, `model`, `prep`, `ckpt_offload`, `fixture`, `versions`, `lock_file`, `adapters_sha256_now`,
  `evidence` and `kernel_stats` in each receipt.
- **Losses, peaks and times:** each receipt's `loss`, `peak_bytes` and `timings`; process start times in `outer.log`.
- **The box:** `forensics.txt` and the process logs' `host CPUs` line.
- **The cross-box table:** each box's `forensics.txt` (GPU, memory, driver, CPU), its tripwire line in `summary.txt`
  (the compute capability), and the fields above in its receipts.
- **Push and merge times:** GitHub's record of the `registration/rlg`, `registration/rlg-a1`, `registration/rlg-a2`
  and `registration/rlg-a3` branches and of #2217 and #2222.
- **Costs, launch-to-finish times and launcher statuses:** the launcher's receipts, which are only in the receipt
  store.

For `rlg-5090-1`: `summary.txt`, `outer.log`, `forensics.txt` and `logs/capture_R0.log` in `receipts/rlg-5090-1/`.
For `rlg-l40s-1`: the launcher's receipt (the pre-flight's measurement, the cost and the times), only in the receipt
store; `registration.json` in `receipts/rlg-l40s-1/`.
