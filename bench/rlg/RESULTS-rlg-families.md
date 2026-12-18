# RLG on three more families: OLMoE, Mixtral and Qwen3.6 (Amendment 4), P1 and P2 HELD on each

Registered in [`RLG-PREREG.md`](RLG-PREREG.md) (#2217) with [Amendment 1](RLG-PREREG-AMENDMENT-1.md) (#2222) and
[Amendment 4](RLG-PREREG-AMENDMENT-4.md), which registered the families; work item #2211. Amendment 4 was pushed alone
on the protected branch `registration/rlg-a4` at 22:48:52Z on 2026-12-16 (`255e9f1f`), and its kit at 00:07:45Z on
2026-12-17 (`dc3c6dc2`; GitHub's record of the branch), before its GPU pre-flight and its three boxes. Qwen3-30B-A3B's
readings, on three architectures, are [`RESULTS-rlg.md`](RESULTS-rlg.md) and stand on their own.

The question is the registration's: when every layer routes each token to the experts the reference chose, with the
reference's routing weights, is e4b's fused training path (`enable_fast_train`, the MoE fusion alone) as close to the
reference's training step as a more precise evaluation of the same quantized function is? One forward and one backward
of the expert LoRA at step 0, on 512 tokens of Alpaca text. Arm R is the per-expert reference in bf16, arm C the same
with fp32 expert compute, arm F the fused path with the four non-MoE fusions off, and arm FS the fused path as shipped.
For each statistic `d(X, R1) = ||X - R1|| / ||R1||` in fp64, the envelope is `e = d(C1, R1)`, and the rule is
`d(F, R1) <= 2e`. Amendment 4 asks it of `allenai/OLMoE-1B-7B-0924-Instruct` (16 layers, 64 experts, top-8),
`mistralai/Mixtral-8x7B-Instruct-v0.1` (32 layers, 8 experts, top-2) and `Qwen/Qwen3.6-35B-A3B` (40 layers, 256 experts,
top-8), with `1 + 7N` gated statistics end to end and `7N` in the local replay: 113 and 112, 225 and 224, 281 and 280.

**On all three families P1 and P2 read HELD, P3, P4 and P6 are descriptions and read REPORTED, and P5 reads UNTESTED:
the swaps run only after a P1 failure. Nothing is VOID, and no receipt was refused by a binding check.** Each box's
reducer wrote its verdict, and `bench/rlg/rlg_reduce.py` at the launch commit `dc3c6dc2`, the same bytes as the copy
every box staged and as this tree's, writes the same file, byte for byte, from each box's receipts and its staged
`rlg_family.env`, both committed here.

## The three readings side by side

Each box captured its own lock (R0) and is judged against its own reference and envelope, and each family has its own
adapters and token ids (its own shapes and tokenizer). "Ratio" is `d(F, R1) / e`, the bar is 2, and rho is
`d(F, C1) / e`. On every box F2 repeats F1 byte for byte, so the two draws read the same numbers.

| | `rlg-olmoe-5090-1` | `rlg-mixtral-l40s-1` | `rlg-qwen36-l40s-1` |
|---|---|---|---|
| model at revision | OLMoE-1B-7B-0924-Instruct `7f1c97f4` | Mixtral-8x7B-Instruct-v0.1 `eba92302` | Qwen3.6-35B-A3B `995ad96e` |
| layers / experts / top-k | 16 / 64 / 8 | 32 / 8 / 2 | 40 / 256 / 8 |
| routing weights the router hands the experts | bf16, not renormalised | fp32, renormalised | bf16, renormalised |
| experts4bit-qlora (launch commit) | `dc3c6dc2` | `dc3c6dc2` | `dc3c6dc2` |
| GPU, memory | RTX 5090, 32,607 MiB | L40S, 46,068 MiB | L40S, 46,068 MiB |
| architecture | Blackwell, sm_120 | Ada, sm_89 | Ada, sm_89 |
| driver | 580.82.09 | 595.99.02 | 595.91.07 |
| host CPU | AMD EPYC 7742 | Intel Xeon w9-3595X | Intel Xeon Platinum 8558 |
| receipts | 11 of 11 | 11 of 11 | 11 of 11 |
| P1(a), inside the bar end to end, each draw | 113 of 113 | 225 of 225 | 281 of 281 |
| worst end to end, each draw: ratio (rho) | 1.364 (1.240), layer 3 MoE output | 1.208 (1.288), layer 1 dL/d(down_lora_A) | 1.249 (1.371), layer 6 dL/d(gate_up_lora_A) |
| P1(b), inside the bar in the replay, each draw | 112 of 112 | 224 of 224 | 280 of 280 |
| worst in the replay, each draw: ratio (rho) | 1.131 (1.167), layer 13 dL/d(gate_up_lora_B) | 1.058 (1.107), layer 25 dL/d(routing weights) | 1.377 (1.330), layer 6 dL/d(routing weights) |
| median ratio, end to end / replay | 1.030 / 1.011 | 0.988 / 0.935 | 0.974 / 1.090 |
| unrouted-slice check: layers it read (unrouted experts) | 2 of 16 (2) | 0 of 32: vacuous, not evidence | 40 of 40 (1,766) |
| unrouted adapter slices with a gradient | 0 | none to read | 0 |
| the loss, reported: ratio (rho) | 0.031 (0.969) | 0.943 (1.943) | 0.418 (0.582) |
| **P1** | **HELD** | **HELD** | **HELD** |
| P2: R2's recorded tensors equal R1's; C2 equals C1 | 146 of 146; equal | 290 of 290; equal | 482 of 482; equal |
| **P2** | **HELD** | **HELD** | **HELD** |
| P3 (Variant B): beyond `2 x d(CB, RB)`; worst ratio (rho) | 0 of 113; 1.403 (1.818), layer 2 dL/d(down_lora_A) | 0 of 225; 1.249 (1.014), dL/d(embeddings) | 0 of 281; 1.937 (1.861), layer 34 MoE output |
| P3's loss: ratio (rho) | 0.495 (1.495) | 0.006 (1.006) | 1.854 (0.854) |
| P4: own top-k differs from the forced one, per router call, C1 / F1 | 3.70% / 4.06% (303 / 333 of 8,192) | 5.52% / 5.65% (904 / 926 of 16,384) | 15.60% / 16.33% (3,194 / 3,344 of 20,480) |
| P5 | UNTESTED | UNTESTED | UNTESTED |
| P6 (FS): beyond `2 x d(C1, R1)`; worst ratio (rho) | 0 of 113; 1.363 (1.237), layer 3 MoE output | 0 of 225; 1.880 (1.442), layer 1 dL/d(down_lora_A) | 0 of 281; 1.067 (0.968), layer 4 MoE output |
| P6's loss: ratio (rho) | 0.781 (0.219) | 0.912 (1.912) | 0.698 (0.302) |
| verdict file's sha256 (the box's, rewritten here byte for byte) | `11d21008...` | `1ecf7cf7...` | `1417ef46...` |
| cost, USD (worst case) | 0.343 (3.60) | 0.862 (4.00) | 1.361 (4.60) |

The P4 share is of N x 512 decisions per call (N layers of 512 tokens); R1 reads zero on every box, as it must. The losses are
reported and never gated: a single number's ratio does not concentrate the way a tensor's does (the registration's
Stage 0 read 0.86 to 30 times the envelope on the correct code across adapter draws). P2's tensor count is the
registration's nine per layer plus the loss and dL/d(embeddings); Qwen3.6's step adds three per layer at the experts'
boundary (below).

The three boxes cost USD 2.566 together, against Amendment 4's worst case of USD 12.20. The GPU pre-flight
([below](#the-gpu-pre-flight)) is not among them.

## What the shipped fusions did (P6)

Arm FS runs `enable_fast_train` with the four non-MoE fusions at their defaults, and each patches a family's modules or
refuses them by its own rules. FS's receipt records the counters (`kernel_stats`); the reducer lists what each patched
or refused (`numbers.P6.fusions`). The raw counters:

| fusion | counter | OLMoE | Mixtral | Qwen3.6 |
|---|---|---|---|---|
| RMSNorm | `patched` / `calls` / `fallback_calls` | 65 / 129 / 0 | 65 / 129 / 0 | 101 / 201 / 0 |
| rotary embedding | `patched_modules` / `calls` | 1 / 32 | 1 / 64 | 1 / **0** |
| q/k/v | `fused` / `refused` / `calls` | 0 / none / 0 | 0 / none / 0 | 0 / none / 0 |
| chunked loss | `patched` / `chunked_calls` / `small_calls` / `runtime_refusals` | 1 / 0 / 1 / 0 | 1 / 0 / 1 / 0 | 1 / 0 / 1 / 0 |
| the MoE fusion | `patched` / `skipped` / `recurrent_fallbacks` | 16 / none / none | 32 / none / none | 40 / none / 4 |

- **The fused RMSNorm engaged on all three:** every call it took ran fused, with no fallback. Its counts are each
  model's norms (two per layer and the final norm, plus OLMoE's 32 and Qwen3.6's 20 q/k norms), each run in the forward
  and again in the checkpoint's recompute but for the final norm.
- **The fused rotary ran on OLMoE and Mixtral, and not on Qwen3.6.** On OLMoE and Mixtral it ran twice per layer, in
  the forward and the recompute. On Qwen3.6 it replaced the modeling module's `apply_rotary_pos_emb` and ran no call:
  Qwen3.6 rotates 64 of each head's 256 dimensions (its config's `partial_rotary_factor` 0.25), and the wrapper hands
  any call outside the fused kernel's shapes to transformers' own rotary, which `calls` does not count.
- **The q/k/v fusion did nothing on any of the three.** At the launch commit it fuses only `Qwen3MoeAttention` modules
  (`experts4bit_qlora/engines/qkv_fuse.py`, `FUSED_ATTENTION_CLASSES`), so it neither fused nor refused a module here.
  On Qwen3-30B-A3B it refused all 48 layers ("q/k/v are not all LoRALinear").
- **The chunked loss did not chunk:** the step's one loss call ran the stock loss untouched on each family
  (`small_calls` 1), its fp32 logits being under the fusion's 1 GiB threshold (Qwen3.6's 512 x 248,320 included), as on
  Qwen3-30B-A3B.
- **On Qwen3.6 the fused path counts four recurrent fallbacks**, transformers' torch functions for the Gated DeltaNet
  layers (`causal_conv1d_fn`, `causal_conv1d_update`, `torch_chunk_gated_delta_rule`,
  `torch_recurrent_gated_delta_rule`), since neither flash-linear-attention nor causal-conv1d is installed. The
  registration's arms all run them alike.

So the non-MoE fusions that ran in arm FS were the RMSNorm on all three families and the rotary on OLMoE and Mixtral.
No licence: a description.

## The families' own points

- **The routers and the lock.** Every process, before `prepare()` installs anything, called each layer's stock router
  once and recorded what it returns: logits, weights, indices in that order on all three, with weights in bf16 on
  OLMoE and Qwen3.6 and in fp32 on Mixtral. R0's lock holds weights in that dtype at every layer (16, 32 and 40 of
  them), and every call of every layer's experts, in every process, was handed weights in that dtype. Mixtral's router
  jitter reads 0.0 in every receipt.
- **Mixtral's unrouted-slice check read nothing, and is not evidence.** Amendment 4 said so before the box started: at
  512 tokens and two of eight experts per token, every expert is expected to be routed. R0 and both F draws left no
  expert unrouted at any of the 32 layers, so the check had no slice to read (`unrouted_check.vacuous` is true), and the
  box's licence does not rest on it. On OLMoE the check read something at 2 of 16 layers (one unrouted expert each, at
  layers 6 and 7), and on Qwen3.6 at all 40 (1,766 unrouted experts); every such slice had no gradient in arm F.
  OLMoE's licence says the check read nothing at 14 of 16 layers and is not evidence there; Mixtral's, that it is not
  part of the family's evidence and read nothing at 32 of 32; Qwen3.6's needs no such line.
- **Qwen3.6's replay is read at the experts' boundary.** Its block adds a shared expert's gated output to the routed
  experts', so the replay, which runs the routed experts alone, is compared with what they did inside the step: their
  output, and the gradient that reached their own input. Each step records those per layer beside the block's tensors
  (482 hashed tensors against 2 + 9 x 40), and the replay's reference values are not the block's at any of the 40
  layers (their norms differ), where on OLMoE and Mixtral they are the block's at every layer. R1's replay equals its
  step's experts-boundary values byte for byte at all 40 layers (`replay.equals_step` is empty). The experts' input
  and output hooks fired once per layer in every process, and the reference's recompute of the experts' output equals
  its forward.
- **Qwen3.6's DeltaNet layers repeat themselves.** They ran transformers' own torch functions under
  `E4B_TRAIN_DETERMINISTIC=1`, and R2 and C2 repeat R1 and C1 byte for byte, so the backward through them is
  deterministic on this box, as Amendment 4 required for P2 to read.

## `rlg-olmoe-5090-1`: OLMoE on an RTX 5090

Receipts: [`receipts/rlg-olmoe-5090-1/`](receipts/rlg-olmoe-5090-1/README.md).

- **The run.** One rented RTX 5090 (32,607 MiB, driver 580.82.09, a PCIe link of at most gen 4 x16) on an AMD EPYC
  7742 host with 256 logical CPUs visible and 1,056,602,664 kB of memory (`forensics.txt`, the process logs). Every
  receipt's `versions`: experts4bit-qlora 0.58.1 at `dc3c6dc2`, grouped-nf4-gemm 0.51.0 at `30adb1bf`, torch
  2.8.0+cu128, transformers 5.18.0, bitsandbytes 0.50.2.
- **Timeline** (`outer.log`): the runner's log starts at 01:28:24Z; the fetch ran from 01:29:17Z to 01:30:46Z (13 GB on
  its first attempt) and the eleven processes from 01:30:47Z, the last starting at 01:35:16Z. Every process exited 0,
  `--next` read `swaps=0 knobs=0 P1=HELD`, and the reducer wrote the verdict: `RLG done: 11 of 11 receipts`.
- **P1.** End to end, 113 of 113 statistics are inside the bar in each draw. The largest is layer 3's MoE output,
  `d = 6.179e-3` against `e = 4.530e-3`, 1.364e (rho 1.240); the median is 1.030, 91 read above 1e and none above 1.5e;
  dL/d(embeddings) reads 1.056 (rho 1.014). In the replay, 112 of 112 are inside; the largest is layer 13's
  dL/d(gate_up_lora_B), `d = 4.913e-3` against `e = 4.344e-3`, 1.131e (rho 1.167), with a median of 1.011. rho is
  above 1 on 30 of the 113 (at most 1.240) and 41 of the 112 (at most 1.167). The loss: `d = 2.693e-5` against
  `e = 8.551e-4`, 0.031e (rho 0.969); R1's loss is 2.2578096, C1's 2.2597404 and F1's 2.2578704.
- **P2.** R2's 146 recorded tensors have R1's bytes, C2's equal C1's, and F2's equal F1's (not registered). R1's and
  RB's forward bytes equal R0's.
- **P3, P4, P6** as in the table. P4: 15 of the 16 layers have a token whose own choice differs in C1 and F1 (layer 0
  has none); every forced expert outside an own top-8 sits at the own order's ranks 9 to 16; the own bf16 margin
  `l(8) - l(9)` of those tokens is at most 0.039 (C1) and 0.032 (F1), with a median of 0.0039, and 49 of C1's 303 and
  62 of F1's 333 are exact ties. Not registered, for reference: FS reads 333 per call, CB 332 and FB 351. P6's loss:
  FS's 2.2593179.
- **Binding:** clean (`run_void` is empty). Arm C switched all 16 expert bases to fp32, `enable_fast_train` patched 16
  in F and FS and routed all 16 checkpointed layers (reentrant).
- **USD 0.343**, against a worst case of USD 3.60, for 605 s from launch to the launcher's finish (01:26:34Z to
  01:36:39Z; the instance was destroyed at 01:36:36Z). The launcher's receipt, only in the receipt store, records both.

The largest multiple of the envelope per statistic, over the 16 layers:

| statistic | end to end | at layer | rho there | local replay | at layer | rho there |
|---|---|---|---|---|---|---|
| the MoE block's output | 1.364 | 3 | 1.240 | 1.034 | 5 | 0.951 |
| dL/d(MoE block's input) | 1.052 | 0 | 1.005 | 1.059 | 6 | 0.837 |
| dL/d(routing weights) | 1.211 | 1 | 1.052 | 1.071 | 6 | 0.949 |
| dL/d(gate_up_lora_A) | 1.040 | 4 | 0.960 | 0.984 | 2 | 0.968 |
| dL/d(gate_up_lora_B) | 1.048 | 4 | 1.004 | 1.131 | 13 | 1.167 |
| dL/d(down_lora_A) | 1.256 | 2 | 1.167 | 1.093 | 6 | 1.081 |
| dL/d(down_lora_B) | 1.045 | 3 | 0.987 | 0.992 | 13 | 1.025 |

The envelopes run from 4.53e-3 (layer 3's MoE output) to 6.10e-2 end to end, and from 3.06e-3 to 7.72e-3 in the replay.

## `rlg-mixtral-l40s-1`: Mixtral on an L40S

Receipts: [`receipts/rlg-mixtral-l40s-1/`](receipts/rlg-mixtral-l40s-1/README.md).

- **The run.** One rented L40S (46,068 MiB, driver 595.99.02, a PCIe link of at most gen 4 x16) on an Intel Xeon
  w9-3595X host with 120 logical CPUs visible and 527,617,248 kB of memory (`forensics.txt`, the process logs). The
  same versions as above in every receipt.
- **Timeline** (`outer.log`): the runner's log starts at 01:30:00Z; the fetch ran from 01:30:55Z to 02:11:55Z (87 GB on
  its first attempt, 41 minutes of the 60 the fetch is allowed) and the eleven processes from 02:11:58Z, the last
  starting at 02:16:48Z. Every process exited 0, `--next` read `swaps=0 knobs=0 P1=HELD`, and the reducer wrote the
  verdict: `RLG done: 11 of 11 receipts`.
- **P1.** End to end, 225 of 225 are inside the bar in each draw. The largest is layer 1's dL/d(down_lora_A),
  `d = 0.2717` against `e = 0.2250`, 1.208e (rho 1.288); the median is 0.988, 54 read above 1e and none above 1.5e;
  dL/d(embeddings) reads 0.986 (rho 0.883). In the replay, 224 of 224 are inside; the largest is layer 25's
  dL/d(routing weights), `d = 6.217e-3` against `e = 5.877e-3`, 1.058e (rho 1.107), with a median of 0.935 and 6 above
  1e. rho is above 1 on 189 of the 225 (at most 1.288) and on 218 of the 224 (at most 1.640): in the replay the fused
  path sits further from the fp32 arm than the reference does on nearly every statistic, by less than the bar allows,
  and nearer the reference than the fp32 arm on most. The loss: `d = 1.786e-3` against `e = 1.893e-3`, 0.943e (rho
  1.943); R1's loss is 8.7384586, C1's 8.7219143 and F1's 8.7540674.
- **P2.** R2's 290 recorded tensors have R1's bytes, C2's equal C1's, and F2's equal F1's (not registered). R1's and
  RB's forward bytes equal R0's.
- **P3, P4, P6** as in the table. P4: 31 of the 32 layers have a flip in C1 and F1 (layer 0 none); of the forced
  experts outside an own top-2, 906 (C1) and 922 (F1) sit at the own order's ranks 3 and 4, and 2 and 9 beyond rank 4;
  the own margin `l(2) - l(3)` of those tokens is at most 0.680 (C1) and 0.594 (F1), with medians of 0.059 and 0.055,
  and 31 and 29 are exact ties. Not registered: FS reads 947 per call, CB 1,260 and FB 1,257. P6's largest, 1.880 at
  layer 1's dL/d(down_lora_A), is the shipped defaults' nearest approach to twice the envelope on these boxes; P6 has
  no bar. FS's loss is 8.7535543.
- **Binding:** clean (`run_void` is empty). Arm C switched all 32 expert bases, F and FS patched 32 and routed all 32
  checkpointed layers.
- **USD 0.862**, against a worst case of USD 4.00, for 3,031 s from launch to the launcher's finish (01:27:20Z to
  02:17:51Z; the instance was destroyed at 02:17:44Z), most of it the model's download. The launcher's receipt, only in
  the receipt store, records both.

The largest multiple of the envelope per statistic, over the 32 layers:

| statistic | end to end | at layer | rho there | local replay | at layer | rho there |
|---|---|---|---|---|---|---|
| the MoE block's output | 1.000 | 27 | 1.042 | 0.983 | 25 | 1.112 |
| dL/d(MoE block's input) | 0.999 | 20 | 1.022 | 0.972 | 27 | 1.096 |
| dL/d(routing weights) | 1.074 | 21 | 1.046 | 1.058 | 25 | 1.107 |
| dL/d(gate_up_lora_A) | 1.070 | 3 | 1.087 | 0.910 | 25 | 1.136 |
| dL/d(gate_up_lora_B) | 1.014 | 19 | 1.014 | 0.990 | 25 | 1.257 |
| dL/d(down_lora_A) | 1.208 | 1 | 1.288 | 1.010 | 28 | 1.263 |
| dL/d(down_lora_B) | 1.057 | 31 | 1.054 | 0.907 | 28 | 1.120 |

The envelopes run from 3.39e-3 (layer 1's MoE output) to 0.526 (layer 2's dL/d(gate_up_lora_A)) end to end, and from
3.37e-3 to 1.36e-2 in the replay. End to end the backward's envelopes are wide: arm C's gradients sit at a median of
0.44 to 0.45 (relative) from the reference's for every gradient statistic, so the bar there admits a candidate up to
about 0.9 away. The replay's envelopes are tight, and that is where the reading is sharp (see
[what it does not show](#what-it-does-not-show)).

## `rlg-qwen36-l40s-1`: Qwen3.6 on an L40S

Receipts: [`receipts/rlg-qwen36-l40s-1/`](receipts/rlg-qwen36-l40s-1/README.md).

- **The run.** One rented L40S (46,068 MiB, driver 595.91.07, a PCIe link of at most gen 4 x16) on an Intel Xeon
  Platinum 8558 host with 192 logical CPUs visible and 2,113,417,928 kB of memory (`forensics.txt`, the process logs).
  The same versions in every receipt; the process bound was Amendment 4's 3,600 s (`family.vars`).
- **Timeline** (`outer.log`): the runner's log starts at 01:30:27Z; the fetch ran from 01:31:25Z to 01:53:31Z (67 GB on
  its first attempt) and the eleven processes from 01:53:35Z, the last starting at 02:19:17Z. Every process exited 0,
  `--next` read `swaps=0 knobs=0 P1=HELD`, and the reducer wrote the verdict: `RLG done: 11 of 11 receipts`.
- **P1.** End to end, 281 of 281 are inside the bar in each draw. The largest is layer 6's dL/d(gate_up_lora_A),
  `d = 0.3154` against `e = 0.2524`, 1.249e (rho 1.371); the median is 0.974, 105 read above 1e and none above 1.5e;
  dL/d(embeddings) reads 1.120 (rho 1.314). In the replay, at the experts' boundary, 280 of 280 are inside; the largest
  is layer 6's dL/d(routing weights), `d = 7.251e-3` against `e = 5.266e-3`, 1.377e (rho 1.330), with a median of 1.090
  and 258 above 1e. rho is above 1 on 134 of the 281 (at most 1.381) and 160 of the 280 (at most 1.330). The loss:
  `d = 5.062e-3` against `e = 1.210e-2`, 0.418e (rho 0.582); R1's loss is 2.5897408, C1's 2.5584052 and F1's
  2.5766311.
- **P2.** R2's 482 recorded tensors have R1's bytes, C2's equal C1's, and F2's equal F1's (not registered). R1's and
  RB's forward bytes equal R0's.
- **P3, P4, P6** as in the table. P4: 39 of the 40 layers have a flip in C1 and F1 (layer 0 none), at most 157 (C1)
  and 168 (F1) in one layer, both at layer 39; of the forced experts outside an own top-8, 3,294 (C1) and 3,435 (F1)
  sit at ranks 9 to 16, and 27 and 1 beyond rank 16; the own margin `l(8) - l(9)` is at most 0.156 (C1) and 0.188
  (F1), with a median of 0.0156, and 1,534 of C1's 3,194 and 1,585 of F1's 3,344 are exact ties. Not registered: FS
  reads 3,309 per call, CB 4,038 and FB 4,171. P3's largest, 1.937 at layer 34's MoE output under Variant B, has no
  bar. FS's loss is 2.5678678.
- **Binding:** clean (`run_void` is empty). Arm C switched all 40 expert bases, F and FS patched 40 and routed all 40
  checkpointed layers.
- **USD 1.361**, against a worst case of USD 4.60, for 3,284 s from launch to the launcher's finish (01:28:05Z to
  02:22:49Z; the instance was destroyed at 02:22:48Z). The launcher's receipt, only in the receipt store, records both.

The largest multiple of the envelope per statistic, over the 40 layers (the replay's first two rows are the routed
experts' output and input gradient):

| statistic | end to end | at layer | rho there | local replay | at layer | rho there |
|---|---|---|---|---|---|---|
| the MoE block's output | 1.065 | 5 | 0.965 | 1.126 | 7 | 0.996 |
| dL/d(MoE block's input) | 1.076 | 0 | 1.277 | 1.146 | 6 | 0.945 |
| dL/d(routing weights) | 1.176 | 0 | 1.358 | 1.377 | 6 | 1.330 |
| dL/d(gate_up_lora_A) | 1.249 | 6 | 1.371 | 1.177 | 3 | 1.120 |
| dL/d(gate_up_lora_B) | 1.090 | 4 | 1.260 | 1.277 | 3 | 1.266 |
| dL/d(down_lora_A) | 1.111 | 5 | 1.288 | 1.219 | 8 | 1.238 |
| dL/d(down_lora_B) | 1.059 | 0 | 1.237 | 1.211 | 3 | 1.158 |

The envelopes run from 5.40e-3 (layer 0's MoE output) to 0.326 (layer 11's dL/d(routing weights)) end to end, with
medians of 0.26 to 0.27 for every gradient statistic, and from 4.45e-3 to 7.83e-3 in the replay.

## Binding: clean on all three

Every box's `run_void` is empty: every check in the registration's binding list, with each family's numbers, passed in
every process. Among them, besides the family points above:

- **The environment:** `E4B_TRAIN_DETERMINISTIC=1`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `E4B_ABSMAX_DQ=0`, every other e4b
  knob unset, TF32 off and fp32 matmul precision `highest` at the start and at the receipt; in arm F the four fusions at
  0, in FS at their defaults. Every receipt records `bitsandbytes_imported_at_enable` and `cuda_initialized_at_enable`
  as false.
- **The family:** each receipt's family block equals the table's row in `rlg_family.py` for the staged family, the
  revision is the snapshot loaded, and the layer, expert and top-k counts are the family's.
- **The lock took:** every process read its box's R0 lock (`lock_file`); in every layer the router ran, the experts ran
  to the end, saw the forced indices and weights in every call, and their rows per expert equalled `bincount` of the
  forced indices; each leaf and each captured gradient arrived once.
- **The reference's recompute equals its forward** in arms R and C, and R1 and RB reproduce R0's forward.
- **The adapters and token ids** are R0's bytes in every process (each family's own draw from the registered generators
  and its own tokenizer).

## Also recorded, with no bar

These were not predicted and license nothing. The steps are instrumented (hooks, captures, hashing), so their times
are not a speed reading.

- **Peak allocation** (`peak_bytes`) against Amendment 4's estimates: OLMoE 5.02 to 5.26 GiB (estimate 7.0 to 7.7);
  Mixtral 29.20 GiB in every process, the figure RFM's box measured for the same load alone (estimate 30.2 to 32.6);
  Qwen3.6 24.31 GiB (R and C, Variant A) to 29.66 GiB (CB), with R0 and RB at 29.63, above the estimate of 27.1. The
  allocator's reserved peak (`memory.max_reserved_bytes`) is at most 5.49, 30.33 and 29.87 GiB. Every process fit its
  card.
- **Times** (`timings`): loads of 5.1 to 5.8 s (OLMoE), 16.6 to 17.1 s (Mixtral) and 23.5 to 28.8 s (Qwen3.6). Steps
  of 1.8 to 10.5 s, 2.1 to 3.7 s and 10.1 to 42.3 s; Qwen3.6's reference and fp32 steps took 37 to 42 s, its fused ones
  10 to 23 s. Replays of 3.7 to 6.7 s, 1.2 to 3.6 s and 34.2 to 71.9 s. Mixtral's model download (41 minutes) took
  most of its box.
- **The fused path's dgrad route** (`DGRAD_STATS` in F and FS): the kernel on OLMoE (64) and Qwen3.6 (160), the dense
  route on Mixtral (128).
- **The order.** Amendment 4 put `rlg-olmoe-5090-1` first. The launcher started it at 01:26:34Z, the Mixtral box at
  01:27:20Z and the Qwen3.6 box at 01:28:05Z, all after the pre-flight's last line (01:24:59Z), so the three ran side by
  side.

## The GPU pre-flight

Amendment 4 ("The GPU pre-flight, before each family's first box") required a shake on one GPU before the paid boxes:
every `rlg_measure.py` process the box runs, both swaps and one knob toggle, at the launch commit, on a tiny
random-weight stand-in for each family built on the GPU's host with the real checkpoint's tensor names and tokenizer
(`bench/rlg/preflight/`). It was not a reading and measured nothing about the real models; its receipts are not
published here.

- **The first attempt** (`rlgp4-x-1`, one RTX 5090) ended with code 30 at the dataset step, one second after it began
  and after the install, the decoder check and the kit's extract (00:41:29Z to 00:42:23Z): nothing of RLG had run. The
  same pinned dataset build had passed on every RLG box that reached it, and the second attempt built it on another
  host. About USD 0.12.
- **The second attempt** (`rlgp4-x-2`, one RTX 5090 on another host) ran from 00:46:56Z to 01:24:59Z and read
  `PREFLIGHT OK` for all three families: every process exited 0, the reducer bound every receipt, P2 held and arm C
  repeated itself on CUDA (on the Qwen3.6 stand-in through the DeltaNet layers' torch path), R1's replay equalled its
  step, the probe read the table's outputs and weights dtype (fp32 on Mixtral's stand-in), and a swap ran at every
  layer. The stand-ins' P1 read HELD, reported only. About USD 0.60.

## What it licenses

Each box is read alone, with the registration's rules and Amendment 4's counts. In the words of Amendment 4's licence
table ("What a result licenses, per family") and the registration's:

- **P2 HELD, P1 HELD** (Amendment 4): "P1's licence on that family: within twice the fp32-expert envelope on every
  registered statistic, end to end and layer by layer, at this fixture, step 0, on that card. On Mixtral the licence
  does not rest on the unrouted-slice check, which is not part of its evidence." Each box's reducer writes the
  registration's P1 licence with the family's model named, "this box alone; Qwen3-30B-A3B's readings stand on their
  own".
- **P2 HELD** (registration): "The reference's training step repeats itself byte for byte on this box under
  `E4B_TRAIN_DETERMINISTIC=1`: a repeat of it is a valid control." Not licensed: "Determinism of any other path or
  card."
- **P3, P4, P5, P6** (registration): "No licence: descriptions." P3, P4 and P6 are REPORTED on every box; on a family,
  P6 describes the fusions that engaged there (Amendment 4). P5 is UNTESTED because the gate passed: there was nothing
  for the swaps to localise.
- **The unrouted-slice check** (Amendment 4): where it read nothing at some layer, the box's licence says at how many.

Per box, then:

| box | family, card | P1 | what P1 licenses | P2 | what P2 licenses |
|---|---|---|---|---|---|
| `rlg-olmoe-5090-1` | OLMoE-1B-7B-0924-Instruct, RTX 5090 | HELD | the P1 licence on OLMoE at this fixture, step 0, on this card; the unrouted-slice check read nothing at 14 of 16 layers | HELD | a repeat of the reference's step is a valid control on this box |
| `rlg-mixtral-l40s-1` | Mixtral-8x7B-Instruct-v0.1, L40S | HELD | the P1 licence on Mixtral at this fixture, step 0, on this card, not resting on the unrouted-slice check (it read nothing at 32 of 32 layers) | HELD | the same, on this box |
| `rlg-qwen36-l40s-1` | Qwen3.6-35B-A3B, L40S | HELD | the P1 licence on Qwen3.6 at this fixture, step 0, on this card, the replay read at the experts' boundary | HELD | the same, on this box |

So the licence that the fused path matches the reference's step-0 gradients under the lock, to the reference's own
precision, now holds on four families: Qwen3-30B-A3B on Blackwell, Hopper and Ada (`RESULTS-rlg.md`), OLMoE on
Blackwell, and Mixtral and Qwen3.6 on Ada, one card each. Each licence is a proposal a later pull request may cite.
This one changes no gate, no default and no code.

## What it does not show

- **One step, at step 0, one card per family.** One forward and one backward with the registered adapter draw (B
  non-zero at std 1e-2); no optimizer step, no training over steps, no held-out evaluation. OLMoE was read on an RTX
  5090 only, Mixtral and Qwen3.6 on an L40S only, each on one host.
- **A forced routing.** Every layer is handed R0's choice. The live routing, where the arms' own routers would have
  chosen otherwise on 4 to 6% of the decisions on OLMoE and Mixtral and on about 16% on Qwen3.6 (P4), is not what P1
  reads. Under Variant A the router's branch of the gradient is cut in every arm; Variant B carries it and is reported
  only.
- **Wide end-to-end envelopes on Mixtral and Qwen3.6.** On these two the fp32 arm's backward lands far from the
  reference's: arm C's gradients sit at a median of 0.44 to 0.45 (Mixtral) and 0.26 to 0.27 (Qwen3.6) from R1's, end to
  end, against 0.045 to 0.056 on OLMoE. Twice those admits a candidate up to about 0.9 and 0.5 away, so clause (a)
  separates little there. Clause (b), the local replay, whose envelopes run from 3.1e-3 to 1.4e-2 across the three
  boxes, is the sharp reading, and it held. The registration names no floor or ceiling on the envelope, and none is
  applied here.
- **Mixtral's loss is high.** R1's loss on Mixtral is 8.738, against 2.258 on OLMoE, 2.590 on Qwen3.6 and 1.88 to 1.90
  on Qwen3-30B-A3B, at the same rendered text, with the registered adapter law on each family's shapes. The reading
  compares the arms' gradients at one step and does not say why the model's loss is what it is.
- **Each box against its own reference.** Each box captured its own lock and drew its own family's adapters; nothing
  is compared across families or cards.
- **The MoE fusion alone is gated.** The shipped defaults (FS) were read against the same envelope and reported, not
  gated; the q/k/v fusion did not engage on any of the three, and the rotary did not run on Qwen3.6.
- **Small defects.** Stage 0's floors were measured on Qwen3-30B-A3B's tiny CPU stand-in, not on these families. A
  defect smaller than the envelope allows could pass.
- **Bugs in code every arm shares** are not seen: the epilogue, the router, attention and the DeltaNet layers.
- **The envelope is not the truth.** Arm C is a more precise evaluation of the same quantized function; the rule asks
  that F be no further from R than twice C's distance from R. It does not say which arm is nearest exact arithmetic.

## Where each number comes from

Every number above was recomputed from the receipts committed here by a script separate from the reducer, and agrees
with each box's `rlg_verdict.json`. The fields are the same in each box's directory (`receipts/rlg-olmoe-5090-1/`,
`receipts/rlg-mixtral-l40s-1/`, `receipts/rlg-qwen36-l40s-1/`):

- **The verdict:** `rlg_verdict.json` (`verdicts`, `run_void`, `licence`, `family`); `bench/rlg/rlg_reduce.py` at
  `dc3c6dc2` (sha256 `a2673501...`, the same as each box's staged copy and this tree's), with `rlg_family.py` beside it,
  run on a fresh copy of the eleven receipts and the staged `rlg_family.env` writes it byte for byte (sha256
  `11d21008...`, `1ecf7cf7...` and `1417ef46...`), and its stdout equals each box's `logs/reduce.log`. The same receipts
  without `rlg_family.env` read VOID on every prediction. The staged kit files are the launch commit's
  (`STORE-ONLY.sha256`, "same bytes").
- **P1:** `receipts/step_F_A_{1,2}.json` and `receipts/step_C_A_1.json`: `stats.emb_grad` and `stats.layers[L].<stat>`
  (`d_R`, `d_C`, `ref_norm`) end to end, `replay.stats[L].<stat>` in the replay, `stats.loss` for the loss;
  `evidence.layers[L].unrouted` and `.unrouted_nonzero`; `receipts/step_R_A_1.json` `replay.equals_step`. The
  reducer's cells: `numbers.P1.draws.step_F_A_{1,2}` (`n_a`, `n_b`, `worst_a`, `worst_b`, `loss_reported`,
  `unrouted_check`) and `numbers.P1.localisation`.
- **P2:** `hashes` (`loss`, `emb_grad`, `layers[L]`) of `receipts/step_R_A_{1,2}.json`, `step_C_A_{1,2}.json` and
  `step_F_A_{1,2}.json`; R0's in `receipts/capture_R0.json`; `numbers.P2_differing` and `numbers.C_differing`.
- **P3:** `receipts/step_F_B_1.json` against `receipts/step_C_B_1.json`, the same fields; `numbers.P3`.
- **P4:** `evidence.layers[L].would_be[call]` (`tokens`, `flipped`, `outside`, `rank_hist`, `own_sets_sha256`,
  `margins_flipped`) in `receipts/step_{R,C,F}_A_1.json`; `numbers.P4`.
- **P5:** `summary.txt` (`next: RLG_NEXT swaps=0 knobs=0 P1=HELD`); no `swaps_*.json` receipt.
- **P6:** `receipts/step_FS_A_1.json` against `receipts/step_C_A_1.json`, the same fields; its `kernel_stats` for the
  counters (`RMSNORM_TRAIN_STATS`, `ROPE_TRAIN_STATS`, `TRAIN_QKV_STATS`, `CHUNKED_LM_LOSS_STATS`, `FAST_TRAIN_STATS`);
  `numbers.P6`, with `numbers.P6.fusions`.
- **The families' points:** each receipt's `family` block (the probe's `outputs`, `weights_dtype`, `jitter_noise`,
  `shared_expert`), `capture_R0.json`'s `lock_weights_dtypes`, `evidence.layers[L].weights_dtypes`, and on Qwen3.6
  `hashes.layers[L]` (`experts_out`, `experts_in_grad`, `experts_out_grad`), `evidence.layers[L].fires` (`xin`, `xout`)
  and `.experts_out_recompute_equal`, and the `ref_norm` of `replay.stats[L]` against `stats.layers[L]`.
- **Binding:** `env`, `model`, `prep`, `ckpt_offload`, `fixture`, `versions`, `family`, `lock_file`,
  `adapters_sha256_now`, `evidence` and `kernel_stats` in each receipt.
- **Losses, peaks and times:** each receipt's `loss`, `peak_bytes`, `memory` and `timings`; process start times in
  `outer.log`.
- **The box:** `forensics.txt` and the process logs' `host CPUs` line; the compute capability in `summary.txt`'s
  tripwire line.
- **Push times:** GitHub's record of the `registration/rlg-a4` branch.
- **Costs, launch-to-finish times, the pre-flight's times, codes and costs:** the launcher's receipts and the
  pre-flight's own logs, which are only in the receipt store.
