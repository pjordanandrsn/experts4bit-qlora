# HTG: hybrid training reads the gate_up input from the token rows instead of expanding it to one row per (token, expert) (e4b against itself; registered before the change is written and before any run)

Registered 2026-12-16 against experts4bit-qlora `23d3bda3a2e543aea9718b7b1803ac3630d15002` and grouped-nf4-gemm
`f0f78573e8a8fee5ee3dcced55f00af9b65c24ac` (both `main`).

The first registered text (`b2cf0f18`) was pushed before any code for arm T was written. This text replaces it on review, before
merge, while the change was being written. CPU emulations with stand-in kernels were run during that review; they are not
receipts. The Level 1 bars were set with them in view. Every Level 2 bar was set with no measurement from a box.

- **Lane: HTG** (hybrid token gather), named by the maintainer at registration. It has no P-number.
- **Issue: #2191.** It is the work item, and it authorizes no run.
- **Budget:** one RTX 5090 and at most $5 in total, by the owner line on the issue (2026-12-16). Level 1 needs no box.
- The bars below are frozen when this document merges. A change after that is a dated amendment in a sibling file.

## The question

`engines/hybrid_train.py` builds `x_rows`, an fp32 copy of the layer input with one row per (token, expert) assignment
(`_train_forward`, lines 241-244), and each bus then gathers its own rows out of that copy (`_HybridProjFn.forward`, line 149).
If each bus gathers straight from the token rows through a composed index, is the layer's output the same bytes, how far does the
gradient to the layer input move, and how much less does one layer's forward allocate?

It is a memory question. No speed claim is made and no default moves on this lane.

## What exists today (read from source at the pinned commit)

- `row_token = arange(t * k) // k` (241); `x_rows = x.index_select(0, row_token).to(torch.float32)` (244): `[t * k, K]` fp32.
- The gate_up projection takes `x_rows` (245). Per bus it gathers `x_rows.index_select(0, rr).index_select(0, order)` (149) and
  casts to fp32 for the DRAM bus (154) or bf16 for the hot and cold buses (159).
- The projection saves indices only (`ctx.plan = plan`, 164). The module docstring (25, 38-39) says it saves its input; this
  document follows the code. Its backward returns an fp32 `[t * k, K]` gradient (174-192), and autograd folds it to token rows
  through the backward of the cast and of `index_select(0, row_token)`.
- The gate_up LoRA delta takes `x_rows.to(cd)` (247) and gathers `x_rows.index_select(0, order)` into its padded block (218-226).
- `x_rows` is a local of `_train_forward`, so it is live until the function returns, through the down projection and its delta.
  Nothing in the graph retains it.
- At bf16 and fp16, arm R makes further `[t * k, K]` copies that arm T does not: the gather before the fp32 cast (244), the
  intermediate `x_rows.index_select(0, rr)` and the fp32 `xb` (149), `xb.to(torch.bfloat16)` (159), and `x_rows.to(cd)` (247).
  At fp32 the gather at 244 is `x_rows` itself and 247 makes no copy.
- The down projection's input `h` is already one row per assignment (251). **It is out of scope and must not change.**
- grouped-nf4-gemm's `gather_div=` reads token rows in place for the serving path (`hot_residency.py`). It cannot serve here: the
  kernel refuses it unless every group is one row (`kernel/nf4_grouped.py`, 1916-1917). No kernel change is registered.

## The arms

One build, one switch. `enable_hybrid_train` reads it once and binds it to each patched module; the receipt records it.
`_train_forward` takes the arm and a counter dictionary as arguments (`gather`, `stats`), which is how Level 1 and the standalone
calls of Level 2 select an arm without enabling. `hybrid_train_stats(model)` reads the counters back.

| arm | `E4B_HYBRID_TRAIN_GATHER` | what runs |
|---|---|---|
| **R** | `rows` (the default, and the value when unset) | today's body, unchanged but for the entry counter |
| **T** | `tokens` | the composed index, as specified below |

Any other value raises at enable time.

**Arm T, exactly:**

1. `x_rows` is not built. `row_token` is not built.
2. The gate_up projection takes `x` (`[t, K]`, compute dtype) and `k`. Per bus its forward gathers `x.index_select(0, tok)` with
   `tok = _token_index(rr, order, k)`, defined as `(rr // k).index_select(0, order)`, then applies the same per-bus cast as arm R.
   `rr // k` is `row_token[rr]` because rows are token-major and slot-minor (the comment at lines 258-261).
3. Its backward computes the same per-bus fp32 `[t * k, K]` gradient as arm R, folds it with `_fold_rows(g, t, k)`, defined as
   `g.view(t, k, K).sum(dim=1)` in fp32, casts once to `x`'s dtype and returns that.
4. The gate_up LoRA delta gathers `_GatherTokenRows.apply(x, order, k)` (`engines/batched.py`, the gather with the fixed-axis
   backward) in place of `x_rows.to(cd)` then `index_select(0, order)`. Nothing else in `_lora_delta` moves.
5. The down projection and its delta call the same code as arm R with no token index.
6. `_token_index` and `_fold_rows` are module-level helpers, so a test can replace them.
7. A compute dtype other than bf16, fp16 or fp32 is refused by name: at enable time when the module declares one, else at the first
   training call.

## What is and is not claimed to be the same

- **Forward: the same bytes.** Each bus receives the same rows in the same order. The casts agree: arm R goes compute dtype to
  fp32 to the bus dtype, arm T goes compute dtype to the bus dtype, and for bf16, fp16 or fp32 the detour through fp32 changes no
  value.
- **Adapter gradients at the same layer, for a fixed upstream gradient on that layer's output: the same bytes** wherever arm R
  reproduces itself. They depend on the padded block and on the delta's upstream gradient, and neither moves.
- **Gradient to the layer input: byte identity is not claimed.** Arm R adds the projection's and the delta's gradients per
  assignment row in fp32, casts to the compute dtype, then folds `k` rows per token. Arm T folds the projection's gradient in fp32
  and casts once, folds the delta's gradient in the compute dtype, and adds the two. The association differs wherever `k` > 1,
  and at bf16 and fp16 the cast falls in a different place at any `k`. Only `k` = 1 at fp32 is the same sum.
- **So, in a full backward, only the last patched layer's adapter gradients are claimed byte-equal.** Every layer below it sits
  downstream of a patched layer's input gradient. No loss curve is claimed byte-equal.
- **Reproducibility is measured, not assumed.** Every comparison between arms is read beside each arm compared with itself on the
  same inputs (the self-pairs). The module's own docstring records CUDA scatter nondeterminism as an open defect; this lane does
  not claim to fix it and does not count it against arm T.

## Level 1: CPU, torch only (lands with the change, in a new file `tests/test_hybrid_token_gather.py`)

The tests run the SHIPPED `_make_plan`, `_HybridProjFn`, `_lora_delta` and `_train_forward` in both arms. Stand-in `nf4_grouped` and
`cpu_grouped` modules (dense matrices behind the kernels' signatures) are injected with `monkeypatch`, so the real kernels are
restored for other suites. The file has no skip path: its imports are plain, so a missing piece fails collection.
`tests/test_hybrid_train.py` is not it: that file skips without the kernels.

Routings: seeded, covering every bus mix, a bus with no rows, a token whose experts all sit on one bus, and at least one routing
with rows on all three buses; `k` in {1, 2, 8}; `x` in bf16, fp16 and fp32; at least 64 tokens and a hidden width of at least 64.

- **L1-a forward.** `_train_forward`'s output in arm T equals arm R's as bytes, under grad and under `no_grad`, with seeded
  non-zero adapters. This covers the gather and the cast chain together.
- **L1-b adapter gradients.** For a fixed seeded upstream gradient, all four adapter gradients are byte-equal between arms.
- **L1-c the fold helper.** `_fold_rows(g, t, k)` cast to the compute dtype, against an fp64 fold rounded to that dtype, differs by
  at most `k * 2**-24 * sum(|g|)` over the token's `k` rows plus one unit in the last place of the larger result. Finite results
  only.
- **L1-d input gradient.** `||gT - gR|| / ||gR||` (fp64 norms) is at most 1e-5 at fp32 and at most 1e-2 at bf16 and fp16.
- **L1-e the delta's path alone.** With the stand-in dgrad returning zeros, the same ratio is at most 1e-5 at fp32, and `gR` is
  non-zero.
- **L1-f mutants. Each is applied to the shipped code and must turn at least one of L1-a to L1-e red** (a raise counts as red):
  - `_token_index` as `rr % k`;
  - `_token_index` as `rr // k` (the reorder dropped);
  - `_token_index` as `order // k` (`rr` dropped), on a routing with rows on more than one bus;
  - `_fold_rows` as a fold over `view(k, t, K)`, at `k` >= 2 and `t` >= 2;
  - `_fold_rows` dropping slot `k - 1`;
  - the delta reading `x.detach()`;
  - the delta gathering through `order % k`.

  The two delta mutants replace the `_GatherTokenRows` that `_lora_delta` calls.
- The bars of L1-d and L1-e are set here, with the review's CPU emulation in view and no receipt.
- A Level 1 failure stops the lane.

## Level 2: one CUDA box, the real tier (Qwen3-30B-A3B, bf16 compute)

Level 2 runs bf16 only, the dtype the fixture loads. fp16 and fp32 rest on Level 1 and are not measured on a box.

**Fixture:** the G5 gate runner's batch (`bench/hybrid-g5/g5_run.py`: `BATCH` 8, `SEQ` 128, seed 1689, `_fixed_batch`), its arena
and its `_reinit_adapters`. The batch is random token ids, not text: no number here depends on what the tokens say, and the routing
it produces is reported per bus. Model shape from grouped-nf4-gemm's `census/shape_census.json`: hidden 2048, top-8, 48 layers,
gate_up `N` 1536. So `t` = 1,024, `t * k` = 8,192, and `x_rows` is 8,192 x 2,048 x 4 B = **67,108,864 B (64 MiB)** per layer
forward.

**Placements, each run in both arms:**
- **A, all-VRAM:** `placement_manifest(48, 128, 1.0)` (`train.py`).
- **B, three buses:** a hand-built manifest (`placement_manifest` cannot produce one). It is fixed and hashed in an amendment
  before the run.

**Processes.** Per placement, in this order:
1. **Capture** (arm R). One `no_grad` forward of the fixture batch with every `B` zero. A forward pre-hook on the patched module
   of layer 0 and of the last layer saves that module's three inputs. The files' SHA-256 are recorded.
2. **Arm R standalone:** M1 to M3 on the captured inputs. It finds the `B` scale (M2) and records it.
3. **Arm T standalone:** M1 to M3 on the same files, with the scale arm R recorded. A hash mismatch on a captured file VOIDs.
4. **M4**, placement A only: four more processes, R T R T.

Byte comparisons across processes compare recorded SHA-256 of the raw bytes.

**Binding checks, each VOIDs the run it fails:**
- The receipt records the flag's value as read at enable time, and the enable count equals the number of target modules (48).
- Two counters per patched module, both incremented at entry: `_train_forward` calls, and calls that took the composed index. In
  arm T they are equal on every module. In arm R the second is zero on every module. In both arms the first is non-zero on every
  module the process's measurements call: the two measured layers in a standalone process, all 48 in an M4 process.
- On the captured batch, every measured layer has the same bus row counts in both arms, and under placement B non-zero rows on
  every bus.
- The receipt records the torch and transformers versions and the gradient-checkpointing arguments.

**Measurements.** M1 to M3 are standalone calls of `_train_forward` on the captured inputs, outside gradient checkpointing, with
the M2 adapters of that placement set on the measured layer.

- **M1 forward bytes.** On layer 0 and on the last layer, the output in arm T against arm R, under grad and under `no_grad`, as
  bytes. Arm R evaluates twice, for its self-pair.
- **M2 gradients at one layer.** The same two layers, one fixed upstream gradient on the output (standard normal, seed 1691).
  - **Adapters.** `A` is as `_reinit_adapters` draws it (seed 1689). `B`: `torch.manual_seed(1690)`, then on the measured
    module `gate_up_lora_B` and `down_lora_B` in that order with `normal_(std=1.0)`, both multiplied by one scale `s`.
  - **The scale.** `s` is the first of 0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64 (the same draw, rescaled) at which the gate_up
    delta's share is at least 0.1 on BOTH measured layers, found in arm R. The share is `||g(B) - g(B')|| / ||g(B)||` for the input
    gradient, where `B'` is `B` with that layer's `gate_up_lora_B` zeroed. If 0.64 does not reach it, P3 is VOID for that
    placement. The 0.1 is ten times P3's bar and is set without a measurement.
  - Adapter gradients are compared as bytes, per (layer, placement, adapter tensor).
  - Arm R evaluates the input gradient three times and arm T twice. The ratio of a cell is the largest of
    `||gT - gR_i|| / ||gR_i||` over arm R's three (fp64 norms). Arm R's self-pair is its largest pairwise ratio; arm T's own is
    recorded.
- **M3 allocation of one layer forward.** Layer 0, placement A and B, grad enabled, input requiring grad, the M2 adapters.
  `torch.cuda.reset_peak_memory_stats()` at entry, `max_memory_allocated()` minus the level at entry read at return, the output
  freed between calls, 20 calls after 4 discarded, median. Allocated bytes, not reserved. The same under `no_grad` is reported
  without a bar.
- **M4 the step.** Placement A only. Per arm, two draws, as four processes in the order R T R T. Each draw: enable, one warm step,
  `_reinit_adapters`, a fresh optimizer, then eight steps of the G5 loop under the runner's gradient checkpointing. Recorded:
  training-phase peak allocated, median step time, the loss at each of the eight steps. **Peak and time carry no bar.** The loss is
  judged by P5.

## Predictions

| id | prediction | verdict rule |
|---|---|---|
| **P1** | M1 is byte-equal on both layers, both placements, both grad modes. | HELD if all eight comparisons are equal. VOID for a comparison where arm R differs from itself. Otherwise FALSIFIED, **and the lane stops: arm T is wrong, not different.** |
| **P2** | M2's adapter gradients are byte-equal. | Per (layer, placement, adapter tensor): HELD if equal; UNTESTED if arm R's self-pair is not byte-equal, with both differences reported; else FALSIFIED. P2 is HELD only if no cell is FALSIFIED and at least one cell per layer and placement is HELD. |
| **P3** | M2's input-gradient ratio is at most 1e-2 on both layers and both placements. | Per (layer, placement): HELD / FALSIFIED on that number; UNTESTED where arm R's self-pair itself exceeds 1e-2, since the reference then cannot resolve the bar; VOID for a placement whose scale never reached the share. |
| **P4** | M3's median falls by at least **58,720,256 B (56 MiB)** of the 64 MiB computed, on placement A. | HELD / FALSIFIED on that number. Placement B is reported without a bar. |
| **P5** | M4's loss agrees: at every step, each of the four cross pairs `|T_i - R_j|` is at most 0.01. | HELD / FALSIFIED on that rule. UNTESTED if `|R_1 - R_2|` exceeds 0.01 at any step. |

A prediction with several cells takes the worst of them, in this order: any cell FALSIFIED, else any VOID, else any UNTESTED, else
HELD.

- **P3's 1e-2** borrows only the number of the kernel repository's forward fidelity bound (`PROTOCOL-multiarch.md`, correctness
  gate). Here it is a relative L2 norm on a gradient, set without a measurement. Arm R's own nondeterminism is out of scope, so
  P3 goes UNTESTED only when arm R disagrees with itself by more than the bar.
- **P4's 8 MiB of slack** is for arm T's index vectors and for allocator block rounding, and is set without a measurement. The
  fall is expected to be at least `x_rows`'s size wherever the peak sits, and larger when the peak sits inside the gate_up
  projection or its delta, where arm R holds the further copies listed above.
- **P5's 0.01** is set here without a measurement.
- **M4's peak and time are not predicted.** `x_rows` is a transient of the layer's forward; whether the step's peak falls depends
  on where that peak sits, which this lane measures and does not guess.

## What a result licenses

- P1 to P5 all HELD: `tokens` may be proposed as the default in a separate pull request that cites the receipt. This lane does not
  make that change.
- P1 not FALSIFIED and any other prediction FALSIFIED: the flag stays opt-in at `rows`, and the result is published at full
  volume.
- Any prediction UNTESTED or VOID, none FALSIFIED: nothing is licensed. The flag stays opt-in at `rows`. One re-ask of the
  affected measurement may be registered by amendment, naming what made it UNTESTED or VOID.
- P1 FALSIFIED: the change is withdrawn.
- No claim is added to `docs/claims.json` by this document. A measured row is added with its receipt, in the receipts' pull request.

## Stop rules

- No re-run to move a verdict.
- A failure of the arena or the manifest at enable time is REFUSE, not a result.
- Code and receipts ship in separate pull requests.
- The reducer is self-tested before a receipt exists, on at least these synthetic receipts:
  - an arm T receipt whose composed-index counter is zero (VOID), and an enable count of 47 (VOID);
  - one differing byte in M1 (P1 FALSIFIED), and M1 with arm R differing from itself (P1 VOID, not FALSIFIED);
  - an M3 fall of 55 MiB (P4 FALSIFIED);
  - a cross pair at 0.011 (P5 FALSIFIED), and `|R_1 - R_2|` at 0.011 with a cross pair at 0.02 (P5 UNTESTED);
  - a share of 0.09 at scale 0.64 (P3 VOID), and an arm R self-pair of 1.1e-2 with a ratio of 2e-2 (P3 UNTESTED).
- Anything this document did not foresee is an amendment in a sibling file, dated, before the run it affects.

## Not in scope

- Any kernel change, including an indirect read for multi-row groups or a fold inside `dgrad_4bit_grouped`.
- The assignment-width gradient in backward: arm T still builds the fp32 `[t * k, K]` gradient before folding it.
- The padded LoRA block, the down projection, the fast and batched training lanes, and serving.
- A double-quantized absmax: `enable_hybrid_train` refuses one today and still does.
