# RPX: do route-plan reuse and cross-micro-batch MoE dispatch stack on P140's layer-major step? (registered before any run)

Registered 2026-12-17 against experts4bit-qlora `66ebfb2953652df4b82aa1ca8e3d9aceb9c81140` (`main`, which holds both
changes: RPR, #2248 at `845a5c64`, and XMB, #2246 at `66ebfb29`), with grouped-nf4-gemm pinned at
`30adb1bfa76f95f9ce4a4c29734b8f36de907eca` (0.51.0, the kernel commit e4b's CI installs).

- **Lane: RPX** (RPR x XMB), named at registration. It has no P-number and changes no package code.
- **Issue: #2252.** It is the work item, and it authorizes no run. A run needs an owner line on the issue that names the
  box class and a spend ceiling.
- **The two lanes it stacks:** RPR (#2247, `bench/rpr/RPR-PREREG.md` on `registration/rpr`, at `4c1beff6`) and XMB
  (#2245, `bench/xmb/XMB-PREREG.md` on `registration/xmb`, at `970dffb9`). Every number this document borrows from them
  is named as borrowed, with its source.
- This text is frozen at the commit that adds it, which is pushed alone on `registration/rpx` before any RPX
  measurement exists. The kit follows in later commits on that branch. A change after this commit is a dated amendment in a
  sibling file, written before the run it affects.
- No default moves on this lane.

## The question

On P140's configuration (Qwen3-30B-A3B, experts offloaded, `enable_fast_train(dgrad=True)`, P140's recipe and data,
`layer_major_step`, one RTX 5090), take the four arms

| arm | `moe_group` | `E4B_ROUTE_PLAN_REUSE` |
|---|---|---|
| `1off` | 1 | 0 |
| `1on` | 1 | 1 |
| `4off` | 4 | 0 |
| `4on` | 4 | 1 |

Is the step-time gain of both levers together the product of each one's gain, or does part of RPR's gain disappear
at `moe_group=4`? And does RPR stay byte-identical at `moe_group=4`?

What is not asked: any other model, card, recipe or `g`; the stock accumulation loop (XMB is layer-major only); a
default; whether either lever is worth having on its own (each lane answers that for itself).

## How the two changes meet (read from source at `66ebfb29`)

- **RPR.** `ckpt_offload.reentrant_checkpoint` passes the layer function through `route_plan.scoped`
  (`engines/ckpt_offload.py` 96-104). With the flag on, `scoped` gives that checkpoint invocation a scope
  (`engines/route_plan.py` 118-140). The invocation's first call records each MoE call's plan (`dispatch_plan`,
  151-156), and its second call, the recompute, takes them back (157-165). Each reuse ORs a route check into a device
  flag, read once per backward from an autograd final callback (187, 196-209). The plan is built in
  `fused_experts_train_forward` (`engines/fast.py` 774), and building one makes one host read (`_group_by_expert`,
  210).
- **XMB.** At `g > 1`, `_grouped` runs one group of micro-batches through a layer as one unit, under the layer's own
  checkpoint function: `layer._gradient_checkpointing_func(fn, *hs)` (`engines/layer_major.py` 301-302). Under
  `enable_fast_train` that function is `reentrant_checkpoint`. Inside the unit the layer's own checkpointing is off
  (268), and the MoE block runs once over the group's concatenated tokens (283-287), counted in `XMB_STATS` (285-286).
- **So at `g = 4`** each (layer, step) is one checkpoint invocation holding one MoE call. With RPR on, its forward
  records one plan and its recompute reuses it. Nothing in either change refers to the other; this is what the source
  implies, and the binding below checks it on the card.

**The counts per layer-major step** (48 MoE layers, accumulation 4; the forward and the reentrant checkpoint's one
recompute):

| arm | plans built | recorded | reused | flag reads | plan reads (host syncs) |
|---|---|---|---|---|---|
| `1off` | 384 | 0 | 0 | 0 | 384 |
| `1on` | 192 | 192 | 192 | 1 | 193 |
| `4off` | 96 | 0 | 0 | 0 | 96 |
| `4on` | 48 | 48 | 48 | 1 | 49 |

The g = 1 rows are RPR's registered counts (RPR-PREREG.md, "What a P140 step performs"). `4off`'s 96 is XMB's
registered engagement count for `g = 4` (2 x 48 x 1 dispatches a step). RPR removes **191** host reads a step at `g = 1`
and **47** at `g = 4`. XMB alone removes 288.

## The prediction, derived from the two registrations

**The model (RPR's, unchanged).** RPR registered its gain as the host reads it removes, priced at **c** µs of step each,
less four added device operations per reused pass at 5 µs of host time each. Its c is borrowed from TC1 amendments 10
and 12: 60 µs (assumed floor), 120 µs and 181 µs. In those terms RPR's absolute saving is

- `d_1 = 191 c - 192 x 4 x 5 µs` at `g = 1` (RPR's 7.62 / 19.08 / 30.73 ms), and
- `d_4 = 47 c - 48 x 4 x 5 µs` at `g = 4` (1.86 / 4.68 / 7.55 ms).

**The quantity this lane reads** is the retention

`rho = d_4 / d_1`,

the fraction of RPR's absolute saving (seconds per step) that survives at `g = 4`. Under RPR's model
`rho = (47 c - 0.96 ms) / (191 c - 3.84 ms)`, which is **0.244 to 0.246 for every c from 60 µs up** (47/191 = 0.246
as c grows). If a removed read is worth the same at both `g`, rho does not depend on what that is, so it can be
tested even though RPR's own magnitude is not known. It is also not moved by anything common to an `off` and an `on`
arm at the same `g`, such as the optimizer step, which this lane's wall leaves out (below).

**What "the product" means in the same terms.** If the two gains multiplied, RPR's fractional saving would be the same
at both `g`: `d_4 / T_4off = d_1 / T_1off`, so `rho = T_4off / T_1off = 1 / S_X4`. XMB registered S_4 in
**[1.07, 1.55]**, point 1.25, so the product puts rho at **0.645 to 0.935**, point 0.80.

**The registered arithmetic, both lanes' bands at once** (T_1off = 2.597 s, P140's L1a median, the denominator RPR
used; `T_4off = T_1off / S_X4`; S_R1 and S_R4 are RPR's off/on ratios at each `g`):

| corner | c | S_X4 | d_1 | d_4 | rho | S_R1 | S_R4 | S_both = T_1off / T_4on | product S_R1 x S_X4 | I = S_R4 / S_R1 |
|---|---|---|---|---|---|---|---|---|---|---|
| low | 60 µs | 1.07 | 7.62 ms | 1.86 ms | 0.244 | 1.0029 | 1.0008 | 1.0708 | 1.0731 | 0.9978 |
| point | 120 µs | 1.25 | 19.08 ms | 4.68 ms | 0.245 | 1.0074 | 1.0023 | 1.2528 | 1.2593 | 0.9949 |
| high | 181 µs | 1.55 | 30.73 ms | 7.55 ms | 0.246 | 1.0120 | 1.0045 | 1.5570 | 1.5686 | 0.9926 |

I is the interaction: `S_both = S_R1 x S_X4 x I`, so I = 1 is the product and I < 1 is overlap. In these terms the stack
is sub-multiplicative, but by under 1 %, which no instrument here resolves. What this lane can test is rho, and only if
RPR's saving at `g = 1` is large enough to divide by (the gate below).

**What rho does and does not separate.** Written per read, `rho = (47 / 191) x (c_4 / c_1)`, where c_g is what removing
one read saves at that `g`. RPR's model holds c fixed (`c_4 / c_1 = 1`, rho 0.246). A rho of 0.45 is `c_4 / c_1 = 1.83`
and a rho of 0.60 is 2.44. So P2 below tests whether a removed read is worth the same at both `g` (HELD), or more than
2.44 times as much at `g = 4` (FALSIFIED). It does not say why: a read that waits behind a dispatch four times larger
can cost more without anything else changing.

## Seen data, disclosed

Both lanes' first boxes ran on 2026-12-17, before this registration was written. **Both readings are void for
citation** (AGENTS.md section 10: each box installed package code that `main` no longer holds), and they ran on two
different hosts with different environments (RPR's set `CUBLAS_WORKSPACE_CONFIG=:4096:8`, XMB's did not). They are
pilot data. They set no bar on rho, I or any speed ratio (those come from the two registrations). They did shape the
design: the interleaved order, the per-step pairing and the self-pair band below were chosen after reading their
step-time traces.

The two lanes' spares ran while this was being drafted. `xmb-5090-2` finished first; the line its maintainer posted
(S_4 = 1.321, self-pairs 0.990 / 1.000 / 1.002, G1 0.0094, G2 cosine 0.983, `g = 4` LICENSED) was seen before this
registration's commit, after the first draft and before the review's changes (the per-step pairing, the gate at 1.10,
the drawn-half swap, the rho_prod rule). None of those uses its numbers. `rpr-5090-2` had finished too; its result was
not read before this commit.

- `rpr-5090-1` (RPR's kit): layer-major medians off 2.8203 / 2.8248 s, on 2.2402 / 2.2375 s, so S_L = 1.259 against
  RPR's registered [1.0029, 1.0120]; self-pairs 0.998 and 1.001. Census: 401 synchronising calls flagged with the flag
  off, 209 on (192 apart, against 191). An absolute saving of 0.584 s for 191 reads is about 3 ms a read, some 25 times
  the c above.
- `xmb-5090-1` (XMB's kit): G1 medians 2.533 / 2.648 s, G4 1.989 / 1.961 s; read VOID on two self-pairs (G1b/G1a 1.046,
  G2b/G2a 0.907, against [0.97, 1.03]). The warm-up guard's grouped losses were 0.0094 (relative) from the stock
  forward's, at both g = 2 and g = 4, against XMB's 1e-2 gross bar.
- **The step-time trace.** In both boxes the per-step walls switch between two levels that last 5 to 10 steps each
  (G1 about 2.52 s and 2.99 s; G4 1.88 s and 2.12 s; RPR off 2.81 s and 3.40 s, RPR on 2.22 s and 2.80 s). The levels do
  not line up with the step index across arms, so they are a property of the host over time, not of the data. A level
  that covers more of one arm's 32 steps than of its twin's is what put XMB's self-pairs outside its band. This is why
  the arm order below is not the kits' (see "The design").

**Scaled to the pilot (illustration, never a bar).** Taking the pilot's d_1 = 0.584 s and its T_4off / T_1off = 0.762
(XMB's G4 over G1, applied to RPR's off median):

| what RPR's saving follows | rho | S_R4 | I | S_both | product |
|---|---|---|---|---|---|
| the host reads it removes (RPR's model) | 0.246 | 1.072 | 0.850 | 1.405 | 1.653 |
| a fixed stall per layer per backward | 1.0 | 1.372 | 1.088 | 1.800 | 1.653 |

The second row is a model this lane names but did not derive from either registration. RPR's registration lists, among
what it did not price, that without a host read in the backward the host can queue a layer's backward work while that
layer's staging copy runs (RPR-PREREG.md, "Not priced"). If the saving is mostly that overlap, it comes once per layer
per backward at both `g` (one recompute per layer at `g = 4` still holds that layer's one read), and rho is near 1.
P140's fit put about 1.14 s a step into copies, about half of them in the backward (RPR-PREREG.md), which is the size of
the pilot's 0.58 s. Nothing measured here separates the two models; rho does.

## The design: why the arms are interleaved inside each step

The kits run each arm as 34 contiguous training steps, in an ABBA order. On the pilot's hosts a level switch lasts about
as long as a quarter of an arm. Repeating that design with four arms would put two levels' worth of host noise
between the draws this lane divides by one another.

So RPX runs **one training trajectory**, and inside every training step it presents that step's four micro-batches
**eight times**: each arm twice (draws `a` and `b`), back to back, at the same parameters. A presentation is
`zero_grad` and one `layer_major_step` (forward and backward). After the eight, one optimizer step. Every arm then sees
the same 32 timed steps, the same parameters and the same data. A step's eight presentations take about 18 s, which is
about as long as one of the pilot's levels (5 to 10 of its steps, 13 to 34 s), so a level switch can still fall inside a
step. That is why every statistic below is **paired inside a step**: a difference or ratio is taken between two
presentations of the same step, and only then is the median over steps taken. A step whose presentations straddle a
switch moves one of 32 values, not a median.

- **The order inside a step** is the step's row of a 4 x 4 Williams square over the arms (0 `1off`, 1 `1on`, 2 `4off`,
  3 `4on`), rows `0 1 3 2`, `1 2 0 3`, `2 3 1 0`, `3 0 2 1`, row `s mod 4` at step `s`. The first four positions run the
  row in order and the last four in reverse: `r0 r1 r2 r3 r3 r2 r1 r0`. Over each four steps every arm takes every
  position once.
- **The draws swap halves every four steps:** at step `s`, the first half's presentations are the `a` draws and the
  second half's the `b` draws when `floor(s / 4)` is even, and the reverse when it is odd. Over the 32 timed steps
  (2 to 33) each (row, half) pair occurs four times for each draw, so each draw of each arm takes all eight positions
  equally often. A position effect (the first presentation after the optimizer step, the first presentation of a `g` to
  meet a step's padded shapes) then falls equally on every arm and on both draws. Step 0 runs row 0 with the `a` draws
  first, so its first presentation is `1off_a` (the gradient reference below).
- **The self-pair** of an arm is the median over the 32 timed steps of `b(s) / a(s)`, that arm's two walls at step `s`.
  It tests what the kits' self-pairs test (two draws of one arm, read the same way, agree), now inside a step rather
  than across minutes.
- **The optimizer step** uses the gradients of the last presentation (position 8), so the trajectory's gradient source
  rotates over the four arms. Nothing here reads the trajectory except that every arm sees it.
- **The step count** stays P140's: 34 steps, 2 warm and 32 timed. P140's data slice holds 400 rows and 34 steps use
  272 of them; more steps would repeat data. 272 presentations are what eight 34-step arms would run, so the cost is the
  kits'.
- **The wall** is a presentation's `zero_grad` and `layer_major_step`, CUDA-synchronised at both ends. It leaves out the
  optimizer step (identical for every arm at a step) and, at step 0, the gradient comparisons. Each ratio S here is
  therefore a little larger than the same lever's ratio on a wall that includes the optimizer; rho and the differences
  d are not moved by it.

## The run (`bench/rpx/`, built from `bench/xmb/` and `bench/rpr/` by named substitution)

- **Stack:** e4b at the launch commit (the lane head on `registration/rpx`: `main` with this registration and the kit);
  grouped-nf4-gemm `30adb1bfa76f95f9ce4a4c29734b8f36de907eca`; torch 2.8.0+cu128 (the image's), transformers 5.18.0,
  bitsandbytes 0.50.2, `huggingface_hub>=0.23,<2`; Qwen/Qwen3-30B-A3B @ `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`;
  P140's data slice (alpaca `train[:400]`, sha256 `68e3d31c194ebd8fee4330808a46642f443aecf4e16b78e5eb39fd21b16079c5`),
  staged from the controller and checked on the box.
- **Refused before anything is fetched** (XMB's runner, plus RPR's checks): any other version; a tree without
  `layer_major_step`'s `moe_group`, `XMB_SUPPORTED`, `_XMB_VERIFIED` and `XMB_STATS`, or without
  `route_plan.ENV == "E4B_ROUTE_PLAN_REUSE"`, `RoutePlanMismatchError` and `fast.dispatch_plan is
  route_plan.dispatch_plan`; a card other than the RTX 5090 class at compute capability 12.0; less than 120 GB of free
  disk or 64 GiB of host RAM; and any environment variable named `E4B_*`, `GNF4_*` or `NF4_QLORA_*`, or `LAYER_MAJOR`,
  `OFFLOAD_EXPERTS`, `OFFLOAD_PIN`, `TRAIN_ARENA`, `TRITON_INTERPRET`, other than the launcher's `E4B_SHA` and
  `GNF4_SHA`. The box sets `E4B_OFFLOAD_STATS=1` and `E4B_ROUTE_PLAN_REUSE` itself.
- **Environment:** P140's `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `HF_HUB_DISABLE_XET=1`,
  `TOKENIZERS_PARALLELISM=false`, and RPR's `CUBLAS_WORKSPACE_CONFIG=:4096:8` in the box process's starting environment,
  because the identity probe's deterministic mode needs it there (`engines/train_determinism.py`). So the speed
  presentations run with it too, as RPR's did and XMB's did not.
- **Premise:** at the launch commit, before the fetch, `tests/test_route_plan_reuse.py`, `tests/test_layer_major.py`,
  `tests/test_offload_hold.py`, `tests/test_offload.py` and `tests/test_layer_major_xmb.py` must pass on the box with
  exactly the registered count and none skipped. The count is RPR's 92 and XMB's 72 less the two files both run
  (`test_layer_major.py` and `test_offload_hold.py`, 28), so **136**, if `main` has not changed those files since the
  two kits counted them. The kit's commit states the count it measures on the RTX A2000; if that differs, the kit's
  commit says so and the runner holds the measured count.
- **The model:** P140's `_load`: `load_moe_4bit_streaming(..., torch.bfloat16, r=16, alpha=16, offload=True, pin=True,
  quant_type="nf4")`, `gradient_checkpointing_enable(use_reentrant=False)`, then `enable_fast_train(dgrad=True)`, which
  must report 48 patched modules and route 48 layers through e4b's reentrant checkpoint.
- **Recipe (P140's):** seq 2048, micro-batch 2 x accumulation 4, weights 1/4 each, AdamW 8-bit at lr 2e-4, seed 3407,
  34 steps (2 warm, 32 timed), r 16 / alpha 16. P140's `encode`, `micro_batches`, `pad` and `weights_of` are imported from
  `bench/p140/p140_box.py`, so the steps are P140's to the byte.
- **One process, one load, in this order:**
  1. the load; the adapter snapshot on the host (hash recorded);
  2. **warm-up:** `layer_major_step` on step 0's micro-batches as `1off` (layer-major's drift guard runs here), `1on`,
     `4off` (XMB's split guard runs here: the model is not yet in `_XMB_VERIFIED`), `4on`, with a reset after each
     (below). Recorded per call: the losses, the stagings, the guard reading, the plan and dispatch counters. A raise is
     recorded (its type and the arm), and the box goes straight to the probe (step 6): no census, no speed run;
  3. **census:** one presentation per arm on step 0's micro-batches, in the arms' index order, each after a reset, under
     `torch.cuda.set_sync_debug_mode("warn")`, set back to `"default"` after each: the synchronising calls flagged and the
     counters (RPR's census). A raise is recorded, and the box goes to the probe;
  4. a reset, a new AdamW 8-bit, the seeds; the allocated memory is recorded (REPORTING);
  5. **the speed run:** 34 steps of eight presentations each, as in "The design". A step's four micro-batches are padded
     once, before its first presentation. Before each presentation, outside the wall: `E4B_ROUTE_PLAN_REUSE` is set to
     `1` or `0` in the process environment (the counters are not reset: each presentation records their change), the
     offload staging counter and the peak memory counter are reset. Per presentation: the arm, the draw, the position,
     the wall, the four losses (float and hex), the stagings, the peak allocated memory, the plan counters' and
     `XMB_STATS` dispatch counters' change, and grouped-nf4-gemm's route and tile counters' change (XMB's). At step 0
     only, after the wall is read: `1off_a`'s adapter gradients are copied to the host as the reference (it is the step's
     first presentation), and every presentation's adapter gradients are compared with it on the device, one tensor at a
     time with fp64 sums (XMB's comparison: the global cosine, each tensor's relative L2 difference, zero-norm references
     apart). A raise (an OOM, a `RoutePlanMismatchError`, anything else) is recorded in that presentation and ends the
     speed run; the probe still runs;
  6. **the identity probe** under e4b's deterministic mode: `enable_training_determinism()` and
     `E4B_TRAIN_DETERMINISTIC=1` (which turns on `E4B_TRAIN_DET_GATHER=1`). Eight short arms, each from the snapshot after
     a reset with a new optimizer and `route_plan.reset_route_plan_reuse()` (which zeroes the counters and lifts a
     mismatch's turn-off, as RPR's box does per arm), 3 steps each (steps 0-2), untimed:
     `P4_off_1 P4_on_1 P4_off_2 P4_on_2` at `g = 4`, then `P1_off_1 P1_on_1 P1_off_2 P1_on_2` at `g = 1`. Per step: every
     micro-batch's loss (hex) and the fingerprint of every adapter gradient, taken after the backward and before the
     optimizer step; after the last step, the adapters' fingerprint (RPR's fingerprint: sha256 over each trainable
     parameter's name, dtype, shape and bytes, in `named_parameters()` order).
- **A reset** is P140's: adapters restored from the snapshot, gradients `None`, every offloaded layer evicted, garbage
  collected, the allocator cache emptied, the peak counter reset, the seeds reset.

## The rule (`bench/rpx/rpx_reduce.py`)

The reducer reads the records in the order the box writes them, and stops reading where the box stopped.

**1. VOID, the whole reading** (STRICT), on what exists:
- the warm-up record is missing, or the reducer cannot read a record;
- off-pin stacks or model revision, another recipe, mixed stacks across records, or an installed e4b commit other than
  the run's (`E4B_SHA`);
- `enable_fast_train` patched other than 48 modules; other than 48 offload handles; other than 48 layers on e4b's
  reentrant checkpoint.

**2. A raise, if any, decides first, and its outcome is final.** The box stops measuring speed at the first raise in
the warm-up, the census or the speed run, and goes to the probe; the reducer reads the first raise and applies the first
row below that matches. The completeness terms of sections 3 and 4 then do not apply (they would only restate that the
box stopped).
- a `RoutePlanMismatchError` anywhere (warm-up, census, speed run): P5 FALSIFIED, and the speed is VOID (not the
  reading: P1 is still scored);
- in the warm-up, a `LayerMajorDriftError` from `4off` (where XMB's split guard runs): **SPLIT_INEXACT** (the whole
  reading);
- in the warm-up, an out-of-memory error from `4off` or `4on`, or in the speed run, one in a `g = 4` presentation:
  **REFUSED_MEMORY** (the whole reading);
- anything else (a `LayerMajorNotReproducibleError` anywhere, any other raise by `1off` or `1on`, any other raise by
  `4off` or `4on`, any other raise in the census or the speed run): **VOID**.

**3. The warm-up's terms, when nothing raised** (VOID): the `1on` or `4on` call staged other than 96 layers, or the `1off`
or `4off` call 96 or fewer (the guards' forwards stage more); the `g = 4` guard reading is missing.

**4. The census and the speed run, when nothing raised** (VOID):
- the census or speed record is missing;
- the speed run has other than 34 steps of eight presentations, or a presentation's position, arm or draw is not the
  registered order;
- stagings: the speed run's first presentation other than 96, or any later presentation other than 95;
- **the binding**, on every presentation: the plan counters exactly the table above per arm (`fresh` and
  `shape_fallback` 0 everywhere; `checks` 1 on `1on` and `4on`, 0 off), and `XMB_STATS` 0 dispatches at `g = 1`, 96
  dispatches carrying 384 micro-batches at `g = 4`;
- step 0's four per-micro-batch losses not bit-identical across the four `g = 1` presentations, or across the four
  `g = 4` presentations (all eight run at the snapshot's parameters; the flag does not touch the forward's values);
- a step-0 presentation without its gradient comparison.

**HARNESS_ERROR** is the launcher's outcome for a run that ends without the reducer's verdict file, as in XMB; it is not
a reducer verdict.

**5. The gross checks** (XMB's G1 and G2, borrowed with their bars): **G1**, the warm-up guard's grouped losses within a
relative **1e-2** of the stock forward's on every micro-batch (`XMB_STATS["guard"]["max_rel_diff"]`); **G2**, the global
cosine of every `g = 4` presentation's step-0 adapter gradients against `1off_a`'s at least **0.9**. If either fails the
reading is **NUMERICS_FALSIFIED** for `g = 4`: the stack is not read (P2 and P3 UNTESTED), P1, P4 and P5 are scored, and
the finding goes to XMB's issue. XMB's own readings of G1 were 0.0094 on both of its boxes, near this bar, and this
lane's environment differs from XMB's in `CUBLAS_WORKSPACE_CONFIG`; a G1 failure here is a result, not a reason for a
wider bar.

**6. Speed**, read only when nothing above has VOIDed it and both gross checks hold. All of it is paired inside a step.
For arm-draw X, `X(s)` is its wall at step `s`; every median is over the 32 timed steps (2 to 33).
- **Self-pairs:** for each arm, `median_s(arm_b(s) / arm_a(s))`, all four inside **[0.98, 1.02]**. Outside, P2 and P3 are
  **UNTESTED (self-pairs)**, and a spare id may be used; never a wider bar. (Tighter than XMB's [0.97, 1.03], which
  compares arms run minutes apart; wider than RPR's [0.997, 1.003], which was set for a 0.3 % effect. The pilot's step
  walls inside one level spread by about 1 %.)
- **Per draw x in {a, b}:** `d_1x = median_s(1off_x(s) - 1on_x(s))`, `d_4x = median_s(4off_x(s) - 4on_x(s))`,
  `rho_x = d_4x / d_1x`; `S_R1x = median_s(1off_x(s) / 1on_x(s))`; `rho_prod_x = median_s(4off_x(s) / 1off_x(s))` (what
  rho would be if the gains multiplied); `I_x = median_s((1on_x(s) x 4off_x(s)) / (1off_x(s) x 4on_x(s)))`.
- **The gate** (read after the self-pairs): `min(S_R1a, S_R1b)` at least **1.10**. Below it, P2 and P3 are **UNTESTED
  (gate)**: RPR's saving at `g = 1` on this wall is too small to divide by here (at 1.10 it is about 0.23 s, and P2's two
  bars are then about 35 ms of `d_4` apart). The registered arithmetic (S_R1 at most 1.012) predicts exactly this; the
  pilot (1.259) does not.
- **The product check** (read after the gate; when both fail, the gate's UNTESTED is the one recorded):
  `min(rho_prod_a, rho_prod_b)` at least **0.65**. Below it (XMB's gain on this wall above about 1.54, near the top of its
  registered band) the product itself would put rho within 0.05 of P2's FALSIFIED bar, and P2 could not tell the
  product from RPR's model: P2 and P3 are **UNTESTED (product)**. This check was added after `xmb-5090-2`'s S_4 = 1.321
  (a rho_prod of about 0.76, on another wall) had been seen, so it was set knowing that reading would pass it.

## Predictions (written before any data)

**P1, RPR's identity at `g = 4` (STRICT).** In the probe, read on every step's per-micro-batch loss hex, every gradient
fingerprint and the final adapter fingerprint. The first rule that applies:
1. **UNTESTED** when the probe did not run or one of its eight arms did not finish (the deterministic mode refused, an
   arm raised, ran another number of steps, did not start from the snapshot, or failed the binding: every `on` step
   building 48 plans at `g = 4` (192 at `g = 1`) and reusing as many with one flag read, every `off` step building 96
   (384)). A `RoutePlanMismatchError` here also makes P5 FALSIFIED. When the warm-up raised before its guards had
   passed, the library runs a guard at the first probe step that meets an unverified model (its stock forwards build plans).
   The box records, per probe step, whether the model was unverified for that call; such a step is left out of the
   binding, and every other step is read.
2. **UNTESTED** when the `g = 1` control does not read HELD by rules 3 and 4 applied to `P1_*`: RPR's own identity
   (RPR-PREREG.md, P1) does not reproduce in this probe, so a `g = 4` reading would say nothing about the stack.
3. **UNTESTED** when `P4_off_1` and `P4_off_2` differ: the control does not reproduce itself.
4. **HELD** when `P4_on_1` and `P4_on_2` each equal `P4_off_1`.
5. **FALSIFIED** otherwise.

Why bytes are expected: a reused plan hands the recompute the permutation, token rows and sizes the rebuild would
compute (the argsort is stable), so every kernel downstream reads the same values. XMB's grouping changes what a plan
covers (four micro-batches' tokens), not how it is built or reused.

**P2, the retention rho (STRICT; the lane's test).** With the speed read, the self-pairs inside, the gate passed and the
product check passed:
- **HELD** iff `rho_a <= 0.45` and `rho_b <= 0.45`: a removed read is worth at most 1.83 times as much at `g = 4` as at
  `g = 1` (possibly much less), so most of RPR's saving goes with the reads XMB removes, as RPR's own model implies;
- **FALSIFIED** iff `rho_a >= 0.60` and `rho_b >= 0.60`: a removed read is worth at least 2.44 times as much at `g = 4`;
  RPR's saving does not shrink in proportion to the reads it removes;
- **INCONCLUSIVE** otherwise (between the bars, or the two draws on different sides of one).

The bars sit between the two registered predictions (0.246, RPR's model; 0.645 to 0.935, the product with XMB's band),
0.45 about midway and 0.60 below the product's lowest point. A negative rho (RPR slower at `g = 4`) is HELD. Requiring
both draws, as the kits' `min()` does, keeps one draw's noise from deciding.

**P3, the stack's form (the lane's answer; read under the same conditions as P2).** On each draw's `I_x`:
**SUB_MULTIPLICATIVE** if both are at most 0.97, **SUPER_MULTIPLICATIVE** if both are at least 1.03, **MULTIPLICATIVE**
if both are strictly between, **MIXED** otherwise. At a gate-passing S_R1, RPR's model gives I of 0.931 to 0.942 at
S_R1 = 1.10 and about 0.85 at the pilot's 1.26: SUB_MULTIPLICATIVE. The per-layer stall model gives I at or above 1.
P3 describes the measurement; P2 is the test.

**P4, memory (STRICT).** For each draw, the largest timed-step peak of `4on` minus that of `4off` is at most **16 MiB**
(RPR's bar and its bytes model: 17 bytes per routed slot, at most every pass of a step alive, 10.4 MiB at this slice's
largest step whatever the grouping, since `g = 4` holds the same tokens in one plan per layer that `g = 1` holds in four).
UNTESTED when the speed run did not reach a timed step with both. The `g = 1` difference is REPORTING (RPR's P4 reads it).

**P5, the route check stays silent (STRICT).** No `RoutePlanMismatchError` in the warm-up, the census, any presentation
or any probe arm. At `g = 4` the recompute runs the router over the same concatenated rows as its forward, under the
same checkpoint, so it routes as the forward did unless a kernel picks another implementation by grad mode
(RPR-PREREG.md, P5).

**P6, the census (REPORTING).** Flagged synchronising calls, `1off - 1on` **191** and `4off - 4on` **47** (the pilot read
one more than RPR's arithmetic at `g = 1`), so their ratio about 0.25; `1off - 4off` **288**. The plan counters as the
table.

**Speed (REPORTING), each against what the registrations predict** (per draw, paired inside a step, and the smaller of the
two draws):
- `S_R1` against RPR's [1.0029, 1.0120];
- `S_X4 = median_s(1off_x(s) / 4off_x(s))` against XMB's [1.07, 1.55];
- `S_R4 = median_s(4off_x(s) / 4on_x(s))` against [1.0008, 1.0045];
- `S_both = median_s(1off_x(s) / 4on_x(s))` against [1.0708, 1.5570], and the product `S_R1 x S_X4`;
- each arm-draw's median wall, the ratios of those medians, and the share of steps whose `1off` walls sit above 1.1
  times their median (the slow level's share);
- XMB's REPORTING readings that come for free: step-0 losses of `g = 4` against `g = 1` (N1), the step-0 gradient
  comparison of every presentation (N2), and the route and tile census.

**How likely each outcome is, as this lane's author judges it before the run:** P1 HELD 85 %. P5 HELD 95 %. P4 HELD
90 %. For P2: HELD 30 %, FALSIFIED 40 %, INCONCLUSIVE 10 %, UNTESTED or VOID (the gate, a self-pair, the product check,
a gross check, the box) 20 %. The pilot's 26 % gain from removing 191 reads is about 25 times what RPR's model prices,
which is the reason FALSIFIED is not unlikely: whatever produced it may not scale with the count of reads.

| verdict | licenses | does not license |
|---|---|---|
| reading VOID, SPLIT_INEXACT or REFUSED_MEMORY | P1 and P5 as scored; nothing about speed or memory; a spare id may be used | any S, rho or I |
| NUMERICS_FALSIFIED | P1, P4 and P5 as scored; a finding for XMB's issue | any statement about the stack |
| speed VOID (a `RoutePlanMismatchError`) | P5 FALSIFIED's finding | any S, rho or I |
| P1 HELD | RPR leaves `moe_group=4`'s losses and adapter gradients unchanged byte for byte under the deterministic mode, on this card and stack | identity without the deterministic mode; other `g`, models or cards |
| P1 UNTESTED | nothing about identity at `g = 4` | |
| P1 FALSIFIED | a finding: at `g = 4` RPR changes bytes; the pairing is documented as not identity-preserving until the cause is found | |
| P2 HELD | at `moe_group=4` about rho of RPR's per-step saving remains, with rho as measured, on this card, recipe and wall; a removed read is worth at most 1.83 times as much at `g = 4` as at `g = 1` | that the two levers never stack; a mechanism for RPR's gain |
| P2 FALSIFIED | RPR's saving shrinks far less than the reads it removes (rho and I as measured); RPR's per-read model is wrong on this box in that respect | a mechanism; any default |
| P2 INCONCLUSIVE | rho and I stated, no direction | |
| P2 UNTESTED (gate) | the note that RPR's saving at `g = 1` on this wall was too small (below 1.10) to test the stack | anything about the stack; anything against RPR's own verdict |
| P2 UNTESTED (product) | the note that XMB's gain here was too large for P2 to separate the models | anything about the stack |
| P2 UNTESTED (self-pairs) | nothing about speed; a spare id may be used | |
| P3 (any form) | the stack's measured form, beside P2 | a form on another recipe or card |
| P3 UNTESTED | nothing (it is read only where P2 is) | |
| P4 HELD / FALSIFIED | the plan memory at `g = 4`, stated as measured, under / over the 16 MiB bound | |
| P4 UNTESTED | nothing about memory | |
| P5 HELD | no `g = 4` recompute in these presentations routed differently from its forward | that none ever does |
| P5 FALSIFIED | a finding: RPR is unusable at `g = 4` as built; the stack's speed is VOID | |

## Consequence, registered now

The order of reading is: VOID, SPLIT_INEXACT or REFUSED_MEMORY; then the speed's VOID (a mismatch); then
NUMERICS_FALSIFIED; then UNTESTED (self-pairs), which takes a spare; then UNTESTED (gate) and UNTESTED (product), which
are results and take none; then P2 and P3.

- **P2 read (HELD, FALSIFIED or INCONCLUSIVE) with P1 HELD and P5 HELD:** a RESULTS file and one claim row for the
  stack on this configuration (S_both with S_R1, S_X4, rho and I beside it), citing RPR's and XMB's own rows if they
  exist then. With P4 FALSIFIED the row states the measured memory difference. No default changes; turning both on
  together is documented in `layer_major_step`'s and the flag's docstrings only after both lanes' own verdicts allow
  each lever.
- **P2 read with P1 UNTESTED:** the RESULTS file only, no claim row, until identity at `g = 4` is shown (a spare's probe
  or a follow-up).
- **P1 FALSIFIED or P5 FALSIFIED:** no claim row; the docs say the two levers are not to be combined until the cause is
  fixed; an issue asks why.
- **NUMERICS_FALSIFIED:** the finding goes to XMB's issue; RPX does not re-run until XMB's lane has explained it.
- **SPLIT_INEXACT:** an issue on XMB's split, as XMB registers; no re-run until it is explained.
- **P2 UNTESTED (gate) or (product):** a RESULTS note; no spare is used for that reason (it is a result).
- **VOID, REFUSED_MEMORY, or P2 UNTESTED (self-pairs):** a spare id. Two consecutive VOID or HARNESS_ERROR results stop
  the lane until an amendment simplifies the kit.

**Launch before merge** (AGENTS.md section 10): the box installs the lane head on `registration/rpx`. No result is cited
until this registration and the package tree the box installed are on `main` with green CI. Because RPX changes no
package code, its package tree is `main`'s at the lane's base; if `main`'s package code moves before the lane head is
launched, `main` is merged into the lane head first (the lesson of `rpr-5090-1` and `xmb-5090-1`).

## Runs, cost and the guards

- **Run ids:** `rpx-5090-1` is the reading; `rpx-5090-2` and `rpx-5090-3` are spares, under the flicker rule (an id
  refused before the create, or refused by the box before any measurement, is consumed and is not an attempt).
  `rpx-dry-<n>` are USD 0 correctness runs on the RTX A2000 (a small fixture, never a reading).
- **Box:** one RTX 5090, compute capability 12.0, at most **1.00 USD/h** including storage, on a verified/secure host,
  vast machine 56838 excluded (a slow RTX 5090), at least 120 GB free disk and 64 GiB host RAM.
- **Wallclock:** cap **2.5 h**. Expected about 45 minutes: the install and premise, the 61.1 GB fetch, P140's 65 s load,
  the warm-up with both guards, the speed run (272 presentations at about 2 to 2.8 s, about 11 minutes) and the probe
  (24 short steps).
- **Worst case: 3.80 USD**, which is 2.5 h x 1.00 USD/h plus 65 GB x 0.02 USD/GB (the checkpoint and the install),
  inside the issue's proposed ceiling of 6 USD.
- **Before any box:** the kit's CPU tests (a rehearsal of the real box script and reducer on a tiny model), a USD 0
  correctness pre-flight of the kit on the RTX A2000 (recorded on the issue; sets no bar), and the launcher's
  `--validate` on the filled manifest.
