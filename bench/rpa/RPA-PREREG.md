# RPA: where does route-plan reuse's gain come from, the host read or the device-side plan build? (registered before any run)

Registered 2026-12-17 against experts4bit-qlora `04cbff241aa1c407eedcc9b07e2f514310db5195` (`main`, package tree
`5a782e95eb54ed30fdaaf6e0cc631fbc27aefe31`), with grouped-nf4-gemm pinned at `30adb1bfa76f95f9ce4a4c29734b8f36de907eca`
(0.51.0, the kernel commit e4b's CI installs).

- **Lane: RPA** (route-plan attribution), named at registration. It has no P-number and changes no package code.
- **Issue: #2271.** It is the work item, and it authorizes no run. A run needs an owner line on the issue that names the
  box class and a spend ceiling.
- **The change it measures:** RPR (`E4B_ROUTE_PLAN_REUSE=1`, #2248, on `main`; lane #2247, `bench/rpr/RPR-PREREG.md`).
  The design is RPX's (#2252, `bench/rpx/RPX-PREREG.md`, "The design"). Every number this document borrows is named as
  borrowed, with its source.
- This text is frozen at the commit that adds it, which is pushed alone on `registration/rpa` before any RPA
  measurement exists. The kit follows in later commits on that branch. A change after this commit is a dated amendment
  in a sibling file, written before the run it affects.
- RPA measures code already on `main`, so its one pull request is opened after its run and carries this registration,
  the kit, the receipts and the results (AGENTS.md section 10).
- No default moves on this lane.

## The question

On P140's configuration (Qwen3-30B-A3B, experts offloaded, `enable_fast_train(dgrad=True)`, P140's recipe and data,
`layer_major_step` at `moe_group=1`, one RTX 5090), RPR's reuse removes two things from each checkpoint recompute: the
**device-side plan build** and the **host read** of the plan's group sizes. How much of RPR's step-time gain does
removing each one alone recover?

What is not asked: any other model, card, recipe or `moe_group`; the stock accumulation loop; a default; whether RPR is
worth having (RPR's lane answers that); why a removed piece costs what it costs, beyond the in-box microbenchmark
(REPORTING).

## What reuse removes (read from source at `04cbff24`)

- **The plan.** `fused_experts_train_forward` gets its plan from `dispatch_plan(top_k_index, E, lambda:
  _dispatch_plan(top_k_index, k, E))` (`engines/fast.py` 775). `dispatch_plan` is imported by name from
  `engines/route_plan.py` (`fast.py` 71), so the call reads the module attribute `fast.dispatch_plan` each time.
- **Building one** (`_dispatch_plan`, `fast.py` 728-735): `flat = top_k_index.reshape(-1)`; `order =
  torch.argsort(flat, stable=True)` (732); `token_rows = order // k` (733); then `_group_by_expert(flat, E)` (734), which
  fills a per-expert count on the device (`counts = torch.zeros(E, ...)`, `counts.scatter_add_(...)`, 209-210), reads it
  to the host (`counts_h = counts.tolist()`, 211: the one device-to-host read) and makes the host lists of non-empty
  experts and their sizes (212-213).
- **Reuse** (`route_plan.dispatch_plan`, 143-170). Inside e4b's reentrant checkpoint (`engines/ckpt_offload.py` 95 and
  108, `scoped`), the invocation's first call builds and records each plan (151-156); its second call, the recompute,
  hands the recorded plan back (157-165) and builds nothing. Each reuse ORs a route check into a device flag (173-188),
  read once per backward (196-209; `layer_major_step` runs one backward, `engines/layer_major.py` 409).

So the recompute under reuse skips (a) the argsort and the division, (b) the count kernel, and (c) the read and the host
lists that follow it.

## The four arms

| arm | index | `E4B_ROUTE_PLAN_REUSE` | what the recompute does in each MoE layer pass |
|---|---|---|---|
| `off` | 0 | 0 | builds its plan: argsort, division, count, read (`main`'s code) |
| `read_only` | 1 | 1 | takes the reused plan, then runs the device-side build (argsort, division, count) and discards it: only the read is removed |
| `build_only` | 2 | 1 | takes the reused plan, then runs `_group_by_expert` (count and read) on its own top-k and discards the host lists: only the argsort and the division are removed |
| `on` | 3 | 1 | takes the reused plan (`main`'s code) |

**The count kernel stays in `build_only`.** The read reads the counts, so an arm that keeps a read of fresh sizes keeps
the kernel that makes them. The count kernel is therefore removed only in `on`: `build_only` measures the argsort and the
division, and the count shows up in the additivity residual (P4), which the microbenchmark prices (P7).

**How the variants are made: in the box script, never in the package.** For a `read_only` or `build_only`
presentation the box binds `fast.dispatch_plan` to a wrapper; for `off` and `on` it binds it back to
`route_plan.dispatch_plan`, so those two arms run `main`'s code exactly. The wrapper calls `route_plan.dispatch_plan`
unchanged and returns what it returns. Only when that call was a reuse (its `STATS["reused"]` went up by one) does it add
the discarded work:
- `read_only`: `order = torch.argsort(flat, stable=True)`; `order // k`; the count kernel exactly as `fast.py` 209-210.
  No read.
- `build_only`: `fast._group_by_expert(flat, E)`, `main`'s own function (count and read), and a host comparison of the
  lists it returns with the reused plan's (counted; free once the read is done).

Rebinding `route_plan.dispatch_plan` would not reach the call (fast holds its own name), and wrapping
`fast._dispatch_plan` would reach only builds, never reuses; `fast.dispatch_plan` is the one name that sees both. The
kit's tests bind the wrapper to `main`'s source: they fail if `_dispatch_plan`, `_group_by_expert` or the call at
`fast.py` 775 change.

**The counts per layer-major step** (48 MoE layers, 4 micro-batches, the forward and the recompute):

| arm | plans built | reused | shadow device builds | shadow reads | plan-path host reads | argsorts | count kernels |
|---|---|---|---|---|---|---|---|
| `off` | 384 | 0 | 0 | 0 | 384 | 384 | 384 |
| `read_only` | 192 | 192 | 192 | 0 | 193 | 384 | 384 |
| `build_only` | 192 | 192 | 0 | 192 | 385 | 192 | 384 |
| `on` | 192 | 192 | 0 | 0 | 193 | 192 | 192 |

The `on` row is RPR's registered count (RPR-PREREG.md, "What a P140 step performs": 192 builds, 192 reuses, one flag
read). Every reuse arm also runs the route check's three device operations per reuse; they are the same in all three.

## What each statistic estimates

All statistics are paired inside a training step (below). For arm-draw X, `X(s)` is its wall at step `s`, and every
median is over the 32 timed steps (2 to 33). Per draw `x` in {a, b}:
- `D_x = median_s(off_x(s) - on_x(s))`: RPR's whole saving on this wall.
- `D_R,x = median_s(off_x(s) - read_only_x(s))`: what removing the read alone saves.
- `D_B,x = median_s(off_x(s) - build_only_x(s))`: what removing the argsort and the division alone saves.
- **The shares** `sigma_R,x = D_R,x / D_x` and `sigma_B,x = D_B,x / D_x`.
- **The additivity** `A_x = (D_R,x + D_B,x) / D_x`. If the pieces' costs add, A is 1 less the count kernel's share
  (it is in neither single removal) and less any interaction; the route check's three operations and the wrapper's
  Python call (below) also sit in the residual, at microseconds a pass. A below 1 means the two removals each recover
  little and only together much; above 1, that they overlap.
- **Rounding.** sigma_R, sigma_B and A are rounded to four decimal places before any bar is applied, so a value that
  equals a bar in exact arithmetic is read at the bar.
- `S_x = median_s(off_x(s) / on_x(s))`, the gate's ratio (RPX's S_R1 on this lane's wall).

## The two models, and what each predicts

**The hypothesis under test (H_build).** Reuse's gain is the device-side plan build, which grows with `T·k` and the
expert count. Qwen3-30B-A3B and OLMoE route top-8 over 128 and 64 experts; Mixtral-8x7B routes top-2 over 8, and RPR's
measured gains follow that order: S of 1.08 to 1.26 on Qwen3-30B-A3B across three hosts (`bench/rpr/RESULTS-rpr.md`),
1.17 on OLMoE and 1.004 on Mixtral-8x7B (`bench/rpf/RESULTS-rpf.md`). RPX found that a read removed at `moe_group=4`
is worth about 2.8 times one removed at `moe_group=1` (`bench/rpx/RESULTS-rpx.md`, c_4 / c_1 2.777 and 2.802), so the
count of reads does not set the gain. **H_build predicts: `build_only` recovers most of the gain (sigma_B near 1),
`read_only` very little (sigma_R near 0), A near 1.** What `build_only` removes is the argsort and the division, not the
count kernel (above), so P2 tests H_build in that form: that the argsort and the division carry the build's cost. If the
count kernel carried it instead, H_build would hold while P2 read FALSIFIED and P4 sub-additive; P7 prices the count
kernel on its own, and the RESULTS file reads that case from P4's residual and P7, not from P2.

**The alternative named here (H_stall).** The gain is the read's stall: the host waits at each read for the stream to
drain, and the device then waits while the host launches the rest of the layer's recompute and backward. RPR's
registration lists this among what it did not price (RPR-PREREG.md, "Not priced": with no read in the backward the host
can queue a layer's work while its staging copy runs). A stall grows with the work queued ahead of the read, which would
also make a read worth more at `moe_group=4`. **H_stall predicts: sigma_R near 1, sigma_B near 0, A near 1.**

**The scale the gains imply** (illustration, never a bar). RPR's absolute saving on its three Qwen3-30B-A3B hosts was
about 0.58, 0.58 and 0.13 s a step (RPX-PREREG-AMENDMENT-1.md), and 0.71 s on RPX's host (`rpx-5090-1`, d_1). Over 192
recompute passes that is about 0.7 to 3.7 ms per pass. Under H_build the argsort and the division over one pass's
`T·k` slots (T is a padded micro-batch: two alpaca rows, a few hundred to about 2,000 tokens each) would have to cost
that much; the microbenchmark (P7) measures what they cost on the card on their own.

## Seen data, disclosed

No RPA box, dry run or pre-flight existed when this was written. The design, the bars and the predictions were written
after reading the results above, which are on `main`: RPR's three readings, RPF's two and RPX's one, with their
receipts. They shaped the design (RPX's interleaving held its self-pairs at 0.9980 to 1.0021 on `rpx-5090-1`, so it is
reused unchanged) and one bar: the gross gradient check (below) is set from `rpx-5090-1`'s step-0 cosines of the
`moe_group=1` presentations against `1off_a`, 0.99992 to 0.99993 (`bench/rpx/receipts/rpx-5090-1/`, the verdict's G2).
They set nothing else here.

## The design: RPX's, with four arms at `moe_group=1`

One training trajectory of 34 steps (P140's: 2 warm, 32 timed). Inside every step the step's four micro-batches are
**presented eight times**, each arm twice (draws `a` and `b`), back to back, at the same parameters; a presentation is
`zero_grad` and one `layer_major_step`. Then one optimizer step, on the gradients of the last presentation.

- **The order inside a step** is RPX's: the step's row of the 4 x 4 Williams square over the arms (0 `off`, 1
  `read_only`, 2 `build_only`, 3 `on`), rows `0 1 3 2`, `1 2 0 3`, `2 3 1 0`, `3 0 2 1`, row `s mod 4` at step `s`; the
  first four positions run the row in order and the last four in reverse.
- **The draws swap halves every four steps:** the first half is the `a` draws when `floor(s / 4)` is even and the `b`
  draws when it is odd. Over the 32 timed steps each draw of each arm takes each of the eight positions four times.
  Step 0's first presentation is `off_a` (the gradient reference).
- **Every statistic is paired inside a step** and only then a median over steps, so a host level switch that falls
  inside one step moves one of 32 values, not a median.
- **The wall** is a presentation's `zero_grad` and `layer_major_step`, CUDA-synchronised at both ends. It leaves out the
  optimizer step (the same for every arm at a step), so the differences D are not moved by it.
- **The wrapper's own cost.** In the two variant arms each of the 384 plan calls goes through one extra Python call and
  a counter read, a few microseconds each: under 2 ms a step, charged against the variants (it makes `D_R` and `D_B`
  smaller, never larger).

## The run (`bench/rpa/`, built from `bench/rpx/` and `bench/rpr/` by named substitution)

- **Stack:** e4b at the launch commit (the lane head on `registration/rpa`: `main` with this registration and the kit);
  grouped-nf4-gemm `30adb1bfa76f95f9ce4a4c29734b8f36de907eca`; torch 2.8.0+cu128 (the image's), transformers 5.18.0,
  bitsandbytes 0.50.2, `huggingface_hub>=0.23,<2`; Qwen/Qwen3-30B-A3B @ `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`;
  P140's data slice (alpaca `train[:400]`, sha256 `68e3d31c194ebd8fee4330808a46642f443aecf4e16b78e5eb39fd21b16079c5`),
  staged from the controller and checked on the box.
- **Refused before anything is fetched** (RPX's runner): any other version; a tree without `route_plan.ENV ==
  "E4B_ROUTE_PLAN_REUSE"`, `RoutePlanMismatchError`, `fast.dispatch_plan is route_plan.dispatch_plan`, or the source
  lines the variants wrap and copy (`fast.py` 731-735, 209-213 and 775, and `route_plan.py` 164-165, matched as text;
  `fast.py` must call `dispatch_plan(` exactly once); a card other than the RTX 5090
  class at compute capability 12.0; less than 120 GB of free disk or 64 GiB of host RAM; and any environment variable
  named `E4B_*`, `GNF4_*` or `NF4_QLORA_*`, or `LAYER_MAJOR`, `OFFLOAD_EXPERTS`, `OFFLOAD_PIN`, `TRAIN_ARENA`,
  `TRITON_INTERPRET`, other than the launcher's `E4B_SHA` and `GNF4_SHA` (so `E4B_DOWN_SKIP` and `E4B_GROUPING` are
  unset). The box sets `E4B_OFFLOAD_STATS=1` and `E4B_ROUTE_PLAN_REUSE` itself.
- **Environment:** P140's `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `HF_HUB_DISABLE_XET=1`,
  `TOKENIZERS_PARALLELISM=false`, and RPR's `CUBLAS_WORKSPACE_CONFIG=:4096:8` in the box process's starting environment
  (the probe's deterministic mode needs it there), as RPX.
- **Premise:** at the launch commit, before the fetch, `tests/test_route_plan_reuse.py`, `tests/test_layer_major.py`,
  `tests/test_offload_hold.py` and `tests/test_offload.py` must pass on the box with exactly the registered count and
  none skipped: RPR's **92** (none of the four files has changed since RPR's and RPX's kits counted them; RPX's 136 was
  these 92 and XMB's 44). Another count needs a dated amendment before the run.
- **The model:** P140's `_load`, as RPX: `load_moe_4bit_streaming(..., torch.bfloat16, r=16, alpha=16, offload=True,
  pin=True, quant_type="nf4")`, `gradient_checkpointing_enable(use_reentrant=False)`, then
  `enable_fast_train(dgrad=True)`, which must report 48 patched modules and route 48 layers through e4b's reentrant
  checkpoint.
- **Recipe (P140's):** seq 2048, micro-batch 2 x accumulation 4, weights 1/4 each, AdamW 8-bit at lr 2e-4, seed 3407,
  34 steps (2 warm, 32 timed), r 16 / alpha 16, `moe_group=1`. P140's `encode`, `micro_batches`, `pad` and `weights_of`
  are imported from `bench/p140/p140_box.py`.
- **One process, one load, in this order:**
  1. the load; the adapter snapshot on the host (P140's hash and RPR's fingerprint recorded);
  2. **warm-up:** P140's stock forward and backward on step 0's first micro-batch, then one `layer_major_step` per arm on
     step 0's micro-batches in the arms' index order (layer-major's drift guard runs in `off`'s), a reset after each.
     Recorded per call: the losses, the stagings, the plan, shadow and dispatch counters. A raise is recorded (its type
     and the arm) and the box goes straight to the microbenchmark and the probe (steps 6 and 7);
  3. **census:** one presentation per arm on step 0's micro-batches, in index order, each after a reset, under
     `torch.cuda.set_sync_debug_mode("warn")` (set back to `"default"` after each): the synchronising calls flagged and
     the counters. A raise is recorded and the box goes to the microbenchmark and the probe;
  4. a reset, a new AdamW 8-bit, the seeds; the allocated memory is recorded (REPORTING);
  5. **the speed run:** 34 steps of eight presentations, as in "The design". A step's micro-batches are padded once.
     Before each presentation, outside the wall: `E4B_ROUTE_PLAN_REUSE` set to `0` for `off` and `1` otherwise,
     `fast.dispatch_plan` bound for the arm, the staging and peak counters reset. Per presentation: the arm, the draw,
     the position, the wall, the four losses (hex), the stagings, the peak allocated memory, the change in the plan
     counters, the shadow counters and `XMB_STATS`'s dispatches, and grouped-nf4-gemm's route and tile counters' change
     (RPX's). At step 0 only, after the wall: `off_a`'s adapter gradients copied to the host as the reference, and every
     presentation's compared with them (RPX's comparison: the global cosine and per-tensor relative L2, fp64 sums). A
     raise is recorded in its presentation and ends the speed run; the probe still runs;
  6. **the microbenchmark** (P7; REPORTING, after the speed run whatever it did, a raise recorded);
  7. **the identity probe** under e4b's deterministic mode: `enable_training_determinism()` and
     `E4B_TRAIN_DETERMINISTIC=1`. Eight short arms, each from the snapshot after a reset with a new optimizer and
     `route_plan.reset_route_plan_reuse()`, 3 steps each (steps 0-2), untimed, `moe_group=1`: `P_off_1`,
     `P_read_only_1`, `P_build_only_1`, `P_on_1`, `P_off_2`, `P_read_only_2`, `P_build_only_2`, `P_on_2`. Per step: every
     micro-batch's loss (hex), the fingerprint of every adapter gradient after the backward and before the optimizer
     step, the plan and shadow counters, and whether a library guard ran in that call; after the last step, the
     adapters' fingerprint (RPR's: sha256 over each trainable parameter's name, dtype, shape and bytes, in
     `named_parameters()` order).
- **A reset** is P140's: adapters restored from the snapshot, gradients `None`, every offloaded layer evicted, garbage
  collected, the allocator cache emptied, the peak counter reset, the seeds reset.

## The rule (`bench/rpa/rpa_reduce.py`)

The reducer reads the records in the order the box writes them, and stops reading where the box stopped.

**1. VOID, the whole reading** (STRICT), on what exists: the warm-up record missing; any record that exists but cannot
be read; off-pin stacks or
model revision, another recipe, mixed stacks across records, or an installed e4b commit other than the run's (`E4B_SHA`);
`enable_fast_train` patched other than 48 modules; other than 48 offload handles; other than 48 layers on e4b's reentrant
checkpoint.

**2. After rule 1, a raise, if any, decides, and its outcome is final.** The reducer reads the first raise in the
warm-up, the census or the speed run:
- a `RoutePlanMismatchError`: **SPEED_VOID** (P5 FALSIFIED; P1 is still scored);
- anything else: **VOID**.

**3. The warm-up, when nothing raised** (VOID): the calls are not the four arms in index order; `read_only`,
`build_only` or `on` staged other than 96 layers, or `off` 96 or fewer (its drift guard's forwards stage more).

**4. The census and the speed run, when nothing raised** (VOID):
- the census or speed record missing; the speed run not 34 steps of eight presentations, or a presentation's position,
  arm or draw not the registered order; the speed run not started from the snapshot;
- stagings: the speed run's first presentation other than 96, any later one other than 95;
- **the binding**, on every census and speed presentation: the plan counters exactly the table above (`built` 384 for
  `off`, 192 otherwise; `recorded` and `reused` 0 for `off`, 192 otherwise; `checks` 0 for `off`, 1 otherwise; `fresh`,
  `shape_fallback` and `mismatches` 0); the shadow counters exactly the table (`read_only`: 192 device builds, 0 reads;
  `build_only`: 0 device builds, 192 reads, 192 of them with host lists equal to the reused plan's; `off` and `on`: 0);
  `fast.dispatch_plan` bound to the wrapper in exactly the two variant arms; `XMB_STATS` 0 dispatches;
- step 0's four per-micro-batch losses not bit-identical across all eight presentations (all run at the snapshot's
  parameters; nothing an arm changes runs before the backward);
- a step-0 presentation without its gradient comparison.

**HARNESS_ERROR** is the launcher's outcome for a run that ends without the reducer's verdict file; it is not a reducer
verdict.

**5. The gross check** (G): every step-0 presentation's adapter gradients have a global cosine of at least **0.999** to
`off_a`'s. Without the deterministic mode two presentations of one arm differ only by float atomics (RPX's `1off_b`
read 0.99992); a variant that changed what the backward computes would sit far below. If it fails the reading is
**NUMERICS_FALSIFIED**: P2, P3 and P4 are UNTESTED, P1 and P5 are scored, and the finding goes on the issue.

**6. Speed**, read only when nothing above has VOIDed it and G holds; all of it paired inside a step.
- **Self-pairs:** for each arm, `median_s(arm_b(s) / arm_a(s))`, all four inside **[0.98, 1.02]** (RPX's band, on
  RPX's statistic). Outside, P2, P3 and P4 are **UNTESTED (self-pairs)** and the next spare id is used while one
  remains; never a wider bar. The reducer then writes no wall, D, S, sigma or A (only the self-pairs and the slow level's
  share), so the choice of a spare cannot follow the shares.
- **The gate:** `min(S_a, S_b)` at least **1.05**, and `D_a` and `D_b` both above 0 (the gate's number is borrowed from
  RPX Amendment 1, A1.3, with its reason: a gain outside the self-pair band). Below it, P2, P3 and P4 are **UNTESTED
  (gate)**: RPR's saving on this wall is too small to divide. That is a result and takes no spare.
- **The resolution:** for each draw `x`, `max over arms |self-pair - 1| x median_s(off_x(s))` at most **0.10 x D_x**.
  A self-pair inside the band still allows one arm's draw to sit up to 2 % of the wall off the other; near the gate on a
  fast host (steps of about 1.6 s, D about 0.08 s) that could be 40 % of D, more than the 0.25 between the share bars.
  Above it, P2, P3 and P4 are **UNTESTED (resolution)** and the next spare id is used while one remains (it is a
  property of the host's noise, as the self-pairs are). The reducer writes the shares in this case (the self-pairs
  passed), but the spare does not depend on them.

## Predictions (written before any data)

**P1, identity (STRICT).** In the probe, on every step's per-micro-batch loss hex, every gradient fingerprint and the
final adapter fingerprint. The first rule that applies:
1. **UNTESTED** when the probe did not run or one of its eight arms did not finish (the deterministic mode refused, an
   arm raised, ran another number of steps, did not start from the snapshot, or failed the binding: every non-guarded
   step's plan and shadow counters as the table, by arm). A `RoutePlanMismatchError` here also makes P5 FALSIFIED.
2. **UNTESTED** when `P_off_1` and `P_off_2` differ: the control does not reproduce itself.
3. **HELD** when each of `P_read_only_1`, `P_read_only_2`, `P_build_only_1`, `P_build_only_2`, `P_on_1` and `P_on_2`
   equals `P_off_1`.
4. **FALSIFIED** otherwise, naming the arms that differ.

Why bytes are expected: every reuse arm hands the recompute the forward's plan (RPR's P1, HELD on four boxes), and a
variant's extra work writes only tensors and lists that nothing reads.

**P2, `build_only`'s share (STRICT; the hypothesis's main claim, in the form above).** With the speed read and the
self-pairs, the gate and the resolution passed:
- **HELD** iff `sigma_B,a >= 0.50` and `sigma_B,b >= 0.50`: removing the argsort and the division alone recovers at
  least half of RPR's saving;
- **FALSIFIED** iff `sigma_B,a <= 0.25` and `sigma_B,b <= 0.25`;
- **INCONCLUSIVE** otherwise.

**P3, `read_only`'s share (STRICT; the hypothesis's second claim).** Under the same conditions:
- **HELD** iff `sigma_R,a <= 0.25` and `sigma_R,b <= 0.25`: removing the read alone recovers at most a quarter;
- **FALSIFIED** iff `sigma_R,a >= 0.50` and `sigma_R,b >= 0.50`;
- **INCONCLUSIVE** otherwise.

**P4, additivity (STRICT; a check on the decomposition).** Under the same conditions:
- **HELD** iff `A_a` and `A_b` both lie in **[0.80, 1.20]**: the two single removals add up to the whole within 20 %;
- **FALSIFIED (sub-additive)** iff both are below 0.80, **FALSIFIED (super-additive)** iff both are above 1.20;
- **INCONCLUSIVE** otherwise.
The count kernel, which no single removal removes, sits in this residual with the route check and the wrapper; its
share is about P7's count time over `D / 192`.

**What the models predict.** H_build: P2 HELD, P3 HELD, P4 HELD. H_stall: P2 FALSIFIED, P3 FALSIFIED, P4 HELD. A shares
pair with both singles near 0 and A well below 1 fits neither (the gain would need both pieces gone at once), and is
recorded as measured.

**P5, the route check stays silent (STRICT).** No `RoutePlanMismatchError` in the warm-up, the census, any presentation
or any probe arm.

**P6, the census (REPORTING).** Flagged synchronising calls, by the table's arithmetic: `off - on` 191, `build_only - on`
192, `read_only - on` 0. RPX's census read `1off - 1on` as 192, one more than the arithmetic (as RPR's dry runs did); the
other two differences are read against the arithmetic. A non-zero `read_only - on` would mean the device-side build
synchronises on its own.

**P7, the plan build's own cost (REPORTING; a cross-check, read by no verdict).** In the box, on the card, at the real
shapes: for each of step 0's four micro-batches' token counts T and the largest T of the run, with `k` and `E` read from
the model's config (8 and 128), top-k indices drawn uniformly (each token's `k` experts distinct, a fixed seed): 20
warm-up and 200 timed repetitions, the device idle before each, of the argsort, the division, the count kernel, the
read-only arm's whole shadow build, the read alone (`counts.tolist()`) and `_dispatch_plan` whole. Per piece the median
device time (CUDA events) and the median host time to launch it; for the read and the whole plan, the host wall. The
reducer sets the per-pass values beside them: `D_B / 192` against the argsort and the division, `D_R / 192` against the
read, and `(D - D_R - D_B) / 192` against the count kernel.

**Speed (REPORTING):** per draw and arm the median wall; `median_s(off/read_only)` and `median_s(off/build_only)`; the
residual `J_x = median_s(read_only_x(s) + build_only_x(s) - off_x(s) - on_x(s))`; S against RPR's registered band
[1.0029, 1.0120]; the share of steps whose `off` walls sit above 1.1 times their median; the timed peaks per arm; the
step-0 gradient comparison of every presentation; the kernel counters.

**How likely each outcome is, as this lane's author judges it before the run.** P1 HELD 90 %. P5 HELD 97 %. The
device-side build is a few kernels over a few thousand slots, and RPR's census found it adds no synchronisation (RPX's
`1off` flagged 409 calls, 384 of them plan reads), so this author leans to H_stall: P2 HELD 10 %, FALSIFIED 65 %,
INCONCLUSIVE 10 %; P3 HELD 10 %, FALSIFIED 65 %, INCONCLUSIVE 10 %; P4 HELD 60 %, FALSIFIED 15 %, INCONCLUSIVE 10 %; the
rest UNTESTED or VOID (15 %: the gate, a self-pair, the resolution, the gross check, the box).

| verdict | licenses | does not license |
|---|---|---|
| reading VALID | the speed rules (self-pairs, gate, resolution) and P2, P3, P4 may be read | anything by itself |
| reading VOID | P1 and P5 as scored; nothing about speed; the next spare id is used while one remains | any share or ratio |
| SPEED_VOID (a `RoutePlanMismatchError`) | P5 FALSIFIED's finding; P1 as scored | any share or ratio |
| NUMERICS_FALSIFIED (P2, P3, P4 UNTESTED (numerics)) | P1 and P5 as scored; a finding on the issue that a variant changed the step's gradients | any share |
| P1 HELD | each variant, and reuse itself, leaves P140's losses and adapter gradients unchanged byte for byte under the deterministic mode, on this card and stack | identity without the deterministic mode |
| P1 UNTESTED | nothing about identity | |
| P1 FALSIFIED | a finding: the named variant changed bytes; the shares are read as measured but the RESULTS file says the variant was not a pure removal | |
| P2 HELD | removing the argsort and the division alone recovers at least half of RPR's saving on this configuration and wall (sigma_B as measured) | that their own device time is the mechanism (P7 cross-checks it); any other model or card |
| P2 FALSIFIED | removing the argsort and the division alone recovers at most a quarter: H_build fails here in P2's form | that the device-side build as a whole is not the cost (the count kernel is in no single removal: P4's residual and P7); a mechanism for the rest |
| P2 INCONCLUSIVE | sigma_B stated, no direction | |
| P3 HELD | removing the read alone recovers at most a quarter (sigma_R as measured) | |
| P3 FALSIFIED | removing the read alone recovers at least half of RPR's saving | that the read's own latency is the mechanism (P7); if the census's `read_only - on` is not 0, the RESULTS file says the device-side build synchronised on its own |
| P3 INCONCLUSIVE | sigma_R stated, no direction | |
| P4 HELD | the two shares are read as parts of one gain that add | |
| P4 FALSIFIED | the direction; each share is stated only as what that single removal recovers, never as a part | a split of the gain into parts |
| P4 INCONCLUSIVE | A stated | a split of the gain into parts |
| P2, P3, P4 UNTESTED (self-pairs) or (resolution) | nothing about speed; the next spare id is used while one remains | |
| P2, P3, P4 UNTESTED (gate) | the note that RPR's saving on this wall was below 1.05 | anything about the split |
| P5 HELD | no recompute in these presentations routed differently from its forward | that none ever does |
| P5 FALSIFIED | a finding: reuse is unsafe as built. A mismatch in the warm-up, the census or the speed run makes the reading SPEED_VOID; one only in the probe leaves the speed reading as measured, stated beside the finding | |
| P6, P7 (REPORTING) | the numbers as measured | any verdict |

## Consequence, registered now

The order of reading is: VOID; SPEED_VOID; NUMERICS_FALSIFIED; UNTESTED (self-pairs), which takes a spare; UNTESTED
(gate), a result that takes none; UNTESTED (resolution), which takes a spare; then P2, P3 and P4.

- **P2, P3 and P4 read with P1 HELD and P5 HELD:** a RESULTS file stating the split as measured (sigma_R, sigma_B, A and
  P7 beside them), and no claim row: RPA says where RPR's gain comes from on this box; it licenses no speed (RPR's lane
  does that) and no default. Either outcome names the follow-up it points to (a cheaper plan build under H_build; a
  read that does not stall the host under H_stall), as a new issue, not as this lane's work.
- **P2, P3 and P4 read with P1 UNTESTED:** the same RESULTS file, which says that the variants' purity was not shown
  on this box; no spare is used for that reason.
- **P1 FALSIFIED or P5 FALSIFIED:** the RESULTS file states it; an issue asks why.
- **NUMERICS_FALSIFIED:** the finding goes on the issue; no spare is used, and the lane stops until it is explained.
- **VOID, UNTESTED (self-pairs) or UNTESTED (resolution):** the next spare id, while one remains (the owner line's
  ceiling still binds). Two consecutive VOID or HARNESS_ERROR results stop the lane until an amendment simplifies the
  kit. When the spares are spent, the lane reports what it has, every reading side by side, and stops.
- **UNTESTED (gate):** a RESULTS note; no spare is used for that reason.

**Launch before merge** (AGENTS.md section 10): the box installs the lane head on `registration/rpa`. No result is cited
until this registration and the package tree the box installed are on `main` with green CI. RPA changes no package code,
so its package tree is `main`'s at the lane's base; if `main`'s package code moves before the lane head is launched,
`main` is merged into the lane head first.

## Runs, cost and the guards

- **Run ids:** `rpa-5090-1` is the reading; `rpa-5090-2` and `rpa-5090-3` are spares, under the flicker rule (an id
  refused before the create, or refused by the box before any measurement, is consumed and is not an attempt).
  `rpa-dry-<n>` are USD 0 correctness runs on the RTX A2000: the box script and the reducer on a small fixture, driven by
  a dry-run script outside the kit (the runner refuses any card but the RTX 5090); never a reading.
- **Box:** one RTX 5090, compute capability 12.0, at most **1.00 USD/h** including storage, on a verified/secure host,
  vast machines 56838 and 34917 excluded (RPR-PREREG-AMENDMENT-1.md and RPX-PREREG-AMENDMENT-1.md), at least 120 GB free
  disk and 64 GiB host RAM.
- **Wallclock:** cap **2.5 h**. Expected under an hour: the install and premise, the 61.1 GB fetch, the 65 s load, the
  warm-up, the census, the speed run (272 presentations at about 1.6 to 3.6 s, under 17 minutes), the microbenchmark
  (seconds) and the probe (24 short steps).
- **Worst case: 3.80 USD**, which is 2.5 h x 1.00 USD/h plus 65 GB x 0.02 USD/GB (the checkpoint and the install),
  inside the issue's proposed ceiling of 6 USD.
- **Before any box:** the kit's CPU tests (a rehearsal of the real box script and reducer on a tiny model, and the
  variants' wrapper on `main`'s plan code), an optional USD 0 correctness pre-flight on the RTX A2000 (recorded on the
  issue; sets no bar), and the launcher's `--validate` on the filled manifest.
