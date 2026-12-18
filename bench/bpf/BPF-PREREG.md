# BPF: does prefetching the offloaded experts for the backward speed up P140's layer-major step? (registered before any run)

Registered 2026-12-17 against experts4bit-qlora `2dfb396a81c962d8bec0f9bf58283f2b14a70688` (`main`). The change is at
`45531f14` on branch `feat/bpf` (#2274): three commits on `49cd7115`, the `main` before (the commit between changes only
bench and docs). They are the change, then the fixes and tests two independent review passes asked for. The package code
is the same at `ad10cb23` and `45531f14`; the line numbers below are read at either. grouped-nf4-gemm is pinned at
`30adb1bfa76f95f9ce4a4c29734b8f36de907eca` (0.51.0, the kernel commit e4b's CI installs).

- **Lane: BPF** (backward prefetch), named at registration. It has no P-number.
- **Issue: #2273.** It is the work item, and it authorizes no run. A run needs an owner line on the issue that names the
  box class and a spend ceiling.
- **Pull request: #2274**, one pull request for the feature and this lane (AGENTS.md section 10).
- **No package-tree hash is registered.** The commits above are what this text was read against. The box installs
  the lane head at the launch commit: the change merged with the `main` of that day (a release may land first). Its
  package tree is that `main`'s plus the change, whatever its hash.
- This text is frozen at the commit that adds it, which is pushed alone on `registration/bpf` (branched from the `main`
  above) before any BPF measurement exists. The change is merged into that branch after it, then the kit. A change after
  this commit is a dated amendment in a sibling file, written before the run it affects.
- No default moves on this lane.

## The question

On P140's configuration (Qwen3-30B-A3B with its experts offloaded to pinned host memory, `enable_fast_train(dgrad=True)`,
P140's recipe and data, `layer_major_step` at `moe_group=1`, one RTX 5090), with route-plan reuse on
(`E4B_ROUTE_PLAN_REUSE=1`) in both arms, take the two arms

| arm | `E4B_BACKWARD_PREFETCH` |
|---|---|
| `off` | 0 |
| `on` | 1 |

Is the step faster with the flag on, and are its losses, gradients, adapters and held-out loss the same bytes?

What is not asked: any other model, card, recipe or `moe_group` for speed (`moe_group=4` is checked for identity only);
the stock accumulation loop; a default; a routed (touched-experts-only) prefetch.

## What the change does (read from source at `ad10cb23`)

- **Today.** A training stage copies a layer's whole expert stack, synchronously on the compute stream:
  `_ExpertOffload.stage()` calls `_copy_home_to_device("sync")` (`engines/offload.py` 713). The layer's recompute kernels
  follow it on the same stream. So in a checkpointed backward each layer's recompute first waits on the device for its own
  copy.
- **With the flag** (`BPF_ENV`, 383; read at every `stage()`, 700), `stage()` runs `_stage_bpf` (726).
  - **Learning.** Inside a backward it learns the order the backward stages its layers in. Handle A staged, then B, in
    the same backward (the same graph-task id) makes B A's next.
  - **Consuming** (756-769). A layer whose copy was issued is consumed: any other issued copy is evicted unused, the
    previous resident is evicted, the copy is bound to the layer's parameters only now (`_bpf_bind`, 839; 767), and the
    compute stream waits on its event (768; `_consume_ready_event`, 672-693, the wait at 687). Until it is bound, the
    layer's parameters are the 0-element placeholders, so a read before its stage fails loudly.
  - **Issuing.** The handle's learned next is then issued (`_bpf_issue`, 786). Its destinations are allocated on the
    compute stream with each home's layout, and the side stream waits for the compute stream's work so far (825) before
    it copies (`_bpf_copy`, 806).
  - **An unused copy** is marked for the side stream when it is evicted (1061).
  - **Counters.** `BPF_STATS` (395) counts every step of this. Its `ready` / `in_flight` split is a host-time snapshot
    (whether the copy had finished when the host staged its layer), not the device's wait; the device's wait is the
    prefetch stall and slack that `E4B_OFFLOAD_STATS=1` records.
- **With the flag off**, `stage()` is the code that was there, call for call. Nothing is learned and every copy is
  synchronous.

## The design numbers (the pull request's step 1; borrowed records named)

- **Bytes.** One layer's experts are **339,738,624 B**: 603,979,776 parameters at 0.5 B, plus fp32 absmax per 64
  (P140's registration, "Bytes"). A steady layer-major step stages 95 layers: 47 in the forward (the previous backward left
  layer 0 resident) and 48 in the backward. With the flag on, 47 of the backward's 48 are prefetched: all but the first
  layer of each backward.
- **What one copy takes at each borrowed box's pinned host-to-device ceiling:**

  | box | ceiling (its `report_offload_environment` line) | one copy | 47 copies |
  |---|---|---|---|
  | `rpx-5090-1` | 20.05 GB/s | 16.94 ms | 0.796 s |
  | `rpr-5090-1` | 22.63 GB/s | 15.01 ms | 0.706 s |
  | `rpr-5090-2` | 27.54 GB/s | 12.34 ms | 0.580 s |
  | `rpr-5090-3` | 45.36 GB/s | 7.49 ms | 0.352 s |

- **Why those copies are on the critical path.** RPR's `on` walls (`bench/rpr/RESULTS-rpr.md`) are 2.239 s on
  `rpr-5090-1` and 1.556 s on `rpr-5090-3`, each the mean of the box's two `on` medians (2.2402 and 2.2375; 1.5631 and
  1.5494). Three cautions:
  - these walls include the optimizer step, which this lane's wall leaves out;
  - `rpr-5090-1`'s reading is void for citation (its package tree was never on `main`). Its walls are used here only as
    a description of that host, for the design, and set no bar;
  - the argument is the design's, not a measurement of this change.
  - Take out 95 copies at each box's ceiling and 0.813 s and 0.845 s are left. The two hosts' links differ two-fold and
    their CPUs by two generations, yet the remainder is the same.
  - The steps differ by 0.683 s, 96 % of the 0.715 s their copies differ by.
  - So on those two hosts the copies sit on the critical path close to in full. P140's own fit, without RPR, charged
    1.139 s per 32.3 GB on a 22.8 GB/s box, about 80 % of pure copy time (`bench/p140/RESULTS-p140.md`).
  - The two Zen 2 hosts (`rpr-5090-2`, `rpx-5090-1`) leave about 1.25 s, so they carry host-bound time that may already
    hide some copy.
- **What no record holds.** The duration of a copy. Every P140-family kit set `E4B_OFFLOAD_STATS=1` but recorded only
  the copy count. This kit records each copy's duration per presentation (below), so the box measures its own staging
  time.
- **What can hide.** Per layer, the smaller of the copy and that layer's recompute and backward.
  - The non-copy step on the two desktop hosts is about 0.83 s (optimizer included). The backward's share of it is an
    assumption, not a record: two thirds to five sevenths (the recompute repeats the forward, and the gradients cost
    about one to one and a half forwards), so 11.5 to 12.5 ms a layer.
  - That puts the saving near all 47 copies on a PCIe 5.0 host: 0.35 s, a step ratio near 1.29 on `rpr-5090-3`'s step.
  - On a PCIe 4.0 host it is near 47 x 12 ms: 0.55 s, near 1.33 on `rpr-5090-1`'s.
  - Where the backward is host-bound it is less, down to nothing.
- **Memory.** One more layer resident inside the backward: at most +339,738,624 B of allocated peak. Each of the four
  tensors is a multiple of 2 MiB, so the allocator adds no rounding. The destinations come from the compute stream's
  pool, so reserved memory grows by at most the same layer.

## The design: arms interleaved inside each step (RPX's design, two arms)

The lane runs **one training trajectory**. Inside every training step it presents that step's four micro-batches **four
times**: each arm twice (draws `a` and `b`), back to back, at the same parameters. A presentation is `zero_grad` and one
`layer_major_step` (forward and backward). After the four, one optimizer step. Every statistic is **paired inside a
step**, then its median is taken over the 32 timed steps (RPX-PREREG.md, "The design": host levels that last 5 to 10
steps move one of 32 values, not a median).

- **The order inside a step.** The step's row of the 2 x 2 square over the arms (0 `off`, 1 `on`) is used, row `s mod 2`
  at step `s`: rows `0 1` and `1 0`. The first two positions run the row in order and the last two in reverse:
  `r0 r1 r1 r0`.
- **The draws swap halves every two steps.** At step `s` the first half's presentations are the `a` draws when
  `floor(s / 2)` is even, and the `b` draws when it is odd.
- **Balance.** Over any four consecutive steps, each arm-draw takes each of the four positions exactly once. Over the 32
  timed steps (2 to 33) it takes each position 8 times. Step 0 runs row 0 with the `a` draws first, so its first
  presentation is `off_a`.
- **The self-pair** of an arm is the median over the 32 timed steps of `b(s) / a(s)`.
- **The optimizer step** uses the last presentation's gradients.
- **The step count** stays P140's: 34 steps, 2 warm and 32 timed, from P140's 400-row slice; 136 presentations.
- **The wall** is a presentation's `zero_grad` and `layer_major_step`, CUDA-synchronised at both ends, without the
  optimizer step (RPX's).

## The run (`bench/bpf/`, built from `bench/rpx/` by named substitution)

- **Stack:**
  - e4b at the launch commit: the lane head on `registration/bpf`, which is `main` with this registration, the change
    and the kit;
  - grouped-nf4-gemm `30adb1bfa76f95f9ce4a4c29734b8f36de907eca`;
  - torch 2.8.0+cu128 (the image's), transformers 5.18.0, bitsandbytes 0.50.2, `huggingface_hub>=0.23,<2`;
  - Qwen/Qwen3-30B-A3B @ `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`;
  - P140's data slice (alpaca `train[:400]`, sha256 `68e3d31c194ebd8fee4330808a46642f443aecf4e16b78e5eb39fd21b16079c5`),
    staged from the controller and checked on the box.
- **Refused before anything is fetched** (RPX's runner, plus one term):
  - any other version;
  - a tree without `offload.BPF_ENV == "E4B_BACKWARD_PREFETCH"`, `BPF_STATS`, `reset_backward_prefetch_stats` and
    `_ExpertOffload._stage_bpf`, or without RPR's `route_plan.ENV` and XMB's `moe_group`;
  - a card other than the RTX 5090 class at compute capability 12.0;
  - less than 120 GB of free disk or 64 GiB of host RAM;
  - any environment variable named `E4B_*`, `GNF4_*` or `NF4_QLORA_*`, or `LAYER_MAJOR`, `OFFLOAD_EXPERTS`,
    `OFFLOAD_PIN`, `TRAIN_ARENA` or `TRITON_INTERPRET`, other than the launcher's `E4B_SHA` and `GNF4_SHA`.

  The box sets `E4B_OFFLOAD_STATS=1`, `E4B_ROUTE_PLAN_REUSE=1` and `E4B_BACKWARD_PREFETCH` itself.
- **Environment** (RPX's): `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `HF_HUB_DISABLE_XET=1`,
  `TOKENIZERS_PARALLELISM=false` and `CUBLAS_WORKSPACE_CONFIG=:4096:8`, in the box process's starting environment.
- **Premise:** at the launch commit, before the fetch, these must pass on the box with exactly the registered count and
  none skipped:
  - RPX's five files: `tests/test_route_plan_reuse.py`, `tests/test_layer_major.py`, `tests/test_offload_hold.py`,
    `tests/test_offload.py` and `tests/test_layer_major_xmb.py`. That is RPX's 136, measured on its box; none has
    changed on `main` since RPX counted it.
  - The change's `tests/test_backward_prefetch.py`: 45 items, 29 that run on a CPU and 16 CUDA-only. With every
    prefetch destination poisoned (0xFF) when it is allocated, and `E4B_OFFLOAD_STATS=1` as the box runs, the CUDA-only
    ones include two stream-order cases:
    - the side stream held back about 50 ms, so the compute stream's wait on the copy is all that keeps the layer's
      kernels off the poisoned bytes;
    - the compute stream held back in the stand-in's backward, so the side stream's wait is all that keeps a prefetch
      out of a block still being read.
    The CUDA wrong-link test delays its unused copy, which exercises the evict's mark for the side stream. These items
    have not run on any card before the box.
  - Together **181**. The count is from collection (`pytest --collect-only`) and the CPU run, not from a card. A
    failure or another count refuses the box before the fetch (rc 25), at the cost of the install.
- **The model:** P140's `_load`, through RPX's `load`. That is `load_moe_4bit_streaming(..., torch.bfloat16, r=16,
  alpha=16, offload=True, pin=True, quant_type="nf4")`, `gradient_checkpointing_enable(use_reentrant=False)`, then
  `enable_fast_train(dgrad=True)`. It must report 48 patched modules and route 48 layers through e4b's reentrant
  checkpoint.
- **Recipe (P140's):** seq 2048, micro-batch 2 x accumulation 4, weights 1/4 each, AdamW 8-bit at lr 2e-4, seed 3407,
  34 steps (2 warm, 32 timed), r 16 / alpha 16. P140's `encode`, `micro_batches`, `pad` and `weights_of` are imported
  from `bench/p140/p140_box.py`. The 16 held-out rows are P140's `held`: the first 16 encoded rows with a supervised token
  after the first 272.
- **One process, one load, in this order:**
  1. **The load** and the adapter snapshot on the host (hash recorded).
  2. **The warm-up.** P140's stock forward and backward on step 0's first micro-batch (flag off). Then
     `layer_major_step` on step 0's micro-batches as `off` (layer-major's drift guard runs here), then as `on` (the
     process's first backward with the flag on: it only learns), each after a reset. Recorded per call: the stagings by
     copy policy, the BPF and plan counters, the losses. A raise is recorded, and the box goes straight to the probe
     (step 6).
  3. **The census.** One presentation per arm on step 0's micro-batches, `off` then `on`, each after a reset, under
     `torch.cuda.set_sync_debug_mode("warn")`, set back to `"default"` after each: the synchronising calls flagged, and the
     counters. A raise is recorded, and the box goes to the probe.
  4. **A reset,** a new AdamW 8-bit, the seeds; the allocated memory is recorded (REPORTING).
  5. **The speed run:** 34 steps of four presentations each, as in "The design". A step's four micro-batches are padded
     once, before its first presentation.
     - Before each presentation, outside the wall: `E4B_BACKWARD_PREFETCH` is set to `1` or `0`; the offload copy
       records, the allocated and reserved peak counters and nothing else are reset.
     - Per presentation: the arm, the draw, the position, the wall and the four losses (float and hex).
     - Also the copies by policy (`sync`, `prefetch`) and each policy's summed copy time from `E4B_OFFLOAD_STATS`'s CUDA
       events, read after the wall. Also the prefetch stall and slack, the peak allocated and reserved memory, and the
       change of the BPF and plan counters.
     - At step 0 only, after the wall: `off_a`'s adapter gradients are copied to the host as the reference (it is the
       step's first presentation). Every step-0 presentation's gradients are compared with it (RPX's comparison: the
       global cosine and each tensor's relative L2 difference; read by P1g).
     - A raise is recorded in its presentation and ends the speed run; the probe still runs.
  6. **The identity probe** under e4b's deterministic mode (`enable_training_determinism()` and
     `E4B_TRAIN_DETERMINISTIC=1`), RPX's probe with the flag in RPR's place and RPR on throughout.
     - Eight short arms, each from the snapshot after a reset with a new optimizer, 3 steps each (steps 0-2), untimed:
       `P4_off_1 P4_on_1 P4_off_2 P4_on_2` at `moe_group=4`, then `P1_off_1 P1_on_1 P1_off_2 P1_on_2` at `moe_group=1`.
     - Per step: every micro-batch's loss (hex), the fingerprint of every adapter gradient (after the backward, before the
       optimizer step), the stagings by policy and the BPF and plan counters. Also whether the model met a library guard
       in that call: XMB's split guard runs at the first `moe_group=4` step.
     - After the last step: the adapters' fingerprint. For the four `moe_group=1` arms, also the held-out loss: P140's
       held-out loop, the 16 rows as 8 micro-batches of 2 in eval mode under `no_grad`, mean of the losses, float and
       hex, with the arm's flag set; then `model.train()` again before the next arm.
- **A reset** is RPX's: the adapters restored from the snapshot, gradients `None`, every offloaded layer evicted,
  garbage collected, the allocator cache emptied, the peak counters reset, the seeds reset. The learned links are not
  reset; they are the layer order.

## The rule (`bench/bpf/bpf_reduce.py`)

The reducer reads the records in the order the box writes them, and stops reading where the box stopped. `n = 48`.
"Stagings by policy" are the copies `E4B_OFFLOAD_STATS` recorded in a call, by policy. "The BPF counters" are the change
of `BPF_STATS` over a call. RPR's counts per step are RPX's: at `moe_group=1`, 192 plans built, recorded and reused
with one flag read; at `moe_group=4`, 48, 48 and 48 with one; no `fresh`, no shape fallback and no mismatch at either.

**1. VOID, the whole reading** (STRICT), on what exists:
- the warm-up record is missing, or the reducer cannot read a record;
- off-pin stacks or model revision, another recipe, mixed stacks across records, or an installed e4b commit other than
  the run's (`E4B_SHA`);
- `enable_fast_train` patched other than 48 modules; other than 48 offload handles; other than 48 layers on e4b's
  reentrant checkpoint.

**2. A raise in the warm-up, the census or the speed run decides first, and its outcome is final.** An out-of-memory
error in an `on` call or presentation is **REFUSED_MEMORY** (the whole reading). Anything else is **VOID**, a
`RoutePlanMismatchError` included (RPR is on in both arms, so it is no finding about this flag).

**3. The warm-up's terms, when nothing raised** (VOID):
- the calls are not `off` then `on`;
- `off`: more than 96 stagings, every one `sync` (its drift guard's forwards stage more), and every BPF counter 0;
- `on`: exactly 96 stagings, every one `sync`, and the BPF counters exactly `linked` 47, `backward_sync` 48 and every
  other counter 0. The process's first backward with the flag on learns and issues nothing.

**4. The census and the speed run, when nothing raised** (VOID):
- the census or speed record is missing, or the census lacks an arm;
- the census's binding: `off` 96 `sync` and every BPF counter 0; `on` 49 `sync` and 47 `prefetch`, with the BPF
  counters below; both with RPR's `moe_group=1` counts;
- the speed run has other than 34 steps of four presentations, or a presentation's position, arm or draw is not the
  registered order;
- **stagings by policy:**
  - the speed run's first presentation (`off_a` at step 0, cold) other than 96 `sync`;
  - any later `off` presentation other than 95 `sync`;
  - any later `on` presentation other than 48 `sync` and 47 `prefetch`;
- **the binding**, on every presentation:
  - RPR's `moe_group=1` counts;
  - `on`: the BPF counters exactly `issued` 47, `consumed` 47, `ready` plus `in_flight` 47, `backward_sync` 1,
    `linked` 0 and `unused` 0;
  - `off`: every BPF counter 0;
- a step-0 presentation without its gradient comparison.

**HARNESS_ERROR** is the launcher's outcome for a run that ends without the reducer's verdict file; it is not a reducer
verdict.

Otherwise the reading is **VALID**.

## Predictions (written before any data)

**P1, identity at `moe_group=1` (STRICT; the lane's identity).** In the probe's four `P1_*` arms, read on every step's
per-micro-batch loss hex, every gradient fingerprint and the final adapter fingerprint. The first rule that applies:
1. **UNTESTED** when the probe did not run or one of the four arms did not finish: the deterministic mode refused, an arm
   raised, ran another number of steps, did not start from the snapshot, or failed the binding. The binding is checked
   on every step the box did not mark as meeting a library guard:
   - RPR's counts at the arm's `moe_group`;
   - stagings by policy: `off` 96 `sync` at step 0 (cold after the reset) and 95 at steps 1 and 2; `on` 49 `sync` and 47
     `prefetch` at step 0, and 48 and 47 at steps 1 and 2;
   - the BPF counters: `on` exactly as in the speed run (`issued` 47, `consumed` 47, `ready` plus `in_flight` 47,
     `backward_sync` 1, `linked` 0, `unused` 0), `off` all 0.
2. **UNTESTED** when `P1_off_1` and `P1_off_2` differ: the control does not reproduce itself.
3. **HELD** when `P1_on_1` and `P1_on_2` each equal `P1_off_1`.
4. **FALSIFIED** otherwise.

Why bytes are expected: the prefetch puts the same bytes in the same parameters before the compute stream reads them,
and every kernel reads the same values. Only the time a copy crosses the link moves. The deterministic mode leaves
`fill_uninitialized_memory` off (`engines/train_determinism.py`), and the flag moves allocations; so before a
FALSIFIED is documented as the flag's, an amendment re-runs the probe with that fill on (see "Consequence").

**P1x, identity at `moe_group=4` (STRICT; the composition with XMB).** P1's rules on the four `P4_*` arms, with RPR's
`moe_group=4` counts in the binding. The first `moe_group=4` step of the process meets XMB's split guard; the box marks
it, and it is left out of the binding, as in RPX.

**P1g, the speed run's gradients (STRICT; a gross check outside the deterministic mode).** At step 0 every presentation
runs at the snapshot's parameters, and its adapter gradients are compared with `off_a`'s. Outside the deterministic mode
two draws of one arm differ by atomics; `rpx-5090-1`'s `1off_b` read a maximum relative difference of 0.0213 and a cosine
of 0.99992 (borrowed for scale only). With `r` = `off_b`'s maximum relative difference:
- **HELD** when `on_a` and `on_b` each have a maximum relative difference of at most `max(3 r, 0.01)` and a cosine of
  at least 0.999 (the floor keeps the bar near the atomics' scale if `off_b` happens to repeat `off_a` exactly);
- **FALSIFIED** otherwise: a prefetch read before its copy finished would show as a gross difference here, which P1,
  run under the deterministic mode, could miss;
- **UNTESTED** without the step-0 comparisons.

**P1s, the speed run's losses (STRICT).** At every step of the speed run the four presentations run at the same
parameters, and the forward is not touched by the flag. The layer a forward starts with was left by the previous
presentation's backward, by prefetch after an `on`. The first rule that applies:
1. **UNTESTED** without a speed record, or when at some step `off_a`'s and `off_b`'s per-micro-batch losses differ in
   their bits (the forward does not repeat itself on this host);
2. **HELD** when at every step that ran, `on_a`'s and `on_b`'s losses are `off_a`'s bits;
3. **FALSIFIED** otherwise.

**P2, speed (STRICT; the lane's test).** Read only on a VALID reading.
- **The self-pairs first:** `median_s(off_b(s) / off_a(s))` and `median_s(on_b(s) / on_a(s))` both inside
  **[0.98, 1.02]** (RPX's band, on the same statistic). Outside, P2 is **UNTESTED (self-pairs)**, and a spare id may be
  used; never a wider bar.
- **Then, per draw x in {a, b}:** `S_x = median_s(off_x(s) / on_x(s))`.
  - **LICENSED** iff `min(S_a, S_b) >= 1.05`;
  - **SLOWER** iff `max(S_a, S_b) <= 0.98`;
  - **NO_GAIN** otherwise.
- **The bar is borrowed: 1.05 is RPX's gate** (RPX-PREREG-AMENDMENT-1.md, A1.3), on the same optimizer-free wall. It
  sits outside the self-pair band. Checked against the staging time: the fastest link a 5090 host offers (PCIe 5.0,
  about 50 GB/s pinned) makes the 47 prefetchable copies 0.319 s. A quarter of that, 0.080 s, hidden on a 1.5 s step
  reaches 1.056.

**Speed (REPORTING), each against what the design predicts:**
- `S = min(S_a, S_b)` against the band **[1.10, 1.40]**, point about 1.3. The band is the design's: about 1.29 where
  every copy hides behind its layer's backward (PCIe 5.0), about 1.33 where the copy is longer (PCIe 4.0), both computed
  on walls that include the optimizer. It is lower on a host-bound host.
- **The hidden fraction** per draw, `h_x = d_x / D`, against **[0.5, 1.0]**:
  - `d_x = median_s(off_x(s) - on_x(s))`;
  - `D = 47 x tau`, where `tau` is the median, over the timed `off` presentations, of their mean `sync` copy time.
  So `D` is this box's own staging time for the 47 copies the flag moves.
- **The device's wait for the prefetches:** the median, over the timed `on` presentations, of the prefetch stall and of
  the slack (`E4B_OFFLOAD_STATS`'s events). Also the host-time `ready` share of `consumed`, which is not a measure of
  the device's wait.
- **The rest:**
  - each arm-draw's median wall and the ratios of those medians;
  - the pinned ceiling the box measures, and `D` against `47 x 339,738,624 B` at that ceiling;
  - the census's flagged synchronising calls, `on - off`, predicted **0** (the change adds no host read: it queries an
    event, never waits on one).

**P3, memory (STRICT).** For each draw, take the largest timed-step allocated peak of `on` minus that of `off`. It is at
most **356,515,840 B**: one staging, 339,738,624 B, plus 16 MiB.
- REPORTING: the same difference against exactly one staging, and the reserved-memory difference against one staging
  plus 64 MiB.
- UNTESTED when the speed run did not reach a timed step with both.
- Against P140's bars (REPORTING): `on`'s timed peak against P140's stock-loop peak of 8.41 GB. P140's Q4 asked
  layer-major's peak to be at or below the stock loop's; the margin is thin (RPX's `1on` timed peak, 7,962,888,192 B,
  plus one staging is 8.30 GB).

**P4, held-out (STRICT).** The held-out loss after the probe's `moe_group=1` arms:
- **UNTESTED** when any of the four is missing, or `P1_off_1` and `P1_off_2` differ in its bits;
- **HELD** when `P1_on_1`'s and `P1_on_2`'s equal `P1_off_1`'s bits;
- **FALSIFIED** otherwise.

The held-out pass runs under `no_grad` in eval mode, which never reaches the prefetch, so P4 follows from P1's equal
adapters. It checks the evaluation path the claim would be read through; it adds no independent evidence about the
backward.

**How likely each outcome is, as this lane's author judges it before the run:**
- P1 HELD 90 %; P1x HELD 85 %; P1g HELD 92 %; P1s HELD 92 %; P3 HELD 90 %; P4 HELD 88 %.
- For P2: LICENSED 65 %, NO_GAIN 15 %, SLOWER 2 %, UNTESTED or VOID (a self-pair, the box) 18 %.
- The main risk to P2 is a host-bound backward, where the copies already hide behind host work. The Zen 2 hosts'
  remainders say such hosts exist.

| verdict | licenses | does not license |
|---|---|---|
| reading VOID | nothing about speed; P1, P1x and P4 as scored, and P1g, P1s and P3 as scored where the speed run exists (their own rules decide; the VOID does not); a spare id may be used | any S |
| HARNESS_ERROR (the launcher's) | nothing; a spare id may be used | anything |
| REFUSED_MEMORY | the finding that the flag does not fit this step on this card | any S |
| P1 HELD | the flag leaves this step's losses, adapter gradients and adapters unchanged byte for byte under the deterministic mode, at `moe_group=1`, on this card and stack | identity without the deterministic mode, other models or cards |
| P1x HELD | the same at `moe_group=4` | |
| P1, P1x or P1s FALSIFIED | a finding, once the fill-on re-run confirms it (Consequence): the flag changes bytes | any speed claim |
| P1g HELD | no gross difference in the speed run's step-0 gradients, outside the deterministic mode | identity outside the deterministic mode |
| P1g FALSIFIED | a finding: a prefetch race in the timed path | any speed claim |
| P1, P1x, P1g, P1s or P4 UNTESTED | nothing about that check | |
| P2 LICENSED | `E4B_BACKWARD_PREFETCH=1` speeds up P140's layer-major step on an RTX 5090 by S as measured, on this host | a speed-up on other hosts, cards, models, recipes or loops; a default |
| P2 NO_GAIN | the note that the gain on this host was below 1.05 | that it helps nowhere |
| P2 SLOWER | a finding: the flag slows this step | |
| P2 UNTESTED (self-pairs) | nothing about speed; a spare id may be used | |
| P3 HELD / FALSIFIED | the extra memory, stated as measured, under / over one staging plus 16 MiB | |
| P3 UNTESTED | nothing about memory | |
| P4 HELD / FALSIFIED | the held-out loss is / is not the same bits after the probe's steps | |

## Consequence, registered now

The order of reading: VOID or REFUSED_MEMORY; then UNTESTED (self-pairs), which takes a spare; then P2.

- **P2 LICENSED with P1, P1g, P1s and P3 HELD:** a RESULTS file, and one claim row and one STATUS clause beside P140's,
  in this pull request. P1x and P4 are stated beside them, whatever they read. The flag stays opt-in. Its docstring may
  then say what it measured, citing the row.
- **P2 LICENSED with P3 FALSIFIED** (and the identity checks HELD): the claim row states the measured memory difference.
- **P2 LICENSED with P1, P1g or P1s UNTESTED:** the RESULTS file only, no claim row, until identity is shown (a spare's
  probe or speed run).
- **P1, P1x or P1s FALSIFIED:** first an amendment re-runs, on a spare id, the check that failed with the uninitialised-
  memory fill on (`torch.utils.deterministic.fill_uninitialized_memory = True`): the probe for P1 or P1x, the speed run
  for P1s.
  - **If it still differs:** no claim row; the docstring says the flag is not identity-preserving; an issue asks why;
    no further run until it is explained.
  - **If it reads HELD:** the first reading is reported beside it as an uninitialised read that the moved allocations
    exposed, and an issue finds that read. The check is then read from the re-run. A claim row may follow only once the
    issue shows the read exists with the flag off too.
- **P1g or P4 FALSIFIED:** no claim row; an issue; no run until it is explained.
- **P2 NO_GAIN or SLOWER:** a RESULTS note; no spare is used for that reason (it is a result). The change may still
  merge opt-in, with the note.
- **VOID, REFUSED_MEMORY, HARNESS_ERROR, or P2 UNTESTED (self-pairs):** a spare id. Two consecutive VOID or HARNESS_ERROR
  results stop the lane until an amendment simplifies the kit.

**Launch before merge** (AGENTS.md section 10): the box installs the lane head on `registration/bpf`. Its package tree
is `main`'s plus the change. No result is cited until this registration, the change and the package tree the box
installed are on `main` with green CI. If `main`'s package code moves before a box is launched, `main` is merged into
the lane head first. Once a box has run, this pull request merges before any other package change, or the lane runs a
spare.

## Runs, cost and the guards

- **Run ids:** `bpf-5090-1` is the reading; `bpf-5090-2` and `bpf-5090-3` are spares, under the flicker rule (an id
  refused before the create, or refused by the box before any measurement, is consumed and is not an attempt).
  `bpf-dry-<n>` are USD 0 correctness runs on the RTX A2000 (a small fixture, never a reading), optional.
- **Box:** one RTX 5090, compute capability 12.0, at most **1.00 USD/h** including storage, on a verified/secure host.
  Vast machines 56838 and 34917 are excluded: RPX's exclusions (a slow RTX 5090; a host that voided two lanes'
  self-pairs). At least 120 GB free disk and 64 GiB host RAM.
- **Wallclock:** cap **2.5 h**. Expected about 45 minutes: the install and premise, the 61.1 GB fetch, P140's load, the
  warm-up, the census, the speed run (136 presentations at about 1.5 to 3.7 s, under 9 minutes) and the probe (24 short
  steps and 4 held-out passes).
- **Worst case: 3.80 USD.** That is 2.5 h x 1.00 USD/h plus 65 GB x 0.02 USD/GB (the checkpoint and the install), under
  6 USD.
- **Before any box:**
  - the kit's CPU tests (a rehearsal of the real box script and reducer on a tiny model);
  - the launcher's `--validate` on the filled manifest;
  - optionally, a USD 0 correctness pre-flight on the RTX A2000, recorded on the issue. It sets no bar.
