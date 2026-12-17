# RPR — does reusing the forward's MoE dispatch plan in the checkpoint recompute speed up P140's layer-major step?

**Question.** Under gradient checkpointing each MoE layer's fused training forward runs twice per micro-batch, and both
runs build the same dispatch plan, ending in one device-to-host read. With `E4B_ROUTE_PLAN_REUSE=1` the recompute takes
back the plan its checkpointed forward built, and that read goes. On P140's configuration (Qwen3-30B-A3B, expert offload,
`enable_fast_train(dgrad=True)`, `layer_major_step`, one RTX 5090), is the step faster, and is every loss and every
adapter gradient the same bytes?

**What is claimed if it holds.** A step-time ratio for this configuration on the RTX 5090 class, and byte identity of the
step under e4b's deterministic mode. **Not claimed:** any other model, recipe, card or checkpoint kind; any default change;
anything about Hugging Face's non-reentrant checkpoint, where the flag does nothing.

Issue: experts4bit-qlora#2247. The change: `engines/route_plan.py` and its two call sites, in the commit after this
one on `registration/rpr` (the feature pull request's tree, cherry-picked unchanged).

## The change under test

`E4B_ROUTE_PLAN_REUSE=1`, opt-in, default off.
- **Today, on `main` at `310311505b89837edfeaaa9d03d14961a342fac1`**: `fused_experts_train_forward`
  (`experts4bit_qlora/engines/fast.py`, 726) builds the plan at 760-763. It is a stable argsort of the `[tokens, k]`
  slots, `order // k`, and `_group_by_expert` (186-211), whose `counts.tolist()` (209) is the one host read.
- **The change**: `ckpt_offload.reentrant_checkpoint` and `offloaded_checkpoint` (93, 83) wrap the layer function in a
  scope when the flag is on. The scope's first call records each MoE call's plan; its second call, the recompute, takes
  them back in call order. With the flag off the checkpoint receives the function itself.
- **The check**: each reuse ORs `(recomputed top-k != recorded top-k).any()` into a device flag, with no host read. The
  flag is read once when the backward ends. A set flag raises `RoutePlanMismatchError` out of `backward()`, and reuse
  turns off for the process.
- **What a plan holds**: the permutation and the token rows (int64), the host sizes and ids, and a uint8 copy of the
  forward's top-k (128 experts), from the forward to the recompute; never a staged expert weight.

## What a P140 step performs (read before any bar)

- **Plan builds.** `enable_fast_train` patches all 48 MoE layers and routes them through e4b's reentrant checkpoint
  (P140 RESULTS: 48/48). Each micro-batch runs each layer's fused forward once in the forward and once in the
  recompute, under either loop. That is 2 × 48 × 4 = **384 plan builds per step**, in both arms of P140.
  TC1 amendment 12's profile counts the same at this model and M = 4: 768 `_gemm_nf4_grouped` calls per step, two per
  layer pass (`bench/h2h-2026-10-02/tc1/RESULTS-tc1-prof945.md`).
- **Host syncs.** Since TC1 amendment 10 a fused MoE layer pass makes one host sync, `_group_by_expert`'s read
  (`RESULTS-tc1-syncab.md`, "host syncs per MoE layer pass": 13 legacy, 1 new). grouped-nf4-gemm's index uploads
  go through its 256-slot pinned ring, which waits only when it wraps onto a copy still in flight (it did not wait
  once there). So **384 plan-path syncs per step**.
- **With the flag on.** 192 builds (the forwards, 192 syncs) and 192 reuses (none). Add one flag read per backward:
  1 per step under `layer_major_step` (one backward, `layer_major.py` 196) and 4 under the stock loop.
  **Net: 191 fewer syncs per layer-major step, 188 per stock step.**
- **Counted on the card.** The dry runs (below) counted the builds, the reuses and the flag reads exactly as above, at
  the fixture's n = 2. The reading repeats that census on Qwen3-30B-A3B (P6).

## Seen data, disclosed (sets no bar)

Two USD 0 dry runs of this kit, `rpr-dry-1` and `rpr-dry-2`, ran on the RTX A2000 before this registration was committed.
They used the tiny fixture (`rpr_tiny.py`: 2 layers, 8 experts, hidden 512), the card's own stack (torch 2.11.0,
grouped-nf4-gemm 0.45.0, transformers 5.19.0), and the kit's whole driver, runner, box and reducer path.
- **Counts and identity.**
  - Every step of every `on` arm reused all 8 of its recompute plans and read the flag once per backward (1
    layer-major, 4 stock). Every `off` step built 16.
  - The probe read P1 HELD in both loops.
  - The unlocked speed arms' step-0 gradients and final adapters were also byte-identical, on against off, on that
    card.
  - P4's differences were 0.05 MiB (stock) and 0.11 MiB (layer-major). No mismatch was raised.
- **The census.** Flagged syncs off minus on read 8 (layer-major) and 4 (stock), against this registration's arithmetic
  of 7 and 4 at n = 2. One synchronising call in the layer-major `off` step is not accounted for. P6 stays REPORTING.
- **Timing.** On that fixture and host the `on` arms ran 9 to 19 % faster (S of 1.09 to 1.19). That is 2 to 8 ms of
  step per net removed read, against TC1's 0.12-0.18 ms. A self-pair fell outside the band in each run; the host is
  shared.

It is a two-layer model on a host-bound card, and it shows that the unpriced overlap (below) can dominate where the
host is the bottleneck. It sets nothing here. The bar and the band are the TC1 arithmetic's, written before these runs,
and the timing is not carried to an RTX 5090.

## The estimate, and the bars it sets

**The cost of one host sync** is borrowed from TC1 amendments 10 and 12, the only measurement of e4b removing syncs from
this step. They used Qwen3-30B-A3B, RTX 5090 hosts, resident training and TC1's alpaca fixture, so only the number
(µs of step per removed sync) is borrowed:
- `tc1-5090-38`, shipped arm: 4.136 → 3.581 s/step (draw means) for 12 × 384 = 4,608 syncs removed per step: **120 µs**
  per sync.
- `tc1-5090-38`, matched arm: 5.240 → 4.440 s/step: **174 µs**.
- `tc1-5090-41`, matched arm: 3.924 → 3.119 s/step for 4,436 fewer `cudaStreamSynchronize` calls: **181 µs**.

**Two adjustments, both against the change:**
- The syncs removed there sat between small host operations inside one pass. The sync removed here is the last one in
  its pass, often right after a layer's staging copy. Its bubble is not measured. The low end ASSUMES **60 µs**, half
  the lowest reading; nothing measured supports a lower or a higher floor.
- The change adds four small device operations per layer pass: the uint8 copy of the top-k in the forward, and `ne`,
  `any` and `logical_or_` in the reuse. Each is priced at 5 µs of host time, 3.84 ms per step (192 passes × 4 × 5 µs),
  in every column. The five or more launches a reuse removes (the argsort's, the division, the count's fill and scatter,
  the read) are not counted.

**Per step**, against P140's `p140-5090-1` medians (L1a 2.597 s, A0a 6.017 s). Those medians come from P140's stack (e4b
0.55.0, grouped-nf4-gemm 0.46.0, no `CUBLAS_WORKSPACE_CONFIG`): they set the scale of the denominator only. This lane's
own `off` arms are the reference every verdict reads.

| | syncs removed | saved, low (60 µs) | saved, point (120 µs) | saved, high (181 µs) | S = off / on, low / point / high |
|---|---|---|---|---|---|
| layer-major | 191 | 7.62 ms | 19.08 ms | 30.73 ms | **1.0029 / 1.0074 / 1.0120** |
| stock | 188 | 7.44 ms | 18.72 ms | 30.19 ms | **1.0012 / 1.0031 / 1.0050** |

(Each column subtracts the 3.84 ms of added operations from syncs × µs.)

**Not priced, in either direction.**
- *Up.* The staging copies are asynchronous (`offload.py`, 597-599). Without a host read in the backward, the host can
  queue a layer's backward work while that layer's staging copy runs. With the read, it waits for the copy in that
  layer's first recompute. P140's fit put about 1.14 s per step into copies, roughly half of them in the backward. How
  much host work would overlap them is not measured.
- *Down.* Running ahead, the host can wrap grouped-nf4-gemm's 256-slot index ring onto a copy still in flight, and the
  ring then waits on that copy's event. The census's sync-debug count (P6) does not see those waits. The box records
  the ring's `staged`, `waits` and `overflow` per arm.

The lane has no instrument that separates these from the sync arithmetic, so a reading outside the band is recorded as
outside it and not attributed.

**The bars:**
- **Licence bar (P2):** S_L ≥ **1.0029**, the arithmetic's low end for the layer-major loop, truncated to four places.
- **Self-pair band:** **[0.997, 1.003]** per loop. The `off` self-pair spans three arm slots (1 and 4) and each S ratio
  spans one, so a linear drift that keeps it inside ±0.3 % moves each S ratio by about 0.1 %, a third of the bar. P140's
  L1 self-pair read 1.0018. Outside the band the loop's speed prediction is **UNTESTED**, not a wider bar.
- **Stock loop:** its arithmetic (0.12–0.50 %) is no larger than the drift the same band admits, so a licence could
  not tell it from drift. It is REPORTING only.

## The pins

- e4b: **the launch commit**, the lane head on `registration/rpr`, which holds this registration, the change and the
  kit. The driver derives it from the launch tree and refuses a dirty tree. The box installs it and checks that the
  installed commit is that commit and that `engines/route_plan.py` reads `E4B_ROUTE_PLAN_REUSE`.
- grouped-nf4-gemm 0.51.0 at **`30adb1bfa76f95f9ce4a4c29734b8f36de907eca`**, e4b CI's pin (`.github/workflows/ci.yml`,
  103).
- torch 2.8.0+cu128 (the image's), transformers 5.18.0, bitsandbytes 0.50.2, `huggingface_hub>=0.23,<2`: P140's stack.
- Qwen/Qwen3-30B-A3B @ `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`.
- P140's data slice: alpaca `train[:400]`, staged from the controller as `data.json` with
  `DATA_SHA=68e3d31c194ebd8fee4330808a46642f443aecf4e16b78e5eb39fd21b16079c5`. With the pinned tokenizer its 34
  registered steps hold 326 to 1,668 padded tokens (mean 798.3). The largest micro-batch is 800.

## The run (`bench/rpr/`, P140's kit by named substitutions)

**One process, one load.** It does the following, in order.

1. **Load.** P140's `_load`: Qwen3-30B-A3B's NF4 experts offloaded to pinned host RAM, gradient checkpointing,
   `enable_fast_train(dgrad=True)`. Then the post-load adapter snapshot on the host, as P140.
2. **Untimed warm-up.** A stock forward and backward and a layer-major step (its drift guard runs here) with the flag
   off, then the same two with it on. The adapters are restored after each.
3. **Census.** One step per loop and mode (four steps on step 0's micro-batches, adapters restored after each) under
   `torch.cuda.set_sync_debug_mode("warn")`. It records the synchronising calls flagged and the plan counters.
4. **Speed arms.** Eight arms, each from the snapshot with a new AdamW 8-bit, the same seed and steps, everything
   evicted, the allocator emptied and the peak reset:

   | order | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
   |---|---|---|---|---|---|---|---|---|
   | arm | `L_off_a` | `L_on_a` | `L_on_b` | `L_off_b` | `A_off_a` | `A_on_a` | `A_on_b` | `A_off_b` |

   - `L` is `layer_major_step`; `A` is the stock loop (P140's `_train`, `(loss * w).backward()` per micro-batch).
   - `on` / `off` is `E4B_ROUTE_PLAN_REUSE=1` / `0`, set before the arm, with the plan counters zeroed.
   - P140's recipe: seq 2048, micro-batch 2 × accum 4, r 16 / α 16, AdamW 8-bit, lr 2e-4, seed 3407; 2 warm and 32
     timed steps.
   - Per step it records the wall (CUDA-synced, as P140), every micro-batch's loss (and its float hex), the stagings,
     the peak allocated memory and the plan counters' change.
   - At steps 0 and 1 (warm, untimed) it records a fingerprint of every adapter gradient, taken after the wall is read.
     After the last step it records the adapters' fingerprint, then P140's held-out loss.
5. **Identity probe (P1), under e4b's deterministic mode.** `enable_training_determinism()` and
   `E4B_TRAIN_DETERMINISTIC=1`, which turns on `E4B_TRAIN_DET_GATHER=1`. Eight short arms from the snapshot, untimed:
   - layer-major `PL_off_1 PL_on_1 PL_off_2 PL_on_2`, 3 steps each (steps 0-2);
   - stock `PA_off_1 PA_on_1 PA_off_2 PA_on_2`, 2 steps each (steps 0-1), each backward inside `deterministic_backward()`.

   Per step: every micro-batch's loss (float hex) and the gradient fingerprint, taken after the backward and before the
   optimizer step. After the last step, the adapters' fingerprint.

**The fingerprint.** sha256 over every trainable parameter in `named_parameters()` order: its name, dtype, shape and the
bytes of its `.grad` (or of the tensor, for the adapters). A missing gradient hashes as a marker.

**The environment.** `CUBLAS_WORKSPACE_CONFIG=:4096:8` is in the process's starting environment, because the probe's
deterministic mode needs it there (`train_determinism.py`). So the speed arms run with it too, unlike P140. Both modes
share it, and P140's numbers are context, not an arm. Every other lever is unset, as in P140.

**Card.** The RTX 5090 class, compute capability 12.0. Any other card is refused (rc 15).

**Premise.** Before the fetch, at the launch commit, these must pass on the box with exactly the registered count
(**92**) and none skipped: `tests/test_route_plan_reuse.py`, `tests/test_layer_major.py`, `tests/test_offload_hold.py`
and `tests/test_offload.py`. Most of them run on the CPU. The CUDA cases in `test_route_plan_reuse.py` run on the card:
a recompute that routes differently must raise out of a backward that runs on the device's thread, with one flag read,
and the cache hit's counters must hold there. They use a stand-in for the grouped kernel; the real kernels run in the
dry run and the reading.

## The rule (`rpr_reduce.py`)

**VOID**, the whole reading, if any of these holds:
- an arm record is missing, or an arm hit OOM;
- off-pin or mixed stacks;
- the patched, offloaded or reentrant-checkpointed layer count is not 48;
- step 0's per-micro-batch losses are not bit-identical across the eight speed arms (the forward only, as P140);
- step 0 is not cold, or the stagings per steady step are not exactly 380 (stock) and 95 (layer-major), in every arm,
  on and off;
- an arm did not start from the snapshot, or its start memory is more than 16 MiB off the baseline;
- the warm-up record is missing, differs across arms, or does not read: stock 2n with the flag off and on (one
  micro-batch from cold), layer-major above 2n with it off (its drift guard runs there) and exactly 2n with it on;
- an arm has other than 32 timed steps;
- **the binding fails.** Every step of an `on` arm must build 192 plans, record 192, reuse 192, build none afresh and
  read the flag once per backward (1 layer-major, 4 stock). Every step of an `off` arm must build 384 and record or
  reuse none.

A `RoutePlanMismatchError` in any arm is not VOID: P5 is FALSIFIED. The speed verdict of that arm's loop is VOID, and
the box records the error and goes on.

**"Off-pin"** is enforced by the box before anything is measured (the install, the tripwire, rc 9). The reducer checks
that every arm names the run's e4b commit and the same stack, and that the model path carries the pinned revision.

**Under a VOID reading** the reducer still scores P1 (the probe does not depend on the speed arms) and P5 (a mismatch is a
mismatch), and reports them with the VOID.

## Predictions (written before any data)

**P1, identity (STRICT).** In the probe, per loop, read on every step's per-micro-batch loss hex, every gradient
fingerprint and the final adapter fingerprint. The first rule that applies:
1. **UNTESTED** when the probe did not run or an arm of it did not finish: the deterministic mode refused, an arm raised
   (OOM, a `RoutePlanMismatchError`, any other error, each recorded with its reason), ran another number of steps, did
   not start from the snapshot, or failed the binding (every `on` step reusing every recompute's plan, every `off` step
   building them all). A mismatch here also makes P5 FALSIFIED.
2. **UNTESTED** when `off_1` and `off_2` differ: the control does not reproduce itself.
3. **HELD** when `on_1` and `on_2` each equal `off_1`.
4. **FALSIFIED** otherwise.

The reason to expect bytes: a reuse feeds every downstream kernel the same values the rebuild would. The argsort is
stable, so the rebuild is the same permutation.

**What is byte-equal, and what is not.** Under the deterministic mode the whole step is expected to repeat byte for
byte, so `on` against `off` is a byte comparison. Outside it the speed arms' gradients are not reproducible run to run
(the token gather's `index_add_` atomics and the attention backward), so their step-0 and step-1 fingerprints, on against
off, are REPORTING and need not match (on the A2000 fixture they did). The forward is deterministic either way, so step 0's losses are a VOID rung.
The deterministic mode gathers the tokens through `order` (`E4B_TRAIN_DET_GATHER=1`), so the probe does not exercise the
`token_rows` gather the speed arms use; only the CPU tests compare that path's bytes.

**P2, layer-major speed (the licence).** With the reading VALID and the layer-major self-pairs inside [0.997, 1.003]:
- **LICENSED** iff S_L = min(`L_off_a`/`L_on_a`, `L_off_b`/`L_on_b`) ≥ **1.0029**;
- **NO_GAIN** otherwise;
- **UNTESTED** when a self-pair is outside the band;
- **VOID** when an arm of the loop raised a `RoutePlanMismatchError`.

Medians of the 32 timed steps. REPORTING: S_L inside **[1.0029, 1.0120]**, point 1.0074.

**P3, stock speed (REPORTING).** S_A = min(`A_off_a`/`A_on_a`, `A_off_b`/`A_on_b`), against **[1.0012, 1.0050]**,
point 1.0031. Its self-pairs are reported against the same band. VOID, as P2, after a mismatch in its arms.

**The first arm.** The warm-up and the census use step 0's micro-batches only, so `L_off_a` meets the other steps'
shapes first. P140's first arm, run the same way, read a self-pair of 0.9994; `min()` keeps S conservative either way.

**P4, peak memory (STRICT).** For each of the four on/off pairs (`L_off_a`/`L_on_a`, `L_on_b`/`L_off_b`, and the same for
A), the timed-step peak of `on` minus that of `off` is **≤ 16 MiB**:
- A plan holds 17 bytes per (token, slot): 8 for the permutation, 8 for the token rows and 1 for the top-k copy.
- At most every pass of a step is alive at once under layer-major (48 × 8 × 17 = 6,528 B per padded token): **10.4 MiB**
  at this slice's largest step (1,668 tokens). Under the stock loop it is one micro-batch's 48 passes (5.0 MiB at 800).
- Allocator rounding adds at most 3 × 192 × 512 B = 0.3 MiB.
- The order of allocations and frees is otherwise the same. The recompute no longer allocates its own plan.

The difference itself is REPORTING.

**P5, the check stays silent (STRICT).** No `RoutePlanMismatchError` in any arm, speed or probe. The reentrant checkpoint
restores the RNG state and Qwen3-30B-A3B's router draws none, so the recompute routes as its forward did if it computes
the same router input. One thing could break that: the first call runs under `no_grad` and the recompute with grad on,
and a kernel that picks another implementation by grad mode (an attention backend, say) could move a near-tie in the
top-k. Nothing measured rules that out at this model's size. The dry run checks it on the fixture; on the reading it is
what P5 tests. With the flag off such a recompute is silent today, except under the NVMe tier's guard.

**P6, the census (REPORTING).** Per step, the flagged synchronising calls of `off` minus `on` are **191** (layer-major)
and **188** (stock). The plan counters are 384 / 192 + 192.

**P7, held-out (REPORTING).** `on` against `off` per loop, |Δ| ≤ 0.01.

| verdict | licenses | does not license |
|---|---|---|
| reading VOID | nothing about speed or memory; P1 and P5 as scored; a spare id may be used | any S |
| P1 HELD | the change leaves this step's losses and adapter gradients unchanged byte for byte under the deterministic mode, on this card and stack | identity without the deterministic mode, other models or cards |
| P1 UNTESTED | nothing about identity | |
| P1 FALSIFIED | a finding: the reuse changes bytes; the flag stays opt-in and the cause is investigated | |
| P2 LICENSED | S_L for this configuration on the RTX 5090 class (a claim row only as the consequences below allow) | a default change, other loops, cards, models or recipes |
| P2 NO_GAIN | the note that removing this read does not move P140's step by the bar | that it moves it by nothing |
| P2 UNTESTED / VOID | nothing about speed; a spare id may be used | |
| P3 (any) | a reported S_A, no licence | a stock-loop claim |
| P4 HELD | the plan memory stated as measured, under the 16 MiB bound | |
| P4 FALSIFIED | a finding against the plan-bytes model; the measured difference is stated | |
| P4 UNTESTED | nothing about memory (no on/off pair finished) | |
| P5 HELD | no recompute on this configuration routed differently from its forward in these arms | that none ever does |
| P5 FALSIFIED | a finding: this recompute routes differently; reuse is unusable here as built | |

## Consequence, registered now

- **P2 LICENSED with P1 HELD and P5 HELD:** a claim row and one STATUS clause beside P140's. With P4 FALSIFIED the row
  states the measured memory difference. The flag stays opt-in; making it a default is a separate pull request that
  cites this.
- **P2 LICENSED with P1 UNTESTED:** S_L is reported in `bench/rpr/RESULTS-rpr.md`, with no claim row, until identity is
  shown (a spare's probe, or a follow-up).
- **P2 NO_GAIN:** a note in `RESULTS-rpr.md`. The flag stays, opt-in, for configurations not measured here.
- **P1 FALSIFIED or P5 FALSIFIED** (whatever P2 reads): no claim row; the flag is documented as unsafe on this
  configuration until the cause is fixed.
- **VOID, or P2 UNTESTED:** a spare id. The earlier reading's numbers are reported beside the spare's, never in place.

## Runs, cost and the guards

- **Run ids:**
  - `rpr-5090-1` is the reading.
  - `rpr-5090-2` and `rpr-5090-3` are spares, used only after a VOID reading or an UNTESTED P2. The flicker rule
    (P137's): an id refused before the create, or NOT_RUN at the launcher's pre-flight, is consumed and is not an
    attempt; the next id is used.
  - `rpr-dry-<n>` are USD 0 dry runs on the RTX A2000 (tiny fixture, the box's own stack, never a reading).
- **Box:** one RTX 5090 on a verified/secure host at most **1.00 USD/h** for the GPU and 220 GB. Vast machine 56838
  (a slow RTX 5090) is excluded.
- **Wallclock:** cap 2.5 h. Expected about 50 minutes: the fetch, P140's 65 s load, the speed arms (about 6 minutes for
  the layer-major loop's four and 14 for the stock loop's), and the probe of about 3 minutes.
- **Worst case: 3.78 USD**, which is 2.5 h × 1.00 USD/h plus 64 GB × 0.02 USD/GB (the 61.1 GB checkpoint and the
  install).
- **Before any box:** a dry run of this kit on the A2000 (`rpr-dry-<n>`), correctness only. Its census and identity
  results are recorded on the issue and set no bar.
