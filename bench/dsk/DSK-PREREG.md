# DSK — does skipping the down projection's forward in the checkpoint recompute speed up P140's layer-major step?

**Question.** Under gradient checkpointing each MoE layer's fused training forward runs twice per micro-batch, and the
recompute's output is never read. With `E4B_DOWN_SKIP=1` the recompute skips the down projection's frozen grouped GEMM,
the `out + delta` add and the combine's forward. The backward rebuilds the one thing it read from them, the routing-weight
gradient. On P140's configuration (Qwen3-30B-A3B, expert offload, `enable_fast_train(dgrad=True)`, `layer_major_step`,
one RTX 5090), is the step faster? And are the bytes that should not move unmoved?

**What is claimed if it holds.** Three things:
- a step-time ratio for this configuration on the RTX 5090 class;
- under e4b's deterministic mode, byte identity of every loss of the step's forward and of the last decoder layer's
  expert-adapter gradients;
- each mode reproduces itself.

**Not claimed:**
- byte identity of the other gradients. The rebuilt routing-weight gradient is mathematically equal, not bit-equal, and it
  flows through each router into everything upstream (below);
- any other model, recipe, card or checkpoint kind;
- any default change;
- anything about Hugging Face's non-reentrant checkpoint, where the flag does nothing.

Work item: experts4bit-qlora#2241, the design study this lane builds. The change is `engines/down_skip.py` and its call
sites, on its own pull request against `main` (the feature branch `feat/dsk-down-skip`). It is merged into
`registration/dsk` after this commit, before the kit.

## The change under test

`E4B_DOWN_SKIP=1`, opt-in, default off.
- **Today**, on `main` at `191409a4ce73b1afd9c090a9634908a6b98b5ae5`:
  - `fused_experts_train_forward` (`experts4bit_qlora/engines/fast.py`, 737) runs the down projection through
    grouped-nf4-gemm's `fused_grouped_lora` (832-841) and combines the rows with `_ScatterCombine` (845-847, class at 463).
  - The combine's backward computes the routing-weight gradient from the down output, `gw = (g · D)` (498). It is that
    output's only reader in the backward.
  - In grouped-nf4-gemm at the pinned commit (`kernel/nf4_qlora.py`), `fused_grouped_lora` (1035) is two pieces:
    `FusedGroupedNf4` (224; its route is chosen at 248, its backward is at 297) and the adapter delta, added at 1050 as
    `out + delta.to(out.dtype)`.
- **The change** (line numbers on the feature branch at `3792f98d6b5db85a46ac466ff931915b56f6eac4`):
  - `ckpt_offload.reentrant_checkpoint` and `offloaded_checkpoint` (98, 83) wrap the layer function in a scope when the
    flag is on. The scope's first call records each MoE call.
  - In its second call (the recompute), the fused forward computes the down adapter's delta as before. It then returns a
    NaN placeholder of the combine's shape from one autograd node.
  - That node's backward gives the down gradient, the delta's gradient and the frozen projection's input gradient the full
    path's bytes. The frozen projection's input gradient comes from grouped-nf4-gemm's own `FusedGroupedNf4.backward`,
    given the context its forward would have set.
  - It rebuilds `gw_i = g_t · delta_i + (dgrad_i · h_i) / w_i` in fp32.
  - With the flag off the checkpoint receives the function itself.
- **Its checks:**
  - **Composition.** The installed grouped-nf4-gemm's composition is checked on its source; a mismatch runs the full path.
  - **Zero weights.** Each skipped recompute ORs "a routing weight is exactly zero" into a device flag, read once when the
    backward ends. A set flag raises `DownSkipZeroWeightError` and turns the skip off for the process.
  - **The probe.** Each module's first recompute runs under hooks that look for a reader of the MoE output: a saved tensor
    holding the placeholder's NaN, a non-floating tensor saved after the block, or NaN in the layer input's gradient that
    did not come from above. A reader raises `DownSkipProbeError` when that backward ends, and those modules recompute in
    full from then on.

## What a P140 step performs, and what the skip removes (read before any bar)

- **The recomputes.** All 48 MoE layers are patched and checkpointed by e4b's reentrant checkpoint (P140 RESULTS: 48/48).
  So each step runs 48 × 4 = **192 MoE recomputes**, under either loop. With the flag on, each one skips:
  - the down projection's frozen grouped GEMM;
  - the add;
  - the combine's forward: a `[rows, 2048]` fp32 zero fill, the scatter, the sum and the cast.
- **What it adds:**
  - a `[tokens, 2048]` NaN fill;
  - the zero-weight flag's three small launches;
  - in the backward, the rebuilt gradient's fp32 dot over `[rows, 768]`;
  - one host read per backward: 1 per step under `layer_major_step` (one backward, `layer_major.py` 409), 4 under the
    stock loop.
- **The probes** run once per process, in the warm-up (48 modules under the flag-on stock warm-up). No arm probes.

## Seen data, disclosed (sets no bar)

Two USD 0 runs on the RTX A2000 came before this registration was committed. Both used the card's own stack: torch
2.8.0+cu128, grouped-nf4-gemm 0.51.0 at the pin, transformers 5.18.0. They ran the feature branch at
`3792f98d6b5db85a46ac466ff931915b56f6eac4` and this kit.
- **The premise**: the four files read 121 passed, none skipped. `test_down_skip.py`'s real-kernel cases passed on the
  `auto`, `fused`, `dense` and `decoded` routes.
- **`dsk-dry-1`**: the box script and the reducer on a 2-layer cut of Qwen3-30B-A3B. The real widths, the real tokenizer
  and random weights, named as the dry fixture. The reducer read:
  - the reading VALID;
  - P1 HELD under both loops: the identity set byte-equal, and the other four expert tensors at 0.60-0.63 % normwise;
  - P4 HELD at 0.0 MiB in every pair;
  - P5 HELD;
  - P6 -4 for the stock loop and 0 (not -1) for layer-major, as RPR's census read one above its arithmetic;
  - S_L of 1.0596. That is a 2-layer model on a card that is not a 5090, and it is not carried here.

## The estimate, and the bars it sets

The bars are #2241's arithmetic, and only its numbers are borrowed:
- The recompute's half of `_gemm_nf4_grouped` is about **406 ms per step**. That figure comes from a same-card profile
  of an older stack, so it is UNKNOWN for today's stack.
- The down projection's share is **0.285 to 0.390** (one third by FLOPs). That makes about **134 ms**, plus about
  **25 ms** of combine and delta: about **159 ms** removed from P140's L1a median of 2.597 s.
- #2241 puts the step ratio (on / off) at **0.94**, with a band of **0.92 to 0.975**. Where in that band it lands depends
  on how much of the saving reaches the wall past the host copies.
- Its licence was a ratio ≤ 0.98.

**Two adjustments, both against the change:**
- this build keeps the delta's second matmul and its gather, which #2241 counted among the 25 ms;
- it adds the operations above, priced at 5 µs of host time per launch, about 6 ms per step.

Together they move the expectation down, not the registered numbers. Counted against the change they cost about 10 ms per
step (about ten added launches per recompute; #2241 did not split its 25 ms between the delta and the combine). That
moves S_L by about 0.004: the low end of the band to about 1.022 and the point to about 1.060. So a NO_GAIN just under
the 1.0204 bar is inside #2241's expectation once these are counted; the bar and the band stay #2241's.

On S = off / on, the speed ratio every verdict reads:

| | S low (ratio 0.975) | S point (ratio 0.94) | S high (ratio 0.92) |
|---|---|---|---|
| layer-major (P140 L1a 2.597 s) | **1.0256** | **1.0638** | **1.0870** |
| stock (P140 A0a 6.017 s; the same 65 / 156 / 208 ms) | 1.0109 | 1.0266 | 1.0358 |

The stock row moves the same milliseconds against A0a's median. Those medians are P140's stack (e4b 0.55.0,
grouped-nf4-gemm 0.46.0, no `CUBLAS_WORKSPACE_CONFIG`); they set the scale only. This lane's own `off` arms are the
reference every verdict reads. Today's stack steps at another speed: lane RPR's `off` layer-major medians on three RTX
5090 hosts on 2026-12-17 ran from 1.69 to 3.08 s (`bench/rpr/RESULTS-rpr.md` on `rpr/results`, not yet merged), so the
same milliseconds would read a larger S on a fast host and a smaller one on a slow host.

**The bars:**
- **Licence bar (P2):** S_L ≥ **1.0204** (#2241's ratio 0.98, inverted and truncated to four places). The band's ends
  are rounded to four places.
- **Self-pair band:** **[0.99, 1.01]** per loop.
  - The `off` self-pair spans three arm slots (1 and 4), and each S ratio spans one. A linear drift that keeps the
    self-pair inside ±1 % moves each S ratio by about 0.33 %, a sixth of the bar's margin over 1.
  - Outside the band the loop's speed prediction is **UNTESTED**, not a wider bar.
- **Stock loop:** REPORTING only, against [1.0109, 1.0358].

## The pins

- **e4b:** the launch commit. It is the lane head on `registration/dsk`, which holds this registration, the change and
  the kit.
  - The driver derives the commit from the launch tree and refuses a dirty tree.
  - The box installs it and checks three things: the installed commit is that commit; `fast.py` consults
    `engines/down_skip.py`; and `down_skip.gnf4_contract()` accepts the installed grouped-nf4-gemm.
  - Under AGENTS.md §10, the box can be cited only when the change is on `main` and the lane head's package tree is one
    that `main` held. **The launch commit is therefore the maintainer's merge of `main` into `registration/dsk`, made
    after the feature pull request merges and before the launch.**
- **grouped-nf4-gemm:** 0.51.0 at **`30adb1bfa76f95f9ce4a4c29734b8f36de907eca`**, e4b CI's pin
  (`.github/workflows/ci.yml`, 103).
- **Stack:** P140's — torch 2.8.0+cu128 (the image's), transformers 5.18.0, bitsandbytes 0.50.2,
  `huggingface_hub>=0.23,<2`.
- **Model:** Qwen/Qwen3-30B-A3B @ `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`.
- **Data:** P140's slice, alpaca `train[:400]`, staged from the controller as `data.json` with
  `DATA_SHA=68e3d31c194ebd8fee4330808a46642f443aecf4e16b78e5eb39fd21b16079c5`.

## The run (`bench/dsk/`, RPR's kit by named substitutions)

The kit is `bench/rpr/` from `registration/rpr` (itself P140's kit by named substitutions). The substitutions:
- the flag;
- the counters;
- the checks' errors in place of RPR's mismatch;
- the warm-up's probe counts;
- a fingerprint per trainable tensor in the probe;
- the identity rule.

**One process, one load.** In order:
1. **Load.** P140's `_load`: Qwen3-30B-A3B's NF4 experts offloaded to pinned host RAM, gradient checkpointing,
   `enable_fast_train(dgrad=True)`. Then the post-load adapter snapshot on the host.
2. **Untimed warm-up.** A stock forward and backward and a layer-major step (its drift guard runs here) with the flag
   off, then the same two with it on. The adapters are restored after each.
   - The flag-on stock step probes all 48 modules: one micro-batch, so one backward.
   - The record keeps the stagings, the probe count and any check error.
3. **Census.** One step per loop and mode, under `torch.cuda.set_sync_debug_mode("warn")`. It records the synchronising
   calls flagged and the counters.
4. **Speed arms.** Eight arms, in this order:

   | order | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
   |---|---|---|---|---|---|---|---|---|
   | arm | `L_off_a` | `L_on_a` | `L_on_b` | `L_off_b` | `A_off_a` | `A_on_a` | `A_on_b` | `A_off_b` |

   - `L` is `layer_major_step`; `A` is the stock loop.
   - `on` / `off` is `E4B_DOWN_SKIP=1` / `0`. It is set before the arm, with the counters zeroed and the module probes
     kept.
   - Every arm starts from the snapshot with a new AdamW 8-bit, the same seed and steps, everything evicted, the
     allocator emptied and the peak reset.
   - P140's recipe: seq 2048, micro-batch 2 × accum 4, r 16 / α 16, AdamW 8-bit, lr 2e-4, seed 3407; 2 warm and 32
     timed steps.
   - Per step it records the wall (CUDA-synced), every micro-batch's loss (with its float hex), the stagings, the peak
     allocated memory and the counters' change.
   - At steps 0 and 1 it records a fingerprint of every adapter gradient.
   - After the last step: the adapters' fingerprint, then P140's held-out loss.
5. **Identity probe (P1), under e4b's deterministic mode** (`enable_training_determinism()` and
   `E4B_TRAIN_DETERMINISTIC=1`). Eight short arms, untimed, from the **probe snapshot**: the post-load adapters with
   every `lora_B` drawn N(0, 0.02) under seed 2241, hashed. At the post-load B = 0 every A gradient and the delta's
   input gradient are zero, so half the identity set, and the order in which the projection input's two gradient
   contributions add, would match trivially.
   - layer-major `PL_off_1 PL_on_1 PL_off_2 PL_on_2`, 3 steps each;
   - stock `PA_off_1 PA_on_1 PA_off_2 PA_on_2`, 2 steps each, each backward inside `deterministic_backward()`.

   Per step, it records every micro-batch's loss hex, the gradient fingerprint, a fingerprint per trainable tensor, and
   whether each identity-set gradient is non-zero.
   These are taken after the backward and before the optimizer step. At step 0:
   - `off_1` keeps its gradients on the host;
   - each `on` arm records every tensor's normwise relative difference from them, as REPORTING.

   After the last step: the adapters' fingerprint.

**The fingerprints.**
- The whole one is RPR's: sha256 over every trainable parameter in `named_parameters()` order, covering its name, dtype,
  shape and the bytes of its `.grad` (or of the tensor, for the adapters).
- The per-tensor one hashes dtype, shape and bytes, per name.
- **The identity set** is the four expert adapters of the last decoder layer, `model.layers.47.mlp.experts.{gate_up,down}_lora_{A,B}`.
  The backward reaches them first, so their incoming gradient is the same in both modes. Every gradient they get comes
  from bytes the skip keeps.

**The environment.** `CUBLAS_WORKSPACE_CONFIG=:4096:8` is in the process's starting environment, because the probe's
deterministic mode needs it there. Every other lever is unset, `E4B_ROUTE_PLAN_REUSE` included: P140's configuration has
it off. Its composition with the skip is tested on the CPU only.

**Card.** The RTX 5090 class, compute capability 12.0. Any other card is refused (rc 15).

**Premise.** Before the fetch, at the launch commit, these must pass on the box with exactly the registered count
(**121**) and none skipped: `tests/test_down_skip.py`, `tests/test_layer_major.py`, `tests/test_offload_hold.py`
and `tests/test_offload.py`. `test_down_skip.py`'s CUDA cases run grouped-nf4-gemm's real kernels on the card, on the
`auto`, `fused`, `dense` and `decoded` routes. On each route, at one MoE module:
- the input's and all four adapters' gradients must be the same bytes on and off;
- the routing weights' gradient must sit within 2⁻⁶ × Σ_j |g_j| |D_j| of a float64 oracle, per row, **on both paths**.
  The full path must pass the same bar.

## The rule (`dsk_reduce.py`)

**VOID**, the whole reading, if any of these holds:
- an arm record is missing, or an arm hit OOM or raised anything other than a check error;
- off-pin or mixed stacks;
- the patched, offloaded or reentrant-checkpointed layer count is not 48;
- step 0's per-micro-batch losses are not bit-identical across the eight speed arms;
- step 0 is not cold, or the stagings per steady step are not exactly 380 (stock) and 95 (layer-major), in every arm;
- an arm did not start from the snapshot, or its start memory is more than 16 MiB off the baseline;
- the warm-up record is missing or differs across arms, or does not read all of these:
  - stock 2n with the flag off and on;
  - layer-major above 2n off (the drift guard) and exactly 2n on;
  - the flag-on stock step probing **48** modules, with no failure and no check error, and neither the flag-off steps nor
    the flag-on layer-major step probing any;
- an arm has other than 32 timed steps;
- **the binding fails.**
  - Every step of an `on` arm must read: `forwards` = `skipped` = 192; `full` = `probes` = `probe_failures` =
    `zero_weights` = 0; and `checks` once per backward (1 layer-major, 4 stock).
  - Every step of an `off` arm must read every counter 0.

A `DownSkipProbeError` or `DownSkipZeroWeightError` in a speed arm does not VOID the reading. P5 is FALSIFIED and that
loop's speed verdict is VOID. One in the warm-up makes P5 FALSIFIED, and the reading is VOID.

Under a VOID reading the reducer still scores P1 and P5.

## Predictions (written before any data)

**P1, identity (STRICT).** Scored per loop on the probe. The first rule that applies:
1. **UNTESTED** when:
   - the probe did not run or an arm of it did not finish (a refusal, OOM, a check error or any other error);
   - an arm ran another number of steps, lacks per-tensor fingerprints, or did not start from the snapshot;
   - an arm failed the binding;
   - the identity set is not four tensors of layer 47;
   - or an arm did not start from the probe snapshot, or an identity-set gradient is missing or all zero at step 0.
2. **UNTESTED** when `off_1` and `off_2` differ in any step's loss hex, gradient fingerprint or per-tensor fingerprint,
   or in the final adapters. The control does not reproduce itself.
3. **FALSIFIED** when `on_1` and `on_2` differ the same way: the skip does not reproduce itself.
4. **HELD** when `on_1`'s step-0 loss hex equal `off_1`'s, and so do its step-0 per-tensor fingerprints of the identity
   set.
5. **FALSIFIED** otherwise.

**What is byte-equal, and what is not.**
- **Byte-equal: the forward.** The first forward is untouched and the recompute's output is not read, so every step-0
  loss is the same bytes.
- **Byte-equal: the identity set.** The last layer's adapters get every gradient from bytes the skip keeps: the down
  gradient, the delta's gradient and the frozen dgrad on the same operands. The two contributions to the projection's
  input (non-zero from the probe snapshot) add in either order to the same bytes. The skip adds no node to the outer
  (checkpoint) graph: only the recompute's inner graph changes, so the order in which micro-batches' contributions
  accumulate into a parameter is the same in both modes.
- **Not byte-equal: the routing-weight gradient.** It is rebuilt, and through each router it reaches the layer's input,
  then the attention below it and every earlier layer.
- **So:** the other step-0 gradients are REPORTING (how many are byte-equal; the normwise relative difference of the
  rest). So are the later steps' losses: from step 1 on, the weights differ.
- **The CPU emulation** (`tests/test_down_skip.py`) measured that difference at 0.2-0.6 % normwise on its tiny model
  (its tests assert at most 2 %). Against a reference that keeps the frozen output in fp32, the skip's summed error was
  about 0.97 of the full path's own (`test_the_skip_is_as_accurate_as_the_full_path` asserts at most 1.25). It sets no bar here.
- **Outside the deterministic mode** the speed arms' gradients are not reproducible run to run, so their fingerprints
  are REPORTING. The deterministic mode gathers tokens through `order`, so the probe does not exercise the `token_rows`
  gather that the speed arms use.

**P2, layer-major speed (the licence).** With the reading VALID and the layer-major self-pairs inside [0.99, 1.01]:
- **LICENSED** iff S_L = min(`L_off_a`/`L_on_a`, `L_off_b`/`L_on_b`) ≥ **1.0204**;
- **NO_GAIN** otherwise;
- **UNTESTED** when a self-pair is outside the band;
- **VOID** when an arm of the loop raised a check error.

Medians are of the 32 timed steps. REPORTING: S_L inside **[1.0256, 1.0870]**, point 1.0638.

**P3, stock speed (REPORTING).** S_A = min(`A_off_a`/`A_on_a`, `A_off_b`/`A_on_b`), against **[1.0109, 1.0358]**,
point 1.0266. Its self-pairs are reported against the same band. It is VOID, as P2 is, after a check error in its arms.

**P4, peak memory (STRICT).** For each of the four on/off pairs, the timed-step peak of `on` minus that of `off` is
**≤ 16 MiB**.
- From the recompute to the layer's backward, the skip holds the bf16 delta in place of the bf16 down output (the same
  bytes). It also saves the down projection's input, `[rows, 768]` bf16 (9.4 MiB at this slice's largest micro-batch,
  800 padded tokens × 8). That is the same tensor object grouped-nf4-gemm's delta nodes already save on both paths, so it
  adds nothing. Only one layer's recompute is alive at a time under either loop.
- It never makes:
  - the frozen GEMM's `[rows, 2048]` bf16 output;
  - the add;
  - the combine's `[rows, 2048]` fp32 buffer.
- The rebuilt gradient's fp32 temporaries (`[rows, 768]`) are smaller than the combine backward's `[rows, 2048]` ones,
  which both paths make.

Expected: about zero or below (#2241: no memory cost). The difference itself is REPORTING.

**P5, the checks stay silent (STRICT).** No `DownSkipProbeError` and no `DownSkipZeroWeightError` in any arm, the
warm-up, the census or the probe: **FALSIFIED** if one fires, **UNTESTED** if a record is missing (a process that died
leaves nothing to read), **HELD** otherwise.
- **Why the probe should pass.** Qwen3-MoE's decoder layer ends `residual + mlp(...)`, and an add's backward reads no
  value, so nothing after the MoE block saves a tensor.
- **Why no weight should be zero.** The router's weights are a softmax renormalized over its top-8. One that is exactly
  zero would take an underflow nothing measured here has shown.

**P6, the census (REPORTING).** The flagged synchronising calls, `off` minus `on`, are **-1** (layer-major) and **-4**
(stock): the end-of-backward read, once per backward. The skipped GEMM makes no host read. Seen data: lane RPR's census,
which reads the same kind of end-of-backward flag, came out one above its arithmetic in the layer-major loop on all three
of its boxes (192 against 191) and as registered in the stock loop, so a layer-major 0 here would repeat that, not be new.

**P7, held-out (REPORTING).** `on` against `off` per loop, |Δ| ≤ 0.01. The trajectories differ at bf16 level from step
1 on.

| verdict | licenses | does not license |
|---|---|---|
| reading VOID | nothing about speed or memory; P1 and P5 as scored; a spare id may be used | any S |
| P1 HELD | the step's losses and the last layer's expert-adapter gradients (from the probe snapshot's non-zero B) are unchanged byte for byte, and each mode reproduces itself, under the deterministic mode, on this card and stack | identity of any other gradient; identity without the deterministic mode; other models or cards |
| P1 UNTESTED | nothing about identity | |
| P1 FALSIFIED | a finding: the skip moves bytes it should keep, or is not deterministic; the flag stays opt-in and the cause is investigated | |
| P2 LICENSED | S_L for this configuration on the RTX 5090 class (a claim row only as the consequences below allow) | a default change, other loops, cards, models or recipes |
| P2 NO_GAIN | the note that the skip does not move P140's step by the bar | that it moves it by nothing |
| P2 UNTESTED / VOID | nothing about speed; a spare id may be used | |
| P3 (any) | a reported S_A, no licence | a stock-loop claim |
| P4 HELD | the memory difference stated as measured, under the 16 MiB bound | |
| P4 FALSIFIED | a finding against the memory model; the measured difference is stated | |
| P4 UNTESTED | nothing about memory (no on/off pair finished) | |
| P5 HELD | no probe or zero-weight check fired on this configuration in these arms | that none ever does |
| P5 UNTESTED | nothing about the checks (records missing) | |
| P5 FALSIFIED | a finding: the skip refuses itself here; it is unusable as built on this configuration | |

## Consequence, registered now

- **P2 LICENSED, P1 HELD and P5 HELD:** a claim row and one STATUS clause beside P140's. If P4 is FALSIFIED, the row
  states the measured memory difference. The flag stays opt-in; making it a default is a separate pull request that cites
  this one.
- **P2 LICENSED with P1 UNTESTED:** S_L is reported in `bench/dsk/RESULTS-dsk.md`, with no claim row, until identity is
  shown (by a spare's probe, or a follow-up).
- **P2 NO_GAIN:** a note in `RESULTS-dsk.md`. The flag stays, opt-in.
- **P1 FALSIFIED or P5 FALSIFIED** (whatever P2 reads): no claim row. The flag is documented as unsafe on this
  configuration until the cause is fixed.
- **VOID, or P2 UNTESTED:** a spare id. The earlier reading's numbers are reported beside the spare's, never in place of
  them.

## Runs, cost and the guards

- **Run ids:**
  - `dsk-5090-1` is the reading.
  - `dsk-5090-2` and `dsk-5090-3` are spares, used only after a VOID reading or an UNTESTED P2.
  - The flicker rule (P137's) applies: an id refused before the create, or NOT_RUN at the launcher's pre-flight, is
    consumed and is not an attempt; the next id is used.
  - `dsk-dry-<n>` are USD 0 dry runs on the RTX A2000 (the tiny fixture, the box's own stack, never a reading).
- **Box:** one RTX 5090 on a verified/secure host, at most **1.00 USD/h** for the GPU and 220 GB.
- **Excluded hosts:**
  - **Vast machine 56838:** a slow RTX 5090, excluded for RPR.
  - **Vast machine 34917:** excluded for the reason RPR's Amendment 1 gave (`bench/rpr/RPR-PREREG-AMENDMENT-1.md` on
    `registration/rpr`). On 2026-12-17 its two runs went outside their self-pair bands:
    - `rpr-5090-2`: 0.9517 and 0.9419 against [0.997, 1.003];
    - `xmb-5090-1`: 1.0456 and 0.9065 against [0.97, 1.03].

    Three other RTX 5090 boxes ran that day: `rpr-5090-1` and `xmb-5090-2` held every self-pair, and `rpr-5090-3` did
    not (1.0030 and 1.0089 against [0.997, 1.003]; inside this lane's [0.99, 1.01]). This attributes nothing to the
    host's hardware. It says only that the host has not held a band.
- **Wallclock:** cap 2.5 h. Expected about 55 minutes: the fetch, P140's 65 s load, the speed arms (about 6 minutes for
  the layer-major four and 14 for the stock four), and the probe of about 5 minutes. The probe now has per-tensor
  fingerprints and a host copy of the control's step-0 gradients.
- **Worst case: 3.78 USD.** That is 2.5 h × 1.00 USD/h plus 64 GB × 0.02 USD/GB (the 61.1 GB checkpoint and the
  install).
- **Before any box:** a dry run of this kit on the A2000 (`dsk-dry-<n>`), correctness only. Its results are recorded on
  the issue and set no bar.
