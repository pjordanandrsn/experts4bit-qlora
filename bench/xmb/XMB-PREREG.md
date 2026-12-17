# XMB: does one MoE dispatch per group of micro-batches make layer-major training faster? (registered before any run)

Registered 2026-12-16 against experts4bit-qlora `310311505b89837edfeaaa9d03d14961a342fac1` (`main`) and the change in
#2246 at `64aa92f94c12dfbe5f1a4c70603fae84d3c4ef8a` (branch `feat/xmb-cross-microbatch-moe`), with grouped-nf4-gemm pinned at
`30adb1bfa76f95f9ce4a4c29734b8f36de907eca` (0.51.0, the kernel commit e4b's CI installs).

- **Lane: XMB** (cross-micro-batch expert execution), named at registration. It has no P-number.
- **Issue: #2245.** It is the work item, and it authorizes no run. A run needs an owner line on the issue that names the box
  class and a spend ceiling.
- **The change: #2246.** `layer_major_step(..., moe_group=g)`, opt-in, default 1. It is merged into `registration/xmb` after
  this commit, so the launch commit holds this registration, the change and the kit, in that order.
- This text is frozen at the commit that adds it, which is pushed alone, before any measurement exists. A change after that is
  a dated amendment in a sibling file, written before the run it affects.
- No default moves on this lane.

## The question

On P140's configuration (Qwen3-30B-A3B, experts offloaded, `enable_fast_train(dgrad=True)`, P140's recipe and data on one RTX
5090), is `layer_major_step` faster with `moe_group=4`, and with `moe_group=2`, than with `moe_group=1`, inside the card's
memory, without a gross change to its losses and gradients, and does it reach the same held-out loss?

What is not asked: any other model, card, recipe or `g`; a default; the stock accumulation loop (P140 measured it).

## What exists today (read from source)

- `layer_major_step` at `06c3b670` (`engines/layer_major.py`; `experts4bit_qlora/` is identical at `31031150`) holds each
  layer's experts resident across the step's micro-batches (`hold_forward_residency`, 166) and calls each decoder layer once per
  micro-batch (`for s in states: s[0] = s[1](layer, i, s[0])`, 168-169). Each layer's MoE block is dispatched once per
  micro-batch: 4 x 48 = 192 forward dispatches a step at accumulation 4, and as many again in the checkpoint recompute.
- The change at `64aa92f9` (line numbers in `engines/layer_major.py` there):
  - `moe_group=1` takes the old loop unchanged (`_forward(..., g, g > 1)`, 363; `_layers`, 308-320, with `split` False).
  - At `g > 1`, a layer with an expert block runs each group of `g` micro-batches as one unit (`_xmb_unit`, 261-293): the
    layer's own forward per micro-batch with the block swapped for `_DeferredBlock` (246-258), which records its input and
    returns `torch.full_like(x, -0.0)` (258), so the layer's `residual + block(...)` returns the residual bit for bit; then
    the real block once over the concatenated inputs (287) and `mid + out[...]` per micro-batch (291).
  - The unit runs under the layer's own checkpoint function (302), with the layer's own checkpointing off inside it (268).
  - The first `g > 1` step of a model runs the split with one micro-batch per call and requires it `torch.equal` to the
    stock forward (380; `LayerMajorDriftError` otherwise). It writes the grouped losses against the stock forward's into
    `XMB_STATS["guard"]` (declared 94, written 396-399) and warns past a relative `XMB_WARN_REL = 1e-2` (99, 401), refusing
    nothing on them.
  - The backward is one `sum(w * loss).backward()` (409), as before.
- The change's CPU tests (`tests/test_layer_major_xmb.py`, 44 tests) bind the shipped code: `g = 1` never enters the split;
  with a row-independent stand-in block `g = 2` and `g = 3` are `torch.equal` to the stock forward under three checkpoint kinds;
  under NF4 expert offload a `g > 1` step stages 2n layers cold and 2n - 1 steady, as `g = 1` does. They run e4b's reference
  `ExpertsLoRA` forward, never the fused `fused_experts_train_forward` the box runs: on the box, the gross checks below stand in
  for that.

## The fixture, counted before any run

P140's data slice (alpaca `train[:400]`, sha256 `68e3d31c194ebd8fee4330808a46642f443aecf4e16b78e5eb39fd21b16079c5`) through
P140's own `encode`, `micro_batches` and `pad` (`bench/p140/p140_box.py`), tokenized with Qwen3-30B-A3B's tokenizer at
`ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`, 34 steps of 4 micro-batches of 2 rows. Computed on the controller from the
registered slice (the kit's `bench/xmb/xmb_census.py` repeats it); not a measurement. Routed rows are positions x top-8.

| `g` | dispatches a step | positions a dispatch: min / median / max | mean routed rows an expert: median / max | dispatches at >= 16,384 routed rows |
|---|---|---|---|---|
| 1 | 4 | 58 / 183 / 800 | 11.4 / 50.0 | 0 of 136 |
| 2 | 2 | 158 / 351 / 1,254 | 21.9 / 78.4 | 0 of 68 |
| 4 | 1 | 326 / 737 / 1,668 | 46.1 / 104.3 | 0 of 34 |

A step carries a median of 564.5 real tokens (272 to 1,213) over the 32 timed steps. Step 0's four micro-batches carry 114,
184, 332 and 486 positions. The issue's first sketch assumed full 2,048-token rows; this fixture is about twenty times smaller.
TC1 found e4b's step host-launch-bound at such a recipe (`bench/tc1/TC1-PREREG.md` 1552-1553: about 1,000-1,400 real tokens per
optimizer step, "There the step is host-launch-bound").

## Does a row's result depend on the row count? (the M-invariance finding)

`layer_major_step` promises losses byte-equal to the stock forward (`LayerMajorDriftError`). Whether `g > 1` can keep that
depends on whether each op the MoE block runs computes each row independently of how many rows the call holds. Read at the
pins.

**Forward.**
1. **The router: likely row-count dependent.** transformers 5.18.0 `Qwen3MoeTopKRouter.forward` computes `router_logits =
   F.linear(hidden_states, self.weight)` (`modeling_qwen3_moe.py` 260), a bf16 cuBLAS GEMM with M = the dispatch's tokens (58
   to 800 at `g = 1`, 326 to 1,668 at `g = 4`), K = 2,048, N = 128. cuBLAS picks its kernel by shape, split-K included where M
   x N is small; this repository pins a cuBLASLt algorithm because the default one splits the reduction at small row counts
   (`engines/dense_lt_pin.py` 25). Nothing measured here shows the bits change between 183 and 737 rows; it is not excluded
   either. A changed last bit in any selected logit changes that token's routing weight (softmax and renormalization,
   261-264), and one near the 8th/9th boundary changes its experts (`torch.topk`, 262), the flips lanes RFM and FRL studied.
2. **The adapter delta: row-count dependent in its shapes, exactly zero at step 0.** At every dispatch of this fixture
   grouped-nf4-gemm takes the single padded block: the bucket gate is 16,384 routed rows (`kernel/nf4_qlora.py` 96, applied
   at 524) and no dispatch reaches it (table above); the loop route needs a padded block over 2 GiB (32, 515), and the
   largest possible here, 128 x 1,668 x 3,584 x 2 B, is 1.53 GB. Its two `torch.bmm`s run at `[G, widest, K]` (626), and
   `widest` grows with `g`, so cuBLAS may pick another kernel (the package says as much of its bucketed variant, whose
   batched products also run at other shapes: 730-731, "Equal to rounding, not promised bit for bit"). In the forward at
   step 0 the delta is exactly zero, since every `lora_B` starts at zero: it cannot move step 0's losses.
3. **The frozen base GEMM: row-count dependent in its tile height only.** On sm_120 with more than 16 present groups the
   training route is the fused Triton kernel (`kernel/nf4_route.py` 42, `DENSE_AUTO_MAX_GROUPS = 16`; `torch._grouped_mm` is
   sm_90's). Its `BLOCK_M` comes from the group sizes (`kernel/nf4_grouped.py` 2062-2064, the cost rule 1829), while
   `BLOCK_N` (128), the warps and stages (2076-2078) and `BLOCK_K` (`BLOCKSIZE x prefill_groups`, 2109: 64 x 1 at the
   defaults, 335 and 1873) are fixed, with no split-K on this path (split-K is the decode path's, at one row a group, 1945).
   TC1 amendment 14 found its outputs bit-identical across tile rules on an RTX A2000 (`bench/tc1/TC1-PREREG.md` 516); on
   sm_120 that is unmeasured.
4. **Row-independent:** the stable argsort and the gathers, the epilogue, and everything outside the block, which stays per
   micro-batch (attention, the norms, the head). The combine scatters by assignment and sums over k on a fixed axis
   (the training path's `_ScatterCombine`, `engines/fast.py` 473-479); its chunked form is not entered at these sizes (the gate is a 128 MiB fp32 image,
   16,384 routed rows at hidden 2,048: `COMBINE_CHUNK_MIN_BYTES`, 409, read in `_combine_chunk_rows`, 414-421; the largest
   dispatch here carries 13,344).

**Backward.** The router's input gradient is a cuBLAS product at M rows; the delta's `bmm` backward runs at `[G, widest]`
(`kernel/nf4_qlora.py` 839-856 for the bucketed form, the same products for the single block); the dgrad kernel's config is
fixed (`_DGRAD_DEFAULT`, `kernel/nf4_grouped.py` 2332). And the adapter gradients differ by structure, rounding aside: at `g = 1`
each layer's `lora_B` gradient is four partial products accumulated into `.grad` across four recomputes; at `g = 4` it is one
reduction over the concatenated rows.

**Finding.** `g > 1` cannot keep the byte-equal contract: the router's GEMM and the delta's products run at another row count,
and the adapter gradients are summed in another association, so neither the losses after step 0 nor any gradient is promised
the same bytes. What it keeps exactly is the split: with one micro-batch per group it adds no arithmetic, so the change checks
that, byte for byte, on each model's first `g > 1` step, and refuses on a miss. The registered contract for `g > 1` is
therefore weaker:

- **Exact:** `g = 1` is the old path (by construction, and pinned by test); the split alone is byte-equal to the stock forward
  (checked on the box by the library's own guard: N0 below).
- **Not promised:** the grouped losses' and gradients' bytes. The lane reads how far they move (N1, N2) and requires only that
  they not move grossly (G1, G2).
- **Required for the licence:** the same held-out loss within a fixed bar (N3).

`LayerMajorDriftError` keeps its meaning: it is raised only where byte equality is decidable.

## The arms and the run

- **Stack:** e4b at the launch commit (it holds the change); grouped-nf4-gemm `30adb1bfa76f95f9ce4a4c29734b8f36de907eca`;
  torch 2.8.0+cu128 (the image's), transformers 5.18.0, bitsandbytes 0.50.2, `huggingface_hub>=0.23,<2` (P137 Amendment 1);
  Qwen/Qwen3-30B-A3B @ `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`; P140's data slice, staged from the controller and checked
  against its sha256 on the box. The tripwire refuses any other version, a tree without `layer_major_step`'s `moe_group` and
  `XMB_SUPPORTED`, a card other than the RTX 5090 class at compute capability 12.0, and any environment variable named
  `E4B_*`, `GNF4_*` or `NF4_QLORA_*`, or `LAYER_MAJOR`, `OFFLOAD_EXPERTS`, `OFFLOAD_PIN`, `TRAIN_ARENA`, `TRITON_INTERPRET`,
  other than `E4B_SHA` and `GNF4_SHA` (the launcher's pins): every lever is at its default. The runner exports P140's
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `HF_HUB_DISABLE_XET=1` and `TOKENIZERS_PARALLELISM=false`.
- **The model:** P140's `_load`: `load_moe_4bit_streaming(..., torch.bfloat16, r=16, alpha=16, offload=True, pin=True,
  quant_type="nf4")` (bf16 adapters), `gradient_checkpointing_enable(use_reentrant=False)`, then `enable_fast_train(dgrad=True)`,
  which must report 48 patched modules and route 48 layers through e4b's reentrant checkpoint (`CKPT_OFFLOAD_STATS`). The box
  sets `E4B_OFFLOAD_STATS=1` itself, as P140's does.
- **Recipe (P140's):** seq 2048, micro-batch 2 x accumulation 4, weights 1/4 each, AdamW 8-bit at lr 2e-4, seed 3407, 34 steps
  (2 warm, 32 timed), held-out loss on P140's 16 held rows after the last step.
- **Arms:** `G1` `moe_group=1`, `G2` `moe_group=2`, `G4` `moe_group=4`, all `layer_major_step`, on the same steps and
  micro-batches.
- **One process, one load, in this order:**
  1. the load; the adapter snapshot on the host (hash recorded); the held-out loss at the snapshot (untrained, REPORTING);
  2. one untimed stock forward and backward on step 0's first micro-batch (P140's);
  3. one untimed step-0 gradient comparison of the current gradients against themselves (it allocates what the arms'
     comparisons allocate, before the baseline);
  4. untimed `layer_major_step`s on step 0's micro-batches at `g` = 1, then 2, then 4, the model removed from the change's
     split-verified set (`_XMB_VERIFIED`) before the `g = 4` call so its guard runs too; `XMB_STATS["guard"]` copied after
     each call. The `g = 4` guard's split check repeats the `g = 2` one (both run one micro-batch per call); its grouped
     reading is the new one. The reset below after each call. A raise here is recorded (its type and the `g` of the call)
     and nothing after it runs;
  5. the post-warm-up memory baseline;
  6. the arms in the order **G1a G2a G4a G4b G2b G1b**. Before each: adapters restored from the snapshot (hash-checked),
     gradients `None`, every offloaded layer evicted, garbage collected, the allocator cache emptied, the peak counter reset,
     the seeds reset; a new optimizer. An OOM ends that arm (its record says so) and the next arm runs. An arm "ran" when
     it finished its 34 steps without an OOM.
- **Per step** (the peak counter reset first): the wall, from before `zero_grad` to after `opt.step`, CUDA-synchronized at both
  ends and excluding the step-0 gradient comparison; the four losses; host-to-device stagings (`E4B_OFFLOAD_STATS`); peak
  allocated memory; the change's `XMB_STATS["dispatches"]` and `["micro_batches"]` as deltas; grouped-nf4-gemm's
  `nf4_qlora.LORA_PATH_STATS` (delta calls by route), `nf4_grouped.PREFILL_BM_STATS` (prefill launches by tile height) and
  `nf4_route.ROUTE_STATS` (calls by training route, the dense route's included) as deltas.
- **Step 0's gradients** (step 0 is a warm step, never timed): in every arm, after step 0's backward and before its optimizer
  step, with the clock stopped. `G1a`'s adapter gradients are copied to the host as the reference; then every arm, `G1a`
  included, is compared with it on the device, one tensor at a time, with fp64 sums: the global cosine over all adapter
  gradients, and each tensor's relative L2 difference `||g - g_ref|| / ||g_ref||`, summarized as max and median. A tensor
  whose reference norm is zero is counted apart, with the compared arm's norm: at step 0 that is every `lora_A` (each `lora_B`
  starts at zero, so `lora_A`'s gradient is exactly zero), so N2 reads the `lora_B` gradients.
- **Per arm:** the 32 timed walls and their median; step 0's losses as floats and hex; the held-out loss; the versions, the
  model revision and the recipe.

## The rule (`bench/xmb/xmb_reduce.py`)

The reducer reads the warm-up record first, then the arms. A raise in the warm-up ends the run before any arm, so after
one only the warm-up's own terms are read.

**On the warm-up record (VOID, STRICT):**
- the record is missing, or the reducer cannot read a record;
- off-pin stacks or model revision, or another recipe;
- `enable_fast_train` patched other than 48 modules; other than 48 offload handles; other than 48 layers on e4b's reentrant
  checkpoint;
- the warm-up's `g = 1` call raised anything (`LayerMajorDriftError` there is the preamble's drift, not the split's); any call
  raised `LayerMajorNotReproducibleError` (the stock forward does not repeat itself on this card); a `g > 1` call raised
  anything other than `LayerMajorDriftError` or an out-of-memory error.

**Then, from the warm-up's raise, if any:**
- **SPLIT_INEXACT** (the whole run): the `g = 2` or `g = 4` call raised `LayerMajorDriftError` (N0 FALSIFIED). No speed is
  read.
- **REFUSED_MEMORY** (the whole run): the `g = 2` or `g = 4` call ran out of memory. A `g > 1` step's first call carries its
  guard, so that setting does not fit a first step on this card; no arm ran, so the other `g` is unread.

**On the arms (VOID, STRICT):**
- a `G1` arm's record is missing, or a `G1` arm hit OOM; a `G2` or `G4` record is missing (an OOM there is not VOID: see M_g);
- stacks, model revisions or recipes that differ across the records;
- the counts above (48 patched, 48 handles, 48 reentrant layers) on any arm;
- an arm did not start from the snapshot, or its arm-start memory is more than 16 MiB off the baseline;
- an arm that ran has other than 32 timed steps, or no step-0 gradient comparison;
- stagings: step 0 other than 96, or any later step other than 95, in any arm that ran;
- engagement: a `G1` step with a dispatch counted; a `G2` step with other than 2 x 48 x 2 = 192 dispatches or a `G4` step with
  other than 2 x 48 x 1 = 96 (the forward and the reentrant checkpoint's one recompute), or a `g > 1` step carrying other than
  2 x 48 x 4 = 384 micro-batches;
- a self-pair median ratio, `median(G1b) / median(G1a)`, `median(G2b) / median(G2a)` or `median(G4b) / median(G4a)` for the
  arms that ran, outside **[0.97, 1.03]** (P140's band and direction).

**HARNESS_ERROR** is the launcher's outcome for a run that ends without the reducer's verdict file; it is not a reducer verdict.

**Otherwise, for each `g` in {4, 2}, with `Ga`, `Gb` its two arms:**
- **Memory (M_g):** REFUSED_MEMORY if `Ga` or `Gb` hit OOM, or if the larger of their timed peaks (the max over each arm's 32
  timed steps of `max_memory_allocated`) exceeds **24 GiB** (25,769,803,776 B).
- **Speed:** `S_g = min(median(G1a) / median(Ga), median(G1b) / median(Gb))`, unrounded: `G1a` against the first `g` arm, `G1b`
  against the second.
- **Gross checks:** **G1_g**, the warm-up guard's grouped losses for that `g` within a relative **1e-2** of the stock forward's
  on every micro-batch (`XMB_STATS["guard"]["max_rel_diff"] <= 1e-2`, the change's `XMB_WARN_REL`); **G2_g**, the global
  cosine of `Ga`'s and of `Gb`'s step-0 adapter gradients against `G1a`'s at least **0.9**.
- **Held-out (N3_g):** with `H` the held-out loss, UNTESTED if `|H(G1a) - H(G1b)| > 0.02`; else HELD if
  `|mean(H(Ga), H(Gb)) - mean(H(G1a), H(G1b))| <= 0.02`, FALSIFIED if not.

| condition, in this order | verdict for that `g` |
|---|---|
| a VOID term on the warm-up record | VOID (the whole run) |
| the warm-up's `g > 1` call raised `LayerMajorDriftError` | SPLIT_INEXACT (the whole run) |
| the warm-up's `g > 1` call ran out of memory | REFUSED_MEMORY (the whole run) |
| a VOID term on the arms | VOID (the whole run) |
| M_g refused | REFUSED_MEMORY |
| G1_g or G2_g fails | NUMERICS_FALSIFIED |
| `S_g < 1.05` | NO_GAIN |
| N3_g FALSIFIED | NUMERICS_FALSIFIED |
| N3_g UNTESTED | LICENSED_SPEED_ONLY |
| N3_g HELD | LICENSED |

The lane's verdict is `g = 4`'s. `g = 2`'s is read by the same rows, reported beside it, and carries its own consequence.

**REPORTING (no verdict rests on these):** N1, N2, the untrained held-out loss, the route and tile census, the guards' full
readings, the bands below, `G1`'s median against P140's L1 (2.597 s, `bench/p140/RESULTS-p140.md` 31; another stack and
host, so no bar), and the order `S_4 >= S_2`.

## How each bar was set

- **1.05 (speed):** the smallest gain this lane would document an opt-in lever for, chosen a priori. It sits outside the
  self-pair band [0.97, 1.03], so a difference of the size two draws of one arm may show is not read as a gain (a shift common
  to both draws of an arm is not caught by that band, and is not claimed to be). It is below the floor of `g = 4`'s prediction
  band and inside `g = 2`'s. Not derived from the prediction.
- **[0.97, 1.03] (self-pairs):** P140's, in P140's direction (later draw over earlier), unchanged. P140's read 0.9994 and
  1.0018.
- **24 GiB (memory):** an RTX 5090 reports 32,607 MiB (31.84 GiB); the bar leaves 7.84 GiB for the CUDA context, the cuBLAS and
  Triton workspaces and the allocator's fragmentation, which `max_memory_allocated` does not count. P140's L1 peaked at 7.98 GB
  (7.43 GiB, `RESULTS-p140.md` 31), so the bar leaves about 16.5 GiB for whatever `g = 4` adds. An OOM is the same verdict.
- **1e-2 (G1) and 0.9 (G2):** gross-error checks, not bounds on rounding. They catch a split-back that sends rows to the wrong
  micro-batch, or a grouped block that computes something else, which the CPU tests cannot see on the fused path: either
  moves a loss by far more than 1 % and leaves gradients nearly uncorrelated. A route flip moves one token's experts. 1e-2 is
  the change's own warning line, set before this registration.
- **0.02 (held-out):** this lane's tolerance for "the same training" after 34 steps of this recipe: under 2 % of P140's
  held-out losses (1.069 to 1.083). Its power is limited, and the lane says so: P140's two pairs of same-arm draws differed by
  0.0098 (L1) and 0.0018 (A0), so the difference of two two-draw means has a standard deviation of very roughly 0.005. A true
  gap of 0.02 would then pass about half the time and one of 0.04 almost never. N3 is a check for a gross training
  difference, not an equivalence test; equivalence would need many more draws. If `G1`'s own draws differ by more than 0.02,
  N3 is UNTESTED, never a wider bar.
- **No bar on N1 and N2 beyond G2.** No receipt here prices how far a rounding change at this level moves a step-0 gradient on
  this fixture; a later lane can register one from these readings.

## Predictions (written before any data)

- **N0.** The split is exact on the card: both warm-up guards pass. About 95 %.
- **N1, M-invariance at step 0** (needs `G1a` and `G1b`'s step-0 losses byte-equal, as P140's four arms were; else UNTESTED).
  `G4`'s step-0 losses are not all byte-equal to `G1a`'s, about 75 %; `G2`'s likewise, about 70 %. If they differ, the cause
  is the router's GEMM or the base GEMM's tile height (the delta is zero in step 0's forward). The guards' grouped-against-stock
  readings agree with N1 (the same micro-batches and weights).
- **N2, step-0 gradients against `G1a`.** `G1a` against itself reads cosine 1 and zero differences (the instrument's own
  check). `G1b` differs from `G1a` only by run-to-run order (the token gather's atomic backward, `engines/fast.py` 765-773, and
  any other nondeterministic backward kernel), so its median per-tensor difference is the smallest of the other five; `G2`'s
  and `G4`'s are larger, about 85 % (their adapter gradients are summed in another association whatever the routes do); the
  global cosine of `G4` against `G1a` is at least 0.99, about 80 %. Every `lora_A` gradient is exactly zero in every arm.
- **Route and tile census.** Every adapter-delta call in every arm takes the single padded block (`padded`; no `padded_bucketed`,
  `loop` or `grouped_mm`); no dispatch takes grouped-nf4-gemm's dense route; `G4`'s prefill launches pick taller tiles than
  `G1`'s (a larger share of 32- and 64-row launches, a smaller share of 16-row ones).
- **S_4 in [1.07, 1.55], point about 1.25; S_2 in [1.04, 1.32], point about 1.15.** Set from this model, before any data:
  - P140's fit splits L1's 2.597 s into copies T = 1.139 s and the rest C = 1.461 s (`RESULTS-p140.md` 51). `moe_group` changes
    no copy (stagings stay 95), so only C can move.
  - **Device.** At this fixture the fused base GEMMs are decode-bound: each tile pays a fixed decode of its expert's weight
    slice, about 96 rows' worth in grouped-nf4-gemm's own cost rule (`tiles x (96 + BLOCK_M)`, `TC1-PREREG.md` 515;
    `_TILE_D_DEFAULT = 96.0`, `kernel/nf4_grouped.py` 1808), against a median of 11 routed rows an expert at `g = 1`. On TC1's
    profile at 1,521 real tokens a step the grouped GEMM forward took 811 ms of the step's 2.05 s of device time, "under a
    tenth of either of the card's rooflines" (`TC1-PREREG.md` 508-509).
  - **R_g,** the fused base GEMMs' cost at `g` over their cost at `g = 1`, in the cost rule's units `sum over present groups of
    ceil(m_e / BLOCK_M) x (96 + BLOCK_M)`, summed over the fixture's 34 steps (the positions in the table above). Routes are
    drawn with numpy's `default_rng(0)`: each token takes 8 distinct experts, with probability uniform over the 128, or, as a
    skew check, proportional to one Dirichlet(0.3) popularity draw per step. The forward and the recompute take the cost
    rule's `BLOCK_M` (16, 32, 64 or 128, the argmin; `_prefill_block_m_cost`, 1829): 0.362 (uniform) to 0.476 (skewed) at
    `g = 4`, 0.576 to 0.678 at `g = 2`. The dgrad kernel's `BLOCK_M` is fixed at 32: 0.493 to 0.591 at `g = 4`, 0.608 to 0.730
    at `g = 2`. Over the three passes (forward and recompute at the rule's height, dgrad at 32, summed in the same units),
    R_4 = 0.408 to 0.515 and R_2 = 0.588 to 0.696. Computed by the kit's `bench/xmb/xmb_census.py --tiles`, which uses a fresh
    generator per draw kind.
  - Take the fused base GEMMs (forward, recompute, dgrad) as a share φ of L1 from 0.15 to 0.41.
  - **Host.** A share h of L1 that is host work per dispatch, not overlapped by the device, falls to 1/g: h from 0 to 0.15.
    Only C can move, so φ + h is at most C / L1 = 0.56.
    TC1 found its step host-launch-bound at such sizes (1552-1553), but on the bf16 adapters this lane loads, the padded
    delta's `bmm` costs about 28 µs of CPU a call (`TC1-PREREG.md` amendment 71), so the delta alone is a small part of it.
  - `S_g = 1 / (1 - φ (1 - R_g) - h (1 - 1/g))`. Corners: S_4 from 1.08 (φ 0.15, R_4 0.515, h 0) to 1.55 (φ 0.41, R_4 0.408,
    h 0.15), point 1.25 (φ 0.30, R_4 0.46, h 0.05); S_2 from 1.05 (φ 0.15, R_2 0.696, h 0) to 1.32 (φ 0.41, R_2 0.588, h 0.15),
    point 1.15 (φ 0.30, R_2 0.64, h 0.05). The bands' floors are rounded down by 0.01.
  - What could put S_4 under the band: a GEMM share under 0.15; device time saved but hidden behind the host (TC1's step was
    host-bound, its device busy 0.49), so that it does not come off the wall; tile costs that the cost rule's units misprice on
    sm_120; or the taller tiles' and larger padded blocks' device time growing faster than the decodes fall.
- **M_4.** `G4`'s timed peak is within **[0, +1.0] GiB** of `G1`'s, point about +0.5 GiB. The largest `g = 4` group carries
  1,668 positions against 800 for the largest micro-batch. In P140's receipts L1's timed peak was set at the steps holding the
  largest micro-batch, by the head and loss backward plus one layer's working set. Per routed row the block keeps about 12.5
  KiB of bf16 activations (the gathered input 4 KiB, gate_up's output 3 KiB, the activation 1.5 KiB, down's output 4 KiB) and
  its combine's fp32 backward about 16 KiB more: about 0.36 GiB at 13,344 routed rows, plus a padded block of G x widest x
  3,584 x 2 B. The bulk of the peak is fixed state: 629,145,600 per-expert adapter parameters (102,400 per expert x 128 x 48)
  with their gradients and optimizer state, the resident non-expert weights and one staged layer.
- **N3.** HELD for `g = 4` and `g = 2`, about 75 % each.
- **G1 and G2** hold for both `g`, about 95 %.
- **The lane: LICENSED** about 55 %, NO_GAIN about 15 %, NUMERICS_FALSIFIED about 12 %, LICENSED_SPEED_ONLY about 1 % (it needs
  `G1`'s own draws more than 0.02 apart, about three standard deviations), VOID, SPLIT_INEXACT or REFUSED_MEMORY about 17 %.

## Consequence, registered now (for each `g`)

- **LICENSED:** a claim row for that `moe_group` on `layer_major_step` at this recipe on the RTX 5090 class, a STATUS clause, and
  a sentence in the layer-major docs naming it as an opt-in lever. No default changes: a default needs its own lane, on more
  than one card and recipe.
- **LICENSED_SPEED_ONLY:** the claim row says the held-out comparison was unread; the docs do not recommend it.
- **NO_GAIN:** the RESULTS file records S and the host; the lever stays opt-in and documented in its docstring only.
- **REFUSED_MEMORY:** the docstring records that the setting does not fit this recipe on a 32 GB card.
- **NUMERICS_FALSIFIED:** the RESULTS file records which check failed and by how much; an issue asks why before any further run.
- **SPLIT_INEXACT:** an issue on the split; no further run until it is explained.
- **VOID:** two consecutive VOID or HARNESS_ERROR results stop the lane until an amendment simplifies the kit.

## Runs, cost and the guards

- **Run ids:** `xmb-5090-1` is the reading; `xmb-5090-2` and `xmb-5090-3` are spares under the flicker rule (an id refused before
  the create, or refused by the box before any arm, is consumed and is not an attempt).
- **Box:** one RTX 5090, compute capability 12.0, at most **1.00 USD/h** including storage, vast machine 56838 excluded (a slow
  RTX 5090), at least 120 GB free disk (the box refuses less, rc 13) and 64 GB of host RAM.
- **Cost:** the wallclock cap is **2.5 h**; the download is 61.1 GB of checkpoint plus the install, counted as 65 GB at 0.02
  USD/GB. **Worst case 2.5 x 1.00 + 65 x 0.02 = 3.80 USD**, inside the issue's proposed ceiling of 6 USD. Expected about 1 to 2
  USD: P140's load took 65.1 s on its host and its four arms about 10 minutes of steps; this run has six.
- **Launch before merge:** the box installs the launch commit on `registration/xmb`. No result is cited until this registration
  and the change it ran (#2246) are on `main` with green CI; if the change merges with package code other than what the box
  installed, the run is void and is re-run.
- **Pre-flight:** the kit's CPU tests and the launcher's `--validate` before any paid box. A correctness-only run of the change's
  tests on an RTX A2000 may precede it; it is never a reading.
