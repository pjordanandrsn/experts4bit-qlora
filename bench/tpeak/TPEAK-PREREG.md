# TPEAK: where does e4b's QLoRA training peak fall at today's defaults, bracket by bracket? (a census; registered before any run)

Registered 2026-12-16 against experts4bit-qlora `b765fe43419157d59638b6a7cd1e36e808614934` (`main`) and grouped-nf4-gemm
`b4c44dbf2a4847ab64850830263bc6c26242347c` (its `main`, the merge of grouped-nf4-gemm#594). Line numbers below are at those
commits.

- **Lane: TPEAK** (training peak census), named at registration. It has no P-number.
- **Issue: #2213.** It is the work item, and it authorizes no run. A run needs an owner line on the issue that names the box
  class and a spend ceiling.
- This text is frozen at the commit that adds it, which is pushed before any measurement exists. A change after that is a dated
  amendment in a sibling file, written before the run it affects.
- No package code changes on this lane, and no default moves. The kit adds files under `bench/tpeak/` and `tests/` only.
- The design comes from a research seat's note of 2026-12-16 (not in this repository). Every citation it makes was checked
  against the source before use; where the source disagrees, the source is followed and the difference is listed in "Where the
  design note is corrected".

## The question

At e4b's defaults on Qwen3-30B-A3B, which bracket of a training step holds the memory peak, and what is live there? The
brackets: the forward, the LM loss forward, the loss backward, each decoder layer's recompute, its MoE (LoRA delta) backward and
its attention backward, and the optimizer step. Two shapes: 8 x 128 and 32 x 128 tokens per micro-batch.

A census is descriptive. It registers bars on the few quantities a decision hangs on (which bracket binds, whether the recipe's
own estimate covers the peak, what grouped-nf4-gemm#594 changed), and reports the rest.

## Why: what the earlier censuses cannot separate

Every TC1 memory census that resolved the phase put the training peak inside a micro-batch's backward: amendment 23 (s18.mb6),
57 (s2.mb2 and s10/s17.mb3), 65 (s2.mb2/mb3, s12.mb2), 74 and 75 (s22.mb2), 78 (s18.mb3 on `tc1-4090-1`). That bracket is the
whole `backward()` call (`bench/tc1/tc1_arm.py` 4573-4577). Under the reentrant checkpoint, e4b's default since TC1 amendment
64 (`engines/fast.py` 1005-1006, `engines/ckpt_offload.py` 93-98), it also contains every decoder layer's re-run forward. So
it cannot tell the LM loss backward, a layer's recompute and its LoRA delta backward apart, and two open decisions need exactly
that:

- **Tile-local LoRA B accumulation** (an in-kernel LoRA add in grouped-nf4-gemm) is at a NO-GO whose stated ground is that the
  full-width delta is a forward transient. The delta's forward does free it at once (`kernel/nf4_qlora.py` 813 and 823), but
  that forward re-runs inside the backward bracket with gradients live. TC1 amendment 75's attribution
  (`bench/h2h-2026-10-02/tc1/RESULTS-tc1-pos75cl.md` 100) has the padded delta live at the default recipe's peak: 2.348 GB of
  26.500, the largest site `nf4_qlora.py:652 _lora_delta_padded_ladder` at 1.292 GB.
- **`NF4_QLORA_COMPACT_DELTA`** stays opt-in (TC1 amendment 38: slower on every arm) though it removes the padded delta at the
  peak (amendment 74: 25.861 against 26.500 GB).

TC1's harness is not e4b's defaults: its field recipe is r 16, adamw_8bit, NF4 attention, fp32 adapters, its own loop
(`bench/h2h-2026-10-02/tc1/receipts/tc1-5090-155/public/summary.txt`; fp32 attention adapters in every e4b arm,
`tc1_arm.py` 2012).

## What exists today (read at the pinned commits)

- **The defaults.** `recipe.QLoRASetup()` (`recipe.py` 36-63): r 8, alpha 16, bf16 adapters (expert and attention), bf16
  attention base, the fused grouped-nf4-gemm path with its dgrad kernel, experts resident, no MoE layer kept. The loop is the
  caller's (`recipe.py` 17). `python -m experts4bit_qlora.train` builds that setup under `FAST_TRAIN=1` (`train.py` 460-478:
  checkpointing first, then `enable_fast_train(dgrad=True)`, which routes every checkpointed layer through e4b's reentrant
  checkpoint) with torch AdamW (`train.py` 587), `clip_grad_norm_` and a cosine schedule with 5 warm-up steps (`train.py`
  588, 719-721). Its CLI default is `FAST_TRAIN` unset, which is the reference loop (`train.py` 80-81).
- **The trainer's own bracket hook.** Under `TR1_CENSUS=1` train.py builds `census.PhaseClock()` (`train.py` 611-612) and calls
  its `start("optim")` / `start("data")` / `start("forward")` / `start("backward")` / `start("loss_sync")`, `stop()`,
  `step_start()`, `step_end()` and `write()` around its own statements (`train.py` 642-726, 765-777). `census.py` 3-8 explains
  why TR1 instrumented the shipped loop rather than a replica.
- **The loss.** The chunked LM loss's `auto` gate chunks a training forward whose stock fp32 logits reach 1 GiB
  (`engines/chunked_lm_loss.py` 106). At Qwen3's 151,936-token vocabulary: 1,024 x 151,936 x 4 = 0.62 GB, stock; 4,096 x
  151,936 x 4 = 2.49 GB, chunked in 512-token chunks. train.py holds the model output, so the stock loss's bf16 logits stay live
  through the backward (`train.py` 686-695).
- **The LoRA delta** (grouped-nf4-gemm `kernel/nf4_qlora.py`, `lora_delta_grouped` 439). A call prices the single padded block
  first and sends it to the per-expert loop if the block would pass 2 GiB (513-519); else a call of at least 16,384 routed rows
  (96, 116-123) is bucketed (524-526) through the compact bucketed node (772-779, 782-884); else the single block
  (`_lora_delta_padded` 606, autograd; with fp32 adapters on the single-block ladder). `NF4_QLORA_COMPACT_DELTA=1` swaps the
  single block for `_CompactPaddedDelta` (887-979) and is not consulted on bucketed calls (726-727). At 8 x 128 a call carries
  8,192 routed rows (single block); at 32 x 128, 32,768 (bucketed unless the loop rule fires).
- **grouped-nf4-gemm#594** (b4c44dbf; parent f0f78573e8a8fee5ee3dcced55f00af9b65c24ac) changes two statements of
  `_CompactBucketedDelta.backward`: the padded output grad `gd` [P, N] is freed before the block `x` and its grad `gx` [P, K]
  are rebuilt (846, 847, 849), and `gh` [P, r] after the second loop (857). Every output and gradient is the same bytes.
- **TC1's memory census** (`tc1_arm.py` 147-166 and 3651-4106): `_record_memory_history` with Python stacks in a ring of
  1,000,000 events, a static census of every tensor the model and optimizer hold (3838-3949), and `reduce_memory_snapshot`
  (3714-3817), which finds one peak per snapshot. TC1 amendments 56-67 added phase peaks for setup, eval and train only
  (`phase_mark`, 674-686).

## Where the design note is corrected

1. **The defaults' static bytes are 20.612 GB, not 20.86.** The note adds "buffers 0.252 (census)" from TC1's NF4-attention
   censuses (`RESULTS-tc1-pos74pd.md` 136). Those 98 buffers are the fused q/k/v projection's packed NF4 bytes
   (`engines/train_qkv_fuse.py` 131), which exist only with NF4 attention; at the defaults (bf16 attention) nothing is fused.
   The recipe's own items sum to 20,612,119,936 B (frozen experts with double-quantized absmax 14.956, dense bf16 3.082, adapters
   0.643, their gradients 0.643, AdamW state 1.285, small allocations 0.004). Every phase total of the note's section 3 falls by
   0.25 GB: the 8 x 128 loss backward to 22.99 GB, which is exactly `estimate_qlora_footprint`'s 22,991,601,024 B.
2. **"32 x 128 is bucketed" holds only where the single block fits 2 GiB.** The bucket gate is read after the loop rule
   (`nf4_qlora.py` 513-526): a 32,768-row call whose hottest expert takes more than about 2,340 rows on gate_up (K + N = 3,584)
   or 2,978 on down (2,816), at 128 groups, goes to the per-expert loop (TC1 amendment 40 saw that on about 1.5 % of calls at
   packed 4,096-token rows). The census records each call's path; loop calls are part of the defaults, not a VOID.
3. **#594's drop on the down projection is not P x 1536 x itemsize.** The node's backward high-water falls by
   min(gd, x + gx + gAt - B) bytes: on gate_up (N = 1,536 < 2K = 4,096) that is gd = P x 1,536 x s, on down (N = 2,048 > 2K =
   1,536) it is x + gx plus the gathered adapter grads less the gathered B, P x 1,536 x s - G x r x (N - K) x s. The note's figure
   is within G x r x 1,280 x s of it. Checked exactly at Qwen3's widths at USD 0 (`tests/test_tpeak_node_census.py`).
4. **`census.py` 3-8 does not require this lane's choice**; it records TR1's. `recipe.py` 17 leaves the loop to the caller. The
   lane runs train.py's loop anyway, through train.py's own hook (below), because "e4b's defaults" includes the loop's own
   memory choices: the held output, `clip_grad_norm_`, `zero_grad` at the step's start.
5. `estimate_qlora_footprint` is at `recipe.py` 422 (420 is the blank line after `_loss_chunk`, 405-419). `tc1_arm.py` 147-166
   is the census's description; its code is at 3651-4106.
6. The note's single-block bytes per padded row, 9,728, are not derived here; the recipe prices the block at (H + first_out +
   I) x s = 8,704 B per row (`recipe.py` 244). Neither enters a bar.
7. The note's arms say "packed and padded rows". This lane runs packed rows only: every micro-batch is exactly M x 128 real
   tokens, so the shape bars can hold. TC1 amendments 73-78 already census padded field-recipe micro-batches.
8. Not in the note: the recipe's estimate prices the reference loop (`FAST_TRAIN=0`) with an fp32 absmax (`recipe.py`
   255-266), but train.py compresses it for resident training whatever the expert path (`train.py` 90-92, 412-413). The `ref8`
   arm reports the difference; no bar reads it.

## The harness: train.py's own loop, observed

**Decided: a lane kit started as tc1_drive.sh's `TC1_RUNNER` (as HTG and RFM are), not a TC1 family token.** TC1's arm builds
e4b with fp32 attention adapters always (`tc1_arm.py` 2012), runs its own loop (4542-4631), and resolves only one peak per
snapshot; the brackets this lane needs sit inside `backward()`. Adding them to `tc1_arm.py` (7,165 lines, cited by every TC1
receipt) would change a shared harness for one lane. What is reused is TC1's machinery where it fits: tc1_drive.sh (the
controller, unchanged), the recorder (`mem_history_kwargs`, `_mem_history_api`), the static census (`static_mem_census`) and
the site grouping (`census_site_of`), imported from the staged `tc1_arm.py`.

`bench/tpeak/tpeak_census.py arm` runs `experts4bit_qlora.train.main()` in its own process, as `python -m
experts4bit_qlora.train` does, with exactly four things attached:

1. **The data.** `train.encode_alpaca` returns the packed rows (below); train.py's own batcher cuts them into micro-batches.
2. **The clock.** `census.PhaseClock` is replaced by a subclass that keeps its timing and adds the memory brackets at the
   trainer's own edges; module hooks on each decoder layer, its MoE block and the decoder stack, and gradient hooks on the MoE
   block's input and output, split the forward and the backward further. They observe only: nothing they install returns
   anything.
3. **The delta record.** grouped-nf4-gemm's `nf4_qlora.lora_delta_grouped` is wrapped observe-only: each call's path, routed
   rows, groups, widest group, padded rows P, widths and dtypes, the bracket it ran in, and a hash of its group sizes and expert
   ids.
4. **The fp32-adapter arm only:** the expert adapters cast to fp32 and the attention adapters built in fp32, the statements
   `recipe.prepare_qlora_training` runs for `adapter_dtype="fp32"` (`recipe.py` 659-666).

Every `E4B_*`, `NF4_QLORA_*`, `GNF4_*`, `TR1_*` and `TRAIN_*` variable is removed before train.py is imported; then train.py's
knobs are set to the fixture and the arm's own variables are set. The receipt lists the final set. `PYTORCH_CUDA_ALLOC_CONF` is
unset on the box (the allocator's default, which is the library's; TC1's boxes set `expandable_segments:True`, `tc1_run.sh` 66,
so allocated bytes here and there are on different allocator settings) and recorded in every receipt.

## Brackets

A bracket edge synchronizes the device, reads `torch.cuda.memory_stats()`'s peaks since the last edge (allocated, requested,
reserved) into the closing bracket, resets them (`reset_peak_memory_stats`), allocates and frees one 1-byte sentinel, and opens
the next bracket. Edges, in a micro-batch's order:

| bracket | opens at |
|---|---|
| `data` | `start("data")` |
| `fwd` | `start("forward")`: the decoder forward (under the reentrant checkpoint, without grad) |
| `loss_fwd` | the decoder stack's forward hook: the head and the LM loss |
| `loss_bwd` | `start("backward")`: the loss backward, the head and the final norm |
| `rc` L | layer L's forward pre-hook while the backward runs: its recompute |
| `gl` L | layer L's forward hook while the backward runs (the residual's glue) |
| `moe` L | the gradient hook on layer L's MoE output: its MoE backward, both LoRA deltas included |
| `attn` L | the gradient hook on layer L's MoE input: its norms and attention backward, to the next edge |
| `loss_sync` | `start("loss_sync")` |
| `zero_grad` / `optimizer` | `start("optim")` at the step's start / after its micro-batches (clip, AdamW, schedule) |
| `gap` | every `stop()` and `step_start()` |

Under Hugging Face's non-reentrant checkpoint (the reference arm) a layer's recompute starts inside its MoE backward, at the
first saved tensor it needs, and the checkpoint stops the recompute early (`torch/utils/checkpoint.py`), so the layer's forward
hook never fires there: that layer reads `moe`, `rc`, `attn`, and the rest of its MoE backward is booked to `rc`. With every MoE
layer kept (`E4B_MOE_KEEP_LAYERS=all`) layers have no `rc`.

**Bases.** Allocated (the caching allocator's block bytes) is the number quoted and gated where a peak's size matters (P0, R1,
R2). Requested (the bytes asked for) is gated where two builds are compared (P4-P6): it does not depend on how earlier frees left
the cache. The kit checks once per process that `reset_peak_memory_stats` resets the requested peak too; if it does not, the
requested-basis predictions are UNTESTED. The sentinel adds 512 allocated bytes (1 requested) at a bracket's start.

## Live sets and delta bytes

After every micro-batch's backward and every optimizer step the kit snapshots the allocator's history and reduces it at once;
the raw snapshot never leaves the process. The k-th sentinel from the snapshot's end opened bracket (last - k + 1), so the trace
splits into brackets exactly. For every bracket still in the ring: the requested-bytes peak the trace shows (recorded beside the
allocator's own requested peak; the smoke test checks the two agree on its stand-in allocator) and the bytes live at that peak
by delta class. For each window's three highest brackets and its highest of each kind: the top 20 groups live at the peak, by
site and by the kind of the bracket that allocated them (a recompute's saved activations are those allocated in `rc`).

**Delta bytes.** A live block is a padded-delta buffer of class `PN` [P, N], `PK` [P, K], `Pr` [P, r] or `cast` (the
activations copied into a different adapter dtype) when its requested size equals that shape's bytes for one of the micro-batch's
recorded delta calls AND it was allocated in a `fwd`, `rc`, `gl` or `moe` bracket. Sizes are matched because the single block's
backward buffers are allocated by autograd's C++ nodes, which carry no Python frame. Sizes collide: one layer's two calls share
P, so at Qwen3's widths gate_up's [P, K = 2,048] and down's [P, N = 2,048] are the same bytes. The allocation's frames settle
it: with a grouped-nf4-gemm frame, the name its statement binds (`d`, `gd`, `gs`: PN; `x`, `gx`: PK; `h`, `gh`: Pr; a copy
`.to(A.dtype)`: cast), and a statement binding none of these allocates no padded buffer whatever its size (the output gathered
back to the caller's rows, for one); with none, the block is autograd's C++ backward of the single block, which allocates only
[P, K] and r-wide grads, so PK or Pr and never PN or cast.

## The arms

One process per arm, one draw each, in this order. Qwen3-30B-A3B at `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`, accumulation 2,
8 steps, `SEED=0`, `LR=2e-4`, `TOKEN_BUDGET` = M x 128.

| arm | M x 128 | grouped-nf4-gemm | differs from the defaults by |
|---|---|---|---|
| `fd8` | 8 x 128 | b4c44dbf (the pin) | nothing |
| `pre8` | 8 x 128 | f0f78573 | the build just before #594 |
| `fd32` | 32 x 128 | b4c44dbf | nothing |
| `pre32` | 32 x 128 | f0f78573 | the build just before #594 |
| `cd8` | 8 x 128 | b4c44dbf | `NF4_QLORA_COMPACT_DELTA=1` |
| `cl8` | 8 x 128 | b4c44dbf | `E4B_CHUNKED_LM_LOSS=1` |
| `f32a8` | 8 x 128 | b4c44dbf | fp32 adapters (the bridge to TC1 amendment 75's fp32 single block) |
| `keep8` | 8 x 128 | b4c44dbf | `E4B_MOE_KEEP_LAYERS=all` and `NF4_QLORA_COMPACT_DELTA=1` |
| `ref8` | 8 x 128 | b4c44dbf | `FAST_TRAIN=0`: the CLI's own default, the reference loop |

`cd8` runs at 8 x 128 only: at 32 x 128 the flag is not consulted (`nf4_qlora.py` 726-727; checked at USD 0). `keep8` runs at 8
x 128 only: keeping every layer costs about +4.9 GB at T 1,024 and +20 GB at T 4,096 by the note (3.42 GB at T 1,024 by the
recipe's estimate), past the card at 32 x 128.

**Two builds in one box, honestly pinned.** grouped-nf4-gemm is pure Python (its C package compiles at first use), so both
installs coexist: the pin in the system site-packages, f0f78573 with `pip install --no-deps --target` in a directory put first
on `PYTHONPATH` for `pre8` and `pre32` only. A tripwire per build, and every receipt, records pip's commit for the
grouped-nf4-gemm it imports and the git blob id of the `nf4_qlora.py` it imports (`82376e30deb73c6bd9011b002d41692b7f0c6120` at
b4c44dbf, `c516041191500c532a7a63e99412576875f3183f` at f0f78573). #594 changes no other file the arms import (its other two
files are a changelog fragment and a test).

## The fixture: real text, packed

TC1's pinned Alpaca text (`bench/tp4/tp4_alpaca.py`: `unsloth/alpaca-cleaned` at its pinned revision, sha256 of the built file
`5324987afa4042556953026289e8dbdbe8a936b32832ed9e603b9192b706a2fb`), each example rendered and masked by train.py's own
`encode_alpaca` (`train.py` 125-146: response-only labels, the tokenizer's EOS appended; its truncation off), concatenated in
order and cut into rows of exactly 128 tokens. The first 512 rows train (the 8-row arms use the first 128), two rows from the
held-out examples are train.py's held-out set. Every arm reads the same tokens file; its sha256 is in every receipt.

## Processes, in this order

1. Refuse a grouped-nf4-gemm pin other than b4c44dbf (rc 9) and a box under 100 GB free (rc 13), before anything is installed.
2. Install grouped-nf4-gemm b4c44dbf, e4b at the launch commit, transformers 5.18.0, bitsandbytes 0.50.2; then f0f78573 into
   the second directory. Both tripwires (rc 9 on failure).
3. Build and check the Alpaca file (rc 30); fetch the model (rc 10); pack the rows (rc 31).
4. The nine arms in the table's order, each under a 40-minute alarm, each arm's adapters removed when it ends. A first arm that
   leaves no receipt stops the box (rc 32); any later failure leaves a receipt with its status, or none, and the box goes on.
5. The reducer. rc 0 with nine receipts and the verdict file, else 11.

## Validity: what VOIDs an arm

Each is counted against what it must equal, not against zero:

- the receipt exists, its status is `ok`, its tokens are the run's, its experts4bit-qlora commit is the run's;
- grouped-nf4-gemm's commit and the imported `nf4_qlora.py` blob are its build's;
- micro-batch shapes are exactly 8 steps x 2 of [M, 128], and train.py's `token_budget_effective` is M x 128 (its OOM backoff
  would halve it, `train.py` 699-715);
- eight finite step losses; the allocator's history was recorded; no census error but a failed reduction, closing census or
  recorder stop;
- the model has 48 decoder layers and 48 MoE blocks; `enable_fast_train` patched 48 of 48 ExpertsLoRA modules (`ref8`: 0);
  e4b's reentrant checkpoint routed 48 layers (`keep8`: 0, its MoE layers kept: 48; `ref8`: Hugging Face's checkpoint on 48);
- trainable dtypes are bf16 only (`f32a8`: fp32 only); grouped-nf4-gemm's flags read `auto` paths and compact buckets on, and
  `NF4_QLORA_COMPACT_DELTA` on exactly in `cd8` and `keep8`;
- the chunked loss took exactly the training forwards its gate picks (16 in `fd32`, `pre32` and `cl8`; 0 elsewhere, the gate read
  from the receipt's vocabulary);
- delta calls: 16 micro-batches x 48 layers x 2 projections x 2 (forward and recompute; `keep8`: x 1, with grad), recompute calls
  equal to forward calls; at 8 x 128 every call the single block, at 32 x 128 every call compact bucketed or the loop, at least
  one bucketed; `ref8` none;
- every micro-batch: one `fwd`, one `loss_bwd`, a `moe` bracket for each of the 48 layers, and one `rc` per layer (`keep8`:
  none).

## Predictions

Window: steps 2-8 (AdamW's state exists from step 1's optimizer step). A peak is the highest bracket in the window, the earliest
on a tie.

| | prediction | bar | source of the number |
|---|---|---|---|
| **P0** | `estimate_qlora_footprint` covers the training peak | allocated peak at most **22,991,601,024 B** (`fd8`), **22,820,420,992 B** (`fd32`), **26,184,514,944 B** (`f32a8`) | the recipe's estimate for each setup on Qwen3-30B-A3B's config at b765fe43, `E4B_CHUNKED_LM_LOSS` and `E4B_ABSMAX_DQ` unset; recomputed by `tests/test_tpeak_node_census.py` |
| **P1** | at 8 x 128 the LM loss backward holds the peak | `fd8`'s binding bracket is `loss_bwd` | the note's section 3, corrected: 22.99 GB for the loss against 21.98-22.25 for recompute and delta at P 104k-131k |
| **P2** | at 32 x 128 a backward bracket holds it | `fd32`'s binding bracket is `loss_bwd`, `rc`, `gl` or `moe` (never `fwd`, `loss_fwd`, `attn`, `optimizer`); the order among them is reported, not predicted | the note's section 3 puts the loss (22.62 GB) and a layer's recompute with its delta backward (about 22.6) within about 0.1 GB, AdamW (21.50) lower; each less 0.25 GB after correction 1 |
| **P3** | with fp32 adapters a recompute or MoE backward holds it | `f32a8`'s binding bracket is `rc`, `gl` or `moe` | the estimate's own branch order at fp32 and T 1,024 (delta 2.28 GB + workspaces over the loss's 1.87); TC1 amendment 75 |
| **P4** | the null control: at 8 x 128 the two builds are the same bytes | in step 2, every bracket's requested peak of `pre8` equals `fd8`'s, bracket for bracket | at 8 x 128 #594's code never runs (single block); step 2's parameters are the initial ones in both (step 1's learning rate is 0), so the routing is the same |
| **P5** | #594 lowers each MoE backward by at most its padded grads and changes nothing else | in step 2, for every bracket, 0 <= `pre32` - `fd32` (requested) <= B, where B is the largest P x (N + r) x itemsize over that layer's compact bucketed calls for a `moe` bracket and 0 for every other bracket | #594 frees `gd` [P, N] and `gh` [P, r] earlier and changes no other allocation |
| **P6** | #594 lowers step 2's peak only if a MoE backward holds it | if `pre32`'s step-2 binding bracket is `moe`: 0 <= drop <= that bracket's B; otherwise the drop is 0 | as P5 |

Preconditions, each making the prediction UNTESTED (never FALSIFIED) when it fails: P4-P6 need the requested peak to reset
with the others and step 2's routing records (the hash of every delta call's group sizes and expert ids) to be equal in the two
builds' arms; P5 and P6 need P4 HELD; a prediction whose arm is VOID is VOID.

**What is byte-equal and what is close.** P4 is byte-equal by construction: identical code paths, identical parameters, a
deterministic forward, and no device tensor freed by Python's cyclic garbage collector (whose timing would differ between the
two processes; none is held in a cycle on this loop, as read, but it is an assumption). Later steps are not compared: the
backward's float atomics (`index_add_` in the token gather's backward) can change gradients' last bits, then the routing.
Allocated bytes are reported beside every requested comparison and never gated there.

**Level 1, at USD 0 (CI, before any box):** `tests/test_tpeak_node_census.py` runs grouped-nf4-gemm's own `nf4_qlora.py` at
both commits on recorded Qwen3 routing (`bench/tc1/routecalls-qwen3.json`) at Qwen3's widths, under #594's own storage census.
It checks that the single block (three of the 32 recorded calls: the first, the 16th and the last; both projections; bf16 and
fp32 adapters) is the same live bytes after every op in both builds; that #594 lowers the compact bucketed backward by exactly
min(gd, x + gx + gAt - B) and leaves its forward alone; that `NF4_QLORA_COMPACT_DELTA=1` is inert on bucketed calls and
changes the single block; that a 32,768-row call whose single block passes 2 GiB takes the loop; and that P0's three bars are
the shipped estimate's numbers. These are checks of the mechanism, run before this registration was frozen; they predict nothing
about the box.

## Rules (fixed now, applied to the box's numbers)

- **R1, tile-local LoRA B accumulation.** It reopens only if, in `fd8` or `fd32`, both hold: the peak's bracket is `rc`, `gl`
  or `moe` with at least 1 MiB of `PN` delta bytes live at its peak; and min(those bytes, the peak minus the highest window
  bracket without them) is at least **0.25 GB (250,000,000 B)**. A bracket whose live set the ring did not hold counts as without
  them (the conservative side). The delta bytes are on the requested basis, read at the bracket's trace peak; the peak and the
  margin on the allocated basis. Otherwise the NO-GO stands, on the ground that the delta does not bind, not that it is a forward
  transient. The 0.25 GB is the note's; the 1 MiB floor is this registration's.
- **R2, a `COMPACT_DELTA` default.** Proposed (as its own registration, with a speed read, since this census reads no speed) only
  if `fd8`'s peak is in `rc`, `gl` or `moe` with at least 1 MiB of delta bytes live, and `cd8`'s peak is at least 0.25 GB under
  `fd8`'s (allocated). Otherwise it stays opt-in. The threshold is borrowed from R1; the rule is this registration's (the note
  names the lever, not a rule).
- **R3, the next lever** for each default arm, by its binding bracket (the note's section 5): the loss (a training gate below
  1 GiB, or dropping the held output before `backward()`); the compact bucket backward (`_CompactPaddedDelta`'s order, then the
  engine-held g) or the single block (a group-chunked block or R2) for `rc` / `gl` / `moe`; the optimizer (fused or 8-bit AdamW);
  static levers when the peak's transient (peak minus the static census after training) is under 5 % of it. A pointer, not a
  verdict.

## Reported, never gated

Every bracket's three peaks; per arm the binding bracket, its delta bytes and its top groups, each kind's maximum, the static
census after setup and after training, each delta call's path and P, the estimate's items, the losses; the differences
`cd8`, `cl8`, `f32a8`, `keep8`, `ref8` and `pre8` minus `fd8`, and `pre32` minus `fd32` over the whole window (allocated).
`cl8` against `fd8` reads the held logits and the stock loss at 8 x 128; `keep8` the price of keeping every MoE layer; `ref8`
the CLI's own default and the estimate's absmax difference (correction 8).

## What a result licenses

| outcome | licence |
|---|---|
| P0 HELD (a cell) | the estimate covers that arm's peak at this fixture |
| P0 FALSIFIED (a cell) | a fix to `estimate_qlora_footprint` may be proposed, naming the missing item from the live set |
| P1 / P2 / P3 HELD | the note's per-phase model orders that shape's brackets as measured; R3 reads the same bracket |
| P1 / P2 / P3 FALSIFIED | the note's per-phase model is wrong at that shape; R3 still reads the measured binding bracket |
| P4 HELD | the 32 x 128 pair is read (P5, P6) |
| P4 FALSIFIED or UNTESTED | P5 and P6 are UNTESTED; the builds' differences are reported |
| P4 VOID | P5 and P6 are UNTESTED (nothing establishes the null); the void arm is named |
| P5 / P6 HELD | #594's effect on the training peak is as bounded |
| P5 / P6 FALSIFIED | something other than #594's two statements differs between the builds; investigate before citing either arm |
| R1 REOPEN | a tile-local LoRA B accumulation registration may be proposed, citing this read |
| R1 KEEP | the NO-GO stands, on the ground that the delta does not bind |
| R2 PROPOSE | a registration of `NF4_QLORA_COMPACT_DELTA=1` as the default (memory and speed) may be proposed |
| R2 NO CHANGE | the flag stays opt-in |
| any VOID or UNTESTED | nothing is licensed by that prediction or rule; the earlier positions stand |

No result here moves a default. Results are cited only once this registration and the kit are on `main` with green CI.

## The box

One RTX 5090 (the class of every TC1 census but amendment 78's RTX 4090 pair), `pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel`,
160 GB disk with a 100 GB free floor (the model 57 GB, the installs, one arm's adapters at a time), the arena-free equivalent of
HTG's layout: everything large under `/root/tpeak-work`, outside the `/root/tc1` that tc1_drive.sh copies back. 98 GB of host RAM
(TC1's e4b default arm reached 63.8 GB resident, `RESULTS-tc1-pos75cl.md` 100). Expected about 1.3 h: install and fetch about 25
minutes, then about 5-8 minutes an arm (the census slows the step), 2.90 USD by the formula below. Cost screen: worst case
**3.60 USD** = 2.0 h x 1.00 USD/h (GPU and storage) + 80 GB x 0.02 USD/GB, against the note's estimate of at most 3 USD (scaled
from `tc1-5090-155`'s 1.331 USD).

## Stop rules

- Any rc other than 0 from the box: read the summary and the logs; nothing is re-run without an amendment.
- A VOID arm is not re-drawn on this registration.
- The census never stops an arm: its setup, a bracket edge, a hook, the delta record, the reductions, the closing static census
  and the recorder's stop each catch their own exceptions into the receipt's `census.errors`. A failed reduction, closing census
  or stop loses no bracket and VOIDs nothing (what needs a lost live set is UNTESTED); any other census error VOIDs the arm, its
  brackets being incomplete.

## Not in scope

Speed (the census slows the step); other families; padded micro-batches; the offload, arena and layer-major paths; fp32 adapters
at 32 x 128; any code change; any default.
