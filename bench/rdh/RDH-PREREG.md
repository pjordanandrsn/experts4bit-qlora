# RDH: the release-day head-to-head of experts4bit-qlora 0.58.1 against 0.59.0 on P140's layer-major training step (registered before any run)

Registered 2026-12-17 against experts4bit-qlora `2dfb396a81c962d8bec0f9bf58283f2b14a70688` (`main`) and grouped-nf4-gemm
`30adb1bfa76f95f9ce4a4c29734b8f36de907eca` (the `v0.51.0` release commit).

- **Lane: RDH** (release-day head-to-head), named at registration. It has no P-number and changes no package code.
- **Issue: #2278.** It is the work item, and it authorizes no run. A run needs an owner line on the issue that names the
  box class and a spend ceiling.
- **Measured code is released code.** The box installs the two published wheels of experts4bit-qlora, 0.58.1 and
  0.59.0, and proves each by its bytes. 0.59.0 is not published at this commit; its tag commit and wheel digest are
  parameters filled at launch (below), and this text names no package-tree hash for it.
- **How it ships** (AGENTS.md section 10, one feature one pull request): this text is frozen at the commit that adds
  it, pushed alone on the protected branch `registration/rdh` before any RDH measurement exists. The kit follows in later
  commits on that branch. A change after this commit is a dated amendment in a sibling file, pushed alone, before the run
  it affects. The lane ships as ONE pull request opened after its run, carrying this registration, its amendments, the
  kit, the receipts and the results. There is no pull request before the run.
- No default moves on this lane.

## The question

On P140's configuration (Qwen3-30B-A3B, experts offloaded to pinned host RAM, `enable_fast_train(dgrad=True)`,
`layer_major_step`, P140's recipe and data; `bench/p140/PREREG-p140.md`), one RTX 5090, how long does a training step
take on each of these arms?

| arm | experts4bit-qlora | `layer_major_step(..., moe_group=)` | `E4B_ROUTE_PLAN_REUSE` |
|---|---|---|---|
| **A** | 0.58.1 | (the argument does not exist in 0.58.1) | unset (the variable does not exist in 0.58.1) |
| **B** | 0.59.0 | 1 (the default) | `0` (the default) |
| **C** | 0.59.0 | 4 (XMB, #2245) | `0` |
| **D** | 0.59.0 | 4 | `1` (RPR, #2247; stacked with XMB in RPX, #2252) |
| **E** | 0.59.0 | 1 | `1` |

What is asked: B against A (does upgrading, with every default kept, cost or save step time?) and C, D and E against A
(what does the user of 0.58.1 gain by upgrading and turning the levers on?). What is not asked: any other model, card,
recipe or `moe_group`; the stock accumulation loop; the `TRAIN_ARENA` trainer; a default; numerics beyond the gross
reporting below.

**The kernel is held fixed.** Both arms' venvs install grouped-nf4-gemm 0.51.0, the latest release. Both releases declare
the same kernel floor (`grouped-nf4-gemm>=0.43.0` in `pyproject.toml`; `docs/system-manifest.json` is byte-identical at
`v0.58.1` and at this commit, with the current row `consumer_versions >=0.55.0`, `floor >=0.43.0`). So only
experts4bit-qlora differs between A and B.

## What differs between the releases on this path (read from source)

At `v0.58.1` (`605d21e67958fa94d5e73fc3a95ffcb5c8eae02d`) against this commit, the files `enable_fast_train`'s training
step reaches that changed are `engines/fast.py`, `engines/ckpt_offload.py`, `engines/layer_major.py`,
`engines/train_determinism.py` and `engines/glue_r2.py`, plus the new `engines/route_plan.py` and `engines/down_skip.py`. With every new lever
off (B's case):

- e4b's checkpoint passes the layer function through `down_skip.scoped(scoped(fn))` (`engines/ckpt_offload.py` 95, 108),
  and each `scoped` returns `fn` itself when its flag is off (`engines/route_plan.py` 118-123, `engines/down_skip.py`
  148-153): two function-local imports and two environment reads per checkpoint entry.
- Each fused MoE training forward takes its plan through `route_plan.dispatch_plan` (`engines/fast.py` 775), which with
  no scope builds it exactly as 0.58.1 did and counts it (`engines/route_plan.py` 143-149), and calls
  `down_skip.recompute_record` and `down_skip.note_forward` (`engines/fast.py` 836, 852), which return at once with the
  flag off.
- `layer_major_step` at `moe_group=1` is "the path above, call for call" (its docstring, `engines/layer_major.py`
  345-346). `engines/train_determinism.py` changed only `enable_training_determinism`, which nothing here calls; the
  step's `deterministic_backward()` (`engines/layer_major.py` 407-409) is the same call in 0.58.1.
- `enable_fast_train` fuses each attention's q/k/v by default (`engines/fast.py` 1041-1047, P129), which asks
  `glue_r2._module_rotary` for the module's rotary; that function now unwraps a decorated `forward` first (#2190, for
  transformers 5.24). Qwen3-MoE's attention `forward` is not decorated in the transformers this lane pins as far as the
  author has read, so both releases are expected to fuse the same modules; the box records the count in every segment
  and the reading is VOID if it differs.

So B is expected to cost a few host operations per MoE call (384 calls a step) and nothing on the device.

**The token gather of #2205 is not on this path.** 0.59.0 makes `E4B_HYBRID_TRAIN_GATHER=tokens` the default
(`engines/hybrid_train.py` 111-113), and lane HTG measured about 64 MiB less per layer forward with it
(`bench/htg/RESULTS-htg.md`). That code is reached only through `enable_hybrid_train` (`engines/hybrid_train.py` 449),
which only the trainer's `TRAIN_ARENA` path calls (`train.py` 528, 566). P140's recipe calls `enable_fast_train`
(`engines/fast.py` 861), which does not import it. HTG's memory prediction therefore does not apply to B against A here,
and no memory difference is predicted. The box records, per process, whether `experts4bit_qlora.engines.hybrid_train` was
imported (REPORTING; expected not).

## The design

**Two releases cannot share a process**, so the within-step pairing RPX used (`bench/rpx/RPX-PREREG.md`, "The design")
cannot reach across releases. Arms of the same release can share one, and do.

- **Two venvs**, `venv-A` (0.58.1) and `venv-N` (0.59.0), each created with `--system-site-packages` over the image's
  python so both use the image's torch, each with the same pinned stack (below).
- **Eight processes, in this order:** `A N N A N A A N`. Process `k` (1 to 8) is a **segment**. An `A` segment runs arm
  A in `venv-A`; an `N` segment runs arms B, C, D and E in `venv-N`. Segments 1-4 are **half 1** (`A N N A`) and 5-8
  **half 2** (`N A A N`). Over the eight, the A segments sit at 1, 4, 6, 7 and the N segments at 2, 3, 5, 8: equal sums
  (18) and equal sums of squares (102), so a drift linear or quadratic in time cancels over the run; within a half, a
  curvature in time biases the two halves' ratios in opposite directions, which the two-halves rule below reads as
  INCONCLUSIVE or SPLIT rather than as a verdict (an ordering `A N N A A N N A` would put A at both ends of both halves
  and leave such a bias, of one sign, invisible to the self-pairs).
- **Every segment** loads the model once, takes P140's adapter snapshot, warms up, runs **14 training steps** (steps 0-1
  warm, 2-13 timed) on P140's micro-batches for steps 0-13, then reads P140's held-out loss. The trajectory starts from
  the snapshot in every segment.
- **Four presentations per step in every segment**, then one optimizer step. A presentation is `zero_grad` and one
  `layer_major_step` (forward and backward), CUDA-synchronised at both ends; its wall is the measurement. The optimizer
  step (AdamW 8-bit from the same bitsandbytes in both venvs) is outside every wall, as in RPX.
  - **N segments:** the step's four presentations are B, C, D and E in the step's row of a 4 x 4 Williams square over
    (0 B, 1 C, 2 D, 3 E), rows `0 1 3 2`, `1 2 0 3`, `2 3 1 0`, `3 0 2 1`, row `s mod 4` at step `s` (RPX's square). Over
    the 12 timed steps every arm takes every position three times. Before each presentation the box sets
    `E4B_ROUTE_PLAN_REUSE` to the arm's value in the process environment (it is read when a checkpoint is entered).
  - **A segments:** the step's four presentations are A, A, A, A. So A also takes every position, and both kinds of
    segment run the same number of passes between optimizer steps.
  - **One trajectory per release, the default arm's.** After the step's B presentation (N) or its first presentation
    (A), outside the wall, the box copies every adapter gradient to a stash on the device; after the fourth
    presentation it puts the stash back as the gradients and takes the optimizer step on it. So an N segment follows
    B's trajectory and an A segment A's, every arm of a step runs at the same parameters, and the two releases'
    trajectories differ only as B's numerics differ from A's. Each presentation records the stash's bytes live during
    it; its peak is reported with and without them.
- **A wall therefore leaves out the optimizer step and the stash**, which are the same code on both releases. A ratio of
  walls here is a little larger than the same ratio on P140's wall, which includes the optimizer step.

**How drift is bounded.** Earlier readings of this configuration on RTX 5090s, 2026-12-17: a ±0.3 % self-pair band on arms
run minutes apart failed on two of three hosts (RPR, `bench/rpr/RESULTS-rpr.md`); a ±3 % band on arms run minutes apart
held on one host and failed on another (XMB: `xmb-5090-2` held, `xmb-5090-1` read 1.0456 and 0.9065 on vast machine 34917,
which is now excluded, `bench/rpr/RPR-PREREG-AMENDMENT-1.md`); within-step pairing held at ±2 % (RPX). RDH cannot pair
inside a step across releases. It uses three things instead:
1. **The order above:** linear and quadratic drift over the run cancel between the releases' segments; within each half
   a linear drift cancels.
2. **Self-pairs across processes:** within each half, each arm's two segments must agree: for A, segment 4 over segment
   1 and segment 7 over segment 6; for each of B, C, D and E, segment 3 over segment 2 and segment 8 over segment 5 (ten
   self-pairs, each a ratio of the two segments' median timed walls). All ten inside **[0.97, 1.03]** bounds the drift
   between processes of one release, a per-process offset included, to the size of the cross-release band below.
   Outside, the cross-release verdicts are UNTESTED and a spare is used, never a wider band.
3. **Two halves:** each cross-release ratio is read once per half; a verdict needs both halves on the same side of its
   bar, as the kits' `min()` and RPX's two draws do.

Inside an N segment the arms are paired inside a step, as in RPX, over 12 timed steps a segment (RPX had 32 steps of two
draws each); those within-release ratios (B against C, D and E) are REPORTING here.

## The run (`bench/rdh/`, built from `bench/p140/`, `bench/rpx/` and `bench/p235/` by named substitution)

- **Stack, both venvs:** grouped-nf4-gemm 0.51.0 (PyPI wheel), torch 2.8.0+cu128 (the image's, not reinstalled),
  transformers 5.18.0, bitsandbytes 0.50.2, `huggingface_hub>=0.23,<2`, accelerate, safetensors, sentencepiece, numpy
  (the last four resolved once, from the same index at the same time); experts4bit-qlora **0.58.1** in `venv-A` and
  **0.59.0** in `venv-N`, each a PyPI wheel. Image `pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel`. Qwen/Qwen3-30B-A3B @
  `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`. P140's data slice (alpaca `train[:400]`, sha256
  `68e3d31c194ebd8fee4330808a46642f443aecf4e16b78e5eb39fd21b16079c5`), staged from the controller and checked on the box.
- **The kit** is the lane head on `registration/rdh` (this registration and the kit, with current `main` merged in at
  launch). The box runs the kit's scripts and installs no package from it: the package tree the launcher records for the
  launch commit is the kit's carrier, and the measured code is the two wheels.
- **The release pins:**

  | | 0.58.1 (arm A) | 0.59.0 (arms B to E) | grouped-nf4-gemm |
  |---|---|---|---|
  | version | `0.58.1`, a constant | `RDH_NEW_VERSION`, which must be `0.59.0` for a reading | `0.51.0`, a constant |
  | wheel | `experts4bit_qlora-0.58.1-py3-none-any.whl` | `experts4bit_qlora-0.59.0-py3-none-any.whl` | `grouped_nf4_gemm-0.51.0-py3-none-any.whl` |
  | wheel sha256 | `325fd8727b8191c8e53e45d0bc322720a090d2c5a780fa2f34e7681a9760000a`, a constant | `RDH_NEW_WHEEL_SHA256`, filled at launch from PyPI's JSON | `1bf4906dea6e577e60afb434a9431f9750a8ed47e920c9f0e48471b732586d8d`, a constant |
  | tag | `v0.58.1` -> `605d21e67958fa94d5e73fc3a95ffcb5c8eae02d`, a constant | `v0.59.0` -> `RDH_NEW_TAG_COMMIT`, filled at launch | `v0.51.0` -> `30adb1bfa76f95f9ce4a4c29734b8f36de907eca` |

  The three launch parameters travel in the manifest's command; the driver refuses a reading's run id unless
  `RDH_NEW_VERSION` is `0.59.0`, the digest is 64 hex characters and the commit 40.
- **The release proof (P235's, unchanged).** `bench/rdh/release_proof.py` is `bench/p235/release_proof.py`, byte-identical
  (sha256 `aff3fc80db8d35bbf94a9aaeed125c9d424cfe93bf16eb0e6868b6f9d03f13e0`, pinned in `bench/rdh/staged.sha256`). In
  each venv, run by that venv's python with the segments' import environment (working directory the lane directory, no
  `PYTHONPATH`), it takes the published wheel, checks its digest against PyPI's, requires every file of the wheel's
  `RECORD` on disk with an equal hash and nothing else installed but bytecode and launchers, and checks that every
  top-level name the wheel installs imports from the proven install. Bytecode: every python the runner starts uses a
  fresh empty `PYTHONPYCACHEPREFIX` and every install uses `--no-compile` (P235's lesson). On top, the runner requires
  the proof's wheel sha256 to equal the table's, and records the two tags' peeled commits from the repository and
  refuses one that differs from the table. The proof runs twice per venv: after the installs (before the fetch) and
  after the last segment, so the installed bytes are shown unchanged across the run.
- **Provenance.** `bench/rdh/provenance.py` is `bench/p235/provenance.py` with its pins renamed by substitution (the e4b
  pins become 0.58.1, or `RDH_NEW_VERSION`, with grouped-nf4-gemm 0.51.0; the vLLM pins are dropped): an install that is
  editable, from a file, a directory, git or another host is refused.
- **Refused before anything is installed or fetched:** a card other than the RTX 5090 class at compute capability 12.0;
  the image's torch other than 2.8.0+cu128; less than 120 GB of free disk or 64 GiB of host RAM; any environment variable
  named `E4B_*`, `GNF4_*` or `NF4_QLORA_*`, or `LAYER_MAJOR`, `OFFLOAD_EXPERTS`, `OFFLOAD_PIN`, `TRAIN_ARENA`,
  `TRITON_INTERPRET` (the box sets `E4B_OFFLOAD_STATS=1` itself, and `E4B_ROUTE_PLAN_REUSE` in N segments); the guard fit
  (below).
- **Environment:** P140's `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `HF_HUB_DISABLE_XET=1`,
  `TOKENIZERS_PARALLELISM=false`. `CUBLAS_WORKSPACE_CONFIG` is not set (no deterministic probe runs here).
- **Tripwire, per venv:** the release's `__version__`; grouped-nf4-gemm 0.51.0, transformers 5.18.0, bitsandbytes 0.50.2,
  torch 2.8.0+cu128, compute capability (12, 0); in `venv-N` also `moe_group` in `layer_major_step`'s signature,
  `route_plan.ENV == "E4B_ROUTE_PLAN_REUSE"`, `fast.dispatch_plan is route_plan.dispatch_plan` and `XMB_STATS` with its
  three keys. No premise test suite runs: the code is the published release, proven by its bytes.
- **The model, per segment:** P140's `_load`: `load_moe_4bit_streaming(..., torch.bfloat16, r=16, alpha=16, offload=True,
  pin=True, quant_type="nf4")`, `gradient_checkpointing_enable(use_reentrant=False)`, then `enable_fast_train(dgrad=True)`.
- **Recipe (P140's):** seq 2048, micro-batch 2 x accumulation 4, weights 1/4 each, AdamW 8-bit at lr 2e-4, seed 3407,
  r 16 / alpha 16. P140's `encode`, `micro_batches`, `pad` and `weights_of` are imported from `bench/p140/p140_box.py`.
  The plan is P140's 34-step plan, of which steps 0-13 are used, so the held-out rows are P140's.
- **One segment, in this order (`rdh_box.py --release A|N --segment k`):**
  1. the load; the pinned host-to-device ceiling (`engines/offload.py`'s `report_offload_environment`, REPORTING); the
     adapter snapshot on the host (hash recorded);
  2. **warm-up:** P140's stock forward and backward on step 0's first micro-batch, then one `layer_major_step` per arm on
     step 0's micro-batches (A; or B, C, D, E in that order: layer-major's drift guard runs at the first, XMB's split guard
     at C; its reading is recorded), a reset after each;
  3. a reset, a new AdamW 8-bit, the seeds;
  4. **the speed run:** 14 steps of four presentations each, then the stash put back and the optimizer step, as above.
     Per presentation: the arm, the position, the wall, the four losses (hex), the stagings, the peak allocated memory
     (reset before it) and the stash bytes live during it; in N segments also the change in `route_plan.STATS` and in
     `XMB_STATS`'s dispatch counters;
  5. the held-out loss: P140's 16 held-out rows, eval mode, no gradient (REPORTING);
  6. the record `seg<k>.json`: the release's version and the file it imported from, grouped-nf4-gemm's, torch's,
     transformers' and bitsandbytes' versions, the counts of patched modules, offload handles, checkpointed layers and
     fused attention modules, whether `engines.hybrid_train` was imported, and every presentation.
  A raise ends the segment's measurement; it is recorded with its type, and the runner goes on to the next segment.
- **A reset** is P140's: adapters restored from the snapshot, gradients `None`, every offloaded layer evicted, garbage
  collected, the allocator cache emptied, the peak counter reset, the seeds reset.

## The rule (`bench/rdh/rdh_reduce.py`)

For arm X and half h, `M_X,h` is the median of X's timed walls (steps 2-13) pooled over half h's two segments of its
release (A: 2 x 12 x 4 = 96 walls; B, C, D, E: 2 x 12 = 24 each). `m_X,k` is the median of X's timed walls in segment k.

**1. VOID, the whole reading** (a spare id), on the first that holds:
- a segment record is missing or unreadable (a deadline skip included), or a segment raised;
- a segment's release is not its kind's (`0.58.1` in A segments, `RDH_NEW_VERSION` in N segments), or its import came
  from outside its venv; grouped-nf4-gemm, torch, transformers or bitsandbytes differ between the venvs or from the pins;
- any release proof, before or after the segments, missing, refused, or not `pycache_fresh` (the runner refuses first;
  the reducer checks the files);
- `enable_fast_train` patched other than 48 modules, other than 48 offload handles, or other than 48 layers on e4b's
  reentrant checkpoint, in any segment; the number of attention modules `enable_fast_train` fused (P129's fused q/k/v,
  on by default in both releases, `TRAIN_QKV_STATS["fused"]`) not the same in every segment;
- a segment's speed run has other than 14 steps of four presentations, or a presentation's arm or position is not the
  registered order;
- stagings: a speed run's first presentation other than 96, or any later presentation other than 95;
- **the binding (N segments, every presentation):** `route_plan.STATS`' change exactly RPX's table: B `built` 384,
  `recorded` 0, `reused` 0, `checks` 0; E 192, 192, 192, 1; C 96, 0, 0, 0; D 48, 48, 48, 1; `fresh`, `shape_fallback` and
  `mismatches` 0; `XMB_STATS` 96 dispatches over 384 micro-batch passes at C and D, none at B and E;
- step 0's four per-micro-batch losses not bit-identical between B and E, or between C and D (each pair runs at the same
  parameters, and route-plan reuse does not touch the forward's values: RPX's VOID term), within any N segment;
- the adapter snapshot hash differing between two segments of the same release.

A reading none of these holds for is **VALID**; its speed is then read by rules 2 and 3.

**HARNESS_ERROR** is the launcher's outcome for a run that ends without the reducer's verdict file; it is not a reducer
verdict.

**2. Self-pairs** (the drift bound): `m_A,4 / m_A,1`, `m_A,7 / m_A,6`, and for X in B, C, D, E `m_X,3 / m_X,2` and
`m_X,8 / m_X,5`, all ten inside **[0.97, 1.03]**. Outside, Q1 to Q4 are **UNTESTED (self-pairs)** and a spare id may be
used; never a wider band.

**3. The cross-release ratios:** `S_X,h = M_A,h / M_X,h` for X in B, C, D, E and h in 1, 2 (above 1: X's step is
faster than A's). Each X is read twice:
- **Direction** (the ±3 % band, the drift bound above): **SAME** iff both `S_X,h` are in [0.97, 1.03]; **FASTER** iff both
  are above 1.03; **SLOWER** iff both are below 0.97; **INCONCLUSIVE** otherwise.
- **Band** (the prediction): **IN_BAND** iff both `S_X,h` are inside X's band below; **ABOVE** or **BELOW** iff both are
  outside it on the same side; **SPLIT** otherwise.

## Predictions (written before any data)

**Q1, B against A (the upgrade at defaults; STRICT).** No speedup is expected (above: a few host operations per MoE call;
HTG measured memory, not speed, on another path). B's band is [0.97, 1.03], so its Band and its Direction read the same:
**predicted SAME (IN_BAND)**. A SLOWER reading is a finding: upgrading costs time at defaults on this configuration.

**Q2 to Q4, the levers against 0.58.1 (STRICT on Direction; the Band is the prediction).** Each band is set from earlier
readings of the same lever on this configuration and card, on walls like this one, widened by the ±3 % drift bound on
each side. No box of RDH's informs them.

| X | band for `S_X,h` | from | predicted |
|---|---|---|---|
| C (`moe_group=4`) | **[1.281, 1.469]** | XMB's reading S_4 = 1.3211 (`xmb-5090-2`, `bench/xmb/RESULTS-xmb.md`; a wall that includes the optimizer step) and RPX's S_X4 = 1.4252 / 1.4261 (`rpx-5090-1`, `bench/rpx/RESULTS-rpx.md`); [1.3211 x 0.97, 1.4261 x 1.03] | FASTER, IN_BAND |
| D (`moe_group=4`, reuse on) | **[1.374, 1.836]** | top: RPX's S_both = 1.7825 (`rpx-5090-1`) x 1.03. Bottom: no box ran both levers on a fast host, so it is derived: XMB's S_4 = 1.3211 with RPR's smallest gain at `moe_group=1`, S_L = 1.0809 (`rpr-5090-3`, flag-off step 1.6896 s, `bench/rpr/RESULTS-rpr.md`) and RPX's smaller retention rho = 0.6833 (`d_1 = 1.6896 x (1 - 1/1.0809) = 0.1265 s`, `d_4 = 0.0864 s`, `T_4off = 1.6896 / 1.3211 = 1.2789 s`, `T_4on = 1.1925 s`, S = 1.4168), x 0.97 | FASTER, IN_BAND |
| E (reuse on) | **[1.048, 1.297]** | RPR's S_L readings 1.0809, 1.2327 and 1.2590 (`rpr-5090-3`, `-2`, `-1`: the first two read P2 UNTESTED on their self-pairs and the last is void for citation; each is still a reading of this lever's step ratio) and RPX's S_R1 = 1.2399 / 1.2473; [1.0809 x 0.97, 1.2590 x 1.03] | FASTER, IN_BAND |

XMB's and RPR's walls include the optimizer step and RPX's and RDH's do not, so a ratio borrowed from XMB or RPR reads a
little low against this wall; the ±3 % widening is the drift bound, not an allowance for that. The bands are wide because
the levers' gains depend on the host: RPR's gain at `moe_group=1` ran from 1.08 on a host
whose flag-off step took 1.69 s to 1.26 on one at 2.82 s. A reading outside a band is a result about this host, recorded
as ABOVE or BELOW, and never widens a band.

**REPORTING, each per half and for both halves together:**
- the within-release ratios inside N segments, paired inside a step: `median_s(B(s) / X(s))` for X in C, D, E and
  `median_s(C(s) / D(s))`, beside RPX's 1.4252, 1.7708, 1.2399 (its `1off` over `4off`, `4on`, `1on`) and 1.2383 (`4off`
  over `4on`);
- every segment's and every arm's median wall, the ten self-pairs, and the half-to-half ratio of each `M_X,h`;
- **B against A from first positions only:** `S_B` recomputed from the walls at position 1 of each step (each follows
  the optimizer step in both releases), since inside an N segment B can follow a `moe_group=4` presentation and A only
  ever follows A;
- **peak memory:** each arm's largest timed peak, with and without the stash, and B's minus A's in MiB (no prediction:
  the token gather is not on this path, above, and HTG's 64 MiB does not apply); C's, D's and E's beside RPX's;
- **held-out loss:** each segment's, after its 14 steps from the snapshot: A's trajectory in A segments and B's in N
  segments (above), read as release against release at defaults;
- the adapter snapshot hash across the releases (expected equal: the load seeds the same generator before the same
  adapter construction; not required), and XMB's split-guard reading at C in each N segment (its `max_rel_diff`, against
  XMB's warning line of 1e-2);
- step 0's losses: A's against B's bits (equal is possible: same snapshot seed, same forward at `moe_group=1`; not
  required), and C's against B's (not equal: XMB's N1). The VOID term on B against E and C against D at step 0 was
  registered by RPX with `CUBLAS_WORKSPACE_CONFIG=:4096:8` set; RDH leaves it unset. Layer-major's own drift guard
  already requires a bit-repeatable forward on this stack, so the term is expected to hold without it;
- per segment: the load time, the pinned host-to-device ceiling, whether `engines.hybrid_train` was imported (expected
  not), the host forensics.

**How likely each outcome is, as this lane's author judges it before the run:** the reading VALID with its self-pairs
inside 65 %, UNTESTED (self-pairs) 25 %, VOID 10 %. Given a VALID reading: Q1 SAME 85 %, SLOWER 5 %, FASTER 5 %, INCONCLUSIVE 5 %; Q2 FASTER 97 %,
IN_BAND 70 %; Q3 FASTER 97 %, IN_BAND 70 %; Q4 FASTER 80 %, IN_BAND 65 %.

| verdict | licenses | does not license |
|---|---|---|
| reading VOID | nothing; a spare id | any ratio |
| HARNESS_ERROR (the launcher's) | nothing; a spare id | any ratio |
| UNTESTED (self-pairs) | nothing about speed; the self-pairs reported; a spare id | any ratio |
| Q1 SAME | on this configuration, card and host, upgrading from 0.58.1 to 0.59.0 with every default kept changes the layer-major step's time by no more than the ±3 % drift bound, `S_B` as measured | a smaller difference; other recipes, the stock loop or `TRAIN_ARENA`; memory |
| Q1 FASTER / SLOWER | 0.59.0 at defaults is faster / slower than 0.58.1 on this step by `S_B` as measured | a cause among the changes listed above |
| Q1 INCONCLUSIVE | `S_B` stated, no direction | |
| Q2-Q4 FASTER | upgrading to 0.59.0 and turning the lever(s) on makes this step faster than 0.58.1's by `S_X` as measured, on this host | a default; other hosts (the gains are host-dependent) |
| Q2-Q4 SAME / SLOWER / INCONCLUSIVE | `S_X` stated with the direction read; SAME or SLOWER is a finding against the lever's own lane, posted on its issue | |
| Band IN_BAND | the reading agrees with the lever's earlier readings | a narrower band |
| Band ABOVE / BELOW / SPLIT | the reading stated against the band, with this host's forensics | a re-run to move it |

## Consequence, registered now

- **A VALID reading:** a RESULTS file, and in the same pull request a release head-to-head row in `docs/REPRODUCE.md`'s
  release-day table, quoting Q1's verdict with `S_B` and each lever's `S_X` with its Direction and Band, as measured on
  this host. No claim row and no default change.
- **Q1 SLOWER:** an issue asking which change costs the time, before the release notes say anything about speed.
- **Q2-Q4 SLOWER or SAME:** a note on the lever's issue (#2245, #2247, #2252).
- **VOID or UNTESTED (self-pairs):** a spare id. Two consecutive VOID or HARNESS_ERROR results stop the lane until an
  amendment simplifies the kit.

**Launch:** after 0.59.0 is on PyPI, from the lane head on `registration/rdh` with current `main` merged in. Before the
launch, the maintainer lists `git diff 2dfb396a81c962d8bec0f9bf58283f2b14a70688 <the v0.59.0 tag commit> --
experts4bit_qlora/`; if it touches a file the step reaches (the list in "What differs between the releases on this path"),
a dated amendment names those changes before the run. The predictions and bars do not move.

**The package-tree rule** (AGENTS.md section 10) voids a run whose installed package code differs from what merges. RDH
installs no package code from the lane head: it measures the two published wheels, proven by their bytes, as P235 did.
So a package change landing on `main` before the lane's pull request merges does not void this run. No result is cited
until the lane's pull request is on `main` with green CI.

## Runs, cost and the guards

- **Run ids:** `rdh-5090-1` is the reading; `rdh-5090-2` and `rdh-5090-3` are spares, under the flicker rule (an id
  refused before the create, or refused by the box before any measurement, is consumed and is not an attempt).
- **Box:** one RTX 5090, compute capability 12.0, at most **1.00 USD/h** including storage, on a verified/secure host,
  vast machines **56838** and **34917** excluded (`bench/rpr/RPR-PREREG-AMENDMENT-1.md`), at least 120 GB free disk and
  64 GiB host RAM.
- **Wallclock:** cap **2.5 h**. Expected about 1 hour: two venvs and their proofs, the 61.1 GB fetch, then eight segments
  of a load (35-76 s in earlier kits), a warm-up and 56 presentations at about 1.2 to 3.6 s, then the closing proofs.
- **The guard fit** (`bench/common/README.md`, "Guard fit"), before the first install: the installs, proofs, tripwires,
  self-tests and the fetch (**3,000 s**: two venvs at 600 s each, four proofs, and 61.1 GB at 40 MB/s, 1,528 s), the
  eight segments (**3,000 s**: 375 s each, against an estimate of 310 s on the slowest 5090 host seen, RPX's), and the
  600 s reserve: FIT = 6,600 s, x 1.25 = 8,250 s, and with a 300 s boot (300 + 6,600) x 1.25 = 8,625 s <= the 2.5 h
  guard (9,000 s). Each segment is also gated (`can_run 450`) and alarmed (900 s); a skipped segment makes the reading
  VOID.
- **Worst case: 3.82 USD**, which is 2.5 h x 1.00 USD/h plus 66 GB x 0.02 USD/GB (the checkpoint and two venvs'
  packages), inside the issue's proposed ceiling of 6 USD.
- **Before any box:** the kit's CPU tests (the real box script and reducer on a tiny model with stand-in kernels; the
  venv install and both proofs rehearsed against published wheels) and the launcher's `--validate` on the filled
  manifest. No GPU pre-flight is registered.
