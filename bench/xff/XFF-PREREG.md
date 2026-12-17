# XFF: do grouped MoE dispatch's route flips, and the fp32 router's removal of them, carry beyond Qwen3-30B-A3B? (registered before any run)

Registered 2026-12-17 against experts4bit-qlora `49cd7115893210ebdc9d8d8dd6581c940236a7c3` (`main`, which holds XMB's change
#2246, lane FRL's switch and lane XFR's kit and results), with grouped-nf4-gemm pinned at
`30adb1bfa76f95f9ce4a4c29734b8f36de907eca` (0.51.0, the kernel commit e4b's CI installs).

- **Lane: XFF** (XFR's measurement on other families), named at registration. It has no P-number.
- **Issue: #2275.** It is the work item, and it authorizes no run. Each box needs an owner line on the issue that names the
  box class and a spend ceiling.
- This text is frozen at the commit that adds it, which is pushed alone on `registration/xff`, before any kit and before any
  measurement. A change after that is a dated amendment in a sibling file, written before the run it affects.
- **No package code changes and no default moves.** The dispatch is `layer_major_step(..., moe_group=g)` as `main` ships it;
  the fp32 router is lane FRL's bench switch, `bench/frl/frl_router.py`, imported unchanged; the box's measuring helpers are
  lane XFR's, `bench/xfr/xfr_box.py`, imported unchanged. This lane measures code already on `main`, so its one pull request
  (this registration, the kit, the receipts and the results) is opened after its runs (`AGENTS.md` section 10).

## The question

Lane XFR (#2255, `bench/xfr/RESULTS-xfr.md`) read, on Qwen3-30B-A3B at step 0 of P140's fixture on one RTX 5090:
grouping four micro-batches into one MoE dispatch changed 3,387 of 36,768 routing decisions under the stock bf16 router and
168 under FRL's fp32 router (r = 0.0496, P2 HELD); 439 local flips (the router alone, replayed on the same inputs at
another row count) under bf16 and none under fp32; exact bf16 ties in 9.48% of decisions and none under fp32; the step-0
loss gap at `g = 4` 0.009420 under bf16 and 0.001637 under fp32.

For each other family that `layer_major_step(moe_group > 1)` supports, on its own box, at step 0 of the same fixture:

- how many routing decisions does grouping (`g` = 2, 4) change against the stock dispatch (`g` = 1) under the bf16 router;
- does the fp32 router remove most of them (XFR's P2, by its rule), all of them (XFR's P5), and the loss gap with them;
- how often are the bf16 router's top-k boundaries exact ties.

What is not asked: Qwen3-30B-A3B (XFR's); any other card, recipe, step or `g`; training quality; speed; a default; why a
given flip happened.

## The families

| family | model @ revision | class | layers | experts, top-k | `norm_topk_prob` | weights the stock router hands on |
|---|---|---|---|---|---|---|
| `olmoe` | `allenai/OLMoE-1B-7B-0924-Instruct` @ `7f1c97f440f06ce36705e4f2b843edb5925f4498` | `OlmoeForCausalLM` | 16 | 64, 8 | off | bf16 |
| `mixtral` | `mistralai/Mixtral-8x7B-Instruct-v0.1` @ `eba92302a2861cdc0098cc54bc9f17cb2c47eb61` | `MixtralForCausalLM` | 32 | 8, 2 | (renormalised over the 2) | fp32 |

The revisions, layer counts, expert counts, top-k and router classes are lanes RFM's and HTG's (`bench/rfm/rfm_family.py`,
the repository's pins); lane RPF (#2258) ran both on this lane's path.

**Qwen3.6-35B-A3B is dropped.** Its class, `Qwen3_5MoeForCausalLM`, is in neither `layer_major.SUPPORTED` nor
`XMB_SUPPORTED` (`experts4bit_qlora/engines/layer_major.py` 79, 83), so `layer_major_step` refuses it by name (`_refuse`,
120-125) at `g = 1` already, before any grouping. Its decoder also differs from the three supported ones: 30 Gated
DeltaNet linear-attention layers and a shared expert beside the routed experts (`bench/rfm/RFM-PREREG-AMENDMENT-4.md`
61-63). Supporting it is a package change, outside this lane. It is the family with the most exact bf16 ties (19.92% in FRL), so its absence
is the lane's largest gap.

## What exists today (read from source at `49cd7115`; transformers 5.18.0)

- **The routers.** Each decoder layer holds its MoE block as `self.mlp` (`modeling_olmoe.py` 370, `modeling_mixtral.py`
  348) and calls it (401, 374), and each block calls `self.gate(...)` as a module (`modeling_olmoe.py` 358, `modeling_mixtral.py` 127), so an
  instance-level `forward` on the gate replaces its computation and a forward hook on it sees every call.
  - `OlmoeTopKRouter.forward` (`modeling_olmoe.py` 337-346): `router_logits = F.linear(hidden_states, self.weight)` in the
    input's dtype (339), an fp32 softmax over the 64 (340), `torch.topk` of 8 on the probabilities (341), no
    renormalisation (`norm_topk_prob` is off in the checkpoint's config, 342-343), and the 8 probabilities cast to the
    logits' dtype (344). Every one of the 64 logits enters the fp32 probabilities through the softmax's denominator; the
    handed-on bf16 weights move when a probability crosses a bf16 rounding point.
  - `MixtralTopKRouter.forward` (`modeling_mixtral.py` 104-111): the logits as above (106), an fp32 softmax over the 8
    (107), `torch.topk` of 2 (108), renormalised over the 2 (109), and **no cast**: the weights are handed on in fp32 under
    either router. In exact arithmetic only the two selected logits' difference enters them; in fp32 the two
    probabilities are each rounded after a division by a sum over all 8 logits, so a change in any of the 8 can move the
    weights by a last bit.
- **The combine** (`experts4bit_qlora/engines/fast.py`, `fused_experts_train_forward`): the routing weights are upcast to
  fp32 (856) and the combine sums each token's weighted expert outputs in fp32 before casting to the input's dtype
  (`_ScatterCombine`, 858; its forward at 475-481). So on OLMoE a weight reaches the combine with bf16's 8 bits; on Mixtral with
  fp32's 24.
- **The grouped dispatch** (`experts4bit_qlora/engines/layer_major.py`), as XFR's registration reads it (unchanged since):
  `_xmb_unit` (261-293) runs the block once over a group's rows concatenated in micro-batch order (287); a model's first step
  at `g = 1`, and its first at `g > 1` outside `_XMB_VERIFIED`, run the stock forward of every micro-batch plus one repeat
  (368-373), require the layer-major losses at `g = 1`, or the split at one micro-batch per group, to be `torch.equal` to it
  (`LayerMajorDriftError`, 388), and record the grouped losses' difference in `XMB_STATS["guard"]` (396-399). The backward is
  one `sum(w * loss).backward()` (409); under `enable_fast_train` every decoder layer runs e4b's reentrant checkpoint, so
  each gate is called once per dispatch in the forward and once more in the recompute. The refusals at `g > 1` (`_refuse_xmb`,
  209-233) look at the class, dense offload, the expert block and hooks on the layer or its block, not at the gate.
  `MixtralForCausalLM` and `OlmoeForCausalLM` are in `XMB_SUPPORTED` (83); `tests/test_layer_major_xmb.py` checks the split
  on both families (492-497).
- **This path ran on both families at full size** (lane RPF, `bench/rpf/RESULTS-rpf.md`): P140's load
  (`load_moe_4bit_streaming(offload=True, pin=True)`), `enable_fast_train(dgrad=True)` and `layer_major_step` on RTX 5090
  boxes, 16 and 32 layers patched, offloaded and on e4b's reentrant checkpoint, the drift guard passed. Nothing has run
  `moe_group > 1` on either at full size.
- **The fp32 router** (`bench/frl/frl_router.py`): `apply(model, variant)` (169-180) refuses unless no gradient
  checkpointing is on and no router carries a hook (`_check_order`, 90-100), probes the stock routers' output dtypes on a
  local generator (`probe`, 102-118), and under `fp32` rebinds each `layer.mlp.gate.forward` to a frozen fp32 copy of the
  router, the family's own class, its weight the bf16 weight upcast exactly; the routing weights are cast to the probe's
  dtype (`_rebound`, 133-147): bf16 on OLMoE, fp32 on Mixtral (FRL's receipts read both). `router_evidence` (182-201) and
  `set_tf32_off` (209-213) as XFR uses them. FRL ran this switch on both families (`frl-olmoe-5090-1`,
  `frl-mixtral-l40s-1`).
- **XFR's box helpers** (`bench/xfr/xfr_box.py`, imported unchanged): `load` (77-110: P140's load with FRL's switch between
  the load and gradient checkpointing, then `enable_fast_train(dgrad=True)`), `reset` (113-135), `Recorder` (143-174),
  `canon` (177-181), `compare` (184-192), `recorded_pass` (203-222), `replay` (225-239), `boundary` (242-246: the k-th and
  (k+1)-th largest logits, k the router's own top-k) and `warmup` (249-277). None reads a family; `load` reads no class.
- **XFR's counting and FRL's rule** (`bench/xfr/xfr_reduce.py`; `bench/frl/frl_reduce.py` `p1`, 207-222): with
  `p = n_f / (n_f + n_b)` and its exact (Clopper-Pearson) 95% interval read as `r = p / (1 - p)`, HELD if `r`'s upper bound
  is below 0.5, FALSIFIED if its lower bound is above 0.5, UNTESTED otherwise or when `n_b < 200` (RFM's floor), applied by
  XFR to accumulated flips. FRL's margin in bf16 ulps (`margin_ulps`, 276-281) and its bins (`ULP_BINS`, 67).

**What the earlier lanes measured on these families** (receipts on `main`; FRL's are local and accumulated flips from a
perturbed router input, the expert dtype, over 2,048 tokens for OLMoE and 4,096 for Mixtral, not from grouping):

| | Qwen3-30B-A3B (RTX 5090) | OLMoE (RTX 5090) | Mixtral (L40S) |
|---|---|---|---|
| FRL: exact bf16 ties, share of decisions | 9.29% | 1.55% | 0.23% |
| FRL: local flips, bf16 / fp32 router (share) | 2.24% / 1.26% | 1.25% / 1.23% | 0.23% / 0.22% |
| FRL: accumulated flips, bf16 / fp32 router (share) | 13.6% / 12.2% | 5.30% / 5.22% | 1.42% / 1.40% |
| FRL: bf16 local flips more than one ulp from a tie | 8 of 2,157 | 100 of 383 | 83 of 286 |
| XFR (grouping, `g = 4`): accumulated flips, bf16 / fp32 | 9.21% / 0.46% | | |

## Mechanism, and what differs from Qwen3-30B-A3B

XFR's registration names four channels by which grouping can change a decision: (1) the router GEMM's rounding at another
row count, (2) the top-k kernel on exact ties, (3) the residual stream seeded by a changed routing weight or set, and
(4) the residual stream seeded by the experts. XFR's counts: no expert seed, no top-k-only flip, no local flip under fp32,
every fp32 flip on a row whose router input had already moved, every seed a router seed, and in the replay at `g = 4` the
fp32 router's logits changed bytes on 448 rows at every layer while its handed-on weights changed on 4 rows over all 48
layers (8,892 under bf16). XFR licenses no mechanism; **what follows is the author's hypothesis**, used only to set the
predictions: under fp32 what is left is channel 3, rare on Qwen3 because a last-bit change in an fp32 logit seldom moves a
weight handed on in bf16.

- **OLMoE.** Channels 1 and 2 should behave as on Qwen3, with fewer ties (1.55%). Channel 3 under **bf16** should be at
  least as wide as Qwen3's: with no renormalisation, a change in any of the 64 bf16 logits moves every fp32 probability
  through the softmax's denominator, and a change in a selected one moves its probability by about a bf16 step. Under
  **fp32** the weights are still cast to bf16 and move only when an fp32 probability crosses a bf16 rounding point, as on
  Qwen3. With a perturbed input, FRL read the fp32 router flipping about as many decisions as the bf16 one on OLMoE (5.22%
  against 5.30% accumulated; many of OLMoE's flips sit beyond one ulp, a reading aid FRL licenses nothing on). So the fp32
  router should remove most of grouping's flips by seeding fewer sequences, as on Qwen3, but not all.
- **Mixtral.** Channels 1 and 2 have little to act on (0.23% ties, top-2 of 8 with wide margins). Channel 3 should be
  **at least as wide under fp32 as under bf16**: the weights are handed on in fp32 under either router and the combine reads
  them at full precision, so a last-bit change in the weights can move the combine's bf16 output. Under bf16 the weights
  move when one of the row's 8 bf16 logits changes; under fp32 on almost any last-bit change of its fp32 logits, which on
  Qwen3 changed on every row of a micro-batch whose GEMM changed. The fp32 router may therefore seed the stream as often as
  the bf16 one or more, and then remove only the local flips. FRL's step stage on Mixtral (a larger fp32 gap than bf16 on the L40S) points the same
  way, though it measured another divergence.

## The measurement

XFR's, per family, with only the substitutions below.

**Stack (XFR's):** e4b at the launch commit; grouped-nf4-gemm `30adb1bf`; torch 2.8.0+cu128 (the image's), transformers
5.18.0, bitsandbytes 0.50.2, `huggingface_hub>=0.23,<2`; the family's model at the revision above; P140's data slice (alpaca
`train[:400]`, sha256 `68e3d31c194ebd8fee4330808a46642f443aecf4e16b78e5eb39fd21b16079c5`), staged from the controller and
checked on the box. Every e4b and grouped-nf4-gemm lever at its default (XFR's environment refusal), TF32 off and matmul
precision `highest` (`set_tf32_off`, at start; recorded at start and at the receipt).

**The fixture:** step 0 of XMB's plan by P140's own functions (`bench/p140/p140_box.py`: `encode` 37, `micro_batches` 51,
`pad` 62, `weights_of` 76), XFR's call (`micro_batches(rows[:336], 34)[0]`), with the family's pinned tokenizer: four
right-padded micro-batches of 2 rows. Counted on the controller from the staged slice with each pinned tokenizer under
transformers 5.18.0 before any run (the same count gives XFR's 766 for Qwen3-30B-A3B), from the tokenizer files at the
pinned revisions (`tokenizer.json` sha256 `b1fb1517c84c6d516ff43adcebe7a1986ce7ed3e2533dc2c22b40337d2d24167` for OLMoE,
`11c08db21487c885d8c792180f0be237f6a261b89a46f128a6a80a3aa4bd1720` for Mixtral); the box counts again and must agree.

| family | positions per micro-batch | row lengths | real tokens | decisions `D` (layers x real tokens) | `g = 2` dispatch rows | `g = 4` |
|---|---|---|---|---|---|---|
| `olmoe` | 128, 192, 350, 508 (1,178) | (64, 30), (86, 96), (175, 32), (74, 254) | **811** | 16 x 811 = **12,976** | 320, 858 | 1,178 |
| `mixtral` | 136, 206, 358, 532 (1,232) | (68, 32), (94, 103), (179, 35), (84, 266) | **861** | 32 x 861 = **27,552** | 342, 890 | 1,232 |

The 8 rows are the 8 **sequences**.

**Before the processes** the runner refuses an off-pin stack and runs the tests of the change it measures on the card
(`tests/test_layer_major_xmb.py`, `test_layer_major.py`, `test_offload_hold.py`: 72 passed, none skipped), as XFR's did.

**Two processes on one box, in this order: `bf16`, then `fp32`.** Each process is XFR's (its "The measurement", steps 1 to
5), with these substitutions:
1. **the load** is XFR's `load` with the family's checkpoint; after it the process refuses unless the model's class is the
   family's, and on Mixtral unless `router_jitter_noise` is 0 (lane RPF's checks; `_refuse`, `layer_major.py` 130-134,
   refuses jitter in training too). The process then re-hashes the files it ran (its own script, the family table, XFR's
   box, FRL's switch, P140's box) into the switch's `copies`, since XFR's `load` hashes only its own three.
   `enable_fast_train(model, dgrad=True)` must patch `n` modules, leave `n` offload handles and route `n` layers through e4b's reentrant checkpoint, `n` the
   family's layers;
2. **the warm-up** (`g` = 1, 2, 4, the model removed from `_XMB_VERIFIED` before `g = 4`), **the recorded passes** G1a, G2,
   G4, G1b, and **the replay** R1, R2, R4 are XFR's, by XFR's functions, unchanged: the kept calls under `no_grad`, the
   recompute calls counted, the per-layer rows in micro-batch order, the comparisons on the device; for G1a its router inputs
   and its k-th and (k+1)-th largest logits, k the router's own top-k (8 on OLMoE, 2 on Mixtral);
3. the receipt also carries the family block: the family's name and model, the snapshot's revision, the loaded class, the
   decoder layers, the router's expert count and top-k, the hidden width and the router's class.

**The reducer** is `bench/xff/xff_reduce.py`, re-typed from `bench/xfr/xfr_reduce.py` with named substitutions: the
family's layers, top-k, positions, row lengths, real tokens and revision from the family table; the dispatch and
micro-batch counts derived from the layers; the family's handed-on weights dtype under both routers; the records
`xff_bf16.json` and `xff_fp32.json`; XFR's P1 and P4 (which read XMB's Qwen3 bytes) replaced by this document's P1 and P4.
Everything else, the binding checks, the repeats, the replay, the counts, the seeds and P2's and P5's rules, is XFR's, and
`frl_reduce.p1`, `margin_ulps` and `ULP_BINS` are imported unchanged.

After every `layer_major_step` call: XFR's `reset`.

## Definitions (per family; over its layers and its real tokens)

XFR's, with `D` the family's: **a decision** is one real token's top-k set at one layer; **a flip** a decision whose sorted
top-k indices differ between two passes; **accumulated flips `A_v,g`** pass G`g` against G1a under router `v`; **local flips
`L_v,g`** replay R`g` against R1; **margin** G1a's own k-th and (k+1)-th largest logits in bf16 ulps by FRL's `margin_ulps`,
in FRL's bins, an **exact tie** a margin of zero in the logits; **changed rows**, **top-k-only flips** and **seeds** (router
or expert) as XFR defines them; **the tie share** the exact ties in G1a over `D`; **the loss gap `gap_v,g`** the warm-up
guard's `max_rel_diff` at `g` under router `v`.

## Binding checks (per process; a failure VOIDs that process's readings unless said otherwise)

XFR's, with the family's numbers:

- The receipt exists and reads; the pins, the family's model revision, the card (RTX 5090, compute capability 12.0), the
  family's fixture (the positions, row lengths and real tokens above) and the variant are the registered ones; TF32 off at
  start and at the receipt. The family block names the family's model, revision, class, layers, experts, top-k, hidden width
  and router class.
- `n` patched modules, `n` offload handles, `n` layers on e4b's reentrant checkpoint; every pass started from the snapshot.
- **The switch took.** Under `fp32`: every layer's gate is rebound and served calls; its logits are fp32 only; fewer than 1%
  of every layer's logits are exactly bf16 values (FRL's bar); the copy's weight equals the bf16 weight upcast bit for bit;
  the weights handed on have the probe's dtype, which must be the family's (bf16 on OLMoE, fp32 on Mixtral). Under `bf16`:
  no gate is rebound, the recorded logits are bf16, and the weights handed on have the family's dtype.
- **The passes ran as registered:** every layer's gate made `ceil(4/g)` kept and `ceil(4/g)` recompute calls in each pass,
  the kept calls covering the fixture's rows (1,178 on OLMoE, 1,232 on Mixtral); `XMB_STATS` counted 0 dispatches in G1a and
  G1b, `4n` in G2 and `2n` in G4, and `8n` micro-batches in each of G2 and G4 (OLMoE: 64, 32, 128; Mixtral: 128, 64, 256); in
  every pass the router input at layer 0 equals G1a's on every row.
- **Repeats** (a failure makes P2, P4 and P5 UNTESTED for that box; P1 and P3 are reported with it flagged): G1a's losses
  repeat the warm-up's `g = 1` losses, and G1b repeats G1a (every layer's sets, top-k order, logits, weights and inputs, and
  the four losses), byte for byte; G2's and G4's losses repeat the warm-up's `g = 2` and `g = 4` grouped losses byte for
  byte.
- **The replay binds** (else P3 and P5 are VOID for that process): R1 repeats G1a's logits, weights, sets and top-k order
  byte for byte at every layer; at layer 0, where every pass reads the same input, R2 and R4 repeat G2's and G4's logits,
  weights and sets byte for byte.

## Predictions (written before any data), per family

Each box is read alone. The probabilities are the author's, from the earlier lanes' readings above.

| id | prediction | verdict rule |
|---|---|---|
| **P0** | Identity, per router: `g = 1` is byte-identical to that router's own stock forward, and the split is exact at `g` = 2 and 4. About 90% for each router on each family (the split has not run at full size on either). | XFR's: from the warm-up. **HELD** if its three calls ran without a raise; **FALSIFIED** if one raised `LayerMajorDriftError`; VOID on `LayerMajorNotReproducibleError`, another raise, or a process that does not bind. |
| **P1** | Under bf16, grouping flips some routes: `A_b,4 > 0` and `A_b,2 > 0`, about 95% on each. **The bf16 flip fraction `A_b,4 / D`:** OLMoE about 3% (about 390 of 12,976), band 0.5% to 10%; Mixtral about 1% (about 280 of 27,552), band 0.2% to 4%. `A_b,4` at least 200 (P2's floor): OLMoE about 70%, Mixtral about 55%. `A_b,2` within a factor of two of `A_b,4`, about 70% on each. | **REPORTED**: `A_b,2`, `A_b,4` and `A_b,4 / D`, by layer, by sequence and by margin bin; seeds; `gap_b,2`, `gap_b,4`. No verdict. |
| **P2** | Under fp32, grouping's **accumulated** flips at `g = 4`, `r = A_f,4 / A_b,4`. **OLMoE:** about 0.2, band 0 to 0.7; HELD about 40%, FALSIFIED about 10%, UNTESTED about 50%. **Mixtral:** about 0.9, band 0.5 to 1.5; HELD about 2%, FALSIFIED about 35%, UNTESTED about 63%. The UNTESTED odds are P1's floor odds times P0 under both routers and the repeats (about 0.7 x 0.81 x 0.95 on OLMoE, 0.55 x 0.81 x 0.95 on Mixtral): **on Mixtral an UNTESTED is the likelier outcome**, since a predicted 1% of 27,552 decisions sits near the floor. | **XFR's P2 rule, unchanged** (`frl_reduce.p1(n_f = A_f,4, n_b = A_b,4)`): HELD if `r`'s exact 95% upper bound is below 0.5, FALSIFIED if its lower bound is above 0.5, UNTESTED otherwise or when `A_b,4 < 200`. UNTESTED also when P0 is not HELD under either router or a repeat check fails in either process; VOID if either process does not bind. `g = 2` read by the same rule and REPORTED, with the per-sequence counts and `L` beside `A`. |
| **P3** | Local flips and ties. `L_f,4 = 0`, about 70% on each; `L_f,4 <= L_b,4`, about 90%. **The tie share** under bf16: OLMoE about 1.5%, Mixtral about 0.25%; under fp32 zero, about 90% on each. Changed-weight rows under fp32 in the replay (R4 against R1, the router alone), summed over the layers, fewer than under bf16 on OLMoE (about 75%) and more on Mixtral (about 65%); the same count for the passes (G4 against G1a) is reported without a prediction. Expert seeds at `g = 4`: none under either router, about 60% on each. | **REPORTED**: `L_v,g`, the tie shares, changed logit, weight and input rows, top-k-only flips, margins, seeds, per layer; G4 against G2 by micro-batch. |
| **P4** | **The loss-gap reduction:** the fp32 router shrinks the `g = 4` loss gap by at least a fifth, `gap_f,4 <= 0.8 x gap_b,4`, on the same box. OLMoE: ratio about 0.3; HELD about 50%, FALSIFIED about 20%, UNTESTED about 30%. Mixtral: ratio about 1.0; HELD about 15%, FALSIFIED about 55%, UNTESTED about 30% on each (P0 under both routers, the repeats and `gap_b,4` at least 1e-4 together about 0.7). | **HELD** if `gap_f,4 <= 0.8 x gap_b,4`, FALSIFIED if not. UNTESTED if `gap_b,4 < 1e-4`, if P0 is not HELD under either router, or a repeat check fails in either process; VOID if either process does not bind. `gap_f,2`, `gap_b,2` and `gap_f,4 / gap_b,4` REPORTED. |
| **P5** | Invariance: under fp32, grouping changes no decision at all (`A_f,2 = A_f,4 = L_f,2 = L_f,4 = 0`). OLMoE about 15%, Mixtral about 3%. | XFR's: **HELD** if all four are zero, FALSIFIED if any is not. No floor. UNTESTED if P0 is not HELD under fp32 or a repeat check fails in the fp32 process; VOID if the fp32 process or its replay does not bind. |

**The lane's answer, per family:** P2's verdict (does the fp32 router remove most of grouping's route flips there), with P5
beside it, and P4 (the loss gap) read separately. No verdict is combined across families: each says whether XFR's reading
carries to that family. P0, P1 and P3 are read separately.

### Where the numbers come from

- **P2's bar, 0.5, its floor, 200, and its interval** are XFR's P2 rule (FRL's P1 rule moved to accumulated flips), by
  import, unchanged. XFR's caution holds: accumulated flips cluster in a perturbed sequence, so the interval is narrower than
  the evidence, and the per-sequence counts are reported beside it.
- **P1's points** scale FRL's accumulated bf16 shares by XFR's ratio on Qwen3-30B-A3B (grouping's 9.21% against FRL's
  13.6%, about 0.68): OLMoE 5.30% x 0.68, about 3.6%, taken down to 3% for the shorter stack; Mixtral 1.42% x 0.68, about
  1.0%. The floors' odds follow from the bands. A family under the floor reads P2 UNTESTED, never a lower floor.
- **P2's points.** OLMoE: XFR's fp32 router seeded 3 of 8 sequences at `g = 4` over 48 layers; with 16 layers fewer
  sequences are seeded, but a seeded OLMoE sequence flips about as often under fp32 as under bf16 (FRL), so about 0.2.
  Mixtral: both routers are expected to seed nearly every sequence whose micro-batch's router GEMM changes bytes, and the
  fp32 router removes only the local flips, which were 13% of XFR's bf16 accumulated flips: about 0.9.
- **P4's bar, 0.8,** is XFR's factor ("the fp32 router shrinks the gap by at least a fifth"), applied to this box's own
  bf16 gap instead of XMB's bytes: no earlier lane read these families' grouped losses. The bf16 gap is the box's own
  byte-repeated reading (the repeat checks), not a noise floor. **Its floor, 1e-4,** is this lane's own choice: about a
  hundredth of XFR's bf16 gap; below it the bf16 router's grouping barely moves the loss, and a reduction of it means
  little. It is not derived from the losses' rounding (a fifth of 1e-4 is still some hundreds of fp32 steps of a loss near
  2).
- **P3's tie points** are FRL's shares on the same models and revisions (OLMoE on an RTX 5090, Mixtral on an L40S).
- **P0's identity** is the change's own guards: no bar of the lane's.

## What a result licenses

Per family, on its box:

| outcome | licence | not licensed |
|---|---|---|
| P0 HELD | Under that router, layer-major at `g = 1` and XMB's split were byte-exact on the card at step 0 for that family. | Any claim about grouped routing. |
| P0 FALSIFIED | Under that router, layer-major's identity or XMB's split is not exact on the card for that family: an issue on the change before any other run. | Any claim about grouped routing. |
| P2 HELD | On that family, an RTX 5090, P140's step-0 fixture, the fp32 router removes at least half of the route flips that grouping micro-batches into one MoE dispatch causes: XFR's reading carries there. | Any default; other models, cards, fixtures or steps; training quality; which channel the flips came from. |
| P2 FALSIFIED | The fp32 router does not remove most of grouping's route flips on that family: XFR's reading does not carry there. | A claim that routing is or is not what moves the loss. |
| P5 HELD / FALSIFIED | On that box and fixture, grouping changed no routing decision under the fp32 router / still changes some. | Batch invariance of the losses or the gradients; a rate beyond the counts. |
| P4 HELD / FALSIFIED | The measured step-0 loss gap at `g = 4` under the fp32 router on that box, against 0.8 of the bf16 router's. | A bound on any other step or box; a claim that the router causes the gap (it mixes channels 3 and 4). |
| P1, P3 REPORTED | Descriptions, with the counts. | A mechanism. |
| any UNTESTED or VOID | Nothing. One re-ask may be registered by amendment, naming the cause. | |

No claim is added to `docs/claims.json` by this document.

## The boxes and the spend

- **Run ids:** `xff-olmoe-5090-1` and `xff-mixtral-5090-1` are the readings; `-2` and `-3` of each are spares under the
  flicker rule (an id refused before the create, or refused by the box before either process, is consumed and is not an
  attempt). The family is staged as `bench/xff/family-<family>/xff_family.env` and must match the run id's.
- **Boxes:** one RTX 5090 per family, compute capability 12.0, at most **1.00 USD/h** including storage, vast machines
  56838 (a slow RTX 5090, `bench/rpr/RPR-PREREG.md` 302) and 34917 (held no timing band, `bench/rpr/RPR-PREREG-AMENDMENT-1.md`)
  excluded, through `bench/tc1/tc1_drive.sh` with the lane's runner. This lane times nothing, so the exclusions only follow
  the maintainer's list for the card class (34917 was XFR's own host). The card is lane RPF's for both families on this exact
  path, and XFR's card class. (RFM, FRL and HTG ran Mixtral on an L40S or H100 NVL with the experts resident; FRL's Mixtral
  shares above are an L40S's.)

| family | disk floor / storage | host RAM floor (offer filter) | cap | download | worst case |
|---|---|---|---|---|---|
| `olmoe` | 60 GB / 100 GB | 64 GiB (98 GB) | 2.0 h | 20 GB | **2.0 x 1.00 + 20 x 0.02 = 2.40 USD** |
| `mixtral` | 150 GB / 220 GB | 98 GiB (128 GB) | 2.0 h | 100 GB | **2.0 x 1.00 + 100 x 0.02 = 4.00 USD** |

- **The floors and downloads are lane RPF's** for the same checkpoints and path: a 14 GB or a 93 GB checkpoint plus the
  install. The box checks the disk and RAM floors itself (rc 13, 16).
- **Time.** The runner's alarms: the install 1,200 s, the premise 1,800 s (XFR's), the fetch 1,800 s on OLMoE and 3,000 s
  on Mixtral, each process 1,200 s on OLMoE and 1,800 s on Mixtral (XFR's; RPF registered a Mixtral load of 65 s to
  35 min). RPF's Mixtral box ran 59 minutes from the launcher's start to its finish (its fetch most
  of it, its load 44.5 s, four timed arms of 34 steps besides); this lane loads twice and runs seconds of passes per load,
  so about an hour is expected. The 2.0 h cap, not the alarms' sum, bounds the spend: a box the cap cuts short ends without
  its receipts and counts under the two-strike rule. Mixtral's cap stays at 2.0 h to keep its worst case within the 4 USD a
  box may cost.
- **Expected cost:** under 1 USD on OLMoE; about 2 USD on Mixtral (RPF's Mixtral box cost 2.03 USD).
- **Ceilings:** at most 4 USD per box and **10 USD for the lane**, spares included. The two readings' worst case is 6.40 USD.
  A spare launches only if the spend so far plus the spare's worst case stays within 10 USD, so a Mixtral spare after two
  worst-case readings (6.40 + 4.00 = 10.40 USD) does not fit; a spare that does not fit needs an amendment and a new owner
  line. Every box, spares included, needs its own owner line on the issue.
- **Two strikes per family.** A box that ends without its receipts for a reason outside the kit may be rented once more with
  the same kit. A second such box, or any kit fault, stops that family until an amendment names the cause.
- **Launch before merge:** each box installs the lane head on `registration/xff` (this registration, then the kit, with
  current `main` merged in; the package tree is `main`'s). No result is cited until the lane's pull request is on `main`
  with green CI. If another package change lands on `main` first, the head merges it and the family's spare re-runs,
  within the ceiling above; if that does not fit, an amendment says what runs.
- **Pre-flight, never a reading:** the kit's CPU tests (a rehearsal of the real box script and reducer on tiny OLMoE and
  Mixtral checkpoints in their released on-disk layouts) and the launcher's `--validate`. A correctness-only run on an RTX
  A2000, on each family's configuration cut to a few layers with random weights, may precede the boxes.

## Stop rules

- No re-run to move a verdict.
- A failure of the load, the tripwire, the premise, the fetch or the data slice is a refusal, not a result.
- The reducer is self-tested before any receipt exists.
- Anything this document did not foresee is a dated amendment in a sibling file, before the run it affects.

## Not in scope

Qwen3-30B-A3B (XFR's) and Qwen3.6-35B-A3B (unsupported, above); steps after 0; the gradients; any `g` but 1, 2 and 4; the
adapter delta (zero at step 0); other routers or cards; changing the change; any default, gate or claim.
