# XFR: does an fp32 router make cross-micro-batch MoE dispatch batch-invariant in its routing? (registered before any run)

Registered 2026-12-17 against experts4bit-qlora `66ebfb2953652df4b82aa1ca8e3d9aceb9c81140` (`main`, which holds XMB's change
#2246), with grouped-nf4-gemm pinned at `30adb1bfa76f95f9ce4a4c29734b8f36de907eca` (0.51.0, the kernel commit e4b's CI
installs).

- **Lane: XFR** (cross-micro-batch dispatch under an fp32 router), named at registration. It has no P-number.
- **Issue: #2255.** It is the work item, and it authorizes no run. A run needs an owner line on the issue that names the
  box class and a spend ceiling.
- This text is frozen at the commit that adds it, which is pushed alone on `registration/xfr`, before any kit and before any
  measurement. A change after that is a dated amendment in a sibling file, written before the run it affects.
- **No package code changes and no default moves.** The fp32 router is lane FRL's bench switch, `bench/frl/frl_router.py` at
  `main`, imported unchanged; the dispatch is `layer_major_step(..., moe_group=g)` as `main` ships it.

## The question

XMB's `layer_major_step(..., moe_group=g)` runs each layer's MoE block once over a group of `g` micro-batches. The router's
linear then runs at the group's row count, and cuBLAS picks its kernel by shape, so a router logit can change in its last
bit with the grouping alone, and a token near a top-k tie can change its experts. On P140's configuration (Qwen3-30B-A3B,
experts offloaded, `enable_fast_train(dgrad=True)`, P140's data, one RTX 5090), at step 0:

- how many routing decisions does grouping (`g` = 2, 4) change against the stock dispatch (`g` = 1), under the stock bf16
  router; and
- does lane FRL's fp32 router (`FRL_ROUTER=fp32`: fp32 logits, the same weights handed on in bf16) remove most of them,
  or all of them?

What is not asked: any other model, card, recipe, step or `g`; training quality; speed; a default; why a given flip
happened.

## What exists today (read from source at `66ebfb29`; transformers 5.18.0)

- **The router.** `Qwen3MoeTopKRouter.forward` (`modeling_qwen3_moe.py` 258-267): `router_logits = F.linear(hidden_states,
  self.weight)` in the input's dtype (260), an fp32 softmax, `torch.topk` of 8 of 128 on the probabilities, renormalised over
  the 8 (`norm_topk_prob`), and the routing weights cast back to the logits' dtype (265). `Qwen3MoeSparseMoeBlock.forward`
  (276-281) calls `self.gate(...)` as a module (279), so an instance-level `forward` on the gate replaces its computation.
- **The grouped dispatch** (`experts4bit_qlora/engines/layer_major.py`):
  - `_xmb_unit` (261-293) runs each micro-batch's layer forward with the block deferred, then the real block once over the
    group's rows concatenated in micro-batch order (`block(flat.unsqueeze(0))`, 287), its output split back.
  - A model's first step at `g = 1`, and its first at `g > 1` while it is outside the split's verified set (`_XMB_VERIFIED`),
    run the stock forward of every micro-batch plus one repeat (`LayerMajorNotReproducibleError` if it does not repeat,
    368-373). At `g = 1` the layer-major losses must then be `torch.equal` to the stock forward's (the drift guard); at
    `g > 1` the split with one micro-batch per group must be (`LayerMajorDriftError` otherwise, 388), and the grouped losses
    against the stock forward's are recorded in `XMB_STATS["guard"]` (396-399), with a warning past a relative
    `XMB_WARN_REL = 1e-2` (99).
  - The backward is one `sum(w * loss).backward()` (409). Under `enable_fast_train` every decoder layer runs e4b's reentrant
    checkpoint (`engines/ckpt_offload.py` 96-104, `use_reentrant=True`): PyTorch runs a checkpointed forward under
    `no_grad` and recomputes it under grad in the backward, so each gate is called once per dispatch in the forward and once
    more in the recompute.
  - The hook refusal at `g > 1` (`_refuse_xmb`) looks at the decoder layer and its MoE block, not at the gate inside it.
- **XMB's finding** (`bench/xmb/XMB-PREREG.md` on `registration/xmb`, "Does a row's result depend on the row count?"): at step
  0 the forward's row-count-dependent ops are the router's GEMM and the frozen base GEMM's tile height (`BLOCK_M` follows the
  group sizes; bit-identical across tile rules on an RTX A2000, unmeasured on sm_120); the adapter delta is exactly zero in
  step 0's forward (every `lora_B` starts at zero).
- **The fp32 router** (`bench/frl/frl_router.py`): `apply(model, "fp32")` (169-180) refuses unless no gradient checkpointing
  is on and no router carries a hook (`_check_order`, 90-100), probes the stock routers' output dtypes on a local generator
  (102-118), and rebinds each `layer.mlp.gate.forward` to a frozen fp32 copy of the router (the family's own class, the
  weight upcast exactly): the hidden state upcast to fp32, fp32 logits, and the routing weights cast to the stock dtype, bf16
  here (`_rebound`, 133-147). `apply(model, "bf16")` runs the same checks and probe and rebinds nothing. `router_evidence`
  (182-201) reports per layer the calls served, the logits' dtypes, how many were exactly bf16 values, whether the copy's
  weight equals the bf16 weight upcast, and the weights' dtypes. `set_tf32_off` (209-213) sets TF32 off and matmul
  precision `highest` (torch's defaults). After `load_moe_4bit_streaming` no layer is checkpointed and no gate has a hook
  (offload's hooks sit on the experts module), so **the switch applies kit-side, between the load and
  `gradient_checkpointing_enable`, with no package change: this lane's package tree is `main`'s.**
- **FRL's P1 rule** (`bench/frl/frl_reduce.py` `p1`, 207-222; `FRL-PREREG.md` "Predictions"): with `p = n_f / (n_f + n_b)`
  and its exact (Clopper-Pearson) 95% interval read as `r = p / (1 - p)`, HELD if `r`'s upper bound is below 0.5, FALSIFIED
  if its lower bound is above 0.5, UNTESTED otherwise or when `n_b < 200` (RFM's floor). FRL registered it for **local**
  flips. FRL's margin in bf16 ulps (`spacing`, `margin_ulps`, 268-280) and its bins (`ULP_BINS`, 67).

**Context** (readings not yet in this repository; they ship in their lanes' results pull requests):
- **XMB's reading, `xmb-5090-2`** (LICENSED; launched from `fe2f67f5`, whose package tree is `main`'s at `66ebfb29`), and
  its earlier VOID box `xmb-5090-1`, read byte-identical warm-up losses. Stock: `0x1.937a12p+0`, `0x1.a2ae2ap+0`,
  `0x1.dccddap+0`, `0x1.04d90ap+1`. Grouped at `g = 2`: `0x1.96d436p+0`, `0x1.a3fcb2p+0`, `0x1.db4318p+0`, `0x1.074e1cp+1`;
  at `g = 4`: `0x1.96c382p+0`, `0x1.a22794p+0`, `0x1.db4318p+0`, `0x1.074e1cp+1`. The largest relative difference is
  `0.009420458309198486` at both (absolute 0.0192, the fourth micro-batch). The third and fourth micro-batches' grouped
  losses are byte-equal between `g = 2` and `g = 4`: a row's result there follows a class of row counts, not the exact count.
- **FRL's results** (#2233), Qwen3-30B-A3B on an RTX 5090: the fp32 router's **local** flips (one layer of perturbed router
  input) were 0.562 of the bf16 router's (interval 0.524 to 0.604); its **accumulated** flips (perturbations compounding over
  the layers) 0.90; 9.29% of the bf16 router's decisions were exact ties, against none under fp32.

## Mechanism, and why the answer is not obvious

A grouped dispatch can change a decision in four ways:
1. **the logits' rounding:** the router's GEMM at another row count sums in another order, and a logit near the top-k
   boundary moves across it. Under bf16 this needs the fp32 sum to cross a bf16 rounding point with the two boundary logits
   within an ulp (9% of decisions are exact bf16 ties); under fp32 it needs a margin of a few fp32 ulps, far rarer. This
   channel should all but vanish under fp32.
2. **the top-k kernel:** byte-equal probabilities with an exact tie may be ordered differently if `torch.topk` takes another
   algorithm at another row count. Under fp32 there are almost no exact ties to break.
3. **the residual stream, seeded by the router:** a changed routing weight perturbs that token's MoE output; attention carries
   it to the later tokens of the sequence, and the next layers' routers read perturbed inputs (lane RFM's and FRL's flips).
   Only the 8 selected logits matter to the weights (the renormalisation over the top 8 cancels the rest). Under bf16 the
   weights change when a selected logit's bf16 value changes: for a given `δ`, a chance of about `δ / spacing(l)`, which falls as `1 / |l|`.
   **Under fp32 the weights handed to the experts are still cast to bf16**, and they change when an fp32 weight crosses a
   bf16 rounding point: a chance of about `|δ_i - Σ w_j δ_j| x 2^8`, independent of `|l|`. For independent last-bit changes
   `δ` the fp32 router therefore seeds the stream about as often at selected logits of magnitude 1 and about `|l|` times as
   often at larger ones; changes common to a whole row cancel in the renormalisation under fp32 only, which lowers it.
4. **the residual stream, seeded by the experts:** the base GEMM's tile height follows the group sizes. If that changes bytes
   on sm_120, the fp32 router cannot remove it.

So the fp32 router removes channels 1 and 2 and leaves 3 and 4. If the stream is seeded under both routers, what remains is
the flips that perturbed inputs cause, compounding over the layers: FRL's measure of that compounding, its accumulated
factor, was 0.90; its one-layer factor 0.56. If instead the fp32 GEMM repeats its bytes across these row counts and the base
GEMM is tile-invariant, nothing seeds the stream under fp32 and every flip goes. Both are live.

## The measurement

**Stack (XMB's):** e4b at the launch commit; grouped-nf4-gemm `30adb1bf`; torch 2.8.0+cu128 (the image's), transformers
5.18.0, bitsandbytes 0.50.2, `huggingface_hub>=0.23,<2`; Qwen/Qwen3-30B-A3B @ `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`;
P140's data slice (alpaca `train[:400]`, sha256 `68e3d31c194ebd8fee4330808a46642f443aecf4e16b78e5eb39fd21b16079c5`), staged
from the controller and checked on the box. Every e4b and grouped-nf4-gemm lever at its default (XMB's environment refusal),
TF32 off and matmul precision `highest` (`set_tf32_off`, at start; recorded at start and at the receipt).

**The fixture:** step 0 of XMB's plan, by P140's own functions (`bench/p140/p140_box.py`: `encode` 37, `micro_batches` 51,
`pad` 62, `weights_of` 76), XMB's call (`micro_batches(rows[:336], 34)[0]`): four right-padded micro-batches of 2 rows, of
114, 184, 332 and 486 positions (1,116 in all) carrying 83, 175, 190 and 318 real tokens (**766**; counted on the controller
from the staged slice with the pinned tokenizer before any run; the box counts again and must agree). Grouped dispatches:
`g = 2` runs 298 and 818 rows, `g = 4` runs 1,116; `g = 1` runs each micro-batch alone. The 8 rows are the 8 **sequences**.

**Before the processes** the runner refuses an off-pin stack and runs the tests of the change it measures on the card
(`tests/test_layer_major_xmb.py`, `test_layer_major.py`, `test_offload_hold.py`: 72 passed, none skipped), as XMB's did.

**Two processes on one box, in this order: `bf16`, then `fp32`.** Each process:
1. loads the model as P140's `_load` does (`load_moe_4bit_streaming(..., torch.bfloat16, r=16, alpha=16, offload=True,
   pin=True, quant_type="nf4")`), then calls `frl_router.apply(model, <variant>)` (through FRL's `Kit`), then
   `gradient_checkpointing_enable(use_reentrant=False)`, `use_cache = False`, `train()`, and
   `enable_fast_train(model, dgrad=True)`, which must patch 48 modules, leave 48 offload handles and route 48 layers through
   e4b's reentrant checkpoint. It snapshots the adapters on the host (hash recorded). It runs no held-out pass, no stock
   backward and no optimizer step anywhere;
2. **the warm-up:** `layer_major_step` on step 0's micro-batches (P140's weights, 1/4 each) at `g` = 1, then 2, then 4, with
   `XMB_STATS["guard"] = None` before each call and the model removed from `_XMB_VERIFIED` before the `g = 4` call so its
   guard runs too; the guard and the four losses (hex) are copied after each. A raise is recorded (its type and `g`) and
   nothing after it runs;
3. **the recorded passes, G1a, G2, G4, G1b:** `layer_major_step` at `g` = 1, 2, 4, 1, under `train()` with grad on, the model
   now in both verified sets (no guard runs), with a forward hook on every layer's gate (attached after the switch). A gate
   call under `no_grad` is the forward and is kept; a call under grad is the checkpoint recompute and is only counted. Each
   layer's kept calls are concatenated in micro-batch order, so row `i` is the same position in every pass. Kept per layer:
   the sorted top-8 indices, and per row whether the logits bytes, the handed-on weights bytes (compared in index order) and
   the router input bytes equal G1a's; for G1a also its router inputs (on the device, for the replay) and its 8th and 9th
   largest logits. Comparisons run on the device; what is kept goes to the host after the pass. Per pass: the four losses
   (hex) and the change in `XMB_STATS`' dispatch and micro-batch counters. The hooks are removed after G1b;
4. **the replay:** under `no_grad`, every layer's gate on G1a's own recorded router inputs: each micro-batch alone (`R1`), the
   `g = 2` groups (`R2`) and the whole step (`R4`), concatenated as the dispatch concatenates them, compared like the passes;
5. the switch's evidence (`router_evidence`) and the receipt.

After every `layer_major_step` call: adapters restored from the snapshot (hash-checked), gradients `None`, every offloaded
layer evicted, garbage collected, the allocator cache emptied, the seeds reset (XMB's `reset`).

## Definitions (all over the 48 layers and the 766 real tokens)

- **A decision** is one real token's top-8 set at one layer: `D` = 48 x 766 = **36,768** per pass.
- **A flip** is a decision whose sorted top-8 indices differ between two passes.
- **Accumulated flips `A_v,g`:** under router `v` (`b` bf16, `f` fp32), pass G`g` against G1a. They include every channel.
- **Local flips `L_v,g`:** under router `v`, replay R`g` against R1: the same router inputs, only the row count differs
  (channels 1 and 2).
- **Margin:** G1a's own 8th and 9th largest logits, in bf16 ulps by FRL's `margin_ulps`, in FRL's bins; an **exact tie** is a
  margin of zero in the logits (two unequal fp32 logits can still tie in probability; such a flip counts in the smallest
  non-zero bin).
- **Changed rows** (REPORTED, per layer and pass, against the reference pass): rows whose logits bytes differ, rows whose
  handed-on weights differ, and, for G2, G4 and G1b, rows whose router input differs from G1a's. A **top-k-only flip** is a
  flip on a row whose logits bytes are equal (channel 2).
- **A seed** (REPORTED, per sequence and pass): the first layer at which the sequence's router input differs from G1a's on a
  real token. It is a **router seed** if at the layer before, that sequence's handed-on weights or sets differed on a real
  token, else an **expert seed** (channel 4, or anything else outside the router). Logits alone do not count: a logit change
  that leaves the weights and the set equal does not reach the residual stream. Only the layer before can carry a router seed,
  since the seed is the first layer whose input differs; right padding never reaches a real token.
- **The loss gap `gap_v,g`:** the warm-up guard's `max_rel_diff` at `g` in the process with router `v`: the largest relative
  difference of the four grouped losses from the stock forward's, the change's own reading.

## Binding checks (per process; a failure VOIDs that process's readings unless said otherwise)

- The receipt exists and reads; the pins, the model revision, the card (RTX 5090, compute capability 12.0), the fixture (four
  micro-batches of 114, 184, 332 and 486 positions, 766 real tokens) and the variant are the registered ones; TF32 off at
  start and at the receipt.
- 48 patched modules, 48 offload handles, 48 layers on e4b's reentrant checkpoint; every pass started from the snapshot.
- **The switch took.** Under `fp32`: every layer's gate is rebound and served calls; its logits are fp32 only; fewer than 1%
  of every layer's logits are exactly bf16 values (FRL's bar); the copy's weight equals the bf16 weight upcast bit for bit;
  the weights handed on are bf16, the probe's dtype. Under `bf16`: no gate is rebound, and the recorded logits are bf16.
- **The passes ran as registered:** every layer's gate made `ceil(4/g)` kept calls and `ceil(4/g)` recompute calls in each
  pass, the kept calls covering 1,116 rows; `XMB_STATS` counted 0 dispatches in G1a and G1b, 192 in G2 and 96 in G4, and 384
  micro-batches in each of G2 and G4; in every pass the router input at layer 0 equals G1a's on every row.
- **Repeats** (a failure makes P2, P4 and P5 UNTESTED for that process; P1 and P3 are reported with it flagged):
  - G1a's losses repeat the warm-up's `g = 1` losses, and G1b repeats G1a (every layer's sets, logits and weights, and the
    four losses), byte for byte;
  - G2's and G4's losses repeat the warm-up's `g = 2` and `g = 4` grouped losses byte for byte (the guard's reading is the
    same computation as the recorded pass).
- **The replay binds** (else P3 and P5 are VOID for that process): R1 repeats G1a's logits, weights and sets byte for byte at
  every layer; at layer 0, where every pass reads the same input, R2 and R4 repeat G2's and G4's logits, weights and sets byte
  for byte.

## Predictions (written before any data)

| id | prediction | verdict rule |
|---|---|---|
| **P0** | Identity, per router: `g = 1` is byte-identical to that router's own stock forward, and the split is exact at `g` = 2 and 4. About 95% for each router. | Read from the warm-up. **HELD** if its three calls ran without a raise; **FALSIFIED** if one raised `LayerMajorDriftError` (at `g = 1` the identity, at `g > 1` the split); VOID on `LayerMajorNotReproducibleError`, another raise, or a process that does not bind. |
| **P1** | Under bf16, grouping flips some routes: `A_b,4 > 0` and `A_b,2 > 0`, about 95%. `A_b,4` about 5% of `D`, band 0.5% to 15%; `A_b,2` within a factor of two of `A_b,4`, about 70%. The bf16 process reproduces XMB's warm-up losses byte for byte (context, above), about 85%. | **REPORTED**: `A_b,2`, `A_b,4`, by layer, by sequence and by margin bin; seeds; `gap_b,2`, `gap_b,4`; whether XMB's bytes reproduce. A measured description of the flips beside the loss gap, no verdict. |
| **P2** | Under fp32, grouping's **accumulated** flips at `g = 4` fall less than by half: `r = A_f,4 / A_b,4` about 0.75, band 0 to 0.95. HELD about 20%, **FALSIFIED** about 60%, UNTESTED about 20%. | **FRL's P1 rule, moved from local to accumulated flips** (`frl_reduce.p1(n_f = A_f,4, n_b = A_b,4)`): HELD if `r`'s exact 95% upper bound is below 0.5, FALSIFIED if its lower bound is above 0.5, UNTESTED otherwise or when `A_b,4 < 200`. UNTESTED also when P0 is not HELD for both routers or a repeat check fails in either process; VOID if either process does not bind. `g = 2` is read by the same rule and REPORTED, as are the per-sequence counts and `L` beside `A`. |
| **P3** | Local flips: `L_b,4` under 200, about 70%; `L_f,4 <= L_b,4`, about 85%; `L_f,4 = 0`, about 70%. Changed-logit rows under fp32 at `g = 4` more than 0, about 75%. Changed-weight rows under fp32 at `g = 4` at least as many as under bf16, about 55% (channel 3). Expert seeds at `g = 4`: none under either router, about 65%. | **REPORTED**: `L_v,g`, changed logit, weight and input rows, top-k-only flips, margins, tie shares, seeds, per layer; G4 against G2 by micro-batch. |
| **P4** | The loss gap at `g = 4` under fp32 stays under XMB's 1e-2 by a factor of at least 4/3: `gap_f,4 <= 7.5e-3`, point about 0.007. About 55%. | Tested only if the bf16 process reproduces XMB's `g = 4` stock and grouped losses byte for byte (the bar's basis). **HELD** if `gap_f,4 <= 7.5e-3`, FALSIFIED if not; UNTESTED if not tested, if P0 is not HELD under either router, or a repeat check fails in either process; VOID if either process does not bind. `gap_f,2` and `gap_f,4 / gap_b,4` REPORTED. |
| **P5** | Invariance, the question's strict reading: under fp32, grouping changes no decision at all (`A_f,2 = A_f,4 = L_f,2 = L_f,4 = 0`). About 15%. | **HELD** if all four are zero, FALSIFIED if any is not. No floor. UNTESTED if P0 is not HELD under fp32 or a repeat check fails in the fp32 process; VOID if the fp32 process or its replay does not bind. |

**The lane's answer:** P2's verdict (does the fp32 router remove most of grouping's route flips), with P5 beside it (does it
remove all of them). P0, P1, P3 and P4 are read separately; no verdict is combined.

### Where the numbers come from

- **P2's bar, 0.5, its floor, 200, and its interval** are FRL P1's rule ("most"; RFM's floor), through `frl_reduce.p1`,
  **moved from the local flips FRL registered them for to accumulated flips**, for which FRL registered no bar. Accumulated
  flips cluster: once a sequence is perturbed it flips at many layers, so 36,768 decisions are far fewer independent draws
  (8 sequences), and the interval is narrower than the evidence. The lane keeps the rule because it is the one a later fp32
  router proposal will be read against, and it reports the per-sequence counts beside it.
- **P2's point, 0.75,** lies between FRL's two factors on this family and card class (context): 0.56 for one layer of
  perturbed input, 0.90 when perturbations compound over the layers. Grouped flips compound as FRL's accumulated ones did,
  from fewer seeds; channel 3 says the fp32 router seeds at least as often. The band reaches 0 for the case P5 names.
- **P4's bar, 7.5e-3,** is 0.8 x 0.009420458309198486, rounded down: the bf16 gap that XMB's two boxes read byte for byte, times
  0.8, this lane's own factor for "the fp32 router shrinks the gap by at least a fifth". It is borrowed only if this box
  reproduces those bytes; otherwise P4 is UNTESTED. Its point, 0.007, is P2's 0.75 applied to the same gap. 1e-2 is the
  change's own `XMB_WARN_REL`.
- **P0's identity** is the change's own guards: no bar of the lane's.
- **No bar on P3.** No receipt prices how often these GEMMs change their bytes at these row counts.

## What a result licenses

| outcome | licence | not licensed |
|---|---|---|
| P0 HELD | Under that router, layer-major at `g = 1` and XMB's split were byte-exact on the card at step 0. | Any claim about grouped routing. |
| P0 FALSIFIED | Under that router, layer-major's identity or XMB's split is not exact on the card: an issue on the change before any other run. | Any claim about grouped routing. |
| P2 HELD | On Qwen3-30B-A3B, an RTX 5090, P140's step-0 fixture, the fp32 router removes at least half of the route flips that grouping micro-batches into one MoE dispatch causes. A later pull request may cite it when proposing an fp32 router for `moe_group > 1`. | Any default; other models, cards, fixtures or steps; training quality; which channel the flips came from. |
| P2 FALSIFIED | The fp32 router does not remove most of grouping's route flips there. | A claim that routing is or is not what moves the loss. |
| P5 HELD | On that box and fixture, grouping changed no routing decision under the fp32 router. | Batch invariance of the losses or the gradients; any other box. |
| P5 FALSIFIED | Under the fp32 router, grouping still changes some decisions there. | A rate beyond the counts. |
| P4 HELD / FALSIFIED | The measured step-0 loss gap at `g = 4` under the fp32 router on that box, against 7.5e-3. | A bound on any other step or box; a claim that the router causes the gap (it mixes channels 3 and 4). |
| P1, P3 REPORTED | Descriptions, with the counts. | A mechanism. |
| any UNTESTED or VOID | Nothing. One re-ask may be registered by amendment, naming the cause. | |

No claim is added to `docs/claims.json` by this document.

## The box and the spend

- **Run ids:** `xfr-5090-1` is the reading; `xfr-5090-2` and `xfr-5090-3` are spares under the flicker rule (an id refused
  before the create, or refused by the box before either process, is consumed and is not an attempt).
- **Box:** one RTX 5090, compute capability 12.0, at most **1.00 USD/h** including storage, vast machine 56838 excluded, at
  least 120 GB free disk and 64 GB host RAM (the box refuses less), through `bench/tc1/tc1_drive.sh` with the lane's runner.
- **Cost:** wallclock cap **2.0 h**; the download is 61.1 GB of checkpoint plus the install, counted as 65 GB at 0.02 USD/GB.
  **Worst case 2.0 x 1.00 + 65 x 0.02 = 3.30 USD**, inside the 6 USD this lane asks for. Expected under 1 USD: two loads and a
  few seconds of passes each.
- **Two strikes.** A box that ends without its receipts for a reason outside the kit may be rented once more with the same
  kit. A second such box, or any kit fault, stops the lane until an amendment names the cause.
- **Launch before merge:** the box installs the lane head on `registration/xfr` (this registration, then the kit; the package
  tree is `main`'s). No result is cited until the registration is on `main` with green CI.
- **Pre-flight, never a reading:** the kit's CPU tests (a rehearsal of the real box script and reducer on a tiny Qwen3-MoE) and
  the launcher's `--validate`. A correctness-only run of the kit on an RTX A2000, on Qwen3-30B-A3B's configuration cut to a
  few layers with random weights, may precede the box.

## Stop rules

- No re-run to move a verdict.
- A failure of the load, the tripwire, the premise, the fetch or the data slice is a refusal, not a result.
- The reducer is self-tested before any receipt exists. Receipts ship in their own pull request.
- Anything this document did not foresee is a dated amendment in a sibling file, before the run it affects.

## Not in scope

Steps after 0; the gradients; any `g` but 1, 2 and 4; the adapter delta (zero at step 0); other routers, families or cards;
changing the change; any default, gate or claim.
