# XNF: does an fp32 router remove the held-out shift that `moe_group` dispatch causes in training? (registered before any run)

Registered 2026-12-17 against experts4bit-qlora `8796d61a6693deaab027ca88e0b28612f624f7f1` (`main`), whose package tree
`experts4bit_qlora/` is `5a782e95eb54ed30fdaaf6e0cc631fbc27aefe31`. grouped-nf4-gemm is pinned at
`30adb1bfa76f95f9ce4a4c29734b8f36de907eca` (0.51.0, the kernel commit e4b's CI installs).

- **Lane: XNF** (cross-micro-batch dispatch, numerics under the fp32 router), named at registration. It has no P-number.
- **Work item: #2269.** It authorizes no run. A run needs an owner line on #2269 that names the box class and a spend
  ceiling.
- **No package change and no default moves.** The lane measures code already on `main`: the dispatch is
  `layer_major_step(..., moe_group=g)` (#2246) and the fp32 router is lane FRL's bench switch, `bench/frl/frl_router.py`,
  both unchanged. The kit is bench-only, so the box installs a lane head whose package tree is `main`'s.
- **Sources the kit uses, at `8796d61a`:** XMB's box `bench/xmb/xmb_box.py` (sha256
  `ca889a865a149f7175f6a127320bea49a9fa84ea5a6c7868d9efde6de975dfd2`), XFR's box `bench/xfr/xfr_box.py`
  (`eda30bfff5c4a56a0bd5d7bddce50483f9b9b74dd209cdd67223abc3d538b64e`), FRL's switch `bench/frl/frl_router.py`
  (`d7626f7760fd7a8fdf17f2a14120f930ddf80514c97b68bede4062f6738b8d7d`) and P140's fixture `bench/p140/p140_box.py`
  (`47e887de17a3827e503199a4fba18464f7012290d23e81d0a5ed2b82cde7368a`), all imported unchanged. Lane XN3's kit, which is not
  on `main`, is cited at `a1e2d486c798b9b558c228b72d3451366a8091b5` on `registration/xn3`; what XNF takes from it is re-typed
  by named substitution and pinned by its tests.
- This text is frozen at the commit that adds it, which is pushed alone on the protected branch `registration/xnf` before
  any kit and before any measurement. A change after that is a dated amendment in a sibling file, written before the run it
  affects.
- **One pull request for the lane** (the one-feature-one-pull-request rule, #2267): it is opened after the run and carries
  this registration, the kit, the receipts and the results. None is opened before.

## The question

Lane XN3 (#2253) re-drew lane XMB's held-out check with 12 draws at each `moe_group` in {1, 2, 4}. On its first box,
`xn3-5090-1`, both grouped arms trained worse than `g = 1`: held-out means 1.06750 (`g = 1`), 1.08521 (`g = 2`) and 1.08204
(`g = 4`); gaps 0.0177 (standard error 0.0056) and 0.0145 (0.0044), both SHIFT_UNSIZED by XN3's rule. That box is void for
XN3's own reading by XN3's launch clause (its Amendment 1, `079a315e`: `main`'s package tree moved from `47e45d01` to
`5a782e95` while it ran, through #2261, whose code is off unless `E4B_DOWN_SKIP=1`), and XN3's spare `xn3-5090-2` is running
as this is written. XNF reads none of XN3's numbers as a result: they are its planning input, and its question.

Lane XFR (#2255, on `main`, `bench/xfr/RESULTS-xfr.md`) measured step 0 of the same configuration. Grouping flipped 3,387 of
36,768 routing decisions at `g = 4` under the stock bf16 router; under FRL's fp32 router, 168 (P2 HELD). Local flips went from
439 to 0. The step-0 loss gap at `g = 4` (the warm-up guard's largest relative difference from the stock forward's losses)
fell from 0.00942 to 0.00164.

1. **Under the fp32 router, does the held-out shift vanish?** With K draws at each `g`, is the fp32 router's `g = 4` mean
   held-out loss within the bar of its `g = 1` mean with no detectable difference (NOISE), or does a shift stay?
2. **The same at `g = 2`.**
3. **Is the shift's disappearance, if it disappears, the router's doing?** A bf16-router control at `g` = 1 and 4 runs on
   the same box, so the shift is measured with and without the switch on one host.

What is not asked: speed (reported, never read); any other model, card, recipe, step count or `g`; a default; whether the
fp32 router trains better or worse than the bf16 router at `g = 1` (a different model numerically: REPORTING only); which
mechanism inside grouping moves the loss when the router does not.

## What exists today (read from source at `8796d61a`)

- **XMB's box** (`bench/xmb/xmb_box.py`): `load` (139-168) is P140's load: bf16, r 16 / alpha 16, experts offloaded and
  pinned, NF4, Hugging Face's checkpoint, then `enable_fast_train(dgrad=True)`, which routes every layer through e4b's
  reentrant checkpoint. `reset` (171-193) copies the adapters back from one host snapshot, sets every gradient to `None`,
  evicts every offloaded layer, empties the allocator cache and reseeds `torch`, `random` and `numpy` with 3407.
  `run_steps` (196-234) is the training loop at `moe_group=g`, with the step-0 gradient comparison against a reference.
  `warmup` (268-306): the untrained held-out loss, one stock forward and backward, the gradient self-check, then
  `layer_major_step` on step 0's micro-batches at `g` = 1, 2, 4 with the change's guards. `heldout` (130-136): the mean loss
  over P140's 16 held rows, two at a time, under `no_grad`.
- **XFR's load** (`bench/xfr/xfr_box.py` `load`, 77-110): XMB's load with FRL's switch between the load and
  `gradient_checkpointing_enable`. It calls `set_tf32_off` (TF32 off, fp32 matmul precision `highest`: torch's defaults),
  builds FRL's `Kit(variant)` (which refuses unless TF32 is off), loads, and calls `kit.switch(model)`. Its RNG draws are
  XMB's: the switch's probe uses a local generator.
- **FRL's switch** (`bench/frl/frl_router.py`): `apply(model, "fp32")` (169-180) checks the order and that the `kernels`
  package does not import, probes the stock routers' output dtypes, and rebinds each `layer.mlp.gate.forward` to a frozen
  fp32 copy of the router (`_rebound`, 133-147): the hidden state upcast to fp32, fp32 logits and top-8, and the routing
  weights cast back to the stock dtype, bf16 here. `apply(model, "bf16")` runs the same checks and probe and rebinds
  nothing. `router_evidence` (182-201) reports per layer whether the gate is rebound and, under the switch, the calls it
  served, the logits' dtypes, how many logits were exactly bf16 values, and whether the copy's weight equals the bf16 weight
  upcast. `Kit.receipt` (243-250) records the switch, TF32 at start and at the receipt, and that evidence.
- **The router is not trained.** The 192 adapter tensors are the experts' LoRA (48 layers x 4; XMB's warm-up record counts
  192 compared tensors); the router's weight is frozen, so the fp32 copy stays the bf16 weight upcast through training, and
  the evidence checks that at the end. Gradients still flow through the router into the hidden state: under the switch,
  through the fp32 linear.
- **XN3's kit** (`bench/xn3/` at `a1e2d486`): XMB's box by import, with K = 12 rounds of `g` = 1, 2, 4 in one process (odd
  rounds 1, 2, 4; even rounds 4, 2, 1), every step's losses kept as hex, a deterministic-gather counter on every step, and the
  reducer's `contrast()` (`xn3_reduce.py` 155-180): of two arms of K draws, `gap = mean_b - mean_a`,
  `se = sqrt((sd_a^2 + sd_b^2) / K)` on `2 (K - 1)` degrees of freedom; NOISE, WITHIN_BAR_SHIFT, SHIFT_UNSIZED, BEYOND_BAR or
  UNRESOLVED against a bar of 0.02 (XMB's N3 bar, the number and its units: held-out loss in nats).

## The noise, for planning

XN3's first box measured the same-arm spread of this recipe directly: 12 draws at each `g`, the three arms' variances
pooled on 33 degrees of freedom, **sigma 0.0133** (95% interval 0.0107 to 0.0175; its `verdict.json`, "sigma"). The arms'
own standard deviations were 0.0087 (`g = 1`), 0.0173 (`g = 2`) and 0.0125 (`g = 4`). Those are the planning values. They
come from a box that is void for XN3's reading by its package-tree clause, which says nothing about the spread of a draw;
no bar of XNF's is set from them.

**The fp32 router may change the spread.** A draw differs from another only through the backward's nondeterministic
arithmetic (XN3-PREREG.md, "What a draw is"); routing amplifies a last-bit difference when it moves a token across a top-8
tie, and the fp32 router removes the exact ties (XFR: 9.48% of decisions under bf16, none under fp32). The fp32 arms' own
spread enters their intervals; nothing is assumed of it.

## The arms and the run

- **Stack (XN3's and XMB's):** e4b at the launch commit, whose package tree is `5a782e95` (`main`'s); grouped-nf4-gemm
  `30adb1bf`; torch 2.8.0+cu128 (the image's), transformers 5.18.0, bitsandbytes 0.50.2, `huggingface_hub>=0.23,<2`;
  Qwen/Qwen3-30B-A3B @ `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`; P140's data slice (sha256
  `68e3d31c194ebd8fee4330808a46642f443aecf4e16b78e5eb39fd21b16079c5`), staged from the controller and checked on the box.
  XN3's tripwire unchanged, plus: the staged `frl_router` imports, `refuse_kernels()` passes, and its variants are `("bf16",
  "fp32")`. Every lever at its default: the runner refuses any `E4B_*`, `GNF4_*` or `NF4_QLORA_*` variable but the launcher's
  two pins (so `E4B_DOWN_SKIP` and `E4B_TRAIN_DET_GATHER` are unset), as XN3's does. Before any fetch, the change's tests on
  the card: `tests/test_layer_major_xmb.py`, `test_layer_major.py`, `test_offload_hold.py`, 72 passed, none skipped (the same
  files as XN3's, unchanged since).
- **Two processes on one box, in this order.** Each is one load by XFR's `load` with its router, XMB's warm-up, then rounds
  of draws:
  - **the fp32 process** (`--router fp32`, the reading): **K = 12** rounds of `g` = 1, 2, 4, odd rounds in that order and
    even rounds 4, 2, 1: 36 arms tagged `F<g>-<round>` (`F1-01`, `F2-01`, `F4-01`, `F4-02`, `F2-02`, `F1-02`, ...);
  - **the bf16 control** (`--router bf16`): up to **12** rounds of `g` = 1, 4 (odd rounds 1, 4; even rounds 4, 1), tagged
    `B<g>-<round>`. It starts only after the fp32 process has run all 36 arms and exited 0 (that process exits 3
    otherwise), and only if its deadline is at least 3,120 s away (600 s for the load and warm-up and 6 rounds of
    `ROUND_S`). Its deadline is the launcher's deadline less 900 s (`TC1_DEADLINE_EPOCH`; 2.5 h after the runner's start if
    none is passed). It starts a round only while at least `ROUND_S` = 420 s remain before that deadline. Its process alarm
    is the launcher's deadline less 600 s. An error or OOM in a control arm ends the control there.
  - **Alarms:** the fp32 process's is XMB's 6,000 s, or the launcher's deadline less 600 s if that comes first.
- **An arm** is XN3's: XMB's `reset`, a new AdamW 8-bit optimizer, `run_steps` at `moe_group=g` for 34 steps, the held-out
  loss. A process's first `g = 1` arm (`F1-01`, `B1-01`) supplies the step-0 gradient reference for that process's arms.
  Each arm keeps every step's four losses as floats and hex, its held-out loss as a float and hex, per step XMB's records
  and XN3's deterministic-gather counter, and **per layer the calls its router served during the arm** (FRL's evidence,
  read before and after the arm).
- **Each process writes FRL's receipt** (`router_<router>.json`, through a temporary file and a rename) after its warm-up,
  after every complete round and at its end: the switch's record, TF32 at start and at the receipt, the evidence, the
  rounds it ran and whether the deadline stopped it. A process killed by its alarm leaves the last one.
- **Dropped from XN3:** the deterministic-gather pair (it answered XN3's question, not this one).
- **The kit** (`bench/xnf/`): `xnf_box.py` (XN3's box by named substitution: XFR's load in place of XMB's, the two
  processes' arm lists and the recipe from `xnf_reduce.py`, the router-call count, the receipt; everything else XMB's by
  import), `xnf_reduce.py` (XN3's reducer: its statistics and `_spearman` byte for byte, its record checks re-typed for two
  processes and the switch), `xnf_run.sh` (XN3's runner by named substitution), `xnf_power.py` (the tables below),
  `xnf_manifest_template.json`, `tests/test_xnf_kit.py`.

## The rule (`bench/xnf/xnf_reduce.py`)

**VOID (the whole run), STRICT, on the fp32 process's records:**
- its warm-up record is missing or unreadable, or records a raise;
- any of the 36 fp32 arm records is missing, unreadable, or ended in OOM or an error;
- off-pin stacks or model revision, a card other than compute capability 12.0, stacks that differ across its records, or a
  recipe record other than the registered one (it carries K, both arm lists and their order);
- a record whose router is not `fp32`; other than 48 patched modules, 48 offload handles, or 48 layers on e4b's reentrant
  checkpoint, on any record;
- the warm-up's calls other than `g` = 1, 2, 4, or a missing `g = 2` or `g = 4` guard reading;
- an arm that did not start from the snapshot, or whose arm-start memory is more than 16 MiB off the baseline;
- an arm with other than 34 steps, no step-0 gradient comparison, or a held-out loss that is not a finite number;
- stagings other than 96 at step 0 and 95 after; a `g = 1` step with a dispatch counted, a `g = 2` step with other than 192
  dispatches, a `g = 4` step with other than 96, a `g > 1` step with other than 384 micro-batches; a step whose
  deterministic-gather count is not 0;
- **the switch did not take:** `router_fp32.json` missing or unreadable; TF32 on, or precision other than `highest`, at
  start or at the receipt; a probe dtype other than bf16; evidence for other than 48 layers; at any layer, a gate not
  rebound, no call served, logits other than fp32 only, 1% or more of its logits exactly bf16 values (FRL's bar), the copy's
  weight not the bf16 weight upcast bit for bit, not fp32, or trainable, the copy of another class, or routing weights handed
  on in other than bf16;
- **an arm's router calls**, at any of the 48 layers, other than `2 x 34 x ceil(4 / g) + 8`: each step's `ceil(4 / g)`
  dispatches run once in the forward and once in the checkpoint's recompute, and the held-out loss's 8 forwards (280, 144
  and 76 at `g` = 1, 2, 4).

**The control's status** (never VOIDs the run): a round is complete when both its arms exist without OOM or error, and `n`
is the number of leading complete rounds. The control is **UNTESTED** if the fp32 process is VOID; if `warmup_bf16.json`
is missing, unreadable or records a raise, or its calls or guards are not as above; if `router_bf16.json` is missing or
unreadable, fails the TF32 or probe check, has evidence for other than 48 layers, or shows any gate rebound; if any control
record's stack differs from the fp32 process's; if any control arm that exists without OOM or error, in any round, fails
any record or arm check above (its router `bf16`, its router calls `None` at every layer); or if `n` is under **6**.
Otherwise it is **READ** on its first `n` rounds, `n` draws an arm.

**Otherwise the run is READ.** With `H` a draw's held-out loss: for each arm its mean and its sample standard deviation.

**Gross checks (XMB's, borrowed unchanged), per process:** for `g` in {2, 4} under fp32, and `g = 4` in the control, the
warm-up guard's `max_rel_diff <= 1e-2`, and every draw's step-0 gradient cosine against that process's first `g = 1` draw at
least 0.9. A failing `g` reads **GROSS_FAIL**, and no contrast involving it is read. Under bf16 the guard has read
0.009420458309198486 on every box of this stack (XMB's, XN3's, XFR's), byte for byte, close under the bar: the control
passes it only while the stack repeats those bytes.

**The contrasts** are XN3's `contrast()` unchanged (bar `B = 0.02`, `t1 = t_{0.95, df}`, `t2 = t_{0.975, df}`,
`df = 2 (k - 1)`; at K = 12, `t1 = 1.7171`, `t2 = 2.0739`):
`EQUIV` iff `|gap| + t1 se <= B`; `BEYOND` iff `|gap| - t1 se > B`; `SHIFT` iff `|gap| > t2 se`; reading BEYOND_BAR if
`BEYOND`, else NOISE (`EQUIV`, no `SHIFT`), WITHIN_BAR_SHIFT (`EQUIV` and `SHIFT`), SHIFT_UNSIZED (`SHIFT` only) or
UNRESOLVED (neither).

- **Questions 1 and 2:** `F<g>` against `F1` at K = 12, for `g` = 4 and 2. The **answer** for that `g`: NOISE is
  **VANISHES**; WITHIN_BAR_SHIFT, SHIFT_UNSIZED and BEYOND_BAR are **STAYS**; UNRESOLVED; GROSS_FAIL. A shift inside the
  bar (WITHIN_BAR_SHIFT) is STAYS: XN3's `g = 4` gap on its first box (0.0145) was itself under the bar, so "within the bar"
  cannot be what "vanishes" means.
- **The control:** `B4` against `B1` at `n` draws: its reading, and whether `SHIFT` holds (the shift is on this host).
- **The interaction at `g = 4`** (`interaction()`): `I = (mean_B4 - mean_B1) - (mean_F4 - mean_F1)`, how much the fp32 router
  shrinks the `g = 4` gap. `se = sqrt((sd_F1^2 + sd_F4^2) / 12 + (sd_B1^2 + sd_B4^2) / n)` on `2 (12 - 1) + 2 (n - 1)`
  degrees of freedom (44 at `n = 12`, `t_{0.95, 44} = 1.6802`). **REDUCED** iff `I - t_{0.95} se > 0`; **INCREASED** iff
  `I + t_{0.95} se < 0`; else **NOT_SHOWN**. Read only when the control is READ and neither its `g = 4` nor the fp32 `g = 4`
  is GROSS_FAIL.
- **Question 3, the attribution at `g = 4`:** **THE_ROUTER** iff the `g = 4` answer is VANISHES, the control's `SHIFT`
  holds and the interaction is REDUCED; **NOT_SHOWN** if the interaction was read and that conjunction fails; **UNTESTED**
  if the interaction was not read or the `g = 4` answer is GROSS_FAIL.
- `F2` against `F4`: DIFFER iff `SHIFT`, else NOT_DISTINGUISHED (REPORTING).

Each test is at its own level; there is no family-wise correction. The intervals assume a process's draws are independent
and roughly normal. A drift through a process would break that: the Spearman correlation of each arm's held-out losses with
the round is reported, and if any is 0.6 or more in absolute value, RESULTS states every reading of that process as
conditional on independence.

**REPORTING (no reading rests on these):** the fp32 process's pooled standard deviation and its 95% interval, and the
control's; each arm's standard deviation; the 12 held-out losses of each arm; `N3_K`; the fp32 `g = 1` mean against the
bf16 `g = 1` mean (Welch's interval: a different model numerically, never a reading); whether same-`g` draws have byte-equal
step-0 losses and the first step at which they part; each draw's step-0 gradient comparison; the last step's training loss
of each draw; the speed per process (`S_g`, the median of `g = 1`'s per-arm medians over `g`'s); the guards' readings and the
untrained held-out losses; the control's rounds and whether the deadline stopped it; whether the fp32 warm-up's `g = 1`
losses repeat XFR's fp32 stock losses (`0x1.90ac48p+0`, `0x1.a0e3eep+0`, `0x1.e202b4p+0`, `0x1.050308p+1`) and the
control's `B1-01` step-0 losses repeat XMB's and XN3's (`0x1.937a12p+0`, `0x1.a2ae2ap+0`, `0x1.dccddap+0`,
`0x1.04d90ap+1`), byte for byte; and, in RESULTS only, the fp32 `g = 4` gap against XN3's bf16 gaps on other boxes
(cross-host, never a reading).

## Power

`bench/xnf/xnf_power.py` simulates the shipped `contrast()` and `interaction()` (not copies): an arm of `k` draws has a mean
`N(mu, sigma^2 / k)` and a variance `sigma^2 chi2_{k-1} / (k - 1)`, independent across arms; 20,000 draws an entry, each
entry from its own generator seeded from "2269" and the entry. The sigmas are XN3's pooled estimate and its interval.

**One contrast, K = 12** (questions 1 and 2): each cell is P(NOISE) P(SHIFT) at a true gap of 0, a quarter (0.0036), 0.005,
half (0.0073) and all (0.0145) of XN3's `g = 4` gap, and XN3's `g = 2` gap (0.0177):

| sigma | 0 | 0.0036 | 0.005 | 0.0073 | 0.0145 | 0.0177 |
|---|---|---|---|---|---|---|
| 0.0107 | 0.95 0.05 | 0.87 0.13 | 0.81 0.19 | 0.64 0.36 | 0.10 0.89 | 0.02 0.97 |
| 0.0133 | 0.92 0.05 | 0.86 0.10 | 0.80 0.14 | 0.67 0.25 | 0.19 0.73 | 0.07 0.88 |
| 0.0175 | 0.71 0.05 | 0.65 0.08 | 0.61 0.10 | 0.51 0.16 | 0.18 0.49 | 0.09 0.65 |
| XN3's sds, g = 2 | 0.90 0.06 | 0.84 0.10 | 0.78 0.14 | 0.65 0.25 | 0.19 0.69 | 0.07 0.85 |
| XN3's sds, g = 4 | 0.95 0.05 | 0.88 0.12 | 0.80 0.19 | 0.63 0.36 | 0.11 0.88 | 0.03 0.97 |

**The control's P(SHIFT)** at `n` = 6, 8 and 12 draws an arm, each at a true gap of 0 and of 0.0145:

| sigma | n 6, gap 0 | n 6, 0.0145 | n 8, gap 0 | n 8, 0.0145 | n 12, gap 0 | n 12, 0.0145 |
|---|---|---|---|---|---|---|
| 0.0107 | 0.05 | 0.56 | 0.05 | 0.71 | 0.05 | 0.89 |
| 0.0133 | 0.05 | 0.40 | 0.05 | 0.53 | 0.05 | 0.73 |
| 0.0175 | 0.05 | 0.26 | 0.05 | 0.34 | 0.05 | 0.49 |

**Jointly at `g = 4`, K = n = 12**, with the bf16 gap 0.0145 and the fp32 router removing all, half or none of it, or no
shift on the box at all: P(VANISHES) P(STAYS) P(control SHIFT) P(REDUCED) P(THE_ROUTER):

| the fp32 router removes | sigma | VANISHES | STAYS | control SHIFT | REDUCED | THE_ROUTER |
|---|---|---|---|---|---|---|
| all of it | 0.0107 | 0.95 | 0.05 | 0.89 | 0.75 | 0.69 |
| all of it | 0.0133 | 0.92 | 0.05 | 0.72 | 0.58 | 0.49 |
| all of it | 0.0175 | 0.71 | 0.05 | 0.49 | 0.41 | 0.25 |
| half of it | 0.0107 | 0.63 | 0.36 | 0.89 | 0.31 | 0.27 |
| half of it | 0.0133 | 0.67 | 0.25 | 0.73 | 0.24 | 0.22 |
| half of it | 0.0175 | 0.51 | 0.16 | 0.49 | 0.17 | 0.13 |
| none of it | 0.0107 | 0.11 | 0.89 | 0.89 | 0.05 | 0.03 |
| none of it | 0.0133 | 0.20 | 0.72 | 0.72 | 0.05 | 0.04 |
| none of it | 0.0175 | 0.18 | 0.50 | 0.49 | 0.05 | 0.04 |
| no shift on the box | 0.0107 | 0.95 | 0.05 | 0.05 | 0.05 | 0.01 |
| no shift on the box | 0.0133 | 0.92 | 0.05 | 0.05 | 0.05 | 0.01 |
| no shift on the box | 0.0175 | 0.71 | 0.05 | 0.05 | 0.05 | 0.01 |
| all of it | XN3's sds | 0.95 | 0.05 | 0.89 | 0.74 | 0.69 |
| half of it | XN3's sds | 0.63 | 0.36 | 0.88 | 0.31 | 0.28 |
| none of it | XN3's sds | 0.11 | 0.88 | 0.88 | 0.05 | 0.03 |

**What K = 12 buys, and what it does not.** K is XN3's, and the box's time holds 60 arms (below). At the planning sigma:
- a shift the size of XN3's `g = 4` gap is found (SHIFT) 73% of the time, XN3's `g = 2` gap 88%; a gap of 0 reads NOISE 92%;
- **VANISHES does not mean zero.** A shift half the bf16 size reads NOISE 67% of the time and a quarter of it 86%; and if
  the fp32 router removes nothing, the `g = 4` answer still reads VANISHES 20% of the time. VANISHES says: no shift is
  found, and the 90% interval lies inside 0.02;
- the attribution is weak: if the router removes all of the shift, THE_ROUTER reads 49% (69% if the draws are as tight as
  the low end). The binding term is the interaction: its standard error, `sigma sqrt(4 / 12)`, is `sqrt(2)` times a
  contrast's, so it finds a full removal only 58% of the time; the control finds the bf16 shift 72%. NOT_SHOWN is
  therefore not evidence against the router.

## Predictions (written before any data)

- **The noise.** The fp32 process's pooled standard deviation is in [0.007, 0.018], about 80%; it is smaller than the
  control's, about 60% (fewer near-ties to amplify a last-bit difference).
- **Step 0.** In each process, same-`g` draws have byte-equal step-0 losses, about 95%, and part at step 1, about 90%. The
  fp32 warm-up's `g = 1` losses repeat XFR's bytes, and `B1-01`'s step-0 losses repeat XMB's and XN3's, about 90% each.
- **Question 1 (`g = 4`):** VANISHES about 55%, STAYS about 35%, UNRESOLVED about 5%, GROSS_FAIL or VOID about 5%.
- **Question 2 (`g = 2`):** VANISHES about 45%, STAYS about 45%, UNRESOLVED about 5%, GROSS_FAIL or VOID about 5% (XFR left
  627 fp32 flips at `g = 2` against 168 at `g = 4`).
- **The control.** READ with 12 rounds about 45%, READ at 6 to 11 about 35%, UNTESTED about 20% (at XN3's first box's pace
  the twelfth round starts about 6 minutes before the last moment it may; a slower host reads fewer). Given READ, `SHIFT`
  about 60%.
- **The interaction:** REDUCED about 23%, NOT_SHOWN about 50%, INCREASED about 2%, not read about 25%.
- **Question 3:** THE_ROUTER about 20%.
- **Drift.** Every arm's round trend has |Spearman| below 0.6, about 85%.
- **REPORTING.** The fp32 `g = 1` mean differs from the bf16 `g = 1` mean (Welch's 95% interval excludes 0), about 35%.
  `S_4` under fp32 in [1.25, 1.45], about 70%.

These rest on a guess, not a measurement: about 40% that the fp32 router removes nearly all of the shift (route flips are
its main source), 25% about half, 35% little of it (it comes mostly from elsewhere in grouping: the base GEMM's tile
heights, which XFR saw seed nothing at step 0, or the order in which grouped dispatch sums the experts' gradients). Folded
through the power table, those give the numbers above.

## What a result licenses

| outcome | licence | not licensed |
|---|---|---|
| `g = 4` VANISHES and THE_ROUTER | On Qwen3-30B-A3B, XMB's recipe, one RTX 5090: under the fp32 router, `moe_group = 4`'s held-out loss after 34 steps shows no shift from `g = 1` (the 90% interval inside 0.02), the bf16 router's does on the same host, and the fp32 router shrinks the gap. A later pull request may cite it when proposing the fp32 router for `moe_group > 1` training, under its own registration. | A zero gap; any default; other models, recipes, steps, seeds or cards; that the fp32 router trains as well as the bf16 router at `g = 1`. |
| `g = 4` VANISHES, attribution NOT_SHOWN or UNTESTED | Under the fp32 router no `g = 4` shift is found there, and the gap is inside 0.02. | That the router removed it (the control did not show the bf16 shift on this host, or the interaction did not reach its bound). |
| `g = 4` STAYS, interaction NOT_SHOWN | Under the fp32 router `g = 4` still shifts the held-out loss there. The route flips the fp32 router removes (about 95% at step 0, XFR) are not shown to be the shift's source. | That routing plays no part; a mechanism. |
| `g = 4` STAYS, interaction REDUCED | A shift stays under the fp32 router, and the router makes it smaller. | How much of the shift routing explains. |
| `g = 4` STAYS, interaction INCREASED | A shift stays under the fp32 router, and is larger than the bf16 router's on the same host. | A mechanism. |
| `g = 4` STAYS, interaction not read | Under the fp32 router `g = 4` still shifts the held-out loss there. | Any comparison with the bf16 router. |
| `g = 2` VANISHES or STAYS | The same as `g = 4`'s first clause, at `g = 2`, without a same-host control. | Anything the `g = 4` rows do not license. |
| UNRESOLVED | The interval, recorded. | Anything else. |
| GROSS_FAIL | An issue on the grouped path under the fp32 router before any other run. | Any contrast for that `g`. |
| control UNTESTED | The fp32 readings stand; the attribution is UNTESTED. | Any same-host comparison. |
| VOID | Nothing. One spare may run under the flicker rule; anything else is an amendment naming the cause. | |

No claim is added to `docs/claims.json` by this document. No reading moves a default, a gate or a registered claim.

## Consequence, registered now

- **VANISHES with THE_ROUTER at `g = 4`:** RESULTS records it. An issue proposes a registered lane that trains with the
  fp32 router at `moe_group = 4` over more steps and seeds before any default is considered. XMB's claim row is unchanged.
- **VANISHES without the attribution:** RESULTS records it with the power caveat above; no follow-up is opened on it alone.
- **STAYS:** RESULTS records the gap and its interval, and the interaction. An issue asks for the shift's mechanism outside
  the router (the base GEMM's tile heights and the grouped backward's summation order are the named candidates) before any
  further fp32-router lane on `moe_group`.
- **UNRESOLVED:** recorded; no further run without a registration that says what it would tell apart that this one could not.
- **GROSS_FAIL:** an issue on the grouped path under the fp32 router.
- **VOID:** two consecutive VOID or HARNESS_ERROR results (HARNESS_ERROR is the launcher's outcome for a run that ends
  without the reducer's `verdict.json`) stop the lane until an amendment simplifies the kit.

## Runs, cost and the guards

- **Run ids:** `xnf-5090-1` is the reading; `xnf-5090-2` is the spare under the flicker rule (an id refused before the
  create, or refused by the box before the fp32 process, is consumed and is not an attempt).
- **Box:** one RTX 5090, compute capability 12.0, at most **1.00 USD/h** including storage, at least 120 GB free disk (the
  box refuses less, rc 13) and 64 GB of host RAM (rc 16). Vast machines excluded: **56838** (the slow RTX 5090 that lanes
  XMB, RPR, RPX and XFR excluded) and
  **34917** (neither of its two boxes on 2026-12-17 held its self-pair band: `bench/rpr/RPR-PREREG-AMENDMENT-1.md`; this
  lane reads no speed, but its 60 arms are what its time cap must hold). This attributes nothing to that host's hardware.
- **Time:** on XN3's first box an arm's 34 steps took 94 s on average (36 arms' `wall_s`); the box ran 79 minutes from its
  create to its end with 38 arms. At that pace the setup takes about 11 minutes, the fp32 process about 68, the second load
  and warm-up about 3 and a control round about 3.7: the twelfth control round starts about 2 h 2 min in, against a last
  start of about 2 h 8 min. The control's deadline keeps the whole run inside the cap on a slower host: it then reads fewer
  rounds, or is UNTESTED (below 6). The fp32 process is not cut short to make room for the control.
- **Cost:** the wallclock cap is **2.5 h**; the download is the checkpoint plus the install, counted as 65 GB at 0.02
  USD/GB, as XN3's. **Worst case 2.5 x 1.00 + 65 x 0.02 = 3.80 USD**, under the 6 USD this lane was proposed at. Expected
  about 3 USD (XN3's first box cost 2.12 USD for 79 minutes).
- **Launch before merge:** the box installs the lane head on `registration/xnf` (this registration, then the kit, with
  `main` merged in if `main` moved). No result is cited until this registration and the kit are on `main` with green CI. If
  the lane head's package tree is not `main`'s at launch, or `main`'s package tree when the lane's pull request merges is
  not the one the box installed, the run is void and the spare runs on the new tree.
- **Pre-flight, never a reading:** the kit's CPU tests (a rehearsal of the real box script, both processes, and the real
  reducer on a tiny Qwen3-MoE) and the launcher's `--validate`. A correctness-only run of the kit on an RTX A2000 may precede
  the box.

## Stop rules

- No re-run to move a verdict.
- A failure of the load, the tripwire, the premise, the fetch or the data slice is a refusal, not a result.
- The reducer is self-tested before any receipt exists.
- Anything this document did not foresee is a dated amendment in a sibling file, before the run it affects.
