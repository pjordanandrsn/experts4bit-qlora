# XOF: on OLMoE, does `moe_group = 4` pass XMF's held-out check under the fp32 router, and what does that router cost at `g = 1`? (registered before any run)

Registered 2026-12-18 against experts4bit-qlora `5074728fea863c537391c6cbf23ca9fc5420c01f` (`main`), whose package tree
`experts4bit_qlora/` is `c21188d671c957f6619012384234d92f5826b0fb`. grouped-nf4-gemm is pinned at
`30adb1bfa76f95f9ce4a4c29734b8f36de907eca` (0.51.0, the kernel commit e4b's CI installs).

- **Lane: XOF** (cross-micro-batch dispatch on OLMoE under the fp32 router), named at registration. It has no P-number.
- **Work item: #2292** (it answers #2286, which lane XMF's registration opened on its OLMoE reading). It authorizes
  no run. A run needs an owner line on #2292 naming the box class and a spend ceiling.
- **No package change and no default moves.** The lane measures code already on `main`: the dispatch is
  `layer_major_step(..., moe_group=g)` (#2246) and the fp32 router is lane FRL's bench switch, `bench/frl/frl_router.py`,
  both unchanged. The kit is bench-only, so the box installs a lane head whose package tree is `main`'s.
- **Sources the kit imports unchanged, at `5074728f`** (sha256 of each file):
  - lane XNF's box `bench/xnf/xnf_box.py` (`5e0f89ae56f384504db50f4f3426fd31164b16d5ed65435a508e0048b1acfcfd`): `run_arm`,
    `router_calls`, `write_receipt`, `rounds_of`;
  - lane XNF's reducer `bench/xnf/xnf_reduce.py` (`219302d3e5dbc5be63494533054c0181e0c76d881c38e97705977fbdd6ea4e4d`): its
    statistics (`contrast`, `sd_interval`, `welch`, `t_ppf`) and `_spearman`;
  - XFR's box `bench/xfr/xfr_box.py` (`eda30bfff5c4a56a0bd5d7bddce50483f9b9b74dd209cdd67223abc3d538b64e`): `load`;
  - FRL's switch `bench/frl/frl_router.py` (`d7626f7760fd7a8fdf17f2a14120f930ddf80514c97b68bede4062f6738b8d7d`);
  - XMB's box `bench/xmb/xmb_box.py` (`ca889a865a149f7175f6a127320bea49a9fa84ea5a6c7868d9efde6de975dfd2`): `warmup`, `reset`,
    `run_steps`, `heldout`, the gradient comparison and the version record;
  - P140's fixture `bench/p140/p140_box.py` (`47e887de17a3827e503199a4fba18464f7012290d23e81d0a5ed2b82cde7368a`).
- Lane XMF's kit, which is not on `main`, is cited at `d90d4abcfa528c2db4f7b79c697f2d5fb678f0d1` on `registration/xmf` for
  its held-out rule and its OLMoE row. Nothing of it is imported; what XOF borrows is named below and pinned by the kit's
  tests.
- This text is frozen at the commit that adds it, which is pushed alone on the protected branch `registration/xof` before
  any kit and before any measurement. A change after that is a dated amendment in a sibling file, written before the run it
  affects.
- **One pull request for the lane** (AGENTS.md section 10): it is opened after the run and carries this registration, any
  amendment, the kit, the receipts and the results. None is opened before.

## The question

Lane XMF (#2277) read `xmf-olmoe-5090-1` on 2026-12-18 (one RTX 5090, P140's recipe on allenai/OLMoE-1B-7B-0924-Instruct):
`moe_group = 4` ran 1.395 times as fast (speed LICENSED), but its held-out reading at `g = 4` was **GROSS_FAIL**: XMB's
warm-up guard read a largest relative step-0 loss difference of 0.02096 against the stock forward, above XMB's 1e-2, so the
family read NUMERICS_FALSIFIED. Its 20 held-out draws a arm did not themselves move: means 1.02136 (`g = 1`), 1.02079
(`g = 2`), 1.02027 (`g = 4`). By XMF's rule a GROSS_FAIL is not a contrast and those means are not a reading; they are this
lane's planning input.

Lane XFF (#2275, on `main`, `bench/xff/RESULTS-xff.md`) measured step 0 of the same model and fixture. Under the stock bf16
router grouping changed 603 accumulated routing decisions at `g = 4` and the warm-up guard's gap was 0.02096; under FRL's
fp32 router it changed 0, and the guard read 0.0 at `g = 2` and at `g = 4` (XFF's P2, P4 and P5 HELD on OLMoE).

1. **Under the fp32 router, does `moe_group = 4` pass XMF's held-out check on OLMoE?** XMB's gross checks, then XN3's contrast
   of the 34-step held-out loss against `g = 1`, at 20 draws an arm, against the 0.02 bar.
2. **The same at `g = 2`.**
3. **What does the fp32 router itself cost at `g = 1`?** The held-out loss of `g = 1` under the fp32 router against `g = 1`
   under the bf16 router, 20 draws each, on the same box. On Qwen3-30B-A3B lane XNF reported the fp32 router's `g = 1` mean
   0.0119 above the bf16 router's (Welch's 95% interval 0.0046 to 0.0193; REPORTING there, a reading here).

What is not asked: a speed licence under the fp32 router (speed is REPORTING); any other model, card, recipe, step count or
`g`; a default; a mechanism; the bf16 router at `g = 4` (XMF's reading stands as it is).

## What exists today (read from source at `5074728f`, and from XMF's and XFF's receipts)

- **XNF's box** (`bench/xnf/xnf_box.py`) runs one process per router: XFR's `load` (XMB's load with FRL's `Kit.switch`
  between the load and gradient checkpointing; TF32 off, precision `highest`), XMB's `warmup`, then rounds of arms. An arm
  (`run_arm`, 67-100) is XMB's `reset`, a new AdamW 8-bit optimizer, `run_steps` at `moe_group=g` for 34 steps (2 warm, 32
  timed; P140's recipe), the held-out loss on P140's 16 held rows, every step's losses kept as hex, and per layer the calls
  the router served during the arm (`router_calls`, 61-64: FRL's `router_evidence`). `write_receipt` (103-110) writes FRL's
  receipt to `router_<router>.json` through a temporary file and a rename. `rounds_of` (113-120) groups a tag list by round.
  These four are imported unchanged; XNF's `run`, its arm lists and its recipe are not.
- **XFR's load is family-agnostic:** lane XFF loaded OLMoE through it, unchanged, and FRL's switch rebound all 16 of OLMoE's
  routers (`OlmoeTopKRouter`) with its evidence intact (XFF's receipts). XMB's `warmup`, `reset`, `run_steps` and `heldout`
  ran on OLMoE in XMF's box, unchanged.
- **OLMoE under this recipe** (XMF's `xmf-olmoe-5090-1` records): 16 MoE layers, 16 patched modules, 16 offload handles,
  16 layers on e4b's reentrant checkpoint; 32 stagings at step 0 and 31 at every later step; per step 64 dispatches carrying
  128 micro-batches at `g = 2`, 32 carrying 128 at `g = 4`, none at `g = 1`. An arm took about 28 s (a round of three arms,
  83 to 87 s). The stock router hands on bf16 routing weights (XFF's family table).
- **XMF's held-out rule** (XMF-PREREG.md section 3, at `d90d4abc`): GROSS_FAIL on XMB's G1 (that `g`'s warm-up guard
  `max_rel_diff` above 1e-2) or G2 (any of that `g`'s step-0 gradient cosines against `G1-01`'s below 0.9); otherwise XN3's
  `contrast()` at K draws against the bar 0.02. Its family verdict counts `g = 4` as passing the held-out check when that
  reading is NOISE or WITHIN_BAR_SHIFT (the LICENSED row). XN3's `contrast()` is the same function, byte for byte, that
  `xnf_reduce.py` carries (XNF pins it in `tests/test_xnf_kit.py`).

## The noise, for planning

XMF's OLMoE box drew 20 held-out losses at each of `g` = 1, 2, 4 under the bf16 router: standard deviations 0.00476,
0.00552 and 0.00364; pooled over 57 degrees of freedom, **sigma 0.0047** (95% interval 0.0040 to 0.0058). That is the planning
value. The fp32 router may change the spread (it removes exact ties: 1.7% of OLMoE's decisions under bf16 in XFF's census,
none under fp32); each arm's own spread enters its interval, and nothing is assumed of it.

## The arms and the run

- **Stack (XMF's for OLMoE, XNF's otherwise):** e4b at the launch commit, whose package tree must be `main`'s;
  grouped-nf4-gemm `30adb1bf`; torch 2.8.0+cu128 (the image's), transformers 5.18.0, bitsandbytes 0.50.2,
  `huggingface_hub>=0.23,<2`; allenai/OLMoE-1B-7B-0924-Instruct @ `7f1c97f440f06ce36705e4f2b843edb5925f4498`; P140's data
  slice (sha256 `68e3d31c194ebd8fee4330808a46642f443aecf4e16b78e5eb39fd21b16079c5`), staged from the controller and checked
  on the box. XNF's tripwire, unchanged (it already asserts `OlmoeForCausalLM` in `layer_major.XMB_SUPPORTED`). Every lever at
  its default: the runner refuses any `E4B_*`, `GNF4_*` or `NF4_QLORA_*` variable but the launcher's two pins, as XNF's
  does. Before any fetch, the change's tests on the card: `tests/test_layer_major_xmb.py`, `test_layer_major.py`,
  `test_offload_hold.py`, **72 passed, none skipped** (XNF's count; none of the three files changed between `8796d61a` and
  `5074728f`).
- **Two processes on one box, in this order.** Each is one load by XFR's `load` with its router, a refusal (exit 3) if the
  loaded class is not `OlmoeForCausalLM`, XMB's warm-up, then rounds of arms:
  - **the fp32 process** (`--router fp32`): **K = 20** rounds of `g` = 1, 2, 4, odd rounds in that order and even rounds
    4, 2, 1: 60 arms tagged `F<g>-<round>` (`F1-01`, `F2-01`, `F4-01`, `F4-02`, `F2-02`, `F1-02`, ...). It exits 3 unless
    it ran all 20 rounds.
  - **the bf16 process** (`--router bf16`): up to **K = 20** arms of `g = 1`, tagged `B1-01` to `B1-20`. It starts only after
    the fp32 process exited 0, and only if its deadline is at least 1,800 s away (600 s for the load and the warm-up, and
    20 x `ROUND_S_B` = 60 s). Its deadline is the launcher's deadline less 900 s (2.5 h after the runner's start if none is
    passed). It starts an arm only while at least `ROUND_S_B` remains before that deadline. An error or OOM ends it there.
  - **Alarms:** the fp32 process's is XMB's 6,000 s, or the launcher's deadline less 600 s if that comes first; the bf16
    process's is the launcher's deadline less 600 s.
- **An arm** is XNF's `run_arm`, unchanged. A process's first `g = 1` arm (`F1-01`, `B1-01`) supplies the step-0 gradient
  reference for that process's arms.
- **Each process writes FRL's receipt** (`router_<router>.json`) after its warm-up, after every complete round and at its
  end, by XNF's `write_receipt`; and every record carries the loaded model's class.
- **The kit** (`bench/xof/`): `xof_box.py` (the two processes: XNF's arm, receipt and round helpers and XFR's load by import,
  the class check, the arm lists and the deadline here), `xof_reduce.py` (the rule below: XNF's statistics by import, the
  record checks re-typed for OLMoE's counts), `xof_run.sh` (XNF's runner by named substitution: the model, its floors, the
  staged files, the two processes' schedule), `xof_power.py` (the tables below), `xof_manifest_template.json`,
  `tests/test_xof_kit.py`.

## The rule (`bench/xof/xof_reduce.py`)

**VOID (the whole run), STRICT, on the fp32 process's records:**
- its warm-up record is missing or unreadable, or records a raise;
- any of the 60 fp32 arm records is missing, unreadable, or ended in OOM or an error;
- off-pin stacks or model revision, a card other than compute capability 12.0, stacks that differ across its records, a
  loaded class other than `OlmoeForCausalLM`, or a recipe record other than the registered one (it carries K, both arm
  lists and their order);
- a record whose router is not `fp32`; other than 16 patched modules, 16 offload handles, or 16 layers on e4b's reentrant
  checkpoint, on any record;
- the warm-up's calls other than `g` = 1, 2, 4, or a missing `g = 2` or `g = 4` guard reading;
- an arm that did not start from the snapshot, or whose arm-start memory is more than 16 MiB off the baseline;
- an arm with other than 34 steps, no step-0 gradient comparison, or a held-out loss that is not a finite number;
- stagings other than 32 at step 0 and 31 after; a `g = 1` step with a dispatch counted, a `g = 2` step with other than 64
  dispatches carrying 128 micro-batches, a `g = 4` step with other than 32 carrying 128; a step whose deterministic-gather
  count is not 0;
- **the switch did not take:** `router_fp32.json` missing or unreadable; TF32 on, or precision other than `highest`, at start
  or at the receipt; a probe dtype other than bf16; evidence for other than 16 layers; at any layer, a gate not rebound, no
  call served, logits other than fp32 only, 1% or more of its logits exactly bf16 values (FRL's bar), the copy's weight not
  the bf16 weight upcast bit for bit, not fp32, or trainable, the copy of another class, or routing weights handed on in
  other than bf16;
- **an arm's router calls**, at any of the 16 layers, other than `2 x 34 x ceil(4 / g) + 8` (280, 144 and 76 at `g` = 1, 2,
  4).

**The bf16 process's status** (never VOIDs the run): **UNTESTED** if the fp32 process is VOID; if `warmup_bf16.json` is
missing, unreadable or records a raise, or its calls or guards are not as above; if `router_bf16.json` is missing or
unreadable, fails the TF32 or probe check, has evidence for other than 16 layers, or shows any gate rebound; if any of its
records' stacks differs from the fp32 process's; if any of `B1-01` to `B1-20` is missing, unreadable, ended in OOM or an
error, or fails any record or arm check above (its router `bf16`, its router calls `None` at every layer). Otherwise
**READ**, with 20 draws.

**Otherwise the run is READ.** With `H` a draw's held-out loss: for each arm its mean and its sample standard deviation.

**Gross checks (XMB's, borrowed unchanged), for `g` in {2, 4} under fp32:** the fp32 warm-up guard's `max_rel_diff <= 1e-2`
(G1), and every `F<g>` draw's step-0 gradient cosine against `F1-01`'s at least 0.9 (G2). A failing `g` reads **GROSS_FAIL**,
and its contrast is not read.

**The contrasts** are XN3's `contrast()`, imported unchanged from `xnf_reduce.py` (bar `B = 0.02`, `t1 = t_{0.95, df}`,
`t2 = t_{0.975, df}`, `df = 2 (k - 1)`; at k = 20, `t1 = 1.6860` and `t2 = 2.0244` on 38 df): `EQUIV` iff `|gap| + t1 se
<= B`; `BEYOND` iff `|gap| - t1 se > B`; `SHIFT` iff `|gap| > t2 se`; reading BEYOND_BAR if `BEYOND`, else NOISE (`EQUIV`,
no `SHIFT`), WITHIN_BAR_SHIFT (`EQUIV` and `SHIFT`), SHIFT_UNSIZED (`SHIFT` only) or UNRESOLVED (neither).

- **Questions 1 and 2:** `F<g>` against `F1` at k = 20, for `g` = 4 and 2 (`gap = mean_g - mean_1`). The **answer** for that
  `g`, XMF's held-out check: NOISE and WITHIN_BAR_SHIFT are **PASSES**; BEYOND_BAR is **BEYOND_BAR**; SHIFT_UNSIZED and
  UNRESOLVED are **NOT_PLACED**; GROSS_FAIL.
- **Question 3:** `F1` against `B1` at k = 20 (`gap = mean_F1 - mean_B1`, the fp32 router's held-out cost; a negative gap is
  a gain): the contrast's reading, read only when the bf16 process is READ, else **UNTESTED**. The gap's sign is stated
  with it.
- `F2` against `F4`: DIFFER iff `SHIFT`, else NOT_DISTINGUISHED (REPORTING; not read if either is GROSS_FAIL).

Each test is at its own level; there is no family-wise correction. The intervals assume a process's draws are independent
and roughly normal. A drift through a process would break that: the Spearman correlation of each arm's held-out losses with
the round is reported, and if any is 0.6 or more in absolute value, RESULTS states every reading of that process as
conditional on independence.

**REPORTING (no reading rests on these):** each process's pooled standard deviation and its 95% interval; each arm's
standard deviation and its 20 held-out losses; `N3_K`; whether same-`g` draws have byte-equal step-0 losses and the first step
at which they part; each draw's step-0 gradient comparison; the last step's training loss of each draw; the speed under the
fp32 router (`S_g`, the median of `F1`'s per-arm median step walls over `F<g>`'s) and the router's time at `g = 1` (the
median of `B1`'s per-arm medians over `F1`'s); the guards' readings and the untrained held-out losses; whether the fp32
warm-up's `g = 2` and `g = 4` guards read 0.0 as XFF's did, and whether `B1-01`'s step-0 losses repeat XMF's `G1-01`
(`0x1.3b417cp+0`, `0x1.c028aep+0`, `0x1.689e76p+0`, `0x1.a7ec8ep+0`) byte for byte; and, in RESULTS only, the fp32 gaps
beside XMF's bf16 held-out means (another box, never a reading).

## Power

`bench/xof/xof_power.py` simulates the imported `contrast()` (not a copy): an arm of 20 draws from `N(mu, sigma^2)`, 4,000
draws an entry, each entry from its own generator seeded from "xof", sigma and the gap. Each cell is P(NOISE) / P(PASSES) /
P(SHIFT) at a true gap of 0, 0.0025, 0.005, XNF's 0.0119, 0.0177 and the bar 0.02:

| sigma | 0 | 0.0025 | 0.005 | 0.0119 | 0.0177 | 0.02 |
|---|---|---|---|---|---|---|
| 0.0037 | 0.95 / 1.00 / 0.05 | 0.45 / 1.00 / 0.55 | 0.02 / 1.00 / 0.98 | 0.00 / 1.00 / 1.00 | 0.00 / 0.61 / 1.00 | 0.00 / 0.05 / 1.00 |
| 0.0047 | 0.95 / 1.00 / 0.05 | 0.62 / 1.00 / 0.38 | 0.10 / 1.00 / 0.91 | 0.00 / 1.00 / 1.00 | 0.00 / 0.44 / 1.00 | 0.00 / 0.06 / 1.00 |
| 0.0060 | 0.95 / 1.00 / 0.05 | 0.75 / 1.00 / 0.25 | 0.27 / 1.00 / 0.73 | 0.00 / 0.99 / 1.00 | 0.00 / 0.32 / 1.00 | 0.00 / 0.05 / 1.00 |

**What K = 20 buys:** at the planning sigma a gap of 0 passes XMF's check every time and reads NOISE 95% of the time; a gap
of 0.005 is found (SHIFT) 91% of the time and still passes; XNF's Qwen3 cost of 0.0119 would be found every time. A gap at the
bar itself passes about 6% of the time. PASSES therefore says the 90% interval lies inside 0.02, not that the gap is 0.

## Predictions (written before any data)

- **The noise.** The fp32 process's pooled standard deviation is in [0.003, 0.007], about 80%.
- **The gross checks.** The fp32 warm-up's `g = 2` and `g = 4` guards read exactly 0.0 as XFF's did, about 85% (the same model,
  fixture, switch and stack, but XMB's warm-up is not XFR's); both under 1e-2, about 95%.
- **Question 1 (`g = 4`):** PASSES about 85%, NOT_PLACED about 4%, BEYOND_BAR about 1%, GROSS_FAIL about 3%, the run VOID
  about 7%.
- **Question 2 (`g = 2`):** PASSES about 85%, the rest as question 1.
- **Question 3:** NOISE about 40%, WITHIN_BAR_SHIFT about 40% (a cost if anything: XNF's sign on Qwen3), SHIFT_UNSIZED or
  BEYOND_BAR about 3%, UNRESOLVED about 2%, UNTESTED (the bf16 process, or the run VOID) about 15%. OLMoE's bf16 router ties
  on far fewer decisions than Qwen3's (1.7% against 9.48%), so its fp32 router should move training less than XNF saw.
- **Drift.** Every arm's round trend has |Spearman| below 0.6, about 85%.
- **REPORTING.** `S_4` under the fp32 router in [1.25, 1.50], about 70% (XMF's bf16 1.395). The fp32 router's `g = 1` step
  within 3% of the bf16 router's, about 70%. `B1-01`'s step-0 losses repeat XMF's `G1-01`, about 90%.

## What a result licenses

| outcome | licence | not licensed |
|---|---|---|
| Q1 PASSES | On OLMoE-1B-7B-0924-Instruct, P140's recipe, one RTX 5090: under FRL's fp32 router, `moe_group = 4` passes XMF's held-out check (XMB's gross checks held, and the 90% interval of the 34-step held-out gap against `g = 1` lies inside 0.02). With XMF's bf16 speed reading it supports proposing `moe_group = 4` with the fp32 router there, under its own registration. | A zero gap; any default; other models, recipes, steps, seeds or cards; a speed licence under the fp32 router; that the bf16 router at `g = 4` is safe or unsafe beyond XMF's reading; that the fp32 router is a package feature (it is a bench switch). |
| Q1 BEYOND_BAR | Under the fp32 router, `g = 4` moves OLMoE's held-out loss beyond 0.02 there. | A mechanism. |
| Q1 NOT_PLACED | The gap and its interval, recorded. | That it passes or fails the check. |
| Q1 GROSS_FAIL | An issue on the grouped path under the fp32 router on OLMoE, before any other run. | Any contrast at that `g`. |
| Q2 (any) | The same as Q1's row, at `g = 2`. | Anything the `g = 4` rows do not license. |
| Q3 NOISE | No held-out cost (or gain) of the fp32 router at `g = 1` is found there; the 90% interval lies inside 0.02. | A zero difference; other models; that the two routers train alike beyond 34 steps. |
| Q3 WITHIN_BAR_SHIFT | The fp32 router moves OLMoE's 34-step held-out loss at `g = 1`, inside 0.02, in the stated direction. | A mechanism; that the move matters beyond this recipe. |
| Q3 SHIFT_UNSIZED / BEYOND_BAR / UNRESOLVED | As the reading says, with its interval. | Anything else. |
| Q3 UNTESTED | The fp32 readings stand; the router's cost is not read. | Any same-host comparison of the routers. |
| VOID | Nothing. A spare may run under the flicker rule; anything else is an amendment naming the cause. | |

No claim is added to `docs/claims.json` by this document. No reading moves a default, a gate or a registered claim.

## Consequence, registered now

- **Q1 PASSES and Q3 NOISE or WITHIN_BAR_SHIFT:** RESULTS records it and answers #2286 there. An issue may propose making the
  fp32 router available to `moe_group > 1` training as a package option (today it is only FRL's bench switch), under its own
  registration and pull request; no default changes on this lane.
- **Q1 PASSES and Q3 SHIFT_UNSIZED, BEYOND_BAR or UNRESOLVED:** RESULTS records both; #2286 stays open with the router's cost
  as its question.
- **Q1 BEYOND_BAR, NOT_PLACED or GROSS_FAIL:** RESULTS records it; #2286 stays open with this reading.
- **VOID:** two consecutive VOID or HARNESS_ERROR results (HARNESS_ERROR is the launcher's outcome for a run that ends without
  the reducer's `verdict.json`) stop the lane until an amendment simplifies the kit.

## Runs, cost and the guards

- **Run ids:** `xof-olmoe-5090-1` is the reading; `xof-olmoe-5090-2` and `xof-olmoe-5090-3` are spares under the flicker rule
  (an id refused before the create, or refused by the box before the fp32 process, is consumed and is not an attempt).
- **Box:** one RTX 5090, compute capability 12.0, at most **1.00 USD/h** including storage, at least 60 GB free disk (the box
  refuses less, rc 13) and 64 GiB of host RAM (rc 16), XMF's OLMoE floors. Vast machines excluded: **56838** and **34917**
  (the maintainer's list for this card class: `bench/rpr/RPR-PREREG.md`, `bench/rpr/RPR-PREREG-AMENDMENT-1.md`), **140737**
  (stayed `loading` and never ran `bpf-5090-2`, `bench/bpf/BPF-PREREG-AMENDMENT-2.md` on `registration/bpf`) and **19317**
  (its Hugging Face download under the launcher's floor on `bpf-5090-3`, BPF's Amendment 3). This lane reads no speed; the
  exclusions only keep its boxes off hosts that failed to start.
- **Time:** at XMF's pace (an arm about 28 s) the fp32 process takes about 30 minutes with its load and warm-up and the bf16
  process about 12; with the install, the premise and the 14 GB fetch, about 1 hour from the create. The bf16 process's
  deadline keeps the run inside the cap on a slower host: it then reads fewer than 20 draws and Q3 is UNTESTED. The fp32
  process is not cut short to make room for it.
- **Cost:** the wallclock cap is **2.5 h**; the download is the checkpoint plus the install, counted as 20 GB at 0.02 USD/GB,
  as XMF's OLMoE box. **Worst case 2.5 x 1.00 + 20 x 0.02 = 2.90 USD a box.** Lane ceiling **8 USD**, spares included: a spare
  launches only if the spend so far plus its worst case stays within it.
- **Launch before merge:** the box installs the lane head on `registration/xof` (this registration, then the kit, with `main`
  merged in if `main` moved). No result is cited until this registration and the kit are on `main` with green CI. If the lane
  head's package tree is not `main`'s at launch, or `main`'s package tree when the lane's pull request merges is not the one
  the box installed, the run is void and a spare runs on the new tree.
- **Pre-flight, never a reading:** the kit's CPU tests (a rehearsal of the real box script, both processes, and the real
  reducer on a tiny OLMoE) and the launcher's `--validate`.

## Stop rules

- No re-run to move a verdict.
- A failure of the load, the class check, the tripwire, the premise, the fetch or the data slice is a refusal, not a result.
- The reducer is self-tested before any receipt exists.
- Anything this document did not foresee is a dated amendment in a sibling file, before the run it affects.
