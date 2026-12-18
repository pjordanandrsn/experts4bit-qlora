# XMF: does cross-micro-batch MoE dispatch speed up OLMoE and Mixtral, and at what held-out cost? (registered before any run)

Registered 2026-12-17 against experts4bit-qlora `49cd7115893210ebdc9d8d8dd6581c940236a7c3` (`main`), which holds the change
under test, `layer_major_step(..., moe_group=g)` (#2246, lane XMB, #2245). grouped-nf4-gemm is pinned at
`30adb1bfa76f95f9ce4a4c29734b8f36de907eca` (0.51.0, the kernel commit e4b's CI installs).

- **Lane: XMF** (XMB across families), named at registration. It has no P-number.
- **Work item: #2277.** It authorizes no run. A box needs an owner line on #2277 that names it, the box class and a spend
  ceiling.
- **No package change.** The lane measures code already on `main`, so under AGENTS.md section 10 it is its own feature: one
  pull request, opened after its run, carrying this registration, any amendment, the kit, the receipts and the results.
- **The launch commit** is the lane head on `registration/xmf` at launch: this registration, then the kit, with current
  `main` merged in. The box installs it, so its package tree is `main`'s at the launch commit. No tree hash is registered
  here; each box's `registration.json` records the tree it installed, and the launch clause under "Runs" reads against it.
- This text is frozen at the commit that adds it, which is pushed alone on `registration/xmf` before any measurement
  exists. A change after that is a dated amendment in a sibling file, pushed alone, before the run it affects.
- No default moves on this lane.

## The question

On P140's configuration (experts offloaded to pinned host RAM, `enable_fast_train(dgrad=True)`, P140's recipe and data,
`layer_major_step`, one RTX 5090), for each of two more MoE families:

1. **Speed.** Is `layer_major_step` faster with `moe_group=4` than with `moe_group=1`, by at least what XMB's dispatch
   arithmetic, carried to the family, says it must save?
2. **Held-out cost.** Does the held-out loss after 34 steps at `moe_group=4` lie within 0.02 of `moe_group=1`'s, beyond it,
   or neither (XN3's contrast)? For OLMoE, the same for `moe_group=2`, and `g = 2` against `g = 4`.

The families, at the revisions lanes RFM, HTG and RPF pin:

| family | checkpoint @ revision | class | MoE layers n | experts, top-k | hidden, expert intermediate | held-out arms |
|---|---|---|---|---|---|---|
| OLMoE | `allenai/OLMoE-1B-7B-0924-Instruct` @ `7f1c97f440f06ce36705e4f2b843edb5925f4498` | `OlmoeForCausalLM` | 16 | 64, 8 | 2,048, 1,024 | `g` = 1, 2, 4 |
| Mixtral | `mistralai/Mixtral-8x7B-Instruct-v0.1` @ `eba92302a2861cdc0098cc54bc9f17cb2c47eb61` | `MixtralForCausalLM` | 32 | 8, 2 | 4,096, 14,336 | `g` = 1, 4 |

Mixtral's `g = 2` runs only in the warm-up's guard: its held-out rounds do not fit the box's time cap (under "Runs").

What is not asked: any other model, card, recipe or `g`; the stock accumulation loop; a default; why a gap exists, if one
does; anything about Qwen3-30B-A3B, which is XMB's and XN3's. No pooled verdict is formed across families.

## Both families can run `moe_group > 1` (read from source at `49cd7115`)

- `layer_major.XMB_SUPPORTED` (`engines/layer_major.py` 83) names both classes, so `_refuse_xmb` (209) does not refuse them
  by class.
- Its other refusals: dense offload (215), no expert block to defer, hooks on a decoder layer or its block. P140's load uses
  expert offload only (`load_moe_4bit_streaming(..., offload=True, pin=True)`), as XMB's did on Qwen3-30B-A3B, and installs
  no forward hooks; the loader stores both families' experts under `ExpertsLoRA`, which `_moe_child` finds by structure.
- `tests/test_layer_major_xmb.py`'s `test_other_families_split_is_the_stock_forward` checks the split on both families'
  decoder layers (stock modules, CPU). On the box the warm-up's split guard checks it on the real model, and the premise
  runs that file.
- Neither family has run `moe_group > 1` at full size before. Both have run `layer_major_step` at `g = 1` at full size on the
  RTX 5090 at this recipe (lane RPF, `bench/rpf/RESULTS-rpf.md`).

**The expert GEMM route differs by family.** grouped-nf4-gemm chooses its training route per call
(`kernel/nf4_qlora.py` 248 at `30adb1bf`): on a card other than sm_90, a call with 1 to `DENSE_AUTO_MAX_GROUPS = 16` present
experts takes the **dense route** (`kernel/nf4_route.py` 42): each present expert is dequantized to bf16 alone and multiplied
with `torch.mm`, forward and dgrad (`dense_forward` 286, `dense_dgrad` 310). Above 16 the fused kernels run.
- **OLMoE** (top-8 of 64): every call has far more than 16 present experts, so the fused kernels, as on Qwen3-30B-A3B.
- **Mixtral** (top-2 of 8): every call has at most 8, so the dense route. Each present expert in each call pays a fixed
  decode and read of its weights, whatever its rows. This is what `moe_group=4` amortizes on Mixtral.

## The run (`bench/xmf/`)

- **Stack (XMB's):** e4b at the launch commit; grouped-nf4-gemm `30adb1bf`; torch 2.8.0+cu128 (the image's), transformers
  5.18.0, bitsandbytes 0.50.2, `huggingface_hub>=0.23,<2`; the family's checkpoint at its revision; P140's data slice
  (alpaca `train[:400]`, sha256 `68e3d31c194ebd8fee4330808a46642f443aecf4e16b78e5eb39fd21b16079c5`), staged from the
  controller and checked on the box. Every lever at its default: the runner refuses any `E4B_*`, `GNF4_*` or `NF4_QLORA_*`
  variable but the launcher's two pins, as XMB's does. `CUBLAS_WORKSPACE_CONFIG` is unset by the runner (XMB's environment;
  RPF's boxes set it) and recorded by the box.
- **The model (XMB's `load`, P140's):** bf16, r 16 / alpha 16, NF4 experts offloaded and pinned,
  `gradient_checkpointing_enable(use_reentrant=False)`, then `enable_fast_train(dgrad=True)`, which must patch n modules and
  route n layers through e4b's reentrant checkpoint. RPF's family checks: the checkpoint loads as the family's class, and
  Mixtral's `router_jitter_noise` is 0.
- **Recipe (P140's):** seq 2048, micro-batch 2 x accumulation 4, weights 1/4, AdamW 8-bit at lr 2e-4, seed 3407, 34 steps
  (2 warm, 32 timed), the held-out loss on P140's 16 held rows. P140's `encode`, `micro_batches`, `pad` and `weights_of`
  (`bench/p140/p140_box.py`) by import, so the plan is P140's to the byte under each family's tokenizer.
- **One process, one load, in this order** (`xmf_box.py`):
  1. **XMB's warm-up** (`bench/xmb/xmb_box.py`'s `warmup`, by import): the untrained held-out loss; P140's stock forward and
     backward on step 0's first micro-batch; the gradient self-comparison; `layer_major_step` on step 0's micro-batches at
     `g` = 1, 2, 4, the model taken out of `_XMB_VERIFIED` before `g = 4` so its guard runs too, `XMB_STATS["guard"]` copied
     after each. A raise is recorded and nothing after it runs.
  2. **The speed run** (lane RPX's design, `bench/rpx/rpx_box.py`'s `speed_run` and `present` with two arms in place of
     four): one trajectory of 34 steps. At each step the four micro-batches are padded once and **presented four times**,
     `G1` (`moe_group=1`) and `G4` (`moe_group=4`), draws `a` and `b`, at the same parameters; then one optimizer step on
     the last presentation's gradients. A presentation is `zero_grad` and one `layer_major_step`, its wall CUDA-synchronised
     at both ends (it leaves out the optimizer step). The order at step `s` is row `s mod 2` of the 2 x 2 Williams square
     (`G1 G4`, then `G4 G1`), in order and then reversed; the first half is the `a` draws when `floor(s / 2)` is even, else
     the `b` draws. Step 0 is `G1_a G4_a G4_b G1_b`. Over any four consecutive steps each (arm, draw) takes each position
     once; the 32 timed steps are eight such blocks. At step 0, after each wall, every presentation's adapter gradients are
     compared with `G1_a`'s (XMB's comparison). Per presentation: the wall, the four losses' hex, the stagings, the peak
     allocated memory, `XMB_STATS`'s dispatch counters and grouped-nf4-gemm's route and tile counters as deltas. A raise anywhere
     in the speed run (a presentation, the reset, the optimizer, the gradient comparison) is recorded with where it happened
     and ends the speed run; the held-out rounds still run.
  3. **The held-out rounds** (lane XN3's arm, `bench/xn3/xn3_box.py`'s `run_arm` on `registration/xn3`, without its
     deterministic pair): K = 20 rounds. A round runs every held-out arm of the family once, odd rounds in the order of the
     table above, even rounds reversed (OLMoE `G1-01 G2-01 G4-01 G4-02 G2-02 G1-02 ...`; Mixtral `G1-01 G4-01 G4-02 G1-02
     ...`). An arm is XMB's: a reset, a new AdamW 8-bit, 34 steps of `layer_major_step` at its `g` (XMB's `run_steps`), the
     held-out loss. `G1-01`'s step-0 adapter gradients are the reference every arm's step 0 is compared with. Each arm keeps
     every step's losses as hex, its held-out loss as a float and hex, and its start time. An OOM or any other raise in an
     arm (its reset and optimizer included) is recorded in the arm's record and ends the rounds. Every arm is reseeded to
     3407 from the same snapshot, so two draws of one arm differ only by the run-to-run nondeterminism of the backward (XN3,
     "What a draw is"): a draw is not a seed.
- **A reset** is P140's (XMB's `reset`): adapters restored from the host snapshot, gradients `None`, every offloaded layer
  evicted, garbage collected, the allocator cache emptied, the peak counter reset, the seeds reset.
- **The deadline rule.** Before each round the box estimates its time and starts it only if it would end before the stop
  time the runner gives it (the box's deadline less 900 s). The estimate is 1.25 times the longest round so far; before the
  first round, 1.5 x the sum over the round's arms of (34 x the speed run's median timed wall for the arm's `g`, `G1`'s for
  `g = 2`, + 30 s); if the speed run has no timed walls, the family's reference step below (RPF's) stands in for every
  arm's wall. A stop is written to `heldout_stop.json` with the rounds done. The stop depends only on time, never on a loss,
  so the rounds that ran are read as registered at their number, K' (under "The rule"); an odd K' leaves the last round's
  order unpaired, which RESULTS reports. The runner's own process alarm stays as the hard end.

**Premise.** On the box, at the launch commit, before the fetch: `tests/test_layer_major_xmb.py`, `test_layer_major.py`,
`test_offload_hold.py` (XMB's 72) and `test_rpf_families.py` (RPF's 10: the two families through the real loader with
offloaded NF4 experts) must pass with exactly **82** passed and none skipped. 82 is the count of those four files at
`49cd7115` on CPU (Python 3.11), none skipped; if `main` changes them before launch, the kit's commit or an amendment says so
before any box.

## The speed arithmetic (`bench/xmf/xmf_census.py`)

XMB's model (`bench/xmb/XMB-PREREG.md`, "Predictions", S_4's band) carried to each family. `moe_group` changes no copy, so
only per-dispatch work can move. Two parts of it, each a saving per layer-major step in seconds:

- **The expert GEMMs' fixed cost per dispatch.**
  - **OLMoE (fused):** XMB's cost rule, `sum over present groups of ceil(m_e / BLOCK_M) x (96 + BLOCK_M)`, over the forward,
    the recompute (the rule's `BLOCK_M`) and the dgrad (`BLOCK_M` 32), gives R_g, the cost at `g` over the cost at `g = 1`.
    The time it multiplies is XMB's share of the fused base GEMMs, 0.15 to 0.41 of P140's 2.597 s step, carried to OLMoE as
    absolute time and scaled by the GEMM work: layers x cost units at `g = 1` x the expert's 3 x hidden x intermediate,
    OLMoE's over Qwen3-30B-A3B's (0.269 with uniform routes, 0.321 skewed). Saving = that time x (1 - R_g).
  - **Mixtral (dense):** saving = (present-expert calls a step at `g = 1` minus at `g`) x 3 passes x 32 layers x the fixed
    time of one present expert's call, its bytes over the card's bandwidth. Bytes per expert element: the NF4 read and its
    absmax (0.5625 B), the bf16 write (2 B) and `torch.mm`'s read of that copy (2 B), 4.5625 B; the low end takes the down
    projection's copy (the smaller) as read back from cache (2.5625 B for its elements). Bandwidth from an assumed 1.2 TB/s
    to the RTX 5090's specified 1.792 TB/s. So 0.383 to 0.670 ms per present expert per call. The rows' own products are
    taken as unchanged by `g` (a taller `torch.mm` can only be as efficient or more: this lowers no low end).
- **Host work per dispatch** (XMB's h, 0 to 0.15 of P140's step) carried as absolute time scaled by the layer count (n / 48),
  falling to 1/g: at most 0.130 s (OLMoE) and 0.260 s (Mixtral) at `g = 1`.

Routes are drawn as XMB drew them (`numpy.random.default_rng(0)`, a fresh generator per draw kind; each token takes k
distinct experts, uniform, or by one Dirichlet(0.3) popularity draw per step); the low end is the lower of the two kinds
with h = 0, the high end the higher with the most host work. The positions are each family's P140 plan
(`bench/xmf/xmf_positions.json`, from the pinned tokenizers: padded tokens per step OLMoE 322 to 1,686, mean 852.6, widest
micro-batch 828; Mixtral 394 to 1,854, mean 931.2, widest 926; RPF's table, reproduced). The same code reproduces XMB's
Qwen3-30B-A3B R_4 of 0.408 (uniform) and 0.515 (skewed).

| family | `g` | saving low, s | saving high, s | reference `g = 1` step, s | S at the low end | S at the high end |
|---|---|---|---|---|---|---|
| olmoe | 2 | 0.031 | 0.152 | 1.0242 | 1.031 | 1.175 |
| olmoe | 4 | 0.044 | 0.236 | 1.0242 | 1.045 | 1.300 |
| mixtral | 2 | 0.454 | 1.159 | 3.1814 | 1.167 | 1.573 |
| mixtral | 4 | 0.687 | 1.738 | 3.1814 | 1.275 | 2.204 |

The reference step is orientation only, never a bar: the mean of RPF's two flag-off layer-major medians on the RTX 5090 at
this recipe (`rpf-olmoe-5090-2`, `rpf-mixtral-5090-r1`; their walls include the optimizer step, this lane's speed wall does
not). On the box the band is turned into S with the run's own `G1` medians.

**What it sets:**
- **The licence bar on the saving, per family:** the arithmetic's low end at `g = 4`, rounded down to the millisecond:
  **0.044 s** (OLMoE) and **0.686 s** (Mixtral).
- **XMB's speed bar, borrowed (the number):** S_4 at least **1.05**, the smallest gain XMB would document an opt-in lever
  for. On OLMoE it binds (its arithmetic's low end is S 1.045 at the reference step); on Mixtral the saving bar does.
- **The REPORTING band:** the saving from the low to the high end (OLMoE 0.044 to 0.237 s, Mixtral 0.686 to 1.738 s, the
  high end rounded up), and S below, inside or above it.

**What could put a family under its bar:** a fused GEMM share far under XMB's on OLMoE, or device time saved but hidden
behind the host or the copies; on Mixtral, a decode-and-read faster than the bytes allow (an L2 that holds more than the down
projection's copy), or a route other than the dense one (which the box records and the rule checks: "the route premise").

## The rule (`bench/xmf/xmf_reduce.py`)

**1. The whole run** (STRICT, first that applies):
- **VOID:** the warm-up record is missing or unreadable; off-pin stacks (torch, transformers, bitsandbytes, the kernel
  commit) or model revision; a card other than an RTX 5090 at compute capability 12.0; `CUBLAS_WORKSPACE_CONFIG` set on
  any record; stacks that differ across records; a recipe record
  other than the registered one (it names the family, K, K_MIN = 12, the arms and every tag in order); a class other than
  the family's; other than n patched modules, n offload handles or n layers on e4b's reentrant checkpoint, on any record;
  the warm-up's `g = 1` call raised anything, or any call raised anything but the two below; the warm-up's calls other than
  `g` = 1, 2, 4; a missing `g = 2` or `g = 4` guard reading.
- **SPLIT_INEXACT:** the warm-up's `g = 2` or `g = 4` call raised `LayerMajorDriftError` (the split's own guard).
- **REFUSED_MEMORY:** the warm-up's `g = 2` or `g = 4` call ran out of memory.

**2. The speed reading** (first that applies):
- **VOID:** the speed record missing or unreadable; a raise in it (an out-of-memory error in a `G4` presentation is
  **REFUSED_MEMORY**); it did not start from the snapshot, or its start memory is more than 16 MiB off the baseline; other
  than 34 steps; a step whose presentations are not the registered order; stagings other than 2n for the first
  presentation and 2n - 1 for every later one; engagement other than 0 dispatches at `G1` and 2n dispatches carrying 8n
  micro-batches at `G4` on any presentation; a presentation without a wall; a step-0 presentation without its gradient
  comparison; step 0's `G1` presentations, or its `G4` ones, without byte-equal losses.
- **GROSS_FAIL:** a `G4` step-0 global gradient cosine against `G1_a`'s below **0.9** (XMB's G2).
- **REFUSED_MEMORY:** a `G4` timed presentation's peak above **24 GiB** (XMB's M_4 bar).
- **UNTESTED:** a self-pair, `median_s(X_b(s) / X_a(s))` for `X` in `G1`, `G4` over the 32 timed steps, outside
  **[0.98, 1.02]** (RPX's band, borrowed; `rpx-5090-1` read 0.998 to 1.002). Never a wider bar.
- **UNTESTED (route):** the route premise fails: on some timed presentation, OLMoE recorded a dense-route call or no fused
  prefill launch, or Mixtral recorded a fused prefill launch or no dense-route call.
- With `S_x = median_s(G1_x(s) / G4_x(s))` and `D_x = median_s(G1_x(s) - G4_x(s))` per draw `x`, `S_4 = min(S_a, S_b)` and
  `D_4 = min(D_a, D_b)`:
  - **NO_GAIN:** `S_4 < 1.05`;
  - **LICENSED:** `S_4 >= 1.05` and `D_4 >=` the family's saving bar;
  - **SHORT:** `S_4 >= 1.05` and `D_4 <` the bar: a gain, short of the arithmetic's low end.
- REPORTING: each draw's S and D, the four medians, the band in S, the timed peaks and `G4` minus `G1`, the route census.

**3. The held-out reading**, for each `g > 1` of the family against `g = 1` (first that applies):
- **REFUSED_MEMORY:** an OOM in a `g > 1` arm, with no other arm raising and no record unreadable (for that `g`; the other
  reads VOID). It comes first: an OOM arm always fails the rounds' terms below (it has no 34 steps, the rounds stop on it).
  An OOM in a `g = 1` arm is VOID.
- **The rounds.** K' is the number of complete rounds from round 1 on (every arm of the round has a record). VOID if an arm
  record exists after round K', if an arm is unreadable, if an arm raised anything but an OOM, if K' < 20 and
  `heldout_stop.json` does not record a deadline stop after exactly K' rounds, or if any arm in rounds 1 to K' did not start
  from the snapshot, is more than 16 MiB off the baseline, has other than 34 steps, stages other than 2n then 2n - 1, has
  engagement other than XMB's counts at its `g` (`G2`: 4n dispatches carrying 8n micro-batches a step), has no step-0
  gradient comparison or no finite held-out loss.
- **UNREAD_DEADLINE:** K' < K_MIN = 12 after a deadline stop.
- **GROSS_FAIL:** XMB's G1 (that `g`'s warm-up guard `max_rel_diff` above 1e-2) or G2 (any of that `g`'s K' step-0 cosines
  against `G1-01`'s below 0.9).
- Otherwise **XN3's contrast at K' draws** (`contrast()`, copied byte for byte from `bench/xn3/xn3_reduce.py` at
  `registration/xn3` `a1e2d486`: the lines from its `# --- statistics --` header to the line before its `# --- records --`
  header, sha256 `c146791ffb6d18839273857a510526ceef2b21705e42cef6e7f4417ef39bc067`): `gap = mean_g - mean_1`,
  `se = sqrt((sd_1^2 + sd_g^2) / K')` on `2 (K' - 1)` degrees of freedom, bar `B = 0.02` (XMB's N3 bar, borrowed through
  XN3: the number, in held-out loss), `t1 = t_{0.95}`, `t2 = t_{0.975}`; `EQUIV`: `|gap| + t1 se <= B`; `BEYOND`:
  `|gap| - t1 se > B`; `SHIFT`: `|gap| > t2 se`. At K' = 20, `t1 = 1.6860` and `t2 = 2.0244` on 38 df.

  | `EQUIV` | `BEYOND` | `SHIFT` | reading |
  |---|---|---|---|
  | no | yes | (any) | **BEYOND_BAR** |
  | yes | no | no | **NOISE** |
  | yes | no | yes | **WITHIN_BAR_SHIFT** |
  | no | no | yes | **SHIFT_UNSIZED** |
  | no | no | no | **UNRESOLVED** |

- **OLMoE only:** `g = 2` against `g = 4`, **DIFFER** iff `SHIFT`, else **NOT_DISTINGUISHED**; not read if either `g` is
  GROSS_FAIL. Reported beside it, as XN3's: whether `|mean_2 - mean_1| > |mean_4 - mean_1|`.
- Each test is at its own level; there is no family-wise correction. The intervals assume the K' draws of an arm independent
  and roughly normal (they share a process and a start, as XN3's did); the Spearman correlation of each `g`'s held-out losses with the round is reported, and if any is 0.6
  or more in size, RESULTS states every held-out reading of that family as conditional on independence.
- REPORTING: the pooled same-arm standard deviation and its 95 % chi-square interval; each arm's draws, mean and standard
  deviation; whether each `g`'s step-0 losses are byte-equal across draws; the timed peaks; S_g from the per-arm medians
  (contiguous arms, XN3's REPORTING speed, the only S for OLMoE's `g = 2`).

**Every gate fails closed** (cross-lane rule 7): a record that is not a JSON object is unreadable; a wall, peak, cosine,
held-out loss or guard reading that is not a finite number (a bool is not), or step-0 losses other than four, fails its
gate; and any exception while reading the records reads VOID with its reason.

**4. The family's verdict, for `moe_group = 4`** (first row that applies):

| condition | verdict |
|---|---|
| a whole-run term (1) | VOID, SPLIT_INEXACT or REFUSED_MEMORY |
| G1 fails at `g = 4`, or the speed reading or the `g = 4` held-out reading is GROSS_FAIL | **NUMERICS_FALSIFIED** |
| the speed reading or the `g = 4` held-out reading is REFUSED_MEMORY | **REFUSED_MEMORY** |
| the speed reading is VOID, UNTESTED, NO_GAIN or SHORT | that reading |
| speed LICENSED; held-out NOISE or WITHIN_BAR_SHIFT | **LICENSED** |
| speed LICENSED; held-out BEYOND_BAR | **HELDOUT_BEYOND** |
| speed LICENSED; held-out SHIFT_UNSIZED, UNRESOLVED, UNREAD_DEADLINE or VOID | **LICENSED_SPEED_ONLY** |

OLMoE's `g = 2` held-out reading and its `g = 2` against `g = 4` reading are reported beside the verdict and carry their own
consequences; `g = 2` has no speed licence here.

**HARNESS_ERROR** is the launcher's outcome for a run that ends without the reducer's `verdict.json`; it is not a reducer
verdict.

## How K was chosen (`bench/xmf/xmf_power.py`)

The planning standard deviation of one draw's held-out loss is **0.022**: the upper end of the 95 % interval of lane XN3's
pooled same-arm standard deviation, 0.0168 on 33 df, interval [0.0135, 0.0221] (0.02206, taken at two figures), from
`xn3-5090-2`'s `verdict.json`, "sigma". That pull request (#2276, head `9a3fd38c`) had not merged when this was written: the
number is used as a planning input only, cited as no result. That is Qwen3-30B-A3B's spread. The only spread measured on these
families is smaller: the four flag-off and flag-on held-out losses of each RPF box (route-plan reuse does not change a value,
RPF P1) have sample standard deviations 0.0075 and 0.0063 (OLMoE's two boxes) and 0.0062 (Mixtral), 3 df each; the table
shows 0.007 as well. Their within-box order (flag-off arms first and last) may hold a position effect, so they set nothing.

`xmf_power.py` simulates the shipped `contrast()` at K draws an arm (XN3's method: an arm's mean `N(mu, sigma^2 / K)`, its
variance `sigma^2 chi2_{K-1} / (K - 1)`; 20,000 draws an entry from `random.Random("2277/<K>/<sigma>/<delta>")`). Each cell
reads `P(EQUIV) P(BEYOND) P(SHIFT)`:

| sigma | K | delta 0 | delta 0.01 | delta 0.02 | delta 0.03 | delta 0.04 |
|---|---|---|---|---|---|---|
| 0.007 | 12 | 1.00 0.00 0.05 | 0.96 0.00 0.92 | 0.05 0.05 1.00 | 0.00 0.96 1.00 | 0.00 1.00 1.00 |
| 0.007 | 16 | 1.00 0.00 0.05 | 0.99 0.00 0.97 | 0.05 0.05 1.00 | 0.00 0.99 1.00 | 0.00 1.00 1.00 |
| 0.007 | 20 | 1.00 0.00 0.05 | 1.00 0.00 0.99 | 0.05 0.05 1.00 | 0.00 1.00 1.00 | 0.00 1.00 1.00 |
| 0.007 | 24 | 1.00 0.00 0.05 | 1.00 0.00 1.00 | 0.05 0.05 1.00 | 0.00 1.00 1.00 | 0.00 1.00 1.00 |
| 0.0168 | 12 | 0.76 0.00 0.05 | 0.40 0.00 0.29 | 0.05 0.05 0.80 | 0.00 0.41 0.99 | 0.00 0.88 1.00 |
| 0.0168 | 16 | 0.90 0.00 0.05 | 0.50 0.00 0.37 | 0.05 0.05 0.91 | 0.00 0.50 1.00 | 0.00 0.95 1.00 |
| 0.0168 | 20 | 0.96 0.00 0.05 | 0.58 0.00 0.45 | 0.05 0.05 0.96 | 0.00 0.58 1.00 | 0.00 0.98 1.00 |
| 0.0168 | 24 | 0.98 0.00 0.05 | 0.65 0.00 0.52 | 0.05 0.05 0.98 | 0.00 0.65 1.00 | 0.00 0.99 1.00 |
| 0.022 | 12 | 0.39 0.00 0.05 | 0.23 0.00 0.19 | 0.05 0.05 0.56 | 0.00 0.29 0.89 | 0.00 0.69 0.99 |
| 0.022 | 16 | 0.62 0.00 0.05 | 0.33 0.00 0.24 | 0.05 0.05 0.70 | 0.00 0.35 0.96 | 0.00 0.81 1.00 |
| 0.022 | 20 | 0.77 0.00 0.05 | 0.40 0.00 0.29 | 0.05 0.05 0.80 | 0.00 0.41 0.99 | 0.00 0.88 1.00 |
| 0.022 | 24 | 0.85 0.00 0.05 | 0.46 0.00 0.34 | 0.05 0.05 0.87 | 0.00 0.46 1.00 | 0.00 0.92 1.00 |

**The rule for K:** the smallest K in {12, 16, 20, 24} for which a true gap of 0.02 reads SHIFT at least 80 % of the time
at the planning sigma 0.022, as `xmf_power.py`'s seeded simulation evaluates it. **K = 20** (0.80175 there; K = 16 gives
0.6963). That is at the threshold, not above it: the simulation's own error is about 0.003, and the review's 4,000,000-draw
run read 0.7998. Said plainly, K = 20 gives this gap about an 80 % chance at sigma 0.022; K = 24 (0.87) did not fit
Mixtral's box. At XN3's point estimate 0.0168, K = 20 detects that gap 0.96 of the time, and a true gap of 0 meets EQUIV
0.96 of the time.

**Both families get K = 20.** Mixtral's 40 arms are the bulk of its box (under "Runs"). If its host is slower than the run's
allowance, the deadline rule cuts its rounds instead of the box; at the floor K' = 12 (XN3's K) the same gap reads SHIFT
0.56 of the time at sigma 0.022, 0.80 at 0.0168 and 1.00 at 0.007. What K = 20 does not buy: a true gap near the bar itself
is not placed against it by any K here (EQUIV and BEYOND each about 5 % at 0.02), and reads mostly SHIFT_UNSIZED.

## Predictions (written before any data)

- **The warm-up.** Both split guards pass on both families (no SPLIT_INEXACT), about 92 %. G1 holds at `g = 4` (the guard's
  grouped losses within 1e-2 of the stock forward's), about 88 % per family (XMB's Qwen3 reading was 0.0094, near the bar).
- **The route premise** holds on both families, about 92 %.
- **OLMoE speed:** LICENSED (S_4 at least 1.05 and a saving of at least 0.044 s) about 60 %, NO_GAIN about 20 %, UNTESTED
  about 5 %, NUMERICS_FALSIFIED about 5 %, a whole-run or speed VOID, SPLIT_INEXACT or REFUSED_MEMORY about 10 %. S_4 point
  about 1.15, inside the band in S about 65 %, above it about 25 %.
- **Mixtral speed:** LICENSED about 55 %, SHORT about 20 %, NO_GAIN about 5 %, UNTESTED about 7 %, NUMERICS_FALSIFIED about
  5 %, the rest about 8 %. D_4 point about 1.0 s, S_4 point about 1.45.
- **Self-pairs** inside [0.98, 1.02] for both arms, about 90 % per family.
- **Memory.** `G4`'s timed peak at most 1 GiB above `G1`'s on OLMoE and 2 GiB on Mixtral, about 75 % each; under 24 GiB,
  about 97 %.
- **Held-out, `g = 4` against `g = 1`, per family:** NOISE about 40 %, WITHIN_BAR_SHIFT about 15 %, SHIFT_UNSIZED about 15 %,
  UNRESOLVED about 10 %, BEYOND_BAR about 5 %, GROSS_FAIL, VOID, REFUSED_MEMORY or UNREAD_DEADLINE about 15 %. XN3 read
  Qwen3-30B-A3B's `g = 4` gap at +0.011 (UNRESOLVED at 12 draws, its spread 0.0168); a family whose spread is near RPF's 0.007
  resolves a gap of that size.
- **OLMoE `g = 2` against `g = 1`:** NOISE about 35 %, WITHIN_BAR_SHIFT about 20 %, SHIFT_UNSIZED about 15 %, the rest as
  above. `g = 2` against `g = 4`: DIFFER about 25 %.
- **The noise.** Each family's pooled same-arm standard deviation lies in [0.004, 0.020], point about 0.009, about 80 %.
  Each `g`'s step-0 losses are byte-equal across its draws, about 90 %.
- **The rounds.** All 20 run on OLMoE's box about 95 %, on Mixtral's about 85 %. Every |Spearman| below 0.6, about 85 %.
- **The family verdicts.** OLMoE: LICENSED about 40 %, LICENSED_SPEED_ONLY about 15 %. Mixtral: LICENSED about 35 %,
  LICENSED_SPEED_ONLY about 15 %.

## Consequence, registered now (per family)

- **LICENSED:** a claim row for `moe_group=4` on `layer_major_step` for that family, at this recipe on the RTX 5090 class,
  citing S_4, D_4 and the held-out interval, with a STATUS clause and one sentence in the layer-major docs naming the family
  beside Qwen3-30B-A3B. No default changes.
- **LICENSED_SPEED_ONLY:** the claim row states the held-out reading and its interval; the docs do not recommend the lever
  for that family.
- **HELDOUT_BEYOND:** no claim row; RESULTS records the gap and its interval, and an issue asks for the mechanism before any
  further `g > 1` run on that family.
- **SHORT:** no claim row; RESULTS records S_4, D_4 against the bar and the band, and the host. The arithmetic's low end for
  that family is what it falsifies: an issue asks which assumption failed.
- **NO_GAIN:** RESULTS records S and the host; the lever stays documented in its docstring only.
- **UNTESTED** (self-pairs or route): a spare box may be used; an UNTESTED (route) is reported first on #2277, since a spare
  on the same stack would take the same route.
- **REFUSED_MEMORY:** the docstring records that `moe_group=4` does not fit that family at this recipe on a 32 GB card.
- **NUMERICS_FALSIFIED** or **SPLIT_INEXACT:** an issue on the grouped path for that family, before any further run.
- **VOID**, or HARNESS_ERROR: a spare id, within the caps below.
- **OLMoE `g = 2`:** reported; BEYOND_BAR or SHIFT_UNSIZED there is added to #2253's record of `g = 2` on Qwen3-30B-A3B.
- No reading moves a default, a gate or a registered claim of another lane.

## Runs, cost and the guards

The cross-lane registration rules (`bench/common/README.md`, "Registration rules (new lanes)"):

1. **Launch commit and stack:** the lane head on `registration/xmf` at launch, with current `main` merged in; the stack above.
   A box launched from a later head than an earlier box first gets a pre-run note on #2277 listing every change to the
   measured path (`engines/layer_major.py`, `fast.py`, `ckpt_offload.py`, `offload.py`, the loader and the kit) since then,
   with why the reading still stands.
2. **Run ids:** reading ids `xmf-olmoe-5090-1` to `-3` and `xmf-mixtral-5090-1` to `-3`; retry ids `xmf-<family>-5090-r1`
   to `-r8`, for a box after one that was created but did not start. A refusal at create uses no id. The runner refuses any
   other id (rc 9). Ids are labels, not budget.
3. **Outcome classes**, from the launcher's receipt and the runner's exit: refused at create, NOT_RUN and refused before the
   install (the guard fit, rc 41; a host refusal: 13 disk, 15 card, 16 host RAM, 18 CUDA, 28 torch; or, for Mixtral, no
   Hugging Face token staged, rc 27) did not start; any other box started.
4. **Caps, stop and worst case:** at most **2** started boxes per family; **two strikes stop** a family (a started box that
   was not read is a strike; two consecutive rc 41 are one). A box launches only if the lane's spend so far plus its worst
   case stays within **10 USD**, and no box's worst case exceeds **6 USD**. A box that does not start costs at most about
   0.25 USD.
5. **Boot slack:** (540 s + the fit) x 1.25 is within each box's guard (below); `tests/test_xmf_kit.py` asserts it.
6. **Pins at the frozen commit, once closed:** when the lane records its verdicts, its tests read its pins at the frozen
   commit, named in a constant.
7. **Every reducer gate fails closed:** a missing or unreadable record reads VOID (or UNREAD_DEADLINE only with a recorded
   deadline stop); the reducer's self-test removes each piece of evidence.
8. **A fetch never imports links:** the driver is `bench/tc1/tc1_drive.sh`, whose fetch is rsync with `--no-links`.

**Boxes.** One RTX 5090 per family, compute capability 12.0, verified/secure, at most **1.00 USD/h** including storage.
Vast machines **56838** (a slow RTX 5090, excluded for XMB) and **34917** are excluded. On 2026-12-17 34917 hosted
`xmb-5090-1` and `rpr-5090-2`, and neither held its self-pair band (lane RPR's Amendment 1, `bench/rpr/RPR-PREREG-AMENDMENT-1.md`).
This attributes nothing to that host's hardware. The driver is `tc1_drive.sh` with `TC1_RUNNER=xmf_run.sh`; it stages the
kit, the data slice and the Hugging Face token (Mixtral's repository is gated).

| family | disk floor / storage | host RAM floor / filter | install to gate | run | fit (+ 600 s reserve) | (540 + fit) x 1.25 | cap | download | worst case |
|---|---|---|---|---|---|---|---|---|---|
| OLMoE | 60 GB / 100 GB | 64 GiB / 98 GB | 1,500 s | 4,500 s | 6,600 s | 8,925 s | 2.5 h (9,000 s) | 20 GB | **2.90 USD** |
| Mixtral | 150 GB / 220 GB | 98 GiB / 128 GB | 3,600 s | 6,600 s | 10,800 s | 14,175 s | 3.95 h (14,220 s) | 100 GB | **5.95 USD** |

- **Worst case** is the cap x 1.00 USD/h plus the download x 0.02 USD/GB. The two readings' worst case is 8.85 USD; a spare
  fits the lane ceiling only if the spend so far leaves room.
- **The run allowance** is the warm-up, the speed run and 20 rounds at about 1.5 times (OLMoE) and 1.3 times (Mixtral)
  RPF's pace for that family (its layer-major steps took about 1.02 s on OLMoE and 3.18 s on Mixtral), with `G4` taken as
  no faster; a slower host loses rounds to the deadline rule, not the box. The install-to-gate allowance holds Mixtral's
  93 GB fetch at the launcher's 20 MB/s floor (its fetch alarm is 5,400 s; OLMoE's 3,600 s). Expected: OLMoE about 1.2 h,
  Mixtral about 2.4 h, from create to teardown.
- **Before the box script** the runner checks `NEED_MIN` (the speed run and 12 rounds: 3,200 s OLMoE, 5,400 s Mixtral) is
  left with the reserve, or stops with rc 40. The box script's alarm keeps the 600 s reserve; its stop time is 300 s before
  that.

**Launch before merge.** The box installs the lane head. No result is cited until this registration, the kit and the
receipts are on `main` with green CI, in the lane's one pull request. If `main`'s package tree when that pull request merges
is not the tree a box installed, that box's run is void and is re-run (AGENTS.md section 10); so the pull request merges before
any other package change lands, or the lane merges `main` and runs a spare.

**Pre-flight.** The kit's CPU tests (a rehearsal of the real box script and reducer on a tiny OLMoE and a tiny Mixtral, every
process real; the reducer must VOID it and say why) and the launcher's `--validate` before any paid box. A correctness-only
run on the RTX A2000 may precede it; it is never a reading.

## Seen data, disclosed

Before this registration was written: XMB's two boxes and RESULTS (`bench/xmb/RESULTS-xmb.md`: S_4 1.3211 on `xmb-5090-2`);
XN3's two boxes (`xn3-5090-2` read `g = 2` against `g = 1` +0.0142, se 0.0067, SHIFT_UNSIZED; `g = 4` +0.0109, se 0.0074,
UNRESOLVED; the sigma above; its S_4 1.36); RPX's box (`bench/rpx/RESULTS-rpx.md`: S_X4 1.425, its within-step self-pairs
0.998 to 1.002); RPF's three boxes (`bench/rpf/RESULTS-rpf.md`: the step medians and held-out losses above). All are
Qwen3-30B-A3B's except RPF's, which ran neither family at `g > 1`. They set: the planning sigma (XN3's), the self-pair band
(RPX's), the reference steps (orientation only) and the run allowances (RPF's pace). No XMF data exists.
