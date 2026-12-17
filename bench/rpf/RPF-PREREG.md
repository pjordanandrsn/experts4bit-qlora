# RPF — does route-plan reuse speed up the layer-major step beyond Qwen3, on OLMoE and Mixtral?

**Question.** Lane RPR (experts4bit-qlora#2247) measures `E4B_ROUTE_PLAN_REUSE=1` on P140's configuration, which uses
Qwen3-30B-A3B. This lane asks the same question of two other MoE families: OLMoE-1B-7B-Instruct and
Mixtral-8x7B-Instruct.
- The configuration is P140's in every other respect: expert offload, `enable_fast_train(dgrad=True)`, `layer_major_step`,
  one RTX 5090.
- For each family: is the layer-major step faster with the flag on, and is every loss and adapter gradient the same bytes
  under e4b's deterministic mode?

**What is claimed if it holds.** For each family on its own: a layer-major step-time ratio on the RTX 5090 class, and byte
identity of that step under e4b's deterministic mode.

**Not claimed:**
- the stock accumulation loop (not run here);
- any other model, recipe, card or checkpoint kind;
- any default change;
- anything about Qwen3-30B-A3B, which is RPR's.

Issue: experts4bit-qlora#2258. `main` at registration: `66ebfb2953652df4b82aa1ca8e3d9aceb9c81140`. This lane changes
no package code. The flag, its scope and its check are on `main` since #2248 (`experts4bit_qlora/engines/route_plan.py`).

## Both families run: what was checked

**The layer-major step supports both.**
- `layer_major.SUPPORTED` (`engines/layer_major.py`, 79) names `MixtralForCausalLM` and `OlmoeForCausalLM`.
- They share Qwen3's preamble: one causal mask, since neither config sets `sliding_window` (184), and one rotary.
- `router_jitter_noise` above 0 is refused (130). Mixtral-8x7B-Instruct's is 0 (P144). OLMoE's router draws no noise.

**The offload and the fused training forward are family-agnostic.**
- The loader stores each family's experts as NF4 under `ExpertsLoRA`. It reads OLMoE's per-expert `gate/up/down_proj` and
  Mixtral's `block_sparse_moe.experts.{e}.w1/w3/w2` (`tests/test_loader_architectures.py`).
- `offload_handles` finds both at `mlp.experts`.
- `enable_fast_train` routes every `ExpertsLoRA` through `fused_experts_train_forward` (`engines/fast.py`, 737). That
  function builds its plan through `dispatch_plan` (774) for any family.
- `enable_checkpoint_offload` routes every `GradientCheckpointingLayer` (`engines/ckpt_offload.py`, 107-152), so both
  families' decoder layers run e4b's reentrant checkpoint. That checkpoint is where the scope is (`reentrant_checkpoint`,
  96-104).

**It has run.**
- **Every family, tiny models.** The $0 legs of `bench/layer-major-families/` ran this path (offload,
  `enable_fast_train(dgrad=True)`, layer-major) on tiny Mixtral and OLMoE models on an RTX A2000. They read the drift
  guard passed, 2n − 1 steady stagings and the reentrant checkpoint on every layer
  (`receipts/a2000-e6c516b8.json`, on that card's torch 2.11 and transformers 5.19, not this lane's stack).
- **Mixtral, full size.** P144 read Mixtral-8x7B under expert offload and layer-major on an RTX 4090: 32/32 layers
  patched, offloaded and reentrant-checkpointed, layer-major peak 5.64 GiB, layer-major step 5.372 s
  (`bench/p144/RESULTS-p144.md`).
- **OLMoE, full size.** There is no paid layer-major read of OLMoE. This lane's A2000 pre-flight runs the box script on a
  two-layer cut of each family's real configuration before any box.

**No bake.** P140's path, and RPR's, keeps the experts in pinned host RAM (`load_moe_4bit_streaming(offload=True,
pin=True)`). The NVMe arena that HTG and MNULL bake is another residency path and is not used.

**The card.** Both families run on the RTX 5090.
- RFM, HTG and MNULL put Mixtral on an L40S or H100 NVL. Their arms hold the experts resident, in bf16 or NF4.
- Under expert offload, P144 fit Mixtral in 24 GB with a 5.72 GiB peak (its stock loop's; layer-major's was 5.64), so a
  32 GB card holds it.
- One card class for both families, and for RPR, keeps the per-read cost from one class of host.

## What a layer-major step performs, per family

`n` is the MoE layers and M = 4 the micro-batches; every layer of both models has experts.
- **Plans with the flag off.** Each micro-batch runs each layer's fused forward twice: in the forward and in the
  recompute. That is 2nM plan builds per step, each with one host read (`_group_by_expert`, `engines/fast.py` 210).
- **Plans with the flag on.** nM builds (the forwards) and nM reuses (the recomputes, no read), plus one flag read when
  the step's one backward ends (`layer_major.py` 409).
- **Net:** nM − 1 fewer host reads per step.

| family | n | top-k, experts | plans per step, off / on | host reads removed | added device ops (4 × 5 µs per pass) |
|---|---|---|---|---|---|
| OLMoE-1B-7B-Instruct | 16 | 8 of 64 | 128 / 64 + 64 | **63** | 1.28 ms |
| Mixtral-8x7B-Instruct | 32 | 2 of 8 | 256 / 128 + 128 | **127** | 2.56 ms |
| (RPR: Qwen3-30B-A3B) | 48 | 8 of 128 | 384 / 192 + 192 | 191 | 3.84 ms |

The A2000 pre-flight counts these on the fixtures (n = 2). On the box the census (P6) repeats them.

## The estimate, and what it sets

**The per-read cost is RPR's, unchanged.**
- 60 µs is the low end, an assumption: half the lowest TC1 reading.
- 120 µs is the point, TC1's `tc1-5090-38` shipped arm.
- 181 µs is the high end, `tc1-5090-41`'s matched arm.
- The change adds four small device operations per pass, priced at 5 µs of host time each, in every column.
- The derivation and its adjustments are RPR-PREREG.md's ("The estimate, and the bars it sets"). Only the number, µs of
  step per removed read, is borrowed.

**Time saved per layer-major step:** reads removed × cost, minus the added operations.

| family | low (60 µs) | point (120 µs) | high (181 µs) |
|---|---|---|---|
| OLMoE | **2.50 ms** | 6.28 ms | **10.12 ms** |
| Mixtral | **5.06 ms** | 12.68 ms | **20.43 ms** |

**As a ratio S = off / on.** The ratio depends on the step's length, and neither family has a layer-major step measured
on an RTX 5090 at this recipe. So the bars are set in milliseconds, and each is turned into S with the run's own `off`
medians. For orientation only (low / point / high):
- **Mixtral** at P144's 5.372 s (RTX 4090): S = 1.0009 / 1.0024 / 1.0038.
- **OLMoE** at P140's Qwen3 step of 2.597 s: S = 1.0010 / 1.0024 / 1.0039. OLMoE's step is shorter in every part: a
  third of the layers, about 0.4 of the active FLOPs per token, and 7.0 GB staged per pass against 32.3 GB.
- **OLMoE** at the host-link estimate of 0.82 s: S = 1.0031 / 1.0077 / 1.0125. This is P140's fit, C = 1.461 s scaled
  by 0.39 and T = 7.0 GB at P140's 28.3 GB/s.

**RPR's own reading was far above its band.**
- `rpr-5090-1` read S_L = 1.259 against a registered band of [1.0029, 1.0120]. Bytes were identical (P1 HELD) and memory
  +8.5 MiB (P4 HELD).
- RPR records a reading outside its band as outside it, not attributed. The unpriced overlap it names is the candidate:
  without a host read in the backward, the host can queue a layer's backward work while that layer's staging copy runs.
  Its A2000 dry runs also ran 9–19 % faster with the flag on.
- That reading is void for citation (its box installed an older package tree), and its spare had not reported when this
  was written. The numbers above are context for why no S is predicted, not evidence for anything here. This lane cites
  neither reading and sets nothing from them.

**So this lane does not predict S.** It registers:
- a **licence bar** at the arithmetic's low end;
- a **REPORTING band** from the arithmetic's low to high end;
- S itself as reported, in or out of the band.

**The resolution is thin.**
- Mixtral's 5.06 ms is 0.09 % of P144's step. P144's two layer-major arms differed by 3 ms (5.372 and 5.375 s).
- So a licence near the bar says the reading is at or above the arithmetic's low end, and little more. S and the band
  carry the rest.
- The ABBA order with `min()` counts against a linear drift, never for it. It cannot see a drift that slows slots 1 and 4
  against slots 2 and 3 (both self-pairs stay near 1). **The licence assumes no such non-monotone drift as large as the
  bar.** The per-step walls of each arm are in its record, in slot order, for anyone who wants to look.

**The bars, per family:**
- **Licence bar (P2):** Δ = min(`L_off_a` − `L_on_a`, `L_off_b` − `L_on_b`) ≥ **2.50 ms** (OLMoE) and ≥ **5.06 ms**
  (Mixtral), on medians of the 32 timed steps. Each pair's S is then at least off / (off − bar).
- **Self-pair band:** **[0.997, 1.003]** for `L_off_a`/`L_off_b` and `L_on_a`/`L_on_b`, RPR's. Outside it P2 is
  **UNTESTED**, never a wider bar.
- **REPORTING:**
  - S = min(`L_off_a`/`L_on_a`, `L_off_b`/`L_on_b`);
  - the band [D / (D − low), D / (D − high)], with D the mean of the two `off` medians, so OLMoE [2.50, 10.12] ms and
    Mixtral [5.06, 20.43] ms;
  - whether S lies below, inside or above that band.

## The pins

- **e4b:** the launch commit, the lane head on `registration/rpf`. It holds this registration and the kit, on `main`
  with #2248. The driver derives it from the launch tree and refuses a dirty tree. The box installs it, then checks that
  the installed commit is that commit and that `engines/route_plan.py` reads `E4B_ROUTE_PLAN_REUSE`.
- **grouped-nf4-gemm** 0.51.0 at **`30adb1bfa76f95f9ce4a4c29734b8f36de907eca`**, e4b CI's pin
  (`.github/workflows/ci.yml`, 103).
- **The stack:** torch 2.8.0+cu128 (the image's), transformers 5.18.0, bitsandbytes 0.50.2, `huggingface_hub>=0.23,<2`.
  This is P140's and RPR's stack.
- **The models**, the revisions RFM and HTG pin (`bench/rfm/rfm_family.py`):
  - `allenai/OLMoE-1B-7B-0924-Instruct` @ `7f1c97f440f06ce36705e4f2b843edb5925f4498`;
  - `mistralai/Mixtral-8x7B-Instruct-v0.1` @ `eba92302a2861cdc0098cc54bc9f17cb2c47eb61` (P144's).
- **The data:** P140's slice, alpaca `train[:400]`, staged from the controller as `data.json` with
  `DATA_SHA=68e3d31c194ebd8fee4330808a46642f443aecf4e16b78e5eb39fd21b16079c5`. Padded tokens over the 34 registered steps,
  with each pinned tokenizer under transformers 5.18.0 (the same count reproduces RPR's Qwen3 figures):

  | family | tokens per step, min–max (mean) | largest micro-batch |
  |---|---|---|
  | OLMoE | 322–1,686 (852.6) | 828 |
  | Mixtral | 394–1,854 (931.2) | 926 (P144 read 926) |

## The run (`bench/rpf/`, RPR's kit by named substitutions)

**The substitutions:**
- the family comes from the run id: `rpf-olmoe-*` or `rpf-mixtral-*`. Its model, revision and n come from one table
  (`rpf_run.sh`, `rpf_reduce.py`; the kit's tests check that the two agree);
- the stock loop's four speed arms and four probe arms are dropped;
- the census runs the layer-major loop only;
- the licence bar is in milliseconds (above);
- the dry fixture is a two-layer cut of the family's real configuration, with random weights and the real tokenizer;
- the floors are the family's.

Everything else is RPR's.

**One process, one load.** It does the following, in order.

1. **Load.** P140's `_load`: the family's NF4 experts offloaded to pinned host RAM, gradient checkpointing, then
   `enable_fast_train(dgrad=True)`. Then the post-load adapter snapshot on the host.
2. **Untimed warm-up.** A stock forward and backward on one micro-batch, then a layer-major step (its drift guard runs
   here), with the flag off. Then the same two with it on. The adapters are restored after each.
3. **Census.** One layer-major step per mode on step 0's micro-batches, under `torch.cuda.set_sync_debug_mode("warn")`.
   It records the synchronising calls flagged and the plan counters. The adapters are restored after each.
4. **Speed arms.** Four arms in this order: `L_off_a`, `L_on_a`, `L_on_b`, `L_off_b`.
   - Each starts from the snapshot, with a new AdamW 8-bit, the same seed and steps, everything evicted, the allocator
     emptied and the peak reset.
   - `on` / `off` is `E4B_ROUTE_PLAN_REUSE=1` / `0`, set before the arm, with the plan counters zeroed.
   - P140's recipe: seq 2048, micro-batch 2 × accumulation 4, r 16 / α 16, AdamW 8-bit, lr 2e-4, seed 3407. Each arm
     runs 2 warm and 32 timed steps.
   - Per step it records the wall (CUDA-synced), every micro-batch's loss and its float hex, the stagings, the peak
     allocated memory and the change in the plan counters.
   - At steps 0 and 1 (warm, untimed) it fingerprints every adapter gradient, after the wall is read. After the last step
     it fingerprints the adapters and computes P140's held-out loss.
5. **Identity probe (P1), under e4b's deterministic mode.**
   - The mode: `enable_training_determinism()` and `E4B_TRAIN_DETERMINISTIC=1`, which turns on `E4B_TRAIN_DET_GATHER=1`.
   - Four untimed arms from the snapshot, `PL_off_1 PL_on_1 PL_off_2 PL_on_2`, layer-major, 3 steps each (steps 0-2).
   - Per step: every micro-batch's loss (float hex) and the gradient fingerprint, after the backward and before the
     optimizer step. After the last step, the adapters' fingerprint.

**The fingerprint**, **the environment** (`CUBLAS_WORKSPACE_CONFIG=:4096:8` in the process's starting environment, every
other lever unset) and the **card** (the RTX 5090 class, compute capability 12.0, else rc 15) are RPR's.

**Premise.** On the box, at the launch commit, before the fetch, these must pass with exactly the registered count,
**102**, and none skipped:
- RPR's four files: `tests/test_route_plan_reuse.py`, `test_layer_major.py`, `test_offload_hold.py` and
  `test_offload.py` (92, as RPR registered);
- `tests/test_rpf_families.py` (10). It is new here and runs on the CPU, with grouped-nf4-gemm's fused kernel
  stood in. It uses tiny OLMoE and Mixtral models (3 layers, 8 experts, top-4 and top-2) in their released on-disk
  layouts, loaded through the real loader with offloaded NF4 experts. It runs in fp32 at M = 3, with fused RoPE, fused
  RMSNorm, the fused QKV and the chunked loss off. Under `layer_major_step` and the stock loop:
  - with the flag on, every recompute reuses its forward's plan;
  - every loss and every adapter gradient is the same bytes as with the flag off;
  - the plan counters read as the table above, at the fixture's n and M;
  - a recompute that routes differently raises `RoutePlanMismatchError`.

  No test in the premise counts host syncs, so a reuse that read the host again would pass it; only the census (P6,
  REPORTING) would show that.

## The rule (`rpf_reduce.py`)

**VOID**, the whole reading, if any of these holds:
- an arm record is missing, or an arm hit OOM or raised anything other than a `RoutePlanMismatchError`;
- off-pin or mixed stacks: every arm must name the run's e4b commit and one stack, and its model path must carry the
  family's pinned revision;
- the run id's family differs from the arms' family;
- the patched, offloaded or reentrant-checkpointed layer count is not n (16 or 32);
- step 0's per-micro-batch losses are not bit-identical across the four speed arms (the forward only, as P140);
- step 0 is not cold (2n stagings), or a steady step does not stage exactly 2n − 1 (31 or 63), in any arm;
- an arm did not start from the snapshot, or its start memory is more than 16 MiB off the baseline;
- the warm-up record is missing or differs across arms, or does not read:
  - stock 2n with the flag off and on (one micro-batch from cold);
  - layer-major above 2n with it off (its drift guard runs there), and exactly 2n with it on;
- an arm has other than 32 timed steps;
- **the binding fails.** Every step of an `on` arm must build, record and reuse nM plans, build none afresh, fall back on
  shape for none, and read the flag once. Every step of an `off` arm must build 2nM plans and record or reuse none.

A `RoutePlanMismatchError` in an arm is not VOID: P5 is FALSIFIED, and P2 reads VOID. Under a VOID reading the reducer
still scores P1 and P5.

## Predictions (written before any data), per family

**P1, identity (STRICT).** Read in the probe on every step's per-micro-batch loss hex, every gradient fingerprint and the
final adapter fingerprint. The first rule that applies:
1. **UNTESTED** when the probe did not run or an arm of it did not finish: the deterministic mode refused; an arm raised
   (each reason recorded); ran another number of steps; did not start from the snapshot; or failed the binding.
2. **UNTESTED** when `PL_off_1` and `PL_off_2` differ: the control does not reproduce itself.
3. **HELD** when `PL_on_1` and `PL_on_2` each equal `PL_off_1`.
4. **FALSIFIED** otherwise.

A reuse feeds every downstream kernel the values the rebuild would, and the argsort is stable. As in RPR, the speed arms'
gradients are REPORTING. Outside the deterministic mode they are not reproducible run to run: the token gather's
`index_add_` atomics, and the attention backward.

**P2, speed (the licence).** With the reading VALID and both self-pairs inside [0.997, 1.003]:
- **LICENSED** iff Δ ≥ the family's bar (2.50 ms OLMoE, 5.06 ms Mixtral);
- **NO_GAIN** otherwise;
- **UNTESTED** when a self-pair is outside the band;
- **VOID** when an arm raised a `RoutePlanMismatchError`.

REPORTING: S, and the band above.

**P4, peak memory (STRICT).** For each pair (`L_off_a`/`L_on_a`, `L_on_b`/`L_off_b`), the timed-step peak of `on` minus
that of `off` is **≤ 16 MiB**, RPR's bar.
- A plan holds 17 bytes per (token, slot), and under layer-major every pass of a step can be alive at once.
- That is n × k × 17 bytes per padded token:
  - OLMoE: 2,176 B, so **3.5 MiB** at its largest step (1,686 tokens);
  - Mixtral: 1,088 B, so **1.9 MiB** at 1,854 tokens.
- Allocator rounding adds at most 3 × nM × 512 B (0.1 and 0.2 MiB).
- The difference itself is REPORTING.

**P5, the check stays silent (STRICT).** No `RoutePlanMismatchError` anywhere: not in a speed or probe arm, and not in
the warm-up's or the census's reuse steps, which run first. The box records a mismatch there in `census.json` and stops,
since reuse is then off for the process. P5 is FALSIFIED on any mismatch, HELD only when every speed and probe arm ran
without one, and UNTESTED otherwise.
- The reentrant checkpoint restores the RNG state, and neither router draws noise here.
- So the recompute routes as its forward did, if it computes the same router input.
- RPR names the one way that could break: a kernel that picks another implementation by grad mode could move a near-tie
  in the top-k. Nothing measured rules that out on either family at full size; on the box it is what P5 tests.

**P6, the census (REPORTING).** Flagged synchronising calls of `off` minus `on` per step: **63** (OLMoE), **127**
(Mixtral). RPR's dry run counted one more than its arithmetic in the `off` step, so this stays REPORTING.

**P7, held-out (REPORTING).** `on` against `off`, |Δ| ≤ 0.01.

| verdict | licenses | does not license |
|---|---|---|
| reading VOID | nothing about speed or memory; P1 and P5 as scored; a spare id may be used | any S |
| P1 HELD | the reuse leaves this family's layer-major losses and adapter gradients unchanged byte for byte under the deterministic mode, on this card and stack | identity without the deterministic mode, other cards, the stock loop |
| P1 UNTESTED | nothing about identity | |
| P1 FALSIFIED | a finding: the reuse changes bytes on this family; the flag stays opt-in and the cause is investigated | |
| P2 LICENSED | the family's S for this configuration on the RTX 5090 class, at or above the arithmetic's low end | a default change, other loops, cards, models or recipes; any attribution of S beyond the band |
| P2 NO_GAIN | the note that removing these reads does not move this family's step by the arithmetic's low end | that it moves it by nothing |
| P2 UNTESTED / VOID | nothing about speed; a spare id may be used | |
| P4 HELD | the plan memory as measured, under the 16 MiB bound | |
| P4 FALSIFIED | a finding against the plan-bytes model; the measured difference is stated | |
| P4 UNTESTED | nothing about memory (no on/off pair finished) | |
| P5 HELD | no recompute of this family routed differently from its forward in these arms | that none ever does |
| P5 FALSIFIED | a finding: this family's recompute routes differently; reuse is unusable on it as built | |
| P5 UNTESTED | nothing about the check (an arm did not run) | |

## Consequence, registered now

Per family:
- **P2 LICENSED, with P1 HELD and P5 HELD:** a claim row for that family beside RPR's, citing S and the band. With P4
  FALSIFIED the row states the measured memory difference. The flag stays opt-in.
- **P2 LICENSED with P1 UNTESTED:** S is reported in `bench/rpf/RESULTS-rpf.md`, with no claim row, until identity is
  shown.
- **P2 NO_GAIN:** a note in `RESULTS-rpf.md`.
- **P1 FALSIFIED or P5 FALSIFIED:** no claim row, whatever P2 reads. The flag is documented as unsafe on that family until
  the cause is fixed.
- **VOID, or P2 UNTESTED:** a spare id. The earlier reading's numbers are reported beside the spare's, never in place.

Whether the speedup "carries" is read per family from P2 and S. No pooled verdict is formed across families or with RPR.

## Runs, cost and the guards

**Run ids:**
- `rpf-olmoe-5090-1` and `rpf-mixtral-5090-1` are the readings;
- `rpf-<family>-5090-2` and `-3` are spares, used only after a VOID reading or an UNTESTED P2. The flicker rule is P137's:
  an id refused before the create, or NOT_RUN at the launcher's pre-flight, is consumed and is not an attempt;
- `rpf-<family>-dry-<n>` are USD 0 dry runs on the RTX A2000, on the fixture and the card's own stack, never a reading.

**Boxes.** One RTX 5090 per family, on a verified/secure host at most **1.00 USD/h** for the GPU and its storage. Vast
machine 56838, a slow RTX 5090, is excluded.

| family | disk floor / storage | host RAM floor | cap | download | worst case |
|---|---|---|---|---|---|
| OLMoE | 60 GB / 100 GB | 64 GiB | 2.0 h | 20 GB | **2.40 USD** |
| Mixtral | 150 GB / 220 GB | 98 GiB (P144's) | 3.0 h | 100 GB | **5.00 USD** |

**Worst case** is the cap × 1.00 USD/h plus the download × 0.02 USD/GB. The download is a 14 GB or a 93 GB checkpoint,
plus the install.

**Ceilings.** At most 6 USD per box and **10 USD for the lane**, spares included. The two readings' worst case is 7.40
USD. The lane ceiling counts what was spent: a spare launches only if the spend so far plus the spare's worst case stays
within 10 USD. A Mixtral spare after two worst-case readings would not fit. Every box, spares included, needs its own
owner line on the issue.

**Host RAM.** The box checks the floor itself (rc 16). The launcher's offer filter asks for more than the floor (98 GB for
OLMoE, 128 GB for Mixtral), so an offer at the filter clears the floor in GiB.

**Expected time:**
- OLMoE about 45 minutes;
- Mixtral about 80 minutes: P144's 45-minute fetch allowance, a 65 s to 35 min load, and four arms of 34 steps at about
  5 s.

**Before any box:**
- the kit's CPU tests;
- a dry run per family on the A2000 (`rpf-<family>-dry-<n>`), correctness only, reported on the issue. It sets no bar.
  The runner installs the staged tree of the launch commit non-editable into its own directory and imports it from
  there.
