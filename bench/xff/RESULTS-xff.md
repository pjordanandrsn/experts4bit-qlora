# XFF read: the fp32 router removes every route flip grouping causes on OLMoE (603 to 0), and almost none on Mixtral (257 to 232)

Registered in [`XFF-PREREG.md`](XFF-PREREG.md), with [Amendment 1](XFF-PREREG-AMENDMENT-1.md) (before any box) and
[Amendment 2](XFF-PREREG-AMENDMENT-2.md); the work item is #2275. The registration was pushed alone on the protected
branch `registration/xff` (`27ad5ee4`) before any kit on that branch and before any box. The lane changes no package
code: the dispatch is XMB's `layer_major_step(..., moe_group=g)` (#2246) and the fp32 router is lane FRL's bench switch,
`bench/frl/frl_router.py`, both as `main` ships them.

**The question.** Lane XFR (#2255) found that on Qwen3-30B-A3B the fp32 router removes most of the route flips that
grouping micro-batches into one MoE dispatch causes. Does that carry to OLMoE-1B-7B-0924-Instruct and
Mixtral-8x7B-Instruct-v0.1, each on one RTX 5090, at step 0 of P140's fixture? Each family is read alone.

**The readings.** The lane's answer, per family, is P2's verdict, with P5 beside it and P4 read separately.

| | OLMoE (`xff-olmoe-5090-1`) | Mixtral (`xff-mixtral-5090-2`) |
|---|---|---|
| **P2:** does the fp32 router remove most of grouping's flips at `g = 4`? | **HELD**: 0 against 603, r = 0 (95% interval 0 to 0.0061) | **FALSIFIED**: 232 against 257, r = 0.9027 (0.7526 to 1.0823) |
| **P5:** no fp32 decision changes at all | **HELD** | **FALSIFIED**: 230 at `g = 2`, 232 at `g = 4`, 0 local |
| **P4:** the fp32 `g = 4` loss gap at most 0.8 of the bf16 one | **HELD**: 0 against 0.02095688974049355 | **HELD**: 0.0032813865060157764 against 0.0068719000109949725 (ratio 0.478) |
| P0 under bf16 / under fp32 | HELD / HELD | HELD / HELD |
| P1, P3 | REPORTED | REPORTED |

- **On OLMoE, XFR's reading carries, and goes further.** Under the fp32 router grouping changed no routing decision at
  `g = 2` or `g = 4`, and the grouped losses equal the stock forward's: both gaps are 0.
- **On Mixtral, it does not carry.** The fp32 router leaves 232 of the bf16 router's 257 accumulated flips at `g = 4`.
  Its local flips are 0, as on OLMoE (the router alone, replayed on the same inputs, changes nothing), yet the
  accumulated ones stay. The loss gap still falls by more than half, so P4 holds.
- **Against the author's expectation, on two counts.** P2 HELD on OLMoE was put at about 40% and r's point at 0.2; it read
  0. Mixtral's P2 FALSIFIED was expected (about 35%; UNTESTED was the likelier outcome), but its P4 HELD was put at about
  15%.
- **The reducer reproduces both verdicts.** `bench/xff/xff_reduce.py`, the copy each box staged, writes each
  `verdict.json` from the receipts committed here, byte for byte on Linux ([below](#re-deriving-the-verdicts)).

## The readings in detail

| | OLMoE, bf16 | OLMoE, fp32 | Mixtral, bf16 | Mixtral, fp32 |
|---|---|---|---|---|
| decisions `D` (real tokens x MoE layers) | 12,976 | 12,976 | 27,552 | 27,552 |
| accumulated flips, `g = 2` (`A_v,2`) | 618 | 0 | 224 | 230 |
| accumulated flips, `g = 4` (`A_v,4`) | 603 (4.65% of `D`) | 0 | 257 (0.93% of `D`) | 232 |
| local flips, replay R2 / R4 against R1 (`L_v,2`, `L_v,4`) | 146 / 141 | 0 / 0 | 28 / 37 | 0 / 0 |
| exact ties in G1a's logits | 223 (1.72%) | 0 | 51 (0.19%) | 0 |
| top-k-only flips (logits bytes equal), every pass and replay | 0 | 0 | 0 | 0 |
| loss gap at `g = 2` / `g = 4` (the warm-up guard's `max_rel_diff`) | 0.007520786904390598 / 0.02095688974049355 | 0 / 0 | 0.005713192566928648 / 0.0068719000109949725 | 0.004913797777455131 / 0.0032813865060157764 |
| G1b against G1a | 0 flips | 0 flips | 0 flips | 0 flips |

`D` counts one routing decision per real token and MoE layer: 811 tokens x 16 layers on OLMoE (top-8 of 64 experts),
861 tokens x 32 layers on Mixtral (top-2 of 8). Every binding check passed in both processes on both boxes, with no repeat or
replay failure (`verdict.json`'s `binding`: no VOID, repeat or replay entry, P0 HELD under each router).

**The switch took.** Under fp32 every layer's gate was rebound (16 of 16 on OLMoE, 32 of 32 on Mixtral) and served 66
calls, its logits were fp32 only, at most 0.0033% (OLMoE) and 0.0136% (Mixtral) of a layer's logits were exactly bf16
values (FRL's bar is 1%), and the copy's weight equals the bf16 weight upcast bit for bit. The routing weights handed on
are bf16 on OLMoE and fp32 on Mixtral (the records' `weights_dtypes`). Under bf16 no gate was rebound.
TF32 was off, matmul precision `highest`, at start and at the receipt in all four processes.

### P2, by FRL's rule on accumulated flips

| family | `g` | `n_f` (fp32) | `n_b` (bf16) | r = `n_f / n_b` | r's exact 95% interval | verdict |
|---|---|---|---|---|---|---|
| OLMoE | 4 | 0 | 603 | 0 | 0 to 0.0061 | **HELD** |
| OLMoE | 2 (reported) | 0 | 618 | 0 | 0 to 0.0060 | HELD |
| Mixtral | 4 | 232 | 257 | 0.9027 | 0.7526 to 1.0823 | **FALSIFIED** |
| Mixtral | 2 (reported) | 230 | 224 | 1.0268 | 0.8505 to 1.2398 | FALSIFIED |

Both `n_b` are above the floor of 200 (603 and 257), P0 held under both routers and no repeat check failed, so the rule
applies as registered. The registration warns that accumulated flips cluster in a perturbed sequence, so the interval is
narrower than the evidence. The per-sequence counts at `g = 4`, which it asks to be reported beside the rule:

| sequence | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| OLMoE, bf16 | 37 | 40 | 41 | 79 | 143 | 25 | 59 | 179 |
| OLMoE, fp32 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Mixtral, bf16 | 35 | 22 | 27 | 17 | 37 | 23 | 18 | 78 |
| Mixtral, fp32 | 37 | 5 | 33 | 23 | 32 | 5 | 34 | 63 |

On Mixtral the fp32 flips are spread over all eight sequences, as the bf16 ones are; only sequences 1 and 5 fall much.

### P5, the strict reading

- **OLMoE:** `A_f,2` = `A_f,4` = `L_f,2` = `L_f,4` = 0. **HELD.**
- **Mixtral:** `A_f,2` = 230, `A_f,4` = 232, `L_f,2` = `L_f,4` = 0. **FALSIFIED** by the accumulated flips. On G1a's own
  router inputs, the replay, grouping changed no fp32 top-2 set. Every sequence's router input first moved at layer 1.
  At `g = 4` under fp32, sequences 0 to 5 are router seeds (layer 0 had already changed some of their handed-on routing
  weights or sets) and sequences 6 and 7 expert seeds (it had changed neither, on their rows); at `g = 2` all eight are
  router seeds.

### P4, the loss gap

| family | `g` | `gap_b,g` (bf16) | `gap_f,g` (fp32) | `gap_f,g / gap_b,g` | rule at `g = 4` |
|---|---|---|---|---|---|
| OLMoE | 2 | 0.007520786904390598 | 0 | 0 | |
| OLMoE | 4 | 0.02095688974049355 | 0 | 0 | `gap_f,4 <= 0.8 x gap_b,4`: **HELD** |
| Mixtral | 2 | 0.005713192566928648 | 0.004913797777455131 | 0.860 | |
| Mixtral | 4 | 0.0068719000109949725 | 0.0032813865060157764 | 0.478 | `gap_f,4 <= 0.8 x gap_b,4`: **HELD** |

Both bf16 gaps are above the floor of 1e-4, so P4 was tested on both. The registration does not let either gap be put
down to the router: it mixes the router's channel with the experts' ([below](#what-it-licenses)).

### P1 and P3, described

- **By margin.** G1a's own margin between the top-k's last kept logit and the next, in bf16 ulps, for the flipped
  decisions at `g = 4`:

  | pass | 0 (exact tie) | (0, 1] | (1, 2] | (2, 4] | (4, 8] | (8, 16] | > 16 |
  |---|---|---|---|---|---|---|---|
  | OLMoE bf16 G4 | 89 | 144 | 74 | 90 | 78 | 51 | 77 |
  | OLMoE bf16 R4 (local) | 62 | 63 | 10 | 3 | 1 | 2 | 0 |
  | Mixtral bf16 G4 | 18 | 39 | 42 | 42 | 33 | 36 | 47 |
  | Mixtral bf16 R4 (local) | 11 | 19 | 4 | 3 | 0 | 0 | 0 |
  | Mixtral fp32 G4 | 0 | 44 | 31 | 43 | 35 | 32 | 47 |

  Local flips sit at small margins on both families; accumulated flips spread over every margin, as XFR found.
- **Changed weight rows in the replay** at R4 against R1, summed over the layers: OLMoE 10,837 (bf16) and 0 (fp32);
  Mixtral 22,324 (bf16) and 13,420 (fp32). Under fp32 the logits' bytes changed with the row count on 328 (R2) and 483
  (R4) rows a layer on OLMoE, and 861 (every real token) and 511 on Mixtral. On OLMoE no handed-on weight changed; on
  Mixtral 13,420 weight rows did at R4, with no top-2 set changed.
- **G4 against G2, flips by micro-batch:** OLMoE bf16 61, 139, 167, 238 and fp32 0, 0, 0, 0; Mixtral bf16 42, 54, 49, 94
  and fp32 37, 66, 36, 90.

## Against the predictions

| prediction (registered) | OLMoE | Mixtral |
|---|---|---|
| P0: identity per router, about 90% each | HELD under both | HELD under both |
| P1: `A_b,4 > 0` and `A_b,2 > 0`, about 95% | so: 603 and 618 | so: 257 and 224 |
| P1: `A_b,4 / D`, OLMoE about 3% (band 0.5% to 10%), Mixtral about 1% (band 0.2% to 4%) | 4.65%, inside | 0.93%, inside |
| P1: `A_b,4` at least 200 (OLMoE about 70%, Mixtral about 55%) | so: 603 | so: 257 |
| P1: `A_b,2` within a factor of two of `A_b,4`, about 70% | so | so |
| P2: OLMoE r about 0.2 (HELD about 40%); Mixtral r about 0.9 (FALSIFIED about 35%, UNTESTED about 63%) | r = 0, **HELD** | r = 0.9027, **FALSIFIED** |
| P3: `L_f,4 = 0`, about 70% each | so | so |
| P3: `L_f,4 <= L_b,4`, about 90% | so: 0 against 141 | so: 0 against 37 |
| P3: bf16 tie share, OLMoE about 1.5%, Mixtral about 0.25%; fp32 zero, about 90% each | 1.72%; fp32 0 | 0.19%; fp32 0 |
| P3: fp32 changed-weight rows in the replay fewer than bf16 on OLMoE (about 75%), more on Mixtral (about 65%) | so: 0 against 10,837 | **missed**: 13,420 against 22,324 |
| P3: no expert seeds at `g = 4` under either router, about 60% each | so | **missed**: two fp32 expert seeds |
| P4: OLMoE ratio about 0.3 (HELD about 50%); Mixtral ratio about 1.0 (HELD about 15%) | ratio 0, **HELD** | ratio 0.478, **HELD** |
| P5: no fp32 decision changes, OLMoE about 15%, Mixtral about 3% | **HELD** | **FALSIFIED** |

## The boxes

| box | card | host CPU, logical CPUs visible | launcher start to finish (UTC, 2026-12-18) | USD (worst case) | reading |
|---|---|---|---|---|---|
| [`xff-olmoe-5090-1`](receipts/xff-olmoe-5090-1/README.md) | RTX 5090, PCIe gen 4 x16 | AMD EPYC 7642, 192 | 14:06:01 to 14:13:39 | 0.233 (2.40) | P2, P4, P5 HELD |
| [`xff-mixtral-5090-2`](receipts/xff-mixtral-5090-2/README.md) | RTX 5090, PCIe gen 4 x16 | AMD EPYC 7642, 192 | 14:18:58 to 14:40:45 | 1.219 (4.00) | P2 FALSIFIED, P4 HELD, P5 FALSIFIED |

- **Code:** experts4bit-qlora 0.59.0, grouped-nf4-gemm 0.51.0 at `30adb1bf` (e4b CI's pin), torch 2.8.0+cu128,
  transformers 5.18.0, bitsandbytes 0.50.2. OLMoE ran launch commit `b257d237`, Mixtral `3b0458bd`; both are
  `registration/xff` with `main` at `40fe4016` (the 0.59.0 release) merged in, and both have package tree `c21188d6`,
  `main`'s.
- **Registered first:** `registration/xff` was created with the registration alone (`27ad5ee4`, 2026-12-17 19:18:36Z),
  then took the kit (`a3e92eda` 19:27:29Z), Amendment 1 (`572f474b` 19:58:38Z) and the kit's update for it (`be6a1c36`
  20:07:17Z). On 2026-12-18 it took the merge of `main` (`b257d237` 13:59:41Z), Amendment 2 (`c37eaa09` 14:17:13Z) and the
  token check's fix (`3b0458bd` 14:17:23Z). Times are GitHub's record of the branch.
- **Owner lines** on #2275: 14:00:34Z for `xff-olmoe-5090-1` and `xff-mixtral-5090-1`, and 14:17:40Z for the spare
  `xff-mixtral-5090-2`.
- **`xff-mixtral-5090-1` measured nothing** (Amendment 2). The controller's token check called the Hugging Face token
  unverified, because the Hub's `whoami-v2` answer had gained a `canReadGatedRepos` field, so no token was staged and the
  box refused before its install: HARNESS_ERROR, USD 0.022. Under the flicker rule it is consumed and not an attempt. The
  fix (the same change as #2285) is on the branch, and the spare `xff-mixtral-5090-2` ran it.
- **The premise** (the change's, the layer-major and the offload test files at the launch commit) passed 72 of 72 with
  none skipped on each box.
- **Both boxes ran on the same host**, one after the other. XFF times nothing: its verdicts count route decisions and
  compare bytes, and no bar or binding check reads a time.
- **Spend:** USD 1.474 for the lane (0.233, 0.022 and 1.219), against its ceiling of USD 10. The spares `-3` and
  `xff-olmoe-5090-2` were not rented.

## Re-deriving the verdicts

`python bench/xff/xff_reduce.py --family <olmoe|mixtral> --dir bench/xff/receipts/<box> --out verdict.json` writes each
verdict.

- On Linux it writes each committed `verdict.json` byte for byte (OLMoE sha256 `71e357e5...`, Mixtral `528a810e...`), and
  its stdout is the box's `summary.txt` `XFF_VERDICT` line. That was checked under Python 3.11, the box's and CI's.
- **The platform's maths library can move the reported interval ends.** FRL's exact interval runs through `math.lgamma`,
  `math.exp` and `math.log1p`, as in XFR. No verdict reads those floats: P2's rule decides on exact rational tails.
- **The test:** `tests/test_xff_results.py` requires the bytes on Linux, and elsewhere every other value equal and the
  interval ends within 1e-12.

## What it licenses

In the registration's words (`XFF-PREREG.md`, "What a result licenses"), per family, on its box:

- **OLMoE, P2 HELD:** "On that family, an RTX 5090, P140's step-0 fixture, the fp32 router removes at least half of the
  route flips that grouping micro-batches into one MoE dispatch causes: XFR's reading carries there." Not licensed: "Any
  default; other models, cards, fixtures or steps; training quality; which channel the flips came from."
- **Mixtral, P2 FALSIFIED:** "The fp32 router does not remove most of grouping's route flips on that family: XFR's
  reading does not carry there." Not licensed: "A claim that routing is or is not what moves the loss."
- **P5, HELD on OLMoE and FALSIFIED on Mixtral:** "On that box and fixture, grouping changed no routing decision under the
  fp32 router / still changes some." Not licensed: "Batch invariance of the losses or the gradients; a rate beyond the
  counts."
- **P4 HELD on both:** "The measured step-0 loss gap at `g = 4` under the fp32 router on that box, against 0.8 of the bf16
  router's." Not licensed: "A bound on any other step or box; a claim that the router causes the gap (it mixes channels 3
  and 4)."
- **P0 HELD, under each router, on both:** "Under that router, layer-major at `g = 1` and XMB's split were byte-exact on
  the card at step 0 for that family." Not licensed: "Any claim about grouped routing."
- **P1 and P3 REPORTED:** "Descriptions, with the counts." Not licensed: "A mechanism."
- **No claim row and no STATUS clause.** The registration says "No claim is added to `docs/claims.json` by this
  document." and puts "any default, gate or claim" out of scope, so this pull request adds none.
- **Citation waits for the merge:** "No result is cited until the lane's pull request is on `main` with green CI." This
  pull request carries the registration.

No default moves. `moe_group` stays opt-in, default 1, and the fp32 router stays a bench switch.

## What it does not show

- **That routing moves the loss.** On OLMoE both the flips and the gap vanish under fp32, and on Mixtral the gap halves
  while the flips stay; the registration licenses no claim that the router causes either gap.
- **Which channel Mixtral's fp32 flips came from.** The counts above (zero local flips, changed fp32 routing weights in
  the replay, two expert seeds) describe where they are; the registration licenses no mechanism.
- **Invariance on Mixtral.** P5 is falsified there.
- **A rate.** P5's licence stops at the counts, and P2's interval treats decisions as independent when flips cluster by
  sequence.
- **Other regimes.** One card (RTX 5090), two models, P140's step-0 fixture, `g` = 1, 2 and 4 only, step 0 only, no
  gradients, no training. Not other routers, families or cards; not a default.

## Context (not this lane's reading)

- **XFR** (`bench/xfr/RESULTS-xfr.md`, on `main`): on Qwen3-30B-A3B the fp32 router left 168 of 3,387 accumulated flips at
  `g = 4` (r = 0.0496, P2 HELD), with P5 FALSIFIED and P4 HELD.
- **XMB's lane XMF** (#2277) read `moe_group=4` on OLMoE the same day: LICENSED for speed but NUMERICS_FALSIFIED at
  `g = 4` (#2286), with the bf16 router. Its step-0 departure is the same 0.021 that this lane's OLMoE bf16 process
  measured, and that the fp32 router removes here.

## Where each number comes from

- **The verdicts:** `receipts/<box>/verdict.json`, written on each box by `bench/xff/xff_reduce.py`.
- **Flips, ties, margins, changed rows, seeds, per-sequence and per-micro-batch counts:** each `verdict.json`'s
  `numbers`, from the records `xff_bf16.json` and `xff_fp32.json` (`passes`, `replay`).
- **Losses, guards and the loss gaps:** the records' `warmup`, and `summary.txt`'s `XFR_WARMUP` and `XFF_PASS` lines.
- **The switch's evidence and TF32:** the records' `receipt`.
- **The boxes:** `summary.txt`, `outer.log`, `logs/` and `forensics.txt`.
- **Push times:** GitHub's record of `registration/xff`. **The owner lines:** #2275.
- **Cost, launch-to-finish times and teardown:** the launcher's receipts, which are only in the receipt store.
