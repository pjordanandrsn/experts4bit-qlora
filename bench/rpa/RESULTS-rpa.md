# RPA read: route-plan reuse's gain is the host read, not the plan build (P2 and P3 FALSIFIED, P4 HELD)

Registered in [`RPA-PREREG.md`](RPA-PREREG.md), with [Amendment 1](RPA-PREREG-AMENDMENT-1.md); the work item is #2271.
The registration was pushed alone on the protected branch `registration/rpa` (`476d75ae`) before the amendment, the
kit and any box. The lane changes no package code: the change it measures is RPR's `E4B_ROUTE_PLAN_REUSE=1` (#2248),
as `main` ships it, and the two variant arms are made in the box script by binding `fast.dispatch_plan` to a wrapper.

**The question.** On P140's configuration (Qwen3-30B-A3B, experts offloaded, `enable_fast_train(dgrad=True)`, P140's
recipe and data, `layer_major_step` at `moe_group=1`, one RTX 5090), RPR's reuse removes two things from each checkpoint
recompute: the **device-side plan build** and the **host read** of the plan's group sizes. How much of RPR's step-time
gain does removing each one alone recover?

**The reading is `rpa-5090-1`'s: VALID.**
- **Removing the read alone recovers almost all of RPR's saving:** sigma_R 0.9675 (draw `a`) and 0.9569 (draw `b`).
  **P3 FALSIFIED**, which licenses: "removing the read alone recovers at least half of RPR's saving".
- **Removing the argsort and the division alone recovers none of it:** sigma_B -0.0102 and -0.0010. **P2 FALSIFIED**,
  which licenses: "removing the argsort and the division alone recovers at most a quarter: H_build fails here in P2's
  form".
- **The two add up:** A 0.9573 and 0.9560, inside [0.80, 1.20]. **P4 HELD:** "the two shares are read as parts of one
  gain that add".
- **Every arm, reuse included, left the losses and adapter gradients byte-identical under the deterministic mode** (P1
  HELD), and **the route check stayed silent** in every presentation and probe arm (P5 HELD).
- This is the outcome the registration wrote down for its alternative, H_stall: "P2 FALSIFIED, P3 FALSIFIED, P4 HELD".
- **The reducer reproduces the verdict.** `bench/rpa/rpa_reduce.py`, the copy the box staged, writes `verdict.json` from
  the receipts committed here, byte for byte ([below](#re-deriving-the-verdict)).

## The reading (`rpa-5090-1`)

Every statistic is paired inside a step and then a median over the 32 timed steps (2 to 33). The median wall per arm and
draw, in seconds (a presentation's `zero_grad` and `layer_major_step`):

| draw | `off` | `read_only` | `build_only` | `on` |
|---|---|---|---|---|
| `a` | 3.5055 | 2.8748 | 3.5084 | 2.8414 |
| `b` | 3.4993 | 2.8611 | 3.5117 | 2.8299 |

The statistics the rule reads:

| draw | D (s) | D_R (s) | D_B (s) | sigma_R | sigma_B | A | S |
|---|---|---|---|---|---|---|---|
| `a` | 0.6621 | 0.6406 | -0.0068 | **0.9675** | **-0.0102** | **0.9573** | 1.2343 |
| `b` | 0.6643 | 0.6357 | -0.0007 | **0.9569** | **-0.0010** | **0.9560** | 1.2348 |

- **The self-pairs** (`median_s(arm_b(s) / arm_a(s))`) all sit inside [0.98, 1.02]: `off` 0.9971, `read_only` 0.9953,
  `build_only` 0.9978, `on` 0.9969.
- **The gate:** `min(S_a, S_b)` is 1.2343, above 1.05, and D is above 0 in both draws.
- **The resolution:** `max |self-pair - 1| x median off` is 0.0248 s (draw `a`) and 0.0247 s (`b`), under 0.10 x D
  (0.0662 and 0.0664 s).
- **The gross check:** every step-0 presentation's adapter gradients have a global cosine of at least 0.999919 to
  `off_a`'s (bar 0.999); the largest per-tensor relative L2 is 0.0251, the float atomics' spread between two draws of one
  arm (`off_b` against `off_a`: 0.0217).
- **Every VOID term passed:** the warm-up's four calls in index order, `off`'s with its drift guard (336 stagings) and
  the other three at 96; 48 patched modules, 48 offload handles and 48 layers on e4b's reentrant checkpoint; 34 steps of
  eight presentations in the registered order, from the snapshot; stagings 96 at the first presentation and 95 after;
  the plan and shadow counters exactly the registration's table in every census and speed presentation (`off`: 384
  built, 0 reused; the other arms: 192 built, 192 recorded, 192 reused, one route check; `read_only`: 192 shadow device
  builds; `build_only`: 192 shadow reads, all 192 with host lists equal to the reused plan's); `fast.dispatch_plan`
  bound to the wrapper in exactly the two variant arms; no grouped dispatch; step 0's four losses bit-identical across
  all eight presentations.

### Identity and the route check (P1, P5)

All eight probe arms ran their three steps under `enable_training_determinism()` and `E4B_TRAIN_DETERMINISTIC=1`, from
the snapshot, with no error. `P_off_1` and `P_off_2` agree, and every other arm equals `P_off_1` on every step's
per-micro-batch loss hex and every gradient fingerprint; the final adapter fingerprint of all eight is `8145a24d...`.
No `RoutePlanMismatchError` was raised anywhere.

### Reported (no reading rests on these)

- **The census (P6).** Flagged synchronising calls: `off` 409, `read_only` 217, `build_only` 409, `on` 217. So
  `off - on` is 192 (the arithmetic says 191; RPX's census also read 192), `build_only - on` 192 and
  `read_only - on` **0**: the device-side build did not synchronise on its own.
- **The pieces on their own (P7),** on the card, at step 0's token counts (114, 184, 332, 486) and the run's largest
  (800), k = 8, E = 128, 200 timed repetitions on an idle device. Median device time per call, in microseconds:

  | T | argsort | division | count kernel | read (`counts.tolist()`) | the read-only arm's shadow build | `_dispatch_plan` whole |
  |---|---|---|---|---|---|---|
  | 114 | 69.7 | 31.3 | 65.5 | 31.3 | 150.9 | 190.5 |
  | 184 | 70.9 | 31.5 | 65.3 | 31.4 | 150.4 | 189.6 |
  | 332 | 74.2 | 31.2 | 66.0 | 31.1 | 149.9 | 190.3 |
  | 486 | 75.7 | 31.3 | 65.3 | 31.2 | 150.8 | 189.7 |
  | 800 | 116.9 | 30.2 | 63.9 | 30.8 | 195.5 | 239.8 |

  The host wall of the read alone was about 19 us at every T. The reducer's per-pass values beside them (over the
  192 recompute passes a step): `D_R / 192` = 3.336 ms (`a`) and 3.311 ms (`b`) against a read of about 0.03 ms;
  `D_B / 192` = -0.035 and -0.003 ms against an argsort and division of about 0.1 ms; the residual
  `(D - D_R - D_B) / 192` = 0.147 and 0.152 ms against a count kernel of about 0.065 ms.
- **What that suggests, not licensed.** Removing the read saves about a hundred times what the read itself costs on an
  idle device. That fits H_stall as the registration describes it ("the host waits at each read for the stream to
  drain, and the device then waits while the host launches the rest of the layer's recompute and backward"), but the
  licence for P3 FALSIFIED excludes "that the read's own latency is the mechanism (P7)", and nothing here measures the
  stall itself.
- **Speed beside RPR.** S = 1.2343 and 1.2348, far above RPR's registered band [1.0029, 1.0120]; the ratios off over
  `read_only` were 1.2218 and 1.2214, off over `build_only` 0.9981 and 0.9998. The residual J was 0.0266 and 0.0301 s.
  One `off` step in 32 sat above 1.1 times its median in draw `b`, none in `a`.
- **Memory.** Every arm's timed peak was 7,962,888,192 bytes; the allocated memory at the speed run's start was
  4,407,655,424 bytes.

## Against the predictions

| prediction (registered) | reading |
|---|---|
| P1 HELD about 90% | HELD |
| P5 HELD about 97% | HELD |
| P2: HELD 10%, FALSIFIED 65%, INCONCLUSIVE 10% | **FALSIFIED** |
| P3: HELD 10%, FALSIFIED 65%, INCONCLUSIVE 10% | **FALSIFIED** |
| P4: HELD 60%, FALSIFIED 15%, INCONCLUSIVE 10% | **HELD** |
| P6: `off - on` 191, `build_only - on` 192, `read_only - on` 0 | 192, 192, 0 |
| H_build: P2 HELD, P3 HELD, P4 HELD | not so |
| H_stall: P2 FALSIFIED, P3 FALSIFIED, P4 HELD | so |

## The box

| box | card | host CPU, logical CPUs | launcher start to finish (UTC, 2026-12-18) | USD (worst case) | reading |
|---|---|---|---|---|---|
| [`rpa-5090-1`](receipts/rpa-5090-1/README.md) | RTX 5090, PCIe gen 4 x16 | AMD EPYC 7742, 256 | 14:04:33 to 14:36:29 | 1.334 (3.80) | VALID |

- **Code:** experts4bit-qlora 0.59.0 at `0fd9fd7c5`, the lane head with `main` at `40fe4016` (the 0.59.0 release)
  merged in; grouped-nf4-gemm 0.51.0 at `30adb1bf` (e4b CI's pin), torch 2.8.0+cu128, transformers 5.18.0,
  bitsandbytes 0.50.2. The launch commit's package tree `c21188d6` is `main`'s since 0.59.0 and at this pull request's
  base (Amendment 1: the box's package tree is `main`'s at the launch commit, not the hash the registration names).
- **Registered first** (GitHub's record of `registration/rpa`, UTC): the branch was created with the registration alone
  (`476d75ae`, 2026-12-17 19:18:00Z); Amendment 1 (`9e8a8eee`) was pushed alone at 19:21:41Z and the kit (`b9ffbc7e`) at
  19:28:34Z. `main` was merged in (`0fd9fd7c`) and pushed at 2026-12-18 13:59:34Z, before the owner line and the
  launch.
- **The owner line** is on #2271 at 14:00:30Z: one RTX 5090 at most 1.00 USD/h, a 2.5 h cap and a worst case of USD
  3.80, machines 56838 and 34917 excluded. The box was vast machine 34351, the host of lane XNF's box and of both of
  lane XN3's.
- **A first launch** at 14:03:08Z was refused by the receipt store before any rental (an uncommitted receipt of
  another run); nothing was rented and the same id was launched at 14:04:33Z.
- **No A2000 pre-flight ran;** the kit's CPU tests passed at the launch commit (the owner line).
- **The premise** (`tests/test_route_plan_reuse.py`, `test_layer_major.py`, `test_offload_hold.py` and
  `test_offload.py` at the launch commit) passed 92 of 92 with none skipped, the registered count.
- **The time.** The install from 14:05:45Z, the 57 GB fetch from 14:08:58Z, the one process from 14:16:07Z (the load
  took 59.9 s). The instance was destroyed at 14:36:28Z.

## Re-deriving the verdict

`python bench/rpa/rpa_reduce.py --dir bench/rpa/receipts/rpa-5090-1 --out verdict.json`, the runner's invocation,
writes the committed `verdict.json` byte for byte (sha256 `2d2851d1b059c7c65af84f476868149e150090ab7d0d303b495095122dc83fd7`),
and its stdout is `summary.txt`'s `RPA_VERDICT` line. The reducer takes medians (`statistics.median`), plain ratios and
counts, and no quantile, so the bytes do not depend on the platform's maths library: they were checked on Linux under
Python 3.11 (the box's and CI's) and on macOS under Python 3.15. `tests/test_rpa_results.py` requires them.

## What it licenses

In the registration's words (`RPA-PREREG.md`, "Predictions" and "Consequence, registered now"). The rows of its licence
table that this reading meets, verbatim:

| verdict | licenses | does not license |
|---|---|---|
| reading VALID | the speed rules (self-pairs, gate, resolution) and P2, P3, P4 may be read | anything by itself |
| P1 HELD | each variant, and reuse itself, leaves P140's losses and adapter gradients unchanged byte for byte under the deterministic mode, on this card and stack | identity without the deterministic mode |
| P2 FALSIFIED | removing the argsort and the division alone recovers at most a quarter: H_build fails here in P2's form | that the device-side build as a whole is not the cost (the count kernel is in no single removal: P4's residual and P7); a mechanism for the rest |
| P3 FALSIFIED | removing the read alone recovers at least half of RPR's saving | that the read's own latency is the mechanism (P7); if the census's `read_only - on` is not 0, the RESULTS file says the device-side build synchronised on its own |
| P4 HELD | the two shares are read as parts of one gain that add | |
| P5 HELD | no recompute in these presentations routed differently from its forward | that none ever does |
| P6, P7 (REPORTING) | the numbers as measured | any verdict |

- **The split, as measured.** On this box, of RPR's saving of about 0.66 s a step, removing the read alone recovered
  96.8% and 95.7%, removing the argsort and the division alone none (-1.0% and -0.1%), and the two add up to 95.7% and
  95.6%. The rest, about 4.3%, is in no single removal: the count kernel, the route check's three operations and the
  wrapper's call (P4's residual).
- **What P2 FALSIFIED does not show.** "that the device-side build as a whole is not the cost (the count kernel is in no
  single removal: P4's residual and P7)". Here that residual is at most about 4.3% of the saving, so the count kernel
  cannot carry more than that on this box.
- **The census condition of P3's licence.** `read_only - on` read 0, so this file has no device-side synchronisation to
  report.
- **The follow-up.** The consequence for this reading: "Either outcome names the follow-up it points to (a cheaper plan
  build under H_build; a read that does not stall the host under H_stall), as a new issue, not as this lane's work."
  The outcome is H_stall's; the follow-up is #2287.
- **No claim row.** The consequence: "no claim row: RPA says where RPR's gain comes from on this box; it licenses no
  speed (RPR's lane does that) and no default." This pull request adds no claim row, STATUS clause or README sentence,
  and no default moves. `E4B_ROUTE_PLAN_REUSE` stays opt-in, default off.

## What it does not show

- **The mechanism.** Removing the read recovers the saving; why it costs that much is not measured. The licence for P3
  FALSIFIED excludes "that the read's own latency is the mechanism (P7)".
- **Identity without the deterministic mode.** P1 holds under `enable_training_determinism()`; without it the speed
  run's step-0 gradients agree to a cosine of at least 0.999919, the spread of two draws of one arm.
- **Other models, cards, recipes or `moe_group`.** One card class (RTX 5090), one model (Qwen3-30B-A3B), P140's recipe
  and data, `moe_group=1`. RPR's gains on OLMoE and Mixtral-8x7B (`bench/rpf/RESULTS-rpf.md`) are not split here.
- **Any speed claim for reuse.** RPR's lane owns that; S here is the gate's ratio, reported.

## Where each number comes from

- **The verdict:** `receipts/rpa-5090-1/verdict.json`, written on the box by `bench/rpa/rpa_reduce.py`.
- **Walls, losses, stagings, plan and shadow counters, step-0 comparisons, peaks:** `speed.json` (34 steps of eight
  presentations), as summarized in `verdict.json`'s `speed`, `gross` and `reporting`.
- **The warm-up and the load:** `warmup.json`, and `summary.txt`'s `RPA_LOAD` and `RPA_WARMUP` lines.
- **The census (P6):** `census.json`. **The microbenchmark (P7):** `micro.json`. **The probe (P1):** `probe.json`.
- **The box:** `summary.txt`, `outer.log`, `logs/box.log` and `forensics.txt`.
- **Push times:** GitHub's record of `registration/rpa`. **The owner line:** #2271.
- **Cost, launch-to-finish times and teardown:** the launcher's receipts, which are only in the receipt store.
