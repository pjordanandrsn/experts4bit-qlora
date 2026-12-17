# RPX read: route-plan reuse stays byte-identical at `moe_group=4` (P1 HELD), and its saving there shrinks far less than the reads it removes (P2 FALSIFIED)

Registered in [`RPX-PREREG.md`](RPX-PREREG.md) and [Amendment 1](RPX-PREREG-AMENDMENT-1.md); the work item is #2252. The
lane stacks two changes already on `main`: RPR (`E4B_ROUTE_PLAN_REUSE=1`, #2248, lane #2247,
[`RESULTS-rpr.md`](../rpr/RESULTS-rpr.md)) and XMB (`layer_major_step(..., moe_group=4)`, #2246, lane #2245,
[`RESULTS-xmb.md`](../xmb/RESULTS-xmb.md)). RPX changes no package code.

**The question.** On P140's configuration (Qwen3-30B-A3B under expert offload, `enable_fast_train(dgrad=True)`, P140's
recipe and data, `layer_major_step`, one RTX 5090), take the four arms `1off`, `1on`, `4off` and `4on` (`moe_group` 1 or
4, `E4B_ROUTE_PLAN_REUSE` 0 or 1). Does part of RPR's gain disappear at `moe_group=4`, or do the two gains multiply? And
does RPR stay byte-identical at `moe_group=4`?

**The reading is `rpx-5090-1`'s: VALID.**
- **P1 HELD:** under e4b's deterministic mode, RPR at `g = 4` gives the same loss hex, gradient fingerprints and final
  adapters as `g = 4` without it, and the `g = 1` control reproduces RPR's own identity.
- **P2 FALSIFIED:** the retention rho = d_4 / d_1 of RPR's per-step saving is 0.6833 and 0.6894 on the two draws, both at
  or above the 0.60 bar. RPR's own model put it at 0.246.
- **P3 MULTIPLICATIVE:** the interaction I is 0.9832 and 0.9999, both strictly inside (0.97, 1.03).
- **P4 HELD:** at `g = 4` the reuse adds 0.4346 MiB to the timed peak, against 16 MiB.
- **P5 HELD:** no `RoutePlanMismatchError` anywhere.
- **The reducer reproduces the verdict.** `bench/rpx/rpx_reduce.py`, the copy the box staged, writes the box's
  `verdict.json` from the receipts committed here, byte for byte ([below](#re-deriving-the-verdict)).

## The reading (`rpx-5090-1`)

Every statistic is paired inside a training step: each of the 34 steps presented its four micro-batches eight times
(each arm twice, draws `a` and `b`, in the registered Williams order with the draws swapping halves every four steps),
then took one optimizer step. Medians are over the 32 timed steps (2 to 33). The wall is a presentation's `zero_grad`
and `layer_major_step`, CUDA-synchronised at both ends; it leaves out the optimizer step.

| arm | `moe_group` | `E4B_ROUTE_PLAN_REUSE` | median s/step, draw a | draw b | self-pair b/a, band [0.98, 1.02] | timed peak (B) |
|---|---|---|---|---|---|---|
| `1off` | 1 | 0 | 3.5977 | 3.5780 | 0.9980 | 7,962,888,192 |
| `1on` | 1 | 1 | 2.8827 | 2.8800 | 1.0021 | 7,962,888,192 |
| `4off` | 4 | 0 | 2.5144 | 2.5156 | 1.0000 | 8,551,946,752 |
| `4on` | 4 | 1 | 2.0814 | 2.0748 | 0.9990 | 8,552,402,432 |

| term (per draw, each a median over steps of a within-step difference or ratio) | rule | draw a | draw b |
|---|---|---|---|
| d_1 = 1off - 1on, s | | 0.7145 | 0.7086 |
| d_4 = 4off - 4on, s | | 0.4882 | 0.4885 |
| S_R1 = 1off / 1on | the gate: min at least 1.05 (Amendment 1, A1.3) | 1.2473 | 1.2399 |
| rho_prod = 4off / 1off | the product check: min at least 0.65 | 0.7016 | 0.7012 |
| **rho = d_4 / d_1** | **P2: HELD if both <= 0.45, FALSIFIED if both >= 0.60** | **0.6833** | **0.6894** |
| c_4 / c_1 = rho x 191 / 47 | what one removed read is worth at `g = 4` against `g = 1` | 2.777 | 2.802 |
| **I = (1on x 4off) / (1off x 4on)** | **P3: MULTIPLICATIVE if both strictly inside (0.97, 1.03)** | **0.9832** | **0.9999** |
| S_X4 = 1off / 4off | reported, against XMB's [1.07, 1.55] | 1.4252 | 1.4261 |
| S_R4 = 4off / 4on | reported, against [1.0008, 1.0045] | 1.2383 | 1.2414 |
| S_both = 1off / 4on | reported, against [1.0708, 1.5570] | 1.7708 | 1.7825 |

- **The order of reading** (the registration's "Consequence"): nothing VOIDed the reading or the speed, both gross
  checks held, all four self-pairs are inside [0.98, 1.02], the gate passed (min S_R1 1.2399) and the product check
  passed (min rho_prod 0.7012). So P2 and P3 were read.
- **P2.** Both draws are above 0.60, so FALSIFIED. In the registration's per-read terms, one read that RPR removes at
  `g = 4` is worth 2.78 to 2.80 times one it removes at `g = 1`, against the 2.44 at which the registration's FALSIFIED
  bar sits and the 1.0 of RPR's model.
- **P3.** I is within 2 % of 1 on both draws, so the two gains multiply on this box: the product of the medians S_R1 and
  S_X4 is 1.7672 (the smaller of each), against S_both 1.7708. In the registration's terms, rho (0.68 to 0.69) sits close to
  rho_prod (0.70), the value it takes if the gains multiply.
- **The binding.** Every presentation built, recorded and reused the registered plan counts (`1off` 384 builds, `1on`
  192 built, recorded and reused with one flag read, `4off` 96, `4on` 48, 48 and 48 with one), with no `fresh`, no shape
  fallback and no mismatch; every `g = 4` presentation made 96 grouped dispatches over 384 micro-batch passes, and every
  `g = 1` presentation none. Stagings were 96 on the run's first presentation and 95 on every later one.
- **The gross checks (XMB's G1 and G2).** The warm-up guard's grouped losses are within a relative 0.00942 of the stock
  forward's (bar 0.01). The step-0 adapter gradients of every `g = 4` presentation have a global cosine of at least
  0.98246 to `1off_a`'s (bar 0.9).
- **Step 0.** Its four per-micro-batch losses are the same bits in all four `g = 1` presentations and in all four `g = 4`
  presentations, and the `g = 4` bits differ from the `g = 1` bits (XMB's N1, as predicted there). At every later step
  too, the four `g = 1` presentations share their losses' bits, and so do the four `g = 4` ones (REPORTING).

## What held

- **P1, identity at `g = 4` (STRICT): HELD.** The probe ran eight short arms of three steps each under
  `enable_training_determinism()` and `E4B_TRAIN_DETERMINISTIC=1`, each from the same snapshot.
  - The four `g = 4` arms (`P4_off_1`, `P4_on_1`, `P4_off_2`, `P4_on_2`) have the same per-micro-batch loss hex and the
    same gradient fingerprint at every step, and the same final adapters (`ee8edd6e...`).
  - The four `g = 1` arms, the control, do the same (final adapters `8145a24d...`), so RPR's own identity reproduces in
    this probe.
  - Every `on` step built 48 plans at `g = 4` (192 at `g = 1`) and reused as many with one flag read; every `off` step
    built 96 (384). No probe step met an unverified model.
- **P4, memory (STRICT): HELD.** The largest timed-step peak of `4on` is 455,680 B (0.4346 MiB) above `4off`'s on each
  draw, against 16 MiB. At `g = 1` the difference is 0 (REPORTING).
- **P5, the route check (STRICT): HELD.** No `RoutePlanMismatchError` in the warm-up, the census, any of the 272
  presentations or any probe arm.
- **P6, the census (REPORTING).** Flagged synchronising calls on one step-0 presentation per arm: `1off` 409, `1on` 217,
  `4off` 120, `4on` 73. So `1off - 1on` is 192 (registered 191; RPR's three boxes also read one more),
  `4off - 4on` 47 (registered 47), and `1off - 4off` 289 (registered 288).

## Against the predictions

| prediction (registered) | reading |
|---|---|
| P1 HELD, 85 % | HELD |
| P5 HELD, 95 % | HELD |
| P4 HELD, 90 % | HELD, 0.4346 MiB |
| P2 (Amendment 1, A1.5): HELD 30 %, FALSIFIED 40 %, INCONCLUSIVE 15 %, UNTESTED or VOID 15 % | FALSIFIED |
| rho 0.244 to 0.246 under RPR's model; 0.645 to 0.935 under the product with XMB's band | 0.6833 and 0.6894; rho_prod read in-run 0.7016 and 0.7012 |
| P3: SUB_MULTIPLICATIVE under RPR's model at a gate-passing S_R1; I at or above 1 under the per-layer stall model | MULTIPLICATIVE, I 0.9832 and 0.9999 |
| S_R1 in RPR's [1.0029, 1.0120] | 1.2399 (min), above |
| S_X4 in XMB's [1.07, 1.55] | 1.4252 (min), inside |
| S_R4 in [1.0008, 1.0045] | 1.2383 (min), above |
| S_both in [1.0708, 1.5570] | 1.7708 (min), above |

The bands for S_R1, S_R4 and S_both were priced from TC1's sync cost, as RPR's were; Amendment 1 (A1.4) kept S_R1's band
as the registration's prediction, knowing RPR's three boxes all read far above it. A reading outside a band is recorded
as outside it.

## An observation: RPR's saving depends on the host, and this is a slow host

RPR's own lane found its gain host-dependent: S_L 1.26, 1.23 and 1.08 on its three boxes, where the flag-off step took
about 2.8, 2.9 to 3.1 and 1.7 s ([`RESULTS-rpr.md`](../rpr/RESULTS-rpr.md), "Speed: P2 UNTESTED, and what the boxes
show"). This box's `1off` step took 3.598 s, on a wall that leaves out the optimizer step. That is slower than any of
RPR's or XMB's boxes:

| box | host CPU, logical CPUs visible | PCIe link | pinned H2D ceiling | layer-major step, flag off / `g = 1` |
|---|---|---|---|---|
| `rpx-5090-1` | AMD EPYC 7642, 192 under a 23.04-CPU quota | gen 4 x16 | 20.05 GB/s | 3.598 / 3.578 s (`1off`, no optimizer step) |
| `rpr-5090-1` / `-2` / `-3` | see RESULTS-rpr.md | gen 4, gen 4, gen 5 | 22.63, 27.54, 45.36 GB/s | about 2.8, 2.9 to 3.1, 1.7 s |
| `xmb-5090-2` | AMD Ryzen 9 7950X, 32 | gen 5 x16 | 43.67 GB/s | 1.532 / 1.517 s (G1) |

- **This is an observation, not attributed.** Amendment 1 (A1.4) registered that rho is a ratio of two savings measured
  on one host in the same steps, and that what the host moves is d_1, and with it how well rho is resolved. Here d_1 is
  0.71 s, more than RPR's flag saved on any of its boxes (0.58 s at most), so rho is well resolved on this host.
- **Whether rho itself moves with the host is not measured.** This is one box on one host. P2's verdict is a statement
  about this box.
- **S_X4 here (1.4252) is not XMB's S_4 (1.3211)**: another host, a wall without the optimizer step, a within-step
  pairing, and `CUBLAS_WORKSPACE_CONFIG=:4096:8` (registered, for the probe). This reading does not restate XMB's.

## The box

| box | card, driver | host RAM | launcher start to finish (UTC, 2026-12-17) | USD (worst case) |
|---|---|---|---|---|
| [`rpx-5090-1`](receipts/rpx-5090-1/README.md) | RTX 5090, 620.73.04 | 1,056,624,604 kB | 15:19:34 to 15:54:04 | 1.086 (3.80) |

- **Code:** experts4bit-qlora 0.58.1 at `6f2d3a66`, the head of `registration/rpx`; grouped-nf4-gemm 0.51.0 at `30adb1bf`
  (e4b CI's pin); torch 2.8.0+cu128, transformers 5.18.0, bitsandbytes 0.50.2. The launch commit's package tree
  `47e45d01` is `main`'s at the registration's base `66ebfb29` and at this pull request's base: RPX changes no package
  code. The premise (the route-plan, layer-major, offload and `moe_group` test files at the launch commit) passed 136 of
  136 with none skipped, the registered count.
- **`registration/rpx`, in order** (GitHub's record of the branch, 2026-12-17, UTC):

  | commit | what | pushed |
  |---|---|---|
  | `8529a660` | the registration, alone (the branch's creation) | 14:19:18 |
  | `5c366555` | the kit | 14:29:22 |
  | `6aa8d4fc` then `6f2d3a66` | Amendment 1, a commit holding only the amendment; then the kit's follow-up (the gate and the exclusion in code) | 15:08:05, one push |

  Amendment 1 was committed alone and before any box, as the registration requires of a change. It reached the branch
  in the same push as the kit commit after it, not in a push of its own.
- **The owner line** is on #2252 at 15:19:17Z: one RTX 5090 box, `rpx-5090-1`, at most 1.00 USD/h, a 2.5 h cap and a
  worst case of USD 3.80. The box cost USD 1.086.
- **`registration.json`** names `bench/rpx/RPX-PREREG.md` as `pushed` on `registration/rpx`, at the launch commit, with
  its package tree.
- **One step the registration lists before any box did not run:** the USD 0 correctness pre-flight of the kit on the RTX
  A2000. The owner line records that it did not run (the shared GPU host lacked RAM) and that the kit's CPU rehearsal
  passed. The registration says the pre-flight "sets no bar", and no rule of the reducer reads it; it is disclosed here,
  not used.
- **The kit in this pull request** is `registration/rpx`'s `bench/rpx/`, `tests/test_rpx_kit.py` and its changelog
  fragment at `6f2d3a66`, byte for byte. The box staged the same `rpx_box.py`, `rpx_reduce.py` and `rpx_run.sh`. The
  runner is started by the shared `bench/tc1/tc1_drive.sh`, so the kit carries no driver of its own.

## Re-deriving the verdict

`python bench/rpx/rpx_reduce.py --dir bench/rpx/receipts/rpx-5090-1 --out verdict.json` is the runner's call
(`rpx_run.sh`), pointed at the committed receipts.

- It writes the committed `verdict.json` byte for byte (sha256 `1738e2d4...`), and its stdout is `summary.txt`'s
  `RPX_VERDICT` line. That was checked under Python 3.11 (the box's, and CI's) on Linux, and under Python 3.15 on
  macOS, from the receipt store's copy before anything was committed and from the committed copy after.
- **Python version.** The reducer's two `sum()` calls add booleans (the slow level's share) and lists (the probe's
  binding). No float is summed with `sum()`, so the version caveat lane MNULL met does not move anything here.
- **The test.** `tests/test_rpx_results.py` runs the re-derivation with the interpreter's `sum()` and with a
  left-to-right one, and requires the bytes both ways.

## What it licenses

In the registration's words (`RPX-PREREG.md`, the verdict table and "Consequence, registered now"; Amendment 1 changed
neither):

- **P1 HELD:**
  - Licensed: "RPR leaves `moe_group=4`'s losses and adapter gradients unchanged byte for byte under the deterministic
    mode, on this card and stack".
  - Not licensed: "identity without the deterministic mode; other `g`, models or cards".
- **P2 FALSIFIED:**
  - Licensed: "RPR's saving shrinks far less than the reads it removes (rho and I as measured); RPR's per-read model is
    wrong on this box in that respect".
  - Not licensed: "a mechanism; any default".
- **P3 (MULTIPLICATIVE):**
  - Licensed: "the stack's measured form, beside P2".
  - Not licensed: "a form on another recipe or card".
- **P4 HELD:** "the plan memory at `g = 4`, stated as measured, under / over the 16 MiB bound".
- **P5 HELD:**
  - Licensed: "no `g = 4` recompute in these presentations routed differently from its forward".
  - Not licensed: "that none ever does".
- **The consequence for this reading** (P2 read, P1 HELD, P5 HELD): "a RESULTS file and one claim row for the stack on
  this configuration (S_both with S_R1, S_X4, rho and I beside it), citing RPR's and XMB's own rows if they exist then".
- **On docs and defaults:** "No default changes; turning both on together is documented in `layer_major_step`'s and the
  flag's docstrings only after both lanes' own verdicts allow each lever."

**So this pull request adds this file and its receipts, and nothing to the register, STATUS, the README or a
docstring.**
- **No STATUS clause and no README sentence.** The consequence grants this reading a RESULTS file and one claim row, and
  names nothing else. XMB's and RPR's registrations each named a STATUS clause where they granted one; this one does
  not.
- **No docstring.** Combining the two levers waits for both lanes' own verdicts to allow each lever. XMB's allows
  `moe_group=4` (LICENSED). RPR's does not allow its speed: its P2 is UNTESTED, and RPR's registration licenses for that
  verdict [only what is quoted below](#beside-rprs-own-reading). So neither `layer_major_step`'s docstring nor the flag's
  says to turn both on, and no default moves: `E4B_ROUTE_PLAN_REUSE` stays opt-in (off) and `moe_group` stays 1.
- **The claim row is withheld, not refused.** The registration allows one row for the stack (S_both 1.7708, the smaller
  draw, with S_R1, S_X4, rho and I beside it, citing XMB's row
  `e4b.train.xmb.moe-group-4.layer-major-offload.qwen3.5090.2026-12-17`; RPR has none). This repository's change-impact
  contract (`docs/change-impact.json`, class `measured-result`) requires `docs/STATUS.md` to change in the same diff as
  any new row, and a STATUS entry about the stack is the documentation of combining the levers that waits for RPR's own
  verdict. So the row waits with it: it can land, beside a STATUS clause, once RPR's own lane allows its speed, or if
  the maintainer reads the two rules otherwise. Until then the numbers above are this lane's record.

## Beside RPR's own reading

RPR's lane ([`RESULTS-rpr.md`](../rpr/RESULTS-rpr.md), #2251 on `main`) read P1, P4 and P5 HELD and P2 UNTESTED. For
P2 UNTESTED its registration licenses "nothing about speed; a spare id may be used", and that lane ended without a claim
row or a STATUS clause.

This reading does not change that verdict and does not stand in for it. What it adds is RPX's own: on this box, with
the two levers stacked, rho and I as measured, and RPR's per-read model wrong in that respect. It is not a reading of
RPR's P2 (another registration, another rule, another wall), and it says nothing about RPR's speed on its own, on
another host, or in the stock loop.

## What it does not show

- **A mechanism.** Why one removed read is worth about 2.8 times as much at `g = 4` is not measured. The registration
  names a per-layer stall model (the host queueing a layer's backward work while its staging copy runs); nothing here
  separates it from any other cause, and P2 FALSIFIED does not license one.
- **A default, or a recommendation to combine the levers.** See above.
- **Identity outside the deterministic mode.** The speed presentations' step-0 adapter gradients are not the same
  bytes, `off` against `off` included: the other `g = 1` presentations' cosines to `1off_a`'s are 0.99992 to 0.99993
  (`1off_b` 0.99992), and `1off_a` against itself 1. Their losses are the same bits (above).
- **Other hosts, cards, models, recipes or `g`.** One box on one host (a slow one), one card class (RTX 5090), one model
  (Qwen3-30B-A3B), P140's recipe and data slice, expert offload, e4b's reentrant checkpoint, `layer_major_step`,
  `g` = 1 and 4, 32 timed steps.
- **Training equivalence.** No held-out loss is read in this lane; XMB's N3 covers `moe_group=4` against 1, and RPR's P1
  covers the flag's bytes.

## Where each number comes from

- **The verdict:** `receipts/rpx-5090-1/verdict.json`, written on the box by `bench/rpx/rpx_reduce.py`.
- **Medians, ratios, d, rho, I, self-pairs, peaks and P4:** `speed.json` (each presentation's `wall_s` and `peak_alloc`),
  as reduced in `verdict.json`'s `speed`, `P2`, `P3` and `P4`.
- **The binding, step 0's losses and gradient comparisons:** `speed.json` (`rpr`, `xmb`, `stagings`, `losses_hex`,
  `grads_vs_ref`).
- **The warm-up, the guards and the load:** `warmup.json`, and `summary.txt`'s `RPX_LOAD` and `RPX_WARMUP` lines.
- **P1:** `probe.json`: each arm's steps (`losses_hex`, `grad_sha`, `rpr`) and `adapter_sha_end`. **P6:** `census.json`.
- **The host:** `forensics.txt`, `outer.log` and `logs/box.log`.
- **Push times:** GitHub's record of `registration/rpx`. **The owner line:** #2252.
- **Cost, launch-to-finish times and teardown:** the launcher's receipts, which are only in the receipt store.
