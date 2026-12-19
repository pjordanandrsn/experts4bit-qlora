# BIX read: with the backward's index tensors kept on the device, backward prefetch's copy overlaps the backward and P140's layer-major step runs 1.16x faster (Q1 LICENSED, Q2 HELD, P2 HELD, every identity check HELD)

Registered in [`BIX-PREREG.md`](BIX-PREREG.md), with [Amendment 1](BIX-PREREG-AMENDMENT-1.md),
[Amendment 2](BIX-PREREG-AMENDMENT-2.md) and [Amendment 3](BIX-PREREG-AMENDMENT-3.md); the work item is #2303. The
registration was pushed alone on the protected branch `registration/bix` (`db954cc0a`) before the change was merged there,
and each amendment alone before the kit changes that carry it out. The box ran the lane head `429807bfd` (the
registration, the change, the kit and Amendments 1 to 3, with `main` at `7e688387b` merged in). Receipts:
[`receipts/bix-5090-1/`](receipts/bix-5090-1/README.md).

**The question.** Backward prefetch (`E4B_BACKWARD_PREFETCH=1`, BPF) copies the next layer's offloaded experts on a side
stream during the backward, but lanes BPF and BPH found it did not speed up P140's layer-major step, and #2301 named a
likely cause: the backward's recompute makes small pinned index uploads on the compute stream right after each prefetch
copy is issued, and on this card such an upload waits for the copy. The change under test, `E4B_BACKWARD_INDEX_CACHE=1`
(#2303), keeps the forward's device index tensors for the backward (grouped-nf4-gemm's upload memo widened for the step,
and the dgrad's tiles built ahead in the forward), so the backward makes no upload. BIX ran four arms at `moe_group` 1
and 4 on P140's configuration, one RTX 5090: `off` (neither flag), `bpf` (the prefetch), `bpfx` (the prefetch and the
change) and `idx` (the change alone), sixteen presentations a training step.

**The reading is `bix-5090-1`'s: VALID.**
- **Q1 LICENSED.** `off1` over `bpfx1`: S = **1.1636** (draw `a`) and **1.1740** (draw `b`), against the bar 1.05; the
  self-pairs `off1` **1.0029** and `bpfx1` **0.9982**, inside [0.98, 1.02].
- **Q2 HELD.** The device's busy time (the median of three profiled presentations) fell from **3.1684 s** (`off1`) to
  **2.5779 s** (`bpfx1`): a drop of **0.5905 s**, against the bar of half `bpfx1`'s prefetch copy time, 0.5626 s (`P` =
  1.1253 s).
- **P2 HELD.** In every timed presentation, both `moe_group` values, the cache arms' backward made **0** pinned index
  uploads, and every `off` and `bpf` presentation's backward made some (medians **636.5** at `moe_group=1`, **186** at 4).
- **P1, P1x, P4, P1g, P1s and P3 HELD** at both `moe_group` values: every probe arm's losses, gradient fingerprints and
  final adapters equal the control's bytes, the held-out loss is the same bits in every arm, and the change added at most
  790,016 B to an arm's peak against the bar 16,777,216 B.
- **The reducer reproduces the verdict.** `bench/bix/bix_reduce.py` writes the committed `verdict.json` from the receipts,
  byte for byte ([below](#re-deriving-the-verdict)).

## The speed run

34 steps (2 warm, 32 timed), every step presenting each arm twice (`a` and `b` draws) in the registered Williams-square
order, then one optimizer step. Timed medians, from `speed.json` (S is the median over steps of the per-step ratio):

| arm | flags | median wall `a` / `b` (s) | `off` over the arm, `a` / `b` | stall / slack (ms) |
|---|---|---|---|---|
| `off1` | none | 3.1955 / 3.1928 | 1 | 0.0 / 0.0 |
| `bpf1` | prefetch | 3.1690 / 3.1598 | 1.0042 / 1.0067 | 0.0 / 456.9 |
| `bpfx1` | prefetch + cache | 2.7265 / 2.7217 | **1.1636 / 1.1740** | 617.0 / 0.0 |
| `idx1` | cache | 3.2250 / 3.2087 | 0.9943 / 0.9981 | 0.0 / 0.0 |
| `off4` | none | 2.8084 / 2.8062 | 1 | 0.0 / 0.0 |
| `bpf4` | prefetch | 2.8085 / 2.8050 | 1.0038 / 1.0030 | 0.0 / 300.9 |
| `bpfx4` | prefetch + cache | 2.5161 / 2.5205 | 1.1161 / 1.1145 | 802.5 / 0.0 |
| `idx4` | cache | 2.8121 / 2.8171 | 0.9975 / 0.9981 | 0.0 / 0.0 |

- **Neither flag alone helps; together they do.** The prefetch alone (`bpf`) is within 1 % of `off`, as BPF and BPH found.
  The cache alone (`idx`) is within 1 % too (its uploads only move from the backward to the forward). With both, the step
  is 0.44 to 0.47 s shorter at `moe_group=1` (REPORTING: 40 to 42 % of the 1.1221 s that 47 copies of 23.87 ms take on
  this host's link) and 0.29 s shorter at `moe_group=4`.
- **The stall moved.** With the prefetch alone the copies finished early (457 ms of slack: time the copy was ready before
  the compute stream reached it) and the compute stream never waited on one. With both flags the compute stream waits on
  the copies (617 ms of stall at `moe_group=1`): the copies, no longer held behind the uploads, now run beside the
  kernels, and on this host's link (pinned host-to-device ceiling 14.25 GB/s) they take longer than the backward's
  kernels. So the remaining critical path is the copies themselves; a faster link would shorten the step further.
- **`moe_group=4` is REPORTING.** There the pair gains 1.1161 / 1.1145, and its busy time drops 0.4608 s against half its
  copy time, 0.5615 s (below the bar Q2 applies at `moe_group=1`; not registered at 4).

## The device's busy time (Q2)

Per arm, three presentations under `torch.profiler` (CUDA activity only), after the speed run; `B` is the union of every
device record, `P` the prefetch copies' summed time (`busy.json`):

| arm | `B` (s) | `B` over the timed median wall | `B(off) - B(arm)` (s) |
|---|---|---|---|
| `off1` | 3.1684 | 0.992 | |
| `bpf1` | 3.1622 | 1.000 | 0.0062 |
| `bpfx1` | 2.5779 | 0.946 | **0.5905** |
| `idx1` | 3.1647 | 0.985 | 0.0037 |
| `off4` | 2.9716 | 1.059 | |
| `bpf4` | 2.9607 | 1.055 | 0.0109 |
| `bpfx4` | 2.5108 | 0.997 | 0.4608 |
| `idx4` | 2.9717 | 1.055 | -0.0001 |

The prefetch alone changes the device's busy time by 6 ms of its 1.12 s of copies: the copies overlap nothing, as BPH
measured. With the cache they overlap 0.59 s of kernels. The host's class (REPORTING, from `B(off1)` over `off1`'s
timed median wall, 0.992) is **GPU-bound**.

## The uploads (P2, and REPORTING)

Per presentation, grouped-nf4-gemm's pinned rings' `staged` counts, read at the backward's entry and exit (`speed.json`;
medians over the timed presentations):

| | `off1` / `bpf1` | `bpfx1` / `idx1` | `off4` / `bpf4` | `bpfx4` / `idx4` |
|---|---|---|---|---|
| forward | 570 | 634.5 / 635 | 138 | 184 |
| backward | 636.5 | **0** | 186 | **0** |

- **Every upload moved out of the backward.** With the cache the forward makes about 65 more uploads a step at
  `moe_group=1` (46 at 4): the dgrad's tiles built ahead, one per dispatch, less the forward's own repeats the widened
  memo now holds.
- **Where they come from** (REPORTING, read only in the census and the probe, Amendment 3): in a flag-off backward, the
  recompute's ids, forward tiles and LoRA bucket plans, and the dgrad's 32-row tiles (`build_group_tiles@32`, 192 a step at
  `moe_group=1`, 48 at 4); with the cache, none. The uploads are small: at most 2,328 B each at `moe_group=1` and
  4,176 B at 4 (`busy.json`'s trace).
- **The trace's prefetch match read nothing.** The trace counts an upload as "behind a prefetch" against a copy of exactly
  339,738,624 B; the prefetch moves a layer's stack as several tensor copies, none of that size, so every trace recorded
  no prefetch copy and the "issued while a prefetch ran" and "behind a prefetch" counts are 0 by construction, not a
  reading (REPORTING only; no verdict reads them). The uploads' own waits differ as expected: a median of about 37 to 44 ms
  in `off1` and `bpf1` (queued behind the compute stream's work) against about 0.001 ms in `bpfx1` (forward uploads only).

## Identity and memory

- **P1 (`moe_group=1`) and P1x (4) HELD.** Under e4b's deterministic mode, twelve probe arms of 3 steps each from the
  snapshot: every arm's losses (hex), gradient fingerprints and final adapters equal `off_1`'s, with the control `off_2`
  reproducing `off_1` (`probe.json`).
- **P4 HELD.** The held-out loss after every `moe_group=1` probe arm is `0x1.0d3adf2000000p+1`.
- **P1g HELD** at both values: every arm's step-0 gradients within 0.0228 (max relative difference) of `off_a`, under the bar
  0.0649 (`moe_group=1`) / 0.0638 (4), cosines at least 0.99992.
- **P1s HELD** at both values: every arm's losses are `off_a`'s bits at every step.
- **P3 HELD.** The largest timed-step allocated peak of `bpfx` over `bpf`, and of `idx` over `off`: 789,504 B and
  790,016 B at `moe_group=1`, at most 480,768 B at 4, against 16,777,216 B.
- **Host memory (REPORTING, Amendment 1).** The process's peak resident set was 87,427,072,000 B (81.4 GiB); at the same
  moments `RssAnon` read 6.05 GB and `RssFile` 0.53 GB, so the peak was not held at the end of the speed run or the probe.

## What it licenses

As the registration's licence table words them:

- Q1 LICENSED: "`E4B_BACKWARD_PREFETCH=1` with `E4B_BACKWARD_INDEX_CACHE=1` speeds up P140's layer-major step at
  `moe_group=1` by S as measured, on this host (its CPU loop and class stated)". S is 1.1636 / 1.1740; the box's CPU loop
  read 29.96 (best of three, against the floor 26.00) and the host's class is GPU-bound. It does not license "the
  speed-up on other hosts; a default".
- Q2 HELD: "with the change, the prefetch copies overlap the backward's kernels by at least half their time on this host".
- P2 HELD: "the change removes every pinned index upload from the backward of P140's layer-major step".
- P1, P1x, P4, P1g, P1s and P3: as BPH's licence rows, with the change and the pair in the place of the flag.

## Consequence, as registered

"Q1 LICENSED with P2, Q2, P1, P4, and the `moe_group=1` P1g, P1s and P3 HELD": all hold. The registration's consequence:

- **A RESULTS file:** this one.
- **"the change's docstring may cite it":** that is package text. It follows in its own pull request after this one
  merges, so this pull request merges exactly the package tree the box installed.
- **"No claim row and no default change"** "from one host: a claim row needs a second host's reading, by amendment." No
  claim row is added, and both flags stay opt-in.
- **"The pull request then merges with the change opt-in."**

## The box

- `bix-5090-1`, launched from `429807bfd` on 2026-12-19 at 00:32:08Z; the owner line is on #2303 at 00:31:42Z.
- One RTX 5090 (32,607 MiB, compute capability 12.0, a PCIe link of gen 4 x16, pinned host-to-device ceiling 14.25 GB/s)
  on an AMD EPYC 9755 host with 48 CPUs visible and 108 GiB of `MemTotal` (`forensics.txt`, `logs/box.log`). The box's
  single-thread loop read 29.96 (Python 3.11), over the floor 26.00.
- The tripwire read e4b 0.59.0 at the launch commit, grouped-nf4-gemm 0.51.0, torch 2.8.0+cu128 and transformers 5.18.0.
  The premise passed 222 of 222, none skipped. The install from 00:33:04Z, the fetch from 00:35:36Z, the run from
  00:38:52Z; the launcher finished at 01:14:38Z.
- **The package tree** the box installed is `8c21b781d6a9f79674f96bb3ca5ed9337eda94d6` (`registration.json`): `main`'s at
  `7e688387b` plus the change. This pull request's results commit changes nothing under `experts4bit_qlora/`.
- USD 1.256, against the registration's worst case of 4.00.

## Re-deriving the verdict

`python bench/bix/bix_reduce.py --dir bench/bix/receipts/bix-5090-1 --out verdict.json` reads the warm-up, census, speed,
busy and probe records and writes the committed `verdict.json` byte for byte (sha256 `014eb3dc735209ea…`, the full digest
in the receipt's `SHA256SUMS`); its stdout is `summary.txt`'s `BIX_VERDICT` line. `tests/test_bix_results.py` checks both,
and the numbers above.
