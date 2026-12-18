# BPF read: the backward prefetch keeps every byte (P1, P1x, P1g, P1s, P3 and P4 HELD), but does not speed up P140's step by the bar (P2 NO_GAIN)

Registered in [`BPF-PREREG.md`](BPF-PREREG.md), with Amendments [1](BPF-PREREG-AMENDMENT-1.md),
[2](BPF-PREREG-AMENDMENT-2.md) and [3](BPF-PREREG-AMENDMENT-3.md). The work item is #2273. The change
(`E4B_BACKWARD_PREFETCH`, opt-in) and this lane are one pull request, #2274. The registration was pushed alone on the
protected branch `registration/bpf` before the change, the kit and any box.

**The question.** On P140's configuration (Qwen3-30B-A3B with its experts offloaded to pinned host memory,
`enable_fast_train(dgrad=True)`, P140's recipe and data, `layer_major_step` at `moe_group=1`, one RTX 5090), with
route-plan reuse on in both arms, `E4B_BACKWARD_PREFETCH=1` stages each offloaded layer's experts for the backward on a
side stream, one layer ahead, instead of on the compute stream when the layer is reached. Is the step faster with the
flag on? And are its losses, gradients, adapters and held-out loss the same bytes?

**The lane's outcome: P1, P1x, P1g, P1s, P3 and P4 HELD, and P2 NO_GAIN.**
- **One box read, `bpf-5090-4`, and its reading is VALID.** It installed the lane head `6dea8d55`, whose package tree,
  `7105ac5b`, is `main`'s at the 0.59.0 release (`40fe4016`) plus this change. The three ids before it measured nothing
  ([below](#the-boxes)).
- **No speed-up by the bar.** S is 0.9946 and 0.9959 (the two draws) against the licence bar of 1.05. Both self-pairs are
  inside [0.98, 1.02] (off 1.0012, on 1.0019). In both draws the `on` median was above the `off` one, by 8.6 and 18.0 ms
  on a step of about 2.45 s.
- **The prefetch did run.** In every timed `on` presentation it issued and consumed all 47 prefetches, with 1 backward
  `sync` staging left. The census step reads `sync` 49 and `prefetch` 47. Over the 64 timed `on` presentations, 2,690
  of 3,008 prefetches (0.894) were ready, by host time, when the backward reached their layer. The device's median
  prefetch stall was 0.0 ms and its median slack 608.3 ms.
- **The design's expectation did not appear on this step.** The registration put S in [1.10, 1.40] and the hidden
  fraction `h` in [0.5, 1.0]. `h` read -0.0231 and -0.0176 against this box's own staging time for the 47 copies,
  D = 0.5755 s. The copies the flag moved were hidden (no stall, a median of 608.3 ms of slack), and the step did not
  shorten: on this host the step reads as host-bound ([below](#where-the-copy-time-went-reporting-no-verdict-reads-it)).
- **The identity held.** Under e4b's deterministic mode the losses, adapter gradients, adapters and held-out loss are the
  flag-off arms' bytes at `moe_group=1` (P1, P4) and at `moe_group=4` (P1x). Outside it, the speed run's step-0 gradients
  show no gross difference (P1g), and every speed-run loss is the `off` arms' bits (P1s).
- **The memory cost is under its bound.** The timed-step peak is 274,143,232 B (261.4 MiB) higher with the flag on, in
  both draws, against the bar of 356,515,840 B (one staging plus 16 MiB). P3 holds.
- **The reducer reproduces the file.** `bench/bpf/bpf_reduce.py`, the bytes the box staged, writes the box's
  `verdict.json` from the receipts committed here, byte for byte ([below](#re-deriving-the-verdict)).

## The reading

| | `bpf-5090-4` |
|---|---|
| role | the reading (Amendment 3's added id) |
| lane head, package tree | `6dea8d55`, `7105ac5b` (`main`'s at `40fe4016` plus `engines/offload.py`) |
| premise | 181 passed, none skipped |
| reading | VALID |
| P1 (`moe_group=1`), P1x (`moe_group=4`) | HELD, HELD |
| P1g: step-0 max relative difference `on_a`, `on_b` against the bar 0.0617 (3 x `off_b`'s 0.0206); cosines | 0.0211, 0.0211; 0.99993, 0.99993 |
| P1s | HELD |
| medians, s (`off_a`, `on_a`, `on_b`, `off_b`) | 2.4473, 2.4559, 2.4704, 2.4524 |
| self-pairs (off, on), band [0.98, 1.02] | 1.0012, 1.0019 |
| S per draw (a, b), bar 1.05, band [1.10, 1.40] | 0.9946, 0.9959 |
| **P2** | **NO_GAIN** |
| hidden fraction h (a, b) against [0.5, 1.0]; D | -0.0231, -0.0176; 0.5755 s (tau 0.0122 s) |
| prefetch stall, slack (medians, ms); ready share (host time) | 0.0, 608.3; 0.894 |
| P3: peak on - off per draw; bar | 274,143,232 B, 274,143,232 B; 356,515,840 B |
| P3 REPORTING: against one staging; reserved difference; `on` peak against P140's stock 8.41 GB | -65,595,392 B; 0 B; -172,968,576 B |
| P4: held-out after the probe (all four `P1_*` arms) | `0x1.0d3adf2000000p+1` (2.10336) |
| flagged synchronising calls, on - off (predicted 0) | -1 (217 against 218) |

`D` is 47 times the median, over the timed `off` presentations, of their mean `sync` copy time. At the pinned
host-to-device ceiling this box measured, 17.25 GB/s, 47 x 339,738,624 B would take 0.926 s.

## What held

- **P1 and P4.** In the probe's four `P1_*` arms every step's per-micro-batch loss hex, every gradient fingerprint, the
  final adapter fingerprint (`8145a24d...` in all four) and the held-out loss's bits are equal, `on` against `off_1`, and
  `off_1` repeats `off_2`. Each arm met its binding: the stagings by policy and the BPF counters the registration names.
- **P1x.** The same at `moe_group=4` in the four `P4_*` arms (adapter fingerprint `ee8edd6e...` in all four). The first
  `moe_group=4` step met XMB's split guard and is left out of the binding, as registered.
- **P1g.** At step 0 `on_a` and `on_b` differ from `off_a` by at most 0.0211 relative, against `off_b`'s 0.0206 and the
  bar of 0.0617, with cosines of 0.99993.
- **P1s.** At every step of the speed run, both `on` presentations' losses are `off_a`'s bits.
- **P3.** Above. The reserved memory did not move.

## Speed: P2 NO_GAIN

The registration reads P2 only on a VALID reading, after the self-pairs. Both self-pairs are inside [0.98, 1.02], so P2
reads. Per draw, S = median over the timed steps of `off / on`: 0.9946 (a) and 0.9959 (b). Neither reaches 1.05, and
neither is at or below 0.98 (SLOWER), so P2 is NO_GAIN.

The flag moved 47 of the 96 stagings per step off the compute stream (`by_policy`: `sync` 49, `prefetch` 47), and the
device recorded no wait on them. The step did not get shorter.

### Where the copy time went (REPORTING; no verdict reads it)

Recomputed from `speed.json`'s 32 timed steps, 64 presentations of each arm (medians over presentations):

| arm | median wall | stagings per step | copy time, `sync` | copy time, `prefetch` | per-copy mean (`sync`, `prefetch`) | device stall, slack |
|---|---|---|---|---|---|---|
| `off` | 2.4478 s | 95, all `sync` | 1,163.3 ms | none | 12.25 ms | 0.0 ms, 0.0 ms |
| `on` | 2.4629 s | 48 `sync`, 47 `prefetch` | 587.7 ms | 576.6 ms | 12.24 ms, 12.27 ms | 0.0 ms, 608.3 ms |

- **The prefetch hid its copies.** A prefetched copy took as long as a synchronous one (about 12.25 ms). The compute
  stream never waited on one, and it reached each prefetched layer with a median of 608.3 ms of slack per step.
- **The wall did not move.** About 577 ms of copy left the compute stream, and the step did not shorten. So on this host
  the compute stream already had at least that much idle time in the backward: the step reads as host-bound here.
- **The registration's design allowed for this.** It names the outcome: "Where the backward is host-bound it is less,
  down to nothing." Its main risk to P2 was "a host-bound backward, where the copies already hide behind host work".
- **This host against the ones the design borrowed.** This box's CPU (an AMD EPYC 7763, `forensics.txt`) ran the
  launcher's host probe loop at 23.21 Mops. The design's two desktop hosts, whose steps put the copies on the critical
  path, ran it at 26.75 (`rpr-5090-1`) and 35.68 (`rpr-5090-3`). The two hosts it judged may already hide copy ran it at
  23.58 (`rpr-5090-2`) and 18.38 (`rpx-5090-1`). Those figures come from the launcher's host probe in each box's
  receipts in the receipt store.
- **This is a reading of this one host.** No other host was measured with the flag, so this reading says nothing about
  the desktop hosts where the design expected the gain.

## The boxes

| box | outcome | USD |
|---|---|---|
| `bpf-5090-1` (2026-12-17) | refused at its premise before the model loaded; the cause was fixed by Amendment 1 | 0.117 |
| `bpf-5090-2` | its host never left `loading`; NOT_RUN, nothing staged (Amendment 2) | 0.006 |
| `bpf-5090-3` | the launcher's pre-flight measured the host's Hugging Face download under its floor; NOT_RUN (Amendment 3) | 0.058 |
| [`bpf-5090-4`](receipts/bpf-5090-4/README.md) | VALID, the reading | 1.138 (worst case 3.80) |

Under the registration's rule each of the first three ids is consumed and is not an attempt; none counts toward the stop
rule. The lane spent USD 1.32 in all. Their receipts are in the receipt store; `bpf-5090-4`'s are committed here.

`bpf-5090-4` ran on one RTX 5090 (32,607 MiB, driver 595.91.07, PCIe gen 4 x16, pinned H2D ceiling 17.25 GB/s), on a
host with 256 logical CPUs visible, a CPU quota of 61.44 and about 1,008 GiB of memory, launched at 14:26:29Z on
2026-12-18 and finished at 14:51:25Z.

## Re-deriving the verdict

`python bench/bpf/bpf_reduce.py --dir bench/bpf/receipts/bpf-5090-4 --out verdict.json`

- It writes the committed `verdict.json` byte for byte (sha256
  `a0a422a81c8e7f4638f18a82d02972289196c8819460b200615d587093e9fdc5`), and its stdout is the box's `BPF_VERDICT` line in
  `summary.txt`. Checked under Python 3.11 on Linux and Python 3.15 on macOS.
- The reducer's sums add integer counters only, so no Python version's float summation can move a byte.
- **The test.** `tests/test_bpf_results.py` runs the re-derivation.

## What it licenses

In the registration's words (`BPF-PREREG.md`, the verdict table and "Consequence, registered now"):

- **P1 HELD:**
  - Licensed: "the flag leaves this step's losses, adapter gradients and adapters unchanged byte for byte under the
    deterministic mode, at `moe_group=1`, on this card and stack".
  - Not licensed: "identity without the deterministic mode, other models or cards".
- **P1x HELD:** "the same at `moe_group=4`".
- **P1g HELD:**
  - Licensed: "no gross difference in the speed run's step-0 gradients, outside the deterministic mode".
  - Not licensed: "identity outside the deterministic mode".
- **P2 NO_GAIN:**
  - Licensed: "the note that the gain on this host was below 1.05".
  - Not licensed: "that it helps nowhere".
  - The consequence: "a RESULTS note; no spare is used for that reason (it is a result). The change may still merge
    opt-in, with the note."
- **P3 HELD:** "the extra memory, stated as measured, under / over one staging plus 16 MiB".
- **P4 HELD:** "the held-out loss is / is not the same bits after the probe's steps".

**No claim row and no STATUS clause.** The registration grants a claim row and a STATUS clause only for P2 LICENSED with
P1, P1g, P1s and P3 HELD. For P2 NO_GAIN it grants this note. So the identity and memory results above are stated here,
as their licences allow, and reach neither the claims register nor STATUS. `E4B_BACKWARD_PREFETCH` stays opt-in, default
off, and no default moves.

## What it does not show

- **That the prefetch helps nowhere, or that it slows the step.** P2 says only that S is below the bar on this host. The
  `on` medians sat 8.6 and 18.0 ms above the `off` ones, and S did not reach SLOWER's 0.98.
- **Where the host spends the time.** The copy and slack figures read the step as host-bound on this host. The box
  measured no host-side time directly, so this is an inference from the device's records, not a measurement of the host.
- **Identity outside the deterministic mode,** beyond P1g's gross check and P1s's losses.
- **Other regimes.** One box, one card class (RTX 5090), one host, one model (Qwen3-30B-A3B), P140's recipe,
  `layer_major_step` at `moe_group=1` for speed, expert offload. Nothing about other cards, hosts, models, recipes, the
  stock accumulation loop, a routed prefetch or longer training.

## Where each number comes from

- **The verdict:** `receipts/bpf-5090-4/verdict.json`, written on the box by `bench/bpf/bpf_reduce.py`.
- **Medians, S, h, D, stall, slack, ready share, peaks:** `speed.json` (each step's presentations, with walls, losses,
  peaks and BPF counters), reduced into `verdict.json` (`speed`, `P3`).
- **P1, P1x and P4:** `probe.json`. **P1g and P1s:** `speed.json`. **The census:** `census.json`.
- **The host:** CPUs, the PCIe link and the pinned ceiling: `logs/box.log`; driver, CPU and memory:
  `forensics.txt`.
- **Push times:** GitHub's record of `registration/bpf`. **The owner lines:** #2273.
- **Cost, launch-to-finish times and teardown:** the launcher's receipts, which are only in the receipt store.
