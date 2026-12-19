# BXS read: on a slow-CPU host, backward prefetch with the index cache does not slow P140's layer-major step at either `moe_group` and every identity check holds: the gate reads DEFAULT_ON (Q1 NO_GAIN, Q2 FALSIFIED, P2 HELD)

Lane BXS ([`BXS-PREREG.md`](BXS-PREREG.md) with [Amendment 1](BXS-PREREG-AMENDMENT-1.md), #2307) ran lane BIX's box script
and reducer unchanged on one RTX 5090 whose host's single-thread CPU loop read **17.44** (best of three on the box, inside
the registered band 12.00-22.00; 17.31 after the run). It is the gate for making `E4B_BACKWARD_PREFETCH=1` with
`E4B_BACKWARD_INDEX_CACHE=1` the default. One box, `bxs-5090-1`, read **VALID**; receipts in
[`receipts/bxs-5090-1/`](receipts/bxs-5090-1/README.md).

| reading | value |
|---|---|
| **G (the gate)** | **DEFAULT_ON**: min(S1) = 1.0075, min(S4) = 1.0661, every check HELD, no out-of-memory kill |
| Q1 (`moe_group=1`, off over the pair) | **NO_GAIN**: S 1.0075 / 1.0085 against the bar 1.05; self-pairs 1.0004 (off1) and 1.0009 (bpfx1) |
| Q2 (busy-time drop) | **FALSIFIED**: 2.0766 s to 1.7889 s, a drop of 0.2878 s against the bar 0.2929 s (half of 0.5859 s of prefetch copies) |
| P2 (no backward index upload with the cache) | **HELD** |
| P1, P1x, P4, P1g, P1s, P3 | **HELD** |
| `moe_group=4` (the gate's S4) | 1.0661 / 1.0672; self-pairs 0.9997 (off4) and 0.9984 (bpfx4) |
| host class | mixed (busy over timed wall 0.748 for `off1`) |

The pair does not pay on this host at `moe_group=1` (under 1 %), and pays about 6.6 % at `moe_group=4`. It slows neither,
which is what the default needs.

## The speed run

Timed median walls (s) per draw, 32 timed steps, each presenting the eight arms twice in the registered order; S is the
flag-off arm's wall over the arm's (above 1 is faster); stall / slack are the prefetch's median wait and head start (ms).

| arm | wall, draw a | wall, draw b | S (off / arm) | stall / slack | self-pair |
|---|---|---|---|---|---|
| `off1` | 2.7774 | 2.7782 | — | — | 1.0004 |
| `bpf1` | 2.7840 | 2.7888 | 0.9973 / 0.9971 | 0.0 / 832.8 | 1.0005 |
| `bpfx1` | 2.7493 | 2.7510 | 1.0075 / 1.0085 | 0.0 / 778.2 | 1.0009 |
| `idx1` | 2.7458 | 2.7450 | 1.0111 / 1.0109 | — | 1.0001 |
| `off4` | 1.9007 | 1.9024 | — | — | 0.9997 |
| `bpf4` | 1.8926 | 1.8972 | 1.0042 / 1.0039 | 0.0 / 323.3 | 1.0000 |
| `bpfx4` | 1.7680 | 1.7702 | 1.0661 / 1.0672 | 9.4 / 170.2 | 0.9984 |
| `idx4` | 1.9177 | 1.9209 | 0.9913 / 0.9911 | — | 1.0000 |

The cache alone at `moe_group=4` reads 0.9913 / 0.9911. The gate reads the pair, which is what a default turns on; the
cache alone is not a configuration the default would create.

**Against BIX (REPORTING, `R = S_BXS / S_BIX` per draw):**

| pair | BIX S | BXS S | R |
|---|---|---|---|
| off / bpfx, `moe_group=1` | 1.1636 / 1.1740 | 1.0075 / 1.0085 | 0.8659 / 0.8590 |
| off / bpfx, `moe_group=4` | 1.1161 / 1.1145 | 1.0661 / 1.0672 | 0.9552 / 0.9576 |
| off / bpf, `moe_group=1` | 1.0042 / 1.0067 | 0.9973 / 0.9971 | 0.9931 / 0.9904 |
| off / idx, `moe_group=1` | 0.9943 / 0.9981 | 1.0111 / 1.0109 | 1.0169 / 1.0128 |

This host's flag-off step at `moe_group=1` (2.78 s) was shorter than BIX's GPU-bound host's (3.20 s), though its
single-thread CPU loop was slower (17.44 against 29.96); its link and card differ too (forensics below). The two hosts
are two readings, not a controlled comparison of CPU speed.

## The device's busy time (Q2)

Three profiled presentations per arm, after the speed run (median busy B, its share of the timed wall, the kernels'
compute time, the prefetch copies' time P, and the drop in B against the flag-off arm):

| arm | B (s) | B / timed wall | compute (s) | P (s) | drop (s) |
|---|---|---|---|---|---|
| `off1` | 2.0766 | 0.748 | 0.8961 | — | — |
| `bpf1` | 1.8157 | 0.652 | 0.8968 | 0.5937 | 0.2610 |
| `bpfx1` | 1.7889 | 0.651 | 0.8969 | 0.5859 | 0.2878 |
| `idx1` | 2.0667 | 0.753 | 0.8954 | — | 0.0099 |
| `off4` | 1.8716 | 0.985 | 0.7070 | — | — |
| `bpf4` | 1.8619 | 0.982 | 0.7069 | 0.5750 | 0.0098 |
| `bpfx4` | 1.4391 | 0.813 | 0.7110 | 0.5769 | 0.4325 |
| `idx4` | 1.8723 | 0.976 | 0.7074 | — | -0.0007 |

At `moe_group=1` the prefetch alone already overlapped about as much (0.2610 s) as the pair (0.2878 s), and neither
reached half of P, so Q2 reads FALSIFIED. On this host the `moe_group=1` step is not bound by the device (B is 0.75 of
the wall), so the overlap does not show in the wall. At `moe_group=4` (REPORTING) the pair's drop is 0.4325 s and it
shows in the wall (S 1.066).

## The uploads (P2)

With the cache, the backward staged no pinned index upload in any timed presentation (census medians: `bpfx1` and
`idx1` 0 staged, 1,215.5 memo hits; `bpfx4` and `idx4` 0 staged, 335 hits). Without it, 635.5 a step at `moe_group=1`
and 186 at `moe_group=4` (`off` and `bpf`).

## Identity and memory

- P1, P1x, P4: the same bytes in every arm; the probe's held-out loss is `0x1.0d3adf2000000p+1` in all six probe arms,
  BIX's value.
- P1g (`moe_group=1` bar 0.0654, `moe_group=4` bar 0.0567), P1s HELD; the largest relative gradient difference 0.0239,
  the smallest cosine 0.99992.
- P3 HELD: at most 778,752 B more peak memory at `moe_group=1` and 480,768 B at `moe_group=4`.
- **Memory forensics (Amendment 1, A1.1):** the cgroup's `oom_kill` count did not move (0 before and after, cgroup v1
  `memory.oom_control`). The major-fault count moved by 5, read from `/proc/vmstat`, which counts the whole host, not
  this box (REPORTING). The box's peak resident memory was 86.6 GB with 6.2-6.3 GB anonymous at the reading points; the
  host had 1,007 GiB of `MemTotal`, so this run does not test the 60 GiB floor's lower end.

## What it licenses

As the registration's licence table words them:

- G DEFAULT_ON: with BIX's reading, "on both host classes measured (single-thread loop 12.00-22.00, and BIX's 29.96), the
  pair does not slow P140's layer-major step and every identity check holds", so the pair may become the default. It does
  not license "a speed-up beyond what each host read; other cards, models or links".
- Q1 NO_GAIN: "as stated, on this host".
- Q2, P2, P1, P1x, P1g, P1s, P3, P4: "as BIX's licence rows, on this host".

## Consequence, as registered

G DEFAULT_ON: "one RESULTS pull request for this lane, then a separate package pull request that makes the pair the
default for layer-major offload". This is the RESULTS pull request. The package pull request turns both flags on unless
set to `0`, with tests that the default path is the measured path, and then release 0.60.0 follows in a gap with no box
in flight. Q1 is not LICENSED, so no claim row lands.

## Notes from the review, stated

- **The binding time limit** is `bix_box.py`'s two-hour alarm on the box script, about 3.5x BIX's box time, not the
  launcher's 3.0 h cap. This box started its script at 14:24:40Z and the launcher finished at 14:55:45Z, so the script
  ran under 31 minutes, well inside it.
- **The gate's self-test line** prints "35/35" while it runs 34 checks (its count of extra cases is one too high). The
  self-test passed; only the label is off.
- **A REFUSED_MEMORY verdict** would be labelled "VOID" in the gate's `reading` field; G would still read UNTESTED, as
  registered. It did not arise.

## The box

One rented RTX 5090 (32,607 MiB, driver 580.82.09, PCIe gen 4 x16) on an AMD EPYC 7742 host (256 logical CPUs visible,
1,007 GiB `MemTotal`), from `registration/bxs` at `07e61ce1cde937c73d41364df5d4cd530b3fd510` (the registration,
Amendment 1 and the kit, with `main` at `fb7240b12` merged in). Install from 14:10:00Z, fetch from 14:17:04Z, the run from
14:24:40Z; the premise passed 222 of 222. Cost USD 1.583 against the worst case USD 4.45; the lane spent USD 1.583 of its
USD 10 ceiling.

## Re-deriving the verdict and the gate

`python bench/bix/bix_reduce.py --dir bench/bxs/receipts/bxs-5090-1 --out <elsewhere>/verdict.json` and
`python bench/bxs/bxs_gate.py --verdict <that file> --forensics bench/bxs/receipts/bxs-5090-1/mem_forensics.json --out
<elsewhere>/gate.json` write the committed files byte for byte; `tests/test_bxs_results.py` runs both.
