# RDH read: 0.59.0 against 0.58.1 on P140's layer-major step: SAME at defaults; `moe_group=4` 1.39x, with route-plan reuse 1.56x, reuse alone 1.23x (every arm FASTER and IN_BAND)

Registered in [`RDH-PREREG.md`](RDH-PREREG.md); the work item is #2278. The registration was pushed alone on the
protected branch `registration/rdh` before the kit and before any box, and its one amendment,
[`RDH-PREREG-AMENDMENT-1.md`](RDH-PREREG-AMENDMENT-1.md), was pushed alone before the box it affects. The lane changes no
package code and moves no default: it measures the two published wheels, each proven by its bytes.

**The question.** On P140's configuration (Qwen3-30B-A3B, experts offloaded to pinned host memory,
`enable_fast_train(dgrad=True)`, `layer_major_step`, P140's recipe and data), one RTX 5090: how long does a training step
take on experts4bit-qlora 0.58.1 (arm A), and on 0.59.0 at its defaults (B), with `moe_group=4` (C), with
`moe_group=4` and `E4B_ROUTE_PLAN_REUSE=1` (D), and with route-plan reuse alone (E)?

## The reading (`rdh-5090-2`)

**VALID.** No VOID term held; all ten self-pairs are inside [0.97, 1.03]. `S_X,h = M_A,h / M_X,h` (above 1: X's step is
faster than 0.58.1's), read once per half:

| arm | 0.59.0 with | S, half 1 | S, half 2 | Direction (±3 %) | Band | registered band |
|---|---|---|---|---|---|---|
| **B** (Q1) | the defaults | 0.9932 | 0.9970 | **SAME** | **IN_BAND** | [0.97, 1.03] |
| **C** (Q2) | `moe_group=4` | 1.3945 | 1.3945 | **FASTER** | **IN_BAND** | [1.281, 1.469] |
| **D** (Q3) | `moe_group=4`, `E4B_ROUTE_PLAN_REUSE=1` | 1.5578 | 1.5535 | **FASTER** | **IN_BAND** | [1.374, 1.836] |
| **E** (Q4) | `E4B_ROUTE_PLAN_REUSE=1` | 1.2341 | 1.2376 | **FASTER** | **IN_BAND** | [1.048, 1.297] |

Each arm's median timed wall per half (`M_X,h`, seconds; a wall is one presentation's forward and backward, without the
optimizer step):

| arm | half 1 | half 2 | half 2 / half 1 |
|---|---|---|---|
| A (0.58.1) | 2.9395 | 2.9297 | 0.9967 |
| B | 2.9597 | 2.9386 | 0.9929 |
| C | 2.1080 | 2.1009 | 0.9966 |
| D | 1.8869 | 1.8858 | 0.9994 |
| E | 2.3820 | 2.3673 | 0.9939 |

The ten self-pairs (each the ratio of an arm's two segments' median timed walls within a half): A 0.9895 (segments 4/1)
and 0.9991 (7/6); B 0.9840 (3/2) and 1.0028 (8/5); C 0.9873 and 0.9997; D 0.9903 and 0.9972; E 0.9893 and 1.0011.

### Reported (no reading rests on these)

- **B against A from first positions only** (each follows the optimizer step in both releases): 0.9974 in half 1,
  1.0013 in half 2, 1.0036 over both. The same answer as Q1.
- **Within 0.59.0, paired inside a step** (N segments, both halves together), beside RPX's (`bench/rpx/RESULTS-rpx.md`):
  B/C 1.3977 (RPX 1.4252), B/D 1.5633 (1.7708), B/E 1.2403 (1.2399), C/D 1.1125 (1.2383). Route-plan reuse alone gains
  what it gained on RPX's host; on top of `moe_group=4` it gains less here (1.11 against 1.24).
- **Peak allocated memory**, each arm's largest timed peak, without the stash of adapter gradients the box keeps for the
  optimizer step: A 7,984,018,432 B, B 7,785,894,400 B, C 8,511,401,472 B, D 8,511,857,152 B, E 7,796,929,024 B.
  B is 188.9 MiB below A. With the stash, A's peak is 9,242,309,632 B and B's 7,785,894,400 B (1,388.9 MiB lower), but
  that comparison is not like for like: in an A segment the stash is taken after the first presentation, so three of
  each step's four A presentations run with it live, while B is the presentation that takes it and never runs with it.
  Beside RPX's timed peaks (its walls carry no stash): C against RPX's `4off` 8,551,946,752 B, D against `4on`
  8,552,402,432 B, E against `1on` 7,962,888,192 B. No prediction was registered for memory: the token gather of #2205,
  0.59.0's memory change, is not on this path, and `engines.hybrid_train` was imported in no segment.
- **Held-out loss** after each segment's 14 steps from the same snapshot (P140's 16 held-out rows): A segments (0.58.1's
  trajectory) 1.11859, 1.10355, 1.12355, 1.09818; N segments (B's trajectory) 1.10157, 1.10608, 1.10114, 1.09489. One
  trajectory per segment, so these are four readings of each release's 14-step loss, not a test of a difference.
- **Step 0:** A's four per-micro-batch losses equal B's bit for bit; C's differ from B's (XMB's grouped dispatch, as
  registered). The adapter snapshot's hash is the same in all eight segments.
- **XMB's split guard at C**, in each N segment: `max_rel_diff` 0.00942, under XMB's warning line of 1e-2.
- **Per segment:** load 61.8 to 70.5 s; the pinned host-to-device ceiling 18.2 to 24.3 GB/s; `enable_fast_train` fused
  no attention module in any segment of either release (48 refused each time), so the count the VOID rule compares was
  equal everywhere.

## Against the predictions

| prediction (written before any data) | reading |
|---|---|
| reading VALID with self-pairs inside: 65 % | VALID, all ten inside |
| Q1 SAME: 85 % | **SAME**, IN_BAND |
| Q2 FASTER 97 %, IN_BAND 70 % | **FASTER**, IN_BAND |
| Q3 FASTER 97 %, IN_BAND 70 % | **FASTER**, IN_BAND |
| Q4 FASTER 80 %, IN_BAND 65 % | **FASTER**, IN_BAND |

## The box

One RTX 5090 on an AMD EPYC 7742 host, vast machine 34351 (the host of XN3's and XNF's boxes). experts4bit-qlora
0.58.1 and 0.59.0 from their PyPI wheels, each proven by its bytes before and after the run; grouped-nf4-gemm 0.51.0,
torch 2.8.0+cu128, transformers 5.18.0 and bitsandbytes 0.50.2 in both venvs. Launch commit
`958f803b3f866842fe308888cfeebd39a71a2371` (`registration/rdh`). USD 1.582, against a worst case of USD 3.82. Records:
[`receipts/rdh-5090-2/`](receipts/rdh-5090-2/README.md).

The first id, `rdh-5090-1`, was refused on the controller before anything was staged: `v0.59.0` is a lightweight tag,
and the driver asked only for an annotated tag's peeled line. It cost USD 0.014, measured nothing, and under the
registration's flicker rule is consumed and is not an attempt. Amendment 1 records it, fixes the lookup (with a test
against both tag forms), and lists the launch-time package diff the registration asks for: between the registration's
base and the v0.59.0 tag only `experts4bit_qlora/__init__.py` and the new `_version.py` changed, neither on the step's
path. The lane's spend is USD 1.596.

## Re-deriving the verdict

`python bench/rdh/rdh_reduce.py --dir bench/rdh/receipts/rdh-5090-2 --out verdict.json --new-version 0.59.0
--new-wheel-sha256 5f5ecf8fd9d7f172188a21881ae871ecbc90a5d4415ff2ba820482e2359b6dba` writes the committed `verdict.json`
byte for byte on Linux under Python 3.11 (sha256 `73e710c2f316856d05b8c411c2bf47db9202c444e70fd947ecaf6742a13de218`).
`tests/test_rdh_results.py` runs it, checks every number quoted here against it, and checks the receipt sums.

## What it licenses

As the registration's licence table words each verdict, on this configuration, card and host:

- **Q1 SAME:** upgrading from 0.58.1 to 0.59.0 with every default kept changes the layer-major step's time by no more
  than the ±3 % drift bound; `S_B` 0.9932 and 0.9970 as measured.
- **Q2 to Q4 FASTER:** upgrading to 0.59.0 and turning the lever(s) on makes this step faster than 0.58.1's by `S_X` as
  measured, on this host: 1.39x with `moe_group=4`, 1.56x with `moe_group=4` and route-plan reuse, 1.23x with route-plan
  reuse alone.
- **IN_BAND:** each lever's reading agrees with its earlier readings (XMB, RPR and RPX).

A row in `docs/REPRODUCE.md`'s release-day table quotes these, as the registration's Consequence section grants. No
claim row, no default change.

## What it does not show

- **A smaller difference than ±3 % at defaults**; other recipes, the stock loop or `TRAIN_ARENA`; other hosts (the
  levers' gains move with the host: RPR read route-plan reuse's gain from 1.08 to 1.26 on three hosts).
- **The levers' cost in loss.** RDH times the levers; it does not test their numerics. `moe_group=4`'s held-out cost is
  lane XN3's to state ([`bench/xn3/RESULTS-xn3.md`](../xn3/RESULTS-xn3.md): at 12 draws an arm, `g = 2` raises the
  held-out loss by 0.0142, SHIFT_UNSIZED, and `g = 4` by 0.0109, UNRESOLVED). Route-plan reuse keeps every loss and
  gradient byte-identical under the deterministic mode (lanes RPR and RPF). RDH's held-out losses above are REPORTING,
  one trajectory per segment.
- **A cause among the changes** between the releases.

## Where each number comes from

- The S values, directions, bands, `M_X,h`, self-pairs, the first-position S_B, the within-release ratios, the peaks,
  the held-out losses, step 0's comparisons and the per-segment facts: `receipts/rdh-5090-2/verdict.json` (`Q`,
  `speed`, `reporting`), re-derived from `seg1.json` to `seg8.json`.
- The releases, wheels, digests and tags: `summary.txt`, `logs/tags.log`, `release_proof_*.jsonl`,
  `provenance_*.json`.
- The box, times and cost: `forensics.txt`, `outer.log`, and the launcher's receipt (in the receipt store); the machine
  id and the first id's cost from the launcher's receipts.
- RPX's figures: `bench/rpx/RESULTS-rpx.md`. XN3's: `bench/xn3/RESULTS-xn3.md`.
