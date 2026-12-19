# RDF read: 0.59.0 against 0.58.1 on P140's layer-major step, on a fast host: SAME at defaults; `moe_group=4` 1.31x, with route-plan reuse 1.33x, reuse alone 1.05x; every lever's gain smaller than on RDH's host (Q5 SMALLER)

Registered in [`RDF-PREREG.md`](RDF-PREREG.md); the work item is #2302. The registration was pushed alone on the
protected branch `registration/rdf` before the kit and before any box, and its two amendments,
[`RDF-PREREG-AMENDMENT-1.md`](RDF-PREREG-AMENDMENT-1.md) (the host RAM floor and each segment's resident memory) and
[`RDF-PREREG-AMENDMENT-2.md`](RDF-PREREG-AMENDMENT-2.md) (the memory split near its peak, no token staged, the CPU
floor's own failures), were each pushed alone before any box. The lane changes no package code and moves no default: it
is lane RDH ([`../rdh/RESULTS-rdh.md`](../rdh/RESULTS-rdh.md)) run again, with RDH's box and reducer, on a host whose
CPU loop reads at least 30.00.

**The question.** RDH read 0.58.1 against 0.59.0 on a host whose CPU loop read 18.41. Its levers mostly remove host-side
work. On a fast, GPU-bound host, do the same four comparisons read, and do the levers' gains shrink?

## The reading (`rdf-5090-r1`)

**VALID.** No VOID term held: the CPU loop read 40.49 before the install (best of 34.37, 36.57 and 40.49, Python 3.11),
over the 30.00 floor, and all ten self-pairs are inside [0.97, 1.03]. `S_X,h = M_A,h / M_X,h` (above 1: X's step is
faster than 0.58.1's), read once per half:

| arm | 0.59.0 with | S, half 1 | S, half 2 | Direction (±3 %) | Band | registered band |
|---|---|---|---|---|---|---|
| **B** (Q1) | the defaults | 1.0023 | 0.9973 | **SAME** | **IN_BAND** | [0.97, 1.03] |
| **C** (Q2) | `moe_group=4` | 1.3130 | 1.3004 | **FASTER** | **IN_BAND** | [1.281, 1.361] |
| **D** (Q3) | `moe_group=4`, `E4B_ROUTE_PLAN_REUSE=1` | 1.3324 | 1.3176 | **FASTER** | **BELOW** | [1.374, 1.460] |
| **E** (Q4) | `E4B_ROUTE_PLAN_REUSE=1` | 1.0584 | 1.0496 | **FASTER** | **IN_BAND** | [1.048, 1.114] |

**Q5, against RDH's host** (`R_X,h = S_X,h(RDF) / S_X,h(RDH)`; SAME iff both inside [0.94175, 1.06186]):

| arm | R, half 1 | R, half 2 | Q5 |
|---|---|---|---|
| B | 1.0093 | 1.0003 | **SAME** |
| C (`moe_group=4`) | 0.9416 | 0.9325 | **SMALLER** |
| D (`moe_group=4` with route-plan reuse) | 0.8553 | 0.8481 | **SMALLER** |
| E (route-plan reuse) | 0.8576 | 0.8481 | **SMALLER** |

Each arm's median timed wall per half (`M_X,h`, seconds; a wall is one presentation's forward and backward, without the
optimizer step), beside RDH's:

| arm | half 1 | half 2 | half 2 / half 1 | RDH half 1 | RDH half 2 |
|---|---|---|---|---|---|
| A (0.58.1) | 1.5578 | 1.5431 | 0.9906 | 2.9395 | 2.9297 |
| B | 1.5541 | 1.5473 | 0.9956 | 2.9597 | 2.9386 |
| C | 1.1864 | 1.1866 | 1.0002 | 2.1080 | 2.1009 |
| D | 1.1692 | 1.1712 | 1.0017 | 1.8869 | 1.8858 |
| E | 1.4719 | 1.4702 | 0.9988 | 2.3820 | 2.3673 |

The ten self-pairs (each the ratio of an arm's two segments' median timed walls within a half): A 0.9855 (segments 4/1)
and 0.9958 (7/6); B 1.0030 (3/2) and 0.9933 (8/5); C 1.0042 and 0.9945; D 1.0020 and 0.9914; E 0.9993 and 0.9964.

### Reported (no reading rests on these)

- **B against A from first positions only** (each follows the optimizer step in both releases): 1.0347 in half 1,
  1.0242 in half 2, 1.0304 over both.
- **Within 0.59.0, paired inside a step** (N segments, both halves together), beside RPX's: B/C 1.3183 (RPX 1.4252),
  B/D 1.3355 (1.7708), B/E 1.0592 (1.2399), C/D 1.0149 (1.2383). On this host route-plan reuse on top of `moe_group=4`
  gains 1.5 %.
- **Peak allocated memory**, each arm's largest timed peak, without the stash of adapter gradients: A 7,984,018,432 B,
  B 7,785,894,400 B, C 8,512,538,112 B, D 8,512,993,792 B, E 7,796,929,024 B. B is 188.9 MiB below A, as on RDH's host.
- **Held-out loss** after each segment's 14 steps from the same snapshot: A segments 1.10803, 1.10010, 1.09692,
  1.10765; N segments 1.10745, 1.10759, 1.10202, 1.11468. One trajectory per segment.
- **Step 0:** A's four per-micro-batch losses equal B's bit for bit; C's differ from B's (XMB's grouped dispatch, as
  registered). The adapter snapshot's hash is the same in all eight segments. XMB's split guard at C, in each N segment:
  `max_rel_diff` 0.00942.
- **Per segment:** load 25.1 to 30.7 s; the pinned host-to-device ceiling 30.6 to 41.1 GB/s on a PCIe gen 5 x16 link;
  `enable_fast_train` fused no attention module (48 refused each time); `engines.hybrid_train` imported in no segment.
- **The CPU loop after the segments:** 41.57 (best of 35.43, 38.16 and 41.57).
- **Host resident memory** (Amendments 1 and 2): every segment's high-water mark (`VmHWM`) read 86.9 to 87.8 GB at its
  end. The out-of-process sampler, which reads the segment's memory every 5 s and keeps its largest sample, saw 77.6 to
  83.3 GB resident at that sample, split into **2.3 to 3.5 GB anonymous**, **54.8 to 58.4 GB file-backed** and
  **20.0 to 21.4 GB shared**. Being 5 s apart, the samples can sit below the true peak (each segment's largest sample is
  4.5 to 9.8 GB under its `VmHWM`). The file-backed part is the memory-mapped checkpoint, which the kernel can reclaim
  under pressure; whether the step runs on a host with less memory than that peak was not tested.

| segment | release | sampled peak resident | anonymous | file-backed | shared | `VmHWM` at its end |
|---|---|---|---|---|---|---|
| 1 | A | 77.58 GB | 2.78 | 54.78 | 20.03 | 87.35 |
| 2 | N | 81.08 | 2.60 | 57.20 | 21.28 | 87.00 |
| 3 | N | 79.00 | 2.53 | 55.99 | 20.48 | 87.17 |
| 4 | A | 83.25 | 3.46 | 58.41 | 21.39 | 87.72 |
| 5 | N | 80.70 | 2.97 | 56.80 | 20.93 | 87.38 |
| 6 | A | 81.32 | 3.19 | 57.20 | 20.93 | 87.75 |
| 7 | A | 80.38 | 2.25 | 57.20 | 20.93 | 86.86 |
| 8 | N | 78.02 | 3.21 | 54.78 | 20.03 | 87.56 |

## Against the predictions

| prediction (written before any data) | reading |
|---|---|
| reading VALID with self-pairs inside: 65 % | VALID, all ten inside |
| Q1 SAME: 85 % | **SAME**, IN_BAND |
| Q2 FASTER 97 %, IN_BAND 45 % | **FASTER**, IN_BAND |
| Q3 FASTER 97 %, IN_BAND 40 % | **FASTER**, **BELOW** |
| Q4 FASTER 75 %, IN_BAND 45 % | **FASTER**, IN_BAND |
| Q5 E SMALLER (STRICT): 75 % | **SMALLER** |
| Q5 D SMALLER: 60 % | **SMALLER** |
| Q5 C SAME 50 %, SMALLER 40 % | **SMALLER** (half 1 by 0.0001 under the bar's end) |
| Q5 B SAME: 85 % | **SAME** |

Q3's band was derived from earlier fast-host readings of each lever alone, multiplied; together on this host the two
levers gave less than that product (C/D 1.0149 within 0.59.0, against RPX's 1.2383).

## The box

One RTX 5090 (32,607 MiB, driver 595.99.02, PCIe gen 5 x16) on an Intel Xeon 676X host with 64 logical CPUs and 754 GiB
of memory. experts4bit-qlora 0.58.1 and 0.59.0 from their PyPI wheels, each proven by its bytes before and after the
run; grouped-nf4-gemm 0.51.0, torch 2.8.0+cu128, transformers 5.18.0 and bitsandbytes 0.50.2 in both venvs. Launch
commit `1c11507d8a46aa46818e8d9ffbc224efcc0be79c` (`registration/rdf`, with `main` at `7e688387` merged in). USD 1.454,
against a worst case of USD 3.945. Records: [`receipts/rdf-5090-r1/`](receipts/rdf-5090-r1/README.md).

The ids before it: one launch was refused at the provider before any instance existed (USD 0, no id used), and
`rdf-5090-1` was refused by the CPU floor (17.48, exit 33) before any install: USD 0.009, nothing measured, not a strike
(the registration's licence table); the next box took the retry id `rdf-5090-r1`. The lane's spend is USD 1.463.

## Re-deriving the verdict

`python bench/rdf/rdf_reduce.py --dir bench/rdf/receipts/rdf-5090-r1 --out verdict.json --new-version 0.59.0
--new-wheel-sha256 5f5ecf8fd9d7f172188a21881ae871ecbc90a5d4415ff2ba820482e2359b6dba` writes the committed `verdict.json`
byte for byte on Linux under Python 3.11 (sha256 `c5e49f56dd934c418e3b569456455ec8e94dfe41185f6113f5cf32da2f90ffb1`).
`tests/test_rdf_results.py` runs it, checks every number quoted here against it, and checks the receipt sums.

## What it licenses

As the registration's licence table words each verdict, on this configuration, card and host:

- **Q1 SAME:** upgrading from 0.58.1 to 0.59.0 with every default kept changes the layer-major step's time by no more
  than the ±3 % drift bound; `S_B` 1.0023 and 0.9973 as measured.
- **Q2 to Q4 FASTER:** upgrading to 0.59.0 and turning the lever(s) on makes this step faster than 0.58.1's by `S_X` as
  measured, on this host: 1.31x with `moe_group=4`, 1.33x with `moe_group=4` and route-plan reuse, 1.05x with
  route-plan reuse alone.
- **IN_BAND (Q1, Q2, Q4):** each reading agrees with the lever's earlier reading on a fast host. **BELOW (Q3):** D's
  reading stated against its band, with this host's CPU loop of 40.49.
- **Q5 SMALLER (C, D, E):** each lever's gain over 0.58.1 on this host is smaller than on RDH's host by `R_X` as
  measured, beyond both boxes' drift. **Q5 SAME (B):** the two hosts' readings at the defaults agree within both
  boxes' drift.

A row in `docs/REPRODUCE.md`'s release-day table quotes these, with a sentence under the table stating Q5, as the
registration's Consequence section grants. No claim row, no default change.

## What it does not show

- **That the CPU caused the difference.** The two hosts differ in more than their CPU loop (CPU model, PCIe generation,
  memory, driver); the whole step ran 1.6x to 1.9x faster here in every arm.
- **A gain on any other host**, other recipes, the stock loop or `TRAIN_ARENA`; a smaller difference than ±3 % at the
  defaults.
- **The levers' cost in loss**, which is lane XN3's for `moe_group` ([`../xn3/RESULTS-xn3.md`](../xn3/RESULTS-xn3.md));
  the held-out losses above are REPORTING, one trajectory per segment.
- **The host memory a step needs.** The resident-memory figures are REPORTING from one host with ample memory.

## Where each number comes from

- The S values, directions, bands, Q5's ratios, `M_X,h` and RDH's beside them, the self-pairs, the CPU loop readings,
  the first-position S_B, the within-release ratios, the peaks, the held-out losses, step 0's comparisons, the
  per-segment facts and the resident-memory records: `receipts/rdf-5090-r1/verdict.json` (`Q`, `Q5`, `speed`,
  `reporting`, `cpu_loop`, `cpu_loop_post`, `rss`, `rss_peak`), re-derived from `seg1.json` to `seg8.json`,
  `seg<k>_rss.json`, `seg<k>_rss_peak.json`, `cpu_loop.json` and `cpu_loop_post.json`.
- The releases, wheels, digests and tags: `summary.txt`, `logs/tags.log`, `release_proof_*.jsonl`,
  `provenance_*.json`.
- The box, times and cost: `forensics.txt`, `outer.log`, and the launcher's receipt (in the receipt store); the earlier
  ids' costs from the launcher's receipts.
- RDH's figures: `bench/rdh/receipts/rdh-5090-2/verdict.json`. RPX's: `bench/rpx/RESULTS-rpx.md`.
