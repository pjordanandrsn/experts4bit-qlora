# MRP read: staging the hybrid tier's DRAM experts through one pinned slot brings Qwen3-30B-A3B's first token about 2.0x sooner at 2,048 tokens, and issuing the copy early 1.22x sooner again (Q1, Q2, Q1d and Q2d LICENSED; P1 and P3 HELD)

Registered in [`MRP-PREREG.md`](MRP-PREREG.md), with [Amendment 1](MRP-PREREG-AMENDMENT-1.md); the work item is #2314 and
the pull request #2315. The registration was pushed alone on the protected branch `registration/mrp` (`26075f5e`,
branched from `main` at `88e2d6267`) before the change was merged there (`316bc6d8`, `feat/mixed-residency-staging` at
`52281870`), and Amendment 1 alone (`4ddd1802`) before the kit (`af48aa9e`). `main` did not move before either box ran, so
both boxes ran the lane head `af48aa9e` (the registration, the change, Amendment 1 and the kit) as it stood. Receipts:
[`receipts/mrp-5090-2/`](receipts/mrp-5090-2/README.md) (the reading) and
[`receipts/mrp-5090-1/`](receipts/mrp-5090-1/README.md) (the first box, whose speed questions were UNTESTED).

**The question.** The hybrid tier keeps some of a layer's experts on the GPU and some in host memory; a prefill chunk
computes the DRAM experts on the GPU, and at `main` it copies them out of pageable memory after the resident experts have
run, once per layer per chunk. The change under test, `enable_dram_staging(model, mode)` (#2314), stages them through one
bounded pinned slot reused for every layer and chunk: `serial` copies on the compute stream after the resident work;
`early` issues the same copy on a side stream before the resident experts are dispatched. MRP timed the first token of
single requests on Qwen3-30B-A3B with every layer's 128 experts placed 96 in VRAM and 32 in DRAM by a seeded draw, on one
RTX 5090, in three arms (`stock`, `serial`, `early`), two blocks (D0: the dispatch diet off; D1: on) and five cases (`A`
and `B` at 2,048 tokens, `C` at 512, `D` at 4,096, `E` at 2,048 then 257), 12 rounds each: 360 timed requests.

**The reading is `mrp-5090-2`'s: VALID.**
- **Q1 LICENSED.** In D0, `serial` over `early`: R = **1.2197** (case `A`) and **1.2176** (case `B`), against the bar 1.05;
  the self-pairs `serial` **1.0112** / **0.9966** and `early` **1.0041** / **0.9903** (`A` / `B`), inside [0.98, 1.02].
- **Q2 LICENSED.** In D0, `stock` over `serial`: R = **1.9955** (`A`) and **2.0042** (`B`), against the bar 1.10; the
  self-pairs `stock` **1.0195** / **1.0002** and `serial` as above, inside [0.95, 1.05].
- **Q1d and Q2d LICENSED.** The same in D1: `serial` over `early` **1.2268** / **1.2286** (self-pairs `serial` 1.0124 /
  0.9882, `early` 1.0154 / 0.9841); `stock` over `serial` **2.0323** / **2.0005** (self-pairs `stock` 0.9884 / 1.0003).
- **P1 HELD.** Every `stock` timed request reproduced its case's and block's `stock` validation; every staged
  validation's routing, four logits and four tokens equalled its block's `stock`, and every staged timed request's first
  token and last-logits sha256 its case's and block's `stock` validation: **240** staged timed requests and **20** staged
  validations, none different.
- **P3 HELD.** No staged arm's largest allocated peak exceeded `stock`'s by more than **86,040,576 B**, against the stage's
  `device_bytes` 84,934,656 B plus 16,777,216 B.
- **The reducer reproduces both verdicts.** `bench/mrp/mrp_reduce.py` writes each box's committed `verdict.json` from its
  receipts, byte for byte ([below](#re-deriving-the-verdict)).

## The timed rounds

Per case and block, each arm's 12 timed walls (`timed.json`; ms): the median, the range and the self-pair (the median of
rounds 6 to 11 over that of rounds 0 to 5):

| case / block | `stock` | `serial` | `early` |
|---|---|---|---|
| `A` / D0 | 1182.2 (1153.0 to 1223.0), 1.0195 | 594.0 (588.9 to 611.6), 1.0112 | 486.1 (483.0 to 501.1), 1.0041 |
| `A` / D1 | 1189.2 (1152.8 to 1227.0), 0.9884 | 582.3 (576.5 to 603.3), 1.0124 | 473.1 (466.1 to 503.9), 1.0154 |
| `B` / D0 | 1192.3 (1172.4 to 1288.4), 1.0002 | 595.8 (586.9 to 619.5), 0.9966 | 488.8 (480.8 to 497.3), 0.9903 |
| `B` / D1 | 1175.2 (1155.2 to 1201.8), 1.0003 | 587.3 (576.5 to 600.9), 0.9882 | 479.9 (467.6 to 489.1), 0.9841 |
| `C` / D0 | 1009.3 (999.6 to 1053.4), 1.0122 | 445.0 (427.9 to 454.5), 1.0009 | 356.2 (343.3 to 371.2), 0.9878 |
| `C` / D1 | 1001.0 (975.2 to 1130.0), 0.9993 | 428.9 (420.9 to 439.5), 1.0184 | 356.6 (343.6 to 392.9), 1.0121 |
| `D` / D0 | 1453.4 (1435.0 to 1497.2), 1.0121 | 847.6 (843.0 to 858.7), 1.0048 | 726.2 (720.5 to 748.4), 1.0035 |
| `D` / D1 | 1445.6 (1418.3 to 1506.5), 1.0053 | 835.0 (830.4 to 853.0), 0.9975 | 711.9 (707.3 to 721.2), 0.9989 |
| `E` / D0 | 1793.4 (1771.4 to 1867.4), 0.9959 | 958.4 (940.4 to 1023.8), 0.9568 | 788.4 (770.6 to 835.0), 0.9820 |
| `E` / D1 | 1766.9 (1743.1 to 1843.3), 0.9957 | 929.0 (910.1 to 975.4), 0.9936 | 771.9 (749.8 to 817.5), 0.9949 |

The paired ratios R (the median over the 12 rounds of the two requests' ratio), with the medians' ratio beside each:

| case / block | `stock` / `serial` | `serial` / `early` | `stock` / `early` |
|---|---|---|---|
| `A` / D0 | **1.9955** (1.9903) | **1.2197** (1.2220) | 2.4331 (2.4321) |
| `A` / D1 | **2.0323** (2.0422) | **1.2268** (1.2308) | 2.4907 (2.5136) |
| `B` / D0 | **2.0042** (2.0011) | **1.2176** (1.2190) | 2.4451 (2.4394) |
| `B` / D1 | **2.0005** (2.0010) | **1.2286** (1.2239) | 2.4567 (2.4490) |
| `C` / D0 | 2.2694 (2.2681) | 1.2381 (1.2492) | 2.8419 (2.8332) |
| `C` / D1 | 2.3445 (2.3341) | 1.2014 (1.2026) | 2.8068 (2.8068) |
| `D` / D0 | 1.7119 (1.7147) | 1.1700 (1.1672) | 2.0018 (2.0013) |
| `D` / D1 | 1.7258 (1.7312) | 1.1743 (1.1730) | 2.0261 (2.0306) |
| `E` / D0 | 1.8719 (1.8713) | 1.2180 (1.2156) | 2.2850 (2.2747) |
| `E` / D1 | 1.9004 (1.9019) | 1.2117 (1.2035) | 2.2889 (2.2890) |

- **Both steps help in every case and block.** `serial` takes the first token 1.71x (`D`, 4,096 tokens) to 2.34x (`C`,
  512 tokens) sooner than the stock route; `early` takes it 1.17x to 1.24x sooner than `serial`. Cases `C`, `D` and `E`
  are REPORTING (read, not scored).
- **D1 reads like D0**, as the author expected: the diet moves a pair's R by at most 0.0751 (`C`'s `stock` / `serial`).
- **The block order** (REPORTING): each arm's median in rounds where its block ran second over rounds where it ran first
  lies between 0.9830 and 1.0214 in every case and block (`verdict.json`, `reporting.block_order`).
- `E`'s `serial` self-pair in D0, 0.9568, is outside Q1's band; `E` is not scored.

## Identity and memory

- **P1 HELD** (above). The dispatch diet is the same bits as well (P1d, REPORTING): in every case D1's `stock` validation
  has D0's routing, logits and tokens.
- **P3 HELD.** Per case and block, the largest allocated peak over the timed requests, `serial` and `early` alike (the two
  were equal in every cell), over `stock`'s: 86,040,576 B in `A`, `B` and `E` in D0 (86,011,904 B in D1), 85,849,088 B in
  `D` / D0 (85,791,232 B in D1), 45,417,984 B in `C` / D0 (45,383,680 B in D1). The bound, `stock`'s plus `device_bytes`
  (84,934,656 B) plus 16,777,216 B, held with at least 15,671,296 B to spare.
- **The slots** (REPORTING): one stage in each staged arm, 84,934,656 B pinned on the host and 84,934,656 B on the device.
- **Host memory** (REPORTING): after the load the process's peak resident set was 5,301,342,208 B; at the end
  8,146,853,888 B, with `RssAnon` 7,125,553,152 B and `RssFile` 517,390,336 B.

## The staging (REPORTING)

Over the 120 timed requests of each staged arm (`verdict.json`, `reporting.staging`): 6,912 calls staged and gathered (every
layer of every chunk: 48 a chunk, 96 in `E`), 27,648 copies (four a call), 444,632,924,160 B over 167,520 experts; in
`early` all 6,912 calls issued early, in `serial` none. `stock` staged nothing. Of the routed assignments, 26.4 % to
26.6 % went to DRAM experts, and every layer routed to both tiers in every chunk.

## The profiled pass (REPORTING)

Case `A`, D0, one request per arm under `torch.profiler` (`profile.json`; the trace was parsed on the box and deleted):

| arm | wall (ms) | the 192 expert copies (3,240,787,968 B) | overlap with the compute stream's kernels | host time of a staged gather (ms, median of 48) |
|---|---|---|---|---|
| `stock` | 1203.1 | pageable to device, compute stream, 266.0 ms | none | |
| `serial` | 632.2 | pinned to device, compute stream, 120.7 ms | none | 2.65 |
| `early` | 540.0 | pinned to device, side stream, 121.7 ms | 66.4 ms | 2.74 |

- The compute stream's kernels took 286.0 to 286.3 ms in each arm. The pinned copies moved 26.6 to 26.8 GB/s, the
  pageable ones 12.2 GB/s.
- **The small uploads' waits** (every host-to-device copy under 1 MiB on the compute stream, 144 a request): median 1.55,
  0.97 and 1.21 us, at most 3.36, 1.78 and 17.18 us (`stock`, `serial`, `early`). The risk the registration named from
  BIX (a small upload behind a large side-stream copy waiting for all of it) did not appear at this size.
- The profiled pass describes; it decides nothing and licenses no cause of any Q (Amendment 1).

## The host (REPORTING)

An AMD Ryzen Threadripper 3960X (24 cores, 48 logical CPUs visible, a CPU quota of 23.04, torch's intra-op threads 24),
whose single-thread CPU loop read **23.24** (best of three, Python 3.11); 251.6 GiB of `MemTotal` under a cgroup limit of
183,360,290,816 B. One RTX 5090 (32,607 MiB, compute capability 12.0, driver 615.71.09) on a PCIe link of **gen 4 x16**
(current and maximum). experts4bit-qlora 0.60.0 at `af48aa9e`, grouped-nf4-gemm 0.52.0 at `5216f9fb`, torch
2.8.0+cu128 (CUDA 12.8), transformers 5.18.0, bitsandbytes 0.50.2, huggingface_hub 1.33.0, fastapi 0.168.4
(`host.json`, `forensics.txt`, `versions.json`).

## The first box, `mrp-5090-1`, and why the spare

`mrp-5090-1` ran the same head and package tree on another host and read **VALID with Q1, Q2, Q1d and Q2d UNTESTED
(self-pairs)**, P1 HELD (240 and 20) and P3 HELD (at most 86,348,800 B over `stock`). Its walls spread widely within an
arm (`A` / D0: `stock` 2177.5 to 2918.1 ms, `serial` 1468.3 to 2633.4, `early` 1647.9 to 2874.7), and in each question at
least one self-pair fell outside its band. Its numbers, shown and not scored:

| case / block | `stock` / `serial` | `serial` / `early` | self-pairs `stock`, `serial`, `early` |
|---|---|---|---|
| `A` / D0 | 1.2473 | 1.0416 | 1.0143, 1.1819, 1.0445 |
| `B` / D0 | 1.2763 | 1.0555 | 0.8963, 0.9943, 1.0353 |
| `A` / D1 | 1.2578 | 0.9346 | 1.1581, 0.9349, 1.1577 |
| `B` / D1 | 1.2554 | 1.0187 | 0.9841, 1.0893, 1.0378 |

Its host: an Intel Core Ultra 9 285K (24 logical CPUs, CPU loop 45.65), the card on a PCIe gen 5 x16 link, driver
595.91.07. In its profiled pass a staged gather's host time had a median of 41.57 ms (`serial`) and 38.22 ms (`early`),
against 2.65 and 2.74 ms on `mrp-5090-2` (REPORTING; no cause is read from it).

The registration's licence table gives a Q UNTESTED (self-pairs) "nothing about that question's speed; a spare id may be
used", and its consequences list "VOID, REFUSED_MEMORY, HARNESS_ERROR, or a Q UNTESTED (self-pairs) for Q1 or Q2" with
"a spare id". The spare `mrp-5090-2` ran from the same head (so no pre-run note was due) and is the reading. The lane's cap
of two started boxes is reached.

## What it licenses

As the registration's licence table words them:

- Q1 LICENSED: "`early` shortens the time to the first token over `serial` by g as measured, on Qwen3-30B-A3B at 2,048
  tokens with this placement, on this host (its CPU and link stated)". g is 1.2197 (`A`) and 1.2176 (`B`); this host's
  CPU is an AMD Ryzen Threadripper 3960X (single-thread loop 23.24) and its link to the RTX 5090 is PCIe gen 4 x16. It
  does not license "other placements, models, hosts; a default; a server switch".
- Q2 LICENSED: "`serial` staging shortens the time to the first token over the stock route by s as measured", "with the
  same scope": s is 1.9955 (`A`) and 2.0042 (`B`), on Qwen3-30B-A3B at 2,048 tokens with this placement, on this host (an
  AMD Ryzen Threadripper 3960X; PCIe gen 4 x16). It does not license what Q1's row does not.
- Q1d and Q2d LICENSED: "as Q1 and Q2, with the dispatch diet on": g 1.2268 / 1.2286 and s 2.0323 / 2.0005, with the
  same scope, on the same host (an AMD Ryzen Threadripper 3960X; PCIe gen 4 x16).
- P1 HELD: "both staging modes give the stock route's bits on this model, placement and card, over these 240 staged
  requests and 20 staged validations"; not "other placements or cards".
- P3 HELD: "the slots' device cost against the stock route, as measured": at most 86,040,576 B of allocated peak.
- The profiled pass: "a description of the copies' overlap and the uploads' waits on this host, for reading Q1 beside
  it"; not "a cause of any Q".

## Consequence, as registered

"Q1 and Q2 LICENSED with P1 and P3 HELD:" all hold. The registration's consequence:

- **A RESULTS file:** "a RESULTS file in #2315; the module's docstring may cite it." This is the file. The docstring is
  package text: it follows in its own pull request after #2315 merges, so #2315 merges exactly the package tree the boxes
  installed.
- **"No claim row and no default change"** "from one host and one placement: a claim row needs a second host's reading,
  by amendment." No claim row is added, and staging stays off unless called.
- "The pull request then merges with both modes opt-in."
- "A server switch for staging is a separate issue, which must first add the slots to the paged server's footprint
  estimate."

## The boxes

- **`mrp-5090-2`**, launched from `af48aa9e` on 2026-12-21 at 16:37:15Z; the owner line naming the lane, its box class
  and its ceiling is on #2314 at 2026-12-20T17:22:14Z. The install from 16:39:15Z, the fetch from 16:40:43Z, the bake from
  16:53:25Z (6,144 rows, 16.3 GB, in 75 s), the box from 16:54:44Z to 17:01:49Z; the launcher finished at 17:02:57Z.
- **`mrp-5090-1`**, launched from `af48aa9e` at 16:12:02Z; the box from 16:18:48Z to 16:35:24Z; the launcher finished at
  16:36:19Z.
- On both, the tripwire read the versions above and the premise passed 58 of 58, none skipped.
- **The package tree** both boxes installed is `38b158a972dcd2d2c6982ec18da8c70c769a6b50` (`registration.json`): the
  change's on `main` at `88e2d6267`. This pull request's results commit changes nothing under `experts4bit_qlora/`.
- USD 0.454 (`mrp-5090-2`) and USD 0.857 (`mrp-5090-1`), USD 1.311 for the lane, against the registration's worst case of
  3.40 a box and 8.60 for the lane.

## Re-deriving the verdict

`python bench/mrp/mrp_reduce.py --dir bench/mrp/receipts/mrp-5090-2 --out verdict.json` reads the setup, validation,
timed, profile, host, versions and premise records and writes the committed `verdict.json` byte for byte (sha256
`8d9b543feb3f016a…`, the full digest in the receipt's `SHA256SUMS`); its stdout is `summary.txt`'s `MRP_VERDICT` line.
The same holds for `mrp-5090-1` (sha256 `9eaa8f284ad15c46…`). `tests/test_mrp_results.py` checks both, and the numbers
above.
