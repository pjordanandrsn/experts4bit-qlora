# `xnf-5090-1`: lane XNF's reading (READ; `g = 2` and `g = 4` VANISHES, attribution NOT_SHOWN)

One rented RTX 5090 (32,607 MiB, driver 580.82.09, a PCIe gen 4 x16 link), on an AMD EPYC 7742 host with 256 logical
CPUs and 1,056,602,600 kB of memory (`forensics.txt`, `outer.log`). Vast machine 34351, the host of both of lane XN3's
boxes. This is the only box of lane XNF ([`XNF-PREREG.md`](../../XNF-PREREG.md), #2269), launched on 2026-12-17, and the
box the lane reads. The reading is in [`../../RESULTS-xnf.md`](../../RESULTS-xnf.md).

- **Code:** experts4bit-qlora 0.58.1 at `9f125fb5088b2e4eaa2fcd22a39bf6570b0ffc88` and grouped-nf4-gemm 0.51.0 at
  `30adb1bfa76f95f9ce4a4c29734b8f36de907eca`, with torch 2.8.0+cu128, transformers 5.18.0 and bitsandbytes 0.50.2 (the
  tripwire's line in `summary.txt`, and each record's `versions`).
- **Registered first.** `9f125fb5` is the head of the protected branch `registration/xnf`. Times are from GitHub's record
  of the branch, all on 2026-12-17 (UTC):

  | commit | what | pushed |
  |---|---|---|
  | `564dc34f` | the registration, alone (the branch was created with it) | 17:43:29 |
  | `9f125fb5` | the kit: the runner, the box script, the reducer, the power script, the manifest template and tests; this box ran this commit | 17:45:48 |

  The owner line naming this box is on #2269 at 17:46:42Z. The launcher started at 17:46:59Z.
- **Package:** the launch commit's package tree is `5a782e95eb54ed30fdaaf6e0cc631fbc27aefe31`, `main`'s since #2261 and
  at the head this pull request is based on. The lane changes no package code: the fp32 router is lane FRL's bench
  switch, `bench/frl/frl_router.py`, staged with the bytes it has on `main`. Every lever the kit does not name was unset.
- **Registration record:** `registration.json` is the launcher's record of what the box read and installed. It names
  `bench/xnf/XNF-PREREG.md` as `pushed` on `registration/xnf`, at the launch commit, with that commit's package tree.
- **Model:** `Qwen/Qwen3-30B-A3B` at revision `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`, its experts in NF4 and offloaded
  to pinned host memory, loaded in 62.2 s (fp32 router) and 63.8 s (bf16 control), each with 48 of 48 MoE layers
  fast-patched, offloaded and routed through e4b's reentrant checkpoint (`summary.txt`'s `XNF_LOAD`).
- **Process:** the premise (the layer-major and offload test files at the launch commit) passed 72 of 72 with none
  skipped. Then two processes, each one load by XFR's `load` with its router, XMB's warm-up and rounds of draws:
  - **the fp32 router**, 12 rounds of `g` = 1, 2, 4 (odd rounds 1, 2, 4; even rounds 4, 2, 1), 36 arms `F<g>-<round>`;
  - **the bf16 control**, 12 rounds of `g` = 1, 4 (odd rounds 1, 4; even rounds 4, 1), 24 arms `B<g>-<round>`. Its
    deadline (20:01:59Z, the launcher's less 900 s) did not stop it.

  Times, from `outer.log`: the install from 17:48:25Z, the fetch from 17:50:18Z, the fp32 process from 17:57:47Z, the
  bf16 process from 19:03:47Z. Both exited 0 and the reducer wrote `verdict.json`.
- **Reading:** READ. Under the fp32 router, `g = 2` against `g = 1` reads **NOISE** (gap -0.0014, standard error
  0.0046) and `g = 4` against `g = 1` **NOISE** (gap -0.0035, standard error 0.0045): both answers **VANISHES**. The bf16
  control is READ on 12 rounds and its `g = 4` against `g = 1` reads **NOISE** (gap +0.0074, standard error 0.0043), so
  its SHIFT does not hold. The interaction at `g = 4` reads **REDUCED** (I = 0.0108, standard error 0.0062, 44 degrees of
  freedom). The attribution at `g = 4` is **NOT_SHOWN**.
- **The switch took:** under fp32 every layer's gate was rebound and served 6,047 calls (each arm's 280, 144 or 76 at
  `g` = 1, 2, 4, and the warm-up's), its logits were fp32 only, at most 0.0017% of a layer's logits were exactly bf16
  values (bar 1%), the copy's weight equals the bf16 weight upcast bit for bit and is not trainable, and the routing
  weights handed on are bf16. Under bf16 no gate was rebound. TF32 was off at start and at the receipt in both processes.
- **Cost:** USD 2.817 actual, against the registration's worst case of USD 3.80, for 7,347 s from launch to the
  launcher's finish (17:46:59Z to 19:49:27Z). The instance was destroyed at 19:49:26Z. The launcher's receipt, its
  teardown proof, its host facts and its ledger row are only in the receipt store.

## What is here

The files that decide the reading, byte-identical to the box's:

- `warmup_fp32.json` and `warmup_bf16.json`: each process's load counts, the warm-up's three calls with each guard's
  reading, the untrained held-out loss, the memory baseline, the adapter snapshot's hash and the router calls after the
  warm-up.
- `router_fp32.json` and `router_bf16.json`: FRL's receipt as each process last wrote it: the switch, TF32 at start and
  at the receipt, the per-layer evidence, the staged copies' hashes, the rounds run and whether the deadline stopped it.
- `arm_<tag>.json`, 60 records: the fp32 process's 36 (`F<g>-<round>`) and the control's 24 (`B<g>-<round>`). Each holds
  every step's records (the four losses as floats and hex, wall time, stagings, peak memory, the grouped-dispatch and
  kernel counters, the deterministic-gather count), step 0's adapter-gradient comparison against that process's first
  `g = 1` arm, the held-out loss as a float and as hex, and the calls each layer's router served during the arm.
- `verdict.json`: the reducer's output, written on the box.
- `summary.txt` and `outer.log`: the runner's lines, the second with its timestamps and the box facts.
- `forensics.txt`: the GPU, its memory and driver, the PCIe link, the CPU model, memory and disk.
- `constraints.txt`: the install's torch pin.
- `logs/`: the tripwire, the premise, the install (`pip.log`), the clone (empty) and each process's log.
- `registration.json`: the launcher's record, not a box file.

## Checking the verdict

`python bench/xnf/xnf_reduce.py --dir <this directory> --out verdict.json` reads the warm-up, router and arm records and
writes the verdict. On Linux it writes the committed `verdict.json` byte for byte (sha256
`b70e89ab00b9f3d08e7bde566d6c3218c9e61de69fdeefad8bf0a1525d9e7c52`), and its stdout is `summary.txt`'s `XNF_VERDICT`
line. That was checked under Python 3.11 (the box's and CI's), 3.12 and 3.13 on Linux.

- **Python's `sum()` does not move it.** The means use `statistics.fmean` and the standard deviations
  `statistics.stdev`, which are correctly rounded on every Python. The plain `sum()`s add two or four floats (a
  standard error's terms, Welch's degrees of freedom) or centred ranks (the round trend); `tests/test_xnf_results.py`
  swaps in Python 3.11's left-to-right `sum()` and requires the same bytes as the compensated `sum()` of 3.12 and later.
- **The platform's maths library can.** The t and chi-square quantiles go through `math.lgamma`, `math.exp`, `math.log`
  and `math.log1p`. On macOS (Python 3.15) two floats differ in their last digits: the ends of the REPORTING Welch
  interval `reporting.fp32_g1_vs_bf16_g1.ci95`, whose fractional degrees of freedom (21.8) take the quantile through
  that path, by under 1e-14 relative. No reading moves: no verdict, answer or attribution reads that interval.
- `tests/test_xnf_results.py` runs the re-derivation: byte for byte on Linux, and elsewhere every other value equal and
  the interval ends within 1e-12.

## What is not here

`SHA256SUMS` lists all 101 files: the 100 of the box's directory as it was fetched, and `registration.json`. The 25 that
are not committed are in `STORE-ONLY.sha256`, each at the same sha256:

- **`versions.txt`**, the box's `pip freeze`. Its numpy line carries a conda build path under a home directory, which the
  public tree does not take on a new line. The versions that matter are in every record's `versions` and in the
  tripwire's line.
- **`logs/fetch.log`**, which carries carriage returns from the download's progress output.
- **The run's four marker files**, and the shared driver's `ds_manifest.json`, which lists datasets this lane does not
  read.
- **`data.json`**, the staged data slice, at the registered sha256.
- **Five Python bytecode files** under `__pycache__/`.
- **Twelve staged copies of committed code:** nine with the bytes of their files on `main` (FRL's switch, XFR's, XMB's
  and P140's box scripts, the shared driver's files), and this lane's `xnf_box.py`, `xnf_reduce.py` and `xnf_run.sh`,
  with the bytes of `bench/xnf/` in this tree.

The checkpoint (57 GB) was fetched into the box's cache, outside the fetched directory.

- **No identifiers:** no committed receipt file names an instance, an offer, a host name, an endpoint or the GPU's
  UUID. The records name the box's model cache path under `/root/.cache`. The machine id above is named because XN3's
  boxes ran on the same host, which bears on reading this box beside them.
