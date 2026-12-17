# `xn3-5090-2`: lane XN3's reading (READ; `g = 2` SHIFT_UNSIZED, `g = 4` UNRESOLVED)

One rented RTX 5090 (32,607 MiB, driver 580.82.09, a PCIe gen 4 x16 link), on an AMD EPYC 7742 host with 256 logical
CPUs visible under a 61.44-CPU quota and 1,056,602,600 kB of memory (`forensics.txt`, `outer.log`). Vast machine 34351,
the same host as the void box `xn3-5090-1`. This is the registered spare of lane XN3
([`XN3-PREREG.md`](../../XN3-PREREG.md), [Amendment 1](../../XN3-PREREG-AMENDMENT-1.md), #2253), launched on 2026-12-17,
and the box the lane reads. The reading is in [`../../RESULTS-xn3.md`](../../RESULTS-xn3.md).

- **Code:** experts4bit-qlora 0.58.1 at `c0e92feee78eb290364b4f034c39881c1336694f` and grouped-nf4-gemm 0.51.0 at
  `30adb1bfa76f95f9ce4a4c29734b8f36de907eca`, with torch 2.8.0+cu128, transformers 5.18.0 and bitsandbytes 0.50.2 (the
  tripwire's line in `summary.txt`, and each record's `versions`).
- **Registered first.** `c0e92fee` is the head of the protected branch `registration/xn3`. Times are from GitHub's record
  of the branch, all on 2026-12-17 (UTC):

  | commit | what | pushed |
  |---|---|---|
  | `84ed3f66` | the registration, alone (the branch was created with it) | 14:55:38 |
  | `0f068a8e`, `a1e2d486` | `main` merged in (#2256, XMB's kit); the kit | 15:39:00 |
  | `079a315e` | Amendment 1, alone | 17:19:31 |
  | `c0e92fee` | `main` merged in (#2261); this box ran this commit | 17:19:41 |

  The owner line naming this box is on #2253 at 17:19:48Z. The launcher started at 17:20:12Z.
- **Package:** the launch commit's package tree is `5a782e95eb54ed30fdaaf6e0cc631fbc27aefe31`, the tree Amendment 1
  pins, and `main`'s since #2261 (`9c84dd99`) and at the head this pull request is based on. The lane changes no package
  code. `E4B_DOWN_SKIP`, #2261's flag, was unset, as every lever the kit does not name is.
- **Registration record:** `registration.json` is the launcher's record of what the box read and installed. It names
  `bench/xn3/XN3-PREREG.md` as `pushed` on `registration/xn3`, at the launch commit, with that commit's package tree.
- **Model:** `Qwen/Qwen3-30B-A3B` at revision `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`, its experts in NF4 and offloaded
  to pinned host memory, loaded in 64.3 s with 48 of 48 MoE layers fast-patched, offloaded and routed through e4b's
  reentrant checkpoint (`summary.txt`'s `XN3_LOAD`).
- **Process:** the premise (the layer-major and offload test files at the launch commit) passed 72 of 72 with none
  skipped. Then one process: the load, XMB's warm-up (the untrained held-out loss, the stock forward and backward,
  `layer_major_step` at `g` = 1, 2 and 4 with the split guard, the memory baseline), 12 rounds of the three `g` (odd
  rounds 1, 2, 4; even rounds 4, 2, 1), and the two REPORTING draws `D1a` and `D1b` with the deterministic token gather.
  Times, from `outer.log`: the install from 17:21:51Z, the fetch from 17:23:59Z, the box process from 17:31:58Z. It
  exited 0 and the reducer wrote `verdict.json`.
- **Reading:** READ. `g = 2` against `g = 1`: **SHIFT_UNSIZED**, gap +0.0142, standard error 0.0067, 95% interval
  0.0004 to 0.0280. `g = 4` against `g = 1`: **UNRESOLVED**, gap +0.0109, standard error 0.0074, 95% interval -0.0044 to
  0.0262. `g = 4` against `g = 2`: NOT_DISTINGUISHED. The answer to #2253 is REAL_UNSIZED.
- **Cost:** USD 2.139 actual, against the registration's worst case of USD 3.80, for 4,855 s from launch to the
  launcher's finish (17:20:12Z to 18:41:07Z). The instance was destroyed at 18:41:04Z. The launcher's receipt, its
  teardown proof and its ledger row are only in the receipt store.

## What is here

The files that decide the reading, byte-identical to the box's:

- `warmup.json`: the load's counts, the warm-up's three calls with each guard's reading, the untrained held-out loss, the
  memory baseline and the adapter snapshot's hash.
- `arm_<tag>.json`, 38 records: the 36 main arms `G<g>-<round>` and the two REPORTING draws `D1a` and `D1b`. Each holds
  every step's records (the four losses as floats and hex, wall time, stagings, peak memory, the grouped-dispatch and
  kernel counters, the deterministic-gather count), step 0's adapter-gradient comparison against `G1-01`'s, and the
  held-out loss as a float and as hex.
- `verdict.json`: the reducer's output, written on the box.
- `summary.txt` and `outer.log`: the runner's lines, the second with its timestamps and the host facts.
- `forensics.txt`: the GPU, its memory and driver, the PCIe link, the CPU model, memory and disk.
- `constraints.txt`: the install's torch pin.
- `logs/`: the tripwire, the premise, the install (`pip.log`), the clone (empty) and the box process's log.
- `registration.json`: the launcher's record, not a box file.

## Checking the verdict

`python bench/xn3/xn3_reduce.py --dir <this directory> --out verdict.json` reads the warm-up and arm records and writes
the verdict. It writes the committed `verdict.json` byte for byte (sha256
`b1e67f713bcc9bec20644ca936ed2cef6ebbfa72d05e2376f0c30d85ba129d68`), and its stdout is `summary.txt`'s `XN3_VERDICT`
line. That was checked under Python 3.11 (the box's and CI's), 3.12 and 3.13 on Linux and under Python 3.15 on macOS.

- **Python's `sum()` does not move it.** The means use `statistics.fmean` and the standard deviations
  `statistics.stdev`, which are correctly rounded on every Python; the one plain `sum()` adds rank differences, which
  are exact.
- **The platform's maths library could.** The t and chi-square quantiles go through `math.lgamma`, `math.exp`,
  `math.log` and `math.log1p`, so the interval ends (`ci90`, `ci95` and the pooled standard deviation's `ci95`) could
  differ in their last digits on another platform. None did on the platforms above.
- `tests/test_xn3_results.py` runs the re-derivation: byte for byte on Linux, and elsewhere every other value equal and
  those interval ends within 1e-12.

## What is not here

`SHA256SUMS` lists all 71 files: the 70 of the box's directory as it was fetched, and `registration.json`. The 21 that
are not committed are in `STORE-ONLY.sha256`, each at the same sha256:

- **`versions.txt`**, the box's `pip freeze`. Its numpy line carries a conda build path under a home directory, which the
  public tree does not take on a new line. The versions that matter are in every record's `versions` and in the
  tripwire's line.
- **`logs/fetch.log`**, which carries carriage returns from the download's progress output.
- **The run's four marker files**, and the shared driver's `ds_manifest.json`, which lists datasets this lane does not
  read.
- **`data.json`**, the staged data slice, at the registered sha256.
- **Three Python bytecode files** under `__pycache__/`.
- **Ten staged copies of committed code:** seven with the bytes of their files on `main` (P140's and XMB's box scripts,
  the shared driver's files), and this lane's `xn3_box.py`, `xn3_reduce.py` and `xn3_run.sh`, with the bytes of
  `bench/xn3/` in this tree.

The checkpoint (57 GB) was fetched into the box's cache, outside the fetched directory.

- **No identifiers:** no committed receipt file names an instance, an offer, a host name, an endpoint or the GPU's
  UUID. The records name the box's model cache path under `/root/.cache`. The machine id above is named because both of
  XN3's boxes ran on that host.
