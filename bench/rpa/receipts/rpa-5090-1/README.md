# `rpa-5090-1`: lane RPA's reading (VALID; P2 and P3 FALSIFIED, P1, P4 and P5 HELD)

One rented RTX 5090 (32,607 MiB, driver 580.82.09, a PCIe gen 4 x16 link), on an AMD EPYC 7742 host with 256 logical
CPUs and 1,056,602,600 kB of memory (`forensics.txt`). Vast machine 34351, the host of lane XNF's box and of both of
lane XN3's. This is the only box of lane RPA ([`RPA-PREREG.md`](../../RPA-PREREG.md), #2271), launched on 2026-12-18,
and the box the lane reads. The reading is in [`../../RESULTS-rpa.md`](../../RESULTS-rpa.md).

- **Code:** experts4bit-qlora 0.59.0 at `0fd9fd7c5bd786f0d4752a107adeddf641619b60` and grouped-nf4-gemm 0.51.0 at
  `30adb1bfa76f95f9ce4a4c29734b8f36de907eca`, with torch 2.8.0+cu128, transformers 5.18.0 and bitsandbytes 0.50.2 (the
  tripwire's line in `summary.txt`, and each record's `versions`).
- **Registered first.** `0fd9fd7c` is the head of the protected branch `registration/rpa`. Times are from GitHub's
  record of the branch (UTC):

  | commit | what | pushed |
  |---|---|---|
  | `476d75ae` | the registration, alone (the branch was created with it) | 2026-12-17 19:18:00 |
  | `9e8a8eee` | Amendment 1, alone: the box's package tree is `main`'s at the launch commit | 2026-12-17 19:21:41 |
  | `b9ffbc7e` | the kit: the runner, the box script, the reducer, the CPU stand-in, the manifest template and tests | 2026-12-17 19:28:34 |
  | `0fd9fd7c` | `main` at `40fe4016` (the 0.59.0 release) merged in; this box ran this commit | 2026-12-18 13:59:34 |

  The owner line naming this box is on #2271 at 14:00:30Z. A first launch at 14:03:08Z was refused by the receipt
  store before any rental; the launcher started this box at 14:04:33Z.
- **Package:** the launch commit's package tree is `c21188d671c957f6619012384234d92f5826b0fb`, `main`'s since 0.59.0 and
  at the head this pull request is based on. The lane changes no package code: the variant arms are made in the box
  script, which binds `fast.dispatch_plan` to a wrapper. Every lever the kit does not name was unset.
- **Registration record:** `registration.json` is the launcher's record of what the box read and installed. It names
  `bench/rpa/RPA-PREREG.md` as `pushed` on `registration/rpa`, at the launch commit, with that commit's package tree.
- **Model:** `Qwen/Qwen3-30B-A3B` at revision `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`, its experts in NF4 and offloaded
  to pinned host memory, loaded in 59.9 s with 48 of 48 MoE layers fast-patched and offloaded (`summary.txt`'s
  `RPA_LOAD`).
- **Process:** the premise (`tests/test_route_plan_reuse.py`, `test_layer_major.py`, `test_offload_hold.py` and
  `test_offload.py` at the launch commit) passed 92 of 92 with none skipped. Then one process: the load, the warm-up
  (one `layer_major_step` per arm), the census, the speed run (34 steps of eight presentations, each of the four arms
  twice), the microbenchmark and the identity probe (eight short arms under the deterministic mode). Times, from
  `outer.log`: the install from 14:05:45Z, the fetch from 14:08:58Z, the process from 14:16:07Z. It exited 0 and the
  reducer wrote `verdict.json`.
- **Reading:** VALID. sigma_R 0.9675 and 0.9569 (**P3 FALSIFIED**), sigma_B -0.0102 and -0.0010 (**P2 FALSIFIED**),
  A 0.9573 and 0.9560 (**P4 HELD**); every probe arm byte-identical to `P_off_1` (**P1 HELD**); no
  `RoutePlanMismatchError` (**P5 HELD**). S = 1.2343 and 1.2348.
- **Cost:** USD 1.334 actual, against the registration's worst case of USD 3.80, for 1,916 s from launch to the
  launcher's finish (14:04:33Z to 14:36:29Z). The instance was destroyed at 14:36:28Z. The launcher's receipt, its
  teardown proof, its host facts and its ledger row are only in the receipt store.

## What is here

The files that decide the reading, byte-identical to the box's:

- `warmup.json`: the load counts, the snapshot's hash and fingerprint, and the warm-up's four calls with their losses,
  stagings and plan and shadow counters.
- `census.json`: one presentation per arm under CUDA's sync debug mode: the synchronising calls flagged and the counters.
- `speed.json`: the speed run's 34 steps of eight presentations, each with its arm, draw, position, wall, four losses as
  hex, stagings, peak memory, plan, shadow and dispatch counters and kernel counters, and step 0's gradient comparison
  against `off_a`.
- `micro.json`: the microbenchmark of the plan's pieces on the card (P7).
- `probe.json`: the identity probe's eight arms, each step's losses as hex, gradient fingerprint and counters, and each
  arm's final adapter fingerprint.
- `verdict.json`: the reducer's output, written on the box.
- `summary.txt` and `outer.log`: the runner's lines, the second with its timestamps and the box facts.
- `forensics.txt`: the GPU, its memory and driver, the PCIe link, the CPU model, memory and disk.
- `constraints.txt`: the install's torch pin.
- `logs/`: the tripwire, the premise, the install (`pip.log`), the clone (empty) and the box process's log.
- `registration.json`: the launcher's record, not a box file.

## Checking the verdict

`python bench/rpa/rpa_reduce.py --dir <this directory> --out verdict.json` reads the warm-up, census, speed,
microbenchmark and probe records and writes the verdict. It writes the committed `verdict.json` byte for byte (sha256
`2d2851d1b059c7c65af84f476868149e150090ab7d0d303b495095122dc83fd7`), and its stdout is `summary.txt`'s `RPA_VERDICT`
line. The reducer takes medians, ratios and counts and no quantile, so the platform's maths library cannot move it:
checked on Linux under Python 3.11 (the box's and CI's) and on macOS under Python 3.15 (`tests/test_rpa_results.py`).

## What is not here

`SHA256SUMS` lists all 35 files: the 34 of the box's directory as it was fetched, and `registration.json`. The 19 that
are not committed are in `STORE-ONLY.sha256`, each at the same sha256:

- **`versions.txt`**, the box's `pip freeze`. Its numpy line carries a build path under a home directory, which the public
  tree does not take on a new line. The versions that matter are in every record's `versions` and in the tripwire's line.
- **`logs/fetch.log`**, which carries carriage returns from the download's progress output.
- **The run's four marker files**, and the shared driver's `ds_manifest.json`, which lists datasets this lane does not
  read.
- **`data.json`**, the staged data slice, at the registered sha256.
- **Two Python bytecode files** under `__pycache__/`.
- **Nine staged copies of committed code:** this lane's `rpa_box.py`, `rpa_reduce.py` and `rpa_run.sh`, with the bytes of
  `bench/rpa/` in this tree, and six with the bytes of their files on `main` (P140's box script and the shared driver's
  files).

The checkpoint (57 GB) was fetched into the box's cache, outside the fetched directory.

- **No identifiers:** no committed receipt file names an instance, an offer, a host name, an endpoint or the GPU's
  UUID. The records name the box's model cache path under `/root/.cache`. The machine id above is named because XNF's
  and XN3's boxes ran on the same host, which bears on reading this box beside them.
