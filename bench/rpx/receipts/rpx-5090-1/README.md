# `rpx-5090-1`: lane RPX on Qwen3-30B-A3B, VALID; P1 HELD, P2 FALSIFIED, P3 MULTIPLICATIVE, P4 and P5 HELD

One rented RTX 5090 (32,607 MiB, driver 620.73.04, a PCIe gen 4 x16 link), on an AMD EPYC 7642 host with 192 logical
CPUs visible under a 23.04-CPU quota and 1,056,624,604 kB of memory (`forensics.txt`, `logs/box.log`). The pinned
host-to-device ceiling read 20.05 GB/s (`logs/box.log`). It is the reading of lane RPX
([`RPX-PREREG.md`](../../RPX-PREREG.md), [Amendment 1](../../RPX-PREREG-AMENDMENT-1.md), #2252), launched on
2026-12-17. The reading is in [`../../RESULTS-rpx.md`](../../RESULTS-rpx.md).

- **Code:** experts4bit-qlora 0.58.1 at `6f2d3a66cea007d73e1a62783fa9472fed88d2f9` and grouped-nf4-gemm 0.51.0 at
  `30adb1bfa76f95f9ce4a4c29734b8f36de907eca`, with torch 2.8.0+cu128, transformers 5.18.0 and bitsandbytes 0.50.2 (the
  tripwire's line in `summary.txt`, and each record's `versions`). `CUBLAS_WORKSPACE_CONFIG=:4096:8` was in the box
  process's starting environment, as registered (`summary.txt`'s `KNOBS` line, and each record's `versions`).
- **Registered first.** `6f2d3a66` is the head of the protected branch `registration/rpx`. Times are from GitHub's record
  of the branch, all on 2026-12-17 (UTC):

  | commit | what | pushed |
  |---|---|---|
  | `8529a660` | the registration, alone (the branch was created with it) | 14:19:18 |
  | `5c366555` | the kit | 14:29:22 |
  | `6aa8d4fc`, `6f2d3a66` | Amendment 1 (a commit holding only the amendment), then the kit's follow-up, in one push | 15:08:05 |

  The owner line naming this box is on #2252 at 15:19:17Z. The launcher started at 15:19:34Z.
- **Package:** the launch commit's package tree is `47e45d012629bdf001bd272866391ec408603b16`. That is `main`'s tree at
  `66ebfb29`, the registration's base, and at the head this pull request is based on.
- **Registration record:** `registration.json` is the launcher's record of what the box read and installed. It names
  `bench/rpx/RPX-PREREG.md` as `pushed` on `registration/rpx`, at the launch commit, with that commit's package tree.
- **Model:** `Qwen/Qwen3-30B-A3B` at revision `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`, its experts in NF4 and offloaded
  to pinned host memory, loaded in 76.4 s with 48 of 48 MoE layers fast-patched, offloaded and routed through e4b's
  reentrant checkpoint (`summary.txt`'s `RPX_LOAD`, `warmup.json`).
- **Fixture and recipe:** P140's: alpaca `train[:400]`, staged from the controller and checked against its sha256
  `68e3d31c...` before the fetch, seq 2048, micro-batch 2 x accumulation 4, r 16 / alpha 16, AdamW 8-bit, lr 2e-4, seed
  3407, 34 steps (2 warm, 32 timed) of eight presentations each.
- **Process:** the reducer's self-test (54 cases) and the box script's (8 cases) passed, and the premise (the route-plan,
  layer-major, offload and `moe_group` test files at the launch commit) passed 136 of 136 with none skipped. Then one
  process: the load, the warm-up (`1off`, `1on`, `4off` with XMB's split guard, `4on`), the census, the speed run (each
  step's four micro-batches presented eight times, each arm twice, in the registered Williams order, then one optimizer
  step) and the identity probe under e4b's deterministic mode. Times, from `outer.log`: the install from 15:23:13Z, the
  fetch from 15:27:56Z, the process from 15:34:43Z; it exited 0 and the reducer wrote `verdict.json`.
- **Reading:** VALID, with no reason recorded.
  - **P1 HELD**, with the `g = 1` control HELD: the four `g = 4` probe arms share every step's loss hex, every gradient
    fingerprint and the final adapters' fingerprint, and so do the four `g = 1` arms.
  - **P2 FALSIFIED:** rho 0.6833 (draw a) and 0.6894 (draw b), both at or above 0.60. The gate (S_R1 1.2473 and 1.2399,
    at least 1.05) and the product check (rho_prod 0.7016 and 0.7012, at least 0.65) passed.
  - **P3 MULTIPLICATIVE:** I 0.9832 and 0.9999, both strictly between 0.97 and 1.03.
  - **P4 HELD:** the `4on` timed peak is 0.4346 MiB above `4off`'s on each draw, against 16 MiB.
  - **P5 HELD:** no `RoutePlanMismatchError` anywhere.
  - **Self-pairs:** `1off` 0.9980, `1on` 1.0021, `4off` 1.0000, `4on` 0.9990, all inside [0.98, 1.02].
- **Cost:** USD 1.086 actual, against the registration's worst case of USD 3.80, for 2,070 s from launch to the
  launcher's finish (15:19:34Z to 15:54:04Z). The instance was destroyed at 15:54:04Z. The launcher's receipt, its
  teardown proof and its ledger row are only in the receipt store.

## What is here

The files that decide the reading, byte-identical to the box's:

- `warmup.json`: the load's counts, the adapter snapshot's hash, the four warm-up calls with their losses, stagings,
  guard readings and plan and dispatch counters, and the stack.
- `census.json`: per arm, one presentation on step 0's micro-batches under `torch.cuda.set_sync_debug_mode("warn")`:
  the flagged synchronising calls and the plan and dispatch counters.
- `speed.json`: the speed run, 34 steps of eight presentations. Per presentation: the arm, the draw, the position, the
  wall, the four losses' hex, the stagings, the peak allocated memory, the plan counters' and the dispatch counters'
  change, and grouped-nf4-gemm's route and tile counters' change; at step 0 also the losses as floats and the gradient
  comparison against `1off_a`. Also the memory and the adapters' hash at the start, and the adapters' hash at the end.
- `probe.json`: the eight probe arms. Per step every micro-batch's loss hex, the gradient fingerprint and the plan
  counters; per arm the starting and final adapters' fingerprints.
- `verdict.json`: the reducer's output, written on the box.
- `summary.txt` and `outer.log`: the runner's lines, the second with its timestamps and the host facts.
- `forensics.txt`: the GPU, its memory and driver, the PCIe link, the CPU model, memory and disk.
- `constraints.txt`: the install's torch pin.
- `logs/`: the tripwire, the premise, the install (`pip.log`), the clone (empty) and the box process.
- `registration.json`: the launcher's record, not a box file.

## Checking the verdict

`python bench/rpx/rpx_reduce.py --dir <this directory> --out verdict.json` is the runner's call (`rpx_run.sh`, with the
box's directory). It reads `warmup.json`, `census.json`, `speed.json` and `probe.json` and writes the verdict. It writes
the committed `verdict.json` byte for byte (sha256 `1738e2d49f5411675fdf2bd70cdd4d5719aadedc8a66030ddb3ec0e66c6c9952`),
and its stdout is `summary.txt`'s `RPX_VERDICT` line. The reducer's two `sum()` calls add booleans (the slow level's
share) and lists (the probe's binding), never floats, so the Python-version caveat lane MNULL met does not apply; it was
checked under Python 3.11 (Linux) and 3.15 (macOS). `tests/test_rpx_results.py` runs it.

## What is not here

`SHA256SUMS` lists all 33 files: the 32 of the box's directory as it was fetched, and `registration.json`. The 18 that
are not committed are in `STORE-ONLY.sha256`, each at the same sha256:

- **`versions.txt`**, the box's `pip freeze`. Its numpy line carries a conda build path under a home directory, which the
  public tree does not take on a new line. The versions that matter are in every record's `versions` and in the
  tripwire's line.
- **`logs/fetch.log`**, which carries carriage returns from the download's progress output.
- **The run's four marker files**, and the shared driver's `ds_manifest.json`, which lists datasets this lane does not
  read.
- **`data.json`**, the staged data slice, at the registered sha256.
- **One Python bytecode file** under `__pycache__/`.
- **Nine staged copies of committed code:** six with the bytes of their files at `main`'s `66ebfb29`, and this lane's
  `rpx_box.py`, `rpx_reduce.py` and `rpx_run.sh`, with the bytes of `bench/rpx/` in this tree.

The checkpoint (57 GB) was fetched into the box's cache, outside the fetched directory.

- **No identifiers:** no committed file names an instance, an offer, a machine, a host name, an endpoint or the GPU's
  UUID. The records name the box's model cache path under `/root/.cache`.
