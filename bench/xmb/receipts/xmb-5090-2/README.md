# `xmb-5090-2`: lane XMB on Qwen3-30B-A3B, LICENSED (g = 4 LICENSED, g = 2 NUMERICS_FALSIFIED)

One rented RTX 5090 (32,607 MiB, driver 595.91.07, a PCIe gen 5 x16 link), on an AMD Ryzen 9 7950X host with 32
logical CPUs visible under a 30.72-CPU quota and 130,976,516 kB of memory (`forensics.txt`, `logs/box.log`). The pinned
host-to-device ceiling read 43.67 GB/s (`logs/box.log`). This is the spare that reads XMB's registration
([`XMB-PREREG.md`](../../XMB-PREREG.md), #2245) after the first box, [`xmb-5090-1`](../xmb-5090-1/README.md), read
VOID. It was launched on 2026-12-17. The reading is in [`../../RESULTS-xmb.md`](../../RESULTS-xmb.md).

- **Code:** experts4bit-qlora 0.58.1 at `fe2f67f55ed4c7081b412f942dabc758e6b0c946` and grouped-nf4-gemm 0.51.0 at
  `30adb1bfa76f95f9ce4a4c29734b8f36de907eca`, with torch 2.8.0+cu128, transformers 5.18.0 and bitsandbytes 0.50.2 (the
  tripwire's line in `summary.txt`, and each record's `versions`).
- **Registered first.** `fe2f67f5` is the head of the protected branch `registration/xmb`. Times are from GitHub's record
  of the branch, all on 2026-12-17 (UTC):

  | commit | what | pushed |
  |---|---|---|
  | `970dffb9` | the registration, alone (the branch was created with it) | 04:56:08 |
  | `22b55720`, `f4058391` | the change (#2246 at `64aa92f9`) merged in, then the kit | 05:01:54 |
  | `2cc975c2` | the kit: the launcher pin | 12:03:58 |
  | `379d3755` | the kit: the offload staging test's g > 1 tolerance (`xmb-5090-1` ran this commit) | 12:34:48 |
  | `fe2f67f5` | `main` at `66ebfb29` merged in, #2246 having merged there at 13:39:43 | 13:40:08 |

  The owner line naming this box is on #2245 at 13:40:09Z. The launcher started at 13:40:26Z.
- **Package:** the launch commit's package tree is `47e45d012629bdf001bd272866391ec408603b16`. That is `main`'s tree at
  `66ebfb29`, the squash-merge of #2246, and at the head this pull request is based on.
- **Registration record:** `registration.json` is the launcher's record of what the box read and installed. It names
  `bench/xmb/XMB-PREREG.md` as `pushed` on `registration/xmb`, at the launch commit, with that commit's package tree.
- **Model:** `Qwen/Qwen3-30B-A3B` at revision `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`, its experts in NF4 and offloaded
  to pinned host memory, loaded in 48.4 s with 48 of 48 MoE layers fast-patched, offloaded and routed through e4b's
  reentrant checkpoint (`summary.txt`'s `XMB_LOAD`).
- **Fixture and recipe:** P140's: alpaca `train[:400]`, staged from the controller and checked against its sha256
  `68e3d31c...` before the fetch, seq 2048, micro-batch 2 x accumulation 4, r 16 / alpha 16, AdamW 8-bit, lr 2e-4, seed
  3407, 2 warm and 32 timed steps per arm.
- **Process:** the premise (the change's, the layer-major and the offload test files at the launch commit) passed 72 of
  72 with none skipped. Then one process: the load, the warm-up (a stock step, then `layer_major_step` at g = 1, 2 and 4
  on step 0's micro-batches, each g > 1 call with the change's guard), then the arms in the order G1a G2a G4a G4b G2b
  G1b. Times, from `outer.log`: the install from 13:42:00Z, the fetch from 13:43:05Z, the process from 13:52:19Z; it
  exited 0 and the reducer wrote `verdict.json`.
- **Reading:** LICENSED, the lane's verdict being g = 4's.
  - **g = 4: LICENSED.** S_4 = 1.3211 (pairs 1.3367 and 1.3211), inside the predicted band [1.07, 1.55]. G1 (the
    warm-up guard's grouped losses against the stock forward's) 0.00942 against 0.01; G2 (step-0 gradient cosines
    against G1a) 0.9827 and 0.9827 against 0.9; N3 (held-out) gap 0.0028 against 0.02, HELD; timed peak 8,503,014,400 B.
  - **g = 2: NUMERICS_FALSIFIED.** S_2 = 1.2075, inside [1.04, 1.32], but N3 FALSIFIED: the held-out gap is 0.0216
    against 0.02, with G1's own draws 0.0101 apart.
  - **Self-pairs:** G1b/G1a 0.9903, G2b/G2a 0.9997, G4b/G4a 1.0020, all inside [0.97, 1.03].
- **Cost:** USD 0.42 actual, against the registration's worst case of USD 3.80, for 1,165 s from launch to the
  launcher's finish (13:40:26Z to 13:59:51Z). The instance was destroyed at 13:59:51Z. The launcher's receipt, its
  teardown proof and its ledger row are only in the receipt store.

## What is here

The files that decide the reading, byte-identical to the box's:

- `warmup.json`: the load's counts, the adapter snapshot's hash, the untrained held-out loss, the three warm-up calls
  with each g > 1 guard's reading, the post-warm-up memory baseline, and the stack.
- `arm_<tag>.json` for the six arms: per step the wall time, the four losses (as floats and hex), the stagings, the peak
  allocated memory, the change's dispatch and micro-batch counts, grouped-nf4-gemm's route and tile counters, and at step 0
  the gradient comparison against G1a; per arm the held-out loss, the snapshot hashes and the arm-start memory.
- `verdict.json`: the reducer's output, written on the box.
- `summary.txt` and `outer.log`: the runner's lines, the second with its timestamps and the host facts.
- `forensics.txt`: the GPU, its memory and driver, the PCIe link, the CPU model, memory and disk.
- `constraints.txt`: the install's torch pin.
- `logs/`: the tripwire, the premise, the install (`pip.log`), the clone (empty) and the box process.
- `registration.json`: the launcher's record, not a box file.

## Checking the verdict

`python bench/xmb/xmb_reduce.py --dir <this directory> --out verdict.json` reads `warmup.json` and the six arm records
and writes the verdict. It writes the committed `verdict.json` byte for byte (sha256
`0fa33c138e1235a18c95d0333e71a492929951821436196b86e58255b2798088`), and its stdout is `summary.txt`'s `XMB_VERDICT`
line. The reducer adds no list of floats with `sum()`, so the Python-version caveat lane MNULL met does not apply; it
was checked under Python 3.11 (Linux) and 3.15 (macOS). `tests/test_xmb_results.py` runs it.

## What is not here

`SHA256SUMS` lists all 36 files: the 35 of the box's directory as it was fetched, and `registration.json`. The 18 that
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
  `xmb_box.py`, `xmb_reduce.py` and `xmb_run.sh`, with the bytes of `bench/xmb/` in this tree.

The checkpoint (57 GB) was fetched into the box's cache, outside the fetched directory.

- **No identifiers:** no committed file names an instance, an offer, a machine, a host name, an endpoint or the GPU's
  UUID. The records name the box's model cache path under `/root/.cache`.
