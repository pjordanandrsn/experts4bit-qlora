# `dsk-5090-1`: lane DSK on Qwen3-30B-A3B, VALID, P1/P4/P5 HELD, P2 NO_GAIN

One rented RTX 5090 (32,607 MiB, compute capability 12.0, driver 620.70.06, a PCIe link of gen 4 x16, pinned H2D ceiling
27.72 GB/s), on an AMD Ryzen Threadripper PRO 5995WX host with 128 logical CPUs visible (a CPU quota of 61.44) and 251
GiB of memory (`logs/run.log`, the launcher's host probe and the store-only `forensics.txt`). It is the reading of lane
DSK ([`DSK-PREREG.md`](../../DSK-PREREG.md), #2241), launched on 2026-12-17. The lane's reading is in
[`../../RESULTS-dsk.md`](../../RESULTS-dsk.md).

- **Code:** experts4bit-qlora 0.58.1 at `c6c68bb6444c06bd2fa0b285f097c7551e61034d` (the head of `registration/dsk`:
  `main` with #2261 merged, merged into the lane head for the launch), grouped-nf4-gemm 0.51.0 at
  `30adb1bfa76f95f9ce4a4c29734b8f36de907eca`, torch 2.8.0+cu128, transformers 5.18.0, bitsandbytes 0.50.2 and
  huggingface_hub 1.33.0 (`versions.txt`, and each record's `versions`). The premise (the down-skip, layer-major and
  offload test files at the launch commit, the down-skip file's CUDA cases on the card's real grouped kernels) passed
  with 121 of 121 and none skipped (`logs/premise.log`).
- **Package:** the launch commit's package tree is `5a782e95eb54ed30fdaaf6e0cc631fbc27aefe31`: `main`'s tree at #2261's
  merge, `9c84dd99`.
- **Registration record:** `registration.json` is the launcher's record of what the box read and installed. It names
  `bench/dsk/DSK-PREREG.md` as `pushed` on `registration/dsk`, along with the launch commit and its package tree.
- **Owner line and launch:** the owner line naming this box is on #2241 at 17:00:08Z. The launcher started at 17:00:23Z.
- **Model and data:** `Qwen/Qwen3-30B-A3B` at revision `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`, its experts quantized
  to NF4 on the box and offloaded to pinned host memory, 48 of 48 MoE layers fast-patched, offloaded and routed through
  e4b's reentrant checkpoint (loaded in 74.0 s); alpaca `train[:400]` at the registered sha256 `68e3d31c...`.
- **The process:** one process and one load ran the untimed warm-up (the flag-on stock step probed all 48 modules), the
  sync census, the eight speed arms (`L_off_a`, `L_on_a`, `L_on_b`, `L_off_b`, `A_off_a`, `A_on_a`, `A_on_b`,
  `A_off_b`; 2 warm and 32 timed steps each) and the eight-arm identity probe under e4b's deterministic mode. It exited 0
  (`summary.txt`). Times, from the store-only `outer.log`:
  - the install from 17:01:33Z;
  - the fetch from 17:03:32Z;
  - the run from 17:07:08Z;
  - the reducer at 17:33:08Z.
- **Reading:** VALID; P1 HELD in both loops; **P2 NO_GAIN**, S_L 0.9959 against the bar 1.0204, with self-pairs 0.9971
  and 1.0008 inside [0.99, 1.01]; P3 REPORTING, S_A 0.9979; P4 HELD, -15.81 MiB (layer-major) and 0.00 MiB (stock); P5
  HELD; P6 0 and -4 against the registered -1 and -4; P7 0.0109 and 0.0064.
- **Cost:** USD 1.13 actual, against the registration's worst case of USD 3.78, for 2,003 s from launch to the
  launcher's finish (17:00:23Z to 17:33:46Z). The instance was destroyed at the finish. The launcher's receipt, its
  teardown proof and its ledger row are only in the receipt store.

## What is here

The files that decide the reading, byte-identical to the box's:

- `arm_<tag>.json`, the eight speed arms. Each holds:
  - the arm's loop, mode and recipe, the versions, the start memory and the snapshot's hash;
  - per step: the wall, every micro-batch's loss and its float hex, the stagings, the peak and the skip's counters'
    change, plus the gradient fingerprint at steps 0 and 1;
  - the summary (the 32 timed walls, their median, the stagings and the peak), the index ring's counters before and
    after, the final adapters' fingerprint and the held-out loss.
- `probe_<tag>.json`, the eight probe arms: per step the losses' hex, the gradient fingerprint, a fingerprint per
  trainable tensor and the skip's counters, the `on` arms' step-0 normwise differences from `off_1`, and the final
  adapters' fingerprint.
- `census.json`: the flagged synchronising calls and the skip's counters for one step per loop and mode, the warm-up's
  stagings and probe counts, and the versions.
- `verdict.json`: the reducer's output, written on the box.
- `summary.txt`: the runner's summary, with one line per arm and the verdict line.
- `versions.txt` and `constraints.txt`: the installed stack, and the pin the install held torch to.
- `logs/`: the clone (empty), the two installs, the premise and the run.
- `dsk_run.sh` and `staged.sha256`: the runner the box ran and the staged kit's pin, as staged. `bench/dsk/`'s runner
  took the cross-lane guard fit after the box ran (and its driver the shared tail, liveness and link rules), so these
  copies, not the tree's, are what ran. They are the bytes at `registration/dsk`'s head.
- `registration.json`: the launcher's record, not a box file.

## Checking the verdict

`python bench/dsk/dsk_reduce.py --dir <this directory> --out <elsewhere>/verdict.json --e4b-sha c6c68bb6444c06bd2fa0b285f097c7551e61034d`
reads the arm, probe and census records and writes the verdict.

- It writes the committed file byte for byte (sha256
  `964732666b8363e24795ef58fa28e8618300a74af9b58080ac787e1b209ad969`), and its stdout is `summary.txt`'s `DSK_VERDICT`
  line. Checked under Python 3.11 on Linux and Python 3.15 on macOS.
- The reducer's one float `sum()` adds two held-out losses, which Python 3.12's compensated `sum()` rounds the same way.
- **Line endings:** it writes in text mode, so on Windows the output has CRLF line endings.
- **The test:** `tests/test_dsk_results.py` runs the re-derivation.

## What is not here

`SHA256SUMS` lists all 41 files: the 40 of the box's directory as it was fetched, and the launcher's
`registration.json`. The 12 that are not committed are in `STORE-ONLY.sha256`, each at the same sha256:

- **`INSTANCE_ID`**, the provider's id for the rental.
- **`forensics.txt`**, whose nvidia-smi line carries the GPU's UUID, and **`outer.log`**, which repeats it.
- **`logs/fetch.log`**, which carries carriage returns from the download's progress output.
- **The run's four marker files.**
- **`data.json`**, the staged data slice, at the registered sha256.
- **Three staged copies of this lane's kit:** `dsk_box.py`, `dsk_reduce.py` and `dsk_tiny.py`, each with the bytes
  of its file in `bench/dsk/`.

The model checkpoint was never in the fetched directory.

- **No identifiers:** no committed file here names an instance, an offer, a machine, a host name, an address or the
  GPU's UUID.
