# `bix-5090-1`: lane BIX on Qwen3-30B-A3B, VALID, Q1 LICENSED, Q2 and P2 HELD, every identity check HELD

One rented RTX 5090 (32,607 MiB, compute capability 12.0, driver 610.57.04, a PCIe link of gen 4 x16, pinned H2D ceiling
14.25 GB/s), on an AMD EPYC 9755 host with 48 logical CPUs visible (a CPU quota of 46.08) and 108 GiB of `MemTotal`
(`logs/box.log` and `forensics.txt`). It is the reading of lane BIX ([`BIX-PREREG.md`](../../BIX-PREREG.md) with
Amendments 1 to 3, #2303), launched on 2026-12-19. The lane's reading is in [`../../RESULTS-bix.md`](../../RESULTS-bix.md).

- **Code:** experts4bit-qlora 0.59.0 at `429807bfdf68b3e613b864fa58385309fdb2ff1f` (the head of `registration/bix`: the
  registration, the change, its kit and Amendments 1 to 3, with `main` at `7e688387b` merged in), grouped-nf4-gemm 0.51.0
  at `30adb1bfa76f95f9ce4a4c29734b8f36de907eca`, torch 2.8.0+cu128, transformers 5.18.0 and bitsandbytes 0.50.2 (each
  record's `versions`, and the tripwire line in `summary.txt`). The premise (BPH's six test files and the change's, with
  their CUDA cases on the card) passed with 222 of 222 and none skipped (`logs/premise.log`).
- **Package:** the launch commit's package tree is `8c21b781d6a9f79674f96bb3ca5ed9337eda94d6`: `main`'s tree at
  `7e688387b` plus this change (`engines/index_cache.py`, `engines/layer_major.py`, `engines/fast.py`).
- **Registration record:** `registration.json` is the launcher's record of what the box read and installed. It names
  `bench/bix/BIX-PREREG.md` as `pushed` on `registration/bix`, along with the launch commit and its package tree.
- **Owner line and launch:** the owner line naming this box is on #2303 at 00:31:42Z. The launcher started at 00:32:08Z.
- **Model and data:** `Qwen/Qwen3-30B-A3B` at revision `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`, its experts quantized
  to NF4 on the box and offloaded to pinned host memory, 48 of 48 MoE layers fast-patched and offloaded (loaded in
  29.6 s); alpaca `train[:400]` at the registered sha256 `68e3d31c...`.
- **The process:** one process and one load ran the untimed warm-up, the sync census, the speed run (2 warm and 32 timed
  steps, each presenting the eight arms twice in the registered order), the busy times (three profiled presentations per
  arm) and the probe's twelve arms under e4b's deterministic mode. It exited 0 (`summary.txt`). Times, from `outer.log`:
  the install from 00:33:04Z; the fetch from 00:35:36Z; the run from 00:38:52Z.
- **Reading:** VALID; **Q1 LICENSED** (S 1.1636 and 1.1740 against the bar 1.05, self-pairs 1.0029 and 0.9982),
  **Q2 HELD** (busy time 3.1684 s to 2.5779 s, a drop of 0.5905 s against 0.5626 s), **P2 HELD**; P1, P1x, P1g, P1s, P3
  and P4 HELD; the host's class GPU-bound.
- **Cost:** USD 1.256 actual, against the registration's worst case of USD 4.00, from launch to the launcher's finish
  (00:32:08Z to 01:14:38Z). The instance was destroyed at the finish. The launcher's receipt, its teardown proof and its
  ledger row are only in the receipt store.

## What is here

The files that decide the reading, byte-identical to the box's:

- `speed.json`: the speed run. Per step and presentation: the arm and draw, the wall, every micro-batch's loss and its
  float hex, the peaks, the route-plan, BPF and index-cache counters, the uploads in the forward and the backward, the
  copies, and the step-0 gradient comparisons.
- `busy.json`: per arm, the three profiled presentations' busy and compute times, prefetch copy time and upload trace
  summary (the traces themselves were parsed on the box and deleted).
- `probe.json`: the probe's twelve arms under the deterministic mode: per step the losses' hex, the gradient
  fingerprints, the stagings, the counters, the uploads and their sites, and each arm's final adapter fingerprint and
  held-out loss.
- `census.json`: the flagged synchronising calls, the stagings, the counters, the uploads and their sites for one step
  per arm.
- `warmup.json`: the warm-up's calls.
- `verdict.json`: the reducer's output, written on the box.
- `summary.txt`: the runner's summary, with one line per phase and the verdict line.
- `constraints.txt`: the pin the install held torch to.
- `logs/`: the clone (empty), the install, the premise, the tripwire and the box's run.
- `forensics.txt`: the card, the CPU, the memory and the disk, as the runner recorded them.
- `outer.log`: the runner's own log, from the tripwire to the verdict.
- `registration.json`: the launcher's record, not a box file.

## Checking the verdict

`python bench/bix/bix_reduce.py --dir <this directory> --out <elsewhere>/verdict.json` reads the warm-up, census, speed,
busy and probe records and writes the verdict.

- It writes the committed file byte for byte (sha256
  `014eb3dc735209eae1b5d789d8b839f65af4d639e2ec71ce5dfe4bd2723b47d3`), and its stdout is `summary.txt`'s `BIX_VERDICT`
  line.
- **Line endings:** it writes in text mode, so on Windows the output has CRLF line endings.
- **The test:** `tests/test_bix_results.py` runs the re-derivation.

## What is not here

`SHA256SUMS` lists all 36 files: the 35 of the box's directory as it was fetched, and the launcher's
`registration.json`. The 20 that are not committed are in `STORE-ONLY.sha256`, each at the same sha256:

- **`versions.txt`**, the box's `pip freeze`. Its numpy line carries a conda build path under a home directory, which the
  public tree does not take on a new line. The versions that matter are in every record's `versions` and in the
  tripwire's line.
- **`logs/fetch.log`**, which carries carriage returns from the download's progress output.
- **The run's four marker files.**
- **`data.json`** and **`ds_manifest.json`**, the staged data slice (at the registered sha256) and its manifest.
- **Ten staged copies of kit files**, each with the bytes of its file in this tree at the launch commit: `bix_box.py`,
  `bix_reduce.py` and `bix_run.sh` (`bench/bix/`), `p140_box.py` (`bench/p140/`), `host_facts.py` (`bench/common/`),
  `tc1_arm.py`, `tc1_reduce.py` and `tc1_run.sh` (`bench/tc1/`), `tp4_alpaca.py` (`bench/tp4/`) and `n9_datasets.py`
  (`bench/h2h-20260906/tp2/`), and Python's bytecode cache of `p140_box.py` and `host_facts.py`.

The model checkpoint was never in the fetched directory.

- **No identifiers:** no committed file here names an instance, an offer, a machine, a host name, an address or the
  GPU's UUID.
