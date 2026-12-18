# `bpf-5090-4`: lane BPF on Qwen3-30B-A3B, VALID, P1/P1x/P1g/P1s/P3/P4 HELD, P2 NO_GAIN

One rented RTX 5090 (32,607 MiB, compute capability 12.0, driver 595.91.07, a PCIe link of gen 4 x16, pinned H2D ceiling
17.25 GB/s), on a host with 256 logical CPUs visible (a CPU quota of 61.44) and about 1,008 GiB of memory (`logs/box.log`,
`forensics.txt` and the launcher's host probe). It is the reading of lane BPF
([`BPF-PREREG.md`](../../BPF-PREREG.md), #2273), under Amendment 3's added id, launched on 2026-12-18. The lane's reading
is in [`../../RESULTS-bpf.md`](../../RESULTS-bpf.md).

- **Code:** experts4bit-qlora 0.59.0 at `6dea8d552f681759097e1e2655a05ca2735c336a` (the head of `registration/bpf`: the
  registration, the change, its kit and Amendments 1 to 3, with `main` at the 0.59.0 release `40fe4016` merged in),
  grouped-nf4-gemm 0.51.0 at `30adb1bfa76f95f9ce4a4c29734b8f36de907eca`, torch 2.8.0+cu128, transformers 5.18.0 and
  bitsandbytes 0.50.2 (each record's `versions`, and the tripwire line in `summary.txt`). The premise (the change's test
  files at the launch commit, with their CUDA cases on the card) passed with 181 of 181 and none skipped
  (`logs/premise.log`).
- **Package:** the launch commit's package tree is `7105ac5b0e6b8b018879e207627d736bd61899cd`: `main`'s tree at
  `40fe4016` plus this change (`engines/offload.py`).
- **Registration record:** `registration.json` is the launcher's record of what the box read and installed. It names
  `bench/bpf/BPF-PREREG.md` as `pushed` on `registration/bpf`, along with the launch commit and its package tree.
- **Owner line and launch:** the owner line naming this box is on #2273 at 14:26:22Z. The launcher started at 14:26:29Z.
- **Model and data:** `Qwen/Qwen3-30B-A3B` at revision `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`, its experts quantized
  to NF4 on the box and offloaded to pinned host memory, 48 of 48 MoE layers fast-patched and offloaded (loaded in
  54.3 s); alpaca `train[:400]` at the registered sha256 `68e3d31c...`.
- **The process:** one process and one load ran the untimed warm-up, the sync census, the speed run (2 warm and 32 timed
  steps, each presenting `off_a`, `on_a`, `on_b`, `off_b` in the registered orders) and the probe's eight arms under e4b's
  deterministic mode (`P1_*` at `moe_group=1`, `P4_*` at `moe_group=4`). It exited 0 (`summary.txt`). Times, from
  `outer.log`: the install from 14:27:53Z; the fetch from 14:31:48Z; the run from 14:41:13Z.
- **Reading:** VALID; P1, P1x, P1g, P1s, P3 and P4 HELD; **P2 NO_GAIN**, S 0.9946 and 0.9959 against the bar 1.05, with
  self-pairs 1.0012 and 1.0019 inside [0.98, 1.02].
- **Cost:** USD 1.138 actual, against the registration's worst case of USD 3.80, for 1,496 s from launch to the
  launcher's finish (14:26:29Z to 14:51:25Z). The instance was destroyed at the finish. The launcher's receipt, its
  teardown proof and its ledger row are only in the receipt store.

## What is here

The files that decide the reading, byte-identical to the box's:

- `speed.json`: the speed run. Per step and presentation: the arm and draw, the wall, every micro-batch's loss and its
  float hex, the peaks, the route-plan and BPF counters, and the step-0 gradient comparisons.
- `probe.json`: the probe's eight arms under the deterministic mode: per step the losses' hex, the gradient fingerprints,
  the stagings by policy and the BPF counters, and each arm's final adapter fingerprint and held-out loss.
- `census.json`: the flagged synchronising calls, the stagings by policy and the BPF counters for one step per arm.
- `warmup.json`: the warm-up's calls and stagings.
- `verdict.json`: the reducer's output, written on the box.
- `summary.txt`: the runner's summary, with one line per phase and the verdict line.
- `constraints.txt`: the pin the install held torch to.
- `logs/`: the clone (empty), the install, the premise, the tripwire and the box's run.
- `forensics.txt`: the card, the CPU, the memory and the disk, as the runner recorded them.
- `outer.log`: the runner's own log, from the tripwire to the verdict.
- `registration.json`: the launcher's record, not a box file.

## Checking the verdict

`python bench/bpf/bpf_reduce.py --dir <this directory> --out <elsewhere>/verdict.json` reads the speed, probe and census
records and writes the verdict.

- It writes the committed file byte for byte (sha256
  `a0a422a81c8e7f4638f18a82d02972289196c8819460b200615d587093e9fdc5`), and its stdout is `summary.txt`'s `BPF_VERDICT`
  line. Checked under Python 3.11 on Linux and Python 3.15 on macOS.
- The reducer sums integer counters only.
- **Line endings:** it writes in text mode, so on Windows the output has CRLF line endings.
- **The test:** `tests/test_bpf_results.py` runs the re-derivation.

## What is not here

`SHA256SUMS` lists all 33 files: the 32 of the box's directory as it was fetched, and the launcher's
`registration.json`. The 18 that are not committed are in `STORE-ONLY.sha256`, each at the same sha256:

- **`versions.txt`**, the box's `pip freeze`. Its numpy line carries a conda build path under a home directory, which the
  public tree does not take on a new line. The versions that matter are in every record's `versions` and in the
  tripwire's line.
- **`logs/fetch.log`**, which carries carriage returns from the download's progress output.
- **The run's four marker files.**
- **`data.json`** and **`ds_manifest.json`**, the staged data slice (at the registered sha256) and its manifest.
- **Nine staged copies of kit files**, each with the bytes of its file in this tree at the launch commit: `bpf_box.py`,
  `bpf_reduce.py` and `bpf_run.sh` (`bench/bpf/`), `p140_box.py` (`bench/p140/`), `tc1_arm.py`, `tc1_reduce.py` and
  `tc1_run.sh` (`bench/tc1/`), `tp4_alpaca.py` (`bench/tp4/`) and `n9_datasets.py` (`bench/h2h-20260906/tp2/`), and
  Python's bytecode cache of `p140_box.py`.

The model checkpoint was never in the fetched directory.

- **No identifiers:** no committed file here names an instance, an offer, a machine, a host name, an address or the
  GPU's UUID.
