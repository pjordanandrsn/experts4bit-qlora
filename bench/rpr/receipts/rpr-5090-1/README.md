# `rpr-5090-1`: lane RPR on Qwen3-30B-A3B, VALID, P2 LICENSED, void for citation

One rented RTX 5090 (32,607 MiB, compute capability 12.0, driver 615.71.09, a PCIe link of gen 4 x16, pinned H2D ceiling
22.63 GB/s), on an AMD Ryzen 7 5700X3D host with 16 logical CPUs visible and 125 GiB of memory (`logs/run.log`, the
launcher's host probe and the store-only `forensics.txt`). It is the reading of lane RPR
([`RPR-PREREG.md`](../../RPR-PREREG.md), [Amendment 1](../../RPR-PREREG-AMENDMENT-1.md), #2247), launched on 2026-12-17.
The lane's reading, with all three boxes side by side, is in [`../../RESULTS-rpr.md`](../../RESULTS-rpr.md).

- **Code:** experts4bit-qlora 0.58.1 at `ead28488816c3e570108c85ffcd69314f189cdfb` (the head of `registration/rpr` when
  this box launched), grouped-nf4-gemm 0.51.0 at `30adb1bfa76f95f9ce4a4c29734b8f36de907eca`, torch 2.8.0+cu128,
  transformers 5.18.0, bitsandbytes 0.50.2 and huggingface_hub 1.33.0 (`versions.txt`, and each record's `versions`).
  The premise (the route-plan, layer-major and offload test files at the launch commit) passed with 92 of 92 and none
  skipped (`logs/premise.log`).
- **Package:** the launch commit's package tree is `2a2dc6fa95f7469607a4c4310db30dfe054ba4c4`: `main`'s tree at
  `31031150` with the change. `main` took #2205 before #2248 merged, so that tree was never on `main`'s first-parent
  history: **this run is void for citation** (AGENTS.md §10), and its numbers are reported beside the spares' and cited
  nowhere.
- **Registration record:** the launcher's `registration.json` names `bench/rpr/RPR-PREREG.md` as `pushed` on
  `registration/rpr`, with the launch commit and its package tree. It is **store-only** here:
  `scripts/check_premerge_receipts.py` refuses it, rightly and for good, because its package tree was never on `main`.
- **Owner line and launch:** the owner line naming this box is on #2247 at 12:07:43Z. The launcher started at 12:07:59Z.
- **Model and data:** `Qwen/Qwen3-30B-A3B` at revision `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`, its experts quantized
  to NF4 on the box and offloaded to pinned host memory, 48 of 48 MoE layers fast-patched, offloaded and routed through
  e4b's reentrant checkpoint (loaded in 69.5 s); alpaca `train[:400]` at the registered sha256 `68e3d31c...`.
- **The process:** one process and one load ran the untimed warm-up, the sync census, the eight speed arms (`L_off_a`,
  `L_on_a`, `L_on_b`, `L_off_b`, `A_off_a`, `A_on_a`, `A_on_b`, `A_off_b`; 2 warm and 32 timed steps each) and the
  eight-arm identity probe under e4b's deterministic mode. It exited 0 (`summary.txt`). Times, from the store-only
  `outer.log`:
  - the install from 12:09:32Z;
  - the fetch from 12:11:30Z;
  - the run from 12:20:19Z;
  - the reducer at 12:45:46Z.
- **Reading:** VALID; P1 HELD in both loops; P2 LICENSED, S_L = 1.2590 (self-pairs 0.9984 and 1.0012); P3 REPORTING, S_A
  = 1.0948; P4 HELD, 8.45 and 4.10 MiB; P5 HELD; P6 192 and 188; P7 0.0143 and 0.0117, outside 0.01.
- **Cost:** USD 0.68 actual, against the registration's worst case of USD 3.78, for 2,272 s from launch to the
  launcher's finish (12:07:59Z to 12:45:51Z). The instance was destroyed at the finish. The launcher's receipt, its
  teardown proof and its ledger row are only in the receipt store.

## What is here

The files that decide the reading, byte-identical to the box's:

- `arm_<tag>.json`, the eight speed arms. Each holds:
  - the arm's loop, mode and recipe, the versions, the start memory and the snapshot's hash;
  - per step: the wall, every micro-batch's loss and its float hex, the stagings, the peak and the plan counters'
    change, plus the gradient fingerprint at steps 0 and 1;
  - the summary (the 32 timed walls, their median, the stagings and the peak), the index ring's counters before and
    after, the final adapters' fingerprint and the held-out loss.
- `probe_<tag>.json`, the eight probe arms: per step the losses' hex, the gradient fingerprint and the plan counters,
  and the final adapters' fingerprint.
- `census.json`: the flagged synchronising calls and the plan counters for one step per loop and mode, the warm-up's
  stagings, and the versions.
- `verdict.json`: the reducer's output, written on the box.
- `summary.txt`: the runner's summary, with one line per arm and the verdict line.
- `versions.txt` and `constraints.txt`: the installed stack, and the pin the install held torch to.
- `logs/`: the clone (empty), the two installs, the premise and the run.
- `rpr_run.sh` and `staged.sha256`: the runner the box ran and the staged kit's pin, as staged. `bench/rpr/`'s
  runner took the cross-lane guard fit after the boxes ran (and its driver the shared tail, liveness and link
  rules), so these copies, not the tree's, are what ran. They are the bytes at `registration/rpr`'s heads.

## Checking the verdict

`python bench/rpr/rpr_reduce.py --dir <this directory> --out <elsewhere>/verdict.json --e4b-sha ead28488816c3e570108c85ffcd69314f189cdfb`
reads the arm, probe and census records and writes the verdict.

- It writes the committed file byte for byte (sha256
  `a6d97bd4054592118bb3923fe562631f66abf1e2bec8c84876a1f4dfb4d50471`), and its stdout is `summary.txt`'s `RPR_VERDICT`
  line. Checked under Python 3.11 on Linux and Python 3.15 on macOS.
- The reducer's one float `sum()` adds two held-out losses, which Python 3.12's compensated `sum()` rounds the same way.
- **Line endings:** it writes in text mode, so on Windows the output has CRLF line endings.
- **The test:** `tests/test_rpr_results.py` runs the re-derivation.

## What is not here

`SHA256SUMS` lists all 41 files: the 40 of the box's directory as it was fetched, and the launcher's
`registration.json`. The 13 that are not committed are in `STORE-ONLY.sha256`, each at the same sha256:

- **`registration.json`**, the launcher's record (above).
- **`INSTANCE_ID`**, the provider's id for the rental.
- **`forensics.txt`**, whose nvidia-smi line carries the GPU's UUID, and **`outer.log`**, which repeats it.
- **`logs/fetch.log`**, which carries carriage returns from the download's progress output.
- **The run's four marker files.**
- **`data.json`**, the staged data slice, at the registered sha256.
- **Three staged copies of this lane's kit:** `rpr_box.py`, `rpr_reduce.py` and `rpr_tiny.py`, each with the bytes
  of its file in `bench/rpr/`.

The model checkpoint was never in the fetched directory.

- **No identifiers:** no committed file here names an instance, an offer, a machine, a host name, an address or the
  GPU's UUID.
