# `xfr-5090-1`: lane XFR on Qwen3-30B-A3B (P2 HELD, P4 HELD, P5 FALSIFIED)

One rented RTX 5090 (32,607 MiB, driver 615.71.09, a PCIe gen 4 x16 link), on an AMD Ryzen Threadripper 3960X host with
48 logical CPUs visible under a 23.04-CPU quota and 263,786,072 kB of memory (`forensics.txt`, `logs/box_bf16.log`). The
pinned host-to-device ceiling read 27.59 GB/s in the bf16 process and 27.42 GB/s in the fp32 one. This is the only box
of lane XFR ([`XFR-PREREG.md`](../../XFR-PREREG.md), #2255), launched on 2026-12-17. The reading is in
[`../../RESULTS-xfr.md`](../../RESULTS-xfr.md).

- **Code:** experts4bit-qlora 0.58.1 at `5d740b5c5f9adf3f6c6e5ebeda37c91758b02707` and grouped-nf4-gemm 0.51.0 at
  `30adb1bfa76f95f9ce4a4c29734b8f36de907eca`, with torch 2.8.0+cu128, transformers 5.18.0 and bitsandbytes 0.50.2 (the
  tripwire's line in `summary.txt`, and each record's `versions`).
- **Registered first.** `5d740b5c` is the head of the protected branch `registration/xfr`. Times are from GitHub's record
  of the branch, all on 2026-12-17 (UTC):

  | commit | what | pushed |
  |---|---|---|
  | `fbd28faa` | the registration, alone (the branch was created with it) | 14:16:25 |
  | `6c2193b0` | the kit: the runner, the box script, the reducer, the manifest template and tests | 14:48:32 |
  | `5ed1bf44` | the kit: the CPU rehearsal masks the kernels package | 14:57:35 |
  | `5d740b5c` | the kit: the box reads the router's own top-k (this box ran this commit) | 15:03:39 |

  The owner line naming this box is on #2255 at 15:18:38Z. The launcher started at 15:18:55Z.
- **Package:** the launch commit's package tree is `47e45d012629bdf001bd272866391ec408603b16`, `main`'s tree since #2246
  (`66ebfb29`) and at the head this pull request is based on. The lane changes no package code: the fp32 router is lane
  FRL's bench switch, `bench/frl/frl_router.py`, staged with the bytes it has on `main`.
- **Registration record:** `registration.json` is the launcher's record of what the box read and installed. It names
  `bench/xfr/XFR-PREREG.md` as `pushed` on `registration/xfr`, at the launch commit, with that commit's package tree.
- **Model:** `Qwen/Qwen3-30B-A3B` at revision `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`, its experts in NF4 and offloaded
  to pinned host memory, loaded in 67.4 s (bf16) and 67.2 s (fp32), each with 48 of 48 MoE layers fast-patched, offloaded
  and routed through e4b's reentrant checkpoint (`summary.txt`'s `XFR_LOAD`).
- **Fixture:** step 0 of XMB's plan from P140's data (alpaca `train[:400]`, staged from the controller and checked against
  its sha256 `68e3d31c...` before the fetch): four micro-batches of 114, 184, 332 and 486 positions carrying 766 real
  tokens, which both processes counted (`XFR_DONE`).
- **Process:** the premise (the change's, the layer-major and the offload test files at the launch commit) passed 72 of
  72 with none skipped. Then two processes, `bf16` and then `fp32`, each: the load, FRL's switch, the warm-up at `g` = 1,
  2 and 4 with the change's guards, the recorded passes G1a G2 G4 G1b, and the replay R1 R2 R4. Times, from `outer.log`:
  the install from 15:23:37Z, the fetch from 15:25:34Z, the bf16 process from 15:59:20Z, the fp32 process from
  16:01:38Z. Both exited 0 and the reducer wrote `verdict.json`.
- **Reading:** P0 HELD under both routers; P1 REPORTED; **P2 HELD**; P3 REPORTED; **P4 HELD**; **P5 FALSIFIED**.
  - **P2:** at `g = 4` the fp32 router's accumulated flips are 168 against the bf16 router's 3,387, of 36,768 decisions:
    r = 0.0496, exact 95% interval 0.0422 to 0.0579, against FRL's bar of 0.5.
  - **P4:** the fp32 loss gap at `g = 4` is 0.00164 (at `g = 2`, 0.00070), against 7.5e-3. The bf16 process reproduced
    XMB's stock, `g = 2` and `g = 4` warm-up losses byte for byte, so P4 was tested.
  - **P5:** under fp32 grouping still flipped 627 decisions at `g = 2` and 168 at `g = 4`; the replay's local flips are 0
    and 0.
- **The switch took:** under fp32 every layer's gate was rebound and served 66 calls, its logits were fp32 only, at most
  0.004% of a layer's logits were exactly bf16 values (bar 1%), the copy's weight equals the bf16 weight upcast bit for
  bit, and the weights handed on are bf16. Under bf16 no gate was rebound. TF32 was off at start and at the receipt in
  both processes.
- **The host.** This is vast machine 34917, which RPR's Amendment 1 excluded for RPR's last spare: it held no self-pair
  band that day for `xmb-5090-1` or `rpr-5090-2` (the timing pairs that made those readings VOID and UNTESTED). XFR
  times nothing. It counts route decisions and compares bytes, and no verdict, bar or binding check of its registration
  reads a time, so no verdict here depends on the host's speed. XFR's registration excluded machine 56838 only.
- **Cost:** USD 0.708 actual, against the registration's worst case of USD 3.30, for 2,764 s from launch to the
  launcher's finish (15:18:55Z to 16:04:59Z). The instance was destroyed at 16:04:56Z. The launcher's receipt, its
  teardown proof and its ledger row are only in the receipt store.

## What is here

The files that decide the reading, byte-identical to the box's:

- `xfr_bf16.json` and `xfr_fp32.json`: one record per process. The load's counts, the fixture, the switch's evidence, the
  warm-up's three calls with each guard's reading, the four recorded passes (per layer: the comparisons against G1a, and
  G4 against G2, as changed-row indices; hashes; the logits' and weights' dtypes; the losses as hex; the change's
  dispatch counts), G1a's boundary logits, the replay, and the receipt.
- `verdict.json`: the reducer's output, written on the box.
- `summary.txt` and `outer.log`: the runner's lines, the second with its timestamps and the host facts.
- `forensics.txt`: the GPU, its memory and driver, the PCIe link, the CPU model, memory and disk.
- `constraints.txt`: the install's torch pin.
- `logs/`: the tripwire, the premise, the install (`pip.log`), the clone (empty) and each process's log.
- `registration.json`: the launcher's record, not a box file.

## Checking the verdict

`python bench/xfr/xfr_reduce.py --dir <this directory> --out verdict.json` reads the two records and writes the verdict;
it imports FRL's rule from `bench/frl/frl_reduce.py`, the file the box staged beside it. On Linux it writes the
committed `verdict.json` byte for byte (sha256 `1f330af0e6391c8c937dfe4fe0b4bb085e4c86af5ccc2c7a124b94aa1d830267`), and its
stdout is `summary.txt`'s `XFR_VERDICT` line. That was checked under Python 3.11 (the box's and CI's), 3.12 and 3.13.

- **Python's `sum()` does not move it.** Every `sum()` in the reducer adds integers (counts, lengths), so the compensated
  float `sum()` of Python 3.12 and later cannot change a byte, and the three versions agree.
- **The platform's maths library can.** FRL's exact interval goes through `math.lgamma`, `math.exp` and `math.log1p`. On
  macOS (Python 3.9, 3.12, 3.14 and 3.15 alike) four floats differ in their last digits: the lower ends of P2's `p_interval` and `r_interval` and
  the upper ends of P2_g2's, by under 1e-12 relative. No verdict moves: P2's rule decides on exact rational tails
  (`tail_le_at_bar`, `tail_ge_at_bar`), not on those floats.
- `tests/test_xfr_results.py` runs the re-derivation: byte for byte on Linux, and elsewhere every other value equal and
  those four within 1e-12.

## What is not here

`SHA256SUMS` lists all 36 files: the 35 of the box's directory as it was fetched, and `registration.json`. The 22 that
are not committed are in `STORE-ONLY.sha256`, each at the same sha256:

- **`versions.txt`**, the box's `pip freeze`. Its numpy line carries a conda build path under a home directory, which the
  public tree does not take on a new line. The versions that matter are in every record's `versions` and in the
  tripwire's line.
- **`logs/fetch.log`**, which carries carriage returns from the download's progress output.
- **The run's four marker files**, and the shared driver's `ds_manifest.json`, which lists datasets this lane does not
  read.
- **`data.json`**, the staged data slice, at the registered sha256.
- **Three Python bytecode files** under `__pycache__/`.
- **Eleven staged copies of committed code:** eight with the bytes of their files at `main`'s `6698914a` (and at the
  launch commit), among them FRL's `frl_router.py` and `frl_reduce.py`, and this lane's `xfr_box.py`, `xfr_reduce.py` and
  `xfr_run.sh`, with the bytes of `bench/xfr/` in this tree.

The checkpoint (57 GB) was fetched into the box's cache, outside the fetched directory.

- **No identifiers:** no committed receipt file names an instance, an offer, a host name, an endpoint or the GPU's
  UUID. The records name the box's model cache path under `/root/.cache`. The machine id above is named, as RPR's
  Amendment 1 names it, because that host's history is part of reading this box.
