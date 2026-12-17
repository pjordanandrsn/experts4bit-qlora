# `rpf-olmoe-5090-1`: lane RPF on OLMoE-1B-7B-Instruct, VALID, P1/P4/P5 HELD, P2 UNTESTED

One rented RTX 5090 (32,607 MiB, compute capability 12.0, driver 595.91.07, a PCIe link of gen 4 x16, pinned H2D ceiling
23.23 GB/s), on an AMD EPYC 7K62 host with 96 logical CPUs visible (a CPU quota of 23.04) and 503 GiB of memory
(`logs/run.log`, the launcher's host probe and the store-only `forensics.txt`). It is lane RPF's first OLMoE reading
([`RPF-PREREG.md`](../../RPF-PREREG.md), [Amendment 1](../../RPF-PREREG-AMENDMENT-1.md),
[Amendment 2](../../RPF-PREREG-AMENDMENT-2.md), #2258), launched on 2026-12-17. The lane's reading, with both OLMoE
boxes side by side, is in [`../../RESULTS-rpf.md`](../../RESULTS-rpf.md).

- **Code:** experts4bit-qlora 0.58.1 at `d46bf20c9ce402f7a6caefb00ca66e244ff840ab` (the head of `registration/rpf`),
  grouped-nf4-gemm 0.51.0 at `30adb1bfa76f95f9ce4a4c29734b8f36de907eca`, torch 2.8.0+cu128, transformers 5.18.0,
  bitsandbytes 0.50.2 and huggingface_hub 1.33.0 (`versions.txt`, and each record's `versions`). The premise (the
  route-plan, layer-major and offload test files and `tests/test_rpf_families.py`, at the launch commit) passed with 102
  of 102 and none skipped (`logs/premise.log`).
- **Package:** the launch commit's package tree is `47e45d012629bdf001bd272866391ec408603b16`, `main`'s. The lane head
  adds only the registration, its two amendments and the kit under `bench/rpf/` and `tests/`.
- **Registration record:** `registration.json` is the launcher's record of what the box read and installed. It names
  `bench/rpf/RPF-PREREG.md` as `pushed` on `registration/rpf`, along with the launch commit and its package tree.
- **Owner line and launch:** the owner line naming this box is on #2258 at 15:19:41Z. The launcher started at 15:19:59Z.
- **Model and data:** `allenai/OLMoE-1B-7B-0924-Instruct` at revision `7f1c97f440f06ce36705e4f2b843edb5925f4498`, its
  experts quantized to NF4 on the box and offloaded to pinned host memory, 16 of 16 MoE layers fast-patched, offloaded
  and routed through e4b's reentrant checkpoint (loaded in 14.2 s); alpaca `train[:400]` at the registered sha256
  `68e3d31c...`.
- **The process:** one process and one load ran the untimed warm-up, the layer-major sync census, the four speed arms
  (`L_off_a`, `L_on_a`, `L_on_b`, `L_off_b`; 2 warm and 32 timed steps each) and the four-arm identity probe under e4b's
  deterministic mode. It exited 0 (`summary.txt`). Times, from the store-only `outer.log`:
  - the install from 15:21:27Z;
  - the fetch from 15:25:20Z;
  - the run from 15:28:16Z;
  - the reducer at 15:31:36Z.
- **Reading:** VALID; P1 HELD; **P2 UNTESTED**, the `off` self-pair 1.0573 outside [0.97, 1.03] (the `on` self-pair
  1.0058; S 1.1863, Δ 152.38 ms); P4 HELD, 5.53 and 0.00 MiB; P5 HELD; P6 64 against 63; P7 0.0129, outside 0.01.
- **Cost:** USD 0.189 actual, against the registration's worst case of USD 2.40, for 763 s from launch to the launcher's
  finish (15:19:59Z to 15:32:42Z). The instance was destroyed at the finish. The launcher's receipt, its teardown proof
  and its ledger row are only in the receipt store.

## What is here

The files that decide the reading, byte-identical to the box's:

- `arm_<tag>.json`, the four speed arms. Each holds:
  - the arm's loop, mode and recipe, the versions, the start memory and the snapshot's hash;
  - per step: the wall, every micro-batch's loss and its float hex, the stagings, the peak and the plan counters'
    change, plus the gradient fingerprint at steps 0 and 1;
  - the summary (the 32 timed walls, their median, the stagings and the peak), the index ring's counters before and
    after, the final adapters' fingerprint and the held-out loss.
- `probe_<tag>.json`, the four probe arms: per step the losses' hex, the gradient fingerprint and the plan counters,
  and the final adapters' fingerprint.
- `census.json`: the flagged synchronising calls and the plan counters for one layer-major step per mode, the warm-up's
  stagings, and the versions.
- `verdict.json`: the reducer's output, written on the box.
- `summary.txt`: the runner's summary, with one line per arm and the verdict line.
- `versions.txt` and `constraints.txt`: the installed stack, and the pin the install held torch to.
- `logs/`: the clone (empty), the two installs, the premise and the run.
- `registration.json`: the launcher's record, not a box file.

## Checking the verdict

`python bench/rpf/rpf_reduce.py --family olmoe --dir <this directory> --out <elsewhere>/verdict.json --e4b-sha d46bf20c9ce402f7a6caefb00ca66e244ff840ab`
reads the arm, probe and census records and writes the verdict. It is the runner's own invocation.

- It writes the committed file byte for byte (sha256
  `0c1afdaf18f1418a665e1241be330277c001a09e8dfb391255f948cec5867077`), and its stdout is `summary.txt`'s `RPF_VERDICT`
  line. Checked under Python 3.11 on Linux and Python 3.15 on macOS.
- The reducer's float `sum()` calls are P7's two, each over two held-out losses, which Python 3.12's compensated
  `sum()` rounds as 3.11's left-to-right one does.
- **Line endings:** it writes in text mode, so on Windows the output has CRLF line endings.
- **The test:** `tests/test_rpf_results.py` runs the re-derivation.

## What is not here

`SHA256SUMS` lists all 33 files: the 32 of the box's directory as it was fetched, and the launcher's
`registration.json`. The 14 that are not committed are in `STORE-ONLY.sha256`, each at the same sha256:

- **`INSTANCE_ID`**, the provider's id for the rental.
- **`forensics.txt`**, whose nvidia-smi line carries the GPU's UUID, and **`outer.log`**, which repeats it.
- **`logs/fetch.log`**, which carries carriage returns from the download's progress output.
- **The run's four marker files.**
- **`data.json`**, the staged data slice, at the registered sha256.
- **Five staged copies of this lane's kit:** `rpf_box.py`, `rpf_reduce.py`, `rpf_run.sh`, `rpf_tiny.py` and
  `staged.sha256`, each with the bytes of its file in `bench/rpf/`.

The model checkpoint was never in the fetched directory.

- **No identifiers:** no committed file here names an instance, an offer, a machine, a host name, an address or the
  GPU's UUID.
  The records name the box's model cache path under `/root/.cache`.
