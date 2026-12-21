# `mrp-5090-2`: lane MRP on Qwen3-30B-A3B, VALID, Q1, Q2, Q1d and Q2d LICENSED, P1 and P3 HELD

One rented RTX 5090 (32,607 MiB, compute capability 12.0, driver 615.71.09, a PCIe link of gen 4 x16), on an AMD Ryzen
Threadripper 3960X host with 48 logical CPUs visible (24 cores, a CPU quota of 23.04, torch's intra-op threads 24) and
251.6 GiB of `MemTotal` under a cgroup limit of 170.8 GiB (`host.json`, `host_facts.json` and `forensics.txt`). It is the
reading of lane MRP ([`MRP-PREREG.md`](../../MRP-PREREG.md) with Amendment 1, #2314), launched on 2026-12-21, the lane's
spare after [`mrp-5090-1`](../mrp-5090-1/README.md) read its speed questions UNTESTED (self-pairs). The lane's reading is
in [`../../RESULTS-mrp.md`](../../RESULTS-mrp.md).

- **Code:** experts4bit-qlora 0.60.0 at `af48aa9e2ddbc6bdd2f773726b964f0a749a2296` (the head of `registration/mrp`: the
  registration, the change of #2315 merged in, Amendment 1 and the kit, on `main` at `88e2d6267`), grouped-nf4-gemm
  0.52.0 at `5216f9fb2b9ebf3d0d26c0e5ed2151172e7dad5d`, torch 2.8.0+cu128, transformers 5.18.0, bitsandbytes 0.50.2,
  huggingface_hub 1.33.0 and fastapi 0.168.4 (`versions.json`, and the tripwire line in `summary.txt`). The premise
  (`tests/test_dram_staging.py`, `tests/test_dispatch_diet.py`, `tests/test_serve_hybrid_compose.py`) passed 58 of 58,
  none skipped (`premise.json`, `logs/premise.log`).
- **Package:** the launch commit's package tree is `38b158a972dcd2d2c6982ec18da8c70c769a6b50`: the change's
  (`engines/dram_staging.py` and its hooks) on `main` at `88e2d6267`.
- **Registration record:** `registration.json` is the launcher's record of what the box read and installed. It names
  `bench/mrp/MRP-PREREG.md` as `pushed` on `registration/mrp`, along with the launch commit and its package tree.
- **Owner line and launch:** the owner line naming the lane's box class and ceiling is on #2314 at
  2026-12-20T17:22:14Z. The launcher started at 16:37:15Z.
- **Model and placement:** `Qwen/Qwen3-30B-A3B` at revision `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`, its NF4 arena
  baked on the box (6,144 rows, 16.3 GB, in 75 s; index sha256 `aca4d32b...`), 48 of 48 layers in the hybrid tier, each
  with 96 experts in VRAM and 32 in DRAM by the registered draw (manifest sha256 `6cded4d8...`, `placement.json`).
- **The process:** one process and one load ran the placement, the 30 validations, the 360 timed requests (five cases,
  12 rounds, two blocks, three arms) and the profiled pass. It exited 0 (`summary.txt`). Times, from `outer.log` and
  `phases.jsonl`: the install from 16:39:15Z; the fetch from 16:40:43Z; the bake from 16:53:25Z; the box from 16:54:44Z
  to 17:01:49Z.
- **Reading:** VALID; **Q1 LICENSED** (`serial` over `early` 1.2197 and 1.2176 against the bar 1.05), **Q2 LICENSED**
  (`stock` over `serial` 1.9955 and 2.0042 against 1.10), **Q1d and Q2d LICENSED** (1.2268 / 1.2286 and 2.0323 /
  2.0005), every self-pair inside its band; **P1 HELD** (240 staged timed requests and 20 staged validations), **P3
  HELD** (at most 86,040,576 B over `stock`).
- **Cost:** USD 0.454 actual, against the registration's worst case of USD 3.40 a box, from launch to the launcher's
  finish (16:37:15Z to 17:02:57Z). The instance was destroyed at the finish. The launcher's receipt, its teardown proof
  and its ledger row are only in the receipt store.

## What is here

The files that decide the reading, byte-identical to the box's:

- `setup.json`: the cases, the versions, the environment, the load, the placement and its binding checks per tier.
- `validation.json`: the 30 validations: per case, block and arm, the routing (sha256 and per-call DRAM counts), the four
  logits' sha256 and tokens, the binding checks before and after, the staging counters and the peak.
- `timed.json`: the 360 timed requests: per request the round, block, arm and position, the binding checks, the wall, the
  allocated peak, the first token, the last logits' sha256 and the staging counters.
- `profile.json`: the profiled pass (case `A`, D0, one request per arm): every host-to-device copy, the side stream's
  overlap, the small uploads' waits, the gathers' host times (the traces themselves were parsed on the box and deleted).
- `host.json`: the CPU loop, cores, threads, `/proc/self/status` after the load and at the end, `nvidia-smi`'s card,
  driver and link, the versions.
- `premise.json` and `versions.json`: the premise's count and the pinned versions, as the reducer reads them.
- `verdict.json`: the reducer's output, written on the box.
- `placement.json`: the placement manifest.
- `summary.txt`: the runner's summary, with one line per phase and the verdict line.
- `host_facts.json` and `host_facts_end.json`: `bench/common/host_facts.py` at the start and the end.
- `phases.jsonl`: the phase stamps.
- `constraints.txt`: the pin the install held torch to.
- `logs/`: the clone (empty), the install, the torch pin, the tripwire, the premise, the host facts, the bake and the box's
  run.
- `forensics.txt`: the card, the CPU, the memory and the disk, as the runner recorded them.
- `outer.log`: the runner's own log, from the floors to the verdict.
- `registration.json`: the launcher's record, not a box file.

## Checking the verdict

`python bench/mrp/mrp_reduce.py --dir <this directory> --out <elsewhere>/verdict.json` reads the setup, validation,
timed, profile, host, versions and premise records and writes the verdict.

- It writes the committed file byte for byte (sha256
  `8d9b543feb3f016ad7a81a5226f62dcad17a1cec0c24ece203f417b86b1c924b`), and its stdout is `summary.txt`'s `MRP_VERDICT`
  line.
- **Line endings:** it writes in text mode, so on Windows the output has CRLF line endings.
- **The test:** `tests/test_mrp_results.py` runs the re-derivation.

## What is not here

`SHA256SUMS` lists all 44 files: the 43 of the box's directory as it was fetched, and the launcher's
`registration.json`. The 18 that are not committed are in `STORE-ONLY.sha256`, each at the same sha256:

- **`versions.txt`**, the box's `pip freeze`. Its numpy line carries a conda build path under a home directory, which the
  public tree does not take on a new line. The versions that matter are in `versions.json`, every record's `versions`
  and the tripwire's line.
- **`logs/fetch.log`**, which carries carriage returns from the download's progress output.
- **The run's four marker files.**
- **`ds_manifest.json`**, the manifest of a data slice the shared runner stages and this lane never reads (the box's
  `data/` directory was empty).
- **Ten staged copies of kit files**, each with the bytes of its file in this tree at the launch commit: `mrp_box.py`,
  `mrp_reduce.py` and `mrp_run.sh` (`bench/mrp/`), `host_facts.py` and `phases.sh` (`bench/common/`), `tc1_arm.py`,
  `tc1_reduce.py` and `tc1_run.sh` (`bench/tc1/`), `tp4_alpaca.py` (`bench/tp4/`) and `n9_datasets.py`
  (`bench/h2h-20260906/tp2/`), and Python's bytecode cache of `host_facts.py`.

The model checkpoint and the arena were never in the fetched directory.

- **No identifiers:** no committed file here names an instance, an offer, a machine, a host name, an address or the
  GPU's UUID.
