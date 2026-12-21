# `mrp-5090-1`: lane MRP's first box, VALID, Q1, Q2, Q1d and Q2d UNTESTED (self-pairs), P1 and P3 HELD

One rented RTX 5090 (32,607 MiB, compute capability 12.0, driver 595.91.07, a PCIe link of gen 5 x16), on an Intel Core
Ultra 9 285K host with 24 logical CPUs visible (24 cores, a CPU quota of 23.04, torch's intra-op threads 24) and 188.1 GiB
of `MemTotal` under a cgroup limit of 180.6 GiB (`host.json`, `host_facts.json` and `forensics.txt`). It is lane MRP's
first box ([`MRP-PREREG.md`](../../MRP-PREREG.md) with Amendment 1, #2314), launched on 2026-12-21. Its speed questions
read UNTESTED (self-pairs), for which the registration names a spare id: the reading is the spare,
[`mrp-5090-2`](../mrp-5090-2/README.md). The lane's reading is in [`../../RESULTS-mrp.md`](../../RESULTS-mrp.md), which
shows this box's numbers without scoring them.

- **Code:** experts4bit-qlora 0.60.0 at `af48aa9e2ddbc6bdd2f773726b964f0a749a2296` (the head of `registration/mrp`: the
  registration, the change of #2315 merged in, Amendment 1 and the kit, on `main` at `88e2d6267`), grouped-nf4-gemm
  0.52.0 at `5216f9fb2b9ebf3d0d26c0e5ed2151172e7dad5d`, torch 2.8.0+cu128, transformers 5.18.0, bitsandbytes 0.50.2,
  huggingface_hub 1.33.0 and fastapi 0.168.4 (`versions.json`, and the tripwire line in `summary.txt`). The premise
  passed 58 of 58, none skipped (`premise.json`, `logs/premise.log`).
- **Package:** the launch commit's package tree is `38b158a972dcd2d2c6982ec18da8c70c769a6b50`, as for `mrp-5090-2`.
- **Registration record:** `registration.json` is the launcher's record of what the box read and installed. It names
  `bench/mrp/MRP-PREREG.md` as `pushed` on `registration/mrp`, along with the launch commit and its package tree.
- **Owner line and launch:** the owner line is on #2314 at 2026-12-20T17:22:14Z. The launcher started at 16:12:02Z.
- **Model and placement:** as `mrp-5090-2`'s: the same revision, the same arena index (sha256 `aca4d32b...`, baked on the
  box in 80 s) and the same placement manifest (sha256 `6cded4d8...`).
- **The process:** one process and one load ran the placement, the 30 validations, the 360 timed requests and the
  profiled pass. It exited 0 (`summary.txt`). Times, from `outer.log` and `phases.jsonl`: the install from 16:14:35Z; the
  fetch from 16:15:37Z; the bake from 16:17:26Z; the box from 16:18:48Z to 16:35:24Z.
- **Reading:** VALID; **Q1, Q2, Q1d and Q2d UNTESTED (self-pairs)**: in each question at least one self-pair fell outside
  its band (in D0, `serial`'s in case `A` read 1.1819 and `stock`'s in case `B` 0.8963). **P1 HELD** (240 staged timed
  requests and 20 staged validations) and **P3 HELD** (at most 86,348,800 B over `stock`).
- **Cost:** USD 0.857 actual, against the registration's worst case of USD 3.40 a box, from launch to the launcher's
  finish (16:12:02Z to 16:36:19Z). The instance was destroyed at the finish. The launcher's receipt, its teardown proof
  and its ledger row are only in the receipt store.

## What is here

The same files as [`mrp-5090-2`'s](../mrp-5090-2/README.md#what-is-here), byte-identical to this box's: `setup.json`,
`validation.json`, `timed.json`, `profile.json`, `host.json`, `premise.json`, `versions.json`, `verdict.json`,
`placement.json`, `summary.txt`, `host_facts.json`, `host_facts_end.json`, `phases.jsonl`, `constraints.txt`, `logs/`,
`forensics.txt`, `outer.log`, and the launcher's `registration.json`.

## Checking the verdict

`python bench/mrp/mrp_reduce.py --dir <this directory> --out <elsewhere>/verdict.json` reads the setup, validation,
timed, profile, host, versions and premise records and writes the verdict.

- It writes the committed file byte for byte (sha256
  `9eaa8f284ad15c4660bc5e4fd5089d192dcdb961b0a3e1f74d6ca12ff01714d9`), and its stdout is `summary.txt`'s `MRP_VERDICT`
  line.
- **Line endings:** it writes in text mode, so on Windows the output has CRLF line endings.
- **The test:** `tests/test_mrp_results.py` runs the re-derivation.

## What is not here

`SHA256SUMS` lists all 44 files: the 43 of the box's directory as it was fetched, and the launcher's
`registration.json`. The 18 that are not committed are in `STORE-ONLY.sha256`, each at the same sha256, for the reasons
`mrp-5090-2`'s README gives: `versions.txt` (a conda build path under a home directory), `logs/fetch.log` (carriage
returns), the run's four marker files, `ds_manifest.json` (a data slice this lane never reads), and ten staged copies of
kit files with Python's bytecode cache of `host_facts.py` (each staged copy with the bytes of its file in this tree at
the launch commit).

The model checkpoint and the arena were never in the fetched directory.

- **No identifiers:** no committed file here names an instance, an offer, a machine, a host name, an address or the
  GPU's UUID.
