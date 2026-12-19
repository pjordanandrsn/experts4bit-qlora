# `rdf-5090-r1`: lane RDF's reading (VALID; Q1 SAME, Q2 to Q4 FASTER; Q5 SMALLER for every lever)

One rented RTX 5090 (32,607 MiB, driver 595.99.02, a PCIe gen 5 x16 link), on an Intel Xeon 676X host with 64 logical
CPUs and 754 GiB of memory (`forensics.txt`, `outer.log`). Its CPU loop read 40.49 before the install and 41.57 after
the segments (`cpu_loop.json`, `cpu_loop_post.json`). This is the box lane RDF ([`RDF-PREREG.md`](../../RDF-PREREG.md),
#2302) reads, launched on 2026-12-19. The reading is in [`../../RESULTS-rdf.md`](../../RESULTS-rdf.md).

- **Measured code is released code.** experts4bit-qlora **0.58.1** in `venv-A` (arm A) and **0.59.0** in `venv-N`
  (arms B to E), each the PyPI wheel, with grouped-nf4-gemm 0.51.0, torch 2.8.0+cu128 (the image's), transformers
  5.18.0 and bitsandbytes 0.50.2 in both (`summary.txt`'s two `RDH_TRIPWIRE` lines; each segment record's
  `versions`).
- **Each release proven by its bytes, before and after the run** (`release_proof_{A,N}_{pre,post}.jsonl`): 0.58.1's
  wheel sha256 `325fd8727b8191c8e53e45d0bc322720a090d2c5a780fa2f34e7681a9760000a`, 0.59.0's
  `5f5ecf8fd9d7f172188a21881ae871ecbc90a5d4415ff2ba820482e2359b6dba`. The tags, read on the box (`logs/tags.log`):
  `v0.58.1` -> `605d21e67958fa94d5e73fc3a95ffcb5c8eae02d`, `v0.59.0` -> `40fe40169f7f5a3dd93bbef988fd74c5e4de6bfd`.
- **The kit** is launch commit `1c11507d8a46aa46818e8d9ffbc224efcc0be79c`, the head of the protected branch
  `registration/rdf`: the registration, both amendments (each pushed alone), the kit, and `main` at `7e688387` merged in.
  The box ran RDH's box and reducer through RDF's wrapper, runner and reducer, and installed no package from the kit.
  `registration.json` is the launcher's record of what the box read: `bench/rdf/RDF-PREREG.md` as `pushed` on
  `registration/rdf` at the launch commit.
- **The ids before it:** one launch was refused at the provider before any instance existed (USD 0, no id used);
  `rdf-5090-1` was refused by the CPU floor (17.48, exit 33) before any install (USD 0.009). Neither is a strike, and
  neither receipt is here; both are in the receipt store.
- **Model:** `Qwen/Qwen3-30B-A3B` at revision `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`, experts in NF4 offloaded to
  pinned host memory. Each segment loaded it in 25.1 to 30.7 s with 48 of 48 MoE layers fast-patched, offloaded and on
  e4b's reentrant checkpoint; `enable_fast_train` fused no attention module in any segment (48 refused).
- **Process:** eight processes in the registered order `A N N A N A A N`. Times, from `outer.log`: the installs from
  00:36:44Z, the fetch from 00:37:10Z, segment 1 from 00:41:27Z, the reducer at 00:59:24Z. Every segment exited 0.
- **Reading:** VALID, all ten self-pairs inside [0.97, 1.03]. Q1 **SAME, IN_BAND** (1.0023, 0.9973); Q2 **FASTER,
  IN_BAND** (1.3130, 1.3004); Q3 **FASTER, BELOW** (1.3324, 1.3176); Q4 **FASTER, IN_BAND** (1.0584, 1.0496). Q5
  against RDH's host: B **SAME**, C, D and E **SMALLER**.
- **Cost:** USD 1.454 actual, against the registration's worst case of USD 3.945, for 1,468 s from the launcher's start
  to its finish (00:35:24Z to 00:59:52Z). The launcher's receipt, its teardown proof, its host facts and its ledger row
  are only in the receipt store.

## What is here

The files that decide the reading, byte-identical to the box's:

- `seg1.json` to `seg8.json`: each segment's record (RDH's box's).
- `seg1_rss.json` to `seg8_rss.json`: each segment's resident memory when it ended (`rdf_seg.py`; Amendment 1), and
  `seg1_rss_peak.json` to `seg8_rss_peak.json`: the out-of-process sampler's largest sample, every 5 s (Amendment 2).
  REPORTING; no rule reads them.
- `cpu_loop.json` (the floor's reading, which the reducer reads) and `cpu_loop_post.json` (REPORTING).
- `release_proof_A_pre.jsonl`, `release_proof_A_post.jsonl`, `release_proof_N_pre.jsonl`, `release_proof_N_post.jsonl`,
  `provenance_A.json`, `provenance_N.json`, `constraints_A.txt`, `constraints_N.txt`.
- `verdict.json`: the reducer's output, written on the box.
- `summary.txt` and `outer.log`: the runner's lines. **The `RDH_VERDICT` line (S of exactly 1.0, 1.4, 1.6 and 1.2) and
  the first `RDF_VERDICT` line (1.0, 1.3211, 1.4168 and 1.0809) are the two reducers' self-test fixtures.** The reading
  is the last `RDF_VERDICT` line, after "reduce".
- `forensics.txt`: the GPU, its driver, the PCIe link, the CPU model, memory and disk.
- `logs/`: the tags, both tripwires, the installs, the venv builds, the provenance checks, the release proofs, the CPU
  loop's two logs, each segment's log and each sampler's log.
- `registration.json`: the launcher's record, not a box file.

## Checking the verdict

`python bench/rdf/rdf_reduce.py --dir <this directory> --out verdict.json --new-version 0.59.0 --new-wheel-sha256
5f5ecf8fd9d7f172188a21881ae871ecbc90a5d4415ff2ba820482e2359b6dba` writes the committed `verdict.json` byte for byte on
Linux under Python 3.11 (sha256 `c5e49f56dd934c418e3b569456455ec8e94dfe41185f6113f5cf32da2f90ffb1`);
`tests/test_rdf_results.py` runs that re-derivation.

## What is not here

`SHA256SUMS` lists all 94 files: the 93 of the box's directory as it was fetched, and `registration.json`. The 20 that
are not committed are in `STORE-ONLY.sha256`, each at the same sha256:

- **`INSTANCE_ID`**, the instance's id at the provider.
- **`versions.txt`**, both venvs' `pip freeze` (its numpy lines carry a build path under a home directory).
- **`logs/fetch.log`**, which carries carriage returns from the download's progress output.
- **The run's four marker files** (`RDF_RUN_NONCE` and three named by the nonce).
- **`data.json`**, the staged data slice, at the registered sha256 (`summary.txt`'s `RDF_DATA` line).
- **Twelve staged copies of committed code**, each with the bytes of its file in this tree: `p140_box.py`,
  `host_facts.py`, RDH's `provenance.py`, `rdh_box.py`, `rdh_reduce.py`, `rdh_venv.sh` and `release_proof.py`, and
  RDF's `rdf_reduce.py`, `rdf_rss_sampler.py`, `rdf_run.sh`, `rdf_seg.py` and `staged.sha256`.

- **No identifiers:** no committed receipt file names an instance, an offer, a host name, an endpoint or the GPU's
  UUID. The records name paths under `/root` on the box.
