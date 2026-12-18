# `rdh-5090-2`: lane RDH's reading (VALID; Q1 SAME, Q2 to Q4 FASTER, every arm IN_BAND)

One rented RTX 5090 (32,607 MiB, driver 580.82.09, a PCIe gen 4 x16 link), on an AMD EPYC 7742 host with 256 logical
CPUs and 1,007 GiB of memory (`forensics.txt`, `outer.log`). Vast machine 34351, the host of lane XN3's and lane XNF's
boxes. This is the box lane RDH ([`RDH-PREREG.md`](../../RDH-PREREG.md), #2278) reads, launched on 2026-12-18. The
reading is in [`../../RESULTS-rdh.md`](../../RESULTS-rdh.md).

- **Measured code is released code.** experts4bit-qlora **0.58.1** in `venv-A` (arm A) and **0.59.0** in `venv-N`
  (arms B to E), each the PyPI wheel, with grouped-nf4-gemm 0.51.0 (PyPI wheel), torch 2.8.0+cu128 (the image's),
  transformers 5.18.0 and bitsandbytes 0.50.2 in both (`summary.txt`'s two `RDH_TRIPWIRE` lines; each segment record's
  `versions`).
- **Each release proven by its bytes, before and after the run.** P235's `release_proof.py` passed in each venv after
  the installs and again after the last segment (`release_proof_{A,N}_{pre,post}.jsonl`):
  - 0.58.1: `experts4bit_qlora-0.58.1-py3-none-any.whl`, sha256
    `325fd8727b8191c8e53e45d0bc322720a090d2c5a780fa2f34e7681a9760000a`, 102 files;
  - 0.59.0: `experts4bit_qlora-0.59.0-py3-none-any.whl`, sha256
    `5f5ecf8fd9d7f172188a21881ae871ecbc90a5d4415ff2ba820482e2359b6dba`, 106 files;
  - grouped-nf4-gemm 0.51.0: sha256 `1bf4906dea6e577e60afb434a9431f9750a8ed47e920c9f0e48471b732586d8d`, 49 files, in both.

  The tags, read from the repository on the box (`logs/tags.log`): `v0.58.1` -> `605d21e67958fa94d5e73fc3a95ffcb5c8eae02d`,
  `v0.59.0` -> `40fe40169f7f5a3dd93bbef988fd74c5e4de6bfd`. Provenance (`provenance_{A,N}.json`): every e4b and kernel
  install from PyPI, none editable, from a file, a directory or git.
- **The kit** is launch commit `958f803b3f866842fe308888cfeebd39a71a2371`, the head of the protected branch
  `registration/rdh`: the registration, the kit, `main` at the 0.59.0 release merged in, Amendment 1 (`6928757a`,
  pushed alone) and its driver fix (`958f803b`). The box ran the kit's scripts and installed no package from it.
  `registration.json` is the launcher's record of what the box read: `bench/rdh/RDH-PREREG.md` as `pushed` on
  `registration/rdh` at the launch commit.
- **The id before it:** `rdh-5090-1` was refused on the controller before anything was staged (the driver asked only
  for an annotated tag's peeled line, and `v0.59.0` is lightweight; USD 0.014, nothing installed or measured). Under the
  registration's flicker rule it is consumed and is not an attempt ([`RDH-PREREG-AMENDMENT-1.md`](../../RDH-PREREG-AMENDMENT-1.md)).
  Its receipt is only in the receipt store.
- **Model:** `Qwen/Qwen3-30B-A3B` at revision `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`, experts in NF4 offloaded to
  pinned host memory. Each of the eight segments loaded it in 61.8 to 70.5 s with 48 of 48 MoE layers fast-patched,
  offloaded and on e4b's reentrant checkpoint. In every segment of both releases `enable_fast_train` fused no attention
  module (48 refused), so that count was equal everywhere, as the VOID rule requires. `engines.hybrid_train` was not
  imported in any segment.
- **Process:** eight processes in the registered order `A N N A N A A N`, each a load, P140's adapter snapshot (the same
  hash in all eight), a warm-up, 14 steps of four presentations (steps 2 to 13 timed) and the held-out loss. Times, from
  `outer.log`: the installs from 14:16:49Z, the fetch from 14:17:35Z, segment 1 from 14:27:12Z, the reducer at
  15:02:20Z. Every segment exited 0.
- **Reading:** VALID, with all ten self-pairs inside [0.97, 1.03]. Q1 (B against A) **SAME, IN_BAND**: S_B 0.9932 and
  0.9970. Q2 (C, `moe_group=4`) **FASTER, IN_BAND**: 1.3945 and 1.3945. Q3 (D, `moe_group=4` with route-plan reuse)
  **FASTER, IN_BAND**: 1.5578 and 1.5535. Q4 (E, route-plan reuse) **FASTER, IN_BAND**: 1.2341 and 1.2376.
- **Cost:** USD 1.582 actual, against the registration's worst case of USD 3.82, for 2,818 s from the launcher's start
  to its finish (14:15:31Z to 15:02:28Z). The instance was destroyed at 15:02:28Z. The launcher's receipt, its teardown
  proof, its host facts and its ledger row are only in the receipt store.

## What is here

The files that decide the reading, byte-identical to the box's:

- `seg1.json` to `seg8.json`: each segment's record: its release and the file it imported from, the versions, the
  recipe, the patched, offloaded, checkpointed and fused counts, the load time, the pinned host-to-device ceiling, the
  adapter snapshot's hash, the warm-up (with XMB's split-guard reading at C), every presentation of the speed run (arm,
  position, wall, the four losses as hex, stagings, peak memory, the stash bytes live during it, and in N segments the
  change in `route_plan.STATS` and `XMB_STATS`), the held-out loss and whether `engines.hybrid_train` was imported.
- `release_proof_A_pre.jsonl`, `release_proof_A_post.jsonl`, `release_proof_N_pre.jsonl`, `release_proof_N_post.jsonl`:
  the release proofs, which the reducer reads.
- `provenance_A.json`, `provenance_N.json`, `constraints_A.txt`, `constraints_N.txt` (each venv's torch pin).
- `verdict.json`: the reducer's output, written on the box.
- `summary.txt` and `outer.log`: the runner's lines, the second with its timestamps and the box facts. **The first
  `RDH_VERDICT` line in each, with S of exactly 1.0, 1.4, 1.6 and 1.2, is the reducer's self-test fixture**, printed
  before "rdh_reduce self-test OK (9 cases)". The reading is the last `RDH_VERDICT` line, after "reduce".
- `forensics.txt`: the GPU, its memory and driver, the PCIe link, the CPU model, memory and disk.
- `logs/`: the tags, both tripwires, the installs, the venv builds, the provenance checks, the release proofs (empty on
  success) and each segment's log.
- `registration.json`: the launcher's record, not a box file.

## Checking the verdict

`python bench/rdh/rdh_reduce.py --dir <this directory> --out verdict.json --new-version 0.59.0 --new-wheel-sha256
5f5ecf8fd9d7f172188a21881ae871ecbc90a5d4415ff2ba820482e2359b6dba` reads the segment records and the release proofs and
writes the verdict. On Linux under Python 3.11 (the box's and CI's) it writes the committed `verdict.json` byte for byte
(sha256 `73e710c2f316856d05b8c411c2bf47db9202c444e70fd947ecaf6742a13de218`); `tests/test_rdh_results.py` runs that
re-derivation.

## What is not here

`SHA256SUMS` lists all 62 files: the 61 of the box's directory as it was fetched, and `registration.json`. The 16 that
are not committed are in `STORE-ONLY.sha256`, each at the same sha256:

- **`INSTANCE_ID`**, the instance's id at the provider.
- **`versions.txt`**, both venvs' `pip freeze`. Its numpy lines carry a conda build path under a home directory, which
  the public tree does not take on a new line. The versions that matter are in every segment record and in the
  tripwire lines.
- **`logs/fetch.log`**, which carries carriage returns from the download's progress output.
- **The run's four marker files** (`RDH_RUN_NONCE` and three named by the nonce).
- **`data.json`**, the staged data slice, at the registered sha256 (`summary.txt`'s `RDH_DATA` line).
- **Eight staged copies of committed code:** `p140_box.py` with the bytes of `bench/p140/p140_box.py`, and the seven
  files of `bench/rdh/` the runner stages (`provenance.py`, `rdh_box.py`, `rdh_reduce.py`, `rdh_run.sh`, `rdh_venv.sh`,
  `release_proof.py`, `staged.sha256`), each with the bytes of its file in this tree.

The checkpoint (57 GB) was fetched into the box's cache, outside the fetched directory.

- **No identifiers:** no committed receipt file names an instance, an offer, a host name, an endpoint or the GPU's
  UUID. The records name paths under `/root` on the box. The machine id above is named because XN3's and XNF's boxes
  ran on the same host.
