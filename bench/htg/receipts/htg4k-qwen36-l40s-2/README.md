# `htg4k-qwen36-l40s-2`: lane HTG, Qwen3.6 at 4,096 tokens on an L40S (Amendment 10), P1 to P4 HELD, P5 VOID

One rented L40S (Ada, sm_89; 46,068 MiB, driver 580.178.04, a PCIe link of at most gen 4 x16), with the CPU model,
memory and disk in `forensics.txt`. The run is Amendment 10's box, which takes Amendment 7's `htg4k-qwen36-l40s-1`
reading (Qwen3.6 at 4,096 tokens on an L40S) after that box was refused at the launcher's pre-flight
([Amendment 10](../../HTG-PREREG-AMENDMENT-10.md); the families are [Amendment 7](../../HTG-PREREG-AMENDMENT-7.md)'s),
on [Amendment 5](../../HTG-PREREG-AMENDMENT-5.md)'s 4,096-token fixture ([`HTG-PREREG.md`](../../HTG-PREREG.md),
[Amendment 1](../../HTG-PREREG-AMENDMENT-1.md), #2191), on 2026-12-16.

- **Registered first.** Amendment 10 was pushed on the protected branch `registration/htg-a10` at 17:16:12Z (GitHub's
  record of the branch). The runner's log starts at 17:23:18Z (`outer.log`).
- **Another machine than `htg4k-qwen36-l40s-1`'s,** as Amendment 10 asks: the launcher's receipts record different
  machines.
- **Code:** experts4bit-qlora 0.58.1 at `afe004e0b3be606ac70d5cf12d3847ccb1334e54` and grouped-nf4-gemm 0.51.0 at
  `30adb1bfa76f95f9ce4a4c29734b8f36de907eca`, torch 2.8.0+cu128, transformers 5.18.0. Every receipt records these in its
  `versions` block. `afe004e0` is Amendment 10 on `d7e68dce`, the head of `registration/htg-a10`; its kit is Amendment
  7's. Its package tree, `95f594cf`, is the one `main` had from #2207's merge (`5e3ed7eb`) until #2220. Its `bench/htg/`
  kit differs from the one this pull request brings to `main` only in `htg_run.sh`'s model download, which Amendment 13
  changed after this box ran; the merge brings this commit into `main`'s history.
- **Family:** `qwen36` from the staged `htg_family.env`: `Qwen/Qwen3.6-35B-A3B` at revision
  `995ad96eacd98c81ed38be0c5b274b04031597b0`, 40 layers of 256 experts, top-8, bf16 compute, its NF4 arena baked on the
  box (`outer.log`, `logs/bake.log`). Every receipt records the family, and the reducer checks it against Amendment 7's
  table.
- **Fixture:** 32 sequences of 128 random token ids, seed 1689 (4,096 tokens), from the staged
  `bench/htg/fixture-4k/htg_fixture.env`. Every receipt records it.
- **Registration record:** `registration.json` is the launcher's record of what the box installed. It names
  `bench/htg/HTG-PREREG.md` as `merged` and the package tree above; `scripts/check_premerge_receipts.py` finds both on
  `main`. It does not name Amendment 10, which was only on its branch; this pull request brings that file to `main`
  byte-identical to `afe004e0`'s.
- **Reading:** P1 to P4 HELD, P5 VOID (`htg_verdict.json`, written on the box). All four M4 processes ran out of the
  card's memory (`logs/step_*.log`), so no draw recorded eight losses: `M4: not two draws per arm of 8 losses each`. The
  numbers are in [`../../RESULTS-htg-families.md`](../../RESULTS-htg-families.md).
- **Exit code:** the box ran its reducer and then exited 11 (`HTG done: 4 of 8 measurement receipts`; Amendment 1 lists
  11 as an incomplete run). The driver does not register 11, so it passed 26 to the launcher, which records the run as
  HARNESS_ERROR. That label is the exit code's, not the reading's.
- **Cost:** USD 1.178 actual, against the amendment's worst case of USD 4.10. The launcher's receipt, its teardown proof
  and its ledger row are only in the receipt store.

## What is here

The files that decide the reading, byte-identical to the box's:

- `receipts/`: the six process receipts the box wrote (`htg-proc/1`). `capture_A.json` and `capture_B.json` record the
  captured inputs' hashes. `standalone_{A,B}_{R,T}.json` hold M1 to M3 for one placement and one arm. There is no
  `step_*.json`: no M4 process finished.
- `captures/`: the runner's own copies of the two capture receipts, and the `B` scale arm R found for each placement.
- `htg_verdict.json`: the reducer's output, written on the box.
- `htg_family.env`: the staged family file, which the reducer reads. It is `bench/htg/family-qwen36/htg_family.env` at
  the launch commit, byte for byte. `family.vars` is what the box script read from `htg_family.py`'s table for it, and
  `logs/family.log` that reader's error output (empty).
- `summary.txt` and `outer.log`: one line per finished process, and the same with the runner's timestamps.
- `forensics.txt`: the GPU, its memory and driver, the PCIe link generation and width, the CPU model, memory and disk.
- `logs/`: the tripwire, the install, the bake, the ten processes (the four M4 logs end in the out-of-memory error) and
  the reducer.
- `registration.json`: the launcher's record, not a box file.

## Checking the verdict

`python bench/htg/htg_reduce.py <a copy of this directory>` reads `receipts/` and the staged `htg_family.env`, and
writes `htg_verdict.json`. On these files it writes the committed file byte for byte. The reducer has no output option,
so run it on a copy: it writes into the directory it reads. Without `htg_family.env` it would read the run as
Qwen3-30B-A3B and VOID it.

## What is not here

`SHA256SUMS` lists all 49 files of the box's directory as it was fetched, and `registration.json`. The 18 that are not
committed are in `STORE-ONLY.sha256`, each at the same sha256:

- `versions.txt`, the box's `pip freeze`. Its lines for the image's conda packages carry build paths under a home
  directory, which the public tree does not take on a new line. Every receipt records the four versions above;
  `versions.txt` also reads bitsandbytes 0.50.2, Amendment 1's pin, and triton 3.4.0.
- `logs/fetch_qwen36.log`, which carries carriage returns from the download's progress output.
- the run's four marker files, and the shared driver's `ds_manifest.json`: this lane reads no dataset.
- `__pycache__/htg_family.cpython-311.pyc`, the bytecode the box's Python compiled from the staged `htg_family.py`.
- the eleven staged copies of committed code, the placement file among them. Each is the named file at the launch
  commit, and `tests/test_receipt_sums.py` checks that.

- **No identifiers:** no file here names an instance, an offer, a machine, a host name, an endpoint or the GPU's UUID.
