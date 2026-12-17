# `htg-olmoe-l40s-1`: lane HTG, OLMoE at 1,024 tokens on an L40S (Amendment 15), P1 to P4 HELD, P5 UNTESTED

One rented L40S (Ada, sm_89; 46,068 MiB, driver 580.178.04, a PCIe link of at most gen 4 x16), with the CPU model,
memory and disk in `forensics.txt`. The run is Amendment 15's OLMoE box at 1,024 tokens on Ada
([Amendment 15](../../HTG-PREREG-AMENDMENT-15.md); the families are [Amendment 7](../../HTG-PREREG-AMENDMENT-7.md)'s),
on the registration's 1,024-token fixture ([`HTG-PREREG.md`](../../HTG-PREREG.md),
[Amendment 1](../../HTG-PREREG-AMENDMENT-1.md), #2191), on 2026-12-16.

- **Registered first.** Amendment 15 was pushed on the protected branch `registration/htg-a15` at 19:32:09Z (GitHub's
  record of the branch). The runner's log starts at 19:43:55Z (`outer.log`).
- **Code:** experts4bit-qlora 0.58.1 at `75845a8972ac50484352f069de90d1757925e6cb` and grouped-nf4-gemm 0.51.0 at
  `30adb1bfa76f95f9ce4a4c29734b8f36de907eca`, torch 2.8.0+cu128, transformers 5.18.0. Every receipt records these in its
  `versions` block. `75845a89` is Amendment 15 on `d30f16bd`, the head of `registration/htg-a15`; its kit is Amendment
  13's. Its package tree, `95f594cf`, is the one `main` had from #2207's merge (`5e3ed7eb`) until #2220. Its
  `bench/htg/` tree is the one this pull request brings to `main`.
- **Family:** `olmoe` from the staged `htg_family.env`: `allenai/OLMoE-1B-7B-0924-Instruct` at revision
  `7f1c97f440f06ce36705e4f2b843edb5925f4498`, 16 layers of 64 experts, top-8, bf16 compute, its NF4 arena baked on the
  box (`outer.log`, `logs/bake.log`). Every receipt records the family, and the reducer checks it against Amendment 7's
  table.
- **Fixture:** 8 sequences of 128 random token ids, seed 1689 (1,024 tokens), the registration's. Every receipt records
  it.
- **Download:** on Amendment 13's kit the box installed brotli 1.2.1 and decoded a `br` body through httpx2 2.18.1
  before the fetch (`logs/fetch_deps.log`), and fetched the model on its first attempt (`summary.txt`).
- **Registration record:** `registration.json` is the launcher's record of what the box installed. It names
  `bench/htg/HTG-PREREG.md` as `merged` and the package tree above; `scripts/check_premerge_receipts.py` finds both on
  `main`. It does not name Amendment 15, which was only on its branch; this pull request brings that file to `main`
  byte-identical to `75845a89`'s.
- **Reading:** P1 to P4 HELD, P5 UNTESTED (`htg_verdict.json`, written on the box). P5 is UNTESTED because arm R's own
  two draws differ by more than P5's bar. The numbers are in
  [`../../RESULTS-htg-families.md`](../../RESULTS-htg-families.md).
- **Exit code:** 0, and the launcher reads OK.
- **Cost:** USD 0.29 actual, against the amendment's worst case of USD 4.10. The launcher's receipt, its teardown proof
  and its ledger row are only in the receipt store.

## What is here

The files that decide the reading, byte-identical to the box's:

- `receipts/`: the ten process receipts (`htg-proc/1`). `capture_A.json` and `capture_B.json` record the captured
  inputs' hashes. `standalone_{A,B}_{R,T}.json` hold M1 to M3 for one placement and one arm. `step_{R,T}_{1,2}.json`
  hold M4's draws.
- `captures/`: the runner's own copies of the two capture receipts, and the `B` scale arm R found for each placement.
- `htg_verdict.json`: the reducer's output, written on the box.
- `htg_family.env`: the staged family file, which the reducer reads. It is `bench/htg/family-olmoe/htg_family.env` at
  the launch commit, byte for byte. `family.vars` is what the box script read from `htg_family.py`'s table for it, and
  `logs/family.log` that reader's error output (empty).
- `summary.txt` and `outer.log`: one line per finished process, and the same with the runner's timestamps.
- `forensics.txt`: the GPU, its memory and driver, the PCIe link generation and width, the CPU model, memory and disk.
- `logs/`: the tripwire, the install, the decoder install and check, the bake, the ten processes and the reducer.
- `registration.json`: the launcher's record, not a box file.

## Checking the verdict

`python bench/htg/htg_reduce.py <a copy of this directory>` reads `receipts/` and the staged `htg_family.env`, and
writes `htg_verdict.json`. On these files it writes the committed file byte for byte. The reducer has no output option,
so run it on a copy: it writes into the directory it reads. Without `htg_family.env` it would read the run as
Qwen3-30B-A3B and VOID it.

## What is not here

`SHA256SUMS` lists all 54 files of the box's directory as it was fetched, and `registration.json`. The 18 that are not
committed are in `STORE-ONLY.sha256`, each at the same sha256:

- `versions.txt`, the box's `pip freeze`. Its lines for the image's conda packages carry build paths under a home
  directory, which the public tree does not take on a new line. Every receipt records the four versions above;
  `versions.txt` also reads bitsandbytes 0.50.2, Amendment 1's pin, and triton 3.4.0, and brotli 1.2.1, since the box
  writes it after the decoder install.
- `logs/fetch_olmoe.log`, which carries carriage returns from the download's progress output.
- the run's four marker files, and the shared driver's `ds_manifest.json`: this lane reads no dataset.
- `__pycache__/htg_family.cpython-311.pyc`, the bytecode the box's Python compiled from the staged `htg_family.py`.
- the ten staged copies of committed code, the placement file among them. Each is the named file at the launch commit,
  and `tests/test_receipt_sums.py` checks that.

- **No identifiers:** no file here names an instance, an offer, a machine, a host name, an endpoint or the GPU's UUID.
