# `htg4k-mixtral-h100nvl-5`: lane HTG, Mixtral at 4,096 tokens on an H100 NVL (Amendment 13), P1 to P4 HELD, P5 FALSIFIED

One rented H100 NVL (Hopper, sm_90; 95,830 MiB, driver 595.112.07, a PCIe link of at most gen 5 x16), with the CPU
model, memory and disk in `forensics.txt`. The run is Amendment 13's box, which takes Amendment 7's
`htg4k-mixtral-h100nvl-1` reading (Mixtral at 4,096 tokens on an H100 NVL) on the kit with the download fix
([Amendment 13](../../HTG-PREREG-AMENDMENT-13.md); the families are [Amendment 7](../../HTG-PREREG-AMENDMENT-7.md)'s),
on [Amendment 5](../../HTG-PREREG-AMENDMENT-5.md)'s 4,096-token fixture ([`HTG-PREREG.md`](../../HTG-PREREG.md),
[Amendment 1](../../HTG-PREREG-AMENDMENT-1.md), #2191), on 2026-12-16.

- **Registered first.** Amendment 13 was pushed alone on the protected branch `registration/htg-a13` at 18:45:32Z, and
  its kit change at 18:55:42Z (GitHub's record of the branch). The runner's log starts at 18:58:36Z (`outer.log`).
- **Another machine than those of `-1`, `-2` and `-3`,** as Amendment 13 asks: the launcher's receipts record four
  different machines.
- **Code:** experts4bit-qlora 0.58.1 at `ac6ad7b2a3a1bb66c74de1539e3097e4b7876c1e` and grouped-nf4-gemm 0.51.0 at
  `30adb1bfa76f95f9ce4a4c29734b8f36de907eca`, torch 2.8.0+cu128, transformers 5.18.0. Every receipt records these in its
  `versions` block. `ac6ad7b2` is the head of `registration/htg-a13`: Amendment 13 (`09f3d678`) on `f45dace4`, then its
  change to `htg_run.sh`'s model download. Its package tree, `95f594cf`, is the one `main` had from #2207's merge
  (`5e3ed7eb`) until #2220. Its `bench/htg/` kit is byte-identical to the one this pull request brings to `main`, which
  adds only the later amendments' files.
- **Family:** `mixtral` from the staged `htg_family.env`: `mistralai/Mixtral-8x7B-Instruct-v0.1` at revision
  `eba92302a2861cdc0098cc54bc9f17cb2c47eb61`, 32 layers of 8 experts, top-2, bf16 compute, its NF4 arena baked on the
  box (`outer.log`, `logs/bake.log`). Every receipt records the family, and the reducer checks it against Amendment 7's
  table.
- **Fixture:** 32 sequences of 128 random token ids, seed 1689 (4,096 tokens), from the staged
  `bench/htg/fixture-4k/htg_fixture.env`. Every receipt records it.
- **Download:** on Amendment 13's kit the box installed brotli 1.2.1 and decoded a `br` body through httpx2 2.18.1
  before the fetch (`logs/fetch_deps.log`), and fetched the model on its first attempt (`summary.txt`).
- **Registration record:** `registration.json` is the launcher's record of what the box installed. It names
  `bench/htg/HTG-PREREG.md` as `merged` and the package tree above; `scripts/check_premerge_receipts.py` finds both on
  `main`. It does not name Amendment 13, which was only on its branch; this pull request brings that file to `main`
  byte-identical to `ac6ad7b2`'s.
- **Reading:** P1 to P4 HELD, P5 FALSIFIED (`htg_verdict.json`, written on the box). P5 is FALSIFIED: each arm repeats
  its own eight losses exactly, and arm T's loss leaves arm R's by more than the 0.01 bar. The numbers are in
  [`../../RESULTS-htg-families.md`](../../RESULTS-htg-families.md).
- **Exit code:** 0, and the launcher reads OK.
- **Cost:** USD 2.955 actual, against the amendment's worst case of USD 10.75. The launcher's receipt, its teardown
  proof and its ledger row are only in the receipt store.

## What is here

The files that decide the reading, byte-identical to the box's:

- `receipts/`: the ten process receipts (`htg-proc/1`). `capture_A.json` and `capture_B.json` record the captured
  inputs' hashes. `standalone_{A,B}_{R,T}.json` hold M1 to M3 for one placement and one arm. `step_{R,T}_{1,2}.json`
  hold M4's draws.
- `captures/`: the runner's own copies of the two capture receipts, and the `B` scale arm R found for each placement.
- `htg_verdict.json`: the reducer's output, written on the box.
- `htg_family.env`: the staged family file, which the reducer reads. It is `bench/htg/family-mixtral/htg_family.env` at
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

`SHA256SUMS` lists all 55 files of the box's directory as it was fetched, and `registration.json`. The 19 that are not
committed are in `STORE-ONLY.sha256`, each at the same sha256:

- `versions.txt`, the box's `pip freeze`. Its lines for the image's conda packages carry build paths under a home
  directory, which the public tree does not take on a new line. Every receipt records the four versions above;
  `versions.txt` also reads bitsandbytes 0.50.2, Amendment 1's pin, and triton 3.4.0, and brotli 1.2.1, since the box
  writes it after the decoder install.
- `logs/fetch_mixtral.log`, which carries carriage returns from the download's progress output.
- the run's four marker files, and the shared driver's `ds_manifest.json`: this lane reads no dataset.
- `__pycache__/htg_family.cpython-311.pyc`, the bytecode the box's Python compiled from the staged `htg_family.py`.
- the eleven staged copies of committed code, the placement file among them. Each is the named file at the launch
  commit, and `tests/test_receipt_sums.py` checks that.

- **No identifiers:** no file here names an instance, an offer, a machine, a host name, an endpoint or the GPU's UUID.
