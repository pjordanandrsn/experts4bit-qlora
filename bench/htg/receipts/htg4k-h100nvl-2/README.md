# `htg4k-h100nvl-2`: lane HTG at 4,096 tokens on an H100 NVL, on the CPU fix (Amendment 6), P1 to P5 all HELD

One rented H100 NVL (Hopper, sm_90; 95,830 MiB, driver 570.133.07, a PCIe link of at most gen 5 x16), with the CPU
model, memory and disk in `forensics.txt`. The run is [Amendment 6](../../HTG-PREREG-AMENDMENT-6.md)'s re-ask of
[Amendment 5](../../HTG-PREREG-AMENDMENT-5.md)'s H100 NVL box, on the code that holds #2207's fix
([`HTG-PREREG.md`](../../HTG-PREREG.md), [Amendment 1](../../HTG-PREREG-AMENDMENT-1.md), #2191), on 2026-12-16.

- **Registered first.** The protected branch `registration/htg-a6` was created at 15:09:23Z holding Amendment 6 alone,
  and the merge of #2207's fix into it was pushed at 15:12:24Z (GitHub's record of the branch). The runner's log
  starts at 15:14:45Z (`outer.log`).
- **Code:** experts4bit-qlora 0.58.1 at `108160b3ad793aeef56075127a890c9b227686c3` and grouped-nf4-gemm 0.51.0 at
  `30adb1bfa76f95f9ce4a4c29734b8f36de907eca`, torch 2.8.0+cu128, transformers 5.18.0. Every receipt records these in
  its `versions` block. `108160b3` is Amendment 5's harness with #2207 merged in. Its package tree, `95f594cf`, is
  `main`'s from #2207's merge (`5e3ed7eb`) on, and its `bench/htg/` kit is byte-identical to `main`'s at #2212's
  merge (`225170bf`).
- **Fixture:** 32 sequences of 128 random token ids, seed 1689 (4,096 tokens), from the staged
  `bench/htg/fixture-4k/htg_fixture.env`. Every receipt records it.
- **Model:** `Qwen/Qwen3-30B-A3B` at revision `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`, bf16 compute, its NF4 arena
  baked on the box (`outer.log`, `logs/bake.log`).
- **Registration record:** `registration.json` is the launcher's record of what the box installed. It names
  `bench/htg/HTG-PREREG.md` as `merged` and the package tree above; `scripts/check_premerge_receipts.py` finds both on
  `main`. It does not name Amendment 6, which reached `main` in #2212.
- **Reading:** P1 to P5 all HELD, no VOID (`htg_verdict.json`). The box exited 0 and the launcher reads OK. The numbers
  are in [`../../RESULTS-htg-4k.md`](../../RESULTS-htg-4k.md).
- **Cost:** USD 0.972 actual, against Amendment 6's worst case of USD 10.35. The launcher's receipt, its teardown proof
  and its ledger row are only in the receipt store.

## What is here

The files that decide the reading, byte-identical to the box's:

- `receipts/`: the ten process receipts (`htg-proc/1`). `capture_A.json` and `capture_B.json` record the captured
  inputs' hashes. `standalone_{A,B}_{R,T}.json` hold M1 to M3 for one placement and one arm. `step_{R,T}_{1,2}.json`
  hold M4's draws.
- `captures/`: the runner's own copies of the two capture receipts, and the `B` scale arm R found for each placement.
- `htg_verdict.json`: the reducer's output, written on the box.
- `summary.txt` and `outer.log`: one line per finished process, and the same with the runner's timestamps.
- `forensics.txt`: the GPU, its memory and driver, the PCIe link generation and width, the CPU model, memory and disk.
- `logs/`: the tripwire, the install, the bake, the ten processes and the reducer.
- `registration.json`: the launcher's record, not a box file.

## Checking the verdict

`python bench/htg/htg_reduce.py <a copy of this directory>` reads `receipts/` and writes `htg_verdict.json`. On these
files it writes the committed file byte for byte. The reducer has no output option, so run it on a copy: it writes
into the directory it reads.

## What is not here

`SHA256SUMS` lists all 49 files of the box's directory as it was fetched, and `registration.json`. The 17 that are not
committed are in `STORE-ONLY.sha256`, each at the same sha256:

- `versions.txt`, the box's `pip freeze`. Its lines for the image's conda packages carry build paths under a home
  directory, which the public tree does not take on a new line. Every receipt records the four versions above;
  `versions.txt` also reads bitsandbytes 0.50.2, Amendment 1's pin, and triton 3.4.0.
- `logs/fetch_qwen3.log`, which carries carriage returns from the download's progress output.
- the run's four marker files, and the shared driver's `ds_manifest.json`: this lane reads no dataset.
- the ten staged copies of committed code, the fixture file among them. Each is the named file at the launch commit
  and at `225170bf` on `main`, and `tests/test_receipt_sums.py` checks the second.

- **No identifiers:** no file here names an instance, an offer, a machine, a host name, an endpoint or the GPU's UUID.
