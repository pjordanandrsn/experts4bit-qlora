# `htg-5090-2`: lane HTG's replication box (Amendment 3), P1 to P5 all HELD

One rented RTX 5090 (32,607 MiB, driver 595.91.07) on an AMD EPYC 7K62 host with 96 logical CPUs visible and
527,994,536 kB of memory (`forensics.txt`, the process logs). The run is HTG's Level 2 on a second machine
([`HTG-PREREG.md`](../../HTG-PREREG.md), [Amendment 1](../../HTG-PREREG-AMENDMENT-1.md), [Amendment
3](../../HTG-PREREG-AMENDMENT-3.md), #2191), on 2026-12-16.

- **Another machine.** Box 1's host was an AMD Ryzen 7 5700X3D on driver 615.71.09; this one is an AMD EPYC 7K62 on
  595.91.07. The launcher's receipt records the two machines, 34018 for box 1 and 152440 for this box, and that this
  launch excluded box 1's machine.
- **Registered first.** Amendment 3 was pushed on the protected branch `registration/htg-a3` at 13:21:22Z (GitHub's
  record of the branch). The runner's log starts at 13:22:59Z (`outer.log`).
- **Code:** experts4bit-qlora 0.58.1 at `c8a5ca108dd67e3bed88e7b3eb777b1b803b0670` and grouped-nf4-gemm 0.51.0 at
  `30adb1bfa76f95f9ce4a4c29734b8f36de907eca`, torch 2.8.0+cu128, transformers 5.18.0. Every receipt records these in
  its `versions` block, and the box's tripwire refused any other commit before the model was fetched. `c8a5ca10` is
  the `main` commit the amendment was written on. Its package and its `bench/htg/` kit are byte-identical to box 1's
  `575fa66b`.
- **Model:** `Qwen/Qwen3-30B-A3B` at revision `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`, bf16 compute, its NF4 arena
  baked on the box (`outer.log`, `logs/bake.log`).
- **Reading:** P1 to P5 all HELD, no VOID (`htg_verdict.json`). The numbers are in
  [`../../RESULTS-htg.md`](../../RESULTS-htg.md).
- **Cost:** USD 0.525 actual, against a worst case of USD 4.10. The launcher's receipt, its teardown proof and its
  ledger row are only in the receipt store.

## What is here

The files that decide the reading, byte-identical to the box's:

- `receipts/`: the ten process receipts (`htg-proc/1`). `capture_A.json` and `capture_B.json` record the captured
  inputs' hashes. `standalone_{A,B}_{R,T}.json` hold M1 to M3 for one placement and one arm. `step_{R,T}_{1,2}.json`
  hold M4's draws.
- `captures/`: the runner's own copies of the two capture receipts, and the `B` scale arm R found for each placement.
  The captured tensors stayed on the box; their hashes are in the receipts.
- `htg_verdict.json`: the reducer's output, written on the box.
- `summary.txt` and `outer.log`: one line per finished process, and the same with the runner's timestamps.
- `forensics.txt`: the GPU, its memory and driver, the PCIe link generation and width, the CPU model, memory and disk.
- `logs/`: the tripwire, the install, the bake, the ten processes and the reducer.

## Checking the verdict

`python bench/htg/htg_reduce.py <a copy of this directory>` reads `receipts/` and writes `htg_verdict.json`. On these
files it writes the committed file byte for byte. The reducer has no output option, so run it on a copy: it writes
into the directory it reads.

## What is not here

`SHA256SUMS` lists all 48 files of the box's directory as it was fetched. The 16 that are not committed are in
`STORE-ONLY.sha256`, each at the same sha256:

- `versions.txt`, the box's `pip freeze`. Its lines for the image's conda packages carry build paths under a home
  directory, which the public tree does not take on a new line. Every receipt records the four versions above;
  `versions.txt` also reads bitsandbytes 0.50.2, Amendment 1's pin, and triton 3.4.0.
- `logs/fetch_qwen3.log`, which carries carriage returns from the download's progress output.
- the run's four marker files, and the shared driver's `ds_manifest.json`: this lane reads no dataset.
- the nine staged copies of committed code. Each is the named file at the launch commit, and
  `tests/test_receipt_sums.py` checks that.

- **No identifiers:** no file here names an instance, an offer, a host name, an endpoint or the GPU's UUID. The two
  machine ids above are kept because the reading is a replication on another machine.
