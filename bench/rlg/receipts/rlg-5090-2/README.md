# `rlg-5090-2`: lane RLG's reading, P1 and P2 HELD, P3, P4 and P6 REPORTED, P5 UNTESTED

One rented RTX 5090 (32,607 MiB, driver 615.71.09, a PCIe link of at most gen 4 x16) on an AMD EPYC 7713 host with 128
logical CPUs visible and 527,971,880 kB of memory (`forensics.txt`, the process logs). The run is RLG's reading
([`RLG-PREREG.md`](../../RLG-PREREG.md), [Amendment 1](../../RLG-PREREG-AMENDMENT-1.md), #2211), on 2026-12-16. It is
the lane's second box: the first, [`rlg-5090-1`](../rlg-5090-1/README.md), stopped on a kit fault that Amendment 1
names and measured nothing.

- **Code:** experts4bit-qlora 0.58.1 at `ad9b44b58bf212e0bcf424900b14a0c84efa6524` and grouped-nf4-gemm 0.51.0 at
  `30adb1bfa76f95f9ce4a4c29734b8f36de907eca`, torch 2.8.0+cu128, transformers 5.18.0, bitsandbytes 0.50.2. Every
  receipt records these in its `versions` block, and the box's tripwire refused any other commit or pin before the
  model was fetched.
- **Registered first.** `ad9b44b5` is the head of the protected branch `registration/rlg-a1`, which holds Amendment 1
  on top of the merged registration (#2217). Its last push, the amendment's text, was at 19:55:44Z (GitHub's record of
  the branch), and the runner's log starts at 19:58:48Z (`outer.log`). #2222 merged that head during the run, at
  20:05:06Z, as `0ed5aec8`, with the same `bench/rlg/` tree.
- **Package:** the launch commit's package tree, `95f594cf`, is `main`'s before #2220, so the box ran without the
  package fix for #2218. The kit's start-up order (Amendment 1) is what let the deterministic mode enable: every
  receipt's `env` records `bitsandbytes_imported_at_enable` and `cuda_initialized_at_enable` as false.
- **Registration record:** `registration.json` is the launcher's record of what the box read and installed. It names
  `bench/rlg/RLG-PREREG.md` as `merged` on `main`, the launch commit and its package tree;
  `scripts/check_premerge_receipts.py` finds both on `main`. It does not name Amendment 1, which reached `main` in
  #2222.
- **Model:** `Qwen/Qwen3-30B-A3B` at revision `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`, NF4 experts resident on the
  card at blocksize 64, every other weight in bf16, bf16 expert adapters.
- **Reading:** P1 and P2 HELD; P3, P4 and P6 REPORTED; P5 UNTESTED, as registered for a run whose gate passes (the
  swaps run only after a P1 failure). No receipt was refused by a binding check (`rlg_verdict.json`, `run_void` is
  empty). The numbers are in [`../../RESULTS-rlg.md`](../../RESULTS-rlg.md).
- **Cost:** USD 1.013 actual, against the registration's worst case of USD 3.60. The launcher's receipt, its teardown
  proof and its ledger row are only in the receipt store.

## What is here

The files that decide the reading, byte-identical to the box's:

- `receipts/`: the eleven process receipts (`rlg-proc/1`): `capture_R0.json`, `step_{R,C,F}_A_{1,2}.json`,
  `step_{R,C,F}_B_1.json` and `step_FS_A_1.json`. Each step receipt holds, in fp64, the distance of every recorded
  statistic from R1 and from C1 (`stats`) and, under Variant A, the same for the local replay (`replay.stats`); the
  sha256 of every recorded tensor (`hashes`); the binding evidence and the would-be log (`evidence`); the environment,
  the model, the fixture, the versions, the timings and the counters.
- `rlg_verdict.json`: the reducer's output, written on the box.
- `summary.txt` and `outer.log`: one line per finished process, and the same with the runner's timestamps.
- `forensics.txt`: the GPU, its memory and driver, the PCIe link generation and width, the CPU model, memory and disk.
- `logs/`: the tripwire, the install, the fetch decoder check (`fetch_deps.log`), the dataset, the eleven processes,
  the reducer's `--next` call (its stderr, empty) and the reducer.
- `registration.json`: the launcher's record, not a box file.

## Checking the verdict

`python bench/rlg/rlg_reduce.py <a copy of this directory>` reads `receipts/` and writes `rlg_verdict.json`. On these
files it writes the committed file byte for byte (sha256 `2816848290776e99dd62770204d0aaa5bca46fabeeba9502a680a7d4e5f3f1e4`),
and its stdout equals `logs/reduce.log`. The reducer has no output option, so run it on a copy: it writes into the
directory it reads. It writes in text mode, so on Windows the copy has CRLF line endings; on Linux the bytes match.

## What is not here

`SHA256SUMS` lists all 48 files of the box's directory as it was fetched, and `registration.json`. The 16 that are not
committed are in `STORE-ONLY.sha256`, each at the same sha256:

- `versions.txt`, the box's `pip freeze`. Its lines for the image's conda packages carry build paths under a home
  directory, which the public tree does not take on a new line. Every receipt records the versions above;
  `summary.txt` records the fetch's brotli 1.2.1, httpx2 2.18.1 and huggingface_hub 2.7.0.
- `logs/fetch_qwen3.log`, which carries carriage returns from the download's progress output.
- `data/ds_alpaca.json`, the dataset the fixture is cut from. `bench/tp4/tp4_alpaca.py` builds it from a public
  dataset at a pinned revision, and its sha256 is the registered one.
- the run's four marker files, and the shared driver's `ds_manifest.json`, which lists datasets this lane does not
  read.
- the eight staged copies of committed code. Each is the named file at the launch commit and at `0ed5aec8`, and
  `tests/test_receipt_sums.py` checks the second.

The lock and the saved tensors (about 5 GB) were never in the fetched directory: the runner kept them outside it and
removed them at its exit (`rlg_run.sh`). Their sha256 are in the receipts (`lock_file`, `saved`), and each process that
read one checked it.

- **No identifiers:** no file here names an instance, an offer, a machine, a host name, an endpoint or the GPU's UUID.
