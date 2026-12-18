# `rlg-qwen36-l40s-1`: lane RLG on Qwen3.6 (Amendment 4), P1 and P2 HELD, P3, P4 and P6 REPORTED, P5 UNTESTED

One rented L40S (Ada, sm_89; 46,068 MiB, driver 595.91.07, a PCIe link of at most gen 4 x16) on an Intel Xeon Platinum
8558 host with 192 logical CPUs visible and 2,113,417,928 kB of memory (`forensics.txt`, the process logs). The run is
[Amendment 4](../../RLG-PREREG-AMENDMENT-4.md)'s Qwen3.6 box ([`RLG-PREREG.md`](../../RLG-PREREG.md),
[Amendment 1](../../RLG-PREREG-AMENDMENT-1.md), #2211), on 2026-12-17 (UTC).

- **Registered first.** Amendment 4 was pushed alone on the protected branch `registration/rlg-a4` at 22:48:52Z on
  2026-12-16 (`255e9f1f`), and its kit at 00:07:45Z on 2026-12-17 (`dc3c6dc2`; GitHub's record of the branch). The
  amendment's GPU pre-flight finished at 01:24:59Z, the launcher started this box at 01:28:05Z, and the runner's log
  starts at 01:30:27Z (`outer.log`).
- **Code:** experts4bit-qlora 0.58.1 at `dc3c6dc2e7a362978a78968cd5a02108a64468f0` and grouped-nf4-gemm 0.51.0 at
  `30adb1bfa76f95f9ce4a4c29734b8f36de907eca`, torch 2.8.0+cu128, transformers 5.18.0, bitsandbytes 0.50.2. Every
  receipt records these in its `versions` block, and the box's tripwire refused any other commit or pin before the
  model was fetched. The package tree, `95f594cf`, is `ad9b44b5`'s, and every receipt records
  `bitsandbytes_imported_at_enable` and `cuda_initialized_at_enable` as false.
- **Family:** `qwen36` from the staged `rlg_family.env`: `Qwen/Qwen3.6-35B-A3B` at revision
  `995ad96eacd98c81ed38be0c5b274b04031597b0`, the text tower's 40 layers of 256 experts, top-8, hidden width 2,048, with
  a shared expert beside the routed ones. Its router hands the experts bf16 weights, renormalised. Every receipt records
  the family block, and the reducer checks it against the table in `bench/rlg/rlg_family.py`. None of `kernels`, `fla`
  and `causal_conv1d` imported on the box (`summary.txt`), so the Gated DeltaNet layers ran transformers' own torch
  functions, which the fused path's counters list as four recurrent fallbacks (`kernel_stats` in arms F and FS).
- **Model and fixture:** NF4 experts resident on the card at blocksize 64, every other weight in bf16, bf16 expert
  adapters (the registered draw, sha256 `6d9507f6...` in all eleven processes); the first 512 ids of the registered
  Alpaca text in Qwen3.6's own tokenizer as 2 sequences of 256 (sha256 `52131af8...` in all eleven). The lock is this
  box's own R0 capture.
- **The replay is read at the experts' boundary.** Each step receipt hashes, per layer, the routed experts' output, the
  gradient that reached it and the experts' own input gradient besides the block's tensors (482 recorded tensors in
  all), and each layer's local replay is compared with those, not with the block's output and input gradient, which
  carry the shared expert.
- **Registration record:** `registration.json` is the launcher's record of what the box read and installed. It names
  `bench/rlg/RLG-PREREG.md` as `merged` on `main`, the launch commit and its package tree;
  `scripts/check_premerge_receipts.py` finds both on `main`. It does not name Amendment 4, whose text and kit this pull
  request brings to `main` byte-identical to `dc3c6dc2`'s.
- **Reading:** P1 and P2 HELD; P3, P4 and P6 REPORTED; P5 UNTESTED (the swaps run only after a P1 failure). No receipt
  was refused by a binding check (`rlg_verdict.json`, `run_void` is empty). The numbers are in
  [`../../RESULTS-rlg-families.md`](../../RESULTS-rlg-families.md).
- **Cost:** USD 1.361 actual, against Amendment 4's worst case of USD 4.60. The launcher's receipt, its teardown proof
  and its ledger row are only in the receipt store.

## What is here

The files that decide the reading, byte-identical to the box's:

- `receipts/`: the eleven process receipts (`rlg-proc/1`): `capture_R0.json`, `step_{R,C,F}_A_{1,2}.json`,
  `step_{R,C,F}_B_1.json` and `step_FS_A_1.json`, with the fields `rlg-5090-2`'s README describes and Amendment 4's
  family block, the probe's outputs, the lock's weights dtype per layer, the dtypes each layer's experts were handed,
  the routed experts' three tensors per layer and the allocator's reserved peak.
- `rlg_verdict.json`: the reducer's output, written on the box.
- `rlg_family.env`: the staged family file, which the reducer reads. It is `bench/rlg/family-qwen36/rlg_family.env` at
  the launch commit, byte for byte. `family.vars` is what the box script read from `rlg_family.py`'s table for it
  (among it the 3,600 s process bound), and `logs/family.log` that reader's error output (empty).
- `summary.txt` and `outer.log`: one line per finished process, and the same with the runner's timestamps.
- `forensics.txt`: the GPU, its memory and driver, the PCIe link generation and width, the CPU model, memory and disk.
- `logs/`: the tripwire, the install, the fetch decoder check (`fetch_deps.log`), the dataset, the eleven processes,
  the reducer's `--next` call (its stderr, empty) and the reducer.
- `registration.json`: the launcher's record, not a box file.

## Checking the verdict

`python bench/rlg/rlg_reduce.py <a copy of this directory>` reads `receipts/` and the staged `rlg_family.env`, and
writes `rlg_verdict.json`. On these files it writes the committed file byte for byte (sha256
`1417ef469c550fb5863d95355a1d049b53abf16599a96a66dc25f842ca54e425`), and its stdout equals `logs/reduce.log`. The reducer
has no output option, so run it on a copy: it writes into the directory it reads. It writes in text mode, so on Windows
the copy has CRLF line endings; on Linux the bytes match. Without `rlg_family.env` it reads the run as Qwen3-30B-A3B's
and VOIDs every prediction, as Amendment 4 registers.

## What is not here

`SHA256SUMS` lists all 53 files of the box's directory as it was fetched, and `registration.json`. The 18 that are not
committed are in `STORE-ONLY.sha256`, each at the same sha256:

- `versions.txt`, the box's `pip freeze`. Its lines for the image's conda packages carry build paths under a home
  directory, which the public tree does not take on a new line. Every receipt records the versions above.
- `logs/fetch_qwen36.log`, which carries carriage returns from the download's progress output.
- `data/ds_alpaca.json`, the dataset, at the registered sha256.
- the run's four marker files, and the shared driver's `ds_manifest.json`, which lists datasets this lane does not
  read.
- `__pycache__/rlg_family.cpython-311.pyc`, the bytecode the box's Python compiled from the staged `rlg_family.py`.
- the nine staged copies of committed code. Each is the named file at the launch commit, and
  `tests/test_receipt_sums.py` checks that.

The lock and the saved tensors were never in the fetched directory: the runner kept them outside it and removed them at
its exit. Their sha256 are in the receipts (`lock_file`, `saved`).

- **No identifiers:** no file here names an instance, an offer, a machine, a host name, an endpoint or the GPU's UUID.
