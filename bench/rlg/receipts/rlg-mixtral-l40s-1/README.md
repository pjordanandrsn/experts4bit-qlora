# `rlg-mixtral-l40s-1`: lane RLG on Mixtral (Amendment 4), P1 and P2 HELD, P3, P4 and P6 REPORTED, P5 UNTESTED

One rented L40S (Ada, sm_89; 46,068 MiB, driver 595.99.02, a PCIe link of at most gen 4 x16) on an Intel Xeon w9-3595X
host with 120 logical CPUs visible and 527,617,248 kB of memory (`forensics.txt`, the process logs). The run is
[Amendment 4](../../RLG-PREREG-AMENDMENT-4.md)'s Mixtral box ([`RLG-PREREG.md`](../../RLG-PREREG.md),
[Amendment 1](../../RLG-PREREG-AMENDMENT-1.md), #2211), on 2026-12-17 (UTC).

- **Registered first.** Amendment 4 was pushed alone on the protected branch `registration/rlg-a4` at 22:48:52Z on
  2026-12-16 (`255e9f1f`), and its kit at 00:07:45Z on 2026-12-17 (`dc3c6dc2`; GitHub's record of the branch). The
  amendment's GPU pre-flight finished at 01:24:59Z, the launcher started this box at 01:27:20Z, and the runner's log
  starts at 01:30:00Z (`outer.log`).
- **Code:** experts4bit-qlora 0.58.1 at `dc3c6dc2e7a362978a78968cd5a02108a64468f0` and grouped-nf4-gemm 0.51.0 at
  `30adb1bfa76f95f9ce4a4c29734b8f36de907eca`, torch 2.8.0+cu128, transformers 5.18.0, bitsandbytes 0.50.2. Every
  receipt records these in its `versions` block, and the box's tripwire refused any other commit or pin before the
  model was fetched. The package tree, `95f594cf`, is `ad9b44b5`'s, and every receipt records
  `bitsandbytes_imported_at_enable` and `cuda_initialized_at_enable` as false.
- **Family:** `mixtral` from the staged `rlg_family.env`: `mistralai/Mixtral-8x7B-Instruct-v0.1` at revision
  `eba92302a2861cdc0098cc54bc9f17cb2c47eb61`, 32 layers of 8 experts, top-2, hidden width 4,096. Its router hands the
  experts fp32 weights, renormalised, and its jitter is 0.0 in every receipt. Every receipt records the family block,
  and the reducer checks it against the table in `bench/rlg/rlg_family.py`.
- **Model and fixture:** NF4 experts resident on the card at blocksize 64, every other weight in bf16, bf16 expert
  adapters (the registered draw, sha256 `69a3a70d...` in all eleven processes); the first 512 ids of the registered
  Alpaca text in Mixtral's own tokenizer as 2 sequences of 256 (sha256 `a21ad523...` in all eleven). The lock is this
  box's own R0 capture, and its weights are fp32 at all 32 layers.
- **The unrouted-slice check read nothing here,** as Amendment 4 said before the box started: R0 routed all 8 experts
  at all 32 layers, so no unrouted expert's slice existed to read, and the check is not part of this box's evidence.
- **Registration record:** `registration.json` is the launcher's record of what the box read and installed. It names
  `bench/rlg/RLG-PREREG.md` as `merged` on `main`, the launch commit and its package tree;
  `scripts/check_premerge_receipts.py` finds both on `main`. It does not name Amendment 4, whose text and kit this pull
  request brings to `main` byte-identical to `dc3c6dc2`'s.
- **Reading:** P1 and P2 HELD; P3, P4 and P6 REPORTED; P5 UNTESTED (the swaps run only after a P1 failure). No receipt
  was refused by a binding check (`rlg_verdict.json`, `run_void` is empty). The numbers are in
  [`../../RESULTS-rlg-families.md`](../../RESULTS-rlg-families.md).
- **Cost:** USD 0.862 actual, against Amendment 4's worst case of USD 4.00. The launcher's receipt, its teardown proof
  and its ledger row are only in the receipt store.

## What is here

The files that decide the reading, byte-identical to the box's:

- `receipts/`: the eleven process receipts (`rlg-proc/1`): `capture_R0.json`, `step_{R,C,F}_A_{1,2}.json`,
  `step_{R,C,F}_B_1.json` and `step_FS_A_1.json`, with the fields `rlg-5090-2`'s README describes and Amendment 4's
  family block, the probe's outputs, the lock's weights dtype per layer, the dtypes each layer's experts were handed and
  the allocator's reserved peak.
- `rlg_verdict.json`: the reducer's output, written on the box.
- `rlg_family.env`: the staged family file, which the reducer reads. It is `bench/rlg/family-mixtral/rlg_family.env`
  at the launch commit, byte for byte. `family.vars` is what the box script read from `rlg_family.py`'s table for it,
  and `logs/family.log` that reader's error output (empty).
- `summary.txt` and `outer.log`: one line per finished process, and the same with the runner's timestamps.
- `forensics.txt`: the GPU, its memory and driver, the PCIe link generation and width, the CPU model, memory and disk.
- `logs/`: the tripwire, the install, the fetch decoder check (`fetch_deps.log`), the dataset, the eleven processes,
  the reducer's `--next` call (its stderr, empty) and the reducer.
- `registration.json`: the launcher's record, not a box file.

## Checking the verdict

`python bench/rlg/rlg_reduce.py <a copy of this directory>` reads `receipts/` and the staged `rlg_family.env`, and
writes `rlg_verdict.json`. On these files it writes the committed file byte for byte (sha256
`1ecf7cf71a7db4b2e20e92ee1f6ca3606d5ba1d6a213495821614b70afbaa5ec`), and its stdout equals `logs/reduce.log`. The reducer
has no output option, so run it on a copy: it writes into the directory it reads. It writes in text mode, so on Windows
the copy has CRLF line endings; on Linux the bytes match. Without `rlg_family.env` it reads the run as Qwen3-30B-A3B's
and VOIDs every prediction, as Amendment 4 registers.

## What is not here

`SHA256SUMS` lists all 53 files of the box's directory as it was fetched, and `registration.json`. The 18 that are not
committed are in `STORE-ONLY.sha256`, each at the same sha256:

- `versions.txt`, the box's `pip freeze`. Its lines for the image's conda packages carry build paths under a home
  directory, which the public tree does not take on a new line. Every receipt records the versions above.
- `logs/fetch_mixtral.log`, which carries carriage returns from the download's progress output.
- `data/ds_alpaca.json`, the dataset, at the registered sha256.
- the run's four marker files, and the shared driver's `ds_manifest.json`, which lists datasets this lane does not
  read.
- `__pycache__/rlg_family.cpython-311.pyc`, the bytecode the box's Python compiled from the staged `rlg_family.py`.
- the nine staged copies of committed code. Each is the named file at the launch commit, and
  `tests/test_receipt_sums.py` checks that.

The lock and the saved tensors were never in the fetched directory: the runner kept them outside it and removed them at
its exit. Their sha256 are in the receipts (`lock_file`, `saved`).

- **No identifiers:** no file here names an instance, an offer, a machine, a host name, an endpoint or the GPU's UUID.
