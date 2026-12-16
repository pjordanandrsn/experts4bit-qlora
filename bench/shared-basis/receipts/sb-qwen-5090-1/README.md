# `sb-qwen-5090-1`: lane SB's Qwen box, P3 HELD, P1 and P6 FALSIFIED, no licence

One rented RTX 5090 (32,607 MiB, driver 615.71.09) on an AMD EPYC 7713 host with 128 logical CPUs visible and
527,971,880 kB of memory (`forensics.txt`). The run is SB's Qwen box
([`SHARED-BASIS-PREREG.md`](../../SHARED-BASIS-PREREG.md), [Amendment 1](../../SHARED-BASIS-PREREG-AMENDMENT-1.md),
[Amendment 2](../../SHARED-BASIS-PREREG-AMENDMENT-2.md), [Amendment 3](../../SHARED-BASIS-PREREG-AMENDMENT-3.md),
#2200), on 2026-12-16 from 14:35:31Z to 16:06:28Z.

- **Code:** experts4bit-qlora 0.58.1 at `3179de20986c8b867b0f6a8ff61e824fbb3e6102`, grouped-nf4-gemm 0.51.0 at
  `30adb1bfa76f95f9ce4a4c29734b8f36de907eca`, torch 2.8.0+cu128, transformers 5.18.0. The training receipts record
  these in `versions`. Before the model was fetched, the box's tripwire refused any other commit, torch, or bytes of
  `sb_analyze.py` and `sb_train.py`.
- **Registration:** the box ran from the pushed `registration/shared-basis` branch before #2201 merged. #2201 merged
  that head as `8c797515`, with the same `bench/shared-basis/` and package tree (`f71b312b`). `registration.json` is
  the launcher's record of what the box read and installed; `scripts/check_premerge_receipts.py` finds its
  registration bytes and package tree on `main`.
- **Model:** `Qwen/Qwen3-30B-A3B` at revision `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`, bf16 compute, its NF4 arena
  baked on the box.
- **Reading:** `reading` true. P1 FALSIFIED, P2 HELD, P3 HELD, P4 HELD, P5 HELD, P6 FALSIFIED. Outcomes: `dn_out`
  NULL_RESULT and `gu_in_delta` SHARED_NOT_LICENSED, no licence (`reading/verdicts.json`). The numbers are in
  [`../../RESULTS-sb-qwen.md`](../../RESULTS-sb-qwen.md).
- **Cost:** USD 1.888 actual. The launcher's receipt, its teardown proof and its ledger row are only in the receipt
  store.

## What is here

The files that decide the reading, byte-identical to the box's:

- `receipts/`: the two training receipts (`sb-train/1`), `train_{Q1,Q2}.json`, and each run's snapshot list
  (`.snaps.tsv`: step, path on the box, sha256). The snapshots themselves never left the box.
- `frag/`: the 24 analysis processes' outputs, one per reading and layer chunk.
- `reading/`: the four merged readings (`Q1_early`, `Q1_mid`, `Q1`, `Q2`) and `verdicts.json`, the reducer's output
  written on the box.
- `summary.txt` and `outer.log`: one line per finished process, and the same with the runner's timestamps.
- `forensics.txt`: the GPU, its memory and driver, the PCIe link generation and width, the CPU model and count, memory
  and disk.
- `logs/`: the tripwire, the install, the dataset, the bake, both runs, the 24 analysis processes, the four merges and
  the reducer.
- `registration.json`: the launcher's record, not a box file.

## Checking the verdict

- **The verdict:** copy `reading/Q1_early.json`, `Q1_mid.json`, `Q1.json` and `Q2.json` to an empty directory and run
  `python bench/shared-basis/sb_analyze.py reduce --lane qwen --out <that directory>`. It writes `verdicts.json`
  byte for byte as committed.
- **The merges:** `python bench/shared-basis/sb_analyze.py merge --out <an empty directory> frag/Q1_[0-9]*/Q1.json`
  writes `reading/Q1.json` byte for byte, and the same holds for the other three readings.
- **Which file:** both checks need `sb_analyze.py` at sha256 `63d49047…`, the box's bytes. The reading's binding asks
  that the file reducing them is the one that wrote them.

## What is not here

`SHA256SUMS` lists all 88 files of the box's directory as it was fetched, and `registration.json`. The 17 that are not
committed are in `STORE-ONLY.sha256`, each at the same sha256:

- `versions.txt`, the box's `pip freeze`. Its lines for the image's conda packages carry build paths under a home
  directory, which the public tree does not take on a new line. The training receipts record the versions above.
- `logs/fetch_qwen3.log`, which carries carriage returns from the download's progress output.
- `data/ds_alpaca.json`, the dataset the training text is cut from. `bench/tp4/tp4_alpaca.py` builds it from a public
  dataset at a pinned revision, and its sha256 is the registered one.
- the bytecode the box's Python wrote for `tp4_alpaca.py`.
- the run's four marker files.
- the eight staged copies of committed code, and the shared driver's `ds_manifest.json`. Each is the named file at the
  launch commit and at `8c797515`, and `tests/test_receipt_sums.py` checks that.

- **No identifiers:** no file here names an instance, an offer, a machine, a host name, an endpoint or the GPU's UUID.
