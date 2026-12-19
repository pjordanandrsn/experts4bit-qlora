# `bxs-5090-1`: lane BXS on Qwen3-30B-A3B, VALID, gate DEFAULT_ON (Q1 NO_GAIN, Q2 FALSIFIED, P2 and every identity check HELD)

One rented RTX 5090 (32,607 MiB, driver 580.82.09, PCIe gen 4 x16) on an AMD EPYC 7742 host (256 logical CPUs visible,
1,007 GiB of `MemTotal`; `forensics.txt`), whose single-thread CPU loop read 17.44 before the run and 17.31 after (best
of three, Python 3.11; `summary.txt`). It is the reading of lane BXS ([`BXS-PREREG.md`](../../BXS-PREREG.md) with
[Amendment 1](../../BXS-PREREG-AMENDMENT-1.md), #2307), launched on 2026-12-19. The lane's reading is in
[`../../RESULTS-bxs.md`](../../RESULTS-bxs.md).

- **Code:** experts4bit-qlora at `07e61ce1cde937c73d41364df5d4cd530b3fd510` (the head of `registration/bxs`: the
  registration, Amendment 1 and the kit, with `main` at `fb7240b12` merged in), grouped-nf4-gemm 0.51.0 at
  `30adb1bfa76f95f9ce4a4c29734b8f36de907eca`, torch 2.8.0+cu128, transformers 5.18.0 (each record's `versions`). The
  premise passed 222 of 222 (`logs/premise.log`).
- **Kit:** lane BIX's `bix_box.py` and `bix_reduce.py` unchanged, with BXS's runner and gate; the five files `bench/bxs/staged.sha256`
  names matched it on the box (`summary.txt`: `STAGED ok (5 files)`; `logs/staged.log` is the empty quiet check).
- **Registration record:** `registration.json` is the launcher's record of what the box read and installed.
- **Reading:** VALID; the gate **DEFAULT_ON** (min S1 1.0075, min S4 1.0661); Q1 NO_GAIN, Q2 FALSIFIED, P2 HELD; P1,
  P1x, P1g, P1s, P3 and P4 HELD; the host's class mixed.
- **Memory forensics:** `mem_before.json`, `mem_after.json` and `mem_forensics.json`: the cgroup's `oom_kill` delta 0;
  `pgmajfault` from `/proc/vmstat`, which counts the whole host, moved by 5.
- **Cost:** USD 1.583 actual against the worst case USD 4.45. The launcher's receipt, its teardown proof and its ledger
  row are only in the receipt store.

## What is here

`speed.json`, `busy.json`, `probe.json`, `census.json` and `warmup.json` are the box script's records (as in BIX's
receipts); `verdict.json` is BIX's reducer's output and `gate.json` BXS's gate's, both written on the box;
`summary.txt` is the runner's summary; `constraints.txt` the torch pin; `forensics.txt` the card, CPU, memory and disk;
`outer.log` the runner's own log; `logs/` the clone, install, premise, staged-hash check, tripwire and box run.

## What is not here

`SHA256SUMS` lists all 43 files: the 42 of the box's directory as it was fetched, and `registration.json`. The 22 that
are not committed are in `STORE-ONLY.sha256`, each at the same sha256: `versions.txt` (its numpy line carries a home
path), `logs/fetch.log` (carriage returns), the run's four marker files, `data.json` and `ds_manifest.json` (the staged
data slice and its manifest), Python's bytecode cache of two files, and twelve staged copies of committed files, each
with its file's bytes in this tree: `bix_box.py`, `bix_reduce.py` (`bench/bix/`), `bxs_gate.py`, `bxs_run.sh`,
`staged.sha256` (`bench/bxs/`), `p140_box.py` (`bench/p140/`), `host_facts.py` (`bench/common/`), `tc1_arm.py`,
`tc1_reduce.py`, `tc1_run.sh` (`bench/tc1/`), `tp4_alpaca.py` (`bench/tp4/`) and `n9_datasets.py`
(`bench/h2h-20260906/tp2/`).

## Checking the verdict and the gate

`python bench/bix/bix_reduce.py --dir <this directory> --out <elsewhere>/verdict.json` writes the committed
`verdict.json` byte for byte, and `python bench/bxs/bxs_gate.py --verdict <that file> --forensics
<this directory>/mem_forensics.json --out <elsewhere>/gate.json` writes the committed `gate.json` byte for byte; their
stdout lines are `summary.txt`'s `BIX_VERDICT` and `BXS_GATE`. `tests/test_bxs_results.py` runs both.
