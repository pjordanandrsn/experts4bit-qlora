# `htg4k-5090-1`: lane HTG at 4,096 tokens on an RTX 5090, before the CPU fix (Amendment 5): ran out of its wallclock; reduced here, P4 HELD, P1 to P3 and P5 VOID

One rented RTX 5090 (Blackwell, sm_120; 32,607 MiB, driver 620.70.06, a PCIe link of at most gen 4 x16), with the CPU
model, memory and disk in `forensics.txt`. The run is [Amendment 5](../../HTG-PREREG-AMENDMENT-5.md)'s RTX 5090 box
([`HTG-PREREG.md`](../../HTG-PREREG.md), [Amendment 1](../../HTG-PREREG-AMENDMENT-1.md), #2191), on 2026-12-16, on
the code from before #2207.

- **Registered first.** The protected branch `registration/htg-a5` was created at 14:26:46Z holding Amendment 5 alone,
  and the harness change it describes was pushed at 14:30:45Z (GitHub's record of the branch). The runner's log starts
  at 14:33:11Z (`outer.log`).
- **Code:** experts4bit-qlora 0.58.1 at `27056357c83d2e48efaaa0964462dfa12345adde` and grouped-nf4-gemm 0.51.0 at
  `30adb1bfa76f95f9ce4a4c29734b8f36de907eca`, torch 2.8.0+cu128, transformers 5.18.0, as for `htg4k-h100nvl-1`. Every
  receipt records these in its `versions` block. Its package tree, `f71b312b`, is `main`'s before #2207, and its
  `bench/htg/` kit is byte-identical to `main`'s at #2212's merge (`225170bf`).
- **Fixture:** 32 sequences of 128 random token ids, seed 1689 (4,096 tokens), from the staged
  `bench/htg/fixture-4k/htg_fixture.env`. Every receipt records it.
- **Registration record:** `registration.json` is the launcher's record of what the box installed. It names
  `bench/htg/HTG-PREREG.md` as `merged` and the package tree above; `scripts/check_premerge_receipts.py` finds both on
  `main`. It does not name Amendment 5, which reached `main` in #2212.

## What happened

- **Every stage ran many times longer than on `htg4k-5090-2`,** the other RTX 5090 at this fixture. The bake took
  1,076 s against 145 s (`logs/bake.log`). The four processes both boxes finished took 23 to 25 minutes each here, and
  44 s to 2 min 40 s there (`outer.log`): 9 to 33 times as long, process for process. In each process most of the time
  passed between the hybrid tier's NUMA notice and its `hybrid tier active` line: 16 to 23.5 minutes here, 12 to
  25 seconds there (`logs/*.log`). This document does not diagnose the host, and the slowness is not a finding about HTG.
- **Placement B stopped at the CPU cap.** Its first standalone process, in arm R, started at 16:36:39Z and stopped
  after 17 minutes with `ValueError: gnf4_gemv_nf4_grouped rejected the call (rc=-1)` (`logs/standalone_B_R.log`), the
  same failure as `htg4k-h100nvl-1` (#2203). Arm T's placement B process did not start.
- **M4 did not run.** `step_R_1` started at 16:53:39Z (`outer.log`). The launcher's guard tore the instance down at the
  run's 2.5 h wallclock, about 8 minutes later; the launcher records the run as ALARM, `invalid`.
- **The receipts are an incremental copy.** The final fetch failed, and the launcher kept the copy of the box's
  directory taken at 16:53:45Z. So there is no `htg_verdict.json`, no `TC1_EXIT_CODE`, and `logs/step_R_1.log` is
  empty. The box's own reducer never ran.
- **Cost:** USD 2.868 actual, against Amendment 5's worst case of USD 4.10. The launcher's receipt, its teardown proof,
  its guard's record and its ledger row are only in the receipt store.

## The reading, reduced here

`htg_verdict.local.json` is `bench/htg/htg_reduce.py` (at `main`, byte-identical to the copy the box staged) run on
`receipts/` here, not a file the box wrote: **P1, P2 and P3 VOID, P4 HELD, P5 VOID.** Placement A's cells are HELD
(four forward comparisons, eight adapter-gradient cells, two input-gradient cells); placement B has no receipt, so
each of P1 to P3 takes VOID; M4 has no draw. The numbers are in [`../../RESULTS-htg-4k.md`](../../RESULTS-htg-4k.md).

To check it: copy this directory, delete `htg_verdict.local.json` from the copy, run
`python bench/htg/htg_reduce.py <the copy>`, and compare the `htg_verdict.json` it writes with
`htg_verdict.local.json`. They are byte-identical.

## What is here

The files the reading rests on, byte-identical to the fetched copy:

- `receipts/`: the four process receipts the box wrote (`htg-proc/1`): `capture_{A,B}.json` and
  `standalone_A_{R,T}.json`.
- `captures/`: the runner's own copies of the two capture receipts, and the `B` scale arm R found for placement A.
- `summary.txt` and `outer.log`: one line per process, and the same with the runner's timestamps, up to the start of
  `step_R_1`.
- `forensics.txt`: the GPU, its memory and driver, the PCIe link generation and width, the CPU model, memory and disk.
- `logs/`: the tripwire, the install, the bake and the six processes that started.
- `registration.json`: the launcher's record, not a box file.
- `htg_verdict.local.json`: the reduction above, written here.

## What is not here

`SHA256SUMS` lists all 43 files of the fetched copy, and `registration.json`. The 24 that are not committed are in
`STORE-ONLY.sha256`, each at the same sha256:

- `versions.txt`, the box's `pip freeze`. Its lines for the image's conda packages carry build paths under a home
  directory, which the public tree does not take on a new line. Every receipt records the four versions above;
  `versions.txt` also reads bitsandbytes 0.50.2, Amendment 1's pin, and triton 3.4.0.
- `logs/fetch_qwen3.log`, which carries carriage returns from the download's progress output.
- the run's one marker file, `TC1_RUN_NONCE`, and the shared driver's `ds_manifest.json`: this lane reads no dataset.
- the ten captured tensors: layer inputs for both placements and arm R's three input gradients per measured layer on
  placement A. The runner deletes them when it finishes; this run did not finish, so the copy kept them. The four
  layer-input files' hashes are also in the capture receipts.
- the ten staged copies of committed code, the fixture file among them. Each is the named file at the launch commit
  and at `225170bf` on `main`, and `tests/test_receipt_sums.py` checks the second.

- **No identifiers:** no file here names an instance, an offer, a machine, a host name, an endpoint or the GPU's UUID.
