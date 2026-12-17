# `xmb-5090-1`: lane XMB on Qwen3-30B-A3B, VOID (two self-pairs outside the band; also void under AGENTS.md section 10)

One rented RTX 5090 (32,607 MiB, driver 615.71.09, a PCIe gen 4 x16 link), on an AMD Ryzen Threadripper 3960X host with
48 logical CPUs visible under a 23.04-CPU quota and 263,786,072 kB of memory (`forensics.txt`, `logs/box.log`). The
pinned host-to-device ceiling read 27.13 GB/s (`logs/box.log`). It was the first box of XMB's registration
([`XMB-PREREG.md`](../../XMB-PREREG.md), #2245), launched on 2026-12-17. **It reads nothing.** The reading is the
spare's, [`xmb-5090-2`](../xmb-5090-2/README.md); [`../../RESULTS-xmb.md`](../../RESULTS-xmb.md) reports this box's
numbers beside it, as void.

- **Why VOID, by the registration's rule:** the self-pairs `median(G1b) / median(G1a)` = 1.0456 and
  `median(G2b) / median(G2a)` = 0.9065 lie outside [0.97, 1.03] (G4b/G4a read 0.9860, inside). A self-pair outside the
  band is a VOID term on the arms, so the reducer reads no `g` (`verdict.json`: `per_g` is empty).
- **Why void under AGENTS.md section 10, independently:** the box installed the launch commit `379d3755`, whose package
  tree is `2b6641b7a803d8f05411059197a3c6a6c8754f2e`: the change (#2246) on `main` as it stood before #2205 (the tokens
  default, which changed `engines/hybrid_train.py`) and #2248 (route-plan reuse). #2246 then merged onto a `main` that
  held both, so no commit on `main` has that tree. A run whose change "merges with different package code than the box
  installed" is void and is re-run. `scripts/check_premerge_receipts.py` refuses this run's `registration.json` on
  exactly that ground, so it is kept in the receipt store only (`STORE-ONLY.sha256` says so). Its content is stated
  here: `bench/xmb/XMB-PREREG.md`, `pushed` on `registration/xmb` at `379d3755`, with the registration's sha256
  `7c2aac79...` (the same bytes the spare read) and that package tree.
- **Code:** experts4bit-qlora 0.58.1 at `379d375580bbe897435602c5ad01f7b7e88323ab` and grouped-nf4-gemm 0.51.0 at
  `30adb1bfa76f95f9ce4a4c29734b8f36de907eca`, with torch 2.8.0+cu128, transformers 5.18.0 and bitsandbytes 0.50.2.
- **Registered first:** `970dffb9`, the registration alone, created `registration/xmb` at 04:56:08Z; `379d3755` was
  pushed at 12:34:48Z (GitHub's record of the branch). The owner line naming this box is on #2245 at 12:35:29Z. The
  launcher started at 12:35:42Z.
- **Model, fixture and recipe:** as the spare's (P140's), loaded in 60.8 s with 48 of 48 MoE layers fast-patched,
  offloaded and on e4b's reentrant checkpoint. The premise passed 72 of 72 with none skipped.
- **Process:** times from `outer.log`: the install from 12:37:29Z, the fetch from 12:39:25Z, the one process from
  12:57:21Z; it exited 0 and the reducer wrote `verdict.json`. Every arm ran its 34 steps without an OOM; the warm-up's
  guards and every step-0 loss are the spare's bits.
- **Medians (s/step), reported, not read:** G1a 2.5327, G2a 2.3489, G4a 1.9893, G4b 1.9613, G2b 2.1293, G1b 2.6483.
- **Cost:** USD 0.554 actual, against the registration's worst case of USD 3.80, for 2,012 s from launch to the
  launcher's finish (12:35:42Z to 13:09:14Z). The instance was destroyed at 13:09:14Z. Under the registration this id is
  consumed and counts as one VOID result; the spare's reading is not VOID, so the lane is not stopped.

## What is here

The same files as the spare's, byte-identical to the box's: `warmup.json`, the six `arm_<tag>.json`, `verdict.json`,
`summary.txt`, `outer.log`, `forensics.txt`, `constraints.txt` and `logs/` (the tripwire, the premise, the install, the
clone, empty, and the box process). The spare's [README](../xmb-5090-2/README.md) says what each holds.

## Checking the verdict

`python bench/xmb/xmb_reduce.py --dir <this directory> --out verdict.json` writes the committed `verdict.json` byte for
byte (sha256 `4915409f4cd2ae6738b3daa2190086037abb42233b8556f3a9f0c8699e168948`), and its stdout is `summary.txt`'s
`XMB_VERDICT` line, under Python 3.11 and 3.15. `tests/test_xmb_results.py` runs it.

## What is not here

`SHA256SUMS` lists all 36 files: the 35 of the box's directory as it was fetched, and `registration.json`. The 19 that
are not committed are in `STORE-ONLY.sha256`, each at the same sha256: `registration.json` (above), and the same 18
kinds as the spare's (`versions.txt`, `logs/fetch.log`, four markers, `ds_manifest.json`, `data.json`, one bytecode
file and nine staged copies of committed code, the kit's three with the bytes of `bench/xmb/` in this tree).

- **No identifiers:** no committed file names an instance, an offer, a machine, a host name, an endpoint or the GPU's
  UUID.
