# `xn3-5090-1`: lane XN3's first box (VOID by Amendment 1; its numbers reported, not read)

One rented RTX 5090 (32,607 MiB, driver 580.82.09, a PCIe gen 4 x16 link), on an AMD EPYC 7742 host with 256 logical
CPUs visible under a 61.44-CPU quota and 1,056,602,600 kB of memory (`forensics.txt`, `outer.log`). Vast machine 34351,
the host the spare `xn3-5090-2` also ran on. It was the first box of lane XN3 ([`XN3-PREREG.md`](../../XN3-PREREG.md),
#2253), launched on 2026-12-17. [`../../RESULTS-xn3.md`](../../RESULTS-xn3.md) reads the spare and reports this box's
numbers beside it.

- **Why VOID.** The registration's launch clause reads: "if the lane head's package tree is not `47e45d01`, or `main`'s
  package tree when the kit merges is not the one the box installed, the run is void." This box installed package tree
  `47e45d01` from the lane head `a1e2d486` and launched at 15:55:00Z. While it ran, #2261 (`E4B_DOWN_SKIP`, opt-in) merged
  into `main` at 16:53:22Z and moved `main`'s package tree to `5a782e95`, so `47e45d01` cannot be `main`'s tree when the
  kit merges. [Amendment 1](../../XN3-PREREG-AMENDMENT-1.md) (`079a315e`, pushed alone before the spare existed) records
  that this box is VOID, and that its numbers "are reported beside the spare's, never in their place, and they are not
  read".
- **What did not void it:** the reducer read the run as READ, with no VOID reason: every record present, the pins, 48
  patched modules, 48 offload handles and 48 checkpointed layers, the warm-up's calls and guards, the snapshot and the
  memory at each arm's start, 34 steps with stagings 96 then 95, and the engagement counts. The void comes from the launch
  clause alone.
- **Code:** experts4bit-qlora 0.58.1 at `a1e2d486c798b9b558c228b72d3451366a8091b5` (package tree
  `47e45d012629bdf001bd272866391ec408603b16`) and grouped-nf4-gemm 0.51.0 at `30adb1bfa76f95f9ce4a4c29734b8f36de907eca`,
  with torch 2.8.0+cu128, transformers 5.18.0 and bitsandbytes 0.50.2. The premise passed 72 of 72 with none skipped.
- **Registration record:** the launcher's `registration.json` names `bench/xn3/XN3-PREREG.md` as `pushed` on
  `registration/xn3` at `a1e2d486`, with package tree `47e45d01`. It is kept in the receipt store only
  (`STORE-ONLY.sha256`), so `scripts/check_premerge_receipts.py` does not take this run as a cited one.
- **The owner line** naming this box is on #2253 at 15:54:10Z. The launcher started at 15:55:00Z. Times, from
  `outer.log`: the install from 15:56:26Z, the fetch from 15:58:24Z, the box process from 16:05:51Z.
- **Its reading, not read:** `g = 2` SHIFT_UNSIZED (gap +0.0177, standard error 0.0056), `g = 4` SHIFT_UNSIZED (gap
  +0.0145, standard error 0.0044), `g = 4` against `g = 2` NOT_DISTINGUISHED; answer REAL_UNSIZED.
- **Cost:** USD 2.118 actual, against the registration's worst case of USD 3.80, for 4,778 s from launch to the
  launcher's finish (15:55:00Z to 17:14:38Z). The instance was destroyed at 17:14:35Z. Under the registration's stop rule
  this is one VOID; the spare was not VOID, so the rule (two consecutive VOID or HARNESS_ERROR results) is not met.

## What is here

The same files as the spare's directory, byte-identical to the box's: `warmup.json`, the 38 `arm_<tag>.json` records,
`verdict.json` (the reducer's output, written on the box), `summary.txt`, `outer.log`, `forensics.txt`,
`constraints.txt` and `logs/` (the tripwire, the premise, the install, the clone and the box process's log).

`python bench/xn3/xn3_reduce.py --dir <this directory> --out verdict.json` writes the committed `verdict.json` byte for
byte (sha256 `4fb3408d7a2178dac1e42a37c538497f150218eb2d83495e462b4fe96f9762dc`), with the same caveats as the spare's
([its README](../xn3-5090-2/README.md#checking-the-verdict)); `tests/test_xn3_results.py` runs it.

## What is not here

`SHA256SUMS` lists all 71 files: the 70 of the box's directory as it was fetched, and `registration.json`. The 22 that
are not committed are in `STORE-ONLY.sha256`, each at the same sha256: `registration.json` (above), and the same 21
kinds of file the spare keeps there (`versions.txt`, `logs/fetch.log`, the four markers, `ds_manifest.json`,
`data.json`, three bytecode files and ten staged copies of committed code, each with the bytes of its file in this
tree).

- **No identifiers:** no committed receipt file names an instance, an offer, a host name, an endpoint or the GPU's
  UUID. The records name the box's model cache path under `/root/.cache`.
