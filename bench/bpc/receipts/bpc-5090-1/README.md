# `bpc-5090-1`: lane BPC's box (READ; A1 FALSIFIED, A2 and A3 HELD; Part B not run), void for citation

One RTX 5090 (32,607 MiB, a PCIe gen 5 x16 link) on an Intel Xeon 676X host (`forensics.txt`). This is the only box of lane
BPC ([`BPC-PREREG.md`](../../BPC-PREREG.md), with [Amendment 1](../../BPC-PREREG-AMENDMENT-1.md); #2298), launched on
2026-12-18. Its readings are void for citation (below) and are reported in [`../../RESULTS-bpc.md`](../../RESULTS-bpc.md)
as observations only.

- **Code:** experts4bit-qlora 0.59.0 at `04973cd1790723f84e7ea41359f663b694e142b9` and grouped-nf4-gemm 0.51.0 at
  `30adb1bfa76f95f9ce4a4c29734b8f36de907eca`, with torch 2.8.0+cu128 and transformers 5.18.0 (the tripwire's line in
  `summary.txt`).
- **Registered first.** `04973cd1` is the head of the protected branch `registration/bpc`. Times are from GitHub's record
  of the branch, all on 2026-12-18 (UTC):

  | commit | what | pushed |
  |---|---|---|
  | `d4d09380` | the registration, alone (the branch was created with it) | 19:13:11 |
  | `05434e0d` | the change (`E4B_BACKWARD_PREFETCH_CHUNK_MB`) and the kit | 19:20:20 |
  | `bef449d2` | Amendment 1, alone, after an independent review | 19:36:37 |
  | `2672363f` | the kit and the change as Amendment 1 changes them | 19:43:15 |
  | `04973cd1` | the template's receipts list; this box ran this commit | 19:44:30 |

  The owner line naming this box is on #2298 at 19:47:07Z.
- **Package:** the launch commit's package tree is `29dffcf68daa600c2f49b64bf2b80806837e38f3`: `main`'s plus the change.
  Part B, the only part that reads the change, did not run. The change was not merged (the results took it out), and
  `main`'s package moved after the launch (#2296, #2304, #2308), so that tree was never on `main`'s first-parent history:
  **this run is void for citation** (AGENTS.md §10). Its readings are recorded as observations and cited nowhere.
- **Registration record:** the launcher's `registration.json` names `bench/bpc/BPC-PREREG.md` as `pushed` on
  `registration/bpc`, at the launch commit, with that commit's package tree. It is **store-only** here:
  `scripts/check_premerge_receipts.py` refuses it, rightly and for good, because its package tree was never on `main`.
- **Process:** the CPU floor read 37.86 Mops/s against 26.00. The premise passed 218 of 218, none skipped. Part A ran from
  19:51:03Z (`outer.log`). Its gate closed on A1 FALSIFIED, so the runner reduced and finished without the fetch or Part B.
- **Reading (void for citation, an observation only):** READ. A1 FALSIFIED (the 512 B upload's wait 0.015 ms against
  5.23 ms of copy still to run), A2 HELD, A3 HELD; Q1 and P5 NOT RUN (Part A gate). The REPORTING arms A1k and A3k
  (a 64 KiB upload) waited for the whole copy, with one piece and with 21.
- **Cost:** USD 0.072 actual, against the registration's worst case of USD 3.93.

## What is here

The files that decide the reading, byte-identical to the box's:

- `micro.json`: Part A's parameters, every repetition of every arm (the upload's wait, the copy still to run, the span,
  the copy and piece times, `e2 - s1`), the parsed trace records, the analysis with each arm's verdict and trace checks,
  and the gate.
- `trace_<arm>_<rep>.json`, fifteen: the three profiled repetitions of each arm (A1, A2, A3, A1k, A3k).
- `verdict.json`: the reducer's output, written on the box.
- `summary.txt` and `outer.log`: the runner's lines, the second with its timestamps.
- `forensics.txt`: the GPU, its memory and driver, the PCIe link, the CPU model, memory and disk.
- `constraints.txt`: the install's torch pin.
- `logs/`: the tripwire, the premise, the install (`pip.log`), the clone, Part A (`micro.log`) and the gate.

`SHA256SUMS` lists every file of the run and the launcher's `registration.json`; `STORE-ONLY.sha256` lists the 23 kept
only in the private receipt store, each with its reason (the launcher's `registration.json`, above; the
installed-package list, which carries a home-directory path; the run's markers; the unread datasets manifest and the
data slice; bytecode caches; and the staged copies of code, each byte-identical to its file in this tree at the launch
commit).

## Checking the verdict

`python bench/bpc/bpc_reduce.py --dir <this directory> --out verdict.json` recomputes Part A from `micro.json` and writes
the committed `verdict.json` byte for byte (sha256 `2f7b77ba4f34c271…`; the full digest is in `SHA256SUMS`). Its stdout is
`summary.txt`'s `BPC_VERDICT` line. `tests/test_bpc_results.py` checks it.
