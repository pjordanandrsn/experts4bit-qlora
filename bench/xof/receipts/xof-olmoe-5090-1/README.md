# `xof-olmoe-5090-1`: lane XOF's reading (READ; questions 1 and 2 PASS, question 3 NOISE)

One RTX 5090 (32,607 MiB, a PCIe gen 4 x16 link) on an AMD EPYC 7713 host (`forensics.txt`). This is the only box of lane
XOF ([`XOF-PREREG.md`](../../XOF-PREREG.md), with [Amendment 1](../../XOF-PREREG-AMENDMENT-1.md); #2292), launched on
2026-12-18, and the box the lane reads. The reading is in [`../../RESULTS-xof.md`](../../RESULTS-xof.md).

- **Code:** experts4bit-qlora 0.59.0 at `121d5536cf6425affe2b8bc29da520a8a6e5b963` and grouped-nf4-gemm 0.51.0 at
  `30adb1bfa76f95f9ce4a4c29734b8f36de907eca`, with torch 2.8.0+cu128 and transformers 5.18.0 (the tripwire's line in
  `summary.txt`, and each record's `versions`).
- **Registered first.** `121d5536` is the head of the protected branch `registration/xof`. Times are from GitHub's record
  of the branch, all on 2026-12-18 (UTC):

  | commit | what | pushed |
  |---|---|---|
  | `ae7448d5` | the registration, alone (the branch was created with it) | 15:40:04 |
  | `a24662e5`, `354b5831` | the kit, then its runner's disk floor on its own line | 15:53:22, 15:54:24 |
  | `97ea8081` | Amendment 1, alone, after an independent review | 16:06:20 |
  | `733c29d5` | the kit as Amendment 1 changes it | 16:14:57 |
  | `fdd033db` | `main` (`63e35e49`) merged in | 16:15:13 |
  | `121d5536` | `main` (`db20b0ca`) merged in; this box ran this commit | 17:24:46 |

  The owner line naming this box is on #2292 at 17:28:13Z.
- **Package:** the launch commit's package tree is `7105ac5b0e6b8b018879e207627d736bd61899cd`, `main`'s at `db20b0ca`.
  The lane changes no package code: the dispatch is `layer_major_step(..., moe_group=g)` (#2246) and the fp32 router is
  lane FRL's bench switch, `bench/frl/frl_router.py`, staged with the bytes it has on `main`.
- **Registration record:** `registration.json` is the launcher's record of what the box read and installed. It names
  `bench/xof/XOF-PREREG.md` as `pushed` on `registration/xof`, at the launch commit, with that commit's package tree.
- **Model:** `allenai/OLMoE-1B-7B-0924-Instruct` at revision `7f1c97f440f06ce36705e4f2b843edb5925f4498`, loaded as
  `OlmoeForCausalLM` in 28.0 s (fp32 router) and 22.6 s (bf16 router), each with 16 of 16 MoE layers fast-patched and
  offloaded (`summary.txt`'s `XOF_LOAD`).
- **Process:** the premise (Amendment 1's four files, XMF's for OLMoE) passed 82 of 82 with none skipped. Then two
  processes, each one load with its router, XMB's warm-up and its draws:
  - **the fp32 router**, 20 rounds of `g` = 1, 2, 4 (odd rounds 1, 2, 4; even rounds 4, 2, 1), 60 arms `F<g>-<round>`;
  - **the bf16 router**, 20 draws of `g = 1`, arms `B1-01` to `B1-20`. Its deadline did not stop it.

  Times, from `outer.log`: the install from 17:29:43Z, the fetch from 17:33:50Z, the fp32 process from 17:35:06Z, the
  bf16 process from 18:09:02Z. Both exited 0 and the reducer wrote `verdict.json`.
- **Reading:** READ. Under the fp32 router, `g = 4` against `g = 1` reads **NOISE** (gap +0.00015, standard error 0.0017)
  and `g = 2` against `g = 1` **NOISE** (gap +0.00023, standard error 0.0017): questions 1 and 2 **PASS**. Question 3, the
  fp32 router's `g = 1` against the bf16 router's, reads **NOISE** (gap +0.0021, standard error 0.0018). Every condition
  Amendment 1 puts on question 3 held.
- **Cost:** USD 0.781 actual, against the registration's worst case of USD 2.90.

## What is here

The files that decide the reading, byte-identical to the box's:

- `warmup_fp32.json` and `warmup_bf16.json`: each process's load counts, the warm-up's calls with each guard's reading,
  the untrained held-out loss, the adapter snapshot's hash and the plan and held-out rows' hashes.
- `router_fp32.json` and `router_bf16.json`: FRL's receipt as each process last wrote it: the switch, TF32 at start and
  at the receipt, the staged copies' hashes, the rounds run and whether the deadline stopped it.
- `arm_<tag>.json`, 80 records: the fp32 process's 60 (`F<g>-<round>`) and the bf16 process's 20 (`B1-<round>`). Each
  holds every step's records, step 0's adapter-gradient comparison against that process's first `g = 1` arm, the
  held-out loss as a float and as hex, and the calls each layer's router served during the arm.
- `verdict.json`: the reducer's output, written on the box.
- `summary.txt` and `outer.log`: the runner's lines, the second with its timestamps.
- `forensics.txt`: the GPU, its memory and driver, the PCIe link, the CPU model, memory and disk.
- `constraints.txt`: the install's torch pin.
- `logs/`: the tripwire, the premise, the install (`pip.log`), the clone and each process's log.
- `registration.json`: the launcher's record, not a box file.

`SHA256SUMS` lists every file of the run; `STORE-ONLY.sha256` lists the 29 kept only in the private receipt store, each
with its reason (the installed-package list, which carries a home-directory path; the fetch log, which carries carriage
returns; the run's markers; the unread datasets manifest and the data slice; bytecode caches; and the staged copies of
code, each byte-identical to its file in this tree).

## Checking the verdict

`python bench/xof/xof_reduce.py --dir <this directory> --out verdict.json` reads the warm-up, router and arm records and
writes the verdict. It writes the committed `verdict.json` byte for byte (sha256
`0f9eb27d83220d4f0cef76101f24ed2c31ff503c0db6806a2e3ff97a4d6eb8bf`) on Linux, the box's platform and CI's, and on macOS,
and its stdout is `summary.txt`'s `XOF_VERDICT` line. `tests/test_xof_results.py` checks it.
