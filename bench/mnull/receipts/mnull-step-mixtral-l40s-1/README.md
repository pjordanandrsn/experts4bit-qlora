# `mnull-step-mixtral-l40s-1`: lane MNULL on Mixtral-8x7B, P1 HELD, P2 HELD, P3 REPORTED

One rented L40S (46,068 MiB, driver 615.71.09, a PCIe link of at most gen 4 x16), on an AMD EPYC 9474F host with 96
logical CPUs visible and 1,056,525,976 kB of memory (`forensics.txt`, the process logs). This is the one box that reads
MNULL's registration ([`MNULL-PREREG.md`](../../MNULL-PREREG.md), [Amendment 1](../../MNULL-PREREG-AMENDMENT-1.md),
#2238). It was launched on 2026-12-17. The reading is in [`../../RESULTS-mnull.md`](../../RESULTS-mnull.md).

- **Code:** experts4bit-qlora 0.58.1 at `754213a042226ed4f6716bb799d18b81e4ec87d9` and grouped-nf4-gemm 0.51.0 at
  `30adb1bfa76f95f9ce4a4c29734b8f36de907eca`, with torch 2.8.0+cu128, transformers 5.18.0 and bitsandbytes 0.50.2 (the
  tripwire's line in `summary.txt`, and each receipt's `versions`). The tripwire also checked three things before the
  model was fetched: that `engines/hybrid_train.py` and `engines/batched.py` are the registration's bytes, that
  `_train_forward`'s source is the registered one, and that arm N's two lines occur once each.
- **Registered first.** `754213a0` is the head of the protected branch `registration/mnull`, pushed in this order (times
  from GitHub's record of the branch):

  | commit | what | pushed (2026-12-17, UTC) |
  |---|---|---|
  | `ea3b3d58` | the registration, alone | 03:39:30 |
  | `55ae0b25` | the kit | 03:44:21 |
  | `bb53b215` | Amendment 1, alone | 03:45:26 |
  | `754213a0` | the reducer's descent table | 03:48:07 |

  The owner line naming this box is on #2238 at 03:50:22Z. The launcher started at 03:50:37Z.
- **Package:** the launch commit's package tree is `5df6e60c90d25687f7b17c66bc6b8fdf3cfaba86`. That is `main`'s tree at
  `95748d1c` and at the head this pull request is based on.
- **Registration record:** `registration.json` is the launcher's record of what the box read and installed. It names
  `bench/mnull/MNULL-PREREG.md` as `pushed` on `registration/mnull`, along with the launch commit and its package tree.
  Amendment 1 is in the launch commit's tree.
- **Model:** `mistralai/Mixtral-8x7B-Instruct-v0.1` at revision `eba92302a2861cdc0098cc54bc9f17cb2c47eb61` (32 layers of
  8 experts, top-2). It was fetched once (87 GB) and baked into the NF4 arena on the box (256 rows, 25.4 GB, in 211 s;
  `logs/bake.log`), with every expert in VRAM (placement A), on e4b's hybrid training path with bf16 compute and the
  stock bf16 router.
- **Fixture:** per seed (1689, 2711 and 3733), 1,024 random token ids as 8 x 128, with the adapters re-initialised from a
  CPU generator. Every process of a seed records the same token ids and the same sha256 for all 128 adapter tensors.
- **Processes:** for each seed, arms A (expert gather), B (token gather) and N (expert gather with the MoE input
  gradient's fold rounded once), then seed 1689's three again. That is twelve processes. Each ran one warm step and
  eight AdamW steps at lr 1e-4 under gradient checkpointing, and each exited 0 (`summary.txt`). Times, from `outer.log`:
  - the install from 03:51:56Z;
  - the fetch from 03:52:54Z;
  - the bake from 04:10:09Z;
  - the twelve processes from 04:13:45Z, the last starting at 04:39:50Z;
  - then the reducer: `MNULL steps done: 12 of 12 receipts`.
- **Reading:**
  - **P1 HELD:** `G_N` = 0.1151 against `G_B` = 0.0819, so `G_N >= G_B / 3`.
  - **P2 HELD:** `G_N` > 0.01.
  - **P3 REPORTED.**
  - **Gates:** G1 to G4 all pass. Arm A's 24 first-draw losses are FRL's `frl-step-mixtral-l40s-1` arm-R losses exactly,
    and arm B's are FRL's arm-T losses exactly.
  - No process was refused by a binding check (`run_void` is empty in `mnull_verdict.json`).
- **Cost:** USD 0.95 actual, against the registration's worst case of USD 5.00, for 3,148 s from launch to the launcher's
  finish (03:50:37Z to 04:43:05Z). The instance was destroyed at 04:43:04Z. The launcher's receipt, its teardown proof and
  its ledger row are only in the receipt store.

## What is here

The files that decide the reading, byte-identical to the box's:

- `receipts/`: the twelve process receipts, `step_{A,B,N}_<seed>_<draw>.json`. Each holds:
  - the eight losses, each step's time and the training-phase peak;
  - the module counters and the gather flag;
  - FRL's `frl` block: the stock router's evidence, TF32, the seed, the token ids' and adapters' sha256, and each layer's
    top-2 sets per step;
  - inside it, MNULL's `mnull` block:
    - the arm;
    - arm N's evidence: the installed and patched sources' sha256, its forward and backward call counts, and the
      shadow's 288 rows;
    - the sha256 of every adapter's gradient and value after measured steps 1 and 2;
    - the kit files' sha256.
- `mnull_verdict.json`: the reducer's output, written on the box.
- `summary.txt` and `outer.log`: one line per finished step, and the same with the runner's timestamps.
- `forensics.txt`: the GPU, its memory and driver, the PCIe link, the CPU model, memory and disk.
- `logs/`: the tripwire, the install, the fetch decoder check, the family check (empty), the bake, the twelve processes
  and the reducer.
- `htg_family.env` and `family.vars`:
  - `htg_family.env` is the family file the box staged, which the reducer reads. It has the same bytes as
    `bench/frl/steps/family-mixtral/htg_family.env`.
  - `family.vars` is the runner's reading of it.
- `registration.json`: the launcher's record, not a box file.

The fetched directory also held empty `captures/` and `data/` directories, which git does not keep.

## Checking the verdict

`python bench/mnull/mnull_reduce.py <a copy of this directory>` reads `receipts/` and the staged family file and writes
`mnull_verdict.json`. It writes into the directory it reads, so run it on a copy.

- **Python 3.11 (the box's), on any platform:** it writes the committed file byte for byte (sha256
  `616fbf80286ded81dcde52810a3778dc3fd32928baa5bc808dbac4bc848a0b33`), and its stdout equals `logs/reduce.log`.
- **Python 3.12 and later:** `sum()` over floats is compensated there (Python 3.12's change), so 15 descriptive floats
  differ in their last digit. They are the per-step `rel_l2_A_N`, `rel_l2_A_B` and `rms_d_over_p` under
  `numbers.P3.shadow`. Every verdict, gate and graded number is the same.
  - Checked on macOS (Python 3.14) and on Linux (Python 3.12): the same 15 floats differ.
  - With a left-to-right `sum()` swapped into the reducer, both platforms write the committed bytes.
- **Line endings:** it writes in text mode, so on Windows the output has CRLF line endings.
- **The test:** `tests/test_mnull_results.py` runs the re-derivation both ways.

## What is not here

`SHA256SUMS` lists all 62 files: the 61 of the box's directory as it was fetched, and `registration.json`. The 25 that
are not committed are in `STORE-ONLY.sha256`, each at the same sha256:

- **`versions.txt`**, the box's `pip freeze`. Its lines for the image's conda packages carry build paths under a home
  directory, which the public tree does not take on a new line.
- **`logs/fetch_mixtral.log`**, which carries carriage returns from the download's progress output.
- **The run's four marker files**, and the shared driver's `ds_manifest.json`. The latter lists datasets this lane does
  not read.
- **Five Python bytecode files** under `__pycache__/`.
- **Thirteen staged copies of committed code:**
  - nine have the bytes of their files at `main`'s `31031150`;
  - four are this lane's kit, with the bytes of `bench/mnull/` in this tree.

The arena (25.4 GB) was never in the fetched directory: the runner baked it outside it and removed it at its exit.

- **No identifiers:** no file here names an instance, an offer, a machine, a host name, an endpoint or the GPU's UUID.
