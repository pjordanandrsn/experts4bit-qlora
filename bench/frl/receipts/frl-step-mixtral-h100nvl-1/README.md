# `frl-step-mixtral-h100nvl-1`: lane FRL's part (b) on Mixtral-8x7B, P5 UNTESTED, P7 HELD, P8 REPORTED

One rented H100 NVL (95,830 MiB, driver 595.91.07, a PCIe link of at most gen 5 x16) on an Intel Xeon Gold 6548Y+ host
with 128 logical CPUs visible and 527,823,060 kB of memory (`forensics.txt`, the process logs). The box is one of the
seven that read FRL's registration ([`FRL-PREREG.md`](../../FRL-PREREG.md),
[Amendment 1](../../FRL-PREREG-AMENDMENT-1.md), #2224), launched on 2026-12-16. P6, the comparison across the two step
boxes, is the lane's: it is read in [`../../RESULTS-frl.md`](../../RESULTS-frl.md).

- **Code:** experts4bit-qlora 0.58.1 at `b2f64d22b6c3e2761e8260ae657cd3217d579e30` and grouped-nf4-gemm 0.51.0 at
  `30adb1bfa76f95f9ce4a4c29734b8f36de907eca`, torch 2.8.0+cu128, transformers 5.18.0 (each receipt's `versions`), and
  bitsandbytes 0.50.2 (the tripwire's line in `summary.txt`). The box's tripwire refused any other commit or pin before
  the model was fetched.
- **Registered first.** `b2f64d22` is the head of the protected branch `registration/frl`, pushed in order: the
  registration alone (`17dd8ca6`, 20:45:30Z), Amendment 1 alone (`b4853eab`, 23:01:49Z), then the kit and the GPU
  pre-flight (`449dc34c`, 23:43:34Z) and the launcher manifests (`b2f64d22`, 23:45:48Z; GitHub's record of the branch).
  The owner line naming the seven boxes is on #2224 at 23:55:44Z, and the runner's log starts at 23:57:55Z
  (`outer.log`). #2228 merged that head at 00:10:37Z on 2026-12-17, as `e769f814`, with the same `bench/frl/` tree.
- **Package:** the launch commit's package tree, `03f28da5`, is `main`'s from `551f0ef5` (#2220) to `a01992fb`: the box
  ran with the package fix for #2218 and without #2225, which changed only the QLoRA footprint estimate, a function this
  lane does not call.
- **Registration record:** `registration.json` is the launcher's record of what the box read and installed. It names
  `bench/frl/FRL-PREREG.md` as `pushed` on `registration/frl`, the launch commit and its package tree;
  `scripts/check_premerge_receipts.py` finds both on `main`. It does not name Amendment 1, which the launch commit holds
  and #2228 merged with it.
- **Model:** `mistralai/Mixtral-8x7B-Instruct-v0.1` at revision `eba92302a2861cdc0098cc54bc9f17cb2c47eb61` (32 layers of
  8 experts, top-2), baked into the NF4 arena on the box (256 rows, 25.4 GB, in 194 s; `logs/bake.log`), every expert in
  VRAM (placement A), e4b's hybrid training path, bf16 compute. The family file the box staged names the family
  (`summary.txt`'s `family:` line).
- **Fixture:** per seed (1689, 2711 and 3733), 1,024 random token ids as 8 x 128 and the adapters re-initialised from a
  CPU generator. Every process of a seed records the same token ids and the same sha256 for all 128 adapter tensors, and
  so does the other step box for each of the three seeds (`frl.adapter_sha256`, `frl.token_ids_sha256`).
- **Processes:** for each seed Rb, Tb, Rf and Tf (R and T the two gather orders, `E4B_HYBRID_TRAIN_GATHER=rows` and
  `tokens`; b and f the two routers), then seed 1689's four again: sixteen processes, each one warm step and eight AdamW
  steps at lr 1e-4 under gradient checkpointing. Every one exited 0 (`summary.txt`). The bake ran from 00:13:57Z on
  2026-12-17, the sixteen from 00:17:15Z, the last starting at 00:33:04Z (`outer.log`); then the reducer wrote the
  verdict: `FRL steps done: 16 of 16 receipts`.
- **Reading:** P5 UNTESTED: the median over the three seeds of the largest loss gap between the two gather orders is
  G_b = 0.0270 under the bf16 router, under the 0.03 that tests P5, so P5 is not tested on this card; under the fp32
  router it is G_f = 0.0418. P7 HELD on both arms; P8 REPORTED. Each arm's repeat (seed 1689's second draw) has its
  first draw's losses at every step, exactly. No process was refused by a binding check (`frl_verdict.json`, `run_void`
  is empty). The numbers are in [`../../RESULTS-frl.md`](../../RESULTS-frl.md).
- **Cost:** USD 1.791 actual, against the registration's worst case of USD 14.25, for 2,294 s from launch to the
  launcher's finish (23:56:53Z to 00:35:07Z on 2026-12-17; the instance was destroyed at 00:35:07Z). The launcher's
  receipt, its teardown proof and its ledger row are only in the receipt store.

## What is here

The files that decide the reading, byte-identical to the box's:

- `receipts/`: the sixteen process receipts, `step_{R,T}_{b,f}_<seed>_<draw>.json`. Each holds the eight losses, each
  step's time and the training-phase peak allocated memory; the module counters and the gather flag; and FRL's `frl`
  block: the router variant, the switch's evidence per layer, the probe's dtype, TF32 at start and at the receipt, the
  seed, the token ids' sha256, the sha256 of every adapter tensor after the re-init, the gate hook's calls and logits
  dtypes per layer, each layer's top-2 sets at the first router call of each step, and the environment.
- `frl_verdict.json`: the reducer's output, written on the box.
- `summary.txt` and `outer.log`: one line per finished step, and the same with the runner's timestamps.
- `forensics.txt`: the GPU, its memory and driver, the PCIe link generation and width, the CPU model, memory and disk.
- `logs/`: the tripwire, the install, the fetch decoder check (`fetch_deps.log`), the family check (empty), the bake,
  the sixteen processes and the reducer.
- `htg_family.env` and `family.vars`: the family file the box staged, which the reducer reads (the same bytes as the
  file of that name in `bench/frl/steps/family-mixtral/` at the launch commit and at `main`), and the runner's reading
  of it.
- `registration.json`: the launcher's record, not a box file.

The fetched directory also held an empty `captures/`, which git does not keep.

## Checking the verdict

`python bench/frl/frl_reduce.py <a copy of this directory>` reads `receipts/` and the staged family file and writes
`frl_verdict.json`. On these files it writes the committed file byte for byte (sha256
`4753cac9f4310d05c452a8a65c9fbf9d2a688fa3dc266c622d1f0f273e86c611`), and its stdout equals `logs/reduce.log`. The
reducer has no output option, so run it on a copy: it writes into the directory it reads. It writes in text mode, so on
Windows the copy has CRLF line endings; on Linux the bytes match. The lane's reading, P6 included, is
`python bench/frl/frl_reduce.py --lane BOX=DIR ...` over the seven boxes' copies.

## What is not here

`SHA256SUMS` lists all 65 files of the box's directory as it was fetched, and `registration.json`. The 21 that are not
committed are in `STORE-ONLY.sha256`, each at the same sha256:

- `versions.txt`, the box's `pip freeze`. Its lines for the image's conda packages carry build paths under a home
  directory, which the public tree does not take on a new line. Every receipt records the versions above.
- `logs/fetch_mixtral.log`, which carries carriage returns from the download's progress output.
- the run's four marker files, and the shared driver's `ds_manifest.json`, which lists datasets this lane does not read
  (the step stage reads random token ids, so the box fetched no dataset).
- three Python bytecode files under `__pycache__/`, written on the box when the processes imported the staged code.
- the eleven staged copies of committed code. Each is the named file at the launch commit and at `e769f814`, and
  `tests/test_receipt_sums.py` checks the second.

The arena (25.4 GB) was never in the fetched directory: the runner baked it outside it and removed it at its exit
(`frl_run_steps.sh`).

- **No identifiers:** no file here names an instance, an offer, a machine, a host name, an endpoint or the GPU's UUID.
