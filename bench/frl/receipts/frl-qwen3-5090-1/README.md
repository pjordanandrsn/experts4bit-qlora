# `frl-qwen3-5090-1`: lane FRL's part (a) on Qwen3-30B-A3B, P1 FALSIFIED, P2 and P3 REPORTED

One rented RTX 5090 (32,607 MiB, driver 615.71.09, a PCIe link of at most gen 4 x16) on an AMD Ryzen Threadripper 3960X
host with 48 logical CPUs visible and 263,786,072 kB of memory (`forensics.txt`, the process logs). The box is one of
the seven that read FRL's registration ([`FRL-PREREG.md`](../../FRL-PREREG.md),
[Amendment 1](../../FRL-PREREG-AMENDMENT-1.md), #2224), launched on 2026-12-16.

- **Code:** experts4bit-qlora 0.58.1 at `b2f64d22b6c3e2761e8260ae657cd3217d579e30`, torch 2.8.0+cu128, transformers
  5.18.0, bitsandbytes 0.50.2; grouped-nf4-gemm not installed (nothing part (a) measures uses it). Every receipt records
  these in its `versions` block, and the box's tripwire refused any other commit or pin before the model was fetched.
- **Registered first.** `b2f64d22` is the head of the protected branch `registration/frl`, pushed in order: the
  registration alone (`17dd8ca6`, 20:45:30Z), Amendment 1 alone (`b4853eab`, 23:01:49Z), then the kit and the GPU
  pre-flight (`449dc34c`, 23:43:34Z) and the launcher manifests (`b2f64d22`, 23:45:48Z; GitHub's record of the branch).
  The owner line naming the seven boxes is on #2224 at 23:55:44Z, and the runner's log starts at 23:59:53Z
  (`outer.log`). #2228 merged that head at 00:10:37Z on 2026-12-17, as `e769f814`, with the same `bench/frl/` tree.
- **Package:** the launch commit's package tree, `03f28da5`, is `main`'s from `551f0ef5` (#2220) to `a01992fb`: the box
  ran with the package fix for #2218 and without #2225, which changed only the QLoRA footprint estimate, a function this
  lane does not call.
- **Registration record:** `registration.json` is the launcher's record of what the box read and installed. It names
  `bench/frl/FRL-PREREG.md` as `pushed` on `registration/frl`, the launch commit and its package tree;
  `scripts/check_premerge_receipts.py` finds both on `main`. It does not name Amendment 1, which the launch commit holds
  and #2228 merged with it.
- **Model:** `Qwen/Qwen3-30B-A3B` at revision `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39` (48 layers of 128 experts,
  top-8), loaded as lane RFM loads it: NF4 experts resident on the card on e4b's per-expert reference loop, every other
  weight in bf16. With no staged family file the kit reads Qwen3-30B-A3B, as registered for this box.
- **Fixture:** the first 2,048 token ids of `ds_alpaca.json` (sha256 `5324987a...`, the registered value) as 8 x 256,
  tokenized with the family's own tokenizer; their sha256 is
  `0b89647526ed3775c63f5152a881f5e6b52b0d9d00d6dd8d128cdc8129cb400a` in all eight receipts.
- **Processes:** R1, C1, R2 and C2 under `FRL_ROUTER=bf16` (the stock router), then the same four under `fp32` (each
  router's frozen fp32 copy), each its own process with its own receipt. Every one exited 0 (`summary.txt`). The eight
  ran from 00:13:30Z on 2026-12-17, the last starting at 00:18:36Z (`outer.log`); then the reducer wrote the verdict:
  `FRL routes done: 8 of 8 receipts`.
- **Reading:** P1 FALSIFIED: the fp32 router's local flips are 1,213 against the bf16 router's 2,157, a ratio of 0.562,
  and the exact 95% interval of that ratio runs from 0.524 to 0.604 against the bar of 0.5. P2 and P3 REPORTED. No
  process was refused by a binding check (`frl_verdict.json`, `run_void` is empty). The numbers are in
  [`../../RESULTS-frl.md`](../../RESULTS-frl.md).
- **Cost:** USD 0.421 actual, against the registration's worst case of USD 3.60, for 1,343 s from launch to the
  launcher's finish (23:58:11Z to 00:20:34Z; the instance was destroyed at 00:20:33Z). The launcher's receipt, its
  teardown proof and its ledger row are only in the receipt store.

## What is here

The files that decide the reading, byte-identical to the box's:

- `receipts/`: the eight process receipts (`rfm-proc/1`, with FRL's `frl` block), `route_{R,C}_{1,2}_{b,f}.json` (`_b`:
  `FRL_ROUTER=bf16`; `_f`: `fp32`). Each holds, per pass (the full pass and the two local passes) and layer, the
  router's top-8 sets, the sha256 of its logits and their dtype. The bf16 processes also hold the fp32 shadow's sets
  (`shadow_sets_hex`); each R1 holds its margins per decision. The `frl` block holds the switch's evidence per layer
  (calls, logits counted and exactly-bf16 among them, dtypes, the copy's weight), the probe's dtype, TF32 at start and
  at the receipt, and the sha256 of the copied files the process ran.
- `frl_verdict.json`: the reducer's output, written on the box.
- `summary.txt` and `outer.log`: one line per finished step, and the same with the runner's timestamps.
- `forensics.txt`: the GPU, its memory and driver, the PCIe link generation and width, the CPU model, memory and disk.
- `logs/`: the tripwire, the install, the fetch decoder check (`fetch_deps.log`), the dataset, the eight processes and
  the reducer.
- `registration.json`: the launcher's record, not a box file.

## Checking the verdict

`python bench/frl/frl_reduce.py <a copy of this directory>` reads `receipts/` and writes `frl_verdict.json`. On these
files it writes the committed file byte for byte (sha256
`02cd9f61cf3ec33b9ce65a24f76b61fcb1d576e5367d3a4ca36c8a4b425188f8`), and its stdout equals `logs/reduce.log`. The
reducer has no output option, so run it on a copy: it writes into the directory it reads. It writes in text mode, so on
Windows the copy has CRLF line endings; on Linux the bytes match.

## What is not here

`SHA256SUMS` lists all 46 files of the box's directory as it was fetched, and `registration.json`. The 21 that are not
committed are in `STORE-ONLY.sha256`, each at the same sha256:

- `versions.txt`, the box's `pip freeze`. Its lines for the image's conda packages carry build paths under a home
  directory, which the public tree does not take on a new line. Every receipt records the versions above.
- `logs/fetch_qwen3.log`, which carries carriage returns from the download's progress output.
- `data/ds_alpaca.json`, the dataset the fixture is cut from. `bench/tp4/tp4_alpaca.py` builds it from a public dataset
  at a pinned revision, and its sha256 is the registered one.
- the run's four marker files, and the shared driver's `ds_manifest.json`, which lists datasets this lane does not read.
- two Python bytecode files under `__pycache__/`, written on the box when the processes imported the staged code.
- the eleven staged copies of committed code. Each is the named file at the launch commit and at `e769f814`, and
  `tests/test_receipt_sums.py` checks the second.

R1's two work files (its saved layer inputs and logits) were never in the fetched directory: the runner kept them
outside it and removed them at its exit (`frl_run_routes.sh`). Their sha256 are in every receipt of the variant
(`r1_files`), and the reducer checks that each process records R1's.

- **No identifiers:** no file here names an instance, an offer, a machine, a host name, an endpoint or the GPU's UUID.
