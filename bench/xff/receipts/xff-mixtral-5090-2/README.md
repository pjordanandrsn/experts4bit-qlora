# `xff-mixtral-5090-2`: lane XFF on Mixtral-8x7B-Instruct-v0.1 (P2 FALSIFIED, P4 HELD, P5 FALSIFIED)

One rented RTX 5090 (32,607 MiB, driver 620.73.04, a PCIe gen 4 x16 link), on an AMD EPYC 7642 host with 192 logical CPUs
visible and 1,056,624,604 kB of memory (`forensics.txt`), the same host as `xff-olmoe-5090-1`. It is lane XFF's Mixtral
box ([`XFF-PREREG.md`](../../XFF-PREREG.md), #2275), the spare after `xff-mixtral-5090-1`
([Amendment 2](../../XFF-PREREG-AMENDMENT-2.md)), launched on 2026-12-18. The reading is in
[`../../RESULTS-xff.md`](../../RESULTS-xff.md).

- **Code:** experts4bit-qlora 0.59.0 at `3b0458bdf76aef2869a44b0763013878b7518ede` and grouped-nf4-gemm 0.51.0 at
  `30adb1bfa76f95f9ce4a4c29734b8f36de907eca`, with torch 2.8.0+cu128, transformers 5.18.0 and bitsandbytes 0.50.2.
- **Registered first.** `3b0458bd` is `registration/xff` after the merge of `main` at `40fe4016` (`b257d237`, 13:59:41Z),
  Amendment 2 (`c37eaa09`, pushed alone at 14:17:13Z) and the token check's fix (`3b0458bd`, 14:17:23Z; the same change as
  #2285). The owner line naming this box is on #2275 at 14:17:40Z. The launcher started at 14:18:58Z.
- **Package:** the launch commit's package tree is `c21188d671c957f6619012384234d92f5826b0fb`, `main`'s. Neither the
  amendment nor the fix touches package code (the fix is the controller's `bench/common/token_scope.py`).
- **Registration record:** `registration.json` names `bench/xff/XFF-PREREG.md` as `pushed` on `registration/xff`, at the
  launch commit, with that commit's package tree.
- **`xff-mixtral-5090-1`** refused before its install (no Hugging Face token staged; HARNESS_ERROR, USD 0.022, nothing
  measured), consumed under the flicker rule. Its receipt is only in the receipt store.
- **Model:** `mistralai/Mixtral-8x7B-Instruct-v0.1` at revision `eba92302a2861cdc0098cc54bc9f17cb2c47eb61`, its experts in
  NF4 and offloaded, loaded in 113.1 s (bf16) and 110.6 s (fp32), each with 32 of 32 MoE layers fast-patched and
  offloaded.
- **Fixture:** step 0 of XMB's plan from P140's data (alpaca `train[:400]`, checked against its sha256 `68e3d31c...`),
  tokenized by Mixtral's tokenizer: four micro-batches of 136, 206, 358 and 532 positions carrying 861 real tokens.
- **Process:** the premise passed 72 of 72 with none skipped. Then the two processes as on OLMoE. Times, from
  `outer.log`: the install from 14:20:30Z, the fetch from 14:22:51Z (87 GB), the bf16 process from 14:33:16Z, the fp32
  process from 14:36:31Z. Both exited 0 and the reducer wrote `verdict.json`.
- **Reading:** P0 HELD under both routers; P1 REPORTED; **P2 FALSIFIED** (232 fp32 accumulated flips at `g = 4` against
  257, r = 0.9027); P3 REPORTED; **P4 HELD** (the fp32 gap 0.0032813865060157764 against 0.0068719000109949725);
  **P5 FALSIFIED** (230 and 232 accumulated, 0 and 0 local).
- **Cost:** USD 1.219 actual, against the registration's worst case of USD 4.00, from 14:18:58Z to the launcher's finish
  at 14:40:45Z. The launcher's receipt, its teardown proof and its ledger row are only in the receipt store.

## What is here

The files that decide the reading, byte-identical to the box's:

- `xff_bf16.json` and `xff_fp32.json`: one record per process. The load's counts, the fixture, the switch's evidence, the
  warm-up's three calls with each guard's reading, the four recorded passes (per layer: the comparisons against G1a, and
  G4 against G2, as changed-row indices; hashes; the logits' and weights' dtypes; the losses as hex; the change's
  dispatch counts), G1a's boundary logits, the replay, and the receipt.
- `verdict.json`: the reducer's output, written on the box.
- `summary.txt` and `outer.log`: the runner's lines, the second with its timestamps and the host facts.
- `forensics.txt`: the GPU, its memory and driver, the PCIe link, the CPU model, memory and disk.
- `constraints.txt`: the install's torch pin.
- `logs/`: the tripwire, the premise, the install (`pip.log`), the clone (empty), the family check and each process's log.
- `registration.json`: the launcher's record, not a box file.

## Checking the verdict

`python bench/xff/xff_reduce.py --family mixtral --dir <this directory> --out verdict.json` reads the two records and
writes the verdict; it imports FRL's rule from `bench/frl/frl_reduce.py` and the family table from
`bench/xff/xff_family.py`, the files the box staged beside it. On Linux it writes the committed `verdict.json` byte for
byte (sha256 `528a810e1f781e6dd2ffb474e884940b8a5c17fb84597a09a46437ca70987f2b`), and its stdout is `summary.txt`'s `XFF_VERDICT` line (checked under Python 3.11, the box's and
CI's). Off Linux the platform's maths library can move the last digits of the reported interval ends (FRL's exact
interval runs through `math.lgamma`, `math.exp` and `math.log1p`); no verdict reads them. `tests/test_xff_results.py` runs
the re-derivation.

## What is not here

`SHA256SUMS` lists all 42 files: the 41 of the box's directory as it was fetched, and `registration.json`. The 27 that
are not committed are in `STORE-ONLY.sha256`, each at the same sha256:

- **`versions.txt`**, the box's `pip freeze`. Its numpy line carries a conda build path under a home directory, which the
  public tree does not take on a new line. The versions that matter are in every record's `versions` and in the
  tripwire's line.
- **`logs/fetch.log`**, which carries carriage returns from the download's progress output.
- **The run's four marker files**, and the shared driver's `ds_manifest.json`, which lists datasets this lane does not
  read.
- **`data.json`**, the staged data slice, at the registered sha256.
- **Five Python bytecode files** under `__pycache__/`.
- **Fourteen staged copies of committed code:** nine shared files (FRL's `frl_router.py` and `frl_reduce.py`, XFR's
  `xfr_box.py`, P140's box, TC1's runner pieces and the data helpers) and this lane's `xff_box.py`, `xff_family.py`,
  `xff_reduce.py`, `xff_run.sh` and the family's `xff_family.env`, each with the bytes of its file in this tree.

The checkpoint was fetched into the box's cache, outside the fetched directory.

- **No identifiers:** no committed receipt file names an instance, an offer, a host name, an endpoint or the GPU's
  UUID. The records name the box's model cache path under `/root/.cache`.
