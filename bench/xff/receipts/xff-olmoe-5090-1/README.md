# `xff-olmoe-5090-1`: lane XFF on OLMoE-1B-7B-0924-Instruct (P2 HELD, P4 HELD, P5 HELD)

One rented RTX 5090 (32,607 MiB, driver 620.73.04, a PCIe gen 4 x16 link), on an AMD EPYC 7642 host with 192 logical CPUs
visible and 1,056,624,604 kB of memory (`forensics.txt`). It is lane XFF's OLMoE box ([`XFF-PREREG.md`](../../XFF-PREREG.md),
#2275), launched on 2026-12-18. The reading is in [`../../RESULTS-xff.md`](../../RESULTS-xff.md).

- **Code:** experts4bit-qlora 0.59.0 at `b257d237f3d855695816f3b51f2b5f2fbd6757c7` and grouped-nf4-gemm 0.51.0 at
  `30adb1bfa76f95f9ce4a4c29734b8f36de907eca`, with torch 2.8.0+cu128, transformers 5.18.0 and bitsandbytes 0.50.2 (the
  tripwire's line in `summary.txt`, and each record's `versions`).
- **Registered first.** `b257d237` is `registration/xff` (the registration, alone at `27ad5ee4`, then the kit and
  Amendment 1) with `main` at `40fe40169f7f5a3dd93bbef988fd74c5e4de6bfd`, the 0.59.0 release, merged in, pushed at
  13:59:41Z. The owner line naming this box is on #2275 at 14:00:34Z. The launcher started at 14:06:01Z.
- **Package:** the launch commit's package tree is `c21188d671c957f6619012384234d92f5826b0fb`, `main`'s. The lane changes
  no package code.
- **Registration record:** `registration.json` names `bench/xff/XFF-PREREG.md` as `pushed` on `registration/xff`, at the
  launch commit, with that commit's package tree.
- **Model:** `allenai/OLMoE-1B-7B-0924-Instruct` at revision `7f1c97f440f06ce36705e4f2b843edb5925f4498`, its experts in
  NF4 and offloaded, loaded in 30.3 s (bf16) and 31.1 s (fp32), each with 16 of 16 MoE layers fast-patched and offloaded.
- **Fixture:** step 0 of XMB's plan from P140's data (alpaca `train[:400]`, checked against its sha256 `68e3d31c...`
  before the fetch), tokenized by OLMoE's tokenizer: four micro-batches of 128, 192, 350 and 508 positions carrying 811
  real tokens.
- **Process:** the premise passed 72 of 72 with none skipped. Then two processes, `bf16` and then `fp32`, each: the load,
  FRL's switch, the warm-up at `g` = 1, 2 and 4, the recorded passes G1a G2 G4 G1b, and the replay R1 R2 R4. Times,
  from `outer.log`: the install from 14:07:48Z, the fetch from 14:10:10Z, the bf16 process from 14:11:09Z, the fp32
  process from 14:12:13Z. Both exited 0 and the reducer wrote `verdict.json`.
- **Reading:** P0 HELD under both routers; P1 REPORTED; **P2 HELD** (0 fp32 accumulated flips at `g = 4` against 603);
  P3 REPORTED; **P4 HELD** (the fp32 gap 0 against 0.02095688974049355); **P5 HELD**.
- **Cost:** USD 0.233 actual, against the registration's worst case of USD 2.40, from 14:06:01Z to the launcher's finish
  at 14:13:39Z. The launcher's receipt, its teardown proof and its ledger row are only in the receipt store.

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

`python bench/xff/xff_reduce.py --family olmoe --dir <this directory> --out verdict.json` reads the two records and
writes the verdict; it imports FRL's rule from `bench/frl/frl_reduce.py` and the family table from
`bench/xff/xff_family.py`, the files the box staged beside it. On Linux it writes the committed `verdict.json` byte for
byte (sha256 `71e357e5b45e038c7bd528bd1bfc0f7796782e4e95ecfe5da54c018337b1551b`), and its stdout is `summary.txt`'s `XFF_VERDICT` line (checked under Python 3.11, the box's and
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
