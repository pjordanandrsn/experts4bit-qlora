# HTG, Amendment 7 (2026-12-16, before its boxes start): three more families

A sibling of `HTG-PREREG.md` and its earlier amendments, none of which is edited. Committed alone, before the harness
change it describes. No bar moves: P4's bar scales with the copy, as Amendment 5 scaled it.

Read against experts4bit-qlora `bdbc3782699c2dbdac3bfc1f7772a8990630aeb7` (Amendment 6's branch with `main` at
`5e3ed7eba8709c2ada77d506fb19b2ab73d8475b`, which holds #2207, merged in) and grouped-nf4-gemm
`30adb1bfa76f95f9ce4a4c29734b8f36de907eca` (Amendment 1's pin). Every box so far read Qwen3-30B-A3B, and the default
flip proposed in #2205 rests on that one family. This amendment registers the same reading on three more families,
before any of their boxes starts.

## The families

| `HTG_FAMILY` | model at revision | layers / experts / top-k | hidden / expert I | stock epilogue | modules bound |
|---|---|---|---|---|---|
| `olmoe` | `allenai/OLMoE-1B-7B-0924-Instruct` at `7f1c97f440f06ce36705e4f2b843edb5925f4498` | 16 / 64 / 8 | 2,048 / 1,024 | yes | 16 |
| `mixtral` | `mistralai/Mixtral-8x7B-Instruct-v0.1` at `eba92302a2861cdc0098cc54bc9f17cb2c47eb61` | 32 / 8 / 2 | 4,096 / 14,336 | yes, through the loader's `w1`/`w3`/`w2` fusion | 32 |
| `qwen36` | `Qwen/Qwen3.6-35B-A3B` at `995ad96eacd98c81ed38be0c5b274b04031597b0` | 40 / 256 / 8 | 2,048 / 512 | yes, for the routed experts | 40 |
| refused | `openai/gpt-oss-20b` at `6cee5e81ee83917806bbde320786a8fb61efebee` | 24 / 32 / 4 | 2,880 / 2,880 | no | none: no box |

- **Where the numbers come from.** The revisions are the repository's existing pins (`bench/d0s/d0s_run.sh:24`,
  `bench/fam/fam_run.sh:168,170`, `tests/fixtures/topology_controls/SOURCES.json`). The Hub API answers each one with
  the same commit and no gate. Each revision's `config.json` is byte-identical to the one under
  `tests/fixtures/topology_controls/`, and the counts above are read from it (Qwen3.6 from its `text_config`).
- **Stock epilogue.** For all three the loader builds a stock `Experts4bit` with `has_gate` and SiLU (the configs'
  `hidden_act`): gate block before up block, `[2I, H]`, no bias, no clamp. `assert_stock_epilogue` (`lora.py:364`)
  passes it where the kit's `arena_train=True` load checks it (`loader.py:1691-1706`), and `enable_hybrid_train` checks
  it again (`engines/hybrid_train.py:434`). Qwen3.6's shared expert (I 512) and its 30 Gated DeltaNet layers are bf16
  modules outside the experts module; arm T does not touch them.
- **gpt-oss is refused, not measured.** Its per-expert biases and clamped GLU (`swiglu_limit` 7.0) fail the same check,
  so the `arena_train=True` load refuses it (`tests/test_epilogue_contract.py:394`). A refusal is not a result
  (`HTG-PREREG.md`, stop rules). The kit names it as refused, so a staged file that asks for it stops the box before
  anything is installed.

## The kit

- **One kit, the launch commit.** experts4bit-qlora at the launch commit: the commit of `registration/htg-a7` that
  holds this amendment, the harness change it describes and #2207's fix. grouped-nf4-gemm at Amendment 1's pin,
  transformers 5.18.0 and bitsandbytes 0.50.2, bf16 compute, the arena baked on the box by `bake_nf4`.
- **The family comes from a staged file.** `htg_family.env` holds exactly one line besides comments,
  `HTG_FAMILY=<name>`, for a name in the family table `bench/htg/htg_family.py`. That table holds each family's model and revision, arena name, bake
  arguments, free-disk floor, counts and placement B's hash. `htg_run.sh`, `htg_measure.py` and `htg_reduce.py` read
  the same table through the same parser. A file holding anything else is refused before the install (exit 9).
  Without the file the kit runs Qwen3-30B-A3B as before.
- **The bake** (`kernel/nvme_bake_nf4.py` at the pin):
  - OLMoE: the defaults. Its checkpoint spells `model.layers.N.mlp.experts.E.{gate,up,down}_proj.weight`.
  - Mixtral: `moe="block_sparse_moe", proj=("w1", "w3", "w2")` (lines 43-57 and 369-375). Its checkpoint spells
    `model.layers.N.block_sparse_moe.experts.E.w{1,3,2}.weight`, with `w1` and `w3` `[14336, 4096]` and `w2`
    `[4096, 14336]`; `w1` is the gate, `w3` the up projection.
  - Qwen3.6: `prefix="model.language_model.layers"`. Its checkpoint stores each layer's experts fused:
    `experts.gate_up_proj` `[256, 1024, 2048]` and `experts.down_proj` `[256, 2048, 512]` (read from the shard headers
    at the revision). The bake finds that layout itself and reads it one expert's slab at a time (lines 436-480). The
    prefix leaves out the checkpoint's `mtp.layers`.
  - No box has run `bake_nf4` on any of the three, and no box has run hybrid training on them.
- **The fixture.** A 1,024-token box stages no fixture file. A 4,096-token box stages Amendment 5's
  `fixture-4k/htg_fixture.env`.
- **What the receipts record.** Every receipt of a family box records the family's name, model and revision, and the
  expert count, top-k and hidden width the process loaded.

## Placement B

Split by expert index in every layer, as Amendment 1 split Qwen3-30B-A3B: the first half of the experts in VRAM, the
next quarter in DRAM, the last quarter on NVMe. Each file is serialized as `engines/placement.py`'s `save_manifest`
writes a manifest, and is staged in place of Amendment 1's file. The same generator reproduces Amendment 1's
`c2209d1377ac4b9054910e8e7377bd93c2a7eeb5e087a636eb288487f2fcdc9c` byte for byte.

| family | file | VRAM | DRAM | NVMe | sha256 |
|---|---|---|---|---|---|
| `olmoe` | `bench/htg/family-olmoe/placement_b.json` | 0-31 | 32-47 | 48-63 | `ae58a7679ff5a65418cdc37abf99164aef49896e6f938f0295bee11f6f8fa855` |
| `mixtral` | `bench/htg/family-mixtral/placement_b.json` | 0-3 | 4-5 | 6-7 | `577f1e4608b7324f71fc0fe37934693789114815b9675e161fcf1981d4964440` |
| `qwen36` | `bench/htg/family-qwen36/placement_b.json` | 0-127 | 128-191 | 192-255 | `9ff3edf8a3e1d635b5429f26fa435c887e654915afa5163fc8ed78ec20a90c22` |

The tripwire refuses a placement file whose hash is not the family's, and the reducer VOIDs placement B on a receipt
that names another. With two experts on each of Mixtral's DRAM and NVMe buses, its check that every bus has rows is
the likeliest to fail. That VOIDs placement B; it falsifies nothing.

## What changes in the predictions

Only P4's bar. It is 7/8 of the copy the change removes, `t x k x H x 4` bytes, at each box's fixture:

| family | 1,024 tokens: copy, bar | 4,096 tokens: copy, bar |
|---|---|---|
| `olmoe` | 64 MiB, **58,720,256 B (56 MiB)** | 256 MiB, **234,881,024 B (224 MiB)** |
| `mixtral` | 32 MiB, **29,360,128 B (28 MiB)** | 128 MiB, **117,440,512 B (112 MiB)** |
| `qwen36` | 64 MiB, **58,720,256 B (56 MiB)** | 256 MiB, **234,881,024 B (224 MiB)** |

P1, P2, P3 and P5 keep their bars and verdict rules, read on each box alone. The binding checks are the
registration's with the family's module count in place of 48, and the measured layers are the first and the last
(15, 31 and 39). A run whose receipts disagree with the staged family file or with the table, in name, model,
revision, layers, experts, top-k or hidden width, is VOID in every prediction.

## The boxes

| box | family | tokens | card (memory the box reports) | VRAM estimate, placement A | worst case |
|---|---|---|---|---|---|
| `htg-olmoe-5090-1` | `olmoe` | 1,024 | RTX 5090 (31.8 GiB) | 6.9 GiB | 4.10 USD |
| `htg-qwen36-5090-1` | `qwen36` | 1,024 | RTX 5090 (31.8 GiB) | 27.4 GiB | 4.10 USD |
| `htg-mixtral-l40s-1` | `mixtral` | 1,024 | L40S (45.0 GiB) | 31.3 GiB | 4.50 USD |
| `htg4k-olmoe-5090-1` | `olmoe` | 4,096 | RTX 5090 (31.8 GiB) | 13.8 GiB | 4.10 USD |
| `htg4k-qwen36-l40s-1` | `qwen36` | 4,096 | L40S (45.0 GiB) | 35.0 GiB | 4.10 USD |
| `htg4k-mixtral-h100nvl-1` | `mixtral` | 4,096 | H100 NVL (93.6 GiB) | 43.1 GiB | 10.75 USD |

- **The VRAM figures are estimates.** Nothing has been measured on these families. The static part is computed:
  NF4 experts at 1.6875 x I x H bytes each (the bake's row layout), the non-expert bf16 weights of the pinned config,
  and the r=8 adapters at r x (2H + 3I) bf16 values per expert, four times over for weights, gradients and AdamW's two
  states. That gives 4.70 GiB for OLMoE, 27.40 for Mixtral and 24.87 for Qwen3.6 (20.40 for Qwen3-30B-A3B by the same
  sum). The training part is scaled from Qwen3-30B-A3B's receipts: its M4 peaks (22.75 GiB at 1,024 tokens,
  `htg-5090-1`; 29.88 GiB at 4,096, `htg4k-h100nvl-2`) and its layer-0 M3 (1,507.7 and 6,165.6 MiB). Above the static
  part it is the checkpointed layer inputs, the bf16 logits the step holds through its backward, and 1.26 times one
  layer's forward working set, that working set scaled from Qwen3-30B-A3B's M3 by `t x k x (68 I + 50 H)`; or the
  loss's fp32 logits, where those are larger.
- **Mixtral at 4,096 tokens is on an H100 NVL**, not an L40S: 43.1 GiB is within 2 GiB of the L40S's 45.0. At 1,024
  tokens it is on an L40S, since 31.3 GiB is within 1 GiB of an RTX 5090's 31.8.
- **A process that runs out of memory** leaves no receipt, and the reducer VOIDs what it would have measured.
  Amendment 5 registered this for M4; here it holds for every process of these boxes.
- **Host RAM.** The manifests ask for at least 98 GB. The kit keeps `hot_rows = max(E, 128)`, so Mixtral's cold tier
  pins 128 rows of 99,090,432 B, 12.7 GB (`engines/hybrid.py:1150`), and may build a view of the same size
  (`1177-1178`). With placement B's DRAM stacks (6.3 GB) and the transient setup tier (6.3 GB), the estimate stays
  under 40 GB. OLMoE and Qwen3.6 need far less.
- **The free-disk floor** is the checkpoint, the arena and 40 GB, rounded up to 10 GB, and never under the
  registration's 120 GB (the launcher reads the runner's own unconditional floor, 120, and refuses a declaration
  under it). OLMoE 120 GB (13.84 GB checkpoint, 3.62 GB arena); Mixtral 160 GB (93.41, 25.37); Qwen3.6 140 GB (71.90,
  18.12). The box refuses below its floor before anything is installed (13), and each manifest declares the same
  number as `lane_record.min_disk_gb`. Every box orders 220 GB.
- **Cost.** Worst cases from the launcher's estimate, 2.5 h at the card's rate plus the download at 0.02 USD/GB: RTX
  5090 at 1.00 USD/h and 80 GB, 4.10 USD; L40S at 1.00 USD/h, 4.10 USD with 80 GB (Qwen3.6) and 4.50 USD with 100 GB
  (Mixtral, whose checkpoint is 93.4 GB); H100 NVL at 3.50 USD/h and 100 GB, 10.75 USD. The 1,024-token boxes come to
  12.70 USD, the 4,096-token boxes to 18.95 USD, all six to 31.65 USD. The owner line for them is on #2191; no box
  starts before it.
- **Order.** `htg-olmoe-5090-1` first: it is the kit's first run on a family other than Qwen3-30B-A3B. Then the other
  two 1,024-token boxes, then the 4,096-token boxes. A box that ends on a harness failure with no measurement receipt
  may be started once more, with its fix on a new launch commit and within the owner line. A box that wrote measurement
  receipts is never re-run.

## What a result licenses, per family

- **P1 to P5 all HELD** on a family's box: the default flip (#2205) may say the reading holds on that family at that
  box's token count.
- **P2, P3, P4 or P5 FALSIFIED** on a family's box, P1 not: the result is published at full volume, and the default
  flip's scope must say so, naming the family and the prediction. What Qwen3-30B-A3B's boxes read still stands.
- **P1 FALSIFIED** on any family's box: the registration's rule applies. Arm T is wrong, not different, and the change
  is withdrawn for every family.
- **UNTESTED or VOID, none FALSIFIED:** nothing is licensed for that family at that token count. One re-ask of the
  affected measurement may be registered by amendment.
- A box that cannot be rented at its ceiling is not a result, and neither is a refused family.
- No claim is added to `docs/claims.json` by this document.
