# RFM, Amendment 4 (2026-12-16, before its boxes start): three more families

A sibling of `RFM-PREREG.md` and its Amendments 1 to 3, none of which is edited (Amendments 2 and 3 are on the protected
branches `registration/rfm-a2` and `registration/rfm-a3` and in #2215, not yet on `main`). Committed alone, before the kit
change it describes. No bar moves. One count, P1(b)'s 42 of 46 layers, cannot be read on a stack of another depth; it is
re-expressed below by the registration's own reason for it.

Read against experts4bit-qlora `98f72b2bd9f770bfbc94dc35f070fcf2629012de` (`main`), whose `bench/rfm/` kit is the one all four
boxes ran, byte for byte (`rfm-5090-1`, `rfm-5090-2`, `rfm-h100nvl-1`, `rfm-l40s-1`: blobs `1a3843b5` `rfm_run.sh`, `3cc8a801`
`rfm_measure.py`, `e1002ae4` `rfm_reduce.py` in each box's copy), and transformers 5.18.0. Every one of those boxes read P1 to
P3 HELD on Qwen3-30B-A3B. This amendment registers the same reading on three more families, before any of their boxes starts.

## The families

| `RFM_FAMILY` | model at revision | layers / experts / top-k | hidden / expert I | fetched |
|---|---|---|---|---|
| `olmoe` | `allenai/OLMoE-1B-7B-0924-Instruct` at `7f1c97f440f06ce36705e4f2b843edb5925f4498` | 16 / 64 / 8 | 2,048 / 1,024 | 13.84 GB |
| `mixtral` | `mistralai/Mixtral-8x7B-Instruct-v0.1` at `eba92302a2861cdc0098cc54bc9f17cb2c47eb61` | 32 / 8 / 2 | 4,096 / 14,336 | 93.41 GB |
| `qwen36` | `Qwen/Qwen3.6-35B-A3B` at `995ad96eacd98c81ed38be0c5b274b04031597b0` | 40 / 256 / 8 | 2,048 / 512 | 71.93 GB |
| (the registration) | `Qwen/Qwen3-30B-A3B` at `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39` | 48 / 128 / 8 | 2,048 / 768 | 61.08 GB |

- **Where the numbers come from.** The revisions are HTG Amendment 7's (`registration/htg-a7`), which are the repository's
  pins (`tests/fixtures/topology_controls/SOURCES.json`). The Hub API answers each with the same commit and no gate. The
  counts are each revision's `config.json`, byte-identical to the fixture under `tests/fixtures/topology_controls/` (its
  sha256 in `SOURCES.json`; Qwen3.6's from its `text_config`). "Fetched" is the Hub's file listing at the revision, summed
  over the files the box script's fetch allows (`*.json`, `*.safetensors`, `tokenizer*`, `*.model`, `*.txt`, `*.jinja`).
- **Every parameter of all three checkpoints is bf16** (the Hub's safetensors summary at each revision), and the loader places
  each non-expert tensor in the checkpoint's dtype ("Dtype is deliberately NOT coerced", `loader.py` 709, in `_fit`, which
  `_assign` calls at 822-829). The routers' weights and logits are therefore bf16, as on Qwen3-30B-A3B.
- **What the loader builds.** The resident load the registration cites (`load_moe_4bit_streaming(snapshot, "cuda",
  torch.bfloat16, r=8, alpha=16, quant_type="nf4")`), unchanged. For Qwen3.6 it builds the text tower from `text_config`
  (`loader.py` 1381, 1413-1414), keeps only the `model.language_model.` tensors (1384, 1460), and so drops the vision tower and
  the MTP block. For Mixtral it reads `block_sparse_moe.experts.<e>.w1` as the gate, `w3` as the up and `w2` as the down
  projection (`arch/moe_conventions.py` 246-249). In all three every layer is a MoE layer, its experts an `Experts4bit` base
  under an `ExpertsLoRA` (1878-1882), as on Qwen3-30B-A3B.

## How each router chooses, and the margin

The registration's margin is `m = l(8) - l(9)` on the router's bf16 logits. For a router with top-k `k` it is
`m = l(k) - l(k+1)`. It is the boundary the choice crosses when the router picks its top-k by an order-preserving function of
the bf16 logits, with nothing added to them in between. In transformers 5.18.0:

| family | router | logits | the choice | after the choice |
|---|---|---|---|---|
| `olmoe` | `OlmoeTopKRouter.forward` (`modeling_olmoe.py` 337-346) | `F.linear(hidden_states, self.weight)`, no bias (339) | `softmax(router_logits, dtype=torch.float)`, then `torch.topk` (340-341) | renormalised only if `norm_topk_prob` (342-343; the pinned config says false), then cast to the logits' dtype (344) |
| `mixtral` | `MixtralTopKRouter.forward` (`modeling_mixtral.py` 104-111) | the same (106) | `softmax(router_logits.float())`, then `torch.topk` (107-108) | renormalised (109), left in fp32 |
| `qwen36` | `Qwen3_5MoeTopKRouter.forward` (`modeling_qwen3_5_moe.py` 892-900) | the same (894) | `softmax(router_logits, dtype=torch.float)`, then `torch.topk` (895-896) | renormalised (897), cast to bf16 (898) |

- **The registration's margin applies to all three, and no family is refused.** Each choice is `torch.topk` over the fp32
  softmax of the bf16 logits, which keeps their order: no bias, no score correction, no group limit, no sigmoid.
  Renormalising and casting come after the choice and change only the routing weights. So `l(k) - l(k+1)`, its ulps, the
  bottom decile ranked on the fp32 recomputation `s(k) - s(k+1)`, and `p(k) - p(k+1)` are the registration's definitions with
  `k` in place of 8. The receipt keeps the registration's field names (`l8_hex` holds `l(k)`, `l9_hex` holds `l(k+1)`).
- **Qwen3.6's router class carries `@use_kernel_forward_from_hub("SoftmaxTopKRouter")`** (883). It replaces nothing unless
  the `kernels` package is installed and the model kernelized; the box installs no `kernels`, and the loader builds the model
  with `from_config`. The tripwire reads the forward's source, and every receipt records the router's class.
- **The routing weight's dtype differs.** `ExpertsLoRA.forward` multiplies each expert's output by it (`lora.py` 766): bf16 on
  OLMoE and Qwen3.6, as on Qwen3-30B-A3B; fp32 on Mixtral, whose router leaves its weights in fp32, so on Mixtral that
  multiply is fp32 in both arms. Arm C is still the one attribute. On Mixtral it changes the dequantize, the two GEMMs, SiLU
  and the gate-times-up product.
- **What arm C leaves alone**, besides the router, attention, norms, embeddings and residual adds: Qwen3.6's shared expert, a
  bf16 dense MLP beside the routed experts (`modeling_qwen3_5_moe.py` 914, 918), and its 30 Gated DeltaNet layers. The box
  installs neither flash-linear-attention nor causal-conv1d, so those layers run transformers' own torch functions. Whether
  they repeat themselves on a GPU is P3's to read, and C2 against C1's.
- Each decoder stack calls its layers with the hidden states as the first positional argument (`modeling_olmoe.py` 492-493,
  `modeling_mixtral.py` 467-468, `modeling_qwen3_5_moe.py` 1401-1402), and each MoE block hands the router's indices to its
  experts (358-359, 127-128, 915-916), as the registration's hooks assume.

## Each family's constants

The registration's ranges, re-expressed by its own reasons for each depth `N`:

- **Layer 0 has no local decision**: its router reads layer 0's attention over the embeddings, the same in every arm and pass
  (Amendment 1, item 5). P2 reads the local flips of layers 1 to `N - 1`.
- **P1 starts at layer 2**: at layer 1 the local decision is the accumulated one, by the registration's own binding check
  ("C's local decision at layer 1 equals its full pass's"), so a local rate below the accumulated one cannot occur there.
- **The two local passes**: `local0` feeds R1's input to every even layer and reads the odd layers 1 to `N - 1`; `local1` feeds
  every odd layer and reads the even layers 2 to `N - 2`. All four depths are even, so each pass injects `N / 2` layers.
- **P1(b)'s slack**: "Four layers of slack are for those", the layers near the bottom of the stack where the local and the
  accumulated rates are close. That is a number of layers at the bottom, not a share of the stack, so it stays four: the
  local rate below the accumulated one at no fewer than `N - 6` of the `N - 2` layers. A share would read differently (42/46 of
  14 layers is 12.8), and the registration gives no reason for a share.

| family | `N` | P1 layers, P1(b) | P2 layers | `local0`: injects, reads | `local1`: injects, reads | decisions per pass, local |
|---|---|---|---|---|---|---|
| (the registration) | 48 | 2-47, **42 of 46** | 1-47 | 0, 2, ..., 46 (24); 1, 3, ..., 47 | 1, 3, ..., 47 (24); 2, 4, ..., 46 | 98,304; 96,256 |
| `olmoe` | 16 | 2-15, **10 of 14** | 1-15 | 0, 2, ..., 14 (8); 1, 3, ..., 15 | 1, 3, ..., 15 (8); 2, 4, ..., 14 | 32,768; 30,720 |
| `mixtral` | 32 | 2-31, **26 of 30** | 1-31 | 0, 2, ..., 30 (16); 1, 3, ..., 31 | 1, 3, ..., 31 (16); 2, 4, ..., 30 | 65,536; 63,488 |
| `qwen36` | 40 | 2-39, **34 of 38** | 1-39 | 0, 2, ..., 38 (20); 1, 3, ..., 39 | 1, 3, ..., 39 (20); 2, 4, ..., 38 | 81,920; 79,872 |

**Unchanged:** P1(a), local at most **0.5** times accumulated, pooled; P2(a), at least **0.50** of the local flips in their
layer's bottom decile, still the 205 decisions of `ceil(0.1 x 2048)` since the fixture is still 2,048 tokens; P2(b), at least
**0.90** of them within 4 bf16 ulps and a flip rate within them at least **5 times** the rate beyond (Amendment 1); P2
UNTESTED below **200** local flips, a floor on the count the shares are read from, not a per-layer quantity; P3 and the lane's
VOID without it; P4's tables over layers 1 to `N - 1`, with "how many of the `k` experts changed". Every verdict rule and the
licences' wording are the registration's as amended.

**These bars are borrowed from Qwen3-30B-A3B, and so is their scale.** The registration set them from a reproduction on that
model alone (layer 1's 4.48% local rate, about 21% pooled, "about 4,300" local flips over 47 layers); none of the three
families has a reproduction, and Mixtral chooses 2 of 8 experts where the others choose 8. What is borrowed is the numbers,
not a measurement of these models. At layer 1's 4.48% the families would give about 1,380 (OLMoE), 2,840 (Mixtral) and 3,580
(Qwen3.6) local flips, each above the 200 floor; a family whose flips fall below it reads P2 UNTESTED, as the registration
reads it.

**The binding checks** are the registration's with the family's numbers: `N` layers, its experts and top-k, all `N` expert
bases switched in arm C, `N / 2` injected layers in every local pass, the family's revision as the snapshot. A receipt that does
not record the staged family as the table has it (name, model, revision, layers, experts, top-k, hidden width, router class)
VOIDs what its own process measured, as every binding check does (Amendment 1, item 5): in R1, everything. A staged family file
that the table refuses VOIDs every prediction.

## The kit

- **One kit, the launch commit.** experts4bit-qlora at the commit of `registration/rfm-a4` that holds this amendment and the
  change it describes. transformers 5.18.0 and bitsandbytes 0.50.2, grouped-nf4-gemm not installed; the same load, the same
  fixture (the first 2,048 ids of the TC1 Alpaca text, each family tokenizing it with its own tokenizer and recording its own
  token-id hash), the four processes in the registration's order, and the reducer.
- **The family comes from a staged file.** `rfm_family.env` holds exactly one line besides comments, `RFM_FAMILY=<name>`, for
  a name in the family table, `bench/rfm/rfm_family.py`. The table holds each family's model and revision, its counts and
  hidden width, its router's class and the three lines the tripwire reads, and its free-disk floor. `rfm_run.sh`,
  `rfm_measure.py` and `rfm_reduce.py` read the same table through the same parser. A file holding anything else is refused:
  by `rfm_run.sh` before anything is installed (exit 9), by `rfm_measure.py` before the model loads, and by the reducer as a
  VOID run.
- **Without the file the kit is the registration's, and its outputs do not change.** Shown before the kit is pushed, two
  ways, outside the tree: the changed reducer writes each of the four boxes' `rfm_verdict.json` byte for byte from that box's
  receipts (in the receipt store), and a CPU rehearsal of the box script before and after the change gives byte-identical
  receipts (their timings aside), summary lines and verdict. In the tree: fourteen registration runs on synthetic receipts,
  covering every verdict path, whose verdict bytes are pinned to the hashes the old reducer writes; the receipts' fields and
  their order, pinned to the four boxes'; and the registration's box making the same calls with the same download. A CPU's
  floats depend on its torch build, so the rehearsal's receipt bytes are not pinned in the tree.
- **A family's results need its file.** The family file is staged in the run directory, which `tc1_drive.sh` copies back
  whole; a results commit carries it, since `rfm_reduce.py <run dir>` reads a run without it as the registration's model and
  VOIDs every prediction.
- **What a family's receipts add**: a `family` block with the family's name and model, and what the process loaded: the
  snapshot's revision, its layers, experts, top-k, hidden width and router class. And the process's CUDA memory peak, a
  description only (no earlier box recorded one).
- **The tripwire** checks, for a family, that its router's forward holds the table's three lines and no bias or score
  correction, in place of Qwen3-30B-A3B's three lines.
- **A family box's model download** (it touches only the fetch). huggingface_hub 2.x downloads through httpx2, which offers
  `Accept-Encoding: br` whenever a brotli module imports and decodes `br` with `Decompressor.process(data,
  output_buffer_limit=...)` (httpx2 2.18.1, `_decoders.py` 192). Only brotli 1.2.0 and later take that argument, and the
  image's conda Brotli is older. The Hub's CDN answers some JSON files with `Content-Encoding: br`, and which ones varies by
  edge: two of HTG's Mixtral boxes, on two H100 NVL hosts, died at the same point of this checkpoint's download with
  "process() takes no keyword arguments" there (`htg4k-mixtral-h100nvl-1` and `-3`, store-only logs), while an L40S host
  fetched the same files without a token (`htg-mixtral-l40s-1`), so the checkpoint is not gated. So a family box, after the
  tripwire and before the fetch: installs `brotli>=1.2.0`; decodes a 2 MiB `br` body through httpx2 and writes the versions
  to the summary, or ends 10 (FETCH DEPS FAILED); writes `pip freeze` after that install; and fetches in up to 3 attempts,
  30 s apart, in one process under the one 60-minute alarm, an attempt not fetching again the files an earlier one finished.
  The summary says which attempt fetched. brotli only decodes HTTP responses: the processes read the snapshot from disk. This
  is HTG Amendment 13's block (`registration/htg-a13`, `bench/htg/htg_run.sh` at `ac6ad7b2`), ported; the repository's HO3
  (#2047) and P225 (#2046) amendments made the same brotli change. Without a family file the download is the registration's
  `pip freeze` and fetch lines, verbatim (one attempt, no brotli install), so the registration's outputs stay byte-identical.

## The boxes

| box | family | card (memory the box reports) | VRAM estimate | worst case | free-disk floor | disk ordered |
|---|---|---|---|---|---|---|
| `rfm-olmoe-5090-1` | `olmoe` | RTX 5090 (31.8 GiB) | 4.7 GiB | 3.60 USD | 100 GB | 160 GB |
| `rfm-qwen36-5090-1` | `qwen36` | RTX 5090 (31.8 GiB) | 23.0 GiB | 3.60 USD | 110 GB | 160 GB |
| `rfm-mixtral-l40s-1` | `mixtral` | L40S (45.0 GiB) | 28.6 GiB | 4.00 USD | 130 GB | 160 GB |

- **No earlier box recorded a VRAM peak.** `rfm_measure.py` never reads the allocator's peak, and `nvidia-smi` runs once,
  before any process (`forensics.txt`). What the four boxes do show is that Qwen3-30B-A3B's four processes finished on a
  32,607 MiB RTX 5090 (twice), a 46,068 MiB L40S and a 95,830 MiB H100 NVL (#2208, #2215).
- **The estimates are therefore sums of the tensors**, in GiB: the NF4 experts at 0.5625 B a weight (4 bits and one fp32
  absmax per 64), 3 x I x H weights an expert; every other weight in bf16, counted from the pinned config's modules built on
  `meta`; the r=8 adapters, r x (2H + 3I) bf16 values an expert; R1's captured layer inputs twice (the captures and their
  stack) and its logits; and one expert at a time in arm C, its fp32 dequantized gate_up with every token routed to it. By the
  same sum Qwen3-30B-A3B comes to 19.5 GiB (20.9 GB), a little above Amendment 1's "near 20.5 GB", since this sum counts R1's
  captures twice. CUDA's own context, about 0.5 to 1 GiB, is on top.

  | family | NF4 experts | bf16 rest | adapters | R1's tensors | one expert, fp32 | sum |
  |---|---|---|---|---|---|---|
  | `olmoe` | 3.38 | 0.89 | 0.11 | 0.25 | 0.07 | **4.70** |
  | `mixtral` | 23.62 | 2.99 | 0.20 | 1.00 | 0.83 | **28.64** |
  | `qwen36` | 16.88 | 4.56 | 0.86 | 0.66 | 0.05 | **23.01** |
  | (the registration) | 15.19 | 2.87 | 0.59 | 0.77 | 0.06 | **19.48** |

- **The card.** The RTX 5090 and the L40S both rent at 1.00 USD/h, the H100 NVL at 3.50, so no box needs the H100 NVL.
  Where both 1.00 USD/h cards hold a family, it takes the registration's card, the RTX 5090. Mixtral's 28.6 GiB would leave the
  RTX 5090 about 3 GiB before CUDA's context, and while it loads, the loader holds one layer's experts in bf16 (2.6 GiB, and
  twice that while they are stacked) beside the 23.6 GiB of NF4 already built. An estimate no box has measured gets the L40S's
  16 GiB of room instead.
- **A process that runs out of memory** leaves no receipt, and the reducer VOIDs what it would have measured, as for any
  missing receipt.
- **Host RAM:** 98 GB, as the template.
- **The free-disk floor** is the checkpoint, R1's work files and 40 GiB, rounded up to the next 10, and never under the
  registration's 100 (the launcher reads `rfm_run.sh`'s unconditional `MIN_DISK_GB=100` and refuses a declaration under it).
  `df -BG` counts GiB. The rule gives the registration's own 100 for Qwen3-30B-A3B (56.9 + 0.4 + 40 = 97.3). OLMoE: 12.9 +
  0.1 + 40 = 53.0, so 100. Qwen3.6: 67.0 + 0.4 + 40 = 107.3, so 110. Mixtral: 87.0 + 0.5 + 40 = 127.5, so 130. The box
  refuses below its floor before anything is installed (13), and each manifest declares the same number as
  `lane_record.min_disk_gb`. Every box orders 160 GB, at least its floor plus the launcher's 20 GB of headroom. The
  launcher's own reader of a runner's floor finds only the unconditional 100; a family's higher floor binds through its
  manifest's declaration, which the kit's tests tie to the family table.
- **Cost.** Worst cases from the launcher's estimate, 2.0 h at the card's rate plus the download at 0.02 USD/GB: OLMoE 2.0 x
  1.00 + 80 x 0.02 = **3.60 USD**; Qwen3.6, 71.9 GB fetched, 2.0 x 1.00 + 80 x 0.02 = **3.60 USD**; Mixtral, 93.4 GB fetched,
  2.0 x 1.00 + 100 x 0.02 = **4.00 USD**. All three: **11.20 USD**. The owner line for them is on #2199; no box starts before
  it.
- **Time.** The fetch, all its attempts, is bounded at 60 minutes. At the slowest fetch so far (`rfm-l40s-1`: 61.08 GB from
  16:09:05 to 16:35:31, 38.5 MB/s), Mixtral's 93.41 GB takes about 40 minutes. Each process stays bounded at 40 minutes.
- **Order.** `rfm-olmoe-5090-1` first: it is the kit's first run on a family other than Qwen3-30B-A3B. Then the other two. A
  box that ends on a harness failure with no measurement receipt may be started once more, with its fix on a new launch commit
  and within the owner line. A box that wrote measurement receipts is never re-run.

## What a result licenses, per family

Each box is read alone, with the registration's bars and verdict rules and the constants above, and each prediction is
licensed on its own, as the registration licenses them.

| outcome on a family's box | licence |
|---|---|
| P3 FALSIFIED | That family's run is VOID: its reference does not repeat itself on that box (Amendment 1, item 4). Qwen3-30B-A3B's readings stand. |
| P3 VOID | That family's run is VOID, and nothing is licensed for it. One re-ask may be registered by amendment. |
| P3 HELD | P3's licence, and each HELD prediction's, may say they hold on that family, for 2,048 tokens of this text on that card. |
| P3 HELD, and P1 or P2 FALSIFIED | That prediction is published at full volume, naming the clause that failed (Amendment 1, item 3), and its licence is narrowed to the families where it held. Qwen3-30B-A3B's readings stand. |
| P3 HELD, and P1 or P2 UNTESTED or VOID | Nothing is licensed by that prediction on that family. One re-ask of it may be registered by amendment, naming what made it so. |

A box that cannot be rented at its ceiling is not a result. No claim is added to `docs/claims.json` by this document.

## The self-tests this adds, before any family receipt exists

- `tests/test_rfm_reduce.py`, on synthetic receipts of each family's shape: a clean run; P1(b) at `N - 7` layers (FALSIFIED)
  and `N - 6` (HELD); P1's pooled ratio at 0.51 and 0.50; P2's 199 and 200 local flips; a receipt whose family block, layer
  count, revision or router class is not the staged family's (VOID, its own process only); the registration's receipts under a
  family file, and a family's receipts without one (VOID); a staged file the table refuses (VOID); each licence row above; and
  the registration's verdict bytes, pinned.
- `tests/test_rfm_measure_smoke.py`: `rfm_run.sh` rehearsed whole on each family's manifest template with transformers' own
  `OlmoeForCausalLM`, `MixtralForCausalLM` and `Qwen3_5MoeForCausalLM`, tiny but with each family's layer, expert and top-k
  counts; R1's margins at the family's `k`, against the logits the routers produced; the family block recording a router
  class and an expert count that are not the table's; the refusals of a bad family file (before the model loads), of a disk
  below the family's floor, of a router line the installed transformers does not hold and of a router with a bias; the
  download's decoder check, a retried fetch and a fetch that fails three times; the registration's box unchanged; and each
  template's staging, floor, cost and guards.
