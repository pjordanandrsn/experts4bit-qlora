# RLG Amendment 4 (2026-12-16, before its boxes start): the same reading on OLMoE, Mixtral and Qwen3.6

A sibling of `RLG-PREREG.md` and its Amendments 1 to 3, none of which is edited (Amendments 2 and 3 are on the protected
branches `registration/rlg-a2` and `registration/rlg-a3`, not on `main`; this branch starts, as Amendment 2's did, from
Amendment 1's commit `ad9b44b5`). Committed alone, before the kit change it describes. No arm, statistic, rule, bar
(k = 2), fixture text, adapter law, deterministic mode, start-up order or pin (grouped-nf4-gemm `30adb1bf`, transformers
5.18.0, bitsandbytes 0.50.2) moves. The model moves, and with it the counts that depend on it; each is re-expressed below
by the registration's own reason for it.

Read against experts4bit-qlora `ad9b44b58bf212e0bcf424900b14a0c84efa6524` and transformers 5.18.0. Its `bench/rlg/` kit is
the one both Qwen3-30B-A3B boxes ran: `rlg-5090-2` (from `ad9b44b5`) and `rlg-h100nvl-1` (from Amendment 2's `b3ca0f93`),
the same package tree `95f594cf`, which `main` holds at `303be915`. Both read P1 HELD (337 of 337 statistics end to end and
336 of 336 in the replay, both F draws) and P2 HELD. This amendment registers the same reading on three more families,
before any of their boxes starts.

## The families

| `RLG_FAMILY` | model at revision | layers / experts / top-k | hidden / expert I | gated statistics, end to end / replay | fetched |
|---|---|---|---|---|---|
| `olmoe` | `allenai/OLMoE-1B-7B-0924-Instruct` at `7f1c97f440f06ce36705e4f2b843edb5925f4498` | 16 / 64 / 8 | 2,048 / 1,024 | **113 / 112** | 13.84 GB |
| `mixtral` | `mistralai/Mixtral-8x7B-Instruct-v0.1` at `eba92302a2861cdc0098cc54bc9f17cb2c47eb61` | 32 / 8 / 2 | 4,096 / 14,336 | **225 / 224** | 93.41 GB |
| `qwen36` | `Qwen/Qwen3.6-35B-A3B` at `995ad96eacd98c81ed38be0c5b274b04031597b0` | 40 / 256 / 8 | 2,048 / 512 | **281 / 280** | 71.93 GB |
| (the registration) | `Qwen/Qwen3-30B-A3B` at `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39` | 48 / 128 / 8 | 2,048 / 768 | 337 / 336 | 61.08 GB |

- **Where the numbers come from.** The revisions are RFM Amendment 4's and HTG Amendment 7's (the repository's pins,
  `tests/fixtures/topology_controls/SOURCES.json`). The counts are each revision's `config.json`, byte-identical to the
  fixture (Qwen3.6's from its `text_config`). "Fetched" is RFM Amendment 4's sum of the Hub's file listing over the files the
  fetch allows. The statistic counts are the registration's with N layers: dL/d(embeddings) and seven per MoE layer end to
  end (`1 + 7N`), seven per layer in the replay (`7N`).
- **The load is RFM Amendment 4's**, which is the registration's call unchanged: `load_moe_4bit_streaming(snapshot, "cuda",
  torch.bfloat16, r=8, alpha=16, quant_type="nf4")`. For Qwen3.6 it builds the text tower from `text_config` (`loader.py`
  1381, 1413) and keeps only the `model.language_model.` tensors (1384, 1460), dropping the vision tower and the MTP block.
  In all three every decoder layer is a MoE layer, its experts an `Experts4bit` base under an `ExpertsLoRA` (1878-1882).
  Every parameter of the three checkpoints is bf16 (RFM Amendment 4), so the routers' weights and logits are bf16.
- **Each family tokenizes the registration's text with its own tokenizer**: the first 512 ids of the same rendered Alpaca
  rows, two sequences of 256, each process recording its token ids' sha256, which must equal R0's.

## The routers, and the lock on each

In transformers 5.18.0:

| family | router | what it returns | the routing weights it hands the experts | the MoE block |
|---|---|---|---|---|
| `olmoe` | `OlmoeTopKRouter.forward` (`modeling_olmoe.py` 337-346) | `router_logits, router_scores, router_indices` (346) | **bf16**: the fp32 softmax's top-k (340-341), renormalised only if `norm_topk_prob` (342-343; the pinned config says false), cast to the logits' dtype (344) | `OlmoeSparseMoeBlock.forward` hands the second and third to the experts (358-359) |
| `mixtral` | `MixtralTopKRouter.forward` (`modeling_mixtral.py` 104-111) | the same (111) | **fp32**: `softmax(router_logits.float())`'s top-k (107-108), renormalised (109), never cast (110) | `MixtralSparseMoeBlock.forward` (127-128); its jitter (124-125) runs only when `router_jitter_noise > 0`: the pinned config does not set it, so it is `MixtralConfig`'s default 0.0, and every Mixtral receipt must record 0 |
| `qwen36` | `Qwen3_5MoeTopKRouter.forward` (`modeling_qwen3_5_moe.py` 892-900) | the same (900) | **bf16**: the fp32 softmax's top-k (895-896), renormalised (897), cast (898) | `Qwen3_5MoeSparseMoeBlock.forward` (915-916), then adds the shared expert's gated output (914, 918, 920) |

- **The lock is the registration's, in each router's own order.** The forward hook on each layer's `mlp.gate` receives the
  router's `(logits, weights, indices)` and returns `(its own logits, the forced weights, the forced indices)`. All three
  routers return logits, weights, indices in that order (the lines above), as Qwen3-30B-A3B's does, so the lock's triple is
  each router's own; each block discards the first and hands the other two to `mlp.experts`.
- **Variant A's leaf has the stock router's dtype: bf16 on OLMoE and Qwen3.6, fp32 on Mixtral.** R0 captures what each
  router hands its experts, in the dtype the router hands it, and Variant A's leaf is R0's capture; nothing casts it. The
  dtype is read, not assumed: every process, after the load and before `prepare()` installs anything, calls every layer's
  stock router once under `no_grad` on the embeddings of the fixture's 512 ids, and records from each output's dtype and shape
  which it is (logits `[512, E]`, weights `[512, k]` floating, indices `[512, k]` integer), in the order returned, and the
  weights' dtype. A process binds only if the probe read logits, weights, indices in that order and the family's dtype at
  every layer, R0's lock holds weights in that dtype at every layer, and every call of every layer's experts was handed
  weights in that dtype.
- **Mixtral's fp32 weights reach every arm the same way.** `ExpertsLoRA.forward` multiplies each expert's output by its
  routing weight (`lora.py` 766): on Mixtral a bf16 (arm R) or fp32 (arm C) output times an fp32 weight is an fp32 product,
  added to the fp32 accumulator (767). The fused path casts the weights to fp32 itself (`fast.py` 834). dL/d(weights) is fp32
  on Mixtral; the registration's table says bf16 for it because Qwen3-30B-A3B's weights are bf16.
- **Variant B is each router's own arithmetic with its top-k replaced by a gather at the forced indices**: on OLMoE the fp32
  softmax gathered, not renormalised (`norm_topk_prob` false), cast to bf16; on Mixtral `softmax(logits.float())` gathered,
  renormalised, left in fp32; on Qwen3.6 the fp32 softmax gathered, renormalised, cast to bf16. The registration's Variant B
  (renormalise when the router's `norm_topk_prob` says so, cast) is Qwen3-30B-A3B's case and stays as it is there.
- **The would-be log** compares each router's own top-k with the forced set, with `k` in place of 8; the margin is
  `l(k) - l(k+1)`.
- **Qwen3.6's router carries `@use_kernel_forward_from_hub("SoftmaxTopKRouter")`** (883). It replaces nothing unless the
  `kernels` package is installed and the model kernelized; the box installs no `kernels` and the loader builds the model with
  `from_config`. The tripwire says which of `kernels`, `fla` and `causal_conv1d` import (a description).
- **The tripwire** checks, for a family, that the installed router and block hold the table's lines, its return line
  included, besides the registration's Qwen3-MoE lines, which every box still reads.

## Qwen3.6: only the MoE routers are locked

- Each of the 40 decoder layers is a MoE layer, so the lock sits on all 40 `mlp.gate` routers and on nothing else. The shared
  expert (a bf16 dense MLP beside the routed experts, frozen), its sigmoid gate (`shared_expert_gate`, a linear map to one
  value per token, not a router), the 30 Gated DeltaNet layers and the 10 attention layers run unlocked and unchanged: the
  same modules in every arm, as attention and the norms are in the registration. The box installs neither
  flash-linear-attention nor causal-conv1d, so the DeltaNet layers run transformers' own torch functions, which
  `enable_fast_train` lists in `FAST_TRAIN_STATS["recurrent_fallbacks"]` (`fast.py` 964; a description).
- **The statistics are per MoE layer, 40 of them.** End to end, the MoE block's output and dL/d(the block's input) are the
  block's, shared expert included: what the forward and the backward carry, the registration's definitions. The shared
  expert is the same function in every arm and differs between arms only through its input, as attention does.
- **The local replay is read at the experts' own boundary.** It runs `mlp.experts` alone, the routed experts, so on Qwen3.6
  it is compared with what the routed experts did inside the step, not with the block. Each step records, per layer, the
  routed experts' output, the gradient that reached it, and dL/d(the experts' input) alone. The last is taken through a view
  of the experts' input, made in their forward pre-hook so that its hook receives the routed experts' branch only (the
  block's input also feeds the shared expert, its gate and the router); a view changes no value. The replay's upstream
  gradient is the one recorded at the experts' output, and its output and input gradient are compared with the experts'
  output and input gradient. R1's replay must equal those byte for byte at every layer, or clause (b) is VOID, as registered.
  The three tensors join the hashes that P2 and arm C's repeat compare.
- Whether the DeltaNet layers' backward repeats itself under the deterministic mode is P2's and arm C's repeat to read. An op
  with no deterministic CUDA implementation would raise inside `deterministic_backward()` and leave no receipt: VOID. The
  GPU pre-flight (below) must show it does not on the stand-in before the paid box starts.

## Mixtral: the unrouted-slice check reads nothing

- At 512 tokens, two of eight experts per token, every expert is expected to be routed at every layer: 1,024 assignments
  over 8 experts. RFM's box on the same text routed all 8 experts at all 32 layers (`rfm-mixtral-l40s-1`, 2,048 tokens, its
  receipt's projection counts), and all 64 of OLMoE's at all 16 (`rfm-olmoe-5090-1`).
- The registration's check that no adapter slice of an unrouted expert has a gradient then has nothing to read. **On Mixtral
  it is vacuous, said here before the box starts, and it is not counted as evidence.** The same holds at any layer of any
  family where every expert is routed. Nothing is relaxed: the check still runs, and a gradient on an unrouted slice in arm F
  still fails P1; a check with no unrouted expert cannot fail. The reducer reports, per candidate draw, the layers at which
  some expert was unrouted (`unrouted_check`). A family box's licence says at how many layers the check read nothing, and on
  Mixtral it says the check is not part of the evidence, whatever it read. Qwen3-30B-A3B's check did read: R0 left 897
  experts unrouted on `rlg-5090-2` and 903 on `rlg-h100nvl-1`, some at every one of the 48 layers.

## Empty and small envelopes

- **The registration's rule stands.** A statistic whose envelope is empty (`d(C1, R1) = 0`, arm C did not perturb it) is
  VOID, and a gated statistic that cannot be read makes P1 VOID on that box, never HELD or FALSIFIED; the reducer names it.
  No floor on the envelope is added, no statistic is dropped, k stays 2, and no re-run moves the verdict. One re-ask may be
  registered by amendment, naming the statistic.
- **A small envelope does not fail a correct path.** `d(F, R1) <= d(F, C1) + d(C1, R1)`, so a candidate no further from the
  fp32-expert arm than the reference is (rho at most 1) passes whatever the size of `e`. A small `e` fails only a candidate
  further from fp32 than the reference, which the registration does not accept as the reference's equal ("rho > 1").
- **How often it is expected: never.** Measured before this text was frozen, on CPU rehearsals of the whole box kit
  (`tests/test_rlg_measure_smoke.py`'s sandbox, every process a real process, the fused kernel stood in for), with
  transformers' own `OlmoeForCausalLM` at the pinned config's 16 layers, 64 experts and top-8, tiny widths, every expert
  routable: in five draws of the stand-in's weights, **0 of 565** end-to-end and **0 of 560** replay statistics had an empty
  envelope. The smallest envelopes were 4.6e-3 end to end and 2.9e-3 in the replay, against medians of 7.3e-3 to 8.6e-3
  and 4.1e-3 to 4.5e-3; the worst `d / e` was 1.15 and 1.07, and P1 held in all five. One draw each of Mixtral's and Qwen3.6's
  stand-ins: none of 449 and none of 561 (smallest 5.8e-3 and 2.2e-3; 4.5e-3 and 3.2e-3). On the two Qwen3-30B-A3B boxes no
  gated statistic was VOID. A CPU's arithmetic is not a card's: these say what the kit does on small models, not what a box
  will read.

## Held fixed, as registered

- No scalar is gated: the loss is reported beside the gate, with `d / e` and rho ("The loss").
- The adapters are drawn from the registration's CPU generators (A from seed 2211 with std 1/r, B from seed 77 with std
  1e-2, in fp32, cast to bf16), the same bytes on every card for a family's shapes; every process's sha256 must equal R0's.
- TF32 off and fp32 matmul precision `highest`, read again at the receipt. `E4B_TRAIN_DETERMINISTIC=1`,
  `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `E4B_ABSMAX_DQ=0`, the other knobs unset. Amendment 1's start-up order unchanged: the
  deterministic mode is enabled from `train_determinism.py`'s own file before anything imports bitsandbytes.
- The local replay runs in every step process under Variant A, through each family's own experts path, and R1's replay must
  equal its step byte for byte (on Mixtral with fp32 weights; on Qwen3.6 at the experts' boundary).

## Memory

- **Arm C's fp32 dequantize is transient.** `Experts4bit._project` dequantizes one expert's projection to the compute dtype
  per call, and again in its backward (`_vendor/experts.py` 460-467). On Mixtral that is 14,336 x 4,096 x 4 B = 235 MB per
  matrix: 470 MB for the fused gate and up, 235 MB for the down, one expert at a time. (OLMoE 8.4 MB, Qwen3.6 4.2 MB,
  Qwen3-30B-A3B 6.3 MB per matrix.)
- **RLG's own records on the card**, per layer: the MoE block's input and output and their gradients, bf16 `[512, H]`; Qwen3.6
  adds the routed experts' output and its two gradients. OLMoE 128 MiB, Mixtral 512 MiB, Qwen3.6 560 MiB, Qwen3-30B-A3B 384
  MiB. Beside them, the adapters' gradients, as large as the adapters.
- **What the Qwen3-30B-A3B boxes measured** (`rlg-5090-2`, `torch.cuda.max_memory_allocated`): 20.03 GiB in arm R, 20.07 in C,
  20.22 in F, 21.25 to 21.29 in R0 and Variant B. RFM Amendment 4's sum of the model's tensors (NF4 experts, bf16 rest,
  adapters) is 18.65 GiB, so the step adds 1.4 to 2.6 GiB.
- **The estimates** add, to RFM Amendment 4's sums, that largest addition (2.64 GiB), grown where the family grows it. Where
  an RFM box measured the same load, the step is also added to that measurement, in case the measurement is the load's
  steady state rather than a transient: the upper end of the range.

  | family | NF4 experts + bf16 rest + adapters | the step | estimate | what RFM's box measured for the load (allocated) |
  |---|---|---|---|---|
  | `olmoe` | 3.38 + 0.89 + 0.11 = 4.38 | 2.64 (an upper bound: its logits and adapters are smaller) | **7.0 to 7.7 GiB** | 5.02 GiB (`rfm-olmoe-5090-1`) |
  | `mixtral` | 23.62 + 2.99 + 0.20 = 26.81 | 2.64 + 0.13 (records) + 0.66 (arm C's fp32 gate, up and down) | **30.2 to 32.6 GiB** | 29.20 GiB (`rfm-mixtral-l40s-1`; the loader holds a layer's experts in bf16 while it stacks them) |
  | `qwen36` | 16.88 + 4.56 + 0.86 = 22.30 | 2.64 x 1.63 (the logits: vocabulary 248,320 against 151,936) + 0.17 (records) + 0.27 (adapter gradients) | **27.1 GiB** | none yet |

- **The cards.** The RTX 5090 reports 31.8 GiB (32,607 MiB), the L40S 45.0 GiB (46,068 MiB); both rent at 1.00 USD/h, the
  H100 NVL at 3.50. OLMoE takes the registration's card, the RTX 5090 (about 24 GiB of room). Mixtral needs the L40S: its
  load alone measured 29.2 GiB, which leaves the RTX 5090 no room for the step; the L40S leaves at least 12.4 GiB above the
  range's top. Qwen3.6 takes the L40S too: its 27.1 GiB would
  leave the RTX 5090 about 4.8 GiB before CUDA's context and the allocator's reserve (3.5% to 8% of the allocation on RFM's
  boxes), too little for an estimate no box has measured; the L40S leaves about 18.
- A process that runs out of memory leaves no receipt, and what it would have measured is VOID, as for any missing receipt.
  Each family receipt records `torch.cuda.max_memory_reserved()` beside the registration's `peak_bytes` (a description).

## Time

- On `rlg-5090-2` the box took 21 minutes: the fetch 5, the eleven processes 13 (loads of 20 s, reference steps of 25 to 40 s,
  fused steps of 4 to 21 s, replays of 12 to 24 s). The swaps, after a gate failure, are 48 reference steps per arm.
- A reference step costs about one unit per (layer, routed expert): Qwen3-30B-A3B about 5,250 (48 x 128, less the 897
  unrouted), Qwen3.6 up to 10,240 (40 x 256), OLMoE 1,024, Mixtral 256 (each a larger matrix). So Qwen3.6's swaps are 40 steps
  of about twice Qwen3-30B-A3B's 25 s per arm, about 35 to 50 minutes on an L40S: past the registration's 40-minute bound on a
  process. **Qwen3.6's processes are bounded at 60 minutes**; the others keep 40. The bound is in the family table and the
  box script reads it; without a family file it is the registration's 2,400 s.
- The fetch stays bounded at 60 minutes, all its attempts. `rfm-mixtral-l40s-1` fetched Mixtral in 19.4 minutes; at the
  slowest fetch so far (38.5 MB/s) it takes about 40.
- **The deadlines**: OLMoE 2.0 h (the box should take about 15 minutes); Mixtral 2.0 h (about 30 to 60, its swaps included);
  Qwen3.6 3.0 h (about 60 without the swaps, up to about 160 with them).

## The free-disk floor

The registration's 100 GB leaves, on Qwen3-30B-A3B, 38.7 GiB for the install and headroom besides the checkpoint (56.9 GiB)
and the work files (4.4 GiB: the lock, the four saved steps, arm C's replay). Each family's floor leaves at least as much,
rounded up to the next 10, and never under 100. Work files: OLMoE 1.0 GiB, Mixtral 2.9, Qwen3.6 6.4 (its three extra tensors
per layer and 0.86 GiB of adapter gradients in each saved step).

- OLMoE: 12.9 + 1.0 + 38.7 = 52.6, so **100**. Mixtral: 87.0 + 2.9 + 38.7 = 128.6, so **130**. Qwen3.6: 67.0 + 6.4 + 38.7 =
  112.1, so **120**.
- The box refuses below its floor before anything is installed (13), and each manifest declares the same number as
  `lane_record.min_disk_gb`. Every box orders 160 GB, at least its floor plus the launcher's 20 GB of headroom.

## The kit

- **One kit, the launch commit**: experts4bit-qlora at the commit of `registration/rlg-a4` that holds this amendment and the
  change it describes, whose package tree is `ad9b44b5`'s (`95f594cf`); the same pins, fixture text, adapters, arms, the eleven
  processes in the registration's order, and the reducer.
- **The family comes from a staged file.** `rlg_family.env` holds exactly one line besides comments, `RLG_FAMILY=<name>`, for
  a name in the family table, `bench/rlg/rlg_family.py`. The table holds each family's model and revision, its counts and
  hidden width, its router's and block's classes and the lines the tripwire reads, the routing weights' dtype, Variant B's
  arithmetic, `norm_topk_prob`, whether the block has a shared expert, the jitter, the free-disk floor and the per-process
  bound. `rlg_run.sh`, `rlg_measure.py` and `rlg_reduce.py` read the same table through the same parser. A file holding
  anything else is refused: by `rlg_run.sh` before anything is installed (9), by `rlg_measure.py` before the model loads, and
  by the reducer as a VOID run. The manifest stages the file with `rlg_family.py` (`bench/rlg/family-<name>/`), and the
  driver copies the run directory back whole, so a results commit carries it: `rlg_reduce.py <run dir>` reads a run without
  it as Qwen3-30B-A3B's and VOIDs every prediction of a family's receipts.
- **Without the file the kit is the registration's, and its outputs do not change.** Shown before the kit is pushed, outside
  the tree: the changed reducer writes `rlg-5090-2`'s and `rlg-h100nvl-1`'s `rlg_verdict.json` byte for byte from their
  receipts, and a CPU rehearsal of the box script before and after the change gives identical receipts (their timings
  aside), summary lines and verdict. In the tree: the registration's verdict bytes on synthetic receipts covering every verdict
  path, pinned to the hashes the old reducer writes; the receipts' fields and their order, pinned to the old rehearsal's; and
  the box script outside its marked family blocks and Amendment 1's download, which is the registered script but for one
  substitution (the per-process bound is read from a variable that is 2,400 unless a family names another). Inside the
  download only the tag in its log name and summary lines moves (`qwen3` without a family).
- **What a family receipt adds**: a family block (the family's name and model, and what the process loaded: the revision, the
  layers, the router's experts and top-k, the hidden width, the router's and block's classes, the probe's three outputs and
  weights' dtype, `norm_topk_prob`, the shared expert, the jitter); R0's weights' dtype per layer; per layer the dtypes the
  experts were handed; on Qwen3.6 the routed experts' output and gradients; the allocator's reserved peak.
- **The binding checks** are the registration's with the family's numbers: N layers, its experts and top-k, all N expert bases
  switched in arm C, N patched and N checkpointed layers routed in arm F, the family's revision as the snapshot, its router's
  `norm_topk_prob` (false on OLMoE; none on Mixtral and Qwen3.6, whose routers always renormalise), bf16 router weights and
  logits, `output_router_logits` off. Added: the family block equals the table's, the probe and the lock as above, and on
  Qwen3.6 the routed experts' two gradients each arrived once and the reference's recompute of their output equals its
  forward. A receipt that fails one VOIDs what its own process measured: in R0 or R1, everything.
- **The shipped defaults (arm FS, P6) are whatever engaged on the family.** Each shipped fusion (the rotary embedding, the
  RMSNorms, q/k/v, the chunked loss) patches a family's modules or refuses them by its own rules, and Qwen3.6's zero-centred
  RMSNorms, gated attention and DeltaNet layers are not Qwen3-30B-A3B's. FS's receipt records what each patched or refused
  (`kernel_stats`, the registration's counters, with the rotary fusion's added for a family), and the reducer lists them
  beside P6 (`numbers.P6.fusions`). P6 stays a description, and on a family it describes the fusions that engaged there.
- **The download is Amendment 1's**, every family through the same block.

## The GPU pre-flight, before each family's first box

A shake on one rented GPU, not a reading. It runs every `rlg_measure.py` process the box runs (R0, the ten registered steps,
both swaps and one knob toggle) on CUDA with the box's pins and the launch commit, against a tiny stand-in for each family
built on that GPU's host by `bench/rlg/preflight/build_tiny.py`: the pinned revision's config with the widths reduced, the
real checkpoint's tensor names (its `model.safetensors.index.json` key set, exactly) and the real tokenizer, random weights,
the real fixture. `bench/rlg/preflight/run_box.sh` runs the three families on one box. For each family it must show: every
process exits 0; the reducer binds every receipt (no run-level note); P2 HELD and arm C repeating itself on CUDA (for
Qwen3.6, the DeltaNet layers' torch path under the deterministic mode); R1's replay equal to its step; the probe's three
outputs and weights' dtype as the table has them; a swap at every layer. P1 on a stand-in is reported, not required, and a
FALSIFIED reading there holds that family's box until it is understood. The stand-ins' numbers say nothing about the real
models. Its cost is its own budget line on #2211.

## The boxes

| box | family | card (memory reported) | estimate | deadline | process bound | free-disk floor | disk | worst case |
|---|---|---|---|---|---|---|---|---|
| `rlg-olmoe-5090-1` | `olmoe` | RTX 5090 (31.8 GiB) | 7.0 to 7.7 GiB | 2.0 h | 40 min | 100 GB | 160 GB | **3.60 USD** |
| `rlg-mixtral-l40s-1` | `mixtral` | L40S (45.0 GiB) | 30.2 to 32.6 GiB | 2.0 h | 40 min | 130 GB | 160 GB | **4.00 USD** |
| `rlg-qwen36-l40s-1` | `qwen36` | L40S (45.0 GiB) | 27.1 GiB | 3.0 h | 60 min | 120 GB | 160 GB | **4.60 USD** |

- **Cost**, the launcher's estimate (the deadline at the card's rate, the download at 0.02 USD/GB): OLMoE 2.0 x 1.00 + 80 x 0.02
  = 3.60; Mixtral (93.4 GB fetched) 2.0 x 1.00 + 100 x 0.02 = 4.00; Qwen3.6 (71.9 GB) 3.0 x 1.00 + 80 x 0.02 = 4.60. All three:
  **12.20 USD**, besides the pre-flight. The owner line for them is on #2211; no box starts before it and before its family's
  pre-flight.
- **Order**: `rlg-olmoe-5090-1` first, the kit's first family box; then the other two.
- **Two strikes** apply per box as the registration states them. A box that wrote measurement receipts is never re-run.

## What a result licenses, per family

Each box is read alone, with the registration's rules and verdicts and the counts above.

| outcome on a family's box | licence |
|---|---|
| P2 FALSIFIED or VOID | That family's run is VOID: its reference does not define one step there. Nothing is licensed for it. |
| P2 HELD, P1 HELD | P1's licence on that family: within twice the fp32-expert envelope on every registered statistic, end to end and layer by layer, at this fixture, step 0, on that card. On Mixtral the licence does not rest on the unrouted-slice check, which is not part of its evidence. |
| P2 HELD, P1 FALSIFIED | Published at full volume, with the localisation and the swaps run on that box. The licence narrows to the families and cards where P1 held. Not by itself a defect claim, as registered. |
| P2 HELD, P1 VOID (including an empty envelope, or arm C not repeating itself) | Nothing is licensed by P1 on that family. One re-ask may be registered by amendment, naming what made it VOID. |

Qwen3-30B-A3B's readings stand whatever these boxes read. No claim is added to `docs/claims.json` by this document.

## The self-tests this adds, before any family receipt exists

- `tests/test_rlg_reduce.py`, on synthetic receipts of each family's shape: a clean run (P1 and P2 HELD at `1 + 7N` and `7N`);
  each family binding check broken in a candidate draw and in C1 (the family block, the probe's order and dtype, R0's lock
  dtype, a call handed weights in another dtype, Qwen3.6's experts' gradients arriving twice or not at all, their recompute
  differing, a layer count, a revision, a router class); a family's receipts without a family file and the registration's
  receipts under one (VOID); a staged file the table refuses (VOID); the unrouted-slice check reported and licensed as vacuous
  on Mixtral, and an unrouted slice with a gradient there still FALSIFIED; an empty envelope VOID in a family; and the
  registration's verdict bytes, pinned.
- `tests/test_rlg_measure_smoke.py`: `rlg_run.sh` rehearsed whole on each family's manifest template, with transformers' own
  `OlmoeForCausalLM`, `MixtralForCausalLM` and `Qwen3_5MoeForCausalLM`, tiny but with each family's layer, expert and top-k
  counts; R1's replay equal to its step in each; Mixtral's fp32 leaf and Qwen3.6's experts' boundary; a LoRA-scaling mutant at
  one fused layer of OLMoE and of Mixtral that fails P1, sends the box to the swaps and is localised there; the refusals of a
  bad family file (before the install and before the model loads), of a disk under the family's floor and of a router or
  block line the installed transformers does not hold; the per-process bound the script passes; the registration's box
  unchanged; and each template's staging, floor, cost and guards.
- The pre-flight kit: `build_tiny.py`'s stand-in for each family, built from that checkpoint's tensor names
  (`tests/fixtures/rlg_checkpoint_keys.json`: the Hub's index at each pin, names only), carries exactly those names and loads
  through the real loader on a CPU with every layer's experts under an `ExpertsLoRA`; on the box it reads the index itself.
  `run_box.sh` is valid bash and runs the processes in the box script's order.
