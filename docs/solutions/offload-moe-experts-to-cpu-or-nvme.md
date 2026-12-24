# How do I offload MoE experts to host RAM, or serve and train them from an NVMe arena?
<!-- summary: Bind pinned host RAM or a baked NVMe arena to a real model with the streaming loader and the nvme_residency, mxfp4_nvme_residency and nvme_train_residency engines. -->

**This is the model-level integration page**: the loaders and the `experts4bit-qlora` engines that bind pinned host RAM or an NVMe arena to a real model. Choosing a path by workload and by the memory tier that ran out is [`run-moe-larger-than-vram.md`](run-moe-larger-than-vram.md), the decision/router page; the arena bake, reader and tier primitives themselves are the kernel package's page, [stream-moe-experts-from-host-or-nvme.md](https://github.com/pjordanandrsn/grouped-nf4-gemm/blob/main/docs/solutions/stream-moe-experts-from-host-or-nvme.md).

For host RAM, `load_moe_4bit_streaming(..., offload=True)` pins each layer's frozen 4-bit experts in CPU RAM and streams one layer to the GPU at a time. When the experts do not fit host RAM either, bake them into an arena with `grouped-nf4-gemm` and bind it with `enable_nvme_residency` or `enable_mxfp4_nvme_residency` (serving) or `enable_nvme_train_residency` (training): cold rows are read from NVMe on demand while a pinned-DRAM hot tier of `hot_rows` absorbs repeats.

## Symptoms

- "offload MoE experts to system RAM" / "experts fit on NVMe but not in CPU RAM" / "OOM-killed on host memory while loading".
- "serve DeepSeek-V4 from disk" — the expert store is larger than any rented pod's pinned host RAM.
- The pinned host copy of a 30B-class MoE is what runs out during QLoRA, or you want to train an adapter over experts that live on NVMe.

## Why it happens

Layer-granular offload bounds VRAM but not host RAM: its homes are the full `[E, ...]` packed stacks for every layer at once. Top-k routing touches a small fraction of the expert set per token, so the cold tail only has to be *reachable*, not resident. An arena is a baked, expert-row-addressable file; reads are `O_DIRECT` where the platform allows, so the page cache is neither needed nor helpful and host RAM does not have to exceed the arena ([`../RESIDENCY-ENGINES.md`](../RESIDENCY-ENGINES.md)).

## Which project solves it

**grouped-nf4-gemm** ([GitHub](https://github.com/pjordanandrsn/grouped-nf4-gemm), [PyPI](https://pypi.org/project/grouped-nf4-gemm/)) owns the host/NVMe primitives: the bake (`nvme_bake_nf4` re-quantises a bf16 or block-FP8 source to NF4; `nvme_arena.bake_expert_tensors` *relocates* native MXFP4 bytes verbatim), the reader, `nvme_residency.ColdTier`, and `capacity_for_bytes` for sizing `hot_rows` from measured free RAM. **experts4bit-qlora** owns binding the arena to a real model: `engines/nvme_experts.py` replaces the frozen module's forward for serving; `engines/nvme_train.py` leaves the adapter's forward alone and moves only the frozen base's *home* from pinned RAM to the arena. `[fast]` is the seam.

## Install

```bash
pip install "experts4bit-qlora[train,fast]"   # NVMe arena route (the example below): the streaming loader plus grouped-nf4-gemm's arena bake, reader, tier and kernels
pip install "experts4bit-qlora[train]"        # host-RAM route only: the streaming loader and pinned-host expert offload
```

## Smallest correct example

Needs: the `[train,fast]` extras, GPU + network + model download + a baked NF4 arena + local NVMe.

```python
import torch
from experts4bit_qlora import (enable_fast_train, enable_nvme_train_residency,
                               load_moe_4bit_streaming, verify_moe_4bit)

ARENA = "/nvme/qwen3-30b.nf4.arena"      # baked by grouped-nf4-gemm's nvme_bake_nf4
model, cfg = load_moe_4bit_streaming(
    "Qwen/Qwen3-30B-A3B", "cuda", torch.bfloat16, r=8, alpha=16,
    quant_type="nf4", arena=ARENA, arena_train=True,   # arena_train=True is REQUIRED for training
)
verify_moe_4bit(model, strict=True)
n_experts = getattr(cfg, "num_local_experts", None) or cfg.num_experts   # the loader's own rule
n = enable_nvme_train_residency(model, ARENA, hot_rows=n_experts)        # floor: at least num_experts
assert n > 0
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})  # checkpointing is required
n_fast = enable_fast_train(model, dgrad=True)   # after the engine
assert n_fast > 0
```

Serving a native-MXFP4 arena (DeepSeek-V4) is the other side of the seam — [`mxfp4-moe-training-and-residency.md`](mxfp4-moe-training-and-residency.md). Serving an NF4 arena uses `enable_nvme_residency(model, ARENA, hot_sets, hot_rows=...)` on a model loaded with `arena=ARENA` and *no* `arena_train`, with one `hot_sets` entry per MoE module from `hot_sets_from_profile`.

## Expected result

`enable_nvme_train_residency` returns the number of `ExpertsLoRA` modules moved onto the arena (one per MoE layer); `arena_train_stats(model)` reports the tier afterwards. Undersized `hot_rows` is refused at attach, not many steps in. `verify_moe_4bit(model, strict=True)` still passes because the experts remain `Experts4bit` stacks. On the serving side, `enable_nvme_residency` returns the number of modules patched and refuses to stamp a partial set.

## Supported scope

- Families in the register for this path: Qwen3-MoE, Gemma-4 and OLMoE (host-RAM ceiling receipts, `e4b.offload.arena-vs-host-ram`) and DeepSeek-V4-Flash (native MXFP4, `e4b.serve.deepseek-v4`). gpt-oss has no native-MXFP4 arena route here: `enable_mxfp4_nvme_residency` refuses its bias-carrying modules, and it has no arena-training route ([`mxfp4-moe-training-and-residency.md`](mxfp4-moe-training-and-residency.md)).
- Training through either tier needs gradient checkpointing (either kind). Attach the engine before `enable_fast_train`: it compresses the expert absmax, which the engines can't read.
- Arena formats: NF4 quantize-at-bake (four segments per expert row) and native MXFP4 relocation (six segments, fused on read). The manifest's `bake_mode` records which provenance claim the arena supports.
- Environment: Linux, NVIDIA CUDA sm_80 or newer, grouped-nf4-gemm at the `fast` extra's floor in `pyproject.toml` (grouped-nf4-gemm >= 0.43.0 at this commit; validated by CI), Triton (Linux-only), local NVMe or a fast block device, pinned host RAM for the hot tier; CI tests Python 3.11.

## Training with a pinned host copy

These options use a uniform NF4 streaming load. Set `offload=True, pin=True`,
enable non-reentrant gradient checkpointing, turn off the KV cache and call
`enable_fast_train(model, dgrad=True, absmax_dq=False)` before applying the
contexts. Complete forward and backward in the same context and CUDA stream.

Ordinary pinned NF4 layers in training mode now copy only the routed rows
by default with the settings above. This uses the IDs from grouped dispatch,
coalesces adjacent rows and checks coverage again in backward. The GPU buffer
still has the full layer shape. Set `E4B_TRAIN_EXACT_ROWS=0` to use whole-layer
transfers, for example to compare a workload that routes nearly every expert.
The log says once which of the two ran and, for whole layers, why.
An offloaded `layer_major_step` keeps whole-layer staging through backward,
even with `E4B_BACKWARD_PREFETCH=0`. Its forward can share a stack across
micro-batches, and recomputation can select different rows. Serving,
compressed scales, NVMe, prefetch, route reuse and arena policies are unchanged.

With `E4B_EXPERT_PROFILE`, a transfer of exact rows contributes the bytes
actually copied to that layer. Reusing rows already on the device adds
no transfer. The profiler groups timing under `exact`. The separate
`E4B_OFFLOAD_STATS` report keeps the `routed` label.

- For attention-only training, pass `expert_adapters=False` to
  `load_moe_4bit_streaming`, then add the attention adapters. Keep the default
  when loading any trained expert deltas. An omitted expert bank cannot
  accept a trained delta.
- For a Qwen3-MoE suffix, pass `expert_adapters=range(start, depth)`. Create
  `split = FrozenPrefix(model, start, max_bytes=budget)` after all patching.
  Use `split.parameters` for the optimizer. `split(ids, labels=labels)` caches
  the fixed prefix on CPU by exact input IDs, mask and positions.
  `cache=False` runs the full model for comparison. Only repeat inputs can hit.
  The byte limit covers hidden states. Rebuild on placement or code changes
  and call `split.clear()` after out-of-band data writes. The cache also cannot
  see a change on a prefix module: another `top_k` on a gate,
  `attention_dropout` on an attention layer, a hook or a replaced forward. Call
  `split.clear()` after one of these. Leave dropout, auxiliary router losses,
  autocast and prefix gradients off. An adapter tensor that is frozen when the
  prefix is built stays frozen.
- `resident_layers` copies whole banks. Its byte ceiling covers the selected
  weights and scales. Reserve additional memory for staging, activations,
  gradients and other processes. The check samples current device headroom.
- Optional `profiled_rows` uses `ExpertRowOrder`, introduced in grouped-nf4-gemm 0.53.0.
  It keeps the logical host original for saving plus a pinned copy for
  nonidentity orders. `max_host_bytes` is the budget for that copy, per layer. It
  counts each tensor at the power of two PyTorch pins, for example 432 MiB for a
  Qwen3-30B-A3B layer of 324 MiB. Use `spans=num_experts` to copy exact rows or a
  smaller cap to bound launches. Every destination is still full sized.

```python
# GPU, pinned host weights and a Qwen3-MoE model prepared as above. Supply profile counts and byte budgets.
from experts4bit_qlora.engines.frozen_prefix import FrozenPrefix
from experts4bit_qlora.engines.resident_layers import resident_layers
from experts4bit_qlora.engines.row_staging import profiled_rows
from nf4_qlora import ExpertRowOrder

# Example for a Qwen3-MoE suffix with two trainable layers.
split = FrozenPrefix(model, start, max_bytes=cache_budget)
blocks = model.model.layers
layout = ExpertRowOrder.from_counts(counts, hits)
with resident_layers(model, [start + 1], max_bytes=gpu_budget, reserve_bytes=reserve):
    with profiled_rows(blocks[start].mlp.experts, layout, spans=4, max_host_bytes=ram_budget) as rows:
        with rows.prefetch_on_recompute(blocks[start + 1].mlp.experts):
            split(ids, labels=labels).loss.backward()
```

The hint copies the previous forward's rows on a transfer stream. A custom
`predict` callable can return a subset or abstain. The dispatcher checks
the router's requested groups and fills every missing row before use. Inspect
`rows.stats` for consumed hints, wasted rows, hits, misses, copies and bytes.
Keep route-plan reuse, layer-major holds, CUDA graph capture and competing
prefetch modes disabled. Each policy owns its own layer. Exit the contexts
to return to the default streaming policy.

## Limitations

- **The training arena is a separate bake, on a GPU**: grouped-nf4-gemm's `nvme_bake_nf4` (`python -m nvme_bake_nf4 --snapshot <local snapshot dir> --out <arena>`) quantises a bf16 checkpoint's experts into the four NF4 segments `enable_nvme_train_residency` stages; the host-RAM ceiling receipts baked theirs with it (`bench/host-ram-ceiling/prep.sh`). `TRAIN_ARENA` in the trainer takes a *path* to such an arena. The register still lists `e4b.open.tr2-repro-gap` (open) for reproducing the TR2 training receipt; no TR2 rerun from an `nvme_bake_nf4` arena is recorded.
- `hot_rows` floors are hard: at least `k` for decode, approaching `min(T*k, num_experts)` for a prefill batch, and at least `num_experts` for training. Undersizing raises rather than thrashing.
- Training on an arena lifts the **host RAM** ceiling, not VRAM: one layer's full `[E, ...]` stack is still device-resident, and gradient checkpointing is required.
- The serving engines refuse `ExpertsLoRA`-wrapped modules rather than discard the adapter; `enable_mxfp4_nvme_residency` and training are mutually exclusive on one load.
- The per-step cost of arena training does not travel across cards (an arena step includes an NVMe read); quote it with the card attached (notes on `e4b.offload.arena-vs-host-ram`).
- Bulk host-RAM offload at decode is transfer-bound; for speed use the pipelined engine ([`run-moe-larger-than-vram.md`](run-moe-larger-than-vram.md)).

## Use this page when…

- **you are wiring a model** — `load_moe_4bit_streaming(..., offload=True)`, the arena loader (`arena=`, `arena_train=True`), `enable_nvme_residency` / `enable_mxfp4_nvme_residency` / `enable_nvme_train_residency` — this page, the model-level integration page.
- **you are choosing** a path by workload and by the memory tier that ran out — [`run-moe-larger-than-vram.md`](run-moe-larger-than-vram.md), the decision/router page.
- **you are baking, reading or sizing the tier itself** — `nvme_bake_nf4`, `bake_expert_tensors`, the reader, `ColdTier`, `capacity_for_bytes` — the kernel package's [stream-moe-experts-from-host-or-nvme.md](https://github.com/pjordanandrsn/grouped-nf4-gemm/blob/main/docs/solutions/stream-moe-experts-from-host-or-nvme.md).

## Related

- [`mxfp4-moe-training-and-residency.md`](mxfp4-moe-training-and-residency.md) — native MXFP4 arenas (gpt-oss, DeepSeek-V4).
- [`qlora-fused-moe-experts.md`](qlora-fused-moe-experts.md) — the training lane the arena feeds.
- [`../RESIDENCY-ENGINES.md`](../RESIDENCY-ENGINES.md) · [`../DEEPSEEK-V4.md`](../DEEPSEEK-V4.md) · [`../CHOOSING.md`](../CHOOSING.md) · [`../STATUS.md`](../STATUS.md)

## Evidence

Register: [`../claims.json`](../claims.json).

- `e4b.offload.arena-vs-host-ram` — measured: against a descending host-RAM cap the arena path completes where the pinned-RAM path is OOM-killed, on OLMoE, Gemma-4 and Qwen3-30B.
- `e4b.serve.deepseek-v4` — measured: DeepSeek-V4-Flash loads and generates with its experts served from an on-disk arena at small peak VRAM.
- `e4b.serve.informed-hot-sets` — measured: hot sets ranked from a routing profile beat index-ordered ones at identical VRAM on V4-Flash.
- `e4b.open.tr2-repro-gap` — open: reproducing the TR2 training receipt from published artifacts (see Limitations).
