# How do I offload MoE experts to host RAM, or serve and train them from an NVMe arena?
<!-- summary: Bind pinned host RAM or a baked NVMe arena to a real model with the streaming loader and the nvme_residency, mxfp4_nvme_residency and nvme_train_residency engines. -->

This page shows how to offload the experts of a Mixture-of-Experts (MoE) model when they do not fit on the GPU. You have two places to keep them:

- **Pinned host RAM.** Load with `load_moe_4bit_streaming(..., offload=True)`. The frozen 4-bit experts stay in CPU RAM and go to the GPU one layer at a time.
- **An NVMe arena.** Use this when the experts do not fit in host RAM either. Bake them into an arena with `grouped-nf4-gemm`, then attach it to the model. Rows are read from the drive on demand, and `hot_rows` of them stay in pinned RAM to absorb repeats.

To attach an arena, call `enable_nvme_residency` or `enable_mxfp4_nvme_residency` to serve, or `enable_nvme_train_residency` to train.

This is the model-level integration page. If you are still choosing a path, start with [`run-moe-larger-than-vram.md`](run-moe-larger-than-vram.md).

## Symptoms

- "offload MoE experts to system RAM" / "experts fit on NVMe but not in CPU RAM" / "OOM-killed on host memory while loading".
- "serve DeepSeek-V4 from disk" — the expert store is larger than any rented pod's pinned host RAM.
- The pinned host copy of a 30B-class MoE is what runs out during QLoRA, or you want to train an adapter over experts that live on NVMe.

## Why it happens

Layer-by-layer offload limits VRAM, but not host RAM. Host RAM still holds the packed experts of every layer at once.

Each token is routed to only a small fraction of the experts. The rest have to be reachable, but they do not have to be in memory.

An arena is a baked file that you can read one expert row at a time. Reads use `O_DIRECT` where the platform allows, so they do not need the page cache. Host RAM does not have to be larger than the arena ([`../RESIDENCY-ENGINES.md`](../RESIDENCY-ENGINES.md)).

## Which project solves it

**grouped-nf4-gemm** ([GitHub](https://github.com/pjordanandrsn/grouped-nf4-gemm), [PyPI](https://pypi.org/project/grouped-nf4-gemm/)) owns the host and NVMe primitives: the bake, the reader, and `capacity_for_bytes`, which sizes `hot_rows` from measured free RAM. **experts4bit-qlora** attaches the arena to a real model. The `[fast]` extra installs grouped-nf4-gemm.

There are two ways to bake. `nvme_bake_nf4` re-quantises a bf16 or block-FP8 checkpoint to NF4. `nvme_arena.bake_expert_tensors` moves native MXFP4 bytes into the arena unchanged.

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

The example sets up training from an arena.

To serve an NF4 arena instead, load with `arena=ARENA` and without `arena_train`. Then call `enable_nvme_residency(model, ARENA, hot_sets, hot_rows=...)`. Pass one `hot_sets` entry per MoE module, taken from `hot_sets_from_profile`.

To serve a native-MXFP4 arena (DeepSeek-V4), see [`mxfp4-moe-training-and-residency.md`](mxfp4-moe-training-and-residency.md).

## Expected result

- `enable_nvme_train_residency` returns the number of modules it moved onto the arena: one per MoE layer.
- `arena_train_stats(model)` reports on the arena afterwards.
- If `hot_rows` is too small, the call refuses when you attach, not many steps into training.
- `verify_moe_4bit(model, strict=True)` still passes.
- When you serve, `enable_nvme_residency` returns the number of modules it patched. It refuses to patch only some of them.

## Supported scope

- Measured model families: Qwen3-MoE, Gemma-4 and OLMoE under a host RAM limit, and DeepSeek-V4-Flash with a native MXFP4 arena. See Evidence below.
- gpt-oss has no native-MXFP4 arena path here, because `enable_mxfp4_nvme_residency` refuses modules that carry a bias. It has no arena training path either ([`mxfp4-moe-training-and-residency.md`](mxfp4-moe-training-and-residency.md)).
- Training with either path needs gradient checkpointing, of either kind.
- Attach the engine before you call `enable_fast_train`.
- There are two arena formats: NF4 quantize-at-bake and native MXFP4 relocation. The manifest's `bake_mode` records which one the arena is.
- Environment: Linux, NVIDIA CUDA sm_80 or newer, grouped-nf4-gemm at the `fast` extra's floor in `pyproject.toml` (grouped-nf4-gemm >= 0.43.0 at this commit; validated by CI), Triton (Linux-only), local NVMe or a fast block device, pinned host RAM for the hot tier; CI tests Python 3.11.

## Training with a pinned host copy

With the experts in pinned host RAM, training can copy only the routed rows of each layer. This is the default with a uniform NF4 streaming load, set up like this:

- Load with `offload=True, pin=True`.
- Turn on non-reentrant gradient checkpointing.
- Turn off the KV cache.
- Call `enable_fast_train(model, dgrad=True, absmax_dq=False)` before you enter the contexts below.

The GPU buffer still has the full layer shape. To copy whole layers instead, set `E4B_TRAIN_EXACT_ROWS=0`. An offloaded `layer_major_step` still stages whole layers through backward.

Three options build on this setup. The example below combines them.

- **Train only the last layers of a Qwen3-MoE model.** Pass `expert_adapters=range(start, depth)` to the loader. A layer loaded without expert adapters cannot accept a trained expert delta, so keep the default when you load one. After all patching, create `split = FrozenPrefix(model, start, max_bytes=budget)` and use `split.parameters` for the optimizer. `split(ids, labels=labels)` caches the output of the fixed prefix on the CPU. Only a repeated input can hit the cache. The cache cannot see a change on a prefix module: another `top_k` on a gate, `attention_dropout` on an attention layer, a hook or a replaced forward. Call `split.clear()` after one of these, and after you write data out of band. Rebuild the prefix after placement or code changes. Leave dropout, auxiliary router losses, autocast and prefix gradients off. An adapter tensor that is frozen when you build the prefix stays frozen.
- **Keep whole layers on the GPU.** `resident_layers` copies the whole expert bank of each layer you select. Its byte limit covers the weights and scales only. Leave memory for staging, activations, gradients and other processes.
- Optional `profiled_rows` uses `ExpertRowOrder`, introduced in grouped-nf4-gemm 0.53.0.
  It takes a row order built from profile counts, as in the example. `max_host_bytes` is the budget for its pinned copy, per layer. It counts each tensor at the power-of-two size that PyTorch pins, for example 432 MiB for a Qwen3-30B-A3B layer of 324 MiB. Use `spans=num_experts` to copy exact rows, or a smaller cap to limit the number of launches.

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

Run forward and backward in the same context and on the same CUDA stream. The example also gives a prefetch hint, which copies the previous forward's rows on a transfer stream. Every missing row is still filled before use. Read `rows.stats` for hits, misses, copies and bytes.

Keep route-plan reuse, layer-major holds, CUDA graph capture and competing prefetch modes disabled. Each policy owns its own layer. Exit the contexts to return to the default streaming policy.

## Limitations

- **The training arena is a separate bake, on a GPU.** Run grouped-nf4-gemm's `python -m nvme_bake_nf4 --snapshot <local snapshot dir> --out <arena>`. It quantises the experts of a bf16 checkpoint to NF4. `TRAIN_ARENA` in the trainer takes the path to that arena. For a worked example, see `bench/host-ram-ceiling/prep.sh`.
- One earlier training result has not yet been reproduced from published artifacts (see Evidence).
- `hot_rows` has hard floors: at least `k` for decode, approaching `min(T*k, num_experts)` for a prefill batch, and at least `num_experts` for training. A value that is too small raises an error.
- Training from an arena lifts the host RAM limit, not the VRAM limit. One layer's full expert stack is still on the GPU.
- The serving engines refuse modules wrapped in `ExpertsLoRA` instead of discarding the adapter. You cannot use `enable_mxfp4_nvme_residency` and training on the same load.
- The per-step cost of arena training does not carry over from one card to another. Each step includes an NVMe read.
- At decode, whole-layer offload to host RAM is limited by transfer speed. For speed, use the pipelined engine ([`run-moe-larger-than-vram.md`](run-moe-larger-than-vram.md)).

## Use this page when…

- **You are wiring a model**: this page, the model-level integration page.
- **You are choosing a path** by workload and by the memory that ran out: [`run-moe-larger-than-vram.md`](run-moe-larger-than-vram.md).
- **You are baking, reading or sizing the arena itself**, the NVMe primitives: the kernel package's [stream-moe-experts-from-host-or-nvme.md](https://github.com/pjordanandrsn/grouped-nf4-gemm/blob/main/docs/solutions/stream-moe-experts-from-host-or-nvme.md).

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
