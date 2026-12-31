# How can I run a Mixture-of-Experts model larger than my GPU's VRAM?
<!-- summary: Choose a residency path by workload and by the memory tier that ran out: pinned-host expert streaming, dense offload, profiled hot residency, or an NVMe arena. -->

Most of a Mixture-of-Experts (MoE) model is experts, and each token uses only a few of them. So the whole model does not have to sit on the card. This page helps you choose where the rest goes.

Start from what ran out:

- **The 4-bit experts do not fit in VRAM.** Load with `load_moe_4bit_streaming(..., offload=True)`. The experts stay in pinned host RAM and go to the card one layer at a time.
- **The dense side does not fit.** The dense side is the rest of the model: attention and embeddings. Add `enable_dense_offload`.
- **The experts do not fit in host RAM either.** Keep them in an NVMe arena, which is the expert weights written to a drive.
- **You are serving and have VRAM to spare.** Keep the most used experts on the card with `enable_pipelined_residency`.

Fitting is not a speed claim. Host streaming is what makes the model run at all. Profiled or paged residency is the path for serving speed. Absolute speed is specific to the machine; only ratios carry over.

To wire a path into a real model, see [`offload-moe-experts-to-cpu-or-nvme.md`](offload-moe-experts-to-cpu-or-nvme.md). For the arena format and its reader, see the kernel package's [stream-moe-experts-from-host-or-nvme.md](https://github.com/pjordanandrsn/grouped-nf4-gemm/blob/main/docs/solutions/stream-moe-experts-from-host-or-nvme.md).

## First choose the workload

| workload | start with | escalate to |
|---|---|---|
| QLoRA training | pinned-host 4-bit expert streaming (`offload=True`; `OFFLOAD_EXPERTS=1` in the trainer) | NVMe training residency (`enable_nvme_train_residency`) when host RAM also runs out |
| Serving / generation | streaming, or profiled residency (`hot_sets_from_profile` + `enable_pipelined_residency`) | the NVMe arena (`enable_nvme_residency`, `enable_mxfp4_nvme_residency`) when the expert store exceeds host RAM |

## What fits

Two measured examples. Both show that the model fits, not how fast it runs.

- **Training.** With `OFFLOAD_EXPERTS=1`, Qwen3-30B-A3B trained with fp32 adapters on an RTX A2000 12 GB at micro-batch 1 × accum 8. Peak allocated GPU memory was 10.463 GB in one run. Micro-batch 2 ran out of memory on that shared card.
- **Serving.** DeepSeek-V4-Flash, with 284B parameters, loads in about 10 s at 8.74 GiB peak VRAM. Its 147 GB expert arena is served from disk.

```text
VRAM overflow
  -> experts:       pinned-host expert streaming
  -> dense side:    dense offload
  -> spare VRAM:    profile-ranked hot residency
Host-RAM overflow
  -> expert store:  NVMe arena -> serving residency / training residency + checkpointing
```

## Symptoms

- "OOM even after 4-bit" on a 30B-class MoE (Qwen3-30B-A3B, Gemma-4-26B-A4B) on a 12 GB or 24 GB card.
- "run a MoE larger than VRAM" / "the experts don't fit" / "stream experts from host RAM".
- Unsure which path to take: the reference per-expert loop, the batched trainer, the fused kernel, host-streamed experts, or NVMe.
- The card fits the experts but not the attention and embeddings (the dense side).

## Why it happens

A MoE's weights are mostly experts, and each token uses only its top-k of them. For a forward pass, the card needs the dense side plus one layer's experts. At decode it needs only the experts each token is routed to.

Everything else can wait in pinned host RAM or in an arena on disk. Frozen 4-bit storage keeps the bytes that have to move small.

## Which project solves it

**experts4bit-qlora** decides where the expert weights live. **grouped-nf4-gemm** ([GitHub](https://github.com/pjordanandrsn/grouped-nf4-gemm), [PyPI](https://pypi.org/project/grouped-nf4-gemm/)) supplies the kernels and the arena reader that these paths run on. The `[fast]` extra installs it.

| what ran out | call | needs |
|---|---|---|
| the experts do not fit VRAM | `load_moe_4bit_streaming(..., offload=True)` (`OFFLOAD_EXPERTS=1` in the CLIs) | `[train]` |
| the dense side does not fit | `enable_dense_offload(model, "cuda")`; `DenseDiskSource(path)` when host RAM cannot hold it either | — |
| the experts do not fit host RAM, serving | `enable_nvme_residency(...)` / `enable_mxfp4_nvme_residency(...)` | `[fast]` + arena |
| the experts do not fit host RAM, training | `enable_nvme_train_residency(...)` | `[fast]` + arena + grad ckpt |
| serving, spare VRAM to trade | `enable_pipelined_residency(model, hot_sets, k_slots=k)` | `[fast]` |
| small GPU, strong CPU | `enable_cold_engine(model, hot_sets, dequant="auto")` | — |

## Install

```bash
pip install "experts4bit-qlora[train]"   # host-RAM training route: loader + pinned-host expert streaming (+ grouped-nf4-gemm for the backward index cache)
pip install "experts4bit-qlora[fast]"    # residency/NVMe/fast-kernel route: + grouped-nf4-gemm for the residency engines and NVMe arenas
```

## Smallest correct example

Needs: GPU + network + model download.

```python
import torch
from experts4bit_qlora import load_moe_4bit_streaming, verify_moe_4bit

model, config = load_moe_4bit_streaming(
    "Qwen/Qwen3-30B-A3B", "cuda", torch.bfloat16, r=8, alpha=16, quant_type="nf4",
    offload=True, pin=True, prefetch=True,   # prefetch: next layer's H2D copy overlaps this layer (no_grad only)
)
verify_moe_4bit(model, strict=True)
model.eval()
# do NOT call model.to("cuda"): the experts live in pinned host RAM by design
```

Or from the command line: `MODEL=Qwen/Qwen3-30B-A3B OFFLOAD_EXPERTS=1 BENCH_TOKENS=128 python -m experts4bit_qlora.infer`. Without `MODEL`, `infer` loads `allenai/OLMoE-1B-7B-0924`.

If the dense side is too large as well, add `enable_dense_offload(model, "cuda")`.

## Expected result

- `verify_moe_4bit(model, strict=True)` returns without an error.
- During a forward pass, `torch.cuda.max_memory_allocated()` stays near one layer's experts plus the dense side, not the whole model.
- `enable_dense_offload` returns a non-empty list of handles, and `dense_offload_report(handles)` describes them.
- Every `enable_*` call returns a count or a non-empty list of handles, or raises. Check what it returns.

## Supported scope

- Model families: the same as the loader ([`bitsandbytes-moe-load-in-4bit-still-ooms.md`](bitsandbytes-moe-load-in-4bit-still-ooms.md)).
- Offload is tested with nf4, int8 and bf16 storage. fp4, fp8 and fp16 use the same code path ([`../STORAGE-MODES.md`](../STORAGE-MODES.md)).
- Training with offload needs gradient checkpointing. The shipped trainer always turns it on. Attach offload or NVMe engines before `enable_fast_train`.
- Environment: Linux, NVIDIA CUDA, torch>=2.2, bitsandbytes>=0.43, transformers>=5.0; CI tests Python 3.11. Residency engines need grouped-nf4-gemm at the `fast` extra's floor in `pyproject.toml` (grouped-nf4-gemm >= 0.43.0 at this commit; validated by CI), with Triton (Linux-only) on an sm_80-or-newer GPU.

## Limitations

- Offloading whole layers is slow for decode at 26–30B scale, because every layer crosses PCIe. For serving, use the pipelined or paged engines.
- Choose the experts that stay on the card from a routing profile (`E4B_EXPERT_PROFILE`, `hot_sets_from_profile`), never by index. The gain depends on the host link, and one machine with a fast link showed none ([`../RESIDENCY-ENGINES.md`](../RESIDENCY-ENGINES.md)).
- `enable_pipelined_residency` runs only in eval mode under `no_grad`, with an untrained adapter. With a trained adapter it installs and warns but never runs, so a positive count is not enough: check the served path. `experts4bit_qlora.serve` treats residency and trained adapters as mutually exclusive ([`../CHOOSING.md`](../CHOOSING.md)).
- `enable_hot_residency` is deprecated. Use `enable_pipelined_residency`.
- A speed measured on one machine does not carry over to another. Only ratios do.

## Use this page when…

- **You are choosing a path** by workload and by the memory that ran out: this page.
- **You are wiring a model**: [`offload-moe-experts-to-cpu-or-nvme.md`](offload-moe-experts-to-cpu-or-nvme.md).
- **You are baking, reading or sizing the arena itself**: the kernel package's [stream-moe-experts-from-host-or-nvme.md](https://github.com/pjordanandrsn/grouped-nf4-gemm/blob/main/docs/solutions/stream-moe-experts-from-host-or-nvme.md).

## Related

- [`qlora-fused-moe-experts.md`](qlora-fused-moe-experts.md) — training on the offloaded experts.
- [`serve-large-moe-on-a-consumer-gpu.md`](serve-large-moe-on-a-consumer-gpu.md) — the paged serving engine.
- [`../CHOOSING.md`](../CHOOSING.md) · [`../RESIDENCY-ENGINES.md`](../RESIDENCY-ENGINES.md) · [`../STATUS.md`](../STATUS.md)

## Evidence

Register: [`../claims.json`](../claims.json).

- `e4b.offload.fits-30b-class` — measured: with `OFFLOAD_EXPERTS=1`, Qwen3-30B-A3B and Gemma-4-26B-A4B train on 12 GB where they OOM without it.
- `e4b.serve.informed-hot-sets` — measured: profile-ranked hot sets beat by-index at identical VRAM; the gain is a property of the host.
- `e4b.serve.deepseek-v4` — measured: DeepSeek-V4-Flash loads and generates with its experts served from an on-disk arena.
- `e4b.host.ratios-travel-absolutes-do-not` — measured: absolute s/step and tok/s are host-specific.
- `e4b.retired.inference-md-decode-grid` — superseded: the v0 offload decode grid is not the number to quote.
