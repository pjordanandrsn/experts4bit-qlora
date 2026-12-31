# How do I train and serve MoE models released in MXFP4 (gpt-oss, DeepSeek-V4)?
<!-- summary: Choose an MXFP4 loading or native-byte execution route by model and task; gpt-oss arena training is refused, while its separate experimental expert-training path remains unlicensed. -->

gpt-oss and DeepSeek-V4 are released with their experts in MXFP4. The loader can decode MXFP4 and re-quantise it to NF4. Or an engine can compute on the released bytes.

That a model loads does not mean every training or residency route supports it. Choose the model and the task first.

## Model, task and supported entry point

Find your model and task in this table. The [capability file](../capabilities.json) records the same routes.

| Model | Task | Entry point | Status and evidence |
|---|---|---|---|
| gpt-oss | Load a frozen NF4 re-quantisation | `load_moe_4bit_streaming`, then `verify_moe_4bit` | Supported load; experts are bare, without `ExpertsLoRA`, unless `E4B_GPTOSS_EXPERT_LORA=1` wraps them on its unfused reference loop (opt-in, unmeasured on hardware). The bare load is not expert training. |
| gpt-oss | Native MXFP4 serving in the paged engine | `engines.int4_experts.enable_serve_experts_int4` | Native-byte store; matches its own dequantized reference (`e4b.serve.p44.gptoss.store-r12.kl-vs-bf16.2026-09-19`). |
| gpt-oss | Bind the native-byte NVMe serving engine | `enable_mxfp4_nvme_residency` | **REFUSED** for bias-carrying modules; the generic epilogue is not faithful to this model. |
| gpt-oss | Train experts against an NVMe arena | `arena_train=True`, `enable_nvme_train_residency` | **REFUSED. No supported arena-training route.** See `training_support.gpt_oss.nvme_train`. |
| gpt-oss | Train native MXFP4 experts outside the arena route | grouped-nf4-gemm's `mxfp4_qlora.ExpertsMxfp4LoRA` | **Experimental, unlicensed.** The tp1 run has a canary and provenance check, but no parity pair. |
| DeepSeek-V4 | Load a re-quantised NF4 model | `load_moe_4bit_streaming`, then `verify_moe_4bit` | Implemented loading path; check the [model-specific scope](../DEEPSEEK-V4.md). |
| DeepSeek-V4 | Serve from released MXFP4 bytes in an arena | `enable_mxfp4_nvme_residency` after a relocation bake | Experimental capability; preserves native bytes and the model's epilogue. The recipe below uses this model. |
| DeepSeek-V4 | Train against a native-byte arena | `arena_train=True`, then `enable_nvme_train_residency` | Experimental; [CPU specification tests](../../tests/test_mxfp4_arena_train.py) cover layout/staging/numerics, not real-weight convergence or performance. |

In short:

- **gpt-oss.** Load it as NF4, or serve its native MXFP4 bytes in the paged engine. The native-byte NVMe serving engine (`enable_mxfp4_nvme_residency`) and arena training are refused. Expert training is opt-in or experimental, as the table shows.
- **DeepSeek-V4.** Load it as NF4, or serve from a native-byte arena. Arena serving and arena training are experimental.

## Two fidelity paths — choose before loading

Only the second path keeps the checkpoint's original expert bytes.

1. **Decode, then re-quantise to NF4.** `load_moe_4bit_streaming` decodes the released blocks and scales, then quantises them to the storage you asked for, NF4 by default. The decode is verified bit-identical to transformers' reference decode. The experts you serve are the quantiser's output, not the released bytes. Whether you can train expert adapters on them depends on the model, as the table shows. This path needs no arena and no kernel package.
2. **Native-byte path: keep the released MXFP4 blocks and scales.** For DeepSeek-V4, copy the checkpoint's own blocks and scales unchanged into an arena, then bind an engine to it. An arena is the expert weights written to a drive. For gpt-oss, `enable_serve_experts_int4` is the all-VRAM form of the same idea. On this path the checkpoint's own expert bytes do the computing.

## Symptoms

- "gpt-oss MXFP4 experts: training and residency" / "QLoRA on an MXFP4 checkpoint" / "MXFP4 expert inference kernel".
- The checkpoint ships `gate_up_proj_blocks` / `gate_up_proj_scales` (gpt-oss) or `I8` blocks with `F8_E8M0` scales (DeepSeek-V4), and a naive `from_pretrained` materialises them to bf16 first.
- `KeyError: 'F8_E8M0'` when staging a DeepSeek-V4 arena for training.

## Why it happens

MXFP4 (OCP microscaling FP4) stores two e2m1 nibbles per byte, in blocks of 32 values that share one e8m0 power-of-two scale. On top of that, gpt-oss adds per-expert biases, interleaved gate/up rows and a clamped GLU. DeepSeek-V4 keeps SwiGLU with one-sided and two-sided clamps, and stores its *dense* half as block-scaled FP8 ([`../DEEPSEEK-V4.md`](../DEEPSEEK-V4.md)).

You cannot move these experts to a uniform int4 grid. That fails the quality test, because NF4's levels sit on e2m1's and int4's do not ([`../SERVING-THROUGHPUT.md`](../SERVING-THROUGHPUT.md)).

## Which project solves it

**experts4bit-qlora** owns the model side: the MXFP4 decode, the gpt-oss and DeepSeek-V4 expert code, and the engines that bind the experts to a model.

**grouped-nf4-gemm** ([GitHub](https://github.com/pjordanandrsn/grouped-nf4-gemm), [PyPI](https://pypi.org/project/grouped-nf4-gemm/)) owns the native MXFP4 kernels, including the decode GEMV, and the arena bake. Take kernel-level questions there. The `[fast]` extra installs it.

## Install

```bash
pip install "experts4bit-qlora[train]"   # minimum/reference training: the loader (decode-then-NF4 path)
pip install "experts4bit-qlora[train,fast]"  # loader plus the native-byte engines used below
```

## Smallest correct example

This example serves DeepSeek-V4-Flash from its released MXFP4 bytes. First bake the arena. The bake relocates the bytes without re-quantising them.

Needs: GPU + network + the DeepSeek-V4-Flash snapshot on local disk + local NVMe with room for the arena (147 GB of experts, claim `e4b.serve.deepseek-v4`).

```bash
python -c "
from nvme_arena import bake_expert_tensors
from mxfp4_residency import V4_RESIDENCY_KINDS
bake_expert_tensors('/path/to/DeepSeek-V4-Flash', '/nvme/v4.mxarena',
                    name_template='layers.{layer}.ffn.experts.{expert}.{kind}',
                    kinds=V4_RESIDENCY_KINDS)"        # relocation: no re-quantisation
```

Then load the model against the arena and bind the serving engine.

Needs: the same GPU, the `[train]` and `[fast]` extras, and the arena baked above.

```python
import torch
from experts4bit_qlora import enable_mxfp4_nvme_residency, load_moe_4bit_streaming

model, cfg = load_moe_4bit_streaming("deepseek-ai/DeepSeek-V4-Flash", "cuda", torch.bfloat16,
                                     r=8, alpha=16, quant_type="nf4", arena="/nvme/v4.mxarena")
n = enable_mxfp4_nvme_residency(model, "/nvme/v4.mxarena",
                                k_slots=cfg.num_experts_per_tok, hot_rows=16)
assert n > 0
```

**To train against the arena (DeepSeek-V4 only, experimental):** load with `arena=..., arena_train=True`. Then call `enable_nvme_train_residency(model, arena, hot_rows=<expert count>)` with gradient checkpointing enabled ([`offload-moe-experts-to-cpu-or-nvme.md`](offload-moe-experts-to-cpu-or-nvme.md)).

**To take the default NF4 path instead:** call `load_moe_4bit_streaming("openai/gpt-oss-20b", ...)`, then `verify_moe_4bit(model, strict=True)`. It does not enable gpt-oss expert training.

## Expected result

- `enable_mxfp4_nvme_residency` returns the number of MoE modules it bound, one per layer.
- A model loaded with `arena=` has its experts on `meta`. It cannot run until you bind an engine.
- `enable_nvme_train_residency` returns the number of modules it moved. It refuses a `hot_rows` that is too small.
- On the NF4 path, `verify_moe_4bit(model, strict=True)` returns without raising. That proves the stack is 4-bit, not that it is the released bytes.

## Supported scope

- Model families: gpt-oss and DeepSeek-V4 Flash / Pro.
- A relocation bake preserves hashes, so the served bytes are the checkpoint's own. An arena quantised to NF4 at bake time holds the quantiser's output instead. The manifest's `bake_mode` records which one it is.
- Version floors, all from `pyproject.toml`: the `fast` extra's floor is grouped-nf4-gemm >= 0.43.0 at this commit (validated by CI). Two lower feature floors are recorded in its comment ladder and sit below the current floor: training on an MXFP4 arena landed in grouped-nf4-gemm 0.12.0 (the `F8_E8M0` scale tag; below it `check_arena_geometry` raises `KeyError`), and the MXFP4 grouped kernels' 64-bit expert offset (grouped-nf4-gemm#205) in 0.14.0.
- Environment: Linux, NVIDIA CUDA sm_80 or newer, Triton (Linux-only); CI tests Python 3.11.

## Limitations

- A uniform int4 grid cannot serve MXFP4 experts. For gpt-oss, `enable_serve_experts_int4` installs a native MXFP4 store instead. The store is opt-in and built for a single stream. Batched rows fall back to NF4 if you keep the stacks with `E4B_INT4_KEEP_NF4=1`.
- The quality result for that store is fidelity to the shipped bytes: 0.0019 nats/token from their dequantized form. It is not a measure of downstream quality.
- `enable_fast` skips MXFP4-arena modules on purpose.
- `enable_mxfp4_nvme_residency` refuses modules wrapped in `ExpertsLoRA`, because binding would discard the adapter. On one load, serve from the arena or train against it, not both.
- `ExpertsLoRA` trains gpt-oss's experts only on its unfused reference loop. You opt in with `E4B_GPTOSS_EXPERT_LORA=1`. Its cost against a fused route is not measured.
- DeepSeek-V4's full-width resident load does not fit a small card. Use the arena path.
- A training arena for a bf16 checkpoint is quantised to NF4 at bake time, with grouped-nf4-gemm's `nvme_bake_nf4` ([`offload-moe-experts-to-cpu-or-nvme.md`](offload-moe-experts-to-cpu-or-nvme.md)). That is not the native-byte path.
- Training on an MXFP4 arena is a capability, not a measured result. Its CPU tests (`tests/test_mxfp4_arena_train.py`) cover layout, staging and numerics, not convergence or performance on real weights.

## Related

- [`offload-moe-experts-to-cpu-or-nvme.md`](offload-moe-experts-to-cpu-or-nvme.md) · [`serve-large-moe-on-a-consumer-gpu.md`](serve-large-moe-on-a-consumer-gpu.md) · [`bitsandbytes-moe-load-in-4bit-still-ooms.md`](bitsandbytes-moe-load-in-4bit-still-ooms.md) · [`qlora-fused-moe-experts.md`](qlora-fused-moe-experts.md)
- [`../DEEPSEEK-V4.md`](../DEEPSEEK-V4.md) · [`../RESIDENCY-ENGINES.md`](../RESIDENCY-ENGINES.md) · [`../SERVING-THROUGHPUT.md`](../SERVING-THROUGHPUT.md) · [`../STATUS.md`](../STATUS.md)

## Evidence

Register: [`../claims.json`](../claims.json).

- `e4b.serve.gptoss.loader-faithful` — measured; the numeric receipt is in a private audit tree (`evidence_private`), the probe script is in-repo: MXFP4 dequant bit-identical to the reference, served expert path faithful to HF's reference math.
- `e4b.serve.deepseek-v4` — measured: DeepSeek-V4-Flash loads and generates with its experts served from an on-disk arena.
- `e4b.serve.informed-hot-sets` — measured: on V4-Flash's arena, profile-ranked hot sets beat by-index at identical VRAM.
- `e4b.serve.buildout.gptoss.b1.5090.2026-09-04` — measured: gpt-oss-20b's licensed stack is NF4 experts plus folds; the native MXFP4 store's row is speed with the quality gate open.
- Training on an MXFP4 arena: this page describes a capability; it carries no performance claim.
