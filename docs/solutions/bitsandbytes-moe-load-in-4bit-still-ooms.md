# Why does `load_in_4bit` still OOM on a Mixture-of-Experts model?
<!-- summary: bitsandbytes' 4-bit walker replaces only nn.Linear and skips a fused MoE's 3-D expert stacks, so load_moe_4bit_streaming quantises exactly those stacks and verify_moe_4bit proves it. -->

`load_in_4bit` uses bitsandbytes, which quantises only `nn.Linear` modules. In transformers v5, a MoE's experts are one fused 3-D `nn.Parameter` per layer, so they are silently left in bf16. The experts are most of the weights, so the model can still run out of memory (OOM).

To fix it, load with `load_moe_4bit_streaming` from `experts4bit-qlora`. It quantises the fused expert stacks on the way to the GPU. Then `verify_moe_4bit(model, strict=True)` proves it happened.

## Symptoms

- `from_pretrained(..., load_in_4bit=True)` or a `BitsAndBytesConfig` "worked", but the model still OOMs, or `nvidia-smi` shows a near-bf16 footprint.
- `model.layers.N.mlp.experts.gate_up_proj` / `down_proj` are still `torch.bfloat16` after loading; only attention and the router got `Linear4bit`.
- "4-bit loading skips MoE experts" / "bitsandbytes does not quantize the fused 3-D expert tensor" / "the experts are not an `nn.Linear`".
- PEFT cannot target the experts either: `target_modules` finds no Linear there.
- You want to *check* whether the experts are actually 4-bit (NF4) rather than trust the config.

## Why it happens

In transformers v5, each MoE layer's experts are fused into two stacked tensors, `gate_up_proj [E, 2I, H]` and `down_proj [E, H, I]`. The bitsandbytes 4-bit conversion looks for `nn.Linear` modules. A 3-D parameter is not one, so it is skipped without a warning. See the [upstream bitsandbytes issue](https://github.com/bitsandbytes-foundation/bitsandbytes/issues/1849).

The dense side, which is the rest of the model, shrinks. The experts do not, and they are the overwhelming majority of a MoE's bytes.

Some checkpoints are worse. A plain `from_pretrained` of an MXFP4 release such as DeepSeek-V4 first turns the fp4 experts into bf16 ([`../DEEPSEEK-V4.md`](../DEEPSEEK-V4.md)).

## Which project solves it

**experts4bit-qlora** does the loading and the quantising.

- `load_moe_4bit_streaming` streams the checkpoint onto the GPU one tensor at a time. It quantises each expert stack as it arrives and drops the bf16 source. The full bf16 model is never held in CPU or GPU RAM.
- `verify_moe_4bit` is a read-only check. It works on any model, including one loaded the stock way.

The quantised expert stacks are frozen storage. This step needs no kernel package. `grouped-nf4-gemm` comes in only when you want the fused GEMM ([`qlora-fused-moe-experts.md`](qlora-fused-moe-experts.md)). For how this relates to bitsandbytes and the upstream PR, see [`../BITSANDBYTES.md`](../BITSANDBYTES.md).

## Install

```bash
pip install "experts4bit-qlora[train]"   # the streaming loader needs transformers>=5.0
```

Other names, such as `e4b` and `experts4bit`, are lookup aliases of the same package. Install the canonical name shown above.

## Smallest correct example

Needs: GPU + network + model download.

```python
import torch
from experts4bit_qlora import load_moe_4bit_streaming, verify_moe_4bit

model, config = load_moe_4bit_streaming(
    "Qwen/Qwen3-30B-A3B", "cuda", torch.bfloat16, r=8, alpha=16, quant_type="nf4",
)
report = verify_moe_4bit(model, strict=True)   # raises if any expert stack is still bf16
print(report["n_quantized"], report["n_unquantized"])
```

To load a **pinned** checkpoint, pass `revision=<commit sha>`. A snapshot staged at that commit loads offline as it is, with no hand-written `refs/main`. Afterwards `config._commit_hash` holds the commit that was actually loaded. A snapshot that resolves to a different commit is refused.

Needs: CPU-only. The same check on a model you loaded some other way:

```python
from experts4bit_qlora import verify_moe_4bit

report = verify_moe_4bit(stock_model)          # e.g. from_pretrained(..., load_in_4bit=True)
for stack in report["unquantized"]:
    print(stack["module"], stack["dtype"], stack["shape"])   # the stacks bitsandbytes skipped
```

## Expected result

`verify_moe_4bit` returns a report: `{"quantized": [...], "unquantized": [...], "n_quantized": int, "n_unquantized": int}`.

- After the streaming loader, `n_unquantized == 0`. Every `quantized` entry reports `quant_type == "nf4"`, or the `quant_type` you passed.
- After a stock 4-bit load, `unquantized` lists each `...experts.gate_up_proj` with its bf16 dtype and 3-D shape. With `strict=True`, you get a `RuntimeError` that names the count and the fix.
- The loader refuses to return a model on which it quantised zero expert layers.

## Supported scope

- Model families: OLMoE, Qwen3-MoE / Qwen3.5-MoE, Gemma-4 (text tower), gpt-oss (MXFP4 experts, dequantised bit-identically), GraniteMoe and its shared / hybrid variants, Nemotron-H, LFM2-MoE, Jamba, Kimi K3 and DeepSeek-V4 Flash / Pro.
- Ten families are checked on a real published checkpoint. The others have only a toy checkpoint, are host-limited, or have none. The [support matrix](../ARCHITECTURE_SUPPORT.md) lists each one and says why.
- Checkpoints that store their experts the `qwen2_moe`, `mixtral` or `phimoe` way are read through that convention. For example, `qwen2_moe` also covers `deepseek_v2`, `ernie4_5_moe` and `qwen3_next`. That says where the weights are, not that the model's own expert epilogue is supported.
- Storage: `quant_type=` selects nf4 / fp4 / int8 / fp8 / bf16 / fp16 ([`../STORAGE-MODES.md`](../STORAGE-MODES.md)). The benchmarked default is nf4.
- Environment: Linux, an NVIDIA CUDA GPU, torch>=2.2, bitsandbytes>=0.43, transformers>=5.0. CI tests Python 3.11; `requires-python` says >=3.10, which is not tested.

## Limitations

- An unsupported `model_type` fails fast with a clear error. LongCat-Flash's identity experts are refused by name. `deepseek_v3` is blocked by stale remote code in the tiny checkpoint ([`../ARCHITECTURE_SUPPORT.md`](../ARCHITECTURE_SUPPORT.md)).
- `verify_moe_4bit` finds experts with a heuristic: a module whose class name contains `Experts` and that holds a 3-D float parameter. A new model family may need its class recognised.
- 4-bit on a card that already fits the model is a memory trade, not a speed-up. In one measurement (one expert projection, one rented RTX 5090, bitsandbytes 0.50.2) it also cost more energy than native bf16. That is not a statement about routed MoE execution.
- Gemma-4-26B-A4B failed to load on 2 of 6 rented hosts in September 2026, after the experts quantised. It has not been reproduced on the current loader ([#344](https://github.com/pjordanandrsn/experts4bit-qlora/issues/344)).
- DeepSeek-V4's full-width resident load stacks one layer's experts in bf16 before it quantises them. On a small card, use the arena path ([`../DEEPSEEK-V4.md`](../DEEPSEEK-V4.md)).
- `python -m experts4bit_qlora.verify --manifest ...` checks a placement manifest, not a model. To check a model, use the Python function above.

## Related

- [`qlora-fused-moe-experts.md`](qlora-fused-moe-experts.md) — train adapters over the quantised stack.
- [`run-moe-larger-than-vram.md`](run-moe-larger-than-vram.md) — when 4-bit experts still exceed VRAM.
- [`mxfp4-moe-training-and-residency.md`](mxfp4-moe-training-and-residency.md) — checkpoints released in MXFP4.
- [`../BITSANDBYTES.md`](../BITSANDBYTES.md) · [`../STORAGE-MODES.md`](../STORAGE-MODES.md) · [`../STATUS.md`](../STATUS.md) · [`../../README.md`](../../README.md)

## Evidence

Register: [`../claims.json`](../claims.json). Status words as in [`../STATUS.md`](../STATUS.md).

- `e4b.train.olmoe-fits` — measured: bf16 OLMoE-1B-7B OOMs a 12 GB card, 4-bit loads and trains; the loader never materialises bf16 under a container RAM cap.
- `e4b.serve.gptoss.loader-faithful` — measured; the numeric receipt is in a private audit tree (`evidence_private`), the probe script is in-repo: gpt-oss MXFP4 dequant is bit-identical to the reference.
- `e4b.train.energy-honest.5090.2026-10-05` — measured: on the measured comparator (one rented RTX 5090, bitsandbytes 0.50.2, one expert projection, medians of three passes) 4-bit cost more energy per op than native bf16 when the model already fits, and the fused 4-bit MoE forward's J/token falls steeply as batch grows. Supersedes `e4b.train.energy-honest.scoped-a2000`, `e4b.train.energy-honest.a2000-bnb0502.2026-10-04` and `e4b.train.energy-honest` (all superseded).
