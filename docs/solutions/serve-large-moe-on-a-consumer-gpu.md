# How do I serve a large MoE on a consumer GPU (RTX 5090 class)?
<!-- summary: The paged decode runner with experts on grouped-nf4-gemm's kernels is the measured serving path on one RTX 5090-class GPU; the HTTP shim is a separate reference-path deployment. -->

Load the experts in 4-bit with `experts4bit-qlora`. Then choose how to serve. These paths are not the same:

- **The measured decode path** is the paged runner, `PagedModelRunner`. It uses a paged fp8 KV cache and paged attention, with the experts on `grouped-nf4-gemm`'s kernels. The bench harness `bench/hybrid-g9/step_decomp.py` drives it and produced the measured results.
- **The HTTP shim**, `python -m experts4bit_qlora.serve`, is a reference deployment. It does not use the paged runner or `enable_fast`.

The serving options are opt-in: NF4 experts on the grouped GEMM, int4 experts, calibrated int4 attention, fused glue, the router epilogue and the paged fp8 KV cache. Each one is accepted for a model family only when it passes that family's quality gate. The measurements per family, all under one protocol, are in [`../SERVING-THROUGHPUT.md`](../SERVING-THROUGHPUT.md).

## Choose the surface you need

| Goal | Requirements | Engine and API | What the evidence establishes |
|---|---|---|---|
| Run an HTTP service | `[serve]`, checkpoint, GPU and host RAM; an adapter file for the example below | `python -m experts4bit_qlora.serve`; stock `model.generate`; `/health`, `/generate`, `/v1/completions` | A reference-path deployment. The decode census numbers are not measurements of this HTTP service. |
| Attach grouped NF4 kernels in Python | `[train,fast]`, checkpoint and compatible CUDA GPU | `load_moe_4bit_streaming`, `model.eval()`, `enable_fast` | The example verifies loading and patch engagement. It does not configure the census's complete paged decode stack. |
| Inspect or reproduce a measured decode arm | The receipt's exact commits, model, hardware, packs and flags | `bench/hybrid-g9/step_decomp.py`, `PagedModelRunner` and the arm's recorded engines | Per-arm throughput and parity in the [bo7 receipt](../../bench/hybrid-g9/throughput-20260904/bo7/README.md), with scope in [STATUS](../STATUS.md). No cross-family or HTTP throughput inference. |

## Symptoms

- "serve a 30B MoE on an RTX 5090" / "fast MoE inference on a consumer NVIDIA GPU with 4-bit experts" / "Mixtral 8x7B with 4-bit experts on one GPU".
- "paged KV cache decode for a quantized MoE" / "is there an FP8 paged-attention path for 4-bit MoE serving".
- "grouped NF4 GEMM" / "compute directly on NF4 packed weights" / "INT4 decode GEMV for MoE experts".

## Why it happens

Single-stream decode is bandwidth-bound. Each token reads the routed experts plus the unquantised attention and output head. The 4-bit path that the experts take decides how many bytes and launches this costs.

The reference per-expert path decodes NF4 to bf16 and reads it again. That takes several launches per active expert.

bitsandbytes ≥ 0.50.0 CUDA inference can consume packed 4-bit weights directly for a supported ordinary 2-D matrix, but that is a per-`Linear` contract; a routed MoE stack — many expert matrices, variable group sizes, one launch — is a separate contract, and it is the one `grouped-nf4-gemm` supplies ([`../BITSANDBYTES.md`](../BITSANDBYTES.md)).

Three changes make decode cheaper:

- Fusing the decode into the grouped GEMM removes the round trip through bf16.
- Quantising attention and the KV cache removes more bytes.
- Folding the norm, residual, rotary and router glue removes launches.

## Which project solves it

**grouped-nf4-gemm** ([GitHub](https://github.com/pjordanandrsn/grouped-nf4-gemm), [PyPI](https://pypi.org/project/grouped-nf4-gemm/)) owns the kernels: the grouped NF4 GEMM, the int4-b32 GEMV and its GPTQ-style packer, the MXFP4 GEMM/GEMV, FP8 paged attention and the decode glue.

**experts4bit-qlora** owns the engines and the serving surface. The `[fast]` extra installs the kernel package.

Each serving option has an entry point, and some have a flag:

| lever | entry point | flag read by the package |
|---|---|---|
| NF4 experts on the grouped GEMM | `enable_fast(model)` | — |
| int4-b32 experts (single-stream, all-VRAM path) | `engines.int4_experts.enable_serve_experts_int4(model, source_dir)` | — |
| calibrated int4 attention (opt-in: output head, dense MLP) | `calibrate_attention_hessians` + `enable_serve_attn_int4_calib` | `E4B_SERVE_ATTN_INT4_CALIB=1` via `enable_from_env` |
| the same, from a hash-pinned pack (no calibration at load) | `dump_attn_int4_artifact` / `enable_serve_attn_int4_from_artifact` | `E4B_SERVE_ATTN_INT4_DUMP=<dir>` writes one; `E4B_SERVE_ATTN_INT4_ARTIFACT=<dir>` + `E4B_SERVE_ATTN_INT4_FINGERPRINT=sha256:…` load one, via `enable_from_env` |
| fused glue round 1 (RMSNorm) | `engines.glue_fuse.fuse_t1_glue` | `E4B_FUSE_T1_GLUE=1` |
| fused glue round 2 (residual+norm, norm+rotary, rotary-only) | `engines.glue_r2.fuse_t1_glue_r2` | `E4B_FUSE_T1_GLUE_R2=1` |
| router epilogue | `engines.router_epilogue.fuse_router_epilogue` | `E4B_FUSE_ROUTER_EPI=1` |
| paged fp8 KV cache | `engines.fp8_paged_kv` + `engines.paged_attention` | — |

`python -m experts4bit_qlora.serve_paged` reads these flags and the int4 flags (`E4B_SERVE_EXP_INT4`, …). Its `/health` shows what each one patched ([`../SERVING.md`](../SERVING.md)). The HTTP shim and `infer` read none of them. To enable the int4 experts in code, call `engines.int4_experts.enable_serve_experts_int4(model, source_dir)`.

## Install

```bash
pip install "experts4bit-qlora[train,fast]"  # complete loader + grouped-kernel library example
pip install "experts4bit-qlora[serve]"   # HTTP shim (optional): the FastAPI reference-path deployment
```

## Smallest correct example

### Library: load and attach grouped NF4 kernels

Needs: GPU + network + model download. This is the library path — NF4 experts on the grouped GEMM — not the HTTP shim launch below.

```python
import torch
from experts4bit_qlora import enable_fast, fast_available, load_moe_4bit_streaming, verify_moe_4bit

assert fast_available(), "grouped-nf4-gemm is not importable (or CUDA is down); enable_fast does not check this"
model, config = load_moe_4bit_streaming("Qwen/Qwen3-30B-A3B", "cuda", torch.bfloat16,
                                        r=8, alpha=16, quant_type="nf4")
verify_moe_4bit(model, strict=True)
model.eval()                        # load-bearing: the patched wrapper forward takes the reference path while mod.training is set
n = enable_fast(model)
assert n > 0, "no eligible expert module was patched (0 never means a missing kernel)"
```

Call `model.eval()` before `enable_fast`. In training mode the patched modules take the reference path.

### HTTP: launch the reference service

Install `[serve]` as shown above. You also need an adapter file produced by training.

The shim loads the model itself with `load_moe_4bit_streaming`. By default it streams the experts from pinned host RAM. It runs stock `model.generate` on the reference expert path and swaps LoRA adapters per request. Only `E4B_RESIDENCY=pipelined` attaches a kernel-backed engine ([`../SERVING.md`](../SERVING.md)).

```bash
# HTTP: localhost only by default; E4B_TOKEN + E4B_HOST=0.0.0.0 to expose it
E4B_ADAPTERS="alpaca=./out/adapter_best.pt" python -m experts4bit_qlora.serve   # 127.0.0.1:8777
curl -s localhost:8777/health
curl -s localhost:8777/generate -H 'content-type: application/json' \
     -d '{"prompt": "### Instruction:\nSay hi.\n\n### Response:\n", "adapter": "alpaca"}'
```

### Measured decode: follow the recorded configuration

Start from the [benchmark record](../../bench/hybrid-g9/throughput-20260904/bo7/README.md). It names the model, the commits, the calibration pack and the configuration of each run. Then read the [bench harness](../../bench/hybrid-g9/step_decomp.py). Your paged runner, calibration and residency settings must match the run you compare with.

Setting fusion flags on the HTTP launch does not reproduce a measured run. The shim does not read those flags and does not use the paged runner.

## Expected result

- `enable_fast` returns the number of expert modules it patched, one per MoE layer.
- `enable_fast` does not report a missing `grouped-nf4-gemm`. The first forward pass that reaches the fused path raises `ImportError`. So check `fast_available()` first, as the example does.
- From the shim, `GET /health` returns status, adapters, queue depth and GPU memory. It does not block behind a generation.
- `POST /generate` returns `{text, adapter, tokens, tok_per_s, swap_ms, stopped}`, or SSE events with `stream: true`.
- `/v1/completions` and `/v1/models` are OpenAI-compatible ([`../SERVING.md`](../SERVING.md)).

## Supported scope

Six model families were measured under one protocol on a rented RTX 5090-class card: Qwen3-30B-A3B, OLMoE-1B-7B, Granite-3.1-3B-A800M, gpt-oss-20b, Gemma-4-26B-A4B and Mixtral-8x7B-Instruct.

This is where each family stands after the 2026-09-05 throughput benchmark ([`../STATUS.md`](../STATUS.md), [`../SERVING-THROUGHPUT.md`](../SERVING-THROUGHPUT.md)). Every ratio there is against the same family's NF4 run on the same machine.

- **Qwen3:** int4 experts with streamed 64k-token GPTQ calibration, C4-calibrated int4 attention, the round-1 and round-2 glue folds, the router epilogue and the decode glue. It is the one stack accepted on both test texts.
- **OLMoE and Mixtral:** NF4 experts. Their calibrated and int4 stacks were measured, but none is accepted. Calibrated attention is refused on OLMoE, and Mixtral's int4 stacks fail their second text.
- **Gemma-4:** NF4 experts with the exact round-1 norm fold and the router epilogue. The K8 quality gate (`experts4bit_qlora.k8_gate`) has no test for this family, so nothing on it has passed K8.
- **Granite:** NF4 experts with the round-1 and round-2 glue folds and the router epilogue. This stack is accepted by its K8 reading.
- **gpt-oss:** NF4 experts with the exact folds. Its quality test has no verdict yet, for lack of a raw-text test.

Environment: Linux, NVIDIA CUDA sm_80 or newer, grouped-nf4-gemm at the `fast` extra's floor in `pyproject.toml` (grouped-nf4-gemm >= 0.43.0 at this commit; validated by CI), Triton (Linux-only); CI tests Python 3.11.

## Limitations

- Not a vLLM replacement. In a head-to-head on one RTX 5090 on 2026-09-22, with identical prompt token ids and decode against decode ([`bench/p58/RESULTS-p58.md`](../../bench/p58/RESULTS-p58.md)), vLLM 0.30.0 serving Qwen's GPTQ-Int4 checkpoint via Marlin decoded 1.087× faster than this package's current int4 stack at B=1 (260.3 vs 239.4 tok/s) and 1.396× faster at B=16 (1925.6 vs 1379.2). It was 2.562× and 3.980× faster than the NF4 control on the same machine. This covers graph decode at B=1 and B=16, on one machine and one prompt set. vLLM's number includes its serving loop and this package's does not, so vLLM's engine advantage is understated.
- Every serving number was measured on one rented RTX 5090-class card. No smaller card has a serving result. The decode numbers are not measurements of the HTTP shim.
- Granite's int4 experts do not pass the K8 quality gate. The accepted Granite stack keeps NF4 experts.
- Gemma-4 has no parity reference at 512-token resolution ([#359](https://github.com/pjordanandrsn/experts4bit-qlora/issues/359)). Gemma-4-26B-A4B failed to load on 2 of 6 rented hosts in September 2026, after the experts quantised. It has not been reproduced on the current loader ([#344](https://github.com/pjordanandrsn/experts4bit-qlora/issues/344)).
- For gpt-oss, raw-text perplexity cannot rank configurations. A uniform int4 grid cannot hold its MXFP4 experts.
- Calibrated int4 attention is a Qwen-specific win. Elsewhere it is refused on quality.
- Read a parity difference against the model's routing-flip floor, never against zero ([`../SERVING-PARITY.md`](../SERVING-PARITY.md)).
- The HTTP shim is an availability deployment. It runs one generation at a time, at batch size 1. It has no `/v1/chat/completions`.

## Related

- [`run-moe-larger-than-vram.md`](run-moe-larger-than-vram.md) · [`offload-moe-experts-to-cpu-or-nvme.md`](offload-moe-experts-to-cpu-or-nvme.md) · [`mxfp4-moe-training-and-residency.md`](mxfp4-moe-training-and-residency.md)
- [`../SERVING.md`](../SERVING.md) · [`../SERVING-THROUGHPUT.md`](../SERVING-THROUGHPUT.md) · [`../SERVING-PARITY.md`](../SERVING-PARITY.md) · [`../ARCHITECTURE_SUPPORT.md`](../ARCHITECTURE_SUPPORT.md) · [`../STATUS.md`](../STATUS.md)

## Evidence

Register: [`../claims.json`](../claims.json). The position, **measured** (receipt `bench/hybrid-g9/throughput-20260904/bo7/`, the 2026-09-05 census under the shipped code): `e4b.serve.census.bo7.qwen3.b1.5090.2026-09-05`, `e4b.serve.census.bo7.qwen3.b16.5090.2026-09-05`, `e4b.serve.census.bo7.granite.b1.5090.2026-09-05`, `e4b.serve.census.bo7.granite.b16.5090.2026-09-05`, `e4b.serve.census.bo7.olmoe.b1.5090.2026-09-05`, `e4b.serve.census.bo7.olmoe.b16.5090.2026-09-05`, `e4b.serve.census.bo7.gptoss.b1.5090.2026-09-05`, `e4b.serve.census.bo7.gptoss.b16.5090.2026-09-05`, `e4b.serve.census.bo7.gemma4.b1.5090.2026-09-05`, `e4b.serve.census.bo7.gemma4.b16.5090.2026-09-05`, `e4b.serve.census.bo7.mixtral.b1.5090.2026-09-05`, `e4b.serve.census.bo7.mixtral.b16.5090.2026-09-05`, with every arm the lane ran in `e4b.serve.census.bo7.<family>.census.5090.2026-09-05`; the licence behind Qwen3's position, **measured** (receipt `bench/hybrid-g9/throughput-20260904/bo6/`): `e4b.serve.buildout.bo6c.qwen3.all-calibexp-streamed-64k.k8.2026-09-05`. Behind them, each quoted with its own box and never divided into a census number — the 2026-09-04 protocol table, **measured** (receipt `bench/hybrid-g9/throughput-20260904/`): `e4b.serve.tp.olmoe.b1.5090.2026-09-04`, `e4b.serve.tp.olmoe.b16.5090.2026-09-04`, `e4b.serve.tp.granite.b1.5090.2026-09-04`, `e4b.serve.tp.granite.b16.5090.2026-09-04` (fastest arms, not licensed), `e4b.serve.tp.gptoss.b1.5090.2026-09-04`, `e4b.serve.tp.gptoss.b16.5090.2026-09-04`, `e4b.serve.tp.gemma4.b1.5090.2026-09-04`, `e4b.serve.tp.gemma4.b16.5090.2026-09-04`, `e4b.serve.tp.mixtral.b1.5090.2026-09-04`, `e4b.serve.tp.mixtral.b16.5090.2026-09-04`; that table's Qwen3 rows, `e4b.serve.tp.qwen3.b1.5090.2026-09-04` and `e4b.serve.tp.qwen3.b16.5090.2026-09-04`, are superseded by the census rows above (their round-to-nearest int4 class failed its second text). Build-out validation, **measured** (receipt `bench/hybrid-g9/throughput-20260904/bo3/`): `e4b.serve.buildout.qwen3.b1.5090.2026-09-04`, `e4b.serve.buildout.granite.b1.5090.2026-09-04`, `e4b.serve.buildout.granite.b16.5090.2026-09-04`, `e4b.serve.buildout.gemma4.b1.5090.2026-09-04`, `e4b.serve.buildout.gemma4.b16.5090.2026-09-04`, `e4b.serve.buildout.mixtral.b1.5090.2026-09-04`, `e4b.serve.buildout.mixtral.b16.5090.2026-09-04`, `e4b.serve.buildout.gptoss.b1.5090.2026-09-04`. Quality, **measured-private**: `e4b.parity.qwen3.paged-vs-own-attention`, `e4b.parity.granite.paged-vs-own-attention`, `e4b.parity.gptoss.paged-vs-own-attention` (indistinguishable from the model's own attention), `e4b.parity.gemma4.no-reference`; the per-model routing-flip floor they are read against, **measured**: `e4b.parity.moe-routing-flip-floor`. The same-box head-to-head against vLLM 0.28.0, **measured** (receipt `bench/h2h-20260905/p37/`): `e4b.serve.h2h.vllm-0.28.0.qwen3.5090.2026-09-05` (vLLM against the NF4 control; no licensed-stack ratio quoted, its arms void on that box) and `e4b.serve.h2h.vllm-0.28.0.qwen3.5090.2026-09-05.gate` (the registered gate on that box's re-derived pack: FAIL on C4 validation) with one row per arm under `e4b.serve.h2h.vllm-0.28.0.qwen3.5090.2026-09-05.arm.*`; its 2026-09-03 predecessor `e4b.serve.h2h.vllm.same-box` is superseded (the round-to-nearest int4 class, a different box, vLLM version unrecorded). Qwen3 single-stream speed of that 2026-09-03 class, **measured-private**: `e4b.serve.b1.qwen3-30b.nf4.5090.2026-09`, `e4b.serve.b1.qwen3-30b.int4attn-calib.5090`; its batched speed, **measured** (receipt `bench/hybrid-g9/b16close/`): `e4b.serve.b16.qwen3-30b.int4.5090`. CUDA-graph capture, **measured**: `e4b.serve.cuda-graph-capture`.
