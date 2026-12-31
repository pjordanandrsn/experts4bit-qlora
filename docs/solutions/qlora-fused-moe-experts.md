# How do I QLoRA-train the fused experts of a MoE (per-expert LoRA on 4-bit experts)?
<!-- summary: ExpertsLoRA adds a trainable per-expert low-rank delta before each routed expert's activation over a frozen NF4 stack PEFT cannot target; enable_fast_train runs it on grouped kernels. -->

PEFT cannot attach LoRA to the experts of a fused MoE checkpoint. This package can. It trains one LoRA pair per expert, over frozen 4-bit experts.

- Load with `load_moe_4bit_streaming`. Each MoE layer gets a frozen NF4 `Experts4bit` stack, wrapped in trainable `ExpertsLoRA` adapters.
- Train with `python -m experts4bit_qlora.train` or your own loop.
- For speed, call `enable_fast_train(model, dgrad=True)` from the `[fast]` extra and check its return value. In the trainer, set `FAST_TRAIN=1`.

Speed, memory and the comparison with Unsloth are under Measured result.

## The abstraction that fails, and what replaces it

PEFT expects `nn.Linear` targets. A fused MoE checkpoint stores each layer's experts as stacked 3-D projections, `gate_up_proj [E, 2I, H]` and `down_proj [E, H, I]`. So `target_modules` finds no per-expert `Linear`.

A single delta on the whole stack would compute the wrong function. The low-rank term must be applied per routed expert, *before* that expert's activation: `act(W_e x + B[e] A[e] x)`, not `act(W_e x) + d`.

`ExpertsLoRA` does this with one `A[e]` / `B[e]` pair per expert over the frozen packed base. `grouped-nf4-gemm` supplies the fused grouped forward and, with `dgrad=True`, the optional input-gradient kernel.

```text
Ordinary PEFT:     nn.Linear per projection  <-  LoRA A/B hooked on each Linear
Fused checkpoint:  experts.gate_up_proj [E, 2I, H], experts.down_proj [E, H, I]   (no per-expert Linear)
        |
        v
Experts4bit frozen packed base   +   ExpertsLoRA A[e] / B[e], one pair per expert
        |
        v
per-routed-expert delta, applied BEFORE the activation:  act(W_e x + B[e] A[e] x)
        |
        v
grouped forward (grouped-nf4-gemm)   +   optional dgrad (enable_fast_train(model, dgrad=True))
```

| component | state | where it is decided |
|---|---|---|
| packed expert base (`Experts4bit`, NF4 by default) | frozen | `quant_type=` on the loader; `ExpertsLoRA.__init__` sets `requires_grad=False` on every base parameter |
| per-expert `A[e]` / `B[e]` (`ExpertsLoRA`) | trainable; `B` is zero-initialised, so the delta starts at exactly zero | `r`, `alpha` on the loader; `R`, `ALPHA` in the trainer |
| router (`mlp.gate.weight`) | **frozen by default** — `TRAIN_ROUTER=0`; `TRAIN_ROUTER=1` trains it at 0.1× the LoRA learning rate | its own trainer switch, separate from `TRAIN_EXPERTS` and `TRAIN_ATTENTION`; the trainer selects parameter names ending in `mlp.gate.weight`, `ExpertsLoRA` itself never touches the router, and the placement ablation found training it hurts (`e4b.train.ablation`) |
| attention LoRA (`LoRALinear` over the frozen q/k/v/o) | trainable by default (`TRAIN_ATTENTION=1`) | a trainer switch |
| expert execution | reference per-expert loop (default), batched fallback (`enable_batched_train`), or fused grouped path (`enable_fast_train`, optional `dgrad=True`) | your call after loading; `train.main()` enables neither for you |
| base identity | verified, not assumed | `verify_moe_4bit(model, strict=True)` at load; the separate [fused-train gate](../../bench/fused-train-gate/RESULTS-fused-train-gate.md) checked frozen bytes with a nonempty hash and a byte-flip control (see the distinction below); `python -m experts4bit_qlora.infer` serves the adapter over the same NF4 base it was trained against |

## Symptoms

- "QLoRA a Qwen3 MoE on a 24 GB GPU" / "fine-tune fused MoE experts with LoRA on a consumer GPU".
- "experts4bit-qlora vs Unsloth for MoE QLoRA" / "is Unsloth faster than e4b on a 4-bit MoE" — the measured result below, one identical problem on one box.
- PEFT does not see the expert parameters: `target_modules` matches no `nn.Linear` under `mlp.experts`, because the experts are a fused 3-D tensor (`gate_up_proj`, `down_proj`).
- Stock `load_in_4bit` leaves the experts in bf16 and the run OOMs ([`bitsandbytes-moe-load-in-4bit-still-ooms.md`](bitsandbytes-moe-load-in-4bit-still-ooms.md)).
- Training works but every step crawls through a per-expert Python loop.
- `enable_fast_train` returned `0` (or something falsy) and nothing changed.
- You need loss parity with a bf16 run, not just a falling curve.

## Why it happens

`ExpertsLoRA` re-implements the expert math. Each expert `e` gets a trainable `scaling * (x @ A[e].T) @ B[e].T` term beside its frozen 4-bit projections. In backward the base is dequantised again, so no dequantised copy is held ([`../BITSANDBYTES.md`](../BITSANDBYTES.md)).

The reference forward is a loop over the experts, by design. The speed comes from the kernels.

## Which project solves it

**experts4bit-qlora** provides the adapter (`ExpertsLoRA`), the streaming loader, the trainer and offload during training. **grouped-nf4-gemm** ([GitHub](https://github.com/pjordanandrsn/grouped-nf4-gemm), [PyPI](https://pypi.org/project/grouped-nf4-gemm/)) provides the kernels that `enable_fast_train` uses. The `[fast]` extra installs it. If it will not build, `enable_batched_train` is a fallback that needs no extras.

## Install

```bash
pip install "experts4bit-qlora[train]"   # minimum/reference training: loader + trainer
pip install "experts4bit-qlora[train,fast]"  # complete install for the accelerated example below
```

## Smallest correct example

Needs: Linux, a CUDA GPU supported by the kernels, enough host RAM for the offloaded checkpoint, network access and the model download. Install `[train,fast]` above. This is a one-step expert-adapter smoke example; it is not a convergence run or a reproduction of the benchmark.

```python
import torch
from transformers import AutoTokenizer
from experts4bit_qlora import enable_fast_train, load_moe_4bit_streaming, verify_moe_4bit

model, config = load_moe_4bit_streaming(
    "Qwen/Qwen3-30B-A3B", "cuda", torch.bfloat16, r=8, alpha=16,
    quant_type="nf4", offload=True,          # offload=True: experts in pinned host RAM, one layer on the GPU
)
verify_moe_4bit(model, strict=True)
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})  # checkpointing is required with offload
n = enable_fast_train(model, dgrad=True)
assert n > 0, "still on the per-expert loop: grouped-nf4-gemm missing?"

# Match the trainer's expert-only parameter selection; freeze attention,
# router and all base weights. The loader has already attached expert LoRA.
trainable = []
for name, parameter in model.named_parameters():
    is_expert_lora = "experts" in name and "lora" in name
    parameter.requires_grad_(is_expert_lora)
    if is_expert_lora:
        trainable.append(parameter)
assert trainable, "no expert adapters to train"
optimizer = torch.optim.AdamW(trainable, lr=1e-4)
model.config.use_cache = False
model.enable_input_require_grads()
model.train()

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-30B-A3B")
batch = tokenizer("A telescope collects light from distant objects.", return_tensors="pt").to("cuda")
optimizer.zero_grad(set_to_none=True)
loss = model(**batch, labels=batch["input_ids"].clone()).loss
assert torch.isfinite(loss).item(), "non-finite training loss"
loss.backward()
grads = [parameter.grad for parameter in trainable if parameter.grad is not None]
assert grads and all(torch.isfinite(grad).all().item() for grad in grads), "missing or non-finite adapter gradients"
optimizer.step()
print(f"one expert-adapter step completed; loss={loss.item():.4f}")
# This smoke example does not save a trained adapter. Use the trainer below
# for dataset loading, evaluation, schedules and adapter checkpoints.
```

Keep the assert in your own loop. If the kernel package is missing, `enable_fast_train` returns `0` and does not raise. Training then silently stays on the per-expert loop.

For 8-bit AdamW, use `build_optimizer(trainable, "adamw_8bit", lr=1e-4)` in place of `torch.optim.AdamW`: bitsandbytes' updates, with one wait for the card a step instead of one after every tensor.

The shipped trainer adds dataset training (tatsu-lab/alpaca, response-only loss) and adapter checkpoints. You configure it with environment variables. It has no CLI flags, and `--help` prints the variables.

```bash
STEPS=150 R=8 TRAIN_EXPERTS=1 OFFLOAD_EXPERTS=1 OUT=./out python -m experts4bit_qlora.train
```

- The trainer uses the per-expert reference loop unless you set `FAST_TRAIN=1`. With it, the trainer refuses to run if the fused path patched nothing.
- Without `MODEL`, the trainer and `infer` load `allenai/OLMoE-1B-7B-0924`, not the model above. Set `MODEL=` on both.
- To train attention only, use `QLoRASetup(train_experts=False)` or pass `expert_adapters=False` to `load_moe_4bit_streaming`. Keep the default when you load a trained expert adapter.

## Expected result

- `verify_moe_4bit(model, strict=True)` returns without raising.
- `enable_fast_train` returns the number of `ExpertsLoRA` modules it patched: one per MoE layer. A return value of `0` means you are on the reference loop.
- The trainer writes the adapter to `adapter_best.pt` under `OUT`.
- `python -m experts4bit_qlora.infer` serves it over the same NF4 base. Set `ADAPTER=./out/adapter_best.pt`.

## Supported scope

The fused path is supported on five families: `olmoe`, `qwen3_moe`, `gemma4_text`, `mixtral` and `granitemoe`. Each passed the loss-parity criteria on real weights, over 60 steps on one text. `gpt_oss` is refused. The table lists the six families tested, by training path.

| model_type | quantize | reference_train | fast_train (the headline path) | batched_train | nvme_train | native_mxfp4_train |
|---|---|---|---|---|---|---|
| `olmoe` | supported (tp1) | supported (tp1; `e4b.train.olmoe-converges`) | **supported** — tp1 OK · PASS on the registered text with real weights (`e4b.train.parity.tp1.olmoe.fused.2026-09-05`) | **void** — tp1 OK · VOID: the `_PAD_WASTE_LIMIT` fallback engaged without a counter (`…olmoe.batched…`) | not_tested (outside tp1; the arena ladder, `e4b.offload.arena-vs-host-ram`, is a separate receipt) | n/a |
| `qwen3_moe` | supported (tp1, resident on a 32 GB card; flagship) | supported (tp1; flagship) | **supported** — tp1 OK · PASS resident on one 5090 (`…qwen3.fused…`), beside the flagship's five datasets (`e4b.train.flagship-matrix`) | **void** — tp1 OK · VOID: the kernel reached on a fraction of the layers every step (`…qwen3.batched…`); the dgrad-gate trajectory stands on its own fixture | not_tested (outside tp1; the arena ladder, `e4b.offload.arena-vs-host-ram`, is a separate receipt) | n/a |
| `gemma4_text` | supported (tp1: the `-it` checkpoint loaded on this host, no #344; flagship: base) | supported (tp1; flagship) | **supported** — tp1 OK · PASS with the step-wise median inside the band by a small margin (`…gemma4.fused…`), beside the model-2 flagship (`e4b.train.flagship-matrix`) | **void** — tp1 OK · VOID: on some steps no layer reached the kernel (`…gemma4.batched…`) | not_tested (outside tp1; the arena ladder, `e4b.offload.arena-vs-host-ram`, is a separate receipt) | n/a |
| `granitemoe` | supported (tp1: the first direct real-weight load) | supported (tp1 OK) | **supported** — tp1 OK · PASS on the corrected-counter re-run (`…granite.fused…`; attempt 1 a kept HARNESS_ERROR of the harness's counter, `…granite.fused.attempt1…`, amendment 3) — **entered `model_families` on it** | supported — tp1 OK · PASS (`…granite.batched…`) | not_tested | n/a |
| `gpt_oss` | supported (bare `GptOssExperts4bit`; tp1) | refused — no `ExpertsLoRA`; attention-only QLoRA trains (`…gptoss.attn_only…`, OK · no pair) | refused — `enable_fast_train` returns 0 (`…gptoss.fused…`, REFUSED) | refused — `enable_batched_train` returns 0 (`…gptoss.batched…`, REFUSED) | refused — `enable_mxfp4_nvme_residency` refuses bias-carrying modules (#402; it had defaulted to the V4 epilogue, #397), `enable_nvme_train_residency` refuses bare modules, and the `arena_train=True` wrap is refused on structure | **experimental** — grouped-nf4-gemm's `ExpertsMxfp4LoRA`; tp1 canary and provenance passed on its own text (`…gptoss.mxfp4…`, EXPERIMENTAL); never licensed |
| `mixtral` | supported (tp1: the first real-weight pass through the `w1/w3/w2` fusion, `offload=True`) | supported (tp1, offload) | **supported** — tp1 OK · PASS under offload at half the reference loop's peak VRAM (`…mixtral.fused…`); **entered `model_families` on this row** | supported — tp1 OK · PASS, the kernel reached everywhere (the 8-expert shape; `…mixtral.batched…`) | not_tested | n/a |

- `supported` means the path passed its test. `refused` means the code declines to run, for the reason given. `void` means it ran, but the result could not be read.
- The same data is `training_support` in [`../capabilities.json`](../capabilities.json). Results per family are in [`../ARCHITECTURE_SUPPORT.md`](../ARCHITECTURE_SUPPORT.md).
- 4-bit attention (`TRAIN_ATTN_4BIT`) is supported on `granitemoe`, `olmoe`, `qwen3_moe` and `mixtral`, and since 2026-09-24 on `gemma4_text`, under that family's own measured band. It is refused on `gpt_oss`, whose attention projections carry a bias.
- DeepSeek-V4 is accepted by the code, but has no training result ([`../DEEPSEEK-V4.md`](../DEEPSEEK-V4.md)).
- nf4 is the benchmarked QLoRA storage. fp4, int8, fp8, bf16 and fp16 are tested for a LoRA step only ([`../STORAGE-MODES.md`](../STORAGE-MODES.md)).
- With `OFFLOAD_EXPERTS=1` or `offload=True`, a 30B-class MoE trains on a 12 GB or 24 GB card ([`run-moe-larger-than-vram.md`](run-moe-larger-than-vram.md)).
- Resident training stores the expert absmax double-quantized by default, the way bitsandbytes' `quantize_4bit(compress_statistics=True)` does. That is 3.94x smaller, and lossy against fp32. Set `E4B_ABSMAX_DQ=0`, or pass `enable_fast_train(..., absmax_dq=False)`, to turn it off. Expert offload and `TRAIN_ARENA` keep the fp32 absmax. `enable_batched_train` and the residency and NVMe engines refuse a compressed model with `AbsmaxCompressedError`.
- Environment: Linux, NVIDIA CUDA, torch>=2.2, bitsandbytes>=0.43, transformers>=5.0; CI tests Python 3.11. `[fast]` installs grouped-nf4-gemm at the `fast` extra's floor in `pyproject.toml` (grouped-nf4-gemm >= 0.43.0 at this commit; validated by CI), which needs Triton (Linux-only) on an sm_80-or-newer GPU.

## Limitations

- **A killed run loses everything after its last best adapter**, unless you started it with `SAVE_EVERY=N`. That writes `OUT/resume.pt` every N steps. The same command with `RESUME_FROM=./out/resume.pt` continues from it. Every setting, the data and the base model must be the same, or it refuses. The file is about three times the adapter's size or more. It is not an adapter, and nothing serves it.
- **A trained router is saved in a second file.** `TRAIN_ROUTER=1` writes the router weights to `adapter_<tag>.extra.pt`, beside `adapter_<tag>.pt`. `python -m experts4bit_qlora.infer` loads both and refuses a missing or foreign router file. The server refuses such an adapter. Through 0.60.0 the trained router was not saved at all, so such an adapter runs with the original router.
- **The fused path sums the experts in a different order.** That is why it is opt-in. Its accuracy on whole models is measured, not assumed.
- **`enable_batched_train` depends on the model's width.** At Qwen3-30B width it gives no speed-up and the highest peak memory. At Granite-3B width it was the faster of the two paths measured. It cannot share a module with `enable_fast_train`.
- **With `enable_batched_train`, check that the kernel really runs.** It falls back to the reference forward, per call, whenever the padded gather exceeds `_PAD_WASTE_LIMIT`. Its return value stays positive while some layers still run the per-expert loop. Since 0.35.1 you can read `batched_fallback_stats(model)` after a step. Require at least two kernel calls per patched layer per step.
- **A base with its own gating rule is refused.** `enable_fast`, `enable_fast_train` and `enable_batched_train` raise `EpilogueContractError` when the base applies biases, clamps or another gating rule. This protects gpt-oss. DeepSeek-V4 is accepted.
- **gpt-oss experts do not train on the fast paths.** The loader builds them without `ExpertsLoRA`, so `enable_fast_train` and `enable_batched_train` both return `0`. Attention-only QLoRA over the frozen experts works. Two routes train the experts, and neither counts as supported: the unfused reference loop behind `E4B_GPTOSS_EXPERT_LORA=1`, not measured on hardware, and the experimental `ExpertsMxfp4LoRA` ([`mxfp4-moe-training-and-residency.md`](mxfp4-moe-training-and-residency.md)).
- **Offload training needs gradient checkpointing.** Without it, training fails with an error. The trainer always turns it on.
- **Attention adapters go by structure, not by family name.** `q_proj`, `k_proj` and `o_proj` must be supported linear layers, and `v_proj` may be absent. A layer without `k_proj` is refused. So is a projection that carries a bias, as in gpt-oss.
- **The Unsloth head-to-head is one workload per machine, and its 200-step curve favours Unsloth.** See Measured result.

## Related

- [`bitsandbytes-moe-load-in-4bit-still-ooms.md`](bitsandbytes-moe-load-in-4bit-still-ooms.md) · [`run-moe-larger-than-vram.md`](run-moe-larger-than-vram.md) · [`offload-moe-experts-to-cpu-or-nvme.md`](offload-moe-experts-to-cpu-or-nvme.md) · [`mxfp4-moe-training-and-residency.md`](mxfp4-moe-training-and-residency.md)
- [`../CHOOSING.md`](../CHOOSING.md) · [`../METHODOLOGY.md`](../METHODOLOGY.md) · [`../STATUS.md`](../STATUS.md) · [`../../README.md`](../../README.md)

## Measured result

**Against Unsloth, read the version first.** With newer versions, Unsloth is faster. On 2026-12-24, on one RTX 5090 and torch 2.14.1, training Qwen3-30B-A3B at sequence length 2048, e4b (`6923073f`) took 2.84× the GPU time per step of Unsloth 2026.12.16 (`551bc0af`) and 1.22× its wall-clock time (medians of two draws, each library in its own training loop; `e4b.train.h2h.unsloth.qwen3.5090.2026-12-24.field-own-loops`, [results](../../bench/h2h-2026-10-02/tc1/RESULTS-tc1-pos85.md)).

The earlier ratios were read between 2026-09-05 and 2026-10-08, on Unsloth 2026.9.2 or 2026.9.14. On the RTX 5090 we selected grouped_mm, also Unsloth 2026.9.14's first choice when its probe succeeds. PyTorch 2.12.1 ran a separate multiplication for each expert on that card, so these times describe that version and route only. None describes a newer Unsloth release. Every training comparison with another framework on this page ran in a training loop of ours, not under that framework's own trainer, except the reading of 2026-12-24 above. The earlier readings are in [`../STATUS.md`](../STATUS.md), each with its date, versions, hardware and conditions.

**Against this package's own reference loop.** On Qwen3-30B-A3B and Gemma-4-26B-A4B, with five datasets each and 200 steps per run, the fused training path ran 1.52–1.81× faster per step, at 0.75–0.81× the peak VRAM and 0.80–0.92× the energy per step (`e4b.train.flagship-matrix`). Training loss matched the reference loop: the final training loss and the median step-wise training loss each differed by at most 0.05. These are training-loss measures, not held-out evaluation. Both sides used the same offload and checkpointing.

Do not combine that ratio with a speed-up measured against the per-expert Python loop on a smaller model. That is a different comparison, on different models.

The results for each model family are in the table under Supported scope and in [`../STATUS.md`](../STATUS.md).

## Evidence

Register: [`../claims.json`](../claims.json); all of these are **measured** with receipts in this repository.

- `e4b.train.olmoe-converges` — QLoRA on frozen NF4 experts improves a held-out eval on OLMoE-1B-7B.
- `e4b.train.ablation` — adapter placement: experts+attention is the best eval, attention-only the efficiency pick; training the router hurts.
- `e4b.train.fast-train-dgrad` — `enable_fast_train(dgrad=True)` is the fastest lane at real width; the batched path wins only the microbench.
- `e4b.train.flagship-matrix` — two 30B-class MoEs by five datasets: fused path faster per step at lower VRAM and energy, with parity on the registered training-loss criteria. Frozen-byte evidence comes separately from the fused-train gate; the Qwen3 matrix's original B1 is withdrawn.
- `e4b.offload.fits-30b-class` — with expert offload, Qwen3-30B-A3B and Gemma-4-26B-A4B QLoRA-train on 12 GB.
- `e4b.train.parity.tp1.olmoe.fused.2026-09-05`, `e4b.train.parity.tp1.qwen3.fused.2026-09-05`, `e4b.train.parity.tp1.gemma4.fused.2026-09-05`, `e4b.train.parity.tp1.mixtral.fused.2026-09-05`, `e4b.train.parity.tp1.granite.fused.2026-09-05`, `e4b.train.parity.tp1.granite.batched.2026-09-05`, `e4b.train.parity.tp1.mixtral.batched.2026-09-05` — tp1 (real weights, the shipped code, one RTX 5090): the fused path passes on every family that has one and the batched path on Granite and Mixtral, in the registered units; `e4b.train.parity.tp1.<family>.matrix.2026-09-05` per family (load + verify + every arm's row, including the VOID and the refusals); every row of the lane is measured.
- `e4b.train.h2h.unsloth.qwen3.5090.2026-09-05` — the head-to-head against Unsloth's 4-bit MoE QLoRA path, end-to-end, on one identical training problem (one rented RTX 5090): the s/step ratio, peak VRAM, energy and time-to-target at 60 steps; `e4b.train.h2h.unsloth.qwen3.5090.2026-09-05.quality-n60` — held-out loss comparable at 60 steps; `e4b.train.h2h.unsloth.qwen3.5090.2026-09-05.curve-n200` — Unsloth's held-out loss lower at 200 steps, quoted beside the position; `e4b.train.h2h.unsloth.qwen3.5090.2026-09-05.e4b-internal-parity` — the fused-vs-reference PASS on that box (informational); one row per arm under `e4b.train.h2h.unsloth.qwen3.5090.2026-09-05.arm.*`.
- `e4b.train.h2h.unsloth.<family>.5090.2026-09-06` — tp2/P40, the head-to-head per family (all six, one rented RTX 5090, P38's fixture): positions, each a ratio of median s/step, on Qwen3 (`e4b.train.h2h.unsloth.qwen3.5090.2026-09-06`, 1.457 — the cross-lane anchor, +3.1% from P38's 1.413) and Mixtral (`e4b.train.h2h.unsloth.mixtral.5090.2026-09-06`, 0.361 — led by the footprint trade: Unsloth resident vs e4b expert-offload), each with a `.quality-n60` COMPARABLE row; `e4b.train.h2h.unsloth.mixtral.5090.2026-09-06.footprint` — the 3.223 GB offload peak against the 29.163 GB resident peak at comparable quality, the trainable-on-smaller-cards result; `.coverage` rows on Granite and OLMoE (the comparator could not train the experts there — attention-only LoRA / a crash at MoE-LoRA engage — with its own log lines quoted); `.e4b-internal-parity` PASS rows on Granite, OLMoE, Qwen3 and Mixtral; and one row per attempt under `e4b.train.h2h.unsloth.<family>.5090.2026-09-06.arm.*`, including Granite's Unsloth VOID, OLMoE's Unsloth HARNESS_ERROR, gpt-oss's three REFUSED rows and Gemma-4's two `void_attn4` rows (#412).
- `e4b.train.h2h.unsloth.qwen3.5090.2026-10-03` — TC1 amendment 19, the matched position after amendments 10-15: Unsloth/e4b 1.997 [1.980, 2.014] with Unsloth 2026.9.14 (medians of two draws), matched set inside the draw noise; `e4b.train.h2h.axolotl.qwen3.5090.2026-10-03` axolotl/e4b 2.775 (1.979 on another host). `e4b.train.h2h.unsloth.qwen3.h100.2026-10-04` — TC1c amendment 1, the same matched set on an H100 NVL after amendments 10-15: Unsloth/e4b 0.817 [0.799, 0.836] with Unsloth 2026.9.14 (medians of two draws), Unsloth still faster per step there (1.22x, was 1.61x), matched set EQUIVALENT. `e4b.train.h2h.unsloth.qwen3.h100.2026-10-04.moe-keep` — TC1c amendment 2, a labelled row: with e4b keeping all 48 layers' MoE activations (opt-in) Unsloth/e4b 1.100 [1.088, 1.111] with Unsloth 2026.9.14 (medians of two draws), e4b faster per step on the H100 at 9.8 GB more peak VRAM. `e4b.train.h2h.unsloth.qwen3.h100.2026-10-04.route` / `.moe-keep-route` — TC1c amendment 4, labelled: grouped-nf4-gemm's opt-in grouped_mm route as shipped made e4b slower (0.664 / 0.934, ratios of median s/step) because its dequant kernel ran ~4x slower than bitsandbytes'. `.route-v2` / `.moe-keep-route-v2` — TC1c amendment 6, labelled: with #452's dequant (bit-equal, ~8.5x faster) the route makes e4b faster than Unsloth 2026.9.14 on the H100, 1.030 / 1.325, matched set EQUIVALENT; it qualifies as grouped-nf4-gemm's sm_90 default (grouped-nf4-gemm#454). `e4b.train.host-reuse.qwen3.5090.2026-10-04` — TC1 amendment 20, grouped-nf4-gemm's per-pass host reuse (values identical) at 0.933 (shipped) / 0.951 (matched) of before, in median s/step; on by default. `e4b.train.moe-keep.qwen3.5090.2026-10-04` — TC1 amendment 21, keeping the last n layers' MoE activations instead of recomputing them (E4B_MOE_KEEP_LAYERS + the compact delta, gradients identical): 0.835 of the median s/step with 32 of 48 kept (+4.5 GB), 0.926 with 16 (+2.3 GB); opt-in, recommended where the headroom exists. `e4b.train.h2h.unsloth.qwen3.5090.2026-10-02` — TC1, the field-recipe position against Unsloth on Qwen3-30B-A3B at matched work with Unsloth's grouped path engaged (1.437 [1.434, 1.440], medians of two draws, e4b faster per step; peak VRAM and energy in Unsloth's favour), with its `.quality-n20` EQUIVALENT, `.e4b-internal-parity` PASS, `.secondary-mb1`, `.curve-n200` (EQUIVALENT at every eval to 200 steps), `.plateau-shipped-n200`, `.loop-fallback-t28`, `.native-best`, `.shipped-vs-matched`, `.e4b-t212`, `.hf-oom`, `.host-variance`, `.anchor-p38-fixture` and `.scaling-points` rows; `e4b.train.h2h.unsloth.qwen3.5090.2026-09-19` (4.490) is superseded by it: that row measured Unsloth's torch-2.8 per-expert loop. `e4b.train.h2h.axolotl.qwen3.5090.2026-10-02` — axolotl 0.20.0 at matched work on the same card class: axolotl/e4b 1.416 [1.398, 1.435] (medians of two draws; e4b faster per step; axolotl lower peak, ×2.31 energy), re-run after the harness defect behind the retired `.axolotl-unsupported` row was fixed; `.scattermoe-native` — axolotl's scattermoe native-best at 0.929 × e4b's matched step, one draw, a labelled row; against e4b as shipped on one box its draws were 10.8 % apart, so no ratio is quoted (TC1 amendment 8 re-asks it over 200 steps). `.native-vs-native` — each framework as its users run it, on one box: Unsloth native-best / e4b as shipped 1.794 [1.790, 1.797], e4b faster per step; a labelled row, and no "fastest" statement (P13 UNTESTED on its axolotl half). `e4b.train.h2h.axolotl.qwen3.5090.2026-10-02.native-steady-state` — over steps 101..200 of a 200-step run axolotl's scattermoe native-best steps at 0.911 [0.902, 0.921] × e4b as shipped (medians of two draws), and 0.901 [0.892, 0.910] on a second host, axolotl faster at steady state on both; e4b still finishes a 200-step run first (axolotl's warm-up), and axolotl reaches the matched held-out curve where e4b as shipped sits 0.024-0.027 above it. `e4b.train.host-syncs.qwen3.5090.2026-10-03` — e4b against itself: 13 host syncs per fused MoE layer pass cut to 1 (#946 + grouped-nf4-gemm's pinned ring) step the field recipe at 0.866 (shipped) / 0.847 (matched) of the legacy path's median s/step on one 5090, loss unchanged; the cross-framework rows predate it. `e4b.train.lora-delta-lean.qwen3.5090.2026-10-03` — and after it, grouped-nf4-gemm's exact trim of the padded LoRA delta (#440) steps it at 0.939 (shipped) / 0.911 (matched) of the previous body's median s/step, loss unchanged. `e4b.train.prefill-tile-rule.qwen3.5090.2026-10-03` — then the grouped GEMM's M-tile sized from the actual group sizes (grouped-nf4-gemm#441) steps it at 0.924 (shipped) / 0.968 (matched) of the largest-group rule, outputs identical. `e4b.train.fused-rmsnorm.qwen3.5090.2026-10-03` — then the frozen RMSNorms fused into one launch each way (#961, near-exact) step it at 0.924 (shipped) / 0.959 (matched) of the composite, held-out within 0.0021. `e4b.train.h2h.axolotl.qwen3.5090.2026-10-03.native-steady-state` — with all of that, axolotl's scattermoe / e4b as shipped over steps 101..200 is 1.238 [1.231, 1.246] (medians of two draws) on one 5090 host and 1.146 [1.129, 1.164] on a second: e4b now faster at steady state (the 2026-10-02 row stands for the code before #945). `e4b.train.h2h.unsloth.qwen3.h100.2026-10-02` — TC1c, the same matched set on an H100 NVL, e4b before #945: Unsloth/e4b 0.621 [0.615, 0.628] (medians of two draws; Unsloth 2026.9.14 faster, lower VRAM and energy, EQUIVALENT loss), with its `.quality-n20`, `.e4b-internal-parity` and `.dispatch-profile` rows — the 5090 position is card-specific. `e4b.train.h2h.unsloth.coverage.5090.2026-09-19` — what tp4 could not quote on the 2026-09-19 cut (Granite / Qwen3.6 attention-only, OLMoE's arm died) stands until lane TC2 re-asks it. `e4b.train.h2h.unsloth.qwen3.h100.release-0.45.0` — TC1c amendment 8, the H100 position at default settings on 0.45.0 / grouped-nf4-gemm 0.37.0: Unsloth/e4b 1.061 [1.047, 1.075] with Unsloth 2026.9.14, e4b faster per step, matched set EQUIVALENT; it supersedes 0.817 as the default-settings row.
- `e4b.train.frontier.qwen3.4090-24gb.2026-10-02` — TC3, the memory frontier at TC1's matched set: on a 24 GB RTX 4090 e4b trains Qwen3-30B-A3B under expert offload at 11.88 GB peak and 10.52 s/step with the trajectory EQUIVALENT-TO-RESIDENT (`.offload-keeps-trajectory`), resident e4b OOMs (`.e4b-resident-oom`), Unsloth trains the set resident at 24.22 GB (`.unsloth-resident` — the lane's prediction refuted), HF and axolotl neither fit nor offload (`.hf-axolotl`); `e4b.train.frontier.qwen3.a2000-12gb.2026-10-02` — the same set on the owned 12 GB RTX A2000 under offload at micro-batch 1 (10.46 GB peak), a hand run labelled so. A fit table, one draw per row — not a position.
- `e4b.train.h2h.hf.granite.5090.2026-10-02` / `e4b.train.h2h.axolotl.granite.5090.2026-10-02` — TC2, Granite-3.1-3B-A800M at matched work, as ratios of median s/step: HF (bf16 experts) 0.971 [0.965, 0.978], faster per step than e4b's fused 4-bit experts at half HF's VRAM (a footprint position), and axolotl's 4-bit path 0.903 (its experts NF4, corrected 2026-10-02); `e4b.train.h2h.unsloth.granite.5090.2026-10-02.coverage` — Unsloth adapts no expert parameter on either target list. `e4b.train.h2h.unsloth.olmoe.5090.2026-10-02` — OLMoE-1B-7B, median s/step Unsloth/e4b 1.201 [1.199, 1.204] with Unsloth 2026.9.14, its grouped path engaged (e4b faster per step; Unsloth lower VRAM and energy, the same loss), beside `e4b.train.h2h.hf.olmoe.5090.2026-10-02` (1.255 [1.253, 1.258]); `e4b.train.h2h.unsloth.gptoss.5090.2026-10-02.no-common-set` — gpt-oss-20b has no common adapter set, an e4b limitation. `e4b.train.h2h.unsloth.qwen3_5.5090.2026-10-02` — Qwen3.6-35B-A3B at matched work on 32 GB: Unsloth (the family's own expert names) trains the 926 M-parameter set resident at 30.47 GB, e4b's fused path OOMs at both micro-batches and in its reference loop; a resident-only e4b loss, no ratio; `.e4b-offload` — under expert offload e4b trains the set at 19.35 GB (the frameworks quantise different module sets on this family, so no same-base pair exists); `.shipped-labelled` — e4b as shipped fits at 32.48 GB and 5.09 s/step, a labelled row. `e4b.train.footprint.unsloth.mixtral.5090.2026-10-02` — Mixtral-8x7B re-measured with the counters fixed: Unsloth 2026.9.14 resident 3.74 s/step at 29.1 GB, e4b under offload 19.8–21.2 s/step at 7.16 GB (a footprint row: e4b ×4.07 lower peak, Unsloth about 5.3× faster per step; no position, e4b's offload draws unstable); the two retired Mixtral rows were the old counters. `e4b.train.h2h.unsloth.mixtral.5090.2026-10-04` — TC2 amendment 6, both resident: e4b now fits Mixtral on 32 GB (31.07 GB), and Unsloth/e4b is 0.697 [0.679, 0.714] on the fused kernels, Unsloth 2026.9.14 faster at 1.94 GB less peak; superseded by `.dense-default`; `e4b.train.h2h.unsloth.qwen3_5.5090.2026-10-04` — Qwen3.6 re-asked resident: e4b still OOMs at both micro-batches (now at step 2). `e4b.train.h2h.hf.granite.5090.2026-10-04` / `e4b.train.h2h.axolotl.granite.5090.2026-10-04` / `e4b.train.h2h.unsloth.olmoe.5090.2026-10-04` — TC2 amendment 7 on the current code: e4b faster than each (ratios of median s/step 1.299 / 1.150 / 1.821), superseding 2026-10-02's 0.971 / 0.903 / 1.201; `.mixtral…absmax-dq` (labelled) — E4B_ABSMAX_DQ brings e4b's Mixtral peak to 29.03 GB, level with Unsloth's; `.qwen3_5…fit-mb1-dq-frozen4` (labelled) — Qwen3.6 trains resident at micro-batch 1 on the comparator's bytes. `e4b.train.h2h.unsloth.mixtral.5090.2026-10-04.dense-default` — TC2 amendment 8, e4b at default settings (grouped-nf4-gemm's dense route): Unsloth/e4b 0.836 [0.828, 0.844] (medians of two draws), Unsloth 2026.9.14 faster, the family's position; `e4b.train.h2h.unsloth.qwen3_5.5090.2026-10-04.mb1-dq-frozen4` (labelled) — Qwen3.6's first quoted position, Unsloth/e4b 2.049 [2.028, 2.070] (medians of two draws) at micro-batch 1 on the comparator's bytes, e4b faster.
