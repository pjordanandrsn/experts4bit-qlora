# TC1 amendment 85: the main branches of e4b and Unsloth at the field recipe, READ

Qwen3-30B-A3B in 4 bits, LoRA of rank 16 on the experts and attention, two rows a micro-batch, four micro-batches a step, 60 steps of alpaca rows.

> On 2026-12-24, on one RTX 5090 (AMD EPYC 7702P 64-Core Processor) and torch 2.14.1+cu130, at TC1's field recipe, the main branches of e4b (`6923073f`) and Unsloth (`551bc0af`) of 24 December 2026, with adapters in bf16 on the experts and fp32 on attention (e4b) and in bf16 (Unsloth): e4b took 2.84x Unsloth's GPU time a step and 1.22x its wall time. GPU time a step: e4b 1253 ms, Unsloth 441 ms (steps 28 to 30, kernels only). Wall time a step: e4b 2.457 s, Unsloth 2.008 s (median of steps 11 to 60).

| measure (torch 2.14.1+cu130) | e4b draws | Unsloth draws | spread e4b / Unsloth | reads |
|---|---|---|---|---|
| GPU ms a step, steps 28 to 30 | 1253.1 / 1252.9 | 441.0 / 441.6 | 0.02% / 0.14% | AHEAD Unsloth |
| wall s a step, median of 11 to 60 | 2.4656 / 2.4488 | 2.0116 / 2.0036 | 0.68% / 0.40% | AHEAD Unsloth |

**Unsloth's step probably held work that e4b's did not.** As we read the code, its trainer adds the router's load-balancing loss by default for a
mixture of experts, with a weight of 0.001 for this model, and its gradient. e4b's loop has no such term. The box did not record the term. Unsloth's
mean training loss over steps 11 to 60 was 0.007 to 0.008 above e4b's in all six arms that ran its own trainer. That fits the term and does not prove
it, and it says nothing about speed. If present, this extra work could increase Unsloth's step time, and so favour e4b here. Its cost was not
measured. The two sides' training losses are not comparable. Sources: `trl/trainer/sft_trainer.py:1325-1332` (1.20.0),
`unsloth/models/rl_replacements.py:2041-2042` and `unsloth/models/rl.py:1934-1943`.

Both judged figures leave out starting the process, imports, loading and the first ten steps. The wall time is the median of steps 11 to 60 of the
timed draws, and the GPU time is the kernels' time in steps 28 to 30. Each figure is the median of a side's two draws, and the GPU time's two draws
are separate ones, run under a profiler.

**Peak memory is reported and not ranked:** e4b 23.0 GB allocated, Unsloth 25.5 GB. Unsloth measures the card's free memory and spends it on speed, by
keeping layers it would otherwise recompute, so its peak partly shows how large the card is. How many layers it kept is below, and it recorded no
graphs.

**With no layer kept, Unsloth took 3.350 s a step**, at a peak of 21.7 GB allocated instead of 25.5 GB. This is one arm in one draw, and it is only
reported. It shows a strong effect of that switch (`UNSLOTH_GC_KEEP_LAYERS=0`), and not where the whole gap comes from.

Pre-registration: [`TC1-PREREG.md`](../../tc1/TC1-PREREG.md), amendment 85 (launch commit `cd619a84`). Every arm, kernel count and clock is in the
rule's own report: [`receipts/tc1-5090-pos85/public/RESULTS-tc1.md`](receipts/tc1-5090-pos85/public/RESULTS-tc1.md).

## What to know before using the figures

- Both sides are the main branch as it stood at 19:07 UTC on 24 December 2026, by commit and unreleased: experts4bit-qlora `6923073f`, grouped-nf4-gemm `51a3abe4`, unsloth `551bc0af`, unsloth_zoo `b049e54b`.
- Unsloth trained in its own trainer at its defaults. e4b trained in a plain loop around `enable_fast_train`, the fast path its README gives. Its command-line trainer, which sorts rows by length and pads less, was not used, because both sides had to see the same rows in the same order.
- Both weight the loss by the step's tokens and clip gradients at 1.0. Our older rows did neither, and ran both sides in one shared loop.
- Each side trained its adapters at its own default precision, read before the first step and after the last: e4b in bf16 on the experts and fp32 on attention, Unsloth in bf16. Unsloth rounded their steps stochastically (seed 3407), which e4b does not do. That is the type the adapters are stored in. The type they are multiplied in and the type of their gradients were not read. The rows, the number of updates, the rank and the starting values, compared as bf16, were matched. Our older matched rows set both sides to fp32.
- Both sides trained on the same rows in the same order: 95,002 tokens in 60 steps. e4b's batches hold 129,460 positions, with padding, and Unsloth's 95,482, laid end to end. A ratio per trained token is therefore the ratio per step.
- e4b's prebound kernel launches were off on this box: they cover Triton 3.4, 3.6 and 3.7, and the box ran Triton 3.8.0, so Triton's own launch ran (same bytes, slightly slower; earlier boxes read the prebound launches at 0.986 and 0.996 of the step [under 3.7](RESULTS-tc1-prebind37.md)). The difference under 3.8 was not measured.
- Wall time comes from draws that ran no profiler, GPU time from separate profiled draws. The profiled steps hold 100.0% (e4b) and 99.8% (Unsloth) of the mean positions of steps 11 to 60.
- Each figure has two draws a side, on one box. They show that a side repeats itself there, within 5%, and not how boxes differ. A gap under 5% is never called one.
- The kernel counts prove Unsloth's fast path on the profiled steps, not on every step.
- Both sides ran on torch 2.14.1+cu130. Our older rows ran on 2.12.1. They also differ in the training loop, the loss weighting, the adapters' precision and Unsloth's release, so this result and theirs are not a before and an after.
- Unsloth can run its layers as recorded CUDA graphs. It did not here. By its own rule, as we read it, a run with these rows needs about 110 steps or more before they can pay, and this one has 60. They may switch on in a full pass over a few thousand rows, which this run doesn't test.
- Unsloth's trainer spends free memory on speed. After step 10, in its first timed draw, it kept the activations of 41.3 of 48 layers a micro-batch on average, and its cache of decoded weights served 0% of the reads it counted.
- This is no test of Unsloth's automatic offloading: the model fits on this card, and nothing asked for it.
- When a run is set in epochs, Unsloth's trainer packs rows by default if its own check of the model allows that. A fixed number of steps turns it off. We did not measure it.
- Step 27 holds an Unsloth micro-batch over 1,024 positions, which takes another kernel path. The wall time includes it and the GPU time does not.

## Predictions

| prediction | reads | evidence |
|---|---|---|
| P239 | **HELD** | ckpt_unsloth_m_fv_prof: ENGAGED (graphs off, F 192/192/192 on steps 28 to 30); ckpt_unsloth_m_fv_prof_d2: ENGAGED (graphs off, F 192/192/192 on steps 28 to 30) |
| P240 | **HELD** | GPU time reads AHEAD for Unsloth |
| P241 | **HELD** | wall time reads AHEAD for Unsloth |

## The package that ran, and `main` now

The box installed e4b by commit `6923073f25cc51602ef44c4044f8852e11f32cde`, package tree `c161040fff18edcb67432476d5b610216771c160`. When this page
was written, `main` at `26c900671bebe33670ec16377e952e4b7d3c6b40` had tree `35be62b5c5829eefc364020e3bc05803ac009664`. This page says nothing about a
newer e4b. What changed between them:

| commit | change | on the measured path? |
|---|---|---|
| `bdbdc4224` | Loading refuses a checkpoint with another number of experts than the model (#2350) | No. It reads shapes while loading, before the first step. |
| `625f6025c` | Merging an adapter into 4 bits warns when most of the change is lost (#2357) | No. Nothing is merged here. |
| `712597c12` | Layer-major accumulation uses a batch's `position_ids` (#2351) | No. That route is not used here. |
| `474ca9bd8` | A helper that pairs rows of like length (#2356) | No. Both sides get fixed rows. |
| `10cff7cf9` | Offloaded training copies only the routed experts (#2363) | Yes, on the CPU only. Every expert forward of the fused path now looks up a few attributes first. Without offload the kernels and their inputs are the same. What the lookups cost was not measured. |
| `8c557b654` | Hybrid training scales only the LoRA rows the router used (#2332) | No. That route is for experts kept on the CPU. |
| `26c900671` | A layer-major step chunks its loss when its micro-batches' logits together would fill a small card (#2362) | No. It acts only inside a layer-major step, which is not used here. |

## What it covers

One RTX 5090 on one host, one recipe, one model and the commits above. It says nothing about another card, host, model or recipe, or about a later
version of either library. It is not set beside our older rows as a before and an after.
