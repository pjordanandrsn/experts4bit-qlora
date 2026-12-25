## Amendment 85: the main branches of e4b and Unsloth of 24 December 2026 at TC1's field recipe

**Rule: READ**

> On 2026-12-24, on one RTX 5090 (AMD EPYC 7702P 64-Core Processor) and torch 2.14.1+cu130, at TC1's field recipe, the main branches of e4b (`6923073f`) and Unsloth (`551bc0af`) of 24 December 2026, with adapters in bf16 on the experts and fp32 on attention (e4b) and in bf16 (Unsloth): e4b took 2.84x Unsloth's GPU time a step and 1.22x its wall time. GPU time a step: e4b 1253 ms, Unsloth 441 ms (steps 28 to 30, kernels only). Wall time a step: e4b 2.457 s, Unsloth 2.008 s (median of steps 11 to 60).

| measure (torch 2.14.1+cu130) | e4b draws | Unsloth draws | spread e4b / Unsloth | reads |
|---|---|---|---|---|
| GPU ms a step, steps 28 to 30 | 1253.1 / 1252.9 | 441.0 / 441.6 | 0.02% / 0.14% | AHEAD Unsloth |
| wall s a step, median of 11 to 60 | 2.4656 / 2.4488 | 2.0116 / 2.0036 | 0.68% / 0.40% | AHEAD Unsloth |

- Both sides are the main branch as it stood at 19:07 UTC on 24 December 2026, by commit and unreleased: experts4bit-qlora `6923073f`, grouped-nf4-gemm `51a3abe4`, unsloth `551bc0af`, unsloth_zoo `b049e54b`.
- Unsloth trained in its own trainer at its defaults. e4b trained in a plain loop around `enable_fast_train`, the fast path its README gives. Its command-line trainer, which sorts rows by length and pads less, was not used, because both sides had to see the same rows in the same order.
- Both weight the loss by the step's tokens and clip gradients at 1.0. Our older rows did neither, and ran both sides in one shared loop.
- Each side trained its adapters at its own default precision, read before the first step and after the last: e4b in bf16 on the experts and fp32 on attention, Unsloth in bf16. Unsloth rounded their steps stochastically (seed 3407), which e4b does not do. That is the type the adapters are stored in. The type they are multiplied in and the type of their gradients were not read. The rows, the number of updates, the rank and the starting values, compared as bf16, were matched. Our older matched rows set both sides to fp32.
- Both sides trained on the same rows in the same order: 95,002 tokens in 60 steps. e4b's batches hold 129,460 positions, with padding, and Unsloth's 95,482, laid end to end. A ratio per trained token is therefore the ratio per step.
- Wall time comes from draws that ran no profiler, GPU time from separate profiled draws. The profiled steps hold 100.0% (e4b) and 99.8% (Unsloth) of the mean positions of steps 11 to 60.
- Each figure has two draws a side, on one box. They show that a side repeats itself there, within 5%, and not how boxes differ. A gap under 5% is never called one.
- The kernel counts prove Unsloth's fast path on the profiled steps, not on every step.
- Both sides ran on torch 2.14.1+cu130. Our older rows ran on 2.12.1. They also differ in the training loop, the loss weighting, the adapters' precision and Unsloth's release, so this result and theirs are not a before and an after.
- Unsloth can run its layers as recorded CUDA graphs. It did not here. By its own rule, as we read it, a run with these rows needs about 110 steps or more before they can pay, and this one has 60. They may switch on in a full pass over a few thousand rows, which this run doesn't test.
- Unsloth's trainer spends free memory on speed. After step 10, in its first timed draw, it kept the activations of 41.3 of 48 layers a micro-batch on average, and its cache of decoded weights served 0% of the reads it counted.
- This is no test of Unsloth's automatic offloading: the model fits on this card, and nothing asked for it.
- When a run is set in epochs, Unsloth's trainer packs rows by default if its own check of the model allows that. A fixed number of steps turns it off. We did not measure it.
- Step 27 holds an Unsloth micro-batch over 1,024 positions, which takes another kernel path. The wall time includes it and the GPU time does not.

Every arm the box ran. The timed draws give the wall time, the profiled draws the GPU time. The first profiled draw of each side was also the gate.

| arm | use | valid | GPU ms a profiled step | wall s a step | kept layers a micro-batch, from step 11 | expert forwards, steps 28 to 30 | cache served, from step 11 | cache served, steps 28 to 30 | graphs | rows padded | adapters, experts / attention | clock MHz in steps 2 to 60 | peak GB | last held-out |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e4b/fused_attn4_m_fd | timed | yes | - | 2.4656 | - | - | - | - | - | yes | bf16 / fp32 | 2902 (PASS) | 23.002 | 0.75596 |
| e4b/fused_attn4_m_fd_d2 | timed | yes | - | 2.4488 | - | - | - | - | - | yes | bf16 / fp32 | 2902 (PASS) | 23.002 | 0.75794 |
| unsloth/ckpt_unsloth_m_fv | timed | yes | - | 2.0116 | 0 to 48, median 48 | 576 | 0% | 0% | off | no | bf16 / bf16 | 2880 (PASS) | 25.474 | 0.75645 |
| unsloth/ckpt_unsloth_m_fv_d2 | timed | yes | - | 2.0036 | 0 to 48, median 48 | 576 | 0% | 0% | off | no | bf16 / bf16 | 2880 (PASS) | 25.474 | 0.75556 |
| e4b/fused_attn4_m_fd_prof | profiled | yes | 1253.1 | 2.8994 | - | - | - | - | - | yes | bf16 / fp32 | 2902 (PASS) | 23.002 | 0.75843 |
| e4b/fused_attn4_m_fd_prof_d2 | profiled | yes | 1252.9 | 2.8589 | - | - | - | - | - | yes | bf16 / fp32 | 2902 (PASS) | 23.002 | 0.75847 |
| unsloth/ckpt_unsloth_m_fv_prof | profiled | yes | 441.0 | 2.2180 | 0 to 48, median 48 | 576 | 0% | 0% | off | no | bf16 / bf16 | 2895 (PASS) | 25.474 | 0.75707 |
| unsloth/ckpt_unsloth_m_fv_prof_d2 | profiled | yes | 441.6 | 2.2402 | 0 to 48, median 48 | 576 | 0% | 0% | off | no | bf16 / bf16 | 2887 (PASS) | 25.474 | 0.75740 |
| e4b/fused_attn4_m_fd_s27 | reported only | yes | 1466.5 | 2.8535 | - | - | - | - | - | yes | bf16 / fp32 | 2902 (PASS) | 23.002 | 0.75808 |
| unsloth/ckpt_unsloth_m_fv_s27 | reported only | yes | 701.3 | 2.1614 | 0 to 48, median 48 | 576 | 0% | 0% | off | no | bf16 / bf16 | 2887 (PASS) | 25.474 | 0.75625 |
| unsloth/ckpt_unsloth_m_fv_keep0 | reported only | yes | - | 3.3498 | 0 | 1,152 | 0% | 0% | off | no | bf16 / bf16 | 2880 (PASS) | 21.656 | 0.75656 |
| unsloth/ckpt_unsloth_m_fv_oldloop | reported only | yes | - | 2.4947 | - | - | - | - | - | yes | read before training only | 2887 (PASS) | 25.749 | 0.75672 |

Kernel launches over the profiled steps on Unsloth's arms. With graphs off the counts are a bar on steps 28 to 30. With graphs on they are reported. Step 27 has no bar.

| arm | profiled steps | expert forwards by its marks | launches | registered |
|---|---|---|---|---|
| ckpt_unsloth_m_fv_prof | 28 to 30 | 192/192/192 | _nf4_grouped_kernel 2304, _grouped_gemm_kernel 4608, _grouped_wgrad_kernel 2304, aten::_grouped_mm not in the kept rows | _nf4_grouped_kernel 2304, _grouped_gemm_kernel 4608, _grouped_wgrad_kernel 2304, aten::_grouped_mm 0 |
| ckpt_unsloth_m_fv_prof_d2 | 28 to 30 | 192/192/192 | _nf4_grouped_kernel 2304, _grouped_gemm_kernel 4608, _grouped_wgrad_kernel 2304, aten::_grouped_mm not in the kept rows | _nf4_grouped_kernel 2304, _grouped_gemm_kernel 4608, _grouped_wgrad_kernel 2304, aten::_grouped_mm 0 |
| ckpt_unsloth_m_fv_s27 | 27 to 27 | 240 | _nf4_grouped_kernel 576, _nf4_dequant_kernel 1972, _grouped_gemm_kernel 1876, _grouped_wgrad_kernel 768, triton_poi_fused_add_0 192, aten::_grouped_mm not in the kept rows | none |

**Peak memory is reported and not ranked.** Unsloth measures the card's free memory and spends it on speed, by keeping layers it would otherwise recompute and weights it would otherwise decode, so its peak partly shows how large the card is. The `_keep0` arm shows its peak with no layers kept (`UNSLOTH_GC_KEEP_LAYERS=0`). Recorded graphs may add to a peak.

The `_oldloop` arm is Unsloth in the shared loop of our older rows, one draw: 2.495 s a step, against 2.008 s in its own trainer. That loop never reaches the point at which Unsloth's trainer turns its adapters to bf16, so the two may differ in precision as well as in the loop, and this arm explains nothing about the timed draws.

Unsloth's own reason for its graph state at the end of each arm:
- ckpt_unsloth_m_fv: graphs off, this run is too short to pay for recording graphs
- ckpt_unsloth_m_fv_d2: graphs off, this run is too short to pay for recording graphs
- ckpt_unsloth_m_fv_prof: graphs off, this run is too short to pay for recording graphs
- ckpt_unsloth_m_fv_prof_d2: graphs off, this run is too short to pay for recording graphs
- ckpt_unsloth_m_fv_s27: graphs off, this run is too short to pay for recording graphs
- ckpt_unsloth_m_fv_keep0: graphs off, this run is too short to pay for recording graphs

Unsloth's optimizer, by its own counters (reported, never judged but for the rounding):
- ckpt_unsloth_m_fv: gradient clips put off to the optimizer step 59, folded in there 59; stochastic rounding on (576 of 576 bf16 weights, seed 3407, _unsloth_sr_multi_tensor_steps 60); hooks from other libraries: none
- ckpt_unsloth_m_fv_d2: gradient clips put off to the optimizer step 59, folded in there 59; stochastic rounding on (576 of 576 bf16 weights, seed 3407, _unsloth_sr_multi_tensor_steps 60); hooks from other libraries: none
- ckpt_unsloth_m_fv_prof: gradient clips put off to the optimizer step 59, folded in there 59; stochastic rounding on (576 of 576 bf16 weights, seed 3407, _unsloth_sr_multi_tensor_steps 60); hooks from other libraries: none
- ckpt_unsloth_m_fv_prof_d2: gradient clips put off to the optimizer step 59, folded in there 59; stochastic rounding on (576 of 576 bf16 weights, seed 3407, _unsloth_sr_multi_tensor_steps 60); hooks from other libraries: none
- ckpt_unsloth_m_fv_s27: gradient clips put off to the optimizer step 59, folded in there 59; stochastic rounding on (576 of 576 bf16 weights, seed 3407, _unsloth_sr_multi_tensor_steps 60); hooks from other libraries: none
- ckpt_unsloth_m_fv_keep0: gradient clips put off to the optimizer step 59, folded in there 59; stochastic rounding on (576 of 576 bf16 weights, seed 3407, _unsloth_sr_multi_tensor_steps 60); hooks from other libraries: none

The loop's autocast and torch's settings for fp32 products in each judged draw (reported, never judged):
- e4b/fused_attn4_m_fd: autocast no; float32_matmul_precision highest, cuda_fp32_precision none, cuda_allow_tf32 False
- e4b/fused_attn4_m_fd_d2: autocast no; float32_matmul_precision highest, cuda_fp32_precision none, cuda_allow_tf32 False
- unsloth/ckpt_unsloth_m_fv: autocast bf16; float32_matmul_precision highest, cuda_fp32_precision none, cuda_allow_tf32 False
- unsloth/ckpt_unsloth_m_fv_d2: autocast bf16; float32_matmul_precision highest, cuda_fp32_precision none, cuda_allow_tf32 False
- e4b/fused_attn4_m_fd_prof: autocast no; float32_matmul_precision highest, cuda_fp32_precision none, cuda_allow_tf32 False
- e4b/fused_attn4_m_fd_prof_d2: autocast no; float32_matmul_precision highest, cuda_fp32_precision none, cuda_allow_tf32 False
- unsloth/ckpt_unsloth_m_fv_prof: autocast bf16; float32_matmul_precision highest, cuda_fp32_precision none, cuda_allow_tf32 False
- unsloth/ckpt_unsloth_m_fv_prof_d2: autocast bf16; float32_matmul_precision highest, cuda_fp32_precision none, cuda_allow_tf32 False

Matrix kernels on steps 28 to 30, with their launches, among the 80 rows with the most GPU time (reported, never judged):
- e4b/fused_attn4_m_fd_prof: `_gemm_nf4_grouped` 2,304, `_dgrad_nf4_grouped` 1,152, `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_32x1_tn_align8>` 2,200, `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_128x2_tn_align8>` 2,688, `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x64_64x3_tn_align8>` 1,061, `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_32x1_nt_align8>` 1,152, `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_128x2_nn_align8>` 1,152, `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_32x1_nt_align8>` 1,152, `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_32x1_nn_align8>` 1,103, `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x64_64x3_nn_align8>` 536, `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x128_32x4_tn_align8>` 384, `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x256_32x4_tn_align8>` 384, `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x64_64x4_tn_align8>` 384, `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x128_32x4_nn_align8>` 193, `void cutlass::Kernel2<cutlass_80_simt_sgemm_64x64_8x5_nn_align1>` 2,592, `void cutlass::Kernel2<cutlass_80_simt_sgemm_64x64_8x5_tn_align1>` 3,648, `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x64_64x4_nn_align8>` 192, `void cutlass::Kernel2<cutlass_80_simt_sgemm_128x64_8x5_tn_align1>` 1,632, `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_32x2_tn_align8>` 104, `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_256x128_32x3_tn_align8>` 5, `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x256_32x4_nn_align8>` 145, `void cutlass::Kernel2<cutlass_80_simt_sgemm_64x64_8x5_nt_align1>` 1,968, `void cutlass::Kernel2<cutlass_80_simt_sgemm_64x128_8x5_tn_align1>` 576, `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_32x2_nn_align8>` 49, `void cutlass::Kernel2<cutlass_80_simt_sgemm_128x32_8x5_nt_align1>` 624, `void cutlass::Kernel2<cutlass_80_simt_sgemm_32x128_8x5_nt_align1>` 864, `void cutlass::Kernel2<cutlass_80_simt_sgemm_128x32_8x5_tn_align1>` 1,056, `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x256_32x3_tn_align8>` 2, `void cutlass::Kernel2<cutlass_80_simt_sgemm_128x32_8x5_nn_align1>` 672, `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x128_64x3_nn_align8>` 2
- e4b/fused_attn4_m_fd_prof_d2: `_gemm_nf4_grouped` 2,304, `_dgrad_nf4_grouped` 1,152, `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_32x1_tn_align8>` 2,194, `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_128x2_tn_align8>` 2,688, `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x64_64x3_tn_align8>` 1,061, `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_32x1_nt_align8>` 1,152, `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_128x2_nn_align8>` 1,152, `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_32x1_nt_align8>` 1,152, `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_32x1_nn_align8>` 1,100, `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x64_64x3_nn_align8>` 536, `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x128_32x4_tn_align8>` 384, `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x256_32x4_tn_align8>` 384, `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x64_64x4_tn_align8>` 384, `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x128_32x4_nn_align8>` 193, `void cutlass::Kernel2<cutlass_80_simt_sgemm_64x64_8x5_nn_align1>` 2,592, `void cutlass::Kernel2<cutlass_80_simt_sgemm_64x64_8x5_tn_align1>` 3,648, `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_32x2_tn_align8>` 110, `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x64_64x4_nn_align8>` 192, `void cutlass::Kernel2<cutlass_80_simt_sgemm_128x64_8x5_tn_align1>` 1,632, `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_256x128_32x3_tn_align8>` 5, `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x256_32x4_nn_align8>` 145, `void cutlass::Kernel2<cutlass_80_simt_sgemm_64x64_8x5_nt_align1>` 1,968, `void cutlass::Kernel2<cutlass_80_simt_sgemm_64x128_8x5_tn_align1>` 576, `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_32x2_nn_align8>` 52, `void cutlass::Kernel2<cutlass_80_simt_sgemm_128x32_8x5_nt_align1>` 624, `void cutlass::Kernel2<cutlass_80_simt_sgemm_32x128_8x5_nt_align1>` 864, `void cutlass::Kernel2<cutlass_80_simt_sgemm_128x32_8x5_tn_align1>` 1,056, `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x256_32x3_tn_align8>` 2, `void cutlass::Kernel2<cutlass_80_simt_sgemm_128x32_8x5_nn_align1>` 672, `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x128_64x3_nn_align8>` 2
- unsloth/ckpt_unsloth_m_fv_prof: `_nf4_grouped_kernel` 2,304, `_grouped_gemm_kernel` 4,608, `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x64_64x4_nn_align8>` 480, `_grouped_wgrad_kernel` 2,304, `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_128x2_nt_align8>` 3,696, `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x256_32x4_nn_align8>` 336, `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x256_32x4_tn_align8>` 336, `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x64_64x3_nn_align8>` 1,104, `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x64_64x4_tn_align8>` 336, `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x64_64x3_tn_align8>` 480, `void cutlass::Kernel2<cutlass_80_tensorop_s16816gemm_bf16_256x128_32x3_tn_align8>` 8, `void cutlass::Kernel2<cutlass_80_tensorop_s16816gemm_bf16_64x256_32x4_nn_align8>` 6, `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_32x1_nn_align8>` 2,400, `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_128x2_tn_align8>` 1,344, `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_128x2_nn_align8>` 1,488, `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x128_64x3_tn_align8>` 480, `void cutlass::Kernel2<cutlass_80_tensorop_s16816gemm_bf16_128x64_64x3_nn_align8>` 4, `void cutlass::Kernel2<cutlass_80_tensorop_s16816gemm_bf16_128x64_64x3_tn_align8>` 4, `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_32x10_nn_align8>` 336, `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_128x1_tn_align8>` 960, `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x2_nt_align8>` 432, `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x64_32x6_tn_align8>` 240, `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_32x1_tn_align8>` 768, `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_64x2_tn_align8>` 1,248, `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_128x1_nn_align8>` 720, `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_64x1_nn_align8>` 432, `void cutlass::Kernel2<cutlass_80_tensorop_s16816gemm_bf16_64x128_64x3_nn_align8>` 2, `void cutlass::Kernel2<cutlass_80_tensorop_s16816gemm_bf16_64x64_64x6_tn_align8>` 336, `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_64x6_tn_align8>` 192
- unsloth/ckpt_unsloth_m_fv_prof_d2: `_nf4_grouped_kernel` 2,304, `_grouped_gemm_kernel` 4,608, `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x64_64x4_nn_align8>` 480, `_grouped_wgrad_kernel` 2,304, `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_128x2_nt_align8>` 3,696, `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x256_32x4_nn_align8>` 336, `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x256_32x4_tn_align8>` 336, `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x64_64x3_nn_align8>` 1,104, `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x64_64x4_tn_align8>` 336, `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x64_64x3_tn_align8>` 480, `void cutlass::Kernel2<cutlass_80_tensorop_s16816gemm_bf16_256x128_32x3_tn_align8>` 8, `void cutlass::Kernel2<cutlass_80_tensorop_s16816gemm_bf16_64x256_32x4_nn_align8>` 6, `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_32x1_nn_align8>` 2,400, `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_128x2_tn_align8>` 1,344, `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_128x2_nn_align8>` 1,488, `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x128_64x3_tn_align8>` 480, `void cutlass::Kernel2<cutlass_80_tensorop_s16816gemm_bf16_128x64_64x3_nn_align8>` 4, `void cutlass::Kernel2<cutlass_80_tensorop_s16816gemm_bf16_128x64_64x3_tn_align8>` 4, `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_32x10_nn_align8>` 336, `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_128x1_tn_align8>` 960, `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x2_nt_align8>` 432, `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x64_32x6_tn_align8>` 240, `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_32x1_tn_align8>` 768, `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_64x2_tn_align8>` 1,248, `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_128x1_nn_align8>` 720, `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_64x1_nn_align8>` 432, `void cutlass::Kernel2<cutlass_80_tensorop_s16816gemm_bf16_64x128_64x3_nn_align8>` 2, `void cutlass::Kernel2<cutlass_80_tensorop_s16816gemm_bf16_64x64_64x6_tn_align8>` 336, `void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_64x6_tn_align8>` 192

**This run does not read the type in which either side multiplies its adapters.** Attention, the experts and the output layer share torch's kernels, so such a name gives a type and not whose product it was, and `_gemm_nf4_grouped`, `_dgrad_nf4_grouped` and `_grouped_gemm_kernel` name no operand type. What is known comes from both sources at the pinned commits, as we read them:
- **e4b:** in the type its adapters are stored in, so bf16 on the experts and fp32 on attention. Each product casts its input to the adapter's own type (`experts4bit_qlora/engines/train_qkv_fuse.py:185`, `experts4bit_qlora/lora.py:1081`, and grouped-nf4-gemm's `kernel/nf4_qlora.py`, `_lora_delta_*`), and its loop ran without autocast.
- **Unsloth's experts:** for this model every route to `_grouped_gemm_kernel` takes bf16 or fp16 operands only (`unsloth_zoo/temporary_patches/moe_utils.py:921-932` and `:2303-2309`, `moe_lora_fold.py:90-92`), so expert adapters that run in it are multiplied in 16 bits, however they are stored.
- **Unsloth's other adapter products,** those of attention and any expert product outside that kernel: unknown.

Unsloth's own lines on its compile cache, kept layers and graphs (reported, never judged):
- unsloth/ckpt_unsloth_m_fv: Unsloth: Mega-cache loaded bundle for key <key> (31288685 bytes)
- unsloth/ckpt_unsloth_m_fv: Unsloth: block CUDA graphs stay off (this run is too short to pay for recording graphs).
- unsloth/ckpt_unsloth_m_fv: Unsloth: Mega-cache merged 8 artifact(s) from the existing bundle
- unsloth/ckpt_unsloth_m_fv: Unsloth: Mega-cache saved bundle for key <key> (35524295 bytes)
- unsloth/ckpt_unsloth_m_fv_d2: Unsloth: Mega-cache loaded bundle for key <key> (35524295 bytes)
- unsloth/ckpt_unsloth_m_fv_d2: Unsloth: block CUDA graphs stay off (this run is too short to pay for recording graphs).
- unsloth/ckpt_unsloth_m_fv_d2: Unsloth: Mega-cache merged 10 artifact(s) from the existing bundle
- unsloth/ckpt_unsloth_m_fv_d2: Unsloth: Mega-cache saved bundle for key <key> (39759905 bytes)
- unsloth/ckpt_unsloth_m_fv_prof: Unsloth: Mega-cache no trusted bundle for key <key> (will compile locally and save on exit)
- unsloth/ckpt_unsloth_m_fv_prof: Unsloth: block CUDA graphs stay off (this run is too short to pay for recording graphs).
- unsloth/ckpt_unsloth_m_fv_prof: Unsloth: Mega-cache saved bundle for key <key> (31288685 bytes)
- unsloth/ckpt_unsloth_m_fv_prof_d2: Unsloth: Mega-cache loaded bundle for key <key> (39759905 bytes)
- unsloth/ckpt_unsloth_m_fv_prof_d2: Unsloth: block CUDA graphs stay off (this run is too short to pay for recording graphs).
- unsloth/ckpt_unsloth_m_fv_prof_d2: Unsloth: Mega-cache merged 12 artifact(s) from the existing bundle
- unsloth/ckpt_unsloth_m_fv_prof_d2: Unsloth: Mega-cache saved bundle for key <key> (43995515 bytes)
- unsloth/ckpt_unsloth_m_fv_s27: Unsloth: Mega-cache loaded bundle for key <key> (43995515 bytes)
- unsloth/ckpt_unsloth_m_fv_s27: Unsloth: block CUDA graphs stay off (this run is too short to pay for recording graphs).
- unsloth/ckpt_unsloth_m_fv_s27: Unsloth: Mega-cache merged 14 artifact(s) from the existing bundle
- unsloth/ckpt_unsloth_m_fv_s27: Unsloth: Mega-cache saved bundle for key <key> (48231125 bytes)
- unsloth/ckpt_unsloth_m_fv_keep0: Unsloth: Mega-cache loaded bundle for key <key> (48231125 bytes)
- unsloth/ckpt_unsloth_m_fv_keep0: Unsloth: block CUDA graphs stay off (this run is too short to pay for recording graphs).
- unsloth/ckpt_unsloth_m_fv_keep0: Unsloth: Mega-cache merged 31 artifact(s) from the existing bundle
- unsloth/ckpt_unsloth_m_fv_keep0: Unsloth: Mega-cache saved bundle for key <key> (50475197 bytes)
- unsloth/ckpt_unsloth_m_fv_oldloop: Unsloth: Mega-cache loaded bundle for key <key> (50475197 bytes)
- unsloth/ckpt_unsloth_m_fv_oldloop: Unsloth: block CUDA graphs stay off (batch shape changed).
- unsloth/ckpt_unsloth_m_fv_oldloop: Unsloth: Mega-cache merged 57 artifact(s) from the existing bundle
- unsloth/ckpt_unsloth_m_fv_oldloop: Unsloth: Mega-cache saved bundle for key <key> (88545679 bytes)

## Load gate (TC1-PREREG amendment 33): 0 draw(s) voided for host load and run again
Each line: the arm, the attempt, the median host load1 over that attempt's run, the gate. A VOID attempt's files are in loadvoid/; the last attempt of each arm stands whatever its load.

- `qwen3pos85/e4b/fused_attn4_m_fd_prof attempt 0 load1_median 3.25 gate 6.0 status ok over 0`
- `qwen3pos85/unsloth/ckpt_unsloth_m_fv_prof attempt 0 load1_median 3.31 gate 6.0 status ok over 0`
- `qwen3pos85/e4b/fused_attn4_m_fd attempt 0 load1_median 3.57 gate 6.0 status ok over 0`
- `qwen3pos85/unsloth/ckpt_unsloth_m_fv attempt 0 load1_median 4.04 gate 6.0 status ok over 0`
- `qwen3pos85/unsloth/ckpt_unsloth_m_fv_d2 attempt 0 load1_median 4.13 gate 6.0 status ok over 0`
- `qwen3pos85/e4b/fused_attn4_m_fd_d2 attempt 0 load1_median 3.38 gate 6.0 status ok over 0`
- `qwen3pos85/unsloth/ckpt_unsloth_m_fv_prof_d2 attempt 0 load1_median 2.95 gate 6.0 status ok over 0`
- `qwen3pos85/e4b/fused_attn4_m_fd_prof_d2 attempt 0 load1_median 3.45 gate 6.0 status ok over 0`
- `qwen3pos85/e4b/fused_attn4_m_fd_s27 attempt 0 load1_median 3.1 gate 6.0 status ok over 0`
- `qwen3pos85/unsloth/ckpt_unsloth_m_fv_s27 attempt 0 load1_median 3.92 gate 6.0 status ok over 0`
- `qwen3pos85/unsloth/ckpt_unsloth_m_fv_keep0 attempt 0 load1_median 3.92 gate 6.0 status ok over 0`
- `qwen3pos85/unsloth/ckpt_unsloth_m_fv_oldloop attempt 0 load1_median 4.29 gate 6.0 status ok over 0`

| prediction | reads | evidence |
|---|---|---|
| P239 | **HELD** | ckpt_unsloth_m_fv_prof: ENGAGED (graphs off, F 192/192/192 on steps 28 to 30); ckpt_unsloth_m_fv_prof_d2: ENGAGED (graphs off, F 192/192/192 on steps 28 to 30) |
| P240 | **HELD** | GPU time reads AHEAD for Unsloth |
| P241 | **HELD** | wall time reads AHEAD for Unsloth |
