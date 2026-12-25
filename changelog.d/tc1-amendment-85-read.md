### TC1 amendment 85 read: READ (the main branches of e4b and Unsloth of 24 December 2026, at the field recipe)

On 2026-12-24, on one RTX 5090 (AMD EPYC 7702P 64-Core Processor) and torch 2.14.1+cu130, at TC1's field recipe, the main branches of e4b (`6923073f`)
and Unsloth (`551bc0af`) of 24 December 2026, with adapters in bf16 on the experts and fp32 on attention (e4b) and in bf16 (Unsloth): e4b took 2.84x
Unsloth's GPU time a step and 1.22x its wall time. GPU time a step: e4b 1253 ms, Unsloth 441 ms (steps 28 to 30, kernels only). Wall time a step: e4b
2.457 s, Unsloth 2.008 s (median of steps 11 to 60).

The page is `bench/h2h-2026-10-02/tc1/RESULTS-tc1-pos85.md`. The verdict and every figure recompute from the committed receipts.
