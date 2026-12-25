### A step under 1,925 ms with less than 24 GB allocated, on one RTX 5090

- Qwen3-30B-A3B with `keep_layers_under_gb=24.0` and nothing else set read 1,740 and 1,789 ms a step against the defaults' 2,233 and 2,206, with 23.79 GB allocated and the same gradients, byte for byte, on the one step that was checked (step 43). The registered requirement is met on this configuration ([#2391](https://github.com/pjordanandrsn/experts4bit-qlora/issues/2391)).
- One machine with a slow processor, two draws, torch 2.14.1 with Triton 3.7.1 installed separately, and the kernels of grouped-nf4-gemm#639. No part's own share was read.
- **No setting for a 24 GB card:** 25.3 GB were reserved and the whole card is estimated at 26.0 GB. The page is `bench/kbr/RESULTS-kbr.md`.
