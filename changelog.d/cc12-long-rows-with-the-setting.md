### CC12: longer rows with `E4B_CHUNKED_LM_LOSS=1` on 12 GB: the RTX 3060 fits, one RTX 5070 ran out of memory (bench only)

With the setting an RTX 3060 ran all 19 steps of the recipe for rows up to 1,024 tokens at the full token budget, with a peak of 9.07 GB
allocated, among them the step that ran out of memory without it. An RTX 5070 ran out of memory in its second step: PyTorch had reserved nearly
the whole card, and CUDA reported the error. By the plan that reading is VOID, and no fit is claimed for that card. No code or default
changes. See `bench/cc12/RESULTS-cc12.md`.
