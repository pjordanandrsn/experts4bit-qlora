### CC12: the plain command on an RTX 3060 and an RTX 5070, 12 GB each (bench only)

Qwen3-30B-A3B's first 34 training steps and its largest micro-batches stayed within 11.0 GB on both cards, with a peak of 9.87 GB, at 33.7
seconds a step on the RTX 3060 and 15.7 on the RTX 5070. Neither has room for a screen as well. For rows up to 1,024 tokens
`E4B_CHUNKED_LM_LOSS=1` is needed: without it both runs fell back to half the token budget. On an RTX 5070 the package with #2362
still needs it. No run was made to its end, and nothing was scored. See `bench/cc12/RESULTS-cc12.md`.
