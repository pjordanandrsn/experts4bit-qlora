### CC12: the plain command on an RTX 3060 12 GB (bench only)

Qwen3-30B-A3B's first 34 training steps and its largest micro-batches stayed within 11.0 GB, with a peak of 9.87 GB, at 33.7 seconds a step.
For rows up to 1,024 tokens `E4B_CHUNKED_LM_LOSS=1` is needed: without it the run fell back to half the token budget. No run was made to its
end, and nothing was scored. See `bench/cc12/RESULTS-cc12.md`.
