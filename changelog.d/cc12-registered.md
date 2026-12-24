### CC12: whether Qwen3-30B-A3B trains on a 12 GB desktop card with the plain command (bench only)

A fit and speed reading of `python -m experts4bit_qlora.train` with offloaded experts and layer-major steps, on an RTX 3060 12 GB and an
RTX 4070 Super. It also measures the largest micro-batches the whole run would produce. No package code changes.
