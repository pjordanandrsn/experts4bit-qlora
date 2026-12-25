### CC12: whether Qwen3-30B-A3B trains on a 12 GB desktop card with the plain command (bench only)

A fit and speed reading of `MODEL=Qwen/Qwen3-30B-A3B OFFLOAD_EXPERTS=1 LAYER_MAJOR=1 python -m experts4bit_qlora.train` on an RTX 3060 12 GB
and an RTX 5070. It also measures the largest micro-batches the whole run would produce. No package code changes.
