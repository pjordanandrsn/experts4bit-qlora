### Fused attention uses the KV cache again with transformers 5.24 and later

transformers 5.24.0 renamed the argument that carries the KV cache from `past_key_values` to `cache`. e4b's fused attention read only the old name and ignored the cache, so text generated step by step was wrong, with no error or warning (#2380).

- **Affected before this release, with transformers 5.24.0 or later:** `generate()` on a model fused with `fuse_qkv` or `fuse_t1_glue_r2`, and the sample answers `python -m experts4bit_qlora.train` prints for Qwen3-MoE with 4-bit attention on the fast path. **Not affected:** the training itself, its validation loss, saved adapters, `infer.py`, `serve.py` and the paged server.
- Both names are accepted now. Two caches at once, or a cache under any other name, raise an error instead of being ignored.
- `generate_batch`, transformers' continuous batching, works on fused models with both versions; from 5.24.0 on it stopped with an error.
- `NF4KVCache`, `Fp8KVCache` and `TieredPagedKV` stopped with an error on any model from the same version on, and work again. Continuous batching brings a cache of its own; these three raise if they are used for it.

Checked on small models on a CPU with transformers 5.18.0 and 5.27.1: step by step against one pass, with the number of tokens every layer holds, and `generate_batch` against the model before the fusion.
