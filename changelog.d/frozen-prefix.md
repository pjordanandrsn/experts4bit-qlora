### Train a selected Qwen3-MoE suffix

Choose adapter layers at load time. A bounded in-memory cache can reuse a deterministic, frozen prefix across repeats of the same text batch. Model state and adapter saves retain the original layer numbering. An adapter tensor that is frozen when the prefix is built stays frozen. Call `split.clear()` after a change the cache cannot see: another `top_k` or `attention_dropout` on a module, a hook, a replaced forward.
