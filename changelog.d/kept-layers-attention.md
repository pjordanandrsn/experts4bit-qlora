### Adapters trained with kept MoE layers had missing and wrong gradients

**From 0.49.0 to 0.60.0, `QLoRASetup(keep_moe_layers=n)` above 0 trained with missing and wrong gradients. The attention adapters of the kept layers got none, and the attention and expert adapters in every layer below the last kept one got wrong ones. Train such adapters again.** With `train_attention=False` the expert adapters were wrong in the same way.

Not affected: the default (0), runs with `E4B_CKPT_OFFLOAD=0`, and every result published here.

The same happened with `keep_moe_activations` called after `enable_fast_train`, and, from 0.44.0, with `E4B_MOE_KEEP_LAYERS` on a model checkpointed with `use_reentrant=True` (not where NF4 attention was fused, below). `E4B_MOE_KEEP_LAYERS` with `use_reentrant=False` trained correctly. Attention receives its hidden states by keyword, and a reentrant checkpoint follows gradients only through positional inputs. They now go in by position, and a kept layer whose attention still would not train raises an error.

Also fixed in kept layers:

- A KV cache passed to a training step is dropped with a warning, as Hugging Face drops it. The recompute wrote to it twice, and gradients were wrong.
- With `E4B_MOE_KEEP_LAYERS` and NF4 attention on Qwen3-MoE, versions 0.53.0 to 0.60.0 kept attention's activations too, so memory was higher than stated. Results were not affected.
- Layers kept before `enable_fast_train` keep three separate q/k/v projections. That was silent and now warns.

`disable_fast_train` now restores every forward it replaced, the fused norms included, and `MOE_KEEP_STATS` is read from the model.
