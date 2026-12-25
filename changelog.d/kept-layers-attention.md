### Attention adapters did not train in kept MoE layers

**With `QLoRASetup(keep_moe_layers=n)` above 0, the attention adapters of the kept layers did not train, and adapters in the layers before them got wrong gradients. Versions 0.49.0 to 0.60.0 are affected; if you used it, train again.** The default is 0. The same happened with `keep_moe_activations` called after `enable_fast_train`, and, from 0.44.0, with `E4B_MOE_KEEP_LAYERS` on a model checkpointed with `use_reentrant=True` (not where NF4 attention was fused, below). `E4B_MOE_KEEP_LAYERS` with `use_reentrant=False` trained correctly. Attention receives its hidden states by keyword, and a reentrant checkpoint follows gradients only through positional inputs. They now go in by position, and a kept layer whose attention still would not train raises an error.

With `E4B_MOE_KEEP_LAYERS` and NF4 attention on Qwen3-MoE, versions 0.53.0 to 0.60.0 kept attention's activations too, so memory was higher than stated. Results were not affected.

`disable_fast_train` now restores every forward it replaced, the fused norms included, and `MOE_KEEP_STATS` is read from the model.
