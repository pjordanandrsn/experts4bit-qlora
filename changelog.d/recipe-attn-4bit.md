### `QLoRASetup(attn_4bit=True)` works on Qwen3-MoE again

From 0.57.0 to 0.60.0 the recipe raised "attention projections are quantized differently" for Qwen3-MoE with NF4 attention, unless `E4B_TRAIN_FUSE_QKV=0` was set. Training stores the fused q/k/v statistics expanded and leaves `o_proj` in bitsandbytes' nested form. Both give the same weights, but the adapter's manifest step read two recipes. It now records the attention base as it was built. The manifest format is unchanged.
