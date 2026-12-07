### transformers 5.24: the rotary licence and the linear-attention state read through the new forwards

transformers 5.24.1 (the unpinned CI install since 2026-11-30) changed two things e4b reads, and CI went red on every
pull request (42 failures, none from the pull requests themselves):

- **The rotary licence.** Attention forwards are now wrapped by `deprecate_kwarg`, so the class's `forward.__globals__`
  are `transformers.utils.deprecation`'s and hold no `apply_rotary_pos_emb`. `glue_r2._module_rotary` found nothing,
  every rotate-half licence refused, and `fuse_qkv` and the glue folds refused as "layout drifted". The lookup now
  unwraps the forward (`inspect.unwrap`) before reading its module's rotary. The licence itself is unchanged: the
  rotary is still probed against rotate-half, and ERNIE-4.5's interleaved rotary is still refused.
- **The per-slot linear-attention state.** The Gated DeltaNet forward renamed `cache_params` to `cache`, and the decoder
  layer passes `cache=`. The wrapper in `linear_state.install` took only `cache_params`, so the model's own cache rode
  through and the pooled layer was never written; `LinearStatePool.store` refused (fail-closed). The wrapper now takes
  either name and hands the per-slot cache on under the name the wrapped forward declares; both names at once are refused.

Gemma-4: transformers 5.24's stock forward slices `per_layer_inputs` at the first KV-shared layer even when the model has
none, so a KV-shared model without per-layer inputs cannot run its stock forward. No released Gemma-4 MoE checkpoint has
that combination (gemma-4-26b-a4b-it shares no KV layers), and `layer_major_step` refuses per-layer inputs, so only the
tiny KV-sharing model in `tests/test_layer_major_families.py` reaches it. Three tests report an expected failure only when their stock-forward fixture encounters that exact upstream error.
On transformers 5.27 the stock forward succeeds and all three comparisons run.

The per-slot cache also implements the recurrent-history query and in-place convolution count update used by
transformers 5.27. The converter coverage check records the Sarvam, Kolibri 1.1, MiniCPM5, Param2, and Qwen4 text
families as unclaimed. Their shared expert converter alone does not establish checkpoint compatibility.
