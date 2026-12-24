### Fix: layer-major accumulation uses a batch's `position_ids`

- **What was wrong.** `layer_major_step` built positions 0..T-1 whatever the batch held. Rows that pack several examples
  (`position_ids` restarting at 0, no `attention_mask`) then trained with attention across examples. Its first-step check
  refused such rows on step 1, but passed when step 1 held one example a row, and never ran again.
- **Now.** `position_ids` reach the mask, the rotary embedding and every layer, as in the stock forward. A batch key the
  step does not know is refused by name.
- **The check follows the data.** It runs again whenever a step brings a new kind of micro-batch: a mask, a mask that hides
  tokens, positions, positions that restart, rows wider than the sliding window. It now runs before the step's own forward,
  so its graphs never sit on top of the step's.
- **Not affected:** this package's trainer, which passes `input_ids`, `labels` and a padding mask, and every published
  layer-major result: no lane that calls the step passes `position_ids`.
- **Checked on CPU, fp32:** Qwen3-MoE, Mixtral, OLMoE and Gemma-4, both checkpoint kinds, one example a row on step 1 and two
  on step 2: losses equal the stock forward's, gradients match the stock loop's. No GPU run.
- Two docstrings no longer cite lanes XMF and XOF, which are void for citation (#2340).
