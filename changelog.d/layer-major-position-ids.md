### Fix: layer-major accumulation uses a batch's `position_ids`

- **What was wrong.** `layer_major_step` built positions 0..T-1 whatever the batch held. Rows that pack several examples
  (`position_ids` restarting at 0, no `attention_mask`) then trained with attention across examples. Its first-step check
  refused such rows on step 1, but passed when step 1 held one example a row, and never ran again.
- **Now.** `position_ids` reach the mask, the rotary embedding and every layer, as in the stock forward. A batch key the
  step does not know is refused by name.
- **The check covers what comes later.** It runs once for each kind of micro-batch: with a mask, with positions, with rows
  wider than the sliding window. When no row shows it yet, the check also runs on a changed copy with a hidden token, or with
  positions that start again. A new kind met later costs one more check in that step (M + 1 forwards, two more for each
  copy). No other step runs or reads anything extra. The check now runs before the step's own forward, so its graphs never
  sit on top of the step's.
- **Not affected:** this package's trainer, which passes `input_ids`, `labels` and a padding mask, and every published
  layer-major result: no lane that calls the step passes `position_ids`.
- **Checked on CPU, fp32:** Qwen3-MoE, Mixtral, OLMoE and Gemma-4, both checkpoint kinds, one example a row on step 1 and two
  on step 2: losses equal the stock forward's, gradients match the stock loop's. A preamble made to drop the positions or the
  mask is refused at step 1. The copies do not raise the first step's memory peak. No GPU run.
- Two docstrings no longer cite lanes XMF and XOF, which are void for citation (#2340).
