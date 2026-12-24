### `pair_by_length`: less padding for a loop that takes rows in the data's order

`experts4bit_qlora.row_pairing.pair_by_length(groups)` deals the rows of one optimizer step out again so that rows of like length share a
micro-batch, and returns the weights under which every trained token counts the same. The step's rows do not change. The package's own
trainer does not use it: its micro-batches already come from rows sorted by length.
