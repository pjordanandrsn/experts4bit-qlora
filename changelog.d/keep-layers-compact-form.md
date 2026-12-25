### `keep_layers_under_gb` turns on the kernel's compact adapter form for the whole run, with bf16 expert adapters

With `keep_layers_under_gb` and bf16 expert adapters, `NF4_QLORA_COMPACT_DELTA=1` is now on in the recomputed layers too, not only in the kept ones. That is how the setting was measured. With fp32 expert adapters the recomputed layers stay as they are: there the kernel rounds the padded block to a few sizes, and the compact form does not. The dtype is read when the setting is applied; after a change of dtype, apply it again.

- The form saves the processor work and gives the card more. With bf16 adapters and no kept layers a step read 0.4 to 1.3 % faster with it (`bench/kml`). An older version read 1.3 % slower with it on a fast processor, and 3 to 5 % faster on two slower ones.
- With bf16 expert adapters, the loss and every gradient of the checked step were the same with and without the form (`bench/kml`). That says nothing of whole runs, which vary even with equal settings. With fp32 ones, gradients can differ slightly from the default on some processors; kept layers use the form there too.
- `NF4_QLORA_COMPACT_DELTA=0`, set before, leaves it off in the recomputed layers. A value that you set before the setting is applied stays.
- Taking the setting out, or dropping the model, clears the variable again. It belongs to the process: while it is on, a second model without the setting uses the form too, and a `1` that you set meanwhile goes with the model.
- The memory estimate and the number of layers it keeps are the same as before.
