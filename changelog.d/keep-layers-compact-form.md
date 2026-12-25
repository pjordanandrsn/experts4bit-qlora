### `keep_layers_under_gb` turns on the kernel's compact adapter form for the whole run

With `keep_layers_under_gb` set, `NF4_QLORA_COMPACT_DELTA=1` is now on in the recomputed layers too, not only in the kept ones: the same values, and less held. That is how the setting was measured. Your own value of that variable, set before, stays and holds in the recomputed layers. Taking the setting out, or dropping the model, clears it again. Without the setting nothing changes. The memory estimate and the number of layers it keeps are the same as before.
