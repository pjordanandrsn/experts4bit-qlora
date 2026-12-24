### The trainer keeps its place after an out-of-memory retry, and saves a trained router

`python -m experts4bit_qlora.train` halves `TOKEN_BUDGET` and retries when a step runs out of memory. It then started
the data again from the first row, so the early rows trained twice, and a run with several retries saw them more often
still. It now retries the failed step from that step's own first row: no row repeats and none is skipped. The tokens of
a failed attempt no longer count in the logged tokens per second, and its memory is released before the retry. A run that never ran out of memory trains on the same
batches as before.

`TRAIN_ROUTER=1` trained the router weights and did not save them. They are now written to `adapter_<tag>.extra.pt`, beside
`adapter_<tag>.pt`, and the adapter file then holds one entry besides its LoRA tensors: the digest of those weights.
`experts4bit_qlora.infer` loads both files, and refuses an adapter whose second file is missing or belongs to another save. The
server refuses such an adapter, since it swaps LoRA tensors only. Adapters from earlier `TRAIN_ROUTER=1` runs do not contain the
trained router and cannot be repaired. Runs with the default `TRAIN_ROUTER=0` write the same file as before.
