### Training on a nearly full card: room for the driver, and its own out-of-memory error is retried

PyTorch keeps freed card memory for itself and does not give it up when CUDA needs some for a stream or an event. On one RTX 5070 with 12 GB a
run died that way, with an error the trainer did not take for out of memory.

- `python -m experts4bit_qlora.train` now treats CUDA's own out-of-memory error (`torch.AcceleratorError`, PyTorch 2.8 on) like PyTorch's: it
  halves `TOKEN_BUDGET` and tries the step again. Every other CUDA error still ends the run, and so does running out of memory in the optimizer's
  step, in an evaluation or while saving. Before either retry the offloaded layers a failed backward left on the card are taken off it.
- On cards of up to 16 GB the trainer keeps 256 MiB of the card away from PyTorch, which first gives back cached memory if it holds too much, and
  prints the figures. `E4B_DRIVER_MARGIN_MIB` sets another
  number, on any card; `0` turns it off. Larger cards are unchanged.
- The stream for copying offloaded experts is made when offloading is set up, not in the middle of the first backward that needs it.

With nothing else on the card, and no room for a screen as well, an RTX 3060 and an RTX 5070 with 12 GB each ran 19 chosen steps of
Qwen3-30B-A3B this way, not a full run ([CC12](bench/cc12/RESULTS-cc12.md)). The margin held on the RTX 5070. On the RTX 3060 it was not read. The
retry did not come up, and what the margin costs in time is not measured.
