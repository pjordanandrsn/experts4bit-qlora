### Tests: the training update that ran out of a 12 GB card, at full size

- `tests/test_layer_major_12gb_card_gpu.py` runs one layer-major update with Qwen3-30B-A3B's shapes and made-up weights in the room PyTorch
  had on a 12 GB card, and checks that the loss goes into chunks by itself. It needs a GPU, and no GPU has run it yet.
- `bench/gpu-contract`: a pytest that stops before its last test no longer passes, nor does a card that is lost on the way. fastapi is
  installed for the served tests, the tests use eight threads, and in a release's check a process is ended after 15 minutes.
