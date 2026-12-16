### RLG Amendment 1 (#2211): the box enables the deterministic mode before anything imports bitsandbytes (bench and tests only)

- On a CUDA host, importing experts4bit_qlora imports bitsandbytes, whose import reads each device's capability and so
  initialises CUDA. `enable_training_determinism()` refuses an initialised CUDA, so RLG's first box (rlg-5090-1) stopped in its
  first process. `bench/rlg/rlg_measure.py` now checks its environment and enables the mode before it imports transformers or
  the package. It loads `train_determinism.py` from its own file under its own module name, and the package's later imports
  reuse that enabled module. No package code changes; the package fix is #2218.
- `tests/test_rlg_startup_order.py` runs the start-up in a fresh interpreter in which importing bitsandbytes initialises
  CUDA, as a CUDA host does. It reproduces the box's refusal on the shipped order and passes on the new one.
