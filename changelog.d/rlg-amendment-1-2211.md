### RLG Amendment 1 (#2211): the box enables the deterministic mode before anything imports bitsandbytes (bench and tests only)

- On a CUDA host, importing experts4bit_qlora imports bitsandbytes, whose import reads each device's capability and so
  initialises CUDA. `enable_training_determinism()` refuses an initialised CUDA, so RLG's first box (rlg-5090-1) stopped in its
  first process. `bench/rlg/rlg_measure.py` now checks its environment and enables the mode before it imports transformers or
  the package. It loads `train_determinism.py` from its own file under its own module name, and the package's later imports
  reuse that enabled module. No package code changes; the package fix is #2218.
- `tests/test_rlg_startup_order.py` runs the start-up in a fresh interpreter in which importing bitsandbytes initialises
  CUDA, as a CUDA host does. It reproduces the box's refusal on the shipped order and passes on the new one.
- `bench/rlg/rlg_run.sh` takes HTG Amendment 13's model download (#2191): the box installs `brotli>=1.2.0`, checks that httpx2
  decodes a br body (the versions go to `summary.txt`), and fetches with up to 3 attempts, 30 s apart, under the existing
  3,600 s alarm. A failed check or three failed attempts end the box with 10. Outside that marked block the script is the
  registered kit's, byte for byte; `tests/test_rlg_measure_smoke.py` rehearses the check, an old Brotli and a retried fetch.
