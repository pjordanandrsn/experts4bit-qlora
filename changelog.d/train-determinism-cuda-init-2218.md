### Deterministic training can be enabled on a CUDA host (#2218)

`E4B_TRAIN_DETERMINISTIC=1` refused on every CUDA host: `enable_training_determinism()` refused any initialized CUDA,
and on a CUDA host importing the package initializes CUDA (bitsandbytes reads each device's capability at import),
so no caller could reach it first, `experts4bit_qlora/train.py` included. CPU runs were never affected.

- The refusal guards cuBLAS: a handle created before `CUBLAS_WORKSPACE_CONFIG` was set never reads it. Initializing
  CUDA creates no cuBLAS handle, and no handle can predate the environment the process started with.
- With CUDA initialized, the mode now enables when `CUBLAS_WORKSPACE_CONFIG` was `:4096:8` or `:16:8` in the starting
  environment (read from `/proc/self/environ`, Linux) and `os.environ` still holds that value. It still refuses when
  the variable was set only after the process started, and refuses any initialized CUDA where the starting environment
  cannot be read (not Linux). The refusal message says what makes it pass. Every other check is unchanged.
- `tests/test_train_determinism.py` covers the rule, the `/proc/self/environ` reader, and the reproduction: fresh
  interpreters whose import of bitsandbytes initializes CUDA, as on a CUDA host, enable the mode when started with the
  setting and refuse when it was set only inside the process.
