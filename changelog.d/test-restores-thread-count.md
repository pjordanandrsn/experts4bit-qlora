### A test file no longer leaves the test process at one CPU thread

- `tests/test_hybrid_cpu_group_cap.py` calls the real CPU kernels with one thread, and the kernel library leaves the
  calling thread at that count. The main thread then ran every later test file at 1 thread while a new thread started at
  the machine's count, and on some CPU code paths an fp32 matrix product gives other bytes at another count. A test in a
  later file that ran the backward on a new thread and compared bytes failed in CI for that reason. The file now restores
  the count after each test. Tests only: no package change.
