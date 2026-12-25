### Fix: `E4B_DOWN_SKIP=1` skips again on grouped-nf4-gemm 0.53.0 and later

- **What was wrong.** The option runs only when the installed kernel composes its call the way this package reproduces it. grouped-nf4-gemm
  0.53.0 renamed one argument of that call, so versions up to 0.60.0 refuse it there and run the full recompute. Results were right; the memory
  it saves was not saved. The reason stood in `down_skip.STATS["refused"]` only.
- **Now** both forms are accepted. The newer one lets the frozen rows have ids of their own; it is accepted only if a call without them uses the
  adapters' ids. The option never runs with ids of their own.
- **A test reads the installed kernel's source,** without a card, so another change of that call is found when the kernel's version moves.
- **Checked on CPU** with stand-ins for both forms: every recompute skips, and the steps are the same bytes on both. The real kernels' source,
  0.51.0, 0.53.0 and 0.54.0, is accepted. Not run on a GPU yet.
