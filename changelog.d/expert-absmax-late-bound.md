### Expert backward reads the absmax bound at backward time, and a CPU gate holds NF4 training to a recycled device buffer

- **The fix.** `ExpertsNbit._project` (the reference expert loop: `ExpertsLoRA`, a bare base, the gpt-oss and DeepSeek-V4 stacks) built
  its recompute-in-backward closure over the absmax buffer TENSOR the forward read. The packed weight was already the `Parameter`,
  which follows a re-stage; a buffer is replaced, so the closure kept the forward's. It now keeps the buffer's name and reads the
  module's absmax when the backward calls it. Values are unchanged: gradients are bitwise the ones before, resident and offloaded,
  under both checkpoints.
- **What it changes.** Under the non-reentrant checkpoint with expert offload, every layer's staged absmax stayed referenced from its
  forward to its backward (one copy per projection per layer; an absmax is one eighth of its packed weight's bytes). Eviction now
  frees it with the packed weight. And the backward no longer depends on a staged buffer never being reused: against a runtime that
  recycles device buffers in place, the old closure read another layer's absmax (the forward and the loss exact, the gradient wrong).
  No staging in this package recycles a buffer, so no shipped configuration returned that gradient.
- **The gate.** `tests/test_recycled_buffer_grad_gate.py`, on the CPU: the engines' own staging, moved into a ring of 3 buffers per
  tensor for 5 layers, with the packed weight and the quantization statistics recycled separately and together, with and without
  nested statistics. Dense offload's late-bound 4-bit backward and the expert path are compared bitwise with a resident run, and a
  residency test asserts that no backward closure keeps a staged expert tensor alive. The dense arms need the late-bound route,
  which is installed only while bitsandbytes matches its source pins: a mismatch fails one test by name instead of skipping the
  arms quietly, unless `E4B_GRAD_GATE_ACCEPT_BNB` names the installed bitsandbytes version.
- **Upstream.** The vendored `_vendor/experts.py` comes from the Experts4bit proposal to bitsandbytes, whose branch carries the same
  early-bound line and needs the same change. The gate builds its bases from the classes this package exports, so it holds whichever
  implementation is selected.
