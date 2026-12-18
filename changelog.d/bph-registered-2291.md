### BPH registered (#2291): does backward prefetch speed up P140's layer-major step on a fast-core host, at `moe_group` 1 and 4?

- **Why:** lane BPF's reading (`bpf-5090-4`) was NO_GAIN, yet its own records show the prefetch hid all 47 copies (each as
  long as a synchronous one, no device wait, 608 ms of slack) while the wall did not move. So that step was host-bound
  on its host, an EPYC 7763 whose single-thread loop (the launcher's host probe) read 23.2 Mops/s.
- **The lane:** `bench/bph/BPH-PREREG.md`, registered before any run. BPF's flag, measured on one RTX 5090 pinned to a
  machine from a registered list of past fast-core rentals. The box refuses before the install (rc 33) unless its own
  loop reads at least 30.00 at Python 3.11. Four arms, off and on at `moe_group` 1 and 4, read as Q1 and Q4 with BPF's
  bars and BPF's identity checks.
- **New measurement:** the GPU's busy share of each arm's step, from a `torch.profiler` pass (the union of the device's
  activity over the wall), with the host's class registered in advance. It is REPORTING only.
- **The kit:** `bench/bph/` (BPF's by named substitution, four arms in two blocks), `tests/test_bph_kit.py` (the
  self-tests, the registered bars and floor, the driver's codes, the manifest, and a CPU rehearsal of the real box script
  and reducer). No package code changes; no box runs before #2274 is on `main`.
