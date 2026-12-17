# HTG, Amendment 9 (2026-12-16, before its box starts): the 4,096-token reading on an RTX 5090 with the CPU fix

A sibling of `HTG-PREREG.md` and its earlier amendments, none of which is edited. No bar moves.

Amendment 5's RTX 5090 box `htg4k-5090-1` runs the code from before the CPU 512-group fix (#2207), so its placement B is
expected to stop at the same native cap the H100 box hit. This amendment registers one RTX 5090 box on the fixed code
before it starts. It is a new box, not a re-ask of `htg4k-5090-1`: that box's reading stands as it reads.

- `htg4k-5090-2`: one RTX 5090 (sm_120, 32 GB), the 4,096-token fixture, Amendment 5's predictions and bars, all ten
  processes, read on its own, on a machine other than `htg4k-5090-1`'s.
- **The kit** is Amendment 8's launch commit's kit: the same `bench/htg/` files and package, the 512-group fix included.
- **Memory.** Whether the eight training steps fit in 32 GB at 4,096 tokens is still not known (the H100 box peaked at
  29.9 GiB allocated). If M4 runs out of memory, P5 is VOID for this box and P1 to P4 are read as usual.
- **What it licenses.** As Amendment 8: P1 to P5 HELD adds Blackwell to the 4,096-token reading. A FALSIFIED
  prediction is published at full volume.
- **Cost.** Worst case 4.10 USD (2.5 h at 1.00 USD/h plus 80 GB at 0.02 USD/GB). The owner line is on #2191.
