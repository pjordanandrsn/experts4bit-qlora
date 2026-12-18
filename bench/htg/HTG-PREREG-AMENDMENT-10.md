# HTG, Amendment 10 (2026-12-16, before its box starts): a new name for a box that never ran

A sibling of `HTG-PREREG.md` and its earlier amendments, none of which is edited. No bar moves.

Amendment 7's box `htg4k-qwen36-l40s-1` was rented and stopped at the launcher's pre-flight, before anything was
installed or measured: the host's model-hub download rate read 11.6 MB/s against the 20 MB/s gate. Its receipt is
`NOT_RUN` (0.039 USD), and it holds no measurement. A run id is used once, so this amendment registers its reading,
before it starts, under a new name:

- `htg4k-qwen36-l40s-2`: exactly Amendment 7's `htg4k-qwen36-l40s-1` (family `qwen36`, the 4,096-token fixture, one
  L40S, the same kit, predictions, bars and P4 bar of 234,881,024 B), on a host other than the first one.
- `htg4k-qwen36-l40s-1` reads nothing: no prediction is read from it, and it licenses nothing.
- **Cost.** Worst case 4.10 USD (2.5 h at 1.00 USD/h plus 80 GB at 0.02 USD/GB). The owner line is on #2191.
