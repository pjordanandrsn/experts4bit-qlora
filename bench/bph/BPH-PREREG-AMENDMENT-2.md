# BPH, Amendment 2 (2026-12-18, before any run): a warm profiler before the busy shares; rc 33 moves to the next machine; reserved-memory figures uninformative

Dated amendment to `bench/bph/BPH-PREREG.md`, after Amendment 1. It follows an independent review of the registration
and the kit, and is pushed alone on `registration/bph` before the kit's fixes and before any box. The predictions, the
bars, the arms, the order, the box, the hosts, the ids and the spend do not move.

## A2.1 The profiler is warmed before the busy shares

`torch.profiler`'s first use in a process pays a one-time setup (CUPTI and Kineto). Under the registered procedure that
cost would land in the first arm's profiled presentation, which is `off1`'s, the arm the host's class is read from.

- **Before the busy shares' arm loop,** the box opens one throwaway profiler region with CUDA activity only, around a
  small device operation. Nothing from it is recorded except whether it raised. If it raises, the arms still run, and
  the error is recorded.
- **The profiler's own cost is now read against the speed run's step 0** of the same arm, since the profiled
  presentation runs step 0's micro-batches. It is reported as the profiled wall over the arm's step-0 `b` presentation
  (`off1_b`, not `off1_a`, which ran cold). The ratio to the timed median stays beside it.
- **Also reported:** busy over that step-0 wall, beside the registered share (busy over the profiled wall).
- All of this stays REPORTING. The host's class is still read from `off1`'s registered share, at the registered
  thresholds.

## A2.2 A host refusal (rc 33) moves to the next pinned machine

- **An rc 33 on a pinned machine** (the box's single-thread loop under 30.00, or not Python 3.11) moves the lane to the
  next machine in the registered order, with a new owner line.
- **Its class is the lane's rule** ("refused before the install", a host refusal, which is not a strike). The launcher
  records the run itself as HARNESS_ERROR ("command exited 33"); that record does not change the class.
- Under the cross-lane rules, the next box takes a retry id (`bph-5090-r1` onwards), since a box was created and did
  not start.

## A2.3 Reserved-memory figures are uninformative here

These REPORTING figures carry no information on this lane, and are labelled so wherever they are reported:
- **the reserved peaks** and their on-minus-off differences (`peak_reserved`, `reserved_delta_bytes`,
  `reserved_inside_report`): the allocator's reserve only grows within a process, so a later presentation's reserved
  peak includes an earlier one's;
- **each `on` arm's peak against P140's stock-loop peak** (`on_peak_vs_p140_stock`): it compares a `moe_group=4` step
  with a stock `moe_group=1` loop.

P3, the allocated-peak difference against its bar, is unchanged.
