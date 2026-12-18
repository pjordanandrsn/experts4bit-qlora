# BPF amendment 1 (2026-12-17): `bpf-5090-1` refused at its premise; one CUDA test and the driver's exit codes fixed

An amendment to `bench/bpf/BPF-PREREG.md` (registered at `7a3a757e` on `registration/bpf`), written after `bpf-5090-1`
and before any other BPF box. That file is unchanged; where the two differ, this one governs. Issue #2273, pull request
#2274.

## What happened

- **`bpf-5090-1` measured nothing.** The box (one RTX 5090, torch 2.8.0+cu128) refused at its premise, before the model
  fetch: 179 passed and 2 failed in 209 s, so the runner finished with rc 25. Its cost was USD 0.117.
- **The two failures** were `tests/test_backward_prefetch.py::test_the_stream_order_is_what_keeps_the_bytes`, the
  `side` case at `[layer_major]` and at `[layer_major-g3]`.
  - The test held each prefetch's side stream back with a sleep of about 50 ms. It then asserted that the host had met a
    copy still in flight, and that the device had waited on one. Both counts read 0.
  - On the layer-major cases the host took longer than the sleep between staging a layer and staging the next, so every
    copy had landed before its layer was staged. No race window formed, and the test's byte check never ran.
  - The test loaded its homes unpinned, so each copy from pageable memory also blocked the host until it landed.
  - Every stock-loop case passed, in both held kinds, and so did the layer-major `compute` cases.
- **The launcher recorded HARNESS_ERROR, not the premise refusal.**
  - The kit drove the box through `bench/tc1/tc1_drive.sh`, as RPX's did. That driver registers TC1's runner's exit
    codes (`9 12 15 19 29 78 130`, pinned by `tests/test_tc1_exit_codes.py` and shared by every lane that uses it).
  - It read box rc 25 as "not registered: rc 26".

## The spare rule, applied

The registration ("Runs, cost and the guards") says: "an id refused before the create, or refused by the box before any
measurement, is consumed and is not an attempt".

- **`bpf-5090-1` is consumed and is not an attempt.** It is a premise refusal at USD 0.117, whatever outcome the
  launcher recorded.
- **It does not count toward the stop rule.** It is not one of "two consecutive VOID or HARNESS_ERROR results".
- **`bpf-5090-2` is the reading;** `bpf-5090-3` is the one spare left.

## The amendments

**A1.1 The stream-order test always makes its window, and always checks the bytes** (`tests/test_backward_prefetch.py`).
- In the `side` case each prefetch's copy is gated rather than timed. At issue its destinations are allocated, poisoned
  as before, and nothing is copied.
- When the host stages the layer, just before the compute stream's wait, the side stream waits for the compute stream's
  work so far, sleeps, then copies, and the copy's event replaces the handle's. So on every host the compute stream
  reaches the layer before its copy has started. Only the compute stream's wait on that event keeps the layer's kernels
  off the poisoned destinations.
- The bytes are checked first in every case. The test then asserts that every prefetch went through the gate and that
  the device recorded a stall. It no longer asserts the host-time `in_flight` count.
- The `compute` case is unchanged.
- The CUDA tests now load their homes pinned, as P140 does, so a copy is really asynchronous.
- The test file still collects 45 items, so **the premise stays 181**. The fixed case can be proven only on a card. The
  spare's premise is its first run.

**A1.2 The driver registers BPF's codes** (`bench/bpf/bpf_drive.sh`, new; the manifest's command now runs it).
- It runs `bench/tc1/tc1_drive.sh` unchanged, so TC1's registered harness and every other lane's are left alone.
- When that driver exits 26 (it does so only from `drive_finish`, for a box code it does not register), it reads the
  box's exit code again from the same fetched, nonce-checked directory. It hands it over under bpf_run.sh's own codes:
  `9 10 15 16 19 21 22 25 28 130`. The launcher's host codes 13, 14, 17 and 18 pass through as before.
- Every other exit of `tc1_drive.sh` passes through unchanged.
- `tc1_drive.sh` also exits 25 itself, for a lane that died on the box; its log line tells the two apart.
- `tests/test_bpf_kit.py` checks that the list equals the runner's finish codes and drives the wrapper on a stand-in.

**A1.3 Nothing else changes.**
- Unchanged: the arms, the design, the rule, every bar and band, the predictions and their licences, the box, the
  ceiling and the worst case (USD 3.80).
- As registered, the box installs the lane head at the launch commit with that day's `main` merged in; e4b 0.59.0 is
  expected to be released and merged before `bpf-5090-2`.
