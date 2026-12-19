# BPC: backward prefetch's copy in pieces — does it overlap compute, and is the copy engine's queue what stopped it?

Registered at e4b `main` `3599af930f564b8e91fc20330aa241ba58c07f9b` (package tree `7105ac5b`, which carries backward
prefetch, #2273) and grouped-nf4-gemm `30adb1bfa76f95f9ce4a4c29734b8f36de907eca` (0.51.0, e4b CI's kernel commit). The
work item is #2298. This file is pushed alone on the protected branch `registration/bpc` before the change, the kit and any
box. A change to it after this commit is a dated amendment in a sibling file, pushed alone before the run it affects. The
lane ships as ONE pull request with the change it measures (AGENTS.md section 10).

## Why

Backward prefetch (`E4B_BACKWARD_PREFETCH=1`, `engines/offload.py`) copies the next layer's experts on a side stream so
the copy overlaps the current layer's backward. Two boxes read no gain:

- **BPF** (`bench/bpf/RESULTS-bpf.md`): P2 NO_GAIN on a host its design called possibly host-bound.
- **BPH** (#2291, `bench/bph` on `registration/bph`, box `bph-5090-r4`): NO_GAIN on a host whose busy share read
  GPU-bound (0.90). Its trace showed the copies never overlap the kernels. The union of device activity and the kernel
  time were the same with the flag off and on: 1.461 / 0.886 s against 1.459 / 0.886 s, so about 0.575 s of copy time per
  step stayed serial with compute.

**The hypothesis (H1), from reading the code, not yet observed.**
1. `_bpf_copy` issues each home tensor's copy as one `copy_`, about 340 MB for a layer (`engines/offload.py`, the copy
   loop in `_ExpertOffload._bpf_copy`).
2. Right after the issue, the compute stream makes small pinned host-to-device uploads of index metadata. grouped-nf4-gemm's
   `_PinnedRing.stage` does `buf.to(device, non_blocking=True)` (`kernel/nf4_grouped.py` at the pinned commit, about lines
   533-546), from `gemm_4bit_grouped`, `build_group_tiles`, the LoRA delta and `dgrad_4bit_grouped`. Its upload memo holds
   8 entries (about line 563), so the backward uploads again on every layer pass.
3. If the card's host-to-device copy engine serves copies in order across streams, each small upload waits for the whole
   340 MB copy, so the compute stream stalls for the copy and the overlap is lost.

If H1 holds, issuing the prefetch in pieces should let the small uploads in between pieces.

## The change

`E4B_BACKWARD_PREFETCH_CHUNK_MB=N` (opt-in, read at every prefetch copy):
- **Unset,** `0`, or anything but a positive whole number of MiB: the shipped copy, one `copy_` per home tensor, call for
  call.
- **A positive N:** each contiguous home tensor larger than N MiB is copied as consecutive N MiB pieces of its flat
  storage, in order, on the same side stream (`_copy_in_pieces`). The copy's event is still recorded after the last
  piece (`_bpf_issue` records it after `_bpf_copy` returns), and the timing end event after the copy loop. A tensor that
  is not contiguous on both sides, or no larger than one piece, is copied whole.
- **Counters:** `BPF_CHUNK_STATS` counts the tensors pieced and the pieces issued. They are kept apart from
  `BPF_STATS`, whose keys BPH's box asserts.
- **Values cannot change:** the same bytes land in the same destinations before the compute stream's wait on the event.
  `tests/test_bpf_chunked.py` checks:
  - exact coverage, the piece count (ceiling, last piece partial), and the whole-copy cases;
  - a mutant that stops one piece short is caught;
  - unset never reaches the pieces;
  - the model's losses and gradients are byte-equal across pieces, one copy, and flag off (CPU, the stand-in kernel);
  - the event and the timing end follow the last piece.

## Part A: the mechanism, a microbenchmark (`bench/bpc/bpc_micro.py`)

No model. One process on the box's RTX 5090, before Part B.

**Buffers:**
- a 339,738,624 B pinned host buffer (`uint8`; one layer's expert stack, P140's) and its device destination;
- a 512 B pinned host tensor (`int32`) for the tiny upload;
- a compute workload of bf16 4096 x 4096 matmuls, its count `k` fixed by a calibration run so the matmuls alone take at
  least 2.5 times the single copy's time, and at least 10 ms.

**One repetition**, three arms, timed by CUDA events (`enable_timing=True`) recorded on the two streams. The side stream
is a new `torch.cuda.Stream()`; the compute stream is the default.
1. On the side stream: event `s0`, the big copy (`dst.copy_(src, non_blocking=True)`, or in pieces), event `s1`.
2. On the compute stream: event `e0`, one matmul, event `e1`, then either the tiny upload or nothing, event `e2`, then
   `k - 1` matmuls, event `e3`. The host issues step 1 first, then step 2, without a synchronisation in between.
3. `torch.cuda.synchronize()`, then the elapsed times read.

**The arms:**
- **A1:** the big copy whole, and the tiny upload.
- **A2:** the big copy whole, and no tiny upload.
- **A3:** the big copy in 16 MiB pieces (`_copy_in_pieces` itself, 21 pieces), and the tiny upload.

**Baselines,** each in its own repetition: the matmuls alone (`compute_ms = e3 - e0`) and the copy alone
(`copy_ms = s1 - s0`).

**Order:** three warm-up rounds, discarded, then 20 rounds. Each round runs the baselines, then A1, A2, A3 in an order
rotated by the round number. Every statistic is a median over the 20 rounds.

**Per repetition:**
- `remaining = s1 - e1`: how much of the copy was still to run when the first matmul ended;
- `wait = e2 - e1`: the tiny upload's time on the compute stream;
- `span = e3 - e0`;
- `piece_ms = (s1 - s0) / pieces`.

A repetition with `remaining < 1.0 ms` is reported and left out of the medians. If more than half of an arm's
repetitions are left out, that arm reads UNTESTED.

**Predictions** (fixed bars; my probabilities in parentheses):

| | HELD iff | FALSIFIED iff | else |
|---|---|---|---|
| **A1**, the upload waits for the whole copy (H1) (about 70%) | median `wait` >= 0.8 x median `remaining` | median `wait` <= 0.2 x median `remaining` | INCONCLUSIVE |
| **A2**, without the upload, the matmuls overlap the copy (about 85%) | median `span` - `compute_ms` <= 0.25 x `copy_ms` | median `span` - `compute_ms` >= 0.75 x `copy_ms` | INCONCLUSIVE |
| **A3**, in pieces, the upload waits for about one piece (about 55%) | median `wait` <= median `piece_ms` + 0.5 ms | median `wait` >= 0.8 x median `remaining` | INCONCLUSIVE |

**REPORTING:**
- every median and the 20 values;
- `k` and `compute_ms`;
- `copy_ms` and the implied GB/s;
- a `torch.profiler` (CUDA activity) trace of one extra repetition per arm, written to `trace_A1.json`, `trace_A2.json`
  and `trace_A3.json` for a per-stream look. These are read by nobody's rule; a profiler failure is recorded and gates
  nothing.

## Part B: P140's step, BPH's box run twice

Lane BPH's box and reducer, byte for byte. They are vendored as `bench/bpc/bph_box.py` (sha256
`ec3ff9e0965f1d3367bfbbca9e215eb1384d95ea778854455a8580506f6a3cfb`) and `bench/bpc/bph_reduce.py` (sha256
`829cc6f3da94bcad876981ff4a1a7f4019343088e095cedc5e22c1dbe775f79d`), as `registration/bph` holds them at `3af3a7df`
(BPH Amendment 6). The box's procedure, records and rules are BPH's:

- arms `off1`, `on1` (moe_group 1) and `off4`, `on4` (moe_group 4);
- route-plan reuse on in every arm;
- each block's four presentations in BPF's order, the blocks swapping every four steps;
- the busy shares and the identity probe.

Two processes run, one after the other, each with its own load:

- **Process S:** BPH's box as registered, with `E4B_BACKWARD_PREFETCH_CHUNK_MB` unset (one copy per home tensor). It
  replicates BPH.
- **Process C:** the same box, with `E4B_BACKWARD_PREFETCH_CHUNK_MB=16` set by the runner for that process alone, and
  recorded in `C/env.txt`.

Each process writes into its own directory (`S/`, `C/`), and BPH's reducer reads each one into that directory's
`verdict.json`.

**Questions** (my probabilities in parentheses):

- **Q1, with 16 MiB pieces, does backward prefetch make P140's step faster at moe_group 1?** The answer is process C's
  BPH Q1, by BPF's bars: with the self-pairs in [0.98, 1.02], S = the smaller of the two draws' median over steps of
  off1/on1. LICENSED iff S >= 1.05; SLOWER iff both draws <= 0.98; else NO_GAIN. (LICENSED about 30%.)
  - **Mechanism gate:** if A3 reads FALSIFIED (the copy engine does not let the upload in between pieces), Q1 reads
    UNTESTED (mechanism), whatever C's S is. The pieces cannot have done what they were for, so a NO_GAIN would say
    nothing about prefetch.
- **Q4, the same at moe_group 4:** process C's BPH Q4. REPORTING only.
- **Q2, does the busy union drop:** process C's `busy_s(on1) - busy_s(off1)`, in seconds. The registered direction is a
  drop of at least 0.10 s, about a third of the 0.284 s of prefetched copy time BPH measured. REPORTING, with that
  direction stated beside the reading.
- **Replication:** process S's BPH verdict (Q1, Q4, the busy shares) against BPH's own reading. REPORTING.
- **P5, the bytes across the processes (STRICT):**
  - process C's probe arms `P1_off_1` and `P1_on_1` (BPH's deterministic probe at moe_group 1) carry the same losses' hex
    and gradient fingerprints at every step as process S's;
  - BPH's own identity checks (P1, P1x, P4, P1g, P1s) hold within each process.
  - HELD iff all of these hold; FALSIFIED iff a fingerprint differs; UNTESTED if a probe record is missing.

**If A1 reads FALSIFIED,** H1 is wrong. Q1 is still read as above, but the lane's text may not attribute a gain or a
null to the copy engine.

## The host and the box

One RTX 5090 (compute capability 12.0). The floors are BPH's Amendment 6, unchanged:
- the best of three calls of `bench/common/host_facts.cpu_loop_mops()` at Python 3.11 at least 26.00, else rc 33 before
  any install;
- at least 56 GiB of host RAM (`MemTotal`);
- at least 120 GB free on `/root`.

The run stages no credentials (the model is not gated). The command sets the driver's token file to `/dev/null`.

**The runner** (`bench/bpc/bpc_run.sh`, BPH's runner by named substitution):
1. refuses any lever variable in its starting environment (the knob is set by the runner for process C alone);
2. installs the launch commit and the pinned kernel;
3. runs the premise on the card: BPH's six test files plus `tests/test_bpf_chunked.py`, an exact count, no skip;
4. runs Part A, then fetches the checkpoint, then runs process S and process C, each followed by BPH's reducer;
5. runs `bench/bpc/bpc_reduce.py`, which writes `verdict.json`.

A failed process is recorded, and the reducer reads what exists. A missing process makes its questions UNTESTED.

## Licences

| verdict | licenses | does not license |
|---|---|---|
| A1 HELD | on this card, a small pinned upload on one stream waits for a large host-to-device copy issued earlier on another | any other card, driver or copy size |
| A1 FALSIFIED | on this card the upload does not wait for the whole copy: H1 is not the reason prefetch did not overlap | another reason |
| A2 HELD / FALSIFIED | on this card a side-stream copy does / does not overlap compute when nothing else is copied | anything about prefetch's step |
| A3 HELD | 16 MiB pieces bound the upload's wait to about one piece | that pieces speed up a training step |
| A3 FALSIFIED | the copy engine does not interleave another stream's copy between pieces; Q1 is UNTESTED (mechanism) | |
| Q1 LICENSED | on this host, P140's step at moe_group 1 with backward prefetch in 16 MiB pieces runs at least 1.05x as fast as without prefetch | a default; other hosts, cards, models, recipes or piece sizes |
| Q1 NO_GAIN / SLOWER | the same configuration, measured, below the bar / slower | that prefetch can never pay |
| Q1 UNTESTED (self-pairs, mechanism or a missing process) | nothing about speed | any ratio |
| P5 HELD / FALSIFIED | pieces land the same bytes as one copy in P140's step / they do not (a defect: an issue before any merge) | |
| VOID or HARNESS_ERROR | nothing; a spare id | |
| Q2, Q4, the replication, every busy share | REPORTING only | a verdict |

## Consequence, registered now

- **Q1 LICENSED, A3 HELD, P5 HELD:** the change merges opt-in with this lane in its pull request. STATUS and the knob's
  docstring state the host and the piece size. No default changes; a default is a separate decision.
- **Q1 NO_GAIN with A3 HELD:** pieces let the uploads through, but the step still does not gain. The RESULTS file
  records it, and an issue asks what else serialises the copy. The change may still merge opt-in with the note.
- **A1 FALSIFIED:** H1 is wrong. An issue records the measured upload wait, and the next lane reads a per-stream trace
  first.
- **A3 FALSIFIED:** the copy engine does not interleave. An issue proposes the other fixes the code reading named: keep
  the backward's index tensors on the device, or a copy kernel reading mapped pinned memory.
- **P5 FALSIFIED:** the change does not merge until the defect is found.

## Runs, cost and the guards

- **Run ids:** `bpc-5090-1` is the reading; `bpc-5090-2` and `bpc-5090-3` are spares. Retry ids `bpc-5090-r1` to
  `bpc-5090-r8` are for a box after one that was created but did not start. A refusal at create uses no id. At most two
  boxes start; two consecutive VOID or HARNESS_ERROR results stop the lane until an amendment.
- **Box:** one RTX 5090 meeting the floors above, at most 1.05 USD per hour.
- **Wallclock cap 2.5 h.** Expected about 50 minutes:
  - about 12 minutes of install, premise and fetch, as BPH's box took;
  - about 3 minutes for Part A;
  - about 9 minutes for each of the two processes;
  - the reducers.
- **Worst case:** 2.5 h x 1.05 USD/h + 65 GB x 0.02 USD/GB = 3.93 USD per box. Lane ceiling 8 USD, current-work budget.
  Every box needs an owner line on #2298.
