# BPC, Amendment 1 (2026-12-18): after the independent review, before any box

A dated amendment to `bench/bpc/BPC-PREREG.md` (registered at `d4d09380`), pushed alone on `registration/bpc` before
the kit changes that carry it out and before any box. Unchanged:
- the change and its default;
- Part A's buffers, workload, events and A1–A3's bars;
- Part B's box, arms and Q1's bars;
- the floors, the hourly cap and the run ids.

## A1.1 Two models of the copy engine, and Part B runs only where pieces can help

The registration's H1 says a small upload on the compute stream waits behind a large copy on another stream. Two queue
models are consistent with it, and they predict different things for pieces:

- **H1-FIFO.** The card has one host-to-device queue, served in issue order across streams. All 21 pieces are queued
  before the upload: `_bpf_copy` issues every piece at once, and Part A's `rep()` issues every piece before `e0`. So the
  upload still waits for the whole stack, and pieces cannot help as implemented.
  - **Reads:** A1 HELD with A3 FALSIFIED.
- **H1b.** Each stream has its own queue, and the engine alternates between streams at copy boundaries, so an upload
  waits for at most one piece.
  - **Reads:** A1 HELD with A3 HELD.

The licences change as follows:
- A3 HELD licenses H1b only together with A1 HELD.
- A1 HELD with A3 FALSIFIED licenses H1-FIFO on this card.
- A1 not HELD licenses neither.

**Part B runs only if A1 HELD and A3 HELD.** The runner reads Part A's verdicts, recomputed by the registered rule,
before the checkpoint fetch. Otherwise the box records why in `summary.txt` and in `micro.json`'s gate, fetches
nothing, runs no Part B process, and finishes after Part A. Q1 and P5 then read **NOT RUN (Part A gate)**, a reading,
not a failure.

**The consequence for H1-FIFO** (A1 HELD, A3 FALSIFIED) is an issue proposing FIFO-compatible fixes for a next lane:
- issue the pieces lazily, one per event, so later uploads can be queued in between;
- or issue the layer's prefetch after its recompute has made its uploads.

## A1.2 P5 includes BPH's identity checks, with a cross-process control

P5 is HELD only if all of the following hold:

1. **Within each process,** BPH's own identity checks hold, as BPH's reducer reads them: `P1`, `P1x`, `P4`, `P1g_1`,
   `P1g_4`, `P1s_1` and `P1s_4` in `S/verdict.json` and `C/verdict.json`.
   - Any of them FALSIFIED: P5 FALSIFIED.
   - Any missing or UNTESTED: P5 UNTESTED.
2. **The cross-process control:** the probe arm `P1_off_1` (the flag off, so the knob is never read) carries the same
   losses' hex and gradient fingerprints at every step in S and C.
   - If it differs, the two processes do not reproduce each other, and P5 reads **UNTESTED (cross-process control)**.
3. **The arm under test:** `P1_on_1`, flag on, process C pieced, carries the same bytes in S and C.
   - FALSIFIED only when the control matches and this arm differs.

## A1.3 Process C must show its pieces, or Q1 is UNTESTED

P140's four home tensors per layer are 201,326,592, 100,663,296, 25,165,824 and 12,582,912 B. At 16 MiB they are 12, 6, 2
and 1 copies, 21 in all against 4 unpieced: 17 more `cudaMemcpyAsync` per prefetched layer. BPH's profiled presentation
prefetches 47 layers, so it records 47 x 17 = **799** more device copy records.

In BPH's box `bph-5090-r4` the profiled record counts were deterministic, 52,549 in both `off1` and `on1`.
- **The statistic:** `n_device_records` in `busy.json`, `delta = (C.on1 - C.off1) - (S.on1 - S.off1)`.
- **The rule:** the knob is **effective iff `delta >= 400`**, half the expected 799.
  - That excludes "knob ignored" (`delta` near 0) without depending on every one of the 47 prefetches being consumed
    inside the profiled presentation.
  - Otherwise Q1 reads **UNTESTED (knob not effective)**.
- **REPORTING:** `delta` itself, against 799.

## A1.4 Part A: a trace cross-check, the signed copy end, and 64 KiB uploads

- **Trace cross-check.** Three extra profiled repetitions per arm (CUDA activity; `torch.profiler`) are parsed for the
  host-to-device memcpy records. The rules, by arm:
  - **A1 agrees** iff the tiny upload's memcpy starts no earlier than 0.05 ms before the big memcpy's end.
  - **A3 agrees** iff it starts at or after one piece's end and before another piece's start.
  - **An event-based verdict HELD** is downgraded to **UNTESTED (instrument disagreement)** if all three traces of its arm
    disagree.
  - A trace that cannot be parsed counts as neither agreeing nor disagreeing.
- **REPORTING per repetition:** `e2 - s1`, signed: the upload's completion relative to the copy's end.
- **REPORTING:** the copy's implied rate, `stack_bytes / copy_ms` in GB/s, from the copy-alone baseline's median.
- **How trace records are told apart:** by their byte count. The tiny upload is 512 B (65,536 B in the k arms), the
  whole copy 339,738,624 B, a piece 16 MiB (the last one 4 MiB).
- **Two more arms, REPORTING only:** `A1k` and `A3k`, as A1 and A3 with a 64 KiB upload. The real index uploads reach that
  size. They are read by the same rules but gate nothing.

## A1.5 Licence rows added

| verdict | licenses | does not license |
|---|---|---|
| A1, A2 or A3 INCONCLUSIVE | nothing about that model; Part B does not run unless A1 and A3 are HELD | either model |
| A1, A2 or A3 UNTESTED (too few repetitions, missing, or instrument disagreement) | nothing; a spare id if A1 or A3 | anything |
| P5 UNTESTED (cross-process control, a missing record, or a BPH identity check UNTESTED) | nothing about bytes | identity or its absence |
| Q1 UNTESTED (knob not effective) | nothing about speed; an issue on why process C did not piece | any ratio |
| Q1 / P5 NOT RUN (Part A gate) | the Part A reading, with the model it supports | anything about P140's step |

## A1.6 Premise and worst cases

- **The premise** adds the feature's CUDA cases: `tests/test_bpf_chunked.py`'s byte-identity test over both devices, and
  the stream-order race test with 512 B pieces (both waits, three loops). The file now holds 37 tests, 8 of them
  CUDA-only. On the card none may skip, so the runner's exact count is BPH's 181 plus 37 = **218** (was 205). The kit's
  test re-derives that count from the collection.
- **The Part-A-only path** (the gate closed) fetches no checkpoint. Its time is bounded by the runner's own alarms:
  git 600 s, install 2,400 s, clone 600 s, premise 1,800 s and Part A 1,200 s, 6,600 s in all (1.83 h). Worst case
  1.83 h x 1.05 USD/h = **1.93 USD**, with no download.
- **The full path** keeps the registered 2.5 h cap and worst case **3.93 USD**. The lane ceiling (8 USD) is unchanged.
- **Part A's two extra arms and 15 profiled repetitions** (three for each of five arms) add well under a minute to Part
  A, inside its alarm.
