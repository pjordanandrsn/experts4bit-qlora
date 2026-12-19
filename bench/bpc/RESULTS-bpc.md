# BPC, void for citation: a 512 B upload did not wait for the expert prefetch copy (A1 FALSIFIED), but a 64 KiB one waited for all of it, and 16 MiB pieces did not let it in

Registered in [`BPC-PREREG.md`](BPC-PREREG.md), with [Amendment 1](BPC-PREREG-AMENDMENT-1.md); the work item is #2298. The
registration was pushed alone on the protected branch `registration/bpc` (`d4d09380`) before the kit and any box, and
Amendment 1 alone (`bef449d2`) before the kit changes that carry it out. The box ran the lane head `04973cd1`.

**The question.** Lane BPH (#2291) measured backward prefetch (`E4B_BACKWARD_PREFETCH=1`, BPF) on a GPU-bound host. The
side-stream expert copies overlapped no kernel: device busy time and kernel time were the same with the flag off and on. A
code reading proposed why (H1): right after a prefetch is issued, the compute stream makes small pinned index uploads
through grouped-nf4-gemm's `_PinnedRing.stage`; if the card has one in-order host-to-device copy queue, each upload waits
for the whole 340 MB copy, so compute stalls for the copy anyway. BPC asks, on one RTX 5090:
- **Part A** (a microbenchmark, no model): does a small upload wait for the whole copy (A1)? Without the upload, do matmuls
  overlap the copy (A2)? With the copy in 16 MiB pieces, does the upload wait only about one piece (A3)?
- **Part B** (P140's step, two processes): does BPF with 16 MiB pieces (the new opt-in `E4B_BACKWARD_PREFETCH_CHUNK_MB`)
  speed the step up (Q1), with the same bytes (P5)? Amendment 1 runs Part B only if A1 and A3 both hold.

**`bpc-5090-1` read READ, but its readings are void for citation.** Its package tree, `29dffcf6` (`main`'s plus the
knob), was never on `main`'s first-parent history: the knob was not merged, and `main`'s package moved after the launch
(#2296, #2304, #2308). By AGENTS.md §10 the run is void, so its `registration.json` is store-only and
`scripts/check_premerge_receipts.py` refuses it for good. The readings below are recorded as observations only; no claim,
STATUS clause or licence rests on them.
- **A1 FALSIFIED (observation).** The 512 B upload's median wait was 0.015 ms, against 5.23 ms of copy still to run:
  below the registered 0.2 x `remaining`. The registration's licence for this outcome ("on this card the upload does not
  wait for the whole copy: H1 is not the reason prefetch did not overlap") is not taken: the run is void.
- **A2 HELD (observation).** Without the upload, the matmuls overlapped the copy: the span exceeded the matmuls alone by
  0.016 ms, below 0.25 x the 6.02 ms copy.
- **A3 HELD (observation).** With the copy in 21 pieces of 16 MiB (0.29 ms each), the 512 B upload waited 0.013 ms.
- **The gate closed** (A1 FALSIFIED), so Part B did not run: Q1 and P5 read **NOT RUN (Part A gate)**, and nothing was
  fetched. The box cost USD 0.072.
- **The reducer reproduces the verdict.** `bench/bpc/bpc_reduce.py`, the copy the box staged, writes `verdict.json` from the
  receipts committed here, byte for byte ([below](#re-deriving-the-verdict)).

## Part A in detail

One RTX 5090 (PCIe gen 5 x16) on a host whose CPU loop read 37.86 Mops/s against the registered floor of 26.00
(`summary.txt`). The copy: 339,738,624 B, pinned to device, 6.02 ms median (56.4 GB/s, the implied rate Amendment 1 asks
for). The compute: 21 matmuls of 0.75 ms each, 15.84 ms. 20 repetitions per arm after 3 warm-up rounds, the arm order
rotated each round; none was dropped (each had at least 1.0 ms of copy left when the first matmul ended). Medians, from
`micro.json`'s `analysis`:

| arm | upload | the copy | `wait` (ms) | `remaining` (ms) | rule | verdict |
|---|---|---|---|---|---|---|
| A1 | 512 B | one piece | 0.0154 | 5.229 | FALSIFIED iff `wait` <= 0.2 x `remaining` | **FALSIFIED** |
| A2 | none | one piece | span - compute 0.0159 | | HELD iff <= 0.25 x `copy_ms` | **HELD** |
| A3 | 512 B | 21 pieces (0.289 ms each) | 0.0129 | 5.162 | HELD iff `wait` <= `piece_ms` + 0.5 ms | **HELD** |
| A1k (REPORTING) | 64 KiB | one piece | 5.227 | 5.223 | as A1 | HELD |
| A3k (REPORTING) | 64 KiB | 21 pieces | 5.168 | 5.164 | as A3 | FALSIFIED |

- **The signed `e2 - s1`** (the upload's completion against the copy's end; Amendment 1, REPORTING): about -5.2 ms at
  512 B (the upload finished while the copy still had 5.2 ms to run) and about +0.004 ms at 64 KiB (it finished 4 µs after
  the copy's last byte), with one piece or with 21.
- **The trace cross-check agrees with the events in every arm** (Amendment 1, A1.4): in the three profiled repetitions of
  each arm, the 512 B upload's memcpy record started inside the copy (A1: "disagree" with H1's pattern; A3: between two
  pieces, "agree"), and the 64 KiB upload's started only at the copy's end (A1k: "agree"; A3k: after the last piece,
  "disagree" with A3's pattern). The fifteen traces are committed.

## What it means (REPORTING, beyond the registered verdicts)

The run's verdicts, A1 FALSIFIED, A2 HELD and A3 HELD, are void for citation, and so is everything here: these are
observations. The two 64 KiB arms were registered as REPORTING only, and they show what the registered size could not:

- **A 64 KiB upload waits for the whole copy, and 16 MiB pieces do not let it in.** At that size the copies behave as one
  in-order queue: the registration's H1-FIFO model (Amendment 1). The 512 B upload very likely goes by a different,
  small-copy path, which is why it does not wait.
- **64 KiB is the size that matters.** grouped-nf4-gemm's index ring slots hold 16,384 int32, 64 KiB, and the backward's
  index uploads go through that ring (`_PinnedRing.stage`). So the registered 512 B arm undershot the real uploads; at
  their size, this card shows the queueing that would explain BPH's identical busy times. This is a reading of this
  microbenchmark, not a measurement of the training step's own uploads.
- **The gate closed for a reason the 64 KiB arms make moot.** It keyed on the registered 512 B arm. Had it keyed on 64 KiB,
  A3k (FALSIFIED) would have closed it too: pieces do not bound the wait at that size, so Part B would still not have run.
  Either way the gate saved Part B's cost.
- **Pieces are not the fix.** The knob this pull request added does not change what a 64 KiB upload waits for, so no
  consequence of the registration licenses it to merge (that needs Q1 LICENSED, or Q1 NO_GAIN with A3 HELD). The knob is
  taken out of this pull request and was not merged; it stays on `registration/bpc` as the code the box ran.

## Consequence, as registered

The registration's consequence for A1 FALSIFIED is "An issue records the measured upload wait, and the next lane reads a
per-stream trace first." The run is void, so no consequence binds; the observed waits are recorded anyway, as observations,
in #2301. It records both sizes and names the fixes that work with one in-order queue, smallest first: keep the backward's
index tensors on the device so no upload is made while a prefetch is in flight (a grouped-nf4-gemm change), or issue each
layer's prefetch only after its recompute has made its uploads. The next lane reads a per-stream trace of the backward
itself before testing either.

## The box

- `bpc-5090-1`, launched from `04973cd1` on 2026-12-18 at 19:47Z; the owner line is on #2298 at 19:47:07Z.
- The tripwire read e4b 0.59.0, grouped-nf4-gemm 0.51.0, torch 2.8.0+cu128 and transformers 5.18.0. The premise passed 218
  of 218, none skipped. Part A ran from 19:51:03Z; the gate closed and the runner finished without the fetch.
- USD 0.072, against the registration's worst case of 3.93.

## Re-deriving the verdict

`python bench/bpc/bpc_reduce.py --dir bench/bpc/receipts/bpc-5090-1 --out verdict.json` recomputes Part A from
`micro.json`'s repetitions and parsed traces and writes the committed `verdict.json` byte for byte (sha256
`2f7b77ba4f34c271…`, the full digest in the receipt's `SHA256SUMS`). Its stdout is `summary.txt`'s `BPC_VERDICT` line.
`tests/test_bpc_results.py` checks both.
