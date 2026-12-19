# BIX, Amendment 3 (2026-12-18, before any measurement): upload sites read only in the census and the probe; one spare entry per dispatch; two more token variables refused

Dated amendment to `bench/bix/BIX-PREREG.md`, after Amendments 1 and 2, pushed alone on `registration/bix` before the
change and kit commits it describes and before any box. No BIX measurement has run, so nothing here is fitted to BIX
data. A second independent review of the lane head `813063e19` cleared the change and the registration and asked for the
changes below. Nothing else moves: the question, the arms, the order, the bars, the predictions' table, the licences, the
floors, the caps and the worst cases.

## A3.1 Upload sites are read only where nothing is timed

Amendment 2, A2.5 recorded every pinned upload's site on every presentation, timed ones included. Recording a site walks
the call stack, reads a frame's locals and appends a record: a few microseconds an upload, and the flag-off arms make
hundreds more uploads a step than the cache arms, so on the timed walls it would have favoured the cache arms by a few
milliseconds a step. **The site reader is now installed only around the census and the identity probe, and removed
after each**; no timed presentation and no profiled one (Q2's) passes through it. The sites are REPORTING from the census
(one presentation per arm) and the probe. The upload counts (the rings' counters,
read at the backward's entry and exit, as registered) stay on every presentation: two reads of a few integers a step.

## A3.2 One spare entry per dispatch: capacities 1,920 and 1,200

A dispatch makes at most four distinct uploads on the fused route (Amendment 2, A2.1), so `PER_DISPATCH = 4` filled a
model's first step at `moe_group=4` exactly (48 grouped dispatches and the guards' 192 stock-forward dispatches, 240 x 4 =
960 against a capacity of 960). **`PER_DISPATCH` is 5**, so `capacity(n_layers, M, g) = 5 x n_layers x (M + ceil(M / g))`:
**1,920** on P140 at `moe_group=1` and **1,200** at 4 (the registration's 1,536 and 960, and the binding checks that
read them, now read these). The memory bound is a bound on what the step holds, not on the capacity, so Amendment 2's
figures (8,060,928 B and 7,323,648 B) are unchanged.

## A3.3 Two more token variables

The box also refuses (rc 9) when `HUGGING_FACE_HUB_TOKEN` or `HF_TOKEN_PATH` is set (Amendment 2, A2.4 named `HF_TOKEN`
and the default token file).

## A3.4 Run ids

Unchanged: no BIX box has been created.
