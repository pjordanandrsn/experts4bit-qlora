# BIX, Amendment 2 (2026-12-18, before any measurement): the uploads on P140's route, the change builds the dgrad's tiles ahead, the memory bound, the host RAM floor at 88 GiB of what the box may use, no credentials, uploads by site

Dated amendment to `bench/bix/BIX-PREREG.md`, after Amendment 1, pushed alone on `registration/bix` before the change and
kit commits it describes and before any box. No BIX measurement has run, so nothing here is fitted to BIX data. An
independent review of the lane head `19b06fff0` found what follows. Nothing else moves: the question, the arms, the
order, the bars (Q1's 1.05, Q2's half of the prefetch copy time, P3's 16 MiB), the predictions' table, the licences, the
CPU floor, the caps and the worst cases.

## What was wrong

The registration's account of the uploads ("Why", and the module docstring it quotes) is the `grouped_mm` route's.
`nf4_route.train_gemm_route` (118-149 at the pin) takes `grouped_mm` only on compute capability 9.0; on an RTX 5090
(12.0), for a training call of more than 16 present groups, it takes `fused`. On that route one dispatch uploads:

- in its forward: the expert ids (`gemm_4bit_grouped`, `nf4_grouped.py` 1937-1941, the gate_up and down calls sharing
  them), the M-tiles at the forward's tile height (`build_group_tiles`, 774-826, called at 2122 at
  `_prefill_block_m_cost`'s choice, 2062-2064), and the LoRA delta's bucket plan (`nf4_qlora.py` 689 and 692);
- in its backward: the recompute's repeat of all three, then the dgrad's M-tiles at the dgrad's own tile height
  (`dgrad_4bit_grouped`, 2339: `build_group_tiles(sizes, block_m)` with `block_m = _DGRAD_DEFAULT[0]` = 32, 2280) and the
  expert ids again (2343-2347).

The forward never builds 32-row tiles at P140's shapes (the cost rule picks 128 there), so with the change as registered
every layer's backward still made one pinned upload of those tiles (about 13 KiB at `moe_group=1`, 49 KiB at 4), flag on
or off. P2 ("every cache arm's backward made 0 uploads") would have read FALSIFIED by construction. The change's tests
did not see it: their stand-in kernel uploaded the `grouped_mm` route's lists, identical in both directions.

## A2.1 The change builds the dgrad's tiles ahead

- With `E4B_BACKWARD_INDEX_CACHE=1`, inside the step's widened memo, each fused training call's forward (not a checkpoint
  recompute: `offload._in_backward()` false), after its down projection and only when the route is `fused`, also calls
  `build_group_tiles(sizes, _DGRAD_DEFAULT[0], device)` (`engines/index_cache.py`, `stage_dgrad_tiles`; called from
  `engines/fast.py`). `_DGRAD_DEFAULT` is read at the call; a grouped-nf4-gemm without it or without `build_group_tiles`
  refuses (`IndexCacheUnavailableError`). After the down projection, so the gate_up-then-down twin in grouped-nf4-gemm's
  one-entry tile memo is left as it was.
- The tiles are the ones the dgrad builds from the same sizes, so the bytes do not change. The backward then takes every
  index tensor back and uploads nothing. With the flag on, the forward makes one more upload per dispatch (the dgrad's
  tiles, moved out of the backward).
- `PER_DISPATCH` stays 4 (the ids, the forward's tiles, the bucket plan, the dgrad's tiles), so the capacities stay
  1,536 (`moe_group=1`) and 960 (4).
- **P2 is kept as registered**, and is now what it was meant to be: a test of the change, not of the route.
- **When the step ends** the memo is put back to its size and trimmed, oldest first, as registered. The registration said
  this leaves the keys a flag-off step leaves; it leaves at most 8 entries, but not always the same 8 (the extra builds
  and hits change the order the memo sees). A flag-off step after a cache step can therefore upload up to 8 fewer or more
  index lists than after a flag-off step; the change's tests bind that bound.

## A2.2 The memory bound

The registration's 2,359,296 B counted only the bucket plan. A dispatch holds at most four entries: `G` ids, `3 (R/16 +
G)` forward tile integers (the cost rule's tile is at least 16 rows), `3 G` bucket-plan integers and `3 (R/32 + G)` dgrad
tile integers, with `R` routed rows and `G <= 128` groups. On P140 (`R` = 32,768, 192 dispatches a steady step at
`moe_group=1`; `R` = 131,072, 48 dispatches at 4) that is at most **8,060,928 B** and **7,323,648 B**, and at the 128-row
forward tiles the cost rule picks there at most 3,932,160 B and 3,194,880 B, plus 512 B of rounding per entry. P3's
16 MiB bar is unchanged and above every one of them.

## A2.3 The host RAM floor: 88 GiB of what the box may use

- Amendment 1 set the floor at 96 GiB of `MemTotal`. A host sold as 96 GB reports between about 89 and 95 GiB there, so
  the floor refused every one of them, while the offer filter counts gigabytes. **The floor is 88 GiB**, refusing with
  **rc 16** before any install: the measured peak resident set, 81.7 GiB, with about 8 % of room, and part of that peak
  is file-backed and can be reclaimed (Amendment 1 now reports how much).
- **The quantity read** is the smaller of `MemTotal` and the box's own memory limit (`/sys/fs/cgroup/memory.max`, or
  `memory/memory.limit_in_bytes` under cgroup v1), so a container given less than its host is refused too.
- The box is ordered with at least 104 GB.

## A2.4 No credentials

The box refuses (**rc 9**) when a Hugging Face token is present: `HF_TOKEN` set, or a token file at
`/root/.cache/huggingface/token`. The driver refuses (**rc 78**) unless `HF_TOKEN_FILE` is `/dev/null`. The model is not
gated; nothing secret is staged.

## A2.5 REPORTING additions

- **Uploads by site:** every pinned upload on a presentation is attributed to the grouped-nf4-gemm function that made it
  (and, for `build_group_tiles`, the tile height), split into the forward and the backward; per arm the mean count and
  integers per presentation.
- **The upload trace by size:** the trace's uploads also counted by size (up to 512 B, 4 KiB, 16 KiB, 64 KiB, 1 MiB),
  each size with its count issued while a prefetch copy ran and its count that started only after one ended.
- The box's backward reader records the backward's counters in a `finally`, so a raise inside a backward is still
  counted against that backward.

## A2.6 The premise

The change's test file now has a stand-in that uploads the fused route's lists, built by grouped-nf4-gemm's own
functions at the pin, with micro-batches wide enough that groups pass 32 rows. Its item count changes, and the premise is
BPH's 181 plus that count, pinned by the kit at the launch commit, every item passing and none skipped (rc 25).

## A2.7 Run ids

Unchanged: no BIX box has been created.
