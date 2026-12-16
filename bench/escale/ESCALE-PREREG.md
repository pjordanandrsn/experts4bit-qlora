# ESCALE: does grouped-nf4-gemm's decode grouping cost grow with the expert count? (a microbenchmark; registered before any run)

Registered 2026-12-16 against experts4bit-qlora `a01992fbf724dd2b6698bf5842dfa3297fa423ec` (`main`) and grouped-nf4-gemm
`b4c44dbf2a4847ab64850830263bc6c26242347c` (its `main`). Line numbers below are at those commits.

- **Lane: ESCALE** (expert-count scaling), named at registration. It has no P-number.
- **Issue: #2226.** It is the work item, and it authorizes no run. A run needs an owner line on the issue that names the box
  class and a spend ceiling.
- This text is frozen at the commit that adds it, which is pushed alone on `registration/escale` before any measurement
  exists. A change after that is a dated amendment in a sibling file, written before the run it affects.
- No package code changes on this lane, and no default moves. The kit adds files under `bench/escale/` and `tests/` only.
- The design comes from an audit by another agent session of 2026-12-16 (not in this repository). Every citation it makes was
  checked against the source before use. Where the source disagrees, the source is followed, and the difference is listed in
  "Where the audit is corrected".

## The question

e4b groups a decode step's routed rows by expert on the device, in one kernel launch, and the grouped GEMMs then launch one
program per tile slot. Both are sized by the expert count E as well as by the routed rows R. At a fixed routed workload, how
does their cost grow with E, from 128 experts (Qwen3-30B-A3B, where every timing on receipt was taken) through 256 (Qwen3.6,
served today) to 16,384?

## What exists today (read at the pinned commits)

- **The served call.** At R <= 256 routed rows the NF4 store's decode rows go to K25 and the int4 store's to K19
  (`engines/hot_residency.py` 1176, 1145-1146). With either, K23's lean glue resolves `int4_b32.build_group_tiles_fused`
  (1195-1201), and the call is `build_group_tiles_fused(local_ids, _n_exp, 16, lean=True, sorted_ids=True)` (1323-1326).
  `_n_exp` is the store's expert count (1289). Nothing on that path bounds it.
- **The kernel** (`kernel/int4_b32.py` `_tile_table_r1`, 690-809 with its decorator; the unchunked branch is 761-780, the
  tile slots 781-802). One program, 4 warps (the wrapper's default `warps`). With `RB = next_pow2(R)` and
  `EB = next_pow2(E)` it holds an `[EB, RB]` hit matrix (counts, and the scatter destination), an `[RB, RB]` rank compare, and
  `[EB, MAXT]` tile slots, `MAXT = next_pow2(ceil(R/16) + 1)`. The wrapper refuses R above 256 with the pairwise rank and above
  1,024 with the cumsum rank (961-965). Its default tile budget is `ceil(R/16) + E` slots (980-981).
- **Above 256 rows.** `E4B_INT4_WIDE_TILES=auto` takes the one-launch cumsum table only while
  `next_pow2(E) * next_pow2(R) <= 128 * 512` (`hot_residency.py` 258, 344-346), split over `_TILE_PROGRAMS_AUTO = 4`
  programs (303); otherwise the chained builder `build_group_tiles_device` (1336-1337). At E = 256 that bound admits no row
  count above 256, so Qwen3.6's 64-row step builds its table with the chained builder.
- **Which steps reach it.** `serve_paged` captures the power-of-two buckets up to its width (`E4B_PAGED_BUCKETS=auto`,
  `serve_paged.py` 495-511; width 64, 32 or 16 by memory, 398-412). A step of one token takes singleton groups and no tile table
  (`_collapsed_grouping`, `hot_residency.py` 674-706); Mixtral's 2-4 tokens take K33's GEMV (730); Qwen-family steps of 2 to 32
  tokens take T1 below.
- **Its time on receipt, all at E = 128 on Qwen3-30B-A3B and one RTX 5090.**
  - P119 (`torch.profiler` on eager twins of the served steps; grouped-nf4-gemm `b4f93f1`, 0.42.0): **9.3 µs** a launch at
    128 routed rows (bucket 16) and **19.4 µs** at 256 (bucket 32), 48 launches a step
    (`bench/h2h-2026-10-02/sc2e/decode64/decode64_census.json` 402-413; `README.md` 152-153).
  - P152 (nsys under graph replay; grouped-nf4-gemm 0.47.1): 0.449056 ms over 48 launches, **9.36 µs** a launch, 9.46 µs with
    the gap before each (`bench/p152/receipts/p152-5090-2/pername_b16.json` 112-128; `RESULTS-p152.md` 50).
  - Between `b4f93f1` and `b4c44db` the kernel gained two constexpr-gated branches (#515, #519); with `RANK_CUMSUM=False` the
    pairwise statements are unchanged (diffed for this registration). `int4_b32.py`, `nf4_grouped.py` and `nf4_smallm.py` are
    the same blobs at `b4c44db` and at e4b's CI pin `30adb1bf` (v0.51.0).
- **The only E-scaling precedent** is the one-piece cumsum table (`rank="cumsum"`, unchunked) at 512 rows: 218 µs a launch at
  E = 128 against 40 µs on Granite's E = 40 in P120's proving run, "not a reading" (`bench/p120/RESULTS-p120.md` 57, 63): a tile
  twice as wide, 5.4 times the time. Chunking (#519) took E = 128 to 52 µs (`bench/p122/RESULTS-p122.md` 56), and four programs
  (#524) to 0.22-0.225x of the one-program chunked table (`bench/p126/RESULTS-p126.md` 34-35, 172-173).
- **The GEMMs' empty tiles.** K25's grid is `(tile slots, cdiv(N, BLOCK_N))` and a slot with no rows exits before its K loop
  (`kernel/nf4_smallm.py` 144-146, 313-317). P155 priced the empty slots at **1.0032x** (full table over its live prefix,
  `bench/p155/RESULTS-p155.md` 58): E = 128, 16 rows, Qwen3-30B-A3B, K25's `today` plan with the select-tree decode. Since P158
  and P161, `qwen3_moe` serves K25 with K39's `prmt` decode and plan `c1` (`hot_residency.py` 447, 465-466, 483-484);
  `qwen3_5_moe` (Qwen3.6) is on neither list, so it serves `today` and `tree`, P155's plan.
- **Qwen3.6-35B-A3B:** 256 routed experts, top-8, 40 MoE layers, moe_intermediate 512, hidden 2048
  (`bench/p238/PREREG-p238.md` 130-131; P101's claim: 40 layers x 256 experts). Its 16-row decode step under graphs: 26.72 ms on
  transformers' torch path, **23.46 ms** with flash-linear-attention and causal-conv1d (`bench/p105/RESULTS-p105.md` 35-38);
  28.1 ms on P101's box (`bench/p101/RESULTS-p101.md` 40).
- **Elsewhere.** llama.cpp pull request 34173 (merged 2026-12-16) caps the same tile count at the routed rows,
  `min(R, ceil(R/16) + E)` (its `ggml_cuda_mm_ids_n_tiles`). Every live tile holds at least one row, so R slots always suffice.

## Where the audit is corrected

1. **The P1 bars.** The audit's "about 18 µs [14, 27] at R = 128 and about 37 µs [28, 56] at R = 256" is one model, time
   proportional to `EB*RB` plus a small `RB^2` term through the origin. The two E = 128 receipts fit it, but they fit equally a
   model with a fixed cost and the work counted per element (13.3 and 27.5 µs at E = 256), and one in which E costs nothing (9.3
   and 19.4): two receipts at one E cannot separate the E term from the R term. The registration grades P1 on the box's own
   ratio to its E = 128 reading instead, and takes its bar from the compile below.
2. **"Any spill grades cliff" cannot be the rule.** The served kernel already spills at E = 128 and 128 rows (255 registers,
   104 bytes of spill stores, compiled at USD 0 below). The registration's cliff is a ratio.
3. **The precedent is the cumsum table, not the served one.** P120's 40 -> 218 µs is the one-piece cumsum rank at 512 rows, and
   its 40 µs was a proving run on Granite that P120 calls "not a reading".
4. **P2's 200 µs floor at E = 4,096 and 128 rows** follows the audit's model (285 µs there). That cell is not attempted here
   (its compile did not finish in 1,500 s in the pre-flight, "The instrument"); the registration's floor is at 32 rows, 35 µs
   (P2 below).
5. **P3's "T4 30-60 µs"** has no receipt at R <= 256: the only one is P120's chained builder at 512 rows, 59 µs a layer by
   subtraction (10.45 - 7.62 ms over 48 layers). T4's flatness in E is predicted; its level is reported.
6. **The compaction census used a plan Qwen3-30B-A3B no longer serves.** The audit's script counts 48 + 64 column programs a
   tile (BLOCK_N 32). Qwen3-30B-A3B serves `c1` (gate_up BLOCK_N 64, down 128: 24 + 16 programs); Qwen3.6 serves `today` (32 +
   64). The kit reads each family's served plan from the installed e4b, never retyped.
7. **P4's 1.15 and 1.6 at E = 4,096 and 16,384 are a floor, not a centre.** They are what P155's amortized cost of a dead
   program (92.2 ps) gives when nothing else hides it; where dead programs outnumber live ones they cannot cost less. The
   registration grades them one-sided.
8. **"llama.cpp removed the layout":** pull request 34173 caps the slot count at R rather than removing the E term, and its
   per-column tile spec engages only where the cap binds. The kit times that cap (arm C) beside the live prefix.
9. **B = 1 is not served through T1.** A one-token step takes singleton groups (above). The sweep keeps R = 8 (reported).
10. **The `9.46 µs` attributed to P152** includes the gap before each launch; the kernel's own time there is 9.36 µs.
11. **The audit's citations that hold:** `_tile_table_r1` at 691-809 (690 with its decorator), the served call at 1323-1326 with
    no E gate, the 2^20-element refusal past 8,192 experts at 128 rows, the auto bound of 65,536 table elements above 256 rows,
    P155's 1.0032 at line 58, P119's 9.3 / 19.4 at `README.md` 152, and `int4_b32.py` unchanged from `30adb1bf`.

## The builder arms

All four make the same six tables (`row0`, `rows`, `grp` int32 over `ceil(R/16) + E` slots; `order` int64 over R; `counts`
int64 over E; the sorted ids, int64 over R), block 16:

| arm | call | what it is |
|---|---|---|
| **T1** | `build_group_tiles_fused(ids, E, 16, lean=True, sorted_ids=True)` | the served call (R <= 256 only: the wrapper refuses wider) |
| **T2** | T1's call with `rank="cumsum"` | the running-count rank, chunked by the wrapper's own rule (`_cumsum_rchunk`) |
| **T3** | T1's call with `rank="cumsum", programs=4` | the four-program table e4b serves above 256 rows at E <= 128 |
| **T4** | `build_group_tiles_device(ids, E, 16)`, then `ids.index_select(0, order)` | the chained builder, as the non-lean route calls it |

T2 and T3 are lean so that only the rank differs from T1. The ids are int64 and contiguous, as the router's are.

**Identity.** Every arm's six tables are compared with `torch.equal` (dtype, shape and values) against a reference built on
the host from first principles (a stable sort, `bincount`, each expert's tiles in expert order, padding slots zero), independent
of grouped-nf4-gemm. An arm whose tables differ is not timed in that cell, and the difference is a finding in itself.

**Compile.** Each arm's first call compiles its specialization (E, R and the derived sizes are constexpr). The kit records the
first call's wall time, its refusal if Triton refuses it, and every new compiled variant's registers, spill count and shared
memory from the JIT function's cache (P155's reader).

## Routing

- **fixed** (graded): 128 live experts at pool positions `(i * E) // 128`, i = 0..127. One draw of 64 tokens, each taking 8
  distinct pool positions (`torch.randperm(128)[:8]` per token from one host generator seeded 20261216); a batch B takes the
  first B tokens. The routed rows, the groups and their sizes are the same at every E; only the id values and E change.
- **uniform** (reported): each of 64 tokens takes 8 distinct experts of all E (`torch.randperm(E)[:8]`, seed 20261217).
- The sweep: E in {128, 256, 512, 4,096, 16,384}; B in {1, 2, 4, 8, 16, 32, 64}, so R = 8B from 8 to 512.

## The instrument

Twelve processes: one per (routing, E) for the builders and one per family for the GEMM arm (below), in the order fixed
128, 256, 512; the GEMM arm (Qwen3.6, Qwen3-30B-A3B); fixed 4,096 and 16,384; uniform 128 to 16,384
(`escale_reduce.PROC_ORDER`): what the predictions and rules read first, the slow compiles last. Inside a builder process
the batches go in increasing order, and in each cell:

1. Every arm the wrapper accepts at that R: first those Triton is predicted to refuse (P2), so a later compile cannot lose
   them, then T1, T2, T3, T4. For each: the first call, the compile record, the identity check, then two more eager calls.
   Compile time limits what is attempted. In the pre-flight (on an emulated CPU, a few times slower than a box's) T1 compiled
   in 29, 49, 109 and 650 s at E = 4,096 and 8, 16, 32 and 64 rows and did not finish 128 rows in 1,500 s; T2 at E = 16,384
   and 8 rows took 692 s (measured in this registration's review). So, by the largest tile an arm's kernel builds at the cell
   (T1 `[EB, RB]`; T2 its hit tile or row chunk and `[EB, MAXT]`; T3 `[EBP, HB]`, its row chunk and its slots;
   `escale_reduce.arm_elems`):
   - **not attempted** past 2^17 elements, unless Triton is predicted to refuse it (it refuses before compiling anything).
     That leaves out T1 at E = 4,096 from 64 rows and at E = 16,384 at 16-64 rows, T2 at E = 4,096 and 512 rows and at
     E = 16,384 from 16 rows;
   - **guarded** past 2^16 up to 2^17: the first call compiles in a child process under a 600 s limit and leaves the kernel in
     Triton's cache for the measuring process (T1 at E = 512 and 256 rows, 4,096 and 32, 16,384 and 8; T2 at 4,096 and 256,
     16,384 and 8; T3 at E = 512 throughout). A compile that runs out of time is recorded; that arm is not tried again at
     that tile size or above, in that sweep or the uniform one.
2. **Device time:** 20 eager calls under `torch.profiler` (CUDA activity). Per kernel name: count, total and median duration.
   The **kernel time** of T1 and T2 is the median duration of `_tile_table_r1`, of T3 `_tile_table_cumsum_mp`, read only when
   the count is exactly 20; T4's device time is the total over all its kernels divided by 20. This is P119's and P152's quantity.
3. **Graph time:** for every arm whose tables matched, a CUDA graph holding 100 consecutive calls (two eager warm calls of the
   whole body before capture), plus **S**, a second graph of the cell's reference arm (the first of T1-T4 that is timed there):
   the self-pair. 21 reps; rep r replays each graph once, the arms rotated by r positions; each replay is timed by CUDA
   events and divided by 100. Ratios between arms are medians of the 21 per-rep ratios.
4. The graphs are freed and the cache emptied before the next cell.

**What is byte-equal and what is close.** The tables are integers and the contract says every arm makes the same ones, so the
identity is exact or it fails. Times are close: P0 and P1 read the kernel time; P3 reads graph ratios inside one cell, whose
self-pair must sit within 3 % of 1 or that cell's ratios are UNTESTED.

## The GEMM arm (K25's empty tiles)

One process per family, Qwen3.6-35B-A3B then Qwen3-30B-A3B, at B = 16 (R = 128):

| family | layers | gate_up (N, K) | down (N, K) | served plan (read from e4b at launch) |
|---|---|---|---|---|
| `qwen36` (`qwen3_5_moe`) | 40 | (1,024, 2,048) | (2,048, 512) | `today`, `tree` |
| `qwen3` (`qwen3_moe`) | 48 | (1,536, 2,048) | (2,048, 768) | `c1`, `prmt` |

The kit reads the plan as `hot_residency._K25_PLAN` under the family's `K25_PLAN_DEFAULT_FAMILIES` and
`K25_LUT_DEFAULT_FAMILIES` entries (`today` and `tree` where it has none), and calls K25 as the served lean route does: gate_up
over the 16 token rows through `order` with `gather_div=8`, down over the 128 sorted rows with `scatter=order` (P155's call
forms). Random NF4 bytes and fp32 absmax, every layer distinct; no model.

- **The store holds only the live experts.** Each layer's table is built at E by the chained builder (checked against the host
  reference), and each live tile's `grp` is remapped to the rank of its expert among the layer's live ids, so a 128-expert store
  serves every E. Dead slots exit before reading `grp`, so the work is the served table's: the same live tiles, the same dead
  slots, the same grid. Only the addresses of the live experts' weights differ.
- **The arms**, one graph each holding both projections of every layer: **F** the full table (`ceil(R/16) + E` slots); **F2**
  F again, the self-pair; **K** F's live prefix (`t[:n_live]`, P155's compaction); **C** the table built with
  `tiles_budget = min(R, ceil(R/16) + E)`, the cap.
- **Routing:** per layer one draw (seed 20261216 + 1000 + layer) of 16 tokens' 8 pool positions (fixed), or of 8 of all E
  (uniform, seed 20261216 + 2000 + layer).
- **Procedure:** for each routing (fixed, then uniform) and each E in the sweep's order: the tables, the four graphs, then 21
  reps; rep r rotates the arm order by r and replays the arms in turn 5 times; each arm's rep value is the median of its 5
  replays. After the replays every arm's outputs are compared with F's, bit for bit. A ratio is the median over the 21 reps.
- **Dead programs** per replay: the sum over layers of `(slots - live tiles) x (cdiv(N_gu, BLOCK_N_gu) + cdiv(N_dn, BLOCK_N_dn))`.

## The pre-flight at USD 0: the served kernel compiled for sm_120

Before this registration the arms' Triton specializations were compiled for `cuda:120` with triton 3.4.0 (the image's) on a
CPU host with no GPU (`triton.compile` of the wrapper's own constexprs, then `ptxas -v --gpu-name=sm_120a` and
`cuobjdump -sass`), and the identity arm ran on grouped-nf4-gemm's real builders at `b4c44dbf` under Triton's interpreter:
every arm's tables equalled the reference at E = 40, 128 and 256 (B = 1, 2, 16, 32, 64) and at 512, 4,096 and 16,384 (B = 1,
16, 32, 64, the refused cells left out), both routings. The kit commits the script and both outputs
(`bench/escale/preflight/`). T1's served cells:

| E | R | registers | spill stores (B) | shared (B) | SASS instructions |
|---|---|---|---|---|---|
| 128 | 128 | 255 | 104 | 2,048 | 4,832 |
| 128 | 256 | 255 | 376 | 4,096 | 6,920 |
| 256 | 128 | 255 | 1,772 | 4,096 | 9,344 |
| 256 | 256 | 255 | 2,160 | 4,096 | 12,336 |
| 512 | 128 | 40 | 20,652 | 8,192 | 26,488 |
| 512 | 256 | 40 | 19,548 | 8,192 | 30,200 |

Doubling E at 128 rows nearly doubles the code (1.93x) and multiplies the spill by 17; doubling R at E = 128, which cost 2.09x
in time on receipt, grew the code 1.43x and the spill 3.6x. At E = 512 ptxas stops holding the tiles in registers at all (40
registers, about 20 KB of spill a thread). The two cumsum arms at E = 256 and 256 rows compile to far less: T2 4,152
instructions with 128 B of spill, T3 6,576 with 288 B (one of its four programs; its row loop runs twice). The box reads the
registers, spills and shared memory from the JIT cache; the pre-flight only sets the bars below.

## Predictions

| | prediction | bar | source of the number |
|---|---|---|---|
| **P0** | the served kernel reproduces its receipts at E = 128 (fixed routing, T1, kernel time) | R = 128: **7.4-11.2 µs**; R = 256: **15.5-23.3 µs** | P119's 9.3 and 19.4 µs (P152's 9.36 agrees), +-20 %: rented RTX 5090s run at 400-600 W caps (P126, P89) and the routing is synthetic |
| **P1** | doubling E to 256 at least doubles the served kernel's time at 128 rows | T1's kernel time at E = 256 over E = 128: **at least 2.0** at R = 128 and **at least 1.8** at R = 256 | the pre-flight: code 1.93x and 1.78x, spill 17x and 5.7x; on receipt R's doubling cost 2.09x for 1.43x the code |
| **P2** | Triton refuses T1 exactly where `next_pow2(E) * next_pow2(R) > 2^20`, and T3 (four programs) at E >= 4,096; T1 at E = 4,096 and 32 rows is slow | refusals: T1 at E = 16,384 with R in {128, 256}; T3 at E in {4,096, 16,384} at every R; no error at any other cell attempted. T1 at E = 4,096, R = 32: **at least 35 µs** | Triton's `TRITON_MAX_TENSOR_NUMEL` (2^20); T3's `[EBP, HB]` select tile (`int4_b32.py` 853): 1,024 x 8,192 at E = 4,096. The floor is correction 1's fixed-cost model (3.24 µs plus 1.233e-4 µs per element of two `[EB, RB]` passes and one `[RB, RB]`: 35.7 µs there), the lowest of the fits in which E costs anything (the E-free fit gives about 6 µs), rounded down; the pre-flight's spill growth (21,460 B, 39,088 instructions at that cell) only adds to it |
| **P3** | at Qwen3.6's 32-row step the four-program cumsum table beats the served one; the chained builder barely notices E | T3 / T1 graph time at E = 256, R = 256: **at most 0.6**; T4 at E = 16,384 over E = 128, R = 128 and 256: **at most 1.5** | P126 read T3 at E = 128 and 512 rows at 14.4 and 12.3 µs a launch (`RESULTS-p126.md` 35, 173); at E = 256 and 256 rows its program runs the same two row chunks a pass with 1.26x that cell's code (6,576 SASS instructions against 5,216), about 16-19 µs, against T1's at least 1.8 x 19.4 = 34.9 µs (P1): at most 0.54, and the graph's per-launch gap pulls both toward each other. T4's E-sized work is a few elementwise kernels of `ceil(R/16) + E` elements and one scan of E |
| **P4** | K25's empty tiles: compaction (F over K) | E = 128: **0.998-1.010** (both families); E = 256: **1.003-1.060** (Qwen3.6), **1.001-1.030** (Qwen3-30B-A3B); E >= 4,096: **at least 1 + dead x 92.2 ps / t_K** (each family) | P155's 1.0032 at E = 128 over 422,604 dead programs a step (39.0 µs: 92.2 ps each, amortized behind live work; `bench_p155.json`'s live tiles and confirmation replays). At 84 live tiles a layer that amortized cost gives about 1.002 / 1.007 (Qwen3.6, E = 128 / 256; live time about 9.6 ms, P155's 0.6 TB/s on `today`) and 1.001 / 1.003 (Qwen3-30B-A3B, `c1` about 1.66x faster, P160). Nothing on receipt prices a dead program once they outnumber the live ones, so the E = 256 bars run from half that excess (rounded down) to about nine (Qwen3.6) and ten (Qwen3-30B-A3B) times it; E = 128's lower bar allows noise of 0.002 (P155's SE was 0.0004). At E >= 4,096 the box's own dead count and live-prefix time t_K |

Every bar is inclusive. A prediction whose cell is VOID is VOID. P2's refusals are read cell by cell over every T1 and T3
cell the box attempts with the fixed routing: a predicted refusal must be Triton's element-limit refusal (anything else there
FALSIFIES; a missing cell or a timed-out compile VOIDS); any error at a cell predicted to compile FALSIFIES, and a timed-out
compile there is not read.

**P0 gates the read.** If P0 is FALSIFIED or VOID, every other prediction (VOID ones included) and every rule is UNTESTED:
the numbers are reported with the grade they would have had, nothing is graded and nothing is licensed.

**The cliff.** Either of P1's ratios above **2.5** is recorded as a CLIFF, whatever P1's grade. Above 2.0 the cost grows
faster than the expert axis of the work.

## Rules (fixed now, applied to the box's numbers)

- **D1, a fix lane for the served builder.** Licensed if P0 HELD and either a CLIFF is recorded, or Qwen3.6's
  builder share reaches 3 %: 40 launches (one per MoE layer) x T1's kernel time at E = 256 and R = 128 (fixed) >= 3 % of P105's
  23.46 ms 16-row graph step, that is a kernel time of at least **17.595 µs a launch**. The step is the fastest Qwen3.6 16-row
  step on receipt (`bench/p105/RESULTS-p105.md` 38, flash-linear-attention and causal-conv1d); a faster step today would only
  raise the share, so the threshold is registered in µs. The fix lane names the fastest arm whose tables matched at that cell
  (T2, T3 or T4, by graph time) as the first candidate. NO_ACTION needs T1 there readable and under the threshold and P1
  readable with no CLIFF; under the threshold with P1 VOID, D1 is UNTESTED. R = 256 has no Qwen3.6 step on receipt: its
  share is reported only.
- **D2, K25's empty tiles.** At E = 256 on Qwen3.6's shapes (fixed routing): compaction under **1.02** means no action; at or
  above it, a dead-tile lane may be registered, naming the cap (arm C) as its first candidate if F over C recovers at least half
  of F over K.
- **D3, the latent refusal (reported).** Where the box sees T1 refused, e4b's served call would raise (E > 8,192 at 128
  rows). No family e4b serves comes near; a guard may be proposed as a correctness change.

## Validity: what VOIDs a cell

- A receipt whose device is not an RTX 5090 at compute capability 12.0, or whose grouped-nf4-gemm commit, torch or triton is
  not the registered `b4c44dbf`, `2.8.0+cu128`, `3.4.0`, is unread: its cells are VOID.
- An arm's cell is VOID when it raised, its tables differ from the reference, or (T1-T3) its kernel time is not read from
  exactly 20 kernels. A refusal at compile is not VOID: P2 reads it.
- A builder cell's graph ratios need 21 whole reps of both arms and the self-pair within 3 %, else they are UNTESTED.
- A GEMM cell is VOID when a table failed its check against the host reference (or its live tiles are not a prefix), or an
  arm's outputs are not F's bit for bit (a finding in itself); its ratios need 21 reps of 5 replays and F over F2 within 1 %,
  else they are UNTESTED.

## What a result licenses

| outcome | licence |
|---|---|
| P0 HELD | the box's kernel times are the served kernel's; the rest is read |
| P0 FALSIFIED or VOID | nothing; the numbers are reported and a re-run needs an amendment |
| P1 HELD | the served builder's cost grows faster than the expert count at decode shapes |
| a CLIFF | D1 fires, whatever P1's grade |
| P1 FALSIFIED | the pre-flight's spill growth does not show in time; D1 still reads the threshold |
| P2 HELD | the refusals are exactly Triton's element limit; T1 at E >= 4,096 is not a decode-path kernel |
| P2 FALSIFIED | the refusal pattern or the floor differs; read the recorded errors before any guard |
| P3 HELD | T3 is the candidate a D1 fix lane registers first at 32 rows; T4 is the E-insensitive fallback |
| P3 FALSIFIED | the candidate is whichever arm measured fastest |
| P4 HELD | K25's empty tiles cost as modelled |
| P4 FALSIFIED (E >= 4,096) | an empty program costs less than P155's amortized 92.2 ps even when nothing hides it |
| D1 REGISTER_FIX_LANE | a registration of a fix to the served builder at large E may be proposed, citing this read |
| D1 NO_ACTION | the builder stays as it is |
| D2 REGISTER_DEAD_TILE_LANE | a registration of a dead-tile fix (the cap first) may be proposed |
| D2 NO_ACTION | the tile budget stays `ceil(R/16) + E` |
| any VOID or UNTESTED | nothing is licensed by that prediction or rule |

No result here moves a default. Results are cited only once this registration and the kit are on `main` with green CI.

## The box

One RTX 5090, `pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel`. Nothing large is fetched: no model and no dataset.

1. Refuse a grouped-nf4-gemm commit other than `b4c44dbf` (rc 9) and a box under **20 GB** free (rc 13), before anything is
   installed.
2. Write the image's own `torch==` and `triton==` versions to a pip constraint file, then install, held by it,
   grouped-nf4-gemm at `b4c44dbf`, e4b at the launch commit and bitsandbytes 0.50.2 (e4b imports it; e4b is installed for its
   served K25 plans and for the tripwire's reading of its served call). Triton's cache goes under `/root/escale-work`, outside
   the `/root/tc1` that tc1_drive.sh copies back.
3. **The tripwire** (rc 9): the commits pip recorded for both packages; the git blob ids of the `int4_b32.py`, `nf4_grouped.py`
   and `nf4_smallm.py` the interpreter imports (`b8a25f88`, `02882ff1`, `c63a0c12`, in full in the box script); torch exactly
   `2.8.0+cu128` and triton exactly `3.4.0`; a CUDA card of compute capability 12.0; e4b's `_fused_over_stack` containing T1's
   call as cited, and its `_TILE_PROGRAMS_AUTO` equal to T3's 4.
4. The twelve processes in the instrument's order, each under an alarm (builder processes 900 s, 2,400 s at E >= 512; GEMM
   processes 1,500 s). A first process (fixed, E = 128) without a complete receipt stops the box (rc 32); any later failure
   leaves its partial receipt and the box goes on. A receipt is complete when its top-level `status` is `ok`.
5. The reducer. rc 0 with twelve complete receipts and the verdict file, else 11.

**Time and cost.** Expected about an hour: boot and install about 10 minutes, the fixed builder sweep about 30 (compiles
dominate: in the pre-flight's emulation T2 took 280 s at E = 4,096 and 128 rows, and a box compiles a few times faster), the
GEMM arm about 10, the uniform sweep about 8 (it reuses the fixed sweep's compiled kernels), the reducer seconds. The box's
wall clock is capped at **2.0 h**: worst case 2.0 h at 1.00 USD/h plus 4 GB of downloads at 0.02 USD/GB, **2.08 USD**. Expected
cost about 1.00 USD.

## Stop rules

- Any rc other than 0 from the box: read the summary and the logs; nothing is re-run without an amendment.
- A VOID cell is not re-drawn on this registration.
- An identity failure in T1 at a served cell (R <= 256, E <= 512) is reported on #2226 at once, whatever else the run reads.

## Not in scope

Other cards; the int4 and MXFP4 stores' GEMMs (K19, K21: the same table, other kernels); prefill shapes; the chained
builder's own speed as a lever; any code change; any default.
