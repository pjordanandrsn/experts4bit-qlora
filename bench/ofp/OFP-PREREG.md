# Lane OFP: offloaded training past the short run, and the memory estimate against it

**Status: draft for review; no box has run.** It becomes the registration when the maintainer pushes it to `registration/ofp`.
Base: experts4bit-qlora `main` at `d793b6890e98899002ea5109e4c10ab01c199a81`, whose package tree is the one the box installs (see Runs). Cheapest part first: P takes minutes, S about half an hour.

## Questions

1. **Peak (part P, `ofp_peak.py`).** Does `estimate_qlora_footprint` cover the peak of an offloaded training step on packed
   rows, for the stock accumulation loop and for `layer_major_step` at `moe_group` 1 and 4?
2. **Sustained (part S, `ofp_sustain.py`).** Does the shipped offloaded layer-major step hold its time over 480 steps, and
   where does a step's time go?
3. **Cold start (part C, `ofp_cold.py`).** What do the first steps and first tokens cost, and how much of that could an
   expert-cache warm-up remove?
4. **Linear attention (part G, `ofp_gdn.py`, #2244).** What share of Qwen3.6's time is in its Gated DeltaNet layers?

Parts C and G are not proposed for a box: receipts and source already settle the decisions they were for (below).

## Known before the run, and not evidence for it

The first three points were read before this document was written, and they are why it exists. **The shortfall on BIX's and BXS's
recorded steps was known, so those steps are not evidence for this lane's verdict**, which rests only on the twelve cells of
part P. The two candidate corrections were also chosen after looking at those steps: that they cover them is how they were
picked, not a test of them.

- BIX (`bench/bix/receipts/bix-5090-1/speed.json`), steps 2 to 33, allocated peak against the estimate for that step's
  largest micro-batch: short in 0 of 64 presentations for `off1`, 20 for `bpfx1`, 2 for `off4`, 54 for `bpfx4`; worst
  178 MB (`bpfx1`), 5 MB (`off4`, within the block rounding below) and 345 MB (`bpfx4`). BXS repeats the counts. The estimates
  are for those boxes' own setting, `CUBLAS_WORKSPACE_CONFIG=:4096:8`; a first version of these figures left it out, which made
  every estimate 50,069,504 B lower and the counts 24, 10 and 56 (corrected on #2327). Both lanes ran `grouped-nf4-gemm`
  0.51.0; this one runs 0.52.0.
- Those peaks are allocated, not requested. Lane TPEAK read 0.43 to 0.59 % of block rounding, which the estimate says it
  leaves out. Part P reads the requested peak, so rounding is not counted as a shortfall.
- P140's micro-batches hold at most 800 padded tokens on Qwen3's tokenizer (926 on Mixtral's), not the 2,048-token row cap.
- Within 32 timed steps the late half's median step time is 0.987 to 1.003 of the early half's in every BIX and BXS arm.
- The offload decode stack's default expert cache holds `top_k` experts a layer: 48 x 8 x 2,654,208 = 1,019,215,872 B on
  Qwen3-30B-A3B. At the median prefetch copy rates of BIX (14.19 GB/s) and BXS (27.7 GB/s) that is 0.072 s and 0.037 s.
- `attention_linears`, which both quantized-attention levers use, yields 40 projections on Qwen3.6-35B-A3B's config, all in
  `Qwen3_5MoeAttention`. A Gated DeltaNet's projections stay `nn.Linear`, so no input is quantized after its gated norm.

## Fixture

P140's (`bench/p140/p140_box.py`): Qwen3-30B-A3B at `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`, NF4 experts offloaded and
pinned, expert adapters r 16 / alpha 16 in bf16, no attention adapters, `enable_fast_train(dgrad=True)`, AdamW8bit at 2e-4,
two rows a micro-batch, four micro-batches a step, seed 3407. Data slice sha256
`68e3d31c194ebd8fee4330808a46642f443aecf4e16b78e5eb39fd21b16079c5`. One RTX 5090, torch 2.8.0+cu128.

Every `E4B_`, `GNF4_` and `NF4_QLORA_` variable is unset, and a script refuses to start if one is set (`E4B_OFFLOAD_STATS`, the
instrument, and the commit records `E4B_SHA` and `GNF4_SHA`, excepted). So every e4b and gnf4 lever is at its default. The
process environment is not a fresh shell's: `ofp_run.sh` sets `CUBLAS_WORKSPACE_CONFIG=:4096:8` and
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, as BIX's and BXS's boxes did. The estimator reads the first: unset, each
estimate is 50,069,504 B lower, and so is the workspace torch draws.

| Arm | Loop | `moe_group` |
|---|---|---|
| `stock_full` | one backward a micro-batch, a whole layer's experts staged at a time | 1 |
| `lm1` | `layer_major_step` | 1 |
| `lm4` | `layer_major_step` | 4 |

Exact-row staging (#2319) is not in the installed package and not measured: its own lane compares it with whole layers. Read from
#2319's head `ab6e32a8ebca04e0f829e9e1d50987e5769b4412`, it does not touch what these three arms stage: it stands aside while a
layer-major step runs, and for the stock loop when its flag is off. So `stock_full` is what `main` does, and what #2319 does with that flag
off, not #2319's default stock loop.

**Binding.** Each step records its copies by policy, how many prefetched layers were used, and the change over the step of
layer-major's two counters of grouped expert calls. With L = 48 layers and M = 4 micro-batches, a step after its arm's first is its
arm only if:

- `lm1`, `lm4`: L-1 prefetched layers used, L-1 `prefetch` copies, L or L+1 `sync` ones (one more when no layer was resident at
  the start) and no other kind. `lm4` alone also makes 2L = 96 grouped expert calls over 2LM = 384 micro-batches, a call a layer
  in the forward and one in the recompute; every other arm makes none. Lane FRP recorded the same counters on a card: over 700
  steps at `moe_group` 4, each 2L and 2LM for its 16 layers, and none at `moe_group` 1. BIX and BXS did not record them; by the other
  counters all 136 default-arm presentations in each lane's `speed.json` pass, and none of the 136 with prefetch off does.
- `stock_full`: `sync` copies only, from (2L-1)M = 380 to 2LM = 384, and no prefetched layer.

A step that fails is a binding error. It voids the part when the step carries a verdict: a registered cell of part P, or one of
part S's 480 steps. A REPORTING step that fails is left out and named. The reducer works each binding out again from the raw
counters beside it. Counters that are missing, or not those of 48 layers and 4 micro-batches, and a stated binding that the counters
do not give, make the step unread.

## Part P: procedure and rule

One process, one load. One step of each arm at the shortest length, with the optimizer, so its state, layer-major's two
one-time guards and the lazy workspaces exist before any cell. Then, for 256, 512, 1,024 and 2,048 tokens a row (512 to 4,096 a
micro-batch) in ascending order, and for each arm in the table's order: evict every layer, collect garbage, empty the allocator's
cache, record the bytes still held (REPORTING), reset the peak counters, one step with its optimizer update. Rows are the data
slice's encoded rows laid end to end and cut to exact length, so there is no padding, and part P repeats none; with the registered
tokenizer each micro-batch holds at least 380 supervised tokens. The estimate is computed before the step, for the card's compute capability and torch release.

Three estimates are compared with `requested_bytes.all.peak`, each at two prices (below), so six in all:

- `shipped`: `estimate_qlora_footprint` as installed.
- `terms`: `shipped` plus, for layer-major, the layer inputs of the other three micro-batches (layers x hidden x 2 B x tokens
  each) and one more staged layer.
- `group`: the larger of `terms` and the estimate at `moe_group` x tokens, plus the inputs outside the group and one layer.

**The twelve registered cells** are `stock_full`, `lm1` and `lm4` at 512, 1,024, 2,048 and 4,096 tokens a micro-batch. Each of the
six gets its own verdict over the same twelve, by the same rule:

- **SHORT** if, in at least one cell, the estimate is below the requested peak, or the step ran out of memory and the estimate is
  below 0.9 of what PyTorch had allocated plus the request that failed (allocated bytes are rounded up; a cell is read only if its
  requested bytes are at least 0.9 of them, so this much was requested).
- **COVERS** if all twelve cells were read and the estimate is at or above the requested peak in each. Equal counts as covered.
- **UNTESTED** if an out-of-memory error left a cell unread and none is short. It ends the part, so later cells are unread.
- **UNTESTED**, for all six, if the part is not whole, whatever the cells that were read say.
- **VOID**, for all six, if any of the twelve has a binding error. This is read first: it holds whatever else of the part could
  not be read.

The part is **whole** if every one of the twelve was read, or an out-of-memory error was recorded and only the cells from it on are
unread, and in each of the twelve the box computed the registered estimates below. Card, torch and kernel are pinned, so another
estimate means that something else was priced.

A cell is read only if it is recorded once, under one arm name and one length throughout, with a binding that its counters give
and a finite loss, and its three peaks (requested, allocated, reserved) are positive whole numbers in that order, none above the
card's memory, the requested one above one staged layer (339,738,624 B) and at least 0.9 of the allocated one. A cell holds
exactly one of a measurement, an out-of-memory error, or the reason it was skipped. The error counts only as PyTorch's own whole
message about this card (its stated capacity is the recorded one, to the message's two decimals), with the size it tried to
allocate, the size it had allocated and the size it held unused, and only if the three come to at least 0.9 of the card's memory:
otherwise something else had the rest, and nothing is said about the estimate. If anything is skipped before the first such error,
or anything but skipped after it, or a record with one does not list every cell in the script's order, no cell is read.

**Part S starts only if part P is whole.** Otherwise the box stops with code 30.

There is no tolerance: requested bytes hold no rounding, and the estimate is documented as covering what it names.

**Two estimators, one set of peaks.** The same twelve peaks are compared with two tables, both fixed now:

- **`main`'s, the primary one**: `shipped`, `terms` and `group`, from the installed package's estimator. The box computes this table itself.
- **#2319's**: `shipped_2319`, `terms_2319` and `group_2319`, the same three from the estimator at #2319's head `ab6e32a8`. It counts one
  padded gradient less, which 0.52.0 frees earlier in the expert backward. The box does not compute it; the reducer holds it.

At either price only `shipped` is the package's own estimate; `terms` and `group` are this lane's candidates, built on it.

**The lane's answer to question 1 is the verdict on `main`'s `shipped`, and no other.** `terms` and `group` say what a correction could
start from, and the three `_2319` verdicts how #2319's price fares on the same peaks. Six verdicts are therefore not six chances:
none of the other five can turn the primary one, stand in for it, or be reported without it.

Estimates in GB, for compute capability 12.0, torch 2.8.0 and `CUBLAS_WORKSPACE_CONFIG=:4096:8`, computed on CPU. `ofp_reduce.py` holds
them in bytes (`FROZEN`, `FROZEN_2319`), and the box must compute the first table to the byte:

| Tokens a micro-batch | `shipped`, every arm | `terms`, `lm1` and `lm4` | `group`, `lm4` |
|---|---|---|---|
| 512 | 8.480 | 9.121 | 9.121 |
| 1,024 | 9.669 | 10.613 | 10.613 |
| 2,048 | 8.634 | 10.182 | 12.382 |
| 4,096 | 9.666 | 12.422 | 17.134 |

(The shipped estimate falls between 1,024 and 2,048 tokens because the chunked loss starts there.)

#2319's table is the same but for four numbers: at 4,096 tokens `shipped_2319` is 9.465 and `terms_2319` 12.220 (each 201,326,592 B lower),
and `group_2319` for `lm4` is 16.329 there (805,306,368 B lower) and 11.979 at 2,048 (402,653,184 B lower). So the two sets of verdicts can
differ only in those cells.

**A table recomputed after the read is labelled so.** The verdicts are taken against the bytes fixed here. If #2319's estimator, or
`main`'s, changes later, any comparison of the new one with these peaks is reported as "recomputed after the read" and is exploratory; it
replaces no verdict.

**Predictions**, the same for both tables. P1: `shipped` is SHORT, in an `lm4` cell at least. P2: `shipped` covers every `stock_full` cell.
P3: `group` COVERS. No prediction for `terms`: on the recorded steps, memory at `moe_group` 4 grew faster with tokens than its two terms
do, and how far that carries past 926 tokens is what the cells read.

## Part S: procedure and rule

`where` first, on the loaded adapters: `stock_full` and `lm1` on one fixture step and on one step of packed
2,048-token rows; one unread step an arm, then the arms in order, reversed, in order, reversed, with no optimizer update; then
two presentations an arm under the profiler, whose device records split the wall into kernels running, copies only, and idle.
REPORTING only.

Then 480 `lm1` steps with their optimizer updates: 16 fixed steps repeated 30 times. Cycle 0 is the warm-up; the other 29 are
split into an early and a late block of 9 and a middle of 11. D is the median, over the 16 positions, of a position's median late
wall over its median early wall.

- **HOLDS** if D <= 1.02, **SLOWS** if D >= 1.05, else **UNCLEAR**.
- **UNTESTED** if the middle block's odd cycles over its even cycles leave [0.98, 1.02] (a noisy host), or if D >= 1.05 while
  the card's median clock fell by more than 5 % or was not read.
- **UNTESTED**, and the box exits 31, unless the record holds exactly steps 0 to 479 in order, 16 positions a cycle, all `lm1`,
  each with a finite positive wall, a finite loss and counters that give the binding errors the script listed. The record is
  written after every cycle, so a run cut short leaves its steps, but no verdict.
- **VOID** if any of the 480 steps has a binding error. This too is read first, whatever else could not be read.
- Memory: **GROWS** if the device bytes held after a step (the largest in a cycle) rose by more than 16 MiB, or the process's
  anonymous host memory (at a cycle's end) by more than 256 MiB, from cycle 1 to the last; else **FLAT**; **UNTESTED** if any of the byte counts it compares is not a positive
  whole number (without `/proc`, for one).

The 0.98 to 1.02 window is BIX's self-pair window, borrowed as a number. 1.05 is BIX's bar for a difference worth acting on.
Prediction: HOLDS and FLAT.

## Parts C and G, if they are ever run

C: children in the order cold, warm, warm, cold (an empty or a filled Triton cache). A warm-up is **WORTH_BUILDING** if a cache
filled by the same prompt saves at least 0.10 s over the prompt and first eight tokens, else **NOT_WORTH_BUILDING**; **VOID** if the
cache's state changes a token or a filled cache misses as often as an empty one. G: **NOTHING_TO_FUSE** if no projection inside
a Gated DeltaNet quantizes its input, else **BOUNDARY_EXISTS**; the shares are REPORTING.

## Licence

| Verdict | Licenses | Does not license |
|---|---|---|
| P: `shipped` SHORT | a change that prices the loop whose cells were short, and a claim row naming those cells | any statement about other families, cards or adapter dtypes |
| P: `shipped` COVERS | saying so for these twelve cells | calling the estimate a bound elsewhere |
| P: `terms` or `group` COVERS | that candidate as the starting point of the change | shipping it without its own tests |
| P: `terms` or `group` SHORT | its residuals, as input to a new formula | that candidate; the other keeps its own row |
| S: HOLDS | "no slowdown over 480 steps on this box" | longer runs, other hosts, the stock loop |
| S: SLOWS | an issue, with the positions and the split | a cause |
| S: UNCLEAR | the number, as a report | either word |
| S: GROWS | an issue with the growth per cycle | a cause |
| S: FLAT | the two bounds, for these 480 steps | "no leak" |
| P: any `_2319` verdict | saying on #2319 which cells that price covers or is short of | a statement about `main`, a later estimator, or a step that stages exact rows |
| `where` table | the split, as REPORTING rows | a speed claim for either loop |
| any verdict of a part that is not whole | nothing: it does not count, and the reducer says UNTESTED | reading the cells or steps that were read |
| UNTESTED in a whole part | a rerun under a new run id, to fill that verdict only; nothing about the code | a pass; replacing another verdict |
| UNTESTED because the part is not whole | a rerun of the part under a new run id; nothing about the code | a pass |
| any VOID | a fix to the kit, by amendment before another box | any reading from that part |

## What voids or stops the lane

- A binding error, as defined under Fixture, voids its part. Part P void, failed or not whole: the box stops, part S is not started.
- Part S void, failed or not whole: part P's verdict stands, since it was reduced before S began.
- **A verdict counts only if the box passed its part.** After exit 30 no part P verdict counts, and after exit 31 no part S one,
  whatever a file says: a script that failed after writing a whole record has still failed.
- A run whose installed commits, torch, card or data slice are not the registered ones never reaches a measurement (Runs).
- A change to a rule, a cell or an estimate after any cell has been read makes that reading exploratory.

## Runs

One RTX 5090 (compute capability 12.0) with at least 60 GiB of host memory the box may use and 120 GB of free disk. In lane RDF's
`rdf-5090-r1` this step's sampled peak was 77.6 GB resident, of it 54.8 GB file-backed (the memory-mapped checkpoint, which the
kernel can drop), so about 23 GB must stay in memory. Planned time about one hour. Every step that could hang has a limit, and
`ofp_run.sh` gives all of them together 6,300 s from its start, so the box ends itself inside two hours.

- **Ids** `ofp-5090-1`, then `-2` and `-3` for a rerun after UNTESTED or a refused box; at most three. A rerun after VOID needs an
  amendment first.
- **What a rerun may fill.** Every verdict of a whole part other than UNTESTED stands and is never replaced. A whole part can still
  leave one UNTESTED: an estimate after an out-of-memory error, part S's step time on a noisy host, or its memory where a byte count
  was not read. A rerun fills only the estimates or arms left UNTESTED (in part S, the time or the memory of `lm1`), and its other
  readings are reported only.
- **Commits.** `grouped-nf4-gemm` `5216f9fb2b9ebf3d0d26c0e5ed2151172e7dad5d` (0.52.0, the release pip installs) and the head of
  `registration/ofp`, whose package tree is `main`'s at the base, `95f35d24363353ac4e74d829f3c0d3f00df58cfd`: this lane changes no package
  file. The driver reads that tree in the checkout it launches from, and the box in the commit it installed; either refuses another
  one. transformers 5.18.0, bitsandbytes 0.50.2, torch 2.8.0+cu128. e4b's CI installs 0.51.0, and no committed receipt shows the
  premise's six test files on a card with 0.52.0: if one test fails or skips there, the box stops at 34, before the checkpoint.
- **Which package this is about.** This lane follows the rule in AGENTS.md section 10 for a lane whose pull request changes no file under
  `experts4bit_qlora/`. It reads one package tree, `95f35d24363353ac4e74d829f3c0d3f00df58cfd`, `main`'s own when this registration is
  pushed; "`main`" in this document means that tree. Every box of the lane installs it, a spare included (the kit refuses any other), and
  a `main` with another package tree is not merged into the lane's head before the last run. If `main`'s package changes before this pull
  request merges, the read stays about the installed tree. RESULTS names both trees and lists the changes between them; a changed file
  that the lane imports or runs touches the measured path unless RESULTS says why it does not. RESULTS and any claim row name the
  installed tree and claim nothing about a newer one.
- **One pull request:** this registration, the kit, the receipts and the results. The correction that a SHORT licenses is a second pull
  request with its own tests; comparing it with these peaks is "recomputed after the read" (above).
- **Order on the box** (`ofp_run.sh`): refusals that need nothing installed; the install and its tripwire; the registered estimates
  (below); the package tree; the premise (e4b's offload, hold, layer-major, prefetch and index-cache tests on this card, none failing
  and none skipped); the checkpoint; part P and its reduction; part S and its reduction.
- **The estimates are compared before the premise and the weights.** From the model's `config.json` alone, `ofp_peak.py`'s own
  estimate for this card and torch must equal `main`'s table in all twelve cells; otherwise the box stops at 33, since part P could not
  be whole. A package that prices them otherwise, #2319's among them, is stopped there. The reducer still compares what part P recorded.
- **Exit codes:** 9 a lever, pin, credential, staged file, install, tripwire or package tree; 10 a dud box or the fetch; 13 disk; 15 card; 16 host
  memory; 18 CUDA; 19 the data slice; 28 torch; 30 part P failed, void or not whole; 31 the same of part S; 32 the reducer; 33 the
  estimates; 34 the premise; 130 interrupted. None of them is a code `tc1_drive.sh` itself exits with.
- **Launch**, from the lane's head, with the data slice (never committed; the box checks its sha256) at `$OFP_DATA/data.json`:

  ```bash
  HF_TOKEN_FILE=/dev/null GNF4_SHA=5216f9fb2b9ebf3d0d26c0e5ed2151172e7dad5d TC1_BOX=A TC1_RUNNER=ofp_run.sh \
  TC1_EXTRA_STAGE="bench/ofp/ofp_run.sh bench/ofp/ofp_common.py bench/ofp/ofp_peak.py bench/ofp/ofp_sustain.py bench/ofp/ofp_reduce.py bench/bix/bix_box.py bench/p140/p140_box.py $OFP_DATA/data.json" \
  bash bench/ofp/ofp_drive.sh
  ```

## Not covered

Fp32 or attention adapters, `keep_moe_layers`, compressed absmax, families other than Qwen3-MoE, `moe_group` 2,
more or fewer than four micro-batches, the allocator's rounding and fragmentation, and a second card class.

## Rehearsal

`tests/test_ofp_kit.py` checks the reducer's rules on made-up records, each beside a change that must flip it, with one case for
each kind of damaged input; checks the binding rule against every presentation in BIX's and BXS's records, and the grouped calls
against every step in FRP's; reads every whole out-of-memory message on record in `bench/`; checks this document's table against the
reducer's and the estimator's; runs the measurement scripts as real processes on tiny CPU models; and runs part P with `moe_group`
stuck at 1, then at 4, where the arm that asked for the other must say so.
`tests/test_ofp_box.py` runs `ofp_run.sh` in a sandbox through every exit code but the ones only a driver can produce, checks that a
part P that is void, failed or not whole never starts part S, hangs a step under each kind of limit, runs the tripwire's own text
against each broken pin, runs the box's estimate check on the pinned revision's own `config.json` with only the card's and torch's
names made up, and runs the whole box once with the real scripts. The card probe, the install, the premise's result and the
download are stand-ins there. `--smoke` uses fp32 with nothing pinned and no fused path, records zero peaks, and never passes
for a reading: the whole-box rehearsal gives those records a card's fields (peaks, copy counts, the registered depth, lengths and
estimates) before the reducer sees them. Nothing here has run on
CUDA.
