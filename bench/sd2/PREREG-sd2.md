# SD2 (e4b#1313): SD1 Phase 1 -- an EAGLE-3 speculative decode path in `serve_paged`, measured end to end on one RTX 5090

Registered 2026-10-10, before any build or run. The lane id is SD2, titled "SD1 Phase 1"; the maintainer ruled the id,
the shape and the exclusions below (bus, 2026-10-10T06:40:43Z).

## The question

SD1 (`bench/sd1/RESULTS-sd1.md`) measured how many tokens each verify step would yield on `Qwen/Qwen3-30B-A3B` at e4b's
shipped default with the licensed EAGLE-3 head: τ(k = 1) is 1.7157 on chat with reasoning on, 1.6465 with it off, and
1.5353 on raw wikitext. It then priced those τ with P123's verify-cost model, which is a MODELLED speedup: S 1.2303,
1.1758 and 1.0964 at the best k, under independent routing.

SD2 builds the path and measures it. With speculation on, does single-stream greedy decode of the target get faster end
to end on one RTX 5090, at a quality the T == 1 path's own floor accepts? The lane replaces each modelled term with a
measured one:
- **the verify step's cost** at T = k + 1 rows, against the T == 1 decode step;
- **the draft's cost**, the EAGLE-3 head running in the engine;
- **the loop's own cost**: the accept, the rollback and the host read per step;
- **the speedup itself**, as decode tokens per second with speculation on against off.

## What SD2 inherits, and what it does not

- **Measured (SD1, `sd1-5090-2`):** τ and draft acceptance for k = 1–5 on three workloads, from the target's captured
  hidden states; the head's pinned bytes; the auxiliary-layer convention (2 / 24 / 45); the capture path equal to the
  served path's tokens (160 / 160).
- **Modelled, and replaced here:** S. SD1 priced a verify step from P123's census of the B = 1 and B = 16 **batched**
  decode steps. A verify step is one sequence's k + 1 rows, and nothing has measured one at k + 1 ≤ 4 on today's stack.

## Prior work in this repository: S2-lite and S3 (2026-08-25)

This model and card have been through speculative decoding before. SD1's PREREG did not cite either lane; that was a gap,
and SD1's results now say so.

**S2-lite** (`bench/hybrid-g9/s2/`): the verify regime in `engines/paged_attention.py`, mode `"verify"`. It is one
sequence's k + 1 query rows read through the paged FP8 decode kernel with staggered lengths (row i reads the past plus
draft tokens 0..i), so causality comes from lengths over already-appended K/V. `Fp8PagedKV.rewind` /
`rewind_nosync` make the rejected tail unreadable by moving the lengths back, with no data movement.
- The regime passed its bitwise sequential-oracle gate at K = 16: 17 / 17 argmax tokens and the continuation after the
  rewind identical. These mechanics are on main and tested (`tests/test_s2_verify_mechanics.py`).
- Its captured verify step cost 47.71 ms against a 7.41 ms decode anchor, at singleton grouping, the only capture-legal
  grouping then.

**S3** (`bench/hybrid-g9/s3/`): capture-safe **device** grouping for T > 1 calls (`hot_residency.DEVICE_GROUPING`,
bitwise against eager grouping), then a captured, device-grouped verify step:

| rows (K + 1) | verify, ms | against the 7.39 ms anchor |
|---|---|---|
| 17 | 36.38 | 4.93× |
| 33 | 39.14 | 5.30× |
| 65 | 43.72 | 5.92× |

With prompt-lookup acceptance (2.95–3.93 tokens per step), speculation lost 34–40 % at every K: **REFUTED**.

**Why S3 does not settle SD2, and what SD2 must answer because of it:**
- **The rows.** S3 measured 17 rows and up. EAGLE-3's best k is 1–2 (SD1), a verify of 2–3 rows. S3's cost was nearly
  flat in rows (36.4 → 43.7 ms for 17 → 65), which points at a large fixed cost in the T > 1 path. **Whether that fixed
  cost exists at 2–4 rows on today's stack is the first thing SD2 measures** (stage V), and it can refute the lane on its
  own.
- **The stack.** S3's anchor was 7.39 ms. Today's B = 1 step on SD1's target build is 3.91 ms (P127's B arms, 255.9
  tok/s), and its 16-row batched step is 16.3 ms (P127), against S3's 36.4 ms for 17 verify rows. K25's grouped small-M
  GEMM (P121, 2026-10-08) and P127's launch-bound glue (2026-10-09) are new since.
- **The yield per row.** Prompt lookup bought 2.95 tokens for 17 rows. EAGLE-3 buys 1.54–1.72 for 2 rows.
- **The routing.** S2 read 41.5 distinct experts per layer for 17-token windows, against S2's ~78 for random routing.
  Consecutive tokens share experts, so SD1's independent-routing S is the conservative arm.

## Prior art outside this repository

Read from source at pinned commits, nothing executed:
- **vLLM** main `ff440c78`. Model Runner V2 (`vllm/v1/worker/gpu/`) is the default there, and the older runner is
  deprecated.
- **SGLang** main `6e8f3e09`. Its EAGLE worker is `speculative/eagle_worker_v2.py`; the V1 worker was deleted on
  2026-06-08.

| | vLLM (V2 runner) | SGLang (V2 worker) | SD2 |
|---|---|---|---|
| **rejected KV** | no rollback op: the scheduler takes the rejected count off `num_computed_tokens` (`vllm/v1/core/sched/scheduler.py:2109-2127`), and the next step overwrites the slots. No block is freed (`vllm/v1/core/single_type_kv_cache_manager.py:228-235`) | nothing freed per step: drafts, verify and draft-extend write one window, the length advances by the accept, and the next step overwrites the rest (`python/sglang/srt/speculative/eagle_worker_common.py:554`). The tail is freed at release | a length, as S2-lite's `rewind_nosync` (B2) |
| **the verify forward** | the unified prefill forward over 1 + k positions; FlashAttention's causal varlen call with the block table (`vllm/v1/attention/backends/flash_attn.py:1330-1479`) | `ForwardMode.TARGET_VERIFY`: at topk 1 on FA3, plain causal attention over the context and the drafts (`python/sglang/srt/layers/attention/flashattention_backend.py:987-1031`) | the paged FP8 **decode** kernel, one row per position, S2-lite's staggered lengths (B1) |
| **graphs** | FULL uniform-decode graphs with `uniform_token_count = 1 + k`; at batch 1 exactly 1 + k tokens, no padding (`vllm/v1/worker/gpu/cudagraph_utils.py:314-338`) | with speculation on, the target captures TARGET_VERIFY in place of DECODE at width 1 + k (`python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py:298-311`) | the server's decode buckets, rows sharing one slot (B1) |
| **the accept** | on the device, in Triton: accept while the draft equals the argmax, then the argmax; the bonus at the last row (`vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py:484-631`). No host sync on the step's path: the copy back runs on a side stream (`vllm/v1/worker/gpu/async_utils.py:115-174`) | on the device (`VerifyTreeGreedy`); accept lengths are copied back asynchronously and read one iteration later (`python/sglang/srt/managers/scheduler_components/batch_result_processor.py:748-818`) | on the device, then **one host read per step**: a cost both references avoid, measured in V1's loop term (B5) |
| **aux states** | default layers `(2, L/2, L − 3)` = (2, 24, 45) at L = 48, the residual stream entering the layer (`vllm/model_executor/models/interfaces.py:1580-1590, 1691-1712`) | the same (2, 24, 45) for Qwen3-MoE (`python/sglang/srt/models/qwen3_moe.py:1132-1147`) | SD1's (2, 24, 45), as measured |
| **the draft after the verify** | the drafter batch stays at the target's shape, "to avoid CPU-GPU synchronization", reusing its metadata; rejected rows are shifted out (`vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py:240-245, 710-789`) | draft-extend runs over the whole 1 + k window at a static shape and keeps the row at the accept (`python/sglang/srt/speculative/eagle_worker_v2.py:1062-1101`) | SGLang's form: draft-extend over all k + 1 verify rows, static, the chain from row a (B4) |
| **the draft's KV** | an extra layer in the same paged manager and block table (`vllm/model_executor/models/llama_eagle3.py:317-326`); rejected entries overwritten | the target's slot mapping, its own tensors; rejected entries overwritten | its own one-layer cache for the one speculating slot, rolled back by length |
| **equality with plain greedy** | not asserted. The EAGLE end-to-end test passes at `int(0.6 × N) + 1` of N exact output matches (`tests/v1/e2e/spec_decode/eagle/utils.py:127-135`); the FAQ names speculative batch expansion as a source of numerical drift | asserted only under `--enable-deterministic-inference` (Llama-3.1-8B, four prompts, `python/sglang/test/kits/spec_server_kits.py:131-189`); elsewhere thresholds, with a stated 0.5 log-prob tolerance because decode and rescoring "run different kernels / batch shapes" | not bitwise by construction; gated by quality at the verify shape (stage Q) |
| **MoE** | no MoE guidance; the head ships k = 3 | no MoE guidance in the docs. But the automatic default gives every MoE architecture it names (DeepSeek, gpt-oss, GLM-MoE and others) a 3-step chain with 4 verify tokens, where `LlamaForCausalLM` gets a 5-step, topk-4 tree with 8. `Qwen3MoeForCausalLM` falls to the same (3, 1, 4) (`python/sglang/srt/arg_groups/speculative_hook.py:1338-1371`) | the verify's distinct-expert cost is the term SD1 modelled. V measures k = 1–3, which includes the references' k = 3 |
| **turning it off** | a per-batch-size k schedule. At k = 0 the draft's prefill still runs, to keep its KV in step | `--speculative-adaptive`: an acceptance EMA per batch-size range, swapping pre-captured graph sets. At 0 steps, draft-extend keeps running | drops the draft state at the first batched step, for the request's life (the maintainer's exclusion). Keeping the draft in step, as both references do, is a later lane's |

**What SD2 takes from them:**
- rollback by length;
- the accept on the device;
- the auxiliary convention;
- a static-shape draft-extend;
- a quality gate in place of a bitwise one.

**Where SD2 departs, and why:**
- **The verify reads through the decode kernel and the decode graphs,** not a prefill-style varlen attention. That is
  the path e4b's FP8 pool and graphs already serve, and S2-lite proved it.
- **Phase 1 keeps one host read per step.** Removing it is the same move as P118's decode lookahead, and V prices it
  first.
- **Neither reference documents a measurement or a model of what a verify step costs an MoE target at batch 1.**
  SGLang's smaller default for MoE architectures is a setting, not a reading. That cost is SD2's question.

## What gets built (the code under test)

The build lands in reviewed implementation PRs after this registration merges. Everything is behind `E4B_PAGED_SPEC`,
default off. Amendment 1, before any read, pins their merge commits and carries the harness:
- `bench/sd2/`'s box, runner, driver and reducer, the reducer self-tested on every verdict;
- `staged.sha256`;
- the dry run.

**B1. The verify step is a decode bucket whose rows share one slot.** A verify of k + 1 rows runs as a batched decode
step of k + 1 rows, every row mapped to the speculating slot:
- **positions** base .. base + k, one per row;
- **reads** through `E4B_KV_STEP_SELECT`'s per-step selection (on by default since P111), whose lengths are prepared
  outside the graph. Row i reads base + i + 1: S2-lite's stagger, set on the host side of the replay;
- **writes** through the fused batch append, with each row at base + i. The append writes each row at its slot's current
  length. So rows 1..k run on k dedicated **alias slots**, appended to the pool like the scratch slots, whose
  block-table rows are copied from the speculating slot's (`Fp8PagedKV._bt_all`, one copy per step) and whose lengths
  are base + i. The fused append then writes into the speculating slot's own blocks at base + i, and step-select's
  per-step gather reads base + i + 1, with no kernel change.
  - The alternative, a per-row offset in grouped-nf4-gemm's append with its bitwise test against the per-row loop, is
    kept if aliasing fails review. The PR says which it took.

**Aliasing's four conditions** (the maintainer's, each with a CPU test):
1. **The alias slots sit outside `kv.scratch`, and that is asserted.** A padding row writes at its slot's position 0,
   which on an aliased table would be the speculating slot's first token. So a padding row never lands on an alias slot.
2. **The order of the length writes.** `graph_bucket_publish` adds 1 to every bound slot after the replay.
   - B2's rollback to base + a + 1 is the **last** length write of the step, after the publish.
   - The alias lengths are set again at every step.
   - A test holds the order.
3. **The sequence's end.** If base + k would pass the slot's last position or the request's `max_tokens`, k shrinks for
   that step, or the step runs at T == 1. Blocks are claimed to `blocks_per_seq` − 1 at the first decode, so a boundary
   costs no allocation. A test holds a verify that straddles a block boundary to writing into the right block.
4. **Bucket 3 is for the verify only.** Plain batched steps keep `bucket_for` over (1, 2, 4, 8, 16), so ON2's batched
   path is the shipped default's.

The MoE side is the batched path the shipped default already serves at B > 1: device grouping and K25 (P121's license).
The verify step replays the bucket graphs the server already captures, buckets 2 and 4 for k = 1 and 3. For k = 2 the
server adds a bucket 3: a padded fourth row would route through the MoE and add its experts to the verify's cost. No
new forward path is written.

**B2. Rollback is a length.** After the accept, the slot's lengths move to base + a + 1 on every pool layer: the
accepted a drafts plus the target's own token. This is `rewind_nosync`'s write with a device value, so no host read
is needed before the next step. Nothing is freed: a slot owns its blocks for its life (`_ensure_graph_ready`).

**B3. The auxiliary states.** Forward pre-hooks on layers 2, 24 and 45 (SD1's `AuxCapture`) copy each row's residual
stream into static buffers, inside the captured graphs and during prefill. Prefill writes the prompt's states, for the
draft's context; the prefill graph (`E4B_PAGED_PREFILL_GRAPH=auto`) captures the copy too, or the PR shows it cannot
and prefill runs eager under speculation.

**B4. The draft in the engine.** `engines/eagle3_draft.py` is SD1's `sd1_eagle3.py` arithmetic (vLLM's EAGLE-3
inference semantics) in the package:
- bf16 on the GPU, its own one-layer KV cache for the speculating slot (2 KB a position);
- the head checked against the pinned sha256 at load;
- the chain of k draft steps as one captured graph.

After each accept, its first forward is a draft-extend over all k + 1 verify rows at a static shape, SGLang's form. It
re-reads the positions from the target's own states and keeps the chain from row a. The draft cache's length then
moves to base + a + 1, so the rejected rows' entries are overwritten later. RoPE uses θ = 10,000, the head's own (the
target's is 10⁶), as SD1 ran it and measured τ inside the card's range. A test holds the in-engine chains to
`sd1_eagle3.chain_at` on the same inputs.

**B5. The loop and the scheduler.**
- **One host read per step:** the accept count and at most k + 1 tokens. The accept is computed on the device: the
  leading matches between the drafts and the verify's argmax, as `engines/speculative.py`'s strict rule.
- **`run_decode` may return several tokens for a request.** `ContinuousScheduler._emit` takes them in order, and stops at
  a stop id or at `max_tokens`. A token past the stop is dropped, and the slot is freed as today.
- **Speculation engages only while one request decodes alone** and no prefill is pending. A speculating request that
  becomes batched (a second request is admitted) drops its draft state and decodes at T == 1 for the rest of its life:
  the draft would lack the auxiliary states of its batched positions.

**B6. The knobs and the census.**
- `E4B_PAGED_SPEC` is `off` (the default, also when unset) or `eagle3`, with `E4B_PAGED_SPEC_HEAD` the head's directory.
- `E4B_PAGED_SPEC_K` is the fixed k, 1–3. There is no adaptive k.
- `/health` reports the speculative census: steps, drafted, accepted, τ_live, the verify bucket and its replays, and
  the number of requests that dropped to T == 1.
- **Off means the shipped default.** With `E4B_PAGED_SPEC` off nothing is installed: no hook, no draft, no buffer. If the
  append gains a per-row offset, its zero-offset form is bitwise its old form (a grouped-nf4-gemm test). E's OFF arm
  is therefore the shipped server at the launch commit.

**Not built (the maintainer's exclusions):** speculation for batched requests; an adaptive k; sampling, since the
server is greedy only; any change to a default. A default change would be its own later lane.

**Tests (CPU, CI).**
- **Stream identity.** A toy model whose arithmetic does not depend on the row count must emit, with speculation on,
  the stream it emits with it off, for k = 1–3. Drafts are forced right, wrong, and mixed, across stop ids and
  `max_tokens`.
- **Rollback.** Lengths after an accept of 0..k on every pool layer, with no host read.
- **The batching transition (the maintainer's requirement).** A speculating request becomes batched mid-flight. Its
  draft state is dropped, the census counts it, its lengths and positions are consistent, and its T == 1 stream after
  the transition is the stream a never-speculating run emits from the same state.
- **The draft.** The in-engine chains equal `sd1_eagle3.chain_at` (CPU, fp32) on fixed inputs.
- **Scheduling.** Engagement only at one decoder and no pending prefill; several tokens in one emit; a stop id mid-chunk.
- **The dry run** (SD1's pattern): the runner's own text in CI with every heavy step stubbed, which must reach success,
  plus two mutants that must fail.

**The CUDA smoke, before the build merges.** The build PRs change the serve path, and CPU review cannot see CUDA-only
behaviour. An RTX A2000 is sm_86 and cannot run the FP8 paged pool. So the reviewed build PRs are smoked together, at
their heads, on one short RTX 5090 proof (`sd2-prove-N`), before they merge. It runs:
- stage V's correctness gate, V0, with its three mutants (below), and no timing;
- the batching transition on CUDA;
- every census engaged.

The maintainer's conditions:
- **This registration merges first.** The merged-registration rule is about the registration, so a stacked-head proof
  does not break it.
- **One integration commit.** The proof runs one pushed commit, the build heads merged onto main. Its manifest pins
  that commit and each PR's head SHA.
- **The override is explicit.** The launcher's override for running unmerged build code is explicit, and the receipt
  records it.
- **Correctness only.** Its numbers are never quoted as speed.
- **Merge at the proven heads.** The build PRs merge only at the heads the proof ran. A later change to package code
  needs a new proof; a change to docs or tests alone does not.

## The run (`sd2-5090-N`): one RTX 5090, stages V, E and Q, in that order

**The target:** e4b and grouped-nf4-gemm at Amendment 1's pinned commits; `Qwen/Qwen3-30B-A3B` at `ad44e77`, its NF4
arena baked on the box; the head as SD1 pinned it. The server is the shipped default: `E4B_PAGED_MAX_SEQS=16`, buckets
1–16, decode graphs on, all-vram, every fusion knob and kernel route at its default.

**Workloads,** SD1's, at SD1's bytes: R (16 wikitext rows, 512 prompt tokens), C-think and C-nothink (16 UltraChat
prompts, `enable_thinking` on and off).

### Stage V: the verify step's cost (first, and it can refute the lane)

**V0, the correctness gate, before any timing.** It runs on the speculative build with speculation on, on R row 0 and on
one C-think row:
- **Capture, bitwise.** Each verify bucket's replay at k = 1, 2, 3 equals its padded eager step, logits bit for bit:
  the runner's standing oracle for a replay.
- **Addressing, against the sequential oracle.** S2-lite's construction, at 16 positions on each gate row:
  - k + 1 T == 1 steps, a rewind, then one verify step fed the oracle's tokens as its drafts;
  - then 4 T == 1 steps after the rollback.

  Argmax agreement with the oracle must be ≥ **0.90** over all verified rows, and over the continuations. A wrong
  stagger, length or position reads the wrong context and collapses agreement. Different arithmetic only moves
  near-ties: T > 1 runs K25 and the dense GEMMs at M = k + 1, where T == 1 runs the bandwidth GEMV. S2-lite and S3
  read 17 / 17 at K = 16. Agreement below 1 is reported.
  Beside agreement, each row reports the mean |Δ log p| of the oracle's token.
- **The draft.** The in-engine chains equal `sd1_eagle3.chain_at` on the gate's captured states at ≥ 99 % of drafted
  ids.
- **The batching transition** on CUDA: no fault, consistent lengths, the draft state dropped.

A failure is VOID, and no timing is read.

**The gate must show it can fail** (the maintainer's condition). Three addressing mutants run on the proof box, and
each must fail V0's addressing check:
- **(a)** the stagger one low, so row i reads base + i;
- **(b)** the alias append one position low;
- **(c)** the verify rows' RoPE positions shifted +1.

If any passes, the 0.90 gate is too weak, and Amendment 1 tightens it before the read. A logit-level check against the
batched arithmetic's floor is one option. (c) is the likeliest to slip, since a uniform shift moves attention only
slightly.

**V1, timed.** On a live slot after R row 0's prompt, at moving positions, each step a graph replay:
- the T == 1 decode step (bucket 1), the anchor, twice for an A/A;
- the verify step at k = 1, 2, 3;
- the draft chain at k = 1, 2, 3;
- the loop's own cost per step: the accept, the length write and the host read.

Each is the median of 64 replays, by CUDA events.

**The verify-cost reading.** Per k, c(k) = verify(k) + draft(k) + loop(k). The measured-cost speedup on workload w is
S_V(k, w) = τ_SD1(k, w) × anchor / c(k), with SD1's measured τ. **VERIFY_COST_REFUTES** if the best S_V over k is below
**1.00** on every workload.

**The stop rule (the maintainer's):** on VERIFY_COST_REFUTES, stage E still runs, as the direct check of the model, and
is reported, not ruled. Stage Q is skipped, since nothing ships.

### Stage E: end to end

Each arm is a fresh server process:

| arm | `E4B_PAGED_SPEC` | `E4B_PAGED_SPEC_K` |
|---|---|---|
| OFF | `off` | -- |
| ON1 | `eagle3` | 1 |
| ON2 | `eagle3` | 2 |

**Order:** OFF-a, ON1-a, ON2-a, ON2-b, ON1-b, OFF-b. A palindrome, so drift lands on every arm.

**Per workload,** each request runs alone on the 16-slot server, W1's shape. Each arm runs one untimed warm pass, then
3 timed passes at SHORT 32 and LONG new tokens (LONG = 160 on R and 256 on C, SD1's lengths). Every request runs to
its length (`ignore_eos`).
- **Decode throughput** is p37's slope between SHORT and LONG.
- **Ratios:** g_k(w) = mean of ON_k-a / OFF-a and ON_k-b / OFF-b, decode tok/s. The block interval is the pair.

**Engagement** (from `/health`'s census, per ON arm):
- every decode step of a lone request speculative, and the verify bucket replayed, never eager;
- τ_live and acceptance per workload, reported against SD1's.

**The identity pass** (untimed, LONG): each arm's tokens per row. ON against OFF agreement and the first step they part
are reported, never gated. They are not bitwise by construction (see V0).

**The tripwire** (reported): OFF's R row 0 against `p127-5090-1`'s W1 tokens (`bench/sd1/expect_w1.json`). A
difference names a default that changed between `7f044dd9` and the launch commit, not a fault of SD2's.

### Stage Q: quality at the verify shape

P115 Phase B's instrument (`p115_quality.measure_phase`, at its registered bytes), on the default server built eager as
P110 built it (V0 holds the replays to the eager step bitwise). It differs from P121's run in two ways: one window a
pass, and the ON phases' scored decode steps at the verify shape.
- **The texts:** wikitext-2 and c4val1, 48 windows each, 512 prompt tokens and 128 teacher-forced positions per window,
  one window a pass.
- **The phases:**
  - **R**: T == 1, bucket 1. Its fp32 log-probs are saved.
  - **The floor:** `rep` (R again), and `chunk` (prefill in 256-token pieces).
  - **`mutant_scale`**: P108's halved decode scale. It must fail.
  - **ON1 and ON2**: every scored position comes from a verify step of k + 1 rows, teacher-forced: the true next k tokens
    are the drafts, all accepted, so each step scores k + 1 positions.

**The bar,** P110's, as P121 applied it. On each text and for each k:
- mean d_ON ≤ B_floor + 0.01 nats, and
- mean |d_ON| ≤ 2 × max(S_floor, 0.005).

**Reported beside the bar:** a `w16` draw (16 windows a pass, the batched arithmetic the shipped default already
serves), KL, argmax agreement, max |d| and each text's perplexity move.

## The rule (`bench/sd2/sd2_reduce.py`, self-tested)

The first that applies is the verdict.

1. **VOID**, any of:
   - a record is missing;
   - another commit, model revision or head digest;
   - the server not the shipped default: `max_seqs` 16, its buckets (1, 2, 4, 8, 16, and 3 under k = 2) not all
     captured;
   - V0 failed;
   - an ON arm never speculated, or replayed its verify bucket eagerly;
   - **the mechanism check:** τ_live(k, w) below τ_SD1(k, w) − 0.20 on any arm and workload, the size of drop a stale
     auxiliary state or a wrong position gives;
   - Q's `mutant_scale` passing the bar, or Q's phases scoring different windows.
2. **VERIFY_COST_REFUTES** (stage V, above). E is reported beside it.
   - **The V_NOISY flag.** If V's two anchors differ by more than 3 %, the flag is raised and this rule cannot fire. The
     read goes on from rule 3, with Q run, because the stop rule applies only on VERIFY_COST_REFUTES.
   - **The conflict.** If this rule fires while E's g meets FASTER's speed bar (rule 5's), the read names the conflict:
     the model is in question, not E. Nothing is licensed, because Q did not run.
3. **NOISY:** OFF-b / OFF-a, ON1-b / ON1-a or ON2-b / ON2-a outside [0.97, 1.03] on any workload.
4. **QUALITY_FAIL:** neither ON1 nor ON2 passes the bar on both texts. A k that fails on either text cannot be
   licensed, whatever its speed.
5. **FASTER:** for some k that passed Q on both texts, g_k ≥ **1.05** on at least two of the three workloads, with both
   of that workload's pair ratios above 1.
6. **NOT_FASTER** otherwise.

**Reported beside the verdict:**
- every g with its pairs, and ms per emitted token;
- V's terms and S_V against SD1's modelled S, per k and workload: the model's error, measured;
- τ_live against τ_SD1;
- ON-against-OFF token agreement;
- every Q arm's statistics;
- peak allocated and reserved memory per arm, with ON − OFF.

Floats are summed with `math.fsum`.

## Predictions (registered before the build)

| | prediction | basis |
|---|---|---|
| Q1 | verify(k = 1) / anchor in [1.10, 1.50] | SD1's model gives 1.32. Consecutive tokens share experts (S2's 41.5 against ~78), which pulls it lower; the T > 1 path's fixed cost (S3) pulls it higher |
| Q2 | verify(k = 2) / anchor in [1.20, 1.80] | the model's 1.63, the same two pulls |
| Q3 | the draft at 0.20–0.60 ms per drafted token | about 0.42 GB read per token: the 64,000-row `lm_head`, the layer and `fc` |
| Q4 | V does not refute: the best S_V ≥ 1.00 on at least C-think | SD1's S 1.23 there, with room for the loop |
| Q5 | τ_live within ±0.10 of τ_SD1 at k = 1 on every workload | the same head, target and prompts; the streams differ only where T > 1 arithmetic moves an argmax |
| Q6 | Q passes at k = 1 and 2 on both texts | the verify arithmetic is the batched arithmetic P121 licensed at W16 |
| Q7 | g at the best k: C-think in [1.00, 1.25]; C-nothink in [0.98, 1.20]; R in [0.90, 1.10] | SD1's S less the loop's cost, which the model does not price |

**The verdict, as forecast:** FASTER about 45 %, NOT_FASTER about 35 %, VERIFY_COST_REFUTES about 15 %, anything else
about 5 %.

## Budget

- **The proof** (`sd2-prove-1`, the CUDA smoke): one RTX 5090 at ≤ $0.85/h, a guard of 0.75 h, about 62 GB of
  download. About $1.10, **ceiling $1.25** (the maintainer's).
- **The read** (`sd2-5090-N`): one RTX 5090 at ≤ $0.85/h, a guard of 1.75 h, the same download. About $2.20.

About $3.30 across the two, within the maintainer's tier (bus, 2026-10-10T06:55:22Z). Amendment 1 firms the read's
ceiling. Each launch waits on the maintainer's ACK and a relay on #1313.

## What this lane cannot say

- **Nothing about batch > 1.** Speculation runs only for a request decoding alone.
- **Nothing about sampling,** other families, other heads or other cards.
- **Nothing about an adaptive k,** or about a default. FASTER licenses an opt-in at the k that passed; a default is its
  own later lane.
- **Nothing beyond its texts and workloads.** Q's bar holds on wikitext-2 and c4val1 at the verify shape; E's speed holds
  on SD1's three workloads.

## The consequence

- **FASTER:** `E4B_PAGED_SPEC=eagle3` is documented as a licensed opt-in at the faster k, with a claims row for the
  measured g. The default stays off.
- **NOT_FASTER:** the build stays, off and documented as not faster. The measured terms and the model's error are the
  next lane's input.
- **VERIFY_COST_REFUTES:** the verify step's measured cost and E's direct check close EAGLE-3 at B = 1 for this
  model, card and stack. The build stays off.
- **QUALITY_FAIL:** nothing ships at the failing k. The arithmetic gap is reported.

## Amendment 1 (2026-10-10): the CUDA proof `sd2-prove-1` -- its target and its harness

Registered before the proof. The maintainer reviewed the build PRs and approved them for the stacked proof (bus,
2026-10-10T07:17-07:38Z). This amendment registers what the proof runs, on what, and how it is read. The read
(`sd2-5090-N`) is unchanged by it; its harness and the merged commits it pins are Amendment 2's.

**The target** (not on main, the maintainer's explicit override):
- e4b at the integration commit `539a2d2694096a81c6b272b335e26d818647cd95`. That is main `aa47af8b` with the build PRs
  at their reviewed heads, stacked:
  - #1553 `461272ee`, #1554 `5825c13d` and #1556 `f9c1f867` (merged into `sd2/stack` `5c11d58e`);
  - #1558 `4737cb55`;
  - #1559 `539a2d26`.
- grouped-nf4-gemm v0.45.0, `724ccc454f006c1a46836e434e997f31f293747f`, CI's pin. The build changes no kernel.
- `Qwen/Qwen3-30B-A3B` at `ad44e77` and the head as SD1 pinned it, its `config.json` fetched beside its weights.
- The server is the shipped default with `E4B_PAGED_SPEC=eagle3`, `E4B_PAGED_SPEC_K=3` and graphs on. Every other knob
  is unset, with `E4B_PAGED_MAX_SEQS=16` and `E4B_INT4_TILE_PROGRAMS=1` as SD1 ran it. k = 3 captures every verify
  bucket the read can use (2, 3, 4).

**The override is recorded.** The runner holds the integration commit as a constant, and the receipts carry it in
`summary.txt`'s `KNOBS e4b_target=` line. The relay on #1313 that precedes the launch names it, with each PR's head.

**The harness** is the launch commit, this amendment's merge, checked out by SHA beside the target and never installed:
- `bench/sd2/sd2_run.sh` (box) and `sd2_drive.sh` (controller), derived from SD1's by named substitution;
- `sd2_box.py --prove` and `sd2_reduce.py --prove`, each with a self-test;
- `staged.sha256`;
- `tests/test_sd2.py` and `tests/test_sd2_dryrun.py`. The dry run runs the runner's own text with every heavy step
  stubbed and must reach success. A misnamed function, a head digest that does not match, and a size check that does
  not follow the cache symlink must each fail it.

**What the proof runs, in order** (correctness only; nothing is timed, and nothing it prints is ever quoted as speed):
1. **The target's own GPU tests**, on the card that CI cannot provide: `tests/test_spec_decode_gpu.py` and the build's
   CPU suites with the decode-graph and step-select suites. None may skip for want of the card.
2. **`sd2_box.py --prove`:**
   - **the census:** buckets 1, 2, 3, 4, 8 and 16 and the post-verify graphs 2, 3 and 4 all captured; three hooks;
   - **capture, bitwise:** each verify bucket's replay against its padded eager step, logits bit for bit;
   - **V0 addressing:** S2-lite's construction at 16 positions on R row 0 and on C-think row 0, at k = 1, 2, 3, with
     each verify row's mean |Δ log p| of the oracle's token reported;
   - **the three addressing mutants** (the maintainer's): (a) the stagger one low, (b) the alias append one position
     low with the reads restored, and (c) the verify rows' RoPE positions shifted +1, each at 8 positions, k = 3;
   - **the draft:** the in-engine drafter against `sd1_eagle3.chain_at` on the states the served prefill captured, at 8
     truncation points of 16 R and 16 C-think prompts (768 drafted ids);
   - **the transition:** R row 1 speculates alone, and R row 2 is admitted mid-flight. One drop is counted, both
     requests finish at their lengths, the device lengths equal the host mirror after every plain step, and no state is
     left.

**The proof's verdict** (`sd2_reduce.py --prove`, self-tested on 17 cases). It is **PROVED** when every item holds:
- the census;
- the capture, bitwise;
- V0 addressing at ≥ 0.90 on the rows and on the continuations, for every (row, k);
- every mutant caught by V0's own rule: its row agreement OR its continuation agreement below 0.90. A RoPE shift writes
  rotated keys that the continuations read, so the continuations are where (c) most likely shows (the maintainer's);
- the draft at ≥ 0.99;
- the transition;
- the GPU tests.

Otherwise it is **FAILED**, with every failing item named. A mutant at or above 0.90 on both its rows and its
continuations is named `GATE_TOO_WEAK:<m>`.
Then, as registered, Amendment 2 tightens V0 before any read, for example with a logit-level check against the
batched arithmetic's floor.

**The budget.** One RTX 5090 at ≤ $0.85/h, a guard of 0.75 h, about 62 GB of download: about $1.10 expected, with a
ceiling of **$1.35**. That is the worst case at the policy caps (0.75 h × $0.85 + 62 GB × $0.011 = $1.32), which the
maintainer raised from $1.25 so that admission does not refuse an in-policy offer. The launch waits on the maintainer's
ACK and the relay on #1313.

**After PROVED:**
- The build PRs merge in order (1, 2, 3, 4, 5) at their proven heads; a stacked PR is retargeted to main as its base
  merges.
- A later change to package code needs a new proof, and a change to docs or tests alone does not.
- Amendment 2 then registers the read's harness (stages V, E and Q, and the rule above in `sd2_reduce.py`) and pins
  the merged commits.

## Amendment 1b (2026-10-10): the proof's time budget, after `sd2-prove-1`

**What happened.** `sd2-prove-1` (rented instance redacted-1534b1b3, **$0.046**, teardown complete) ended as **HARNESS_ERROR, rc
40**: STOP-2 before the fetch.
- **The box was healthy.** The tripwire passed, so the target imported with SD2's build (e4b 0.52.0 at `539a2d26`).
  All four self-tests passed.
- **The defect.** The runner kept SD1's fetch budget (2100 s plus the 600 s margin) under a 0.75 h guard, which the
  installs had already eaten into. This is P109's trap (`p109-prove-1`), and the review should have asked for the guard.

**The fix:**
- **Per-mode checks.** Every time-left check is a per-mode variable (`SD2_MODE`; `prove` only until Amendment 2).
  `tests/test_sd2.py` holds P109's rule: every check plus its 600 s margin fits its mode's guard after 15 min of install,
  and the checks use exactly those variables, in order. A second test walks a slow host through every check.
- **The guard, from the real steps.**

  | step | time |
  |---|---|
  | installs, clones, tripwire and self-tests | about 10 min |
  | the build's GPU tests | about 5 min |
  | the checkpoint fetch | 9 min on `sd1-5090-2`'s host, 28 min on `p127-prove-3`'s |
  | the head, the bake and the prompts | about 6 min |
  | the proof | about 10 min |

  - **At 1.0 h,** each check passes P109's per-check rule. But a 28-minute fetch puts the bake's check past the
    deadline, a STOP-2 after the download has been paid for.
  - **At 1.25 h,** every check passes on the slow host (`test_the_step_budget_fits_the_registered_guard`).

  So the guard of 1.25 h is SD1's. The ceiling is 1.25 h × $0.85 + 62 GB × $0.011 = $1.0625 + $0.682 = **$1.75**. The
  expected cost is unchanged, at about $1.10.
- **A short deadline refuses at once.** A launch whose deadline leaves less than the guard minus 15 min refuses before
  anything is installed (rc 17).
- **The GPU tests come first.** They need no checkpoint, so they now run before the 62 GB fetch. A failure stops the
  lane there (rc 24) with `gpu_tests.json` kept, and the proof is FAILED on `gpu_tests`.

**Unchanged:** the target `539a2d26` (the builds are untouched, so no re-proof question arises), every gate and its
rule. The next run is `sd2-prove-2`, and it launches on the maintainer's ACK and a new relay on #1313.

## Amendment 2 (2026-10-10): V0's addressing gate is a logit gate, after `sd2-prove-2`

**What happened.** `sd2-prove-2` (rented instance redacted-03030a30, **$0.66**, teardown complete) ran in full. Under Amendment 1's
rule its verdict is **FAILED** with one item, `GATE_TOO_WEAK:c`. The maintainer re-derived it with main's reducer and got
the box's verdict exactly. That verdict stands.
- **Every other item held:**
  - the GPU tests: 123 passed, none skipped;
  - the census;
  - the capture, bitwise at 2, 3 and 4 rows;
  - V0 addressing on the real build;
  - mutants (a) and (b);
  - the draft: 766 of 768;
  - the transition.
- **What failed was the gate's sensitivity, not the build.** Mutant (c), the RoPE shift, kept argmax agreement at
  0.94 on its rows and 0.91 on its continuations: the 0.90 agreement bar cannot see it. Its row 0's mean |Δ log p| was
  1.18 nats, against at most 0.037 anywhere on the real build.

**The tightened gate** (`sd2_reduce.py --rule a2`, now the default):
- **The logit gate decides.** V0 passes a (row, k) when the largest per-row mean |Δ log p| of the oracle's token (the
  verify step against the sequential T == 1 oracle) is at most **0.25 nats**. A mutant is caught when its largest
  exceeds 0.25, and is `GATE_TOO_WEAK` otherwise.
- **Argmax agreement is reported, no longer gated.** On chat the real build's continuations sat at 0.906 (C0, k = 3),
  where near-ties flip, so the agreement bar had no margin left.
- **The bound is calibrated on `sd2-prove-2`.** 0.25 is 6.8× the real build's largest value (0.037) and 4.7× below the
  smallest mutant maximum, (c)'s 1.18. Mutant (a)'s maximum is 2.79 and (b)'s 5.34.
- **The registered verdict stays reproducible.** `--rule a1` keeps Amendment 1's rule, so `sd2-prove-2` re-derives as
  registered: FAILED, `GATE_TOO_WEAK:c`. Under `a2` the same receipt reads PROVED. That is the calibration, not an
  out-of-sample test, and the self-test pins both.

**Out of sample: the read's V0 runs the mutants again.** Because the bound was calibrated on `sd2-prove-2`, the read's
stage V0 (Amendment 3's harness) runs the three addressing mutants on its own box, after the real build's V0 and before
any timing:
- each at 8 positions at k = 3, about a minute of the rental;
- each must exceed the bound;
- a mutant inside the bound makes the read **VOID** before anything is timed.

**A fresh proof: `sd2-prove-3`** (the maintainer's ruling). `sd2-prove-2`'s registered verdict is FAILED. Its
reading under `a2` is in-sample by construction, because the bound was calibrated on that same receipt. The merge
condition is PROVED under a rule fixed in advance, so it is registered here, before the run:
- **The target** is unchanged: the integration commit `539a2d26` and grouped-nf4-gemm v0.45.0.
- **The harness** is this amendment's merge commit. The runner and the box are unchanged, and the reducer it stages
  defaults to rule `a2`.
- **What runs** is everything Amendment 1 registered, mutants (a), (b) and (c) included, read by rule `a2`.
- **The guard and the ceiling** are Amendment 1b's: 1.25 h and $1.75. The expected cost is about $0.66.
- **The read-time recheck stays.** The read's V0 still re-runs the three mutants before any timing.

**What follows:**
- The build PRs merge, in order and at their proven heads, only after a PROVED from `sd2-prove-3` that the maintainer
  has re-derived.
- Amendment 3 then registers the read's harness (stages V, E and Q, the mutants in V0, and the rule above) and pins the
  merged commits. Amendment 1's text calls the read's harness "Amendment 2"; it is now Amendment 3.

## Amendment 3 (2026-10-10): the read `sd2-5090-N` -- its target, its harness and its budget

Registered before the read, after `sd2-prove-3` and the build merges. Amendment 1's text calls this the read's
"Amendment 2"; it is this one.

**The proof that licensed the merges.** `sd2-prove-3` (**$0.681**, teardown complete) ran Amendment 2's registration
and read **PROVED** under rule `a2`. The maintainer re-derived it with main's reducer and got the same verdict.
- The GPU tests: 123 passed, none skipped. The census held, and the capture was bitwise at 2, 3 and 4 rows.
- **The real build's largest per-row mean |Δ log p|** at k = 1, 2, 3:
  - R0: 0.0029, 0.0065 and 0.0054;
  - C0: 0.0265, 0.0331 and 0.0369.
- **The mutants' maxima:** (a) 2.79, (b) 4.94, (c) 1.18.
- The draft: 766 of 768. The transition was clean.
- **Its numbers equal `sd2-prove-2`'s bit for bit, on another host.** The kernels are deterministic across hosts. That
  shows reproducibility, not out-of-sample evidence about the 0.25 bound, because the rows are the calibration's. So the
  read's V0 runs on rows outside calibration (below).

The proof's three runs cost $1.387 in all ($0.046 + $0.66 + $0.681).

**The target** (merged main, not the proven `539a2d26`):
- e4b at `88ae1cfd8fbe3477189f5a42d8448f395e974345`: main at #1559's merge, after the five build PRs merged in order at their proven heads (#1553,
  #1554, #1556, #1558, #1559). The 17 files the builds touch are byte-identical there to the proven `539a2d26`; #1558
  and #1559 were retargeted by merging main into them, never rebased;
- grouped-nf4-gemm v0.45.0 `724ccc45`, the model at `ad44e77`, and the head as pinned, all unchanged;
- the server: the shipped default as in Amendment 1, with `E4B_PAGED_MAX_SEQS=16` and `E4B_INT4_TILE_PROGRAMS=1`, and
  speculation per stage.

**The package-diff audit** (the maintainer's addition, P129 Amendment 4's pattern). `bench/sd2/audit_read.tsv` lists
every `experts4bit_qlora` file that differs between `539a2d26` and the target, each with the reason it is off the SD2
serve path. `sd2_audit.py` refuses a launch (rc 31 on the box, 78 in the driver) on a changed file that is not listed,
or on a listed file that no longer differs. It runs in the driver before anything is staged, and again on the box's own
clone, which keeps `git diff --stat` in `audit.json`.

| file | the change | why it is off the SD2 serve path |
|---|---|---|
| `__init__.py` | the version, 0.52.0 → 0.53.0 | metadata |
| `arch/topology.py` | a `fused_qkv_numel` field, counted in `describe_moe` | the server calls `describe_moe` only for `E4B_PAGED_MAX_SEQS=auto`, and the read pins 16. `routed_top_k`, which it does call, is unchanged |
| `engines/dense_offload.py` | the kept-small branch stores a `Params4bit` as `.to()` returns it (#1575) | the server never calls `enable_dense_offload`; the module is imported with the package |
| `engines/fast.py` | the fused q/k/v training projection on by default in `enable_fast_train` / `disable_fast_train` | training only. The module is imported with the package, but the server calls neither function |
| `engines/pack_manifest.py` | a rank-0 payload flattened before its byte view (#1572) | reached only from `int4_experts` / `int4_attn_calib`, behind `E4B_SERVE_EXP_INT4` / `E4B_SERVE_ATTN_INT4_CALIB`, which the runner unsets; it is imported lazily, so `modules_loaded` shows it absent |
| `engines/train_qkv_fuse.py` | the fused q/k/v training projection | imported only by the training paths above and by `recipe`'s estimates, none of which the server runs |
| `recipe.py` | training memory-estimate terms | `serve_recipe` imports only `Footprint`, `FootprintItem`, `QLoRASetup`, `_module_bytes` and `_stack_modules`, all unchanged |

The audit argues; the box re-proves. Stage 0 (the target's GPU tests) and V0 run on the real target, and every stage's
record lists the package modules its process loaded (`modules_loaded`).

**The harness** is this amendment's merge commit, checked out by SHA beside the target and never installed:
- `sd2_run.sh` in `SD2_MODE=read`;
- `sd2_drive.sh`, where the run id names the mode: `sd2-prove-N` is the proof and `sd2-5090-N` the read;
- `sd2_box.py --read-v` / `--read-e ARM` / `--read-q`, and `sd2_reduce.py --gate-v` / `--read`;
- `sd2_audit.py` and `audit_read.tsv`;
- P115 Phase B's `p115_quality.py`, with P110's, P108's and P97's boxes at their registered bytes;
- SD1's `expect_w1.json`;
- `staged.sha256` over all sixteen pieces.

**What the read runs, in order.** Each stage is its own process and builds the shipped server from the environment
(`PagedServeConfig.from_env()` + `build_engine`).
0. **The audit, then the target's GPU tests** (Amendment 1's suites). A failure stops the lane before the fetch.
1. **Stage V** (k = 3, graphs on).
   - **V0,** on rows outside calibration (the maintainer's ruling):
     - capture bitwise on R1;
     - the logit gate (rule `a2`) on R1..R3 and C-think C1..C3 at k = 1, 2, 3, 16 positions each;
     - mutants (a), (b) and (c) on R1 and on C1, 8 positions at k = 3, each of the six above the bound;
     - the draft on R4..R15 and C4..C15, 576 drafted ids;
     - the transition, R1 alone and then R2 admitted.

     V0 is written to `v.json` and judged on the box before any timing. **A failure stops the stage**: no V1, no E,
     no Q, and the read is VOID.
   - **V1,** on R row 0's live slot at moving positions, with 8 warm-up steps and the median of 64:
     - the anchor, the T == 1 step's wall including its host read. It is measured twice, before and after the k terms,
       so the A/A brackets them;
     - per k, a drafter and spec decoder of its own on the same head weights:
       - verify(k), by CUDA events around the verify bucket's replay;
       - post(k), by CUDA events around the post-verify graph (the accept, the length, the last token, and the draft's
         extend and chain);
       - full(k), the whole speculative step's wall including its one host read;
       - loop(k) = full(k) − verify(k) − post(k).

     **c(k) = full(k)**, so S_V(k, w) = τ_SD1(k, w) × anchor / full(k), where the anchor is the A/A's mean. The PREREG's
     "by CUDA events" is kept for the device terms. The anchor and the whole step are walls, because each includes the
     host read that a real step pays.
2. **The gate** (`sd2_reduce.py --gate-v`):
   - VOID: V0 failed or V1 is missing. Stop.
   - E_ONLY: VERIFY_COST_REFUTES without V_NOISY. This is the stop rule: E runs and Q is skipped.
   - ALL otherwise.
3. **Stage E,** as registered: OFF-a, ON1-a, ON2-a, ON2-b, ON1-b, OFF-b, each a fresh process. For each workload, all 16
   rows run one request at a time; one warm pass at SHORT, then three rounds of SHORT and LONG. Decode tok/s is P109's
   slope.
   - **The identity tokens are the timed LONG passes' own.** These are the same greedy streams, and whether all three
     rounds agree is recorded. This replaces the separate untimed pass and saves one LONG pass per workload.
   - **Engagement,** per ON arm and workload, from the census and the bucket counters:
     - every verify bucket replayed, never eager;
     - no post-verify step eager and no batched drop;
     - T == 1 steps no more than the end-of-budget drops.
4. **Stage Q,** as registered, built eager with spec off:
   - P115 Phase B's `measure_phase` at its bytes: R, rep, chunk and mutant_scale, wikitext-2 and c4val1, **48 windows
     each**, 512 + 128, one window a pass;
   - then **ON1 and ON2,** scored against R's saved log-probs on the same windows and positions. Each window gets a
     fresh runner of P110's construction (padded eager buckets, device grouping) with k alias slots. It prefills the
     prompt, then runs teacher-forced verify steps through the runner's own `_spec_verify`, fed the true tokens, every
     row accepted, the length moving k + 1 a step.
     - **Every step feeds k + 1 rows.** The last step pads past the window's end with its last token and discards those
       rows, which are causal after every kept row. So every scored position after the prompt is a (k + 1)-row verify.
     - **A CPU test checks the construction first** (the maintainer's condition): on a causal toy target whose
       arithmetic is row-count independent, the pass equals a T == 1 teacher-forced pass, and its two mutants (rows
       reading one short; steps fed one token late) do not.
   - **The w16 draw** (reported): R at 16 windows a pass.
5. **The verdict** (`sd2_reduce.py --read`). The registered rule, unchanged, first that applies: VOID,
   VERIFY_COST_REFUTES (the V_NOISY flag, the conflict clause), NOISY, QUALITY_FAIL, FASTER, NOT_FASTER.
   - It is self-tested on every verdict and every VOID item.
   - Q's statistics are P115's (a test pins them).
   - τ_SD1 and SD1's modelled S are `sd1-5090-2`'s receipt (a test pins them).
   - VOID also covers another commit, revision or head digest in any stage's record.

**The budget** (the maintainer's ruling, after the receipts below corrected an 18-minute estimate for Q):

| step | slow host | source |
|---|---|---|
| installs, clones, the audit, tripwire, self-tests | 10 min | Amendment 1b |
| the GPU tests | 5 min | about 1 min on `sd2-prove-3` |
| the checkpoint and the head | 30 min | `p127-prove-3`'s 28-minute fetch |
| the bake and the prompts | 4 min | |
| stage V | 10 min | |
| stage E, six arms | 30 min | `p127-5090-1`: a 31 s load, 4.4 ms a token at W1; about 38k tokens an arm |
| stage Q | about 100 min | one eager window-pass is 12.6 s (`p115d-5090-1`: 147.5 s for 12 windows; `p121-5090-1`: 151.2 s). Four OFF arms × 96 windows is 81 min; ON1 + ON2 add about 17 |

- **The guard of 3.5 h** (12600 s) holds every check on that host. `test_the_reads_step_budget_fits_its_guard` walks
  it, and Q still starts with about 6 min to spare.
- **The time-left checks:**
  - `NEED_V` 900 s, `NEED_E` 600 s an arm, `NEED_Q` 6300 s;
  - each fits P109's per-check rule under the read's own guard (`test_every_time_left_check_fits_its_own_guard`).
- **The cost:** a ceiling of 3.5 h × $0.85 + 62 GB × $0.011 = **$3.66**, about $3.0 expected. The read was registered at
  1.75 h and about $2.20. Q at one window a pass is what grew; its sample of 48 windows per text is kept.
- **The launch** waits on the maintainer's ACK and a relay on #1313.

## Amendment 4 (2026-10-10): a key-row position gate in V0, after `sd2-5090-1`

Registered before `sd2-prove-4`. The maintainer ruled on it before any code (option B).

**What happened.** `sd2-5090-1` (**$0.566**, teardown complete) read **VOID**, and the maintainer re-derived it from the
receipts with main's reducer.
- **Every build item held:**
  - the audit (7 files);
  - the GPU tests (123 passed, none skipped);
  - the capture, bitwise;
  - the draft (574 of 576);
  - the transition.
- **On rows outside calibration** the real build stayed at or below 0.083 nats of mean |Δ log p| (R3, k = 3), and
  mutants (a) and (b) read 2.0 to 11.5.
- **Mutant (c), the verify rows' RoPE positions +1,** read 0.161 on R1 and 0.064 on C1. Both are inside the 0.25
  bound, so V0 failed closed with `GATE_TOO_WEAK:c_R1` and `GATE_TOO_WEAK:c_C1`. No timing was read.

**The finding.** A logit-level gate on short verify rows cannot see a uniform RoPE position shift out of sample:
- The shift moves both the queries and the keys the verify rows write, so the relative positions among the verify rows
  are preserved. Each row's distance to the prefix moves by one position, and attention to distant context barely
  notices.
- On C1 the mutant sat below the real build's own largest value on another row, so no logit bound on these rows
  separates the two.
- Calibration's 1.18 on R0 was a property of that row.

**The key-row gate** (added; the logit gate keeps its 0.25 bound and rule a2 is unchanged). Inside S2-lite's
construction, at each position and for each verify row i:
- the keys the T == 1 oracle wrote at positions base .. base + k are read from the pool (`Fp8PagedKV`'s reference
  dequant) **before** the rewind, and the keys the verify step wrote at the same positions are read after it;
- for every pool layer and KV head, both are reduced to **RoPE pair 0**, z = x[0] + i·x[D/2] (rotate-half). Pair 0 turns
  **θ₀ = 1 rad per position at any base** (base⁰ = 1). The box records the model's first rotary frequency, and rule a3
  requires it to be exactly 1;
- the statistic is the rotation **φ = arg(z_verify · conj(z_oracle))**, compared as a rotation over the pair, not
  elementwise;
- a cell is **informative** when |z_oracle| ≥ 2⁻⁷ × the larger amax of the two scale groups holding the pair. Cells
  below that are counted and left out;
- the gate reads the **max |φ|** over positions, rows, heads and layers (informative cells). Layer 0 and each layer's
  maximum are reported beside it, with the radial drift ||z_v| / |z_o| − 1|.

**The threshold, derived** (written out before the proof, as the maintainer asked):
- **Under (c),** the verify writes the key at position p rotated by (p + 1)θ: z_v = e^{i}·(z_o + δ), so φ_c = 1 rad up
  to the same perturbation δ as the real build. |e^{i} − 1| = 0.959.
- **Under the real build,** z_v = z_o + δ, with two sources for δ:
  - **the inputs' drift ε:** the verify step's pre-quantization key against the T == 1 key at the same position, as a
    fraction of |z|;
  - **the two FP8 roundings.** The pool scales keys per (token, head, 32-wide group), amax / 448, e4m3. e4m3 keeps 3
    mantissa bits. A GEMM-order difference that flips one rounding moves an element by up to **one ulp, 2⁻³ of it**
    (not half an ulp), so δ ≤ 2⁻³·|z| from the payload.
  - In a cell e4m3 keeps subnormal, the absolute step is 2⁻⁹ of the group scale. The informative floor holds that
    term to 2⁻⁹ × (1/448) × 2⁷ ≈ 0.0006 ≤ 2⁻¹⁰ of |z|.
  - So |δ| ≤ (ε + 2⁻³ + 2⁻¹⁰)·|z_o|, and **|φ_real| ≤ arcsin(ε + 2⁻³ + 2⁻¹⁰)**, while **|φ_c − 1| ≤ the same**.
- **The boundary is 0.5 rad,** the midpoint between "the key is at its position" (0) and "one position off" (1). It is
  not fitted.
- **Both sides hold whenever ε + 2⁻³ + 2⁻¹⁰ ≤ sin 0.5,** that is, **ε ≤ 0.353**.
- **At layer 0 the margin is analytic.** Both paths feed the same token's embedding, so ε is only the k_proj GEMM order
  (M = k + 1 against the M = 1 GEMV), k_norm and the bf16 casts: at most about three bf16 ulps, ε₀ ≤ 2⁻⁶. Then
  |φ_real| ≤ arcsin(2⁻⁶ + 2⁻³ + 2⁻¹⁰) = **0.142 rad**, and (c) reads at least **0.858 rad**. The margins are 3.5× below
  the boundary and 1.7× above it. Because (c) shifts every layer's positions, layer 0 alone catches it.
- **At depth the margin is NOT analytic, and that is said before the proof.** ε grows with the hidden-state drift that
  T > 1 arithmetic accumulates through the layers. Its only bound is the logit gate's indirect one (≤ 0.083 nats on the
  fresh rows). The gate still takes the max over every layer, as the maintainer asked, so a deep layer whose ε passed
  0.353 would fail the real build. That would be a VOID, not a retune. `sd2-prove-4` measures the per-layer maxima and
  the drift and reports them before the read.
- **A CPU test checks the derivation with real e4m3** (`tests/test_sd2_krot.py`). Rotate-half keys at Qwen3's base are
  quantized as the pool quantizes them, and the test asserts:
  - the real build's φ ≤ the bound, and (c)'s |φ − 1| ≤ the bound, at ε = 0, 2⁻⁷, 0.05 and 0.3;
  - the boundary separates them at each of these;
  - a reversed shift reads −1 rad, and uninformative cells are left out.

  Measured there at ε = 2⁻⁷: the real build at most 0.092 rad against its bound of 0.134; (c) at least 0.924.

**Rule a3** (`sd2_reduce.py`, now the default for `--prove`, `--gate-v` and `--read`):
- a (row, k) passes when its logit max is ≤ 0.25 **and** its key-row max is < 0.5 rad over at least one informative
  cell;
- a mutant is caught when its logit max is > 0.25 **or** its key-row max is ≥ 0.5 rad;
- every record must carry its key rows, and the census must show θ₀ = 1.

`--rule a2` and `--rule a1` keep the earlier rules, so every earlier receipt re-derives as registered. The self-test
pins `sd2-5090-1`'s own V0: under a2 it is `GATE_TOO_WEAK:c_R1, c_C1`, and under a3 it fails for want of its key rows.

**`sd2-prove-4`** (the maintainer's conditions):
- **The target:** the proof's, `539a2d26`, the integration commit Amendment 1 registered. The 17 files the builds
  touch are byte-identical there and at the read's target `88ae1cfd`.
- **The harness:** this amendment's merge commit. The runner is unchanged, and the box and the reducer add the key rows
  and rule a3.
- **What it must show,** on the calibration rows (R0, C0):
  - the real build under both gates at k = 1, 2, 3;
  - every mutant, (a), (b) and (c), failing at least one;
  - the key-row values reported for every record.

  Its logit numbers should reproduce `sd2-prove-3`'s bit for bit (deterministic kernels).
- **The budget:** Amendment 1b's, a 1.25 h guard and a ceiling of **$1.75**, with about $0.7 expected.
- **The order:** prove-4, then the maintainer's re-derivation and ACK, then **`sd2-5090-2`**. That is Amendment 3's
  read, unchanged: target `88ae1cfd`, the same audit, V0 on fresh rows, now under rule a3, and a ceiling of $3.66.
  Each launch needs the maintainer's ACK. Rentals today run one lane at a time, SD2 first.

**Predictions** (registered before `sd2-prove-4`):
- the real build's key-row max at layer 0 ≤ 0.142 rad on every (row, k) (the bound), and ≤ 0.25 rad at any layer;
- (c) ≥ 0.858 rad at layer 0 (the bound);
- (b) above the boundary, since its rows write one position low;
- (a) inside it at layer 0, since its keys are written right and its fault is on the read side, and caught by the
  logits as before.

**Unchanged:** the logit gate and its 0.25 bound, every other V0 item, the read's stages, its rule, its target, its
audit and its budget.

## Amendment 5 (2026-10-10): the key-row gate at layer 0, after `sd2-prove-4`

The maintainer ruled on this amendment before any code (option B).

**What happened.** `sd2-prove-4` (**$0.784**, teardown complete) read **FAILED** under rule a3. The maintainer
re-derived it from the receipts with main's reducer. The failing items are `addressing:R0_k1` .. `C0_k3`: all six
real-build records fail the key-row gate, and every one of them is inside the logit gate.
- **At layer 0 the gate came out exactly as Amendment 4 derived it:**
  - the real build at most **0.00093** rad (bound 0.142);
  - (c) at **1.058** (bound ≥ 0.858);
  - (b) at 3.07;
  - (a) at 0.0, since its fault is on the read side, and the logits catch it.
- **At depth the real build's stored keys move away from the T == 1 keys.** The per-layer maxima climb from about 0 at
  layer 0, through 0.1–0.5 rad mid-stack, to spikes near π, with a radial drift of up to 6.9.
  - The informative floor (2⁻⁷ × amax) admitted about 99 % of cells. So a per-layer maximum is set by a few
    small-magnitude cells, where the arithmetic difference T > 1 accumulates becomes a large relative error.
  - Amendment 4 registered that the margin "is NOT analytic" at depth. That caveat came true, and its prediction
    (≤ 0.25 rad at any layer) missed.
- **Everything else held:**
  - the GPU tests (123 passed, none skipped), the census and the capture;
  - the draft (766 of 768) and the transition.
- **The logit numbers reproduce `sd2-prove-3`'s bit for bit** on the same host in 11 of 12 records. That
  covers the six real-build records, (a), (c), the capture, the draft and the transition, so the key capture leaves the
  real verify unchanged.
  - **A note on (b):** it differs between the two runs (row-0 mean |Δ log p| 2.41 → 1.00). It writes each verify row one
    position low, so its rows read stale or unwritten key memory, and the new key reads perturb that state. (b) is still
    caught by both gates.

**The change, stated plainly as post hoc.** It is prompted by Amendment 4's own registered caveat, and it is made after
seeing `sd2-prove-4`'s result:
- **The key-row gate reads layer 0 only.**
  - Layer 0 is where its derivation is analytic: both paths feed the same token's embedding.
  - A position error enters every layer's write, layer 0 included, so layer 0 catches (c) by construction.
- **The bound stays 0.5 rad.**
- **The logit gate is unchanged.** (a), a read-side fault, stays its job.
- **Depth is reported and never gated:**
  - the per-layer maxima;
  - the cell quantiles (p50, p90, p99 and the max), overall and per layer;
  - the same statistics at higher magnitude floors, 2⁻⁵ and 2⁻³ × amax. These separate small-cell noise from
    disagreement in large cells. If large cells at depth ever rotate a lot, the read says so.
- **Nothing is fitted.** The real build's median-of-layer-maxima at depth (0.23–0.59) is far from the mutants'
  (2.2–3.0), but that distribution is not turned into a threshold after seeing it.

**Rule a4** (`sd2_reduce.py`, now the default for `--prove`, `--gate-v` and `--read`):
- a (row, k) passes when its logit max is ≤ 0.25 and its layer-0 key-row max is < 0.5 rad;
- a mutant is caught when its logit max is > 0.25 or its layer-0 key-row max is ≥ 0.5 rad;
- the derivation is checked on both sides, as the maintainer set it for the read's out-of-sample test:
  - a real (row, k) whose layer-0 max exceeds **0.142** fails `derivation:<key>`;
  - a shift mutant (c) whose layer-0 max is below **0.858** fails `derivation:<key>`;
- every record must carry its key rows, and the census must show θ₀ = 1;
- rules a3, a2 and a1 stay, so every earlier receipt re-derives as registered;
- the self-test pins `sd2-prove-4`'s own receipt: PROVED under a4, and FAILED under a3 with exactly the six addressing
  items.

**No `sd2-prove-5`** (the maintainer's ruling). The layer-0 values were registered predictions and landed exactly. Same-host
reproduction is bit for bit, so a new proof on R0 and C0 would add nothing in sample.

**The out-of-sample test is `sd2-5090-2`.** It is Amendment 3's read, unchanged, at target `88ae1cfd` with the same audit.
Its V0 runs on fresh rows under rule a4 and fails closed before any timing. It must show:
- (c) at or above 0.858 rad at layer 0 on R1 and on C1;
- the real build at or below 0.142 rad at layer 0 on every (row, k).

The ceiling is $3.66. The read needs the maintainer's separate ACK after this amendment merges, and it takes the rental
slot after P130's proof. SD2's total so far is $2.737.

## Amendment 5b (2026-10-10, operational): canary for E/Q, fail-soft reporting offline, V re-joined

This amendment changes neither the rule nor any verdict input. The maintainer ruled on it under the project's operating
guidance, which sets out two classes of check and the two-strikes rule.

**What happened.** `sd2-5090-2` (**$0.713**, teardown complete) ended as **HARNESS_ERROR, rc 23**.
- **The crash.** A reporting-only diagnostic, the depth quantiles Amendment 5 added to V0, mixed a host and a device
  tensor. V0 crashed after its capture check, so no V0 verdict was read and nothing was timed.
- **Everything before it held:** the audit, the self-tests, the GPU tests (123 passed), the fetch, the head, the bake
  and the prompts.
- **The fix (#1599)** computes on the host. It was checked at $0 on the project A2000, where the same file with the fix
  reverted reproduced the paid error.

**Two strikes, root causes.** SD2's last two reads produced no verdict, so renting stopped until this simplification was
ruled on. The root causes are kept apart:
- `sd2-5090-1` VOID was **science**: the logit gate cannot see a uniform RoPE shift out of sample, which Amendments 4
  and 5 answered.
- `sd2-prove-4` FAILED was **science and design**: Amendment 4's registered "not analytic at depth" caveat came true.
- `sd2-5090-2` was **fragility**: a reporting diagnostic ran inside a strict stage and had never seen a CUDA tensor.

**The design, simplified.** It is a net deletion, with no new guard.
1. **Depth reporting leaves V0.**
   - V0 computes only its strict values: per (row, k), the logit max, the layer-0 key-row max and the informative counts.
   - The raw pair-0 tensors (angle, the informative mask, radial drift and relative magnitude; [L, rows, H], float16
     and bool, a few MB) are saved beside the record as `v_angles.pt`.
   - The reducer computes the depth report from that file offline, after the run: per-layer maxima, the radial drift,
     and at the 2⁻⁷, 2⁻⁵ and 2⁻³ × amax floors the cells and [p50, p90, p99, max], overall and per layer. It is
     fail-soft, never a verdict input, and needs torch only to read the file. A re-derivation without torch reproduces
     the verdict and marks the depth report unavailable.
2. **V0 and V1 stay in one process,** as Amendment 3 registered. There is no V1 canary: V1 is short and runs right after
   V0.
3. **The canary covers the two long paths.** Once stage V passes, one E arm (ON2: 2 rows per workload, SHORT 4 and
   LONG 8, one round) and, when Q will run, one Q window (16 positions) each run once in their own process. Their
   records are discarded. A canary that fails stops the lane with rc 26, before E's arms and Q.
4. **Fail-soft reporting.** Every other reporting-only value goes through `soft()`, which records
   `{"report_unavailable": "<error>"}` on an error:
   - E's identity tokens, its LONG-rep agreement, memory and modules;
   - Q's w16 draw, its ON graph statistics, memory and modules;
   - in the reducer: the identity, the tripwire, ms per token, the τ_live report, the model error and the memory.

   The w16 windows check applies only when the draw is present.
5. **Rule a3 (every layer) retires** to a re-derivation branch: it re-derives `sd2-prove-4` (FAILED) and nothing else.

**Unchanged and strict:**
- the audit;
- V0: rule a2's logits, a4's layer-0 key rows, and both derivation checks (the real build ≤ 0.142 rad, the shift
  mutant ≥ 0.858);
- the gate and its stop rule;
- E's rates, census and bucket counters;
- Q's per-window statistics and windows;
- the verdict.

**The paid sequence:** the audit, the GPU tests, the fetch, the bake and the prompts; then V (V0, then V1); the gate;
the canary (E, and Q when Q will run); E's six arms; Q; and the verdict, with the depth report computed last.

**The budget: a guard of 3.75 h (13500 s) and a ceiling of $3.87,** that is 3.75 h × $0.85 + 62 GB × $0.011. The slow-host
walk:
- V (V0 and V1) at 5 min (`sd2-5090-1` ran V0, build included, in under 2);
- the canary at 5 min (two builds, tiny work, Q's datasets fetched once);
- each E arm at 5 min;
- Q at its 6300 s need.

Q starts with about 21 min to spare. At 3.5 h it would be 6 min, too thin for a host a few percent slow. The time-left
checks are `NEED_V` 900 s, `NEED_CANARY` 600 s, `NEED_E` 600 s an arm, and `NEED_Q` 6300 s. SD2's maximum is $3.450 +
$3.87 = $7.32, under the tier.

**The shakedown before paying.** The final box and reducer bytes run on the project A2000 first:
- the box's self-test, including the layer-0 summary, the raw tensors and the offline depth report from CUDA tensors;
- the reducer's self-test.

Then the read reruns as `sd2-5090-3` on the maintainer's ACK.

2026-12-18: infrastructure detail (hosting provider, machine ids) removed from this public copy; the record is kept privately.
