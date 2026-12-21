# MRP: on Qwen3-30B-A3B with a quarter of each layer's experts in host memory, does staging the prefill's DRAM experts through one bounded pinned slot, and copying them while the resident experts compute, shorten the time to the first token? (registered before any run)

Registered 2026-12-20 against experts4bit-qlora `88e2d62677b6e16b2f2967730edf5e20f733f179` (`main`, after LIN's results,
#2254; its package tree `7d4379a916d31797d58f73e5c00b138d503358a3`). The change under test is DRAM staging
(`engines/dram_staging.py`, #2314), which is not on `main` at this commit: it is `feat/mixed-residency-staging`
`52281870f2bc551c1b482a9be4cd65e782b9c60f` (five commits on that `main`; its package tree
`38b158a972dcd2d2c6982ec18da8c70c769a6b50`), pull request #2315. grouped-nf4-gemm is pinned at
`5216f9fb2b9ebf3d0d26c0e5ed2151172e7dad5d` (0.52.0, the latest release, which `pip install -U` gives the change's users;
e4b's CI installs 0.51.0, `30adb1bf`; 0.52.0 adds the tile memo keyed per device and stream and bypassed under capture,
the fix of grouped-nf4-gemm#602 by #603 and #604, a ColdTier counter change (#590, a tier this lane builds but never
reads), a training backward change (#594, not on this path) and a claims-register change (#589)) and is not changed.

- **Lane: MRP** (mixed-residency prefill), named at registration. It has no P-number.
- **Issue: #2314.** It is the work item, and it authorizes no run. A run needs an owner line on the issue that names the
  box class and a spend ceiling.
- **One feature, one pull request** (AGENTS.md section 10): the change, this registration, its amendments, the kit, the
  receipts and the results, in #2315. The launch commit is the head of `registration/mrp` (this registration, then the
  change merged in, then the kit) with current `main` merged in; its package tree is the change's on that `main`.
- This text is frozen at the commit that adds it, which is pushed alone on `registration/mrp` (branched from the `main`
  above) before the change is merged into the lane head, before any kit and before any MRP measurement. A change after it
  is a dated amendment in a sibling file, pushed alone, written before the run it affects.
- No default moves on this lane.

## Why

The hybrid tier (`engines/hybrid.py`, `_HybridTier`) keeps some of a layer's experts on the GPU (the VRAM tier) and some in
pageable host memory (the DRAM tier, `d_gu_p`, `d_gu_a`, `d_dn_p`, `d_dn_a`). A prefill chunk computes the DRAM experts on
the GPU (`prefill_gpu_only`, which the paged runner turns on for prefill): at `main`, `_dram_on_gpu` gathers the routed
experts out of the host stacks into fresh pageable tensors and copies them to fresh device tensors, once per layer per
chunk, after the layer's resident experts have run. A copy out of pageable memory is a synchronous copy through the
driver's bounce buffer, and nothing overlaps it.

**The change** (#2314, two steps, both opt-in through `enable_dram_staging(model, mode, allocate=)`):
- **`serial`**: one pinned host slot and one device slot per stack geometry, sized for the most DRAM experts any of its
  layers can route, reused for every layer and chunk. The cold rows are indexed and the routed DRAM experts gathered into
  the pinned slot before the resident experts are dispatched (a `_cold_early` hook in both forward bodies); the copy runs
  on the compute stream after the resident work; the fp32 absmax crosses as it is and is cast on the device (the stock
  route's `.to(device, dtype)` rounds the same way, to nearest even). Two events guard the slots.
- **`early`**: the same, with the copy issued on a side stream right after the gather, before the resident experts are
  dispatched, so it runs while they compute; the compute stream waits for it only at the cold kernel. The side stream
  only copies.

Both read the same bytes, run the same kernel on the same rows in the same order and cast the absmax with the same
rounding, so the output is bitwise the stock route's (`tests/test_dram_staging.py` pins it on the CPU, with a stand-in
kernel). An exploratory
run before this registration motivated the change; nothing below depends on it, and its numbers are not cited.

## The question

On Qwen3-30B-A3B (bf16 activations, the full 48-layer network with attention, the KV cache and greedy output), with every
layer's 128 experts placed 96 in VRAM and 32 in DRAM by a fixed seeded draw, NF4 from an arena baked on the box, the DRAM
experts computed on the GPU at every call, on one RTX 5090, take three arms in each of two blocks:

| arm | staging |
|---|---|
| `stock` | none (`disable_dram_staging`) |
| `serial` | `enable_dram_staging(model, "serial", allocate=True)` |
| `early` | `enable_dram_staging(model, "early", allocate=True)` |

The blocks: **D0**, the dispatch diet off (`dispatch_diet=False`, the tier the paged server builds), and **D1**, the diet
on. The wall is the time to the first token of one request (below).

- **Q1 (the lane's test):** in D0, is the first token faster with `early` than with `serial`, at 2,048 tokens?
- **Q2:** in D0, is the first token faster with `serial` than with `stock`, at 2,048 tokens?
- **Q1d, Q2d:** the same two questions in D1.
- **Identity and memory:** are the outputs the same bits in every arm, and does staging cost no more device memory than
  its slot?
- **REPORTING:** every other pair and case, the staging counters, the slots' bytes, the host.

What is not asked: other models, cards or placements; decode speed; a server switch for staging (none exists at the
change); a default; the paged server's own prefill path; quality against the bf16 checkpoint.

## The host

The box refuses, before anything is installed: with **rc 15** unless the one visible card is an RTX 5090 at compute
capability 12.0; with **rc 18** under NVIDIA driver 570 or when CUDA cannot initialise; with **rc 16** under **48 GiB** of
the smaller of `MemTotal` and the cgroup's `memory.max`; with **rc 13** under **120 GB** free disk under `/root` (the
61.1 GB checkpoint, the 16.3 GB arena, the install); with **rc 41** when the time left before the box's deadline is under
the fit need (Guard fit, the cross-lane rules: `FIT = 3,600 s`, 150 %, so `FIT_NEED = 5,400 s`; the 2 h guard leaves
1,800 s, at least the 540 s boot slack). The run stages no credentials (the model is not gated: the command sets
`HF_TOKEN_FILE=/dev/null`). Any host the launcher offers that meets the floors, the card and the spend ceiling may run a
box. The host's CPU (`bench/common/host_facts.py`'s `cpu_loop_mops()`, the largest of three), core count, PCIe link and
memory, and torch's intra-op thread count (`torch.get_num_threads()`), are recorded, not floors.

**The environment:** `HF_HUB_DISABLE_XET=1`, `TOKENIZERS_PARALLELISM=false` and `CUBLAS_WORKSPACE_CONFIG=:4096:8` in the box
process's starting environment; `PYTORCH_CUDA_ALLOC_CONF`, `OMP_NUM_THREADS` and `MKL_NUM_THREADS` unset (the allocator's and
torch's defaults, as the paged server runs unless its operator sets them).

## What is measured (`bench/mrp/`)

1. **The stack** (below), installed and checked against its pins (rc 9 otherwise, rc 28 for torch), with
   `experts4bit_qlora.engines.hybrid.hybrid_available()` true (the native CPU kernels built), before anything is fetched.
   Any environment variable named `E4B_*`, `GNF4_*` or `NF4_QLORA_*`, or `TRITON_INTERPRET`, other than the launcher's
   `E4B_SHA` and `GNF4_SHA`, refuses with rc 9: every lever is at its default.
2. **The premise:** the change's and its neighbours' tests at the launch commit, `tests/test_dram_staging.py`,
   `tests/test_dispatch_diet.py` and `tests/test_serve_hybrid_compose.py`, every item passing and none skipped (rc 25
   otherwise): **58** items at the change's head; the kit pins the count at the launch commit.
3. **The model:** Qwen/Qwen3-30B-A3B at the pinned revision, fetched; its NF4 arena baked on the box with
   grouped-nf4-gemm's `nvme_bake_nf4.bake_nf4` (rc 10 for the fetch, 12 for the bake); loaded with
   `load_moe_4bit_streaming(snapshot, "cuda", torch.bfloat16, r=8, alpha=16, quant_type="nf4", arena=arena)`, `eval()`,
   `config.use_cache = True`. The arena index's sha256 is recorded.
4. **The placement:** `random.Random(12192026)`; for layer 0 to 47 in order, `hot = set(rng.sample(range(128), 96))`, the
   other 32 in DRAM, nothing in NVMe (manifest schema `e4b-placement/1`, its sha256 recorded). `enable_hybrid_tier(model,
   arena, manifest, hot_rows=64, threads=4, pool=False, dispatch_diet=False, collapse_resident=True)` must return 48;
   then every layer's `prefill_gpu_only(True)`, for the whole run (decode calls too). The binding checks, each a VOID if it
   fails: `len(target_modules(model))` tiers (48), each with 96 hot and 32 DRAM experts covering all 128, `h_gu_p` on the
   card, `d_gu_p` on the host, no gpt-oss biases, the amortization instrument off, no prefetch.
5. **Arm switching** (outside every wall): before a request the box sets `dispatch_diet` on every tier to the block's
   value, then calls `disable_dram_staging(model)` for `stock`, or `enable_dram_staging(model, mode, allocate=True)` for a
   staged arm, which must return `len(target_modules(model))` layers and 1 stage, with its `device_bytes` recorded. The
   binding checks, each a VOID if it fails, before every request: every tier's `dispatch_diet` is the block's and its
   `_gpu_only` is True; after a disable, no tier holds `_cold_early` and `dram_staging_stats` counts 0 stages; after an
   enable, 1 stage, allocated. After every request: in D1 every tier's `_row_index` cache holds `(chunk length, 8,
   device)` for each of its chunks (the diet ran); in D0 no tier's cache gained a key (the baseline body ran).
6. **The prompts:** deterministic English, generated by the box from `random.Random(410 + text)`: an instruction line,
   then 160 dated records of a crew's action at a named station with two readings each, and more records in the same way
   until the tokens reach the case's length; tokenized without special tokens and cut to the case's length (the token
   ids' sha256 recorded). The cases:

   | case | tokens | chunks | text |
   |---|---|---|---|
   | `A` | 2,048 | one | 0 |
   | `B` | 2,048 | one | 1 |
   | `C` | 512 | one | 0 |
   | `D` | 4,096 | one | 0 |
   | `E` | 2,305 | 2,048 then 257 | 0 |

7. **One request** (the wall): token ids on the device; `torch.cuda.synchronize()`, the allocator's peak reset, then a
   `perf_counter_ns` start; a fresh KV cache; each chunk's `model(input_ids=chunk, past_key_values=cache, use_cache=True,
   logits_to_keep=1)` under `torch.inference_mode()`; the last logits' argmax read to the host; a synchronize and the
   stop. The wall covers the cache's creation and every chunk's full-model forward; it excludes the load, tokenizing and
   any decode. Recorded per request: the wall (ms), the allocated peak, the first token, the sha256 of the last logits'
   bytes, and the change of `dram_staging_stats` across it.
8. **Validation** (before the timed rounds, untimed, all under `torch.inference_mode()`), per case, block D0 then D1, per
   arm in the order `stock`, `serial`, `early`: one request with a forward pre-hook (`with_kwargs`) on each of the
   `target_modules` (the patched expert modules, whose forward receives the routing `top_k_index`) recording its routing,
   then three greedy decode steps on the cache. Recorded: the routing's sha256 and per-call DRAM counts, the four logits'
   sha256 and the four tokens, per chunk whether every layer routed to both tiers, and the staging counters' change over
   the whole validation (prefill and decode calls). The pre-hooks come off before the timed rounds.
9. **The timed rounds:** per case, in the order `A`, `B`, `C`, `D`, `E`, **12 rounds**. Round `r` runs block D0 then D1
   when `r + floor(r / 6)` is even, D1 then D0 when it is odd. Inside a block the arms run in the order of row `r mod 6`
   of these six:

   | row | order |
   |---|---|
   | 0 | `stock`, `serial`, `early` |
   | 1 | `stock`, `early`, `serial` |
   | 2 | `serial`, `stock`, `early` |
   | 3 | `serial`, `early`, `stock` |
   | 4 | `early`, `stock`, `serial` |
   | 5 | `early`, `serial`, `stock` |

   So per case each arm takes each position in its block four times, twice in each half (rounds 0 to 5 and 6 to 11), and
   each row runs once with D0 first and once with D1 first. 360 timed requests in all. Each timed request's first token
   and last-logits sha256 are compared with its case's and block's `stock` validation.
9a. **The profiled pass (REPORTING; after the timed rounds, untimed):** case `A`, D0, one request per arm in the order
   `stock`, `serial`, `early`, each under `torch.profiler` with CUDA activity. From each: every host-to-device `Memcpy`
   record (bytes, stream, device time), the side stream's copies' time and how much of it overlaps a kernel on the
   compute stream, every host-to-device copy under 1 MiB on the compute stream with its wait (its device start minus the
   end of the runtime call with the same correlation id), and the host time of each staged gather (a `perf_counter_ns`
   pair around `DramStage.gather`). The trace is parsed in the box and deleted; a profiler or trace that raises is
   recorded and changes nothing above.
9b. **Out of memory:** the box stops at the first out-of-memory error (a device `torch.OutOfMemoryError`, or a
   `RuntimeError` from a pinned host allocation) at an enable or in a request, records where, and writes what it has.
10. **The host's record:** the host facts above, `/proc/self/status` (VmHWM, RssAnon, RssFile, RssShmem) after the load
    and at the end, `nvidia-smi`'s card, driver and PCIe link, the CUDA, torch, transformers and bitsandbytes versions.

## The rule (`bench/mrp/mrp_reduce.py`)

`calls(case, block, arm)` is the number of (layer, prefill chunk) calls with at least one DRAM-routed row in that arm's
own validation routing for the case and block; `vcalls(case, block, arm)` the same over the validation's prefill and
decode calls.

**1. Out of memory decides first** (9b stops the box there, so a run with one is always incomplete):
**REFUSED_MEMORY** for an out-of-memory error at a staged arm's enable or in its request, in a case and block where every
`stock` request before it ran without one; **VOID** for one in a `stock` request.

**2. VOID, the whole reading** (STRICT), for a run without an out-of-memory error: a pin or the premise failed after the
box started; a binding check (section 4 or 5) failed; any other raise in validation or the timed rounds; a request's
staging counters wrong: in `stock`, staging detached (no stage); in a staged arm, `staged = gathered =
calls(case, block, arm)` (a timed request) or `vcalls(case, block, arm)` (a validation), `copies = 4 x staged`, every
stand-down count 0, and `early` equal to `staged` in `early` and 0 in `serial`; or fewer than 12 rounds of a case. A
staged timed request whose counters are wrong AND whose P1 terms (its first token or last-logits sha256) also fail is not
a VOID: it is scored under P1, as a FALSIFIED identity (its routing moved with its output).

**HARNESS_ERROR** is the launcher's outcome for a run without the reducer's verdict file. Otherwise the reading is
**VALID**.

**The paired ratio.** For a case, a block and two arms `X`, `Y`: `R(X / Y) = median over the 12 rounds of
wall_X(r) / wall_Y(r)`, the two requests of round `r` in the same block. **The self-pair** of an arm in a case and block is
`median(walls of rounds 6 to 11) / median(walls of rounds 0 to 5)`.

## Predictions (written before any data)

A self-pair band's half-width is at most half its bar's distance from 1, so an arm that drifts by the band cannot by
itself carry a ratio across the bar.

**Q1, the overlap (STRICT; the lane's test).** Read only on a VALID reading, in D0, over cases `A` and `B`:
- **the self-pairs first:** `serial`'s and `early`'s in both cases inside **[0.98, 1.02]**; outside, **UNTESTED
  (self-pairs)**;
- then `g_c = R(serial / early)` for each case `c`: **LICENSED** iff `min(g_A, g_B) >= 1.05`; **SLOWER** iff
  `max(g_A, g_B) <= 0.98`; **NO_GAIN** otherwise.

**Q2, the staging (STRICT).** The same in D0 with `s_c = R(stock / serial)`, the self-pairs of `stock` and `serial` inside
**[0.95, 1.05]**: **LICENSED** iff `min(s_A, s_B) >= 1.10`; **SLOWER** iff `max(s_A, s_B) <= 0.98`; **NO_GAIN** otherwise.

**Q1d and Q2d (STRICT):** Q1 and Q2 with their bars and bands, in D1. They are scored and reported; they gate no
consequence below.

**P1, identity (STRICT).** Read on a VALID reading. First the stock route against itself: if any `stock` timed request's
first token or last-logits sha256 differs from its case's and block's `stock` validation, **UNTESTED (stock not
reproducible)**. Otherwise **HELD** iff in each block and case every staged arm's validation routing, four logits' sha256
and four tokens equal that block's `stock`, and every staged timed request's first token and last-logits sha256 equal
its case's and block's `stock` validation; **FALSIFIED** otherwise. The claim is byte equality, by construction: the
same bytes, kernel, rows, row order and absmax rounding.

**P1d (REPORTING):** D1's `stock` validation against D0's, case by case (the dispatch diet's own registered claim,
bit-identical outputs; not this lane's change).

**P3, memory (STRICT).** Per case and block: the largest allocated peak over the timed requests of `serial`, and that of
`early`, each at most the largest of `stock`'s plus the stage's `device_bytes` and 16 MiB (16,777,216 B). **HELD** iff
all hold; **FALSIFIED** otherwise.

**REPORTING:**
- every case's and block's `R` for each pair (`stock / serial`, `serial / early`, `stock / early`), each arm's median,
  minimum and maximum wall and self-pair, and the medians' ratio beside the paired one;
- cases `C`, `D` and `E` throughout (read, not scored), and the block order's effect (D0-first against D1-first rounds);
- the staging counters per arm (copies, bytes, experts), the slots' bytes, the share of routed assignments that went to
  DRAM, and whether every layer routed to both tiers in every chunk;
- the allocated peaks per arm, RSS after the load and at the end;
- the host: the CPU loop, cores, the card's PCIe link, the versions.

**What the author expects, before the run.** The stock route's copy out of pageable memory runs at a fraction of the
link's pinned rate and serialises behind the resident work, so `serial` should be clearly faster than `stock`; `early`
should hide most of the copy behind the resident experts, a smaller gain on top. Two risks for Q1: on an RTX 5090 a small
pinned upload on the compute stream issued behind a large side-stream copy can wait for all of it (BIX's results on
`main`, `bench/bix/RESULTS-bix.md`), and the resident experts' grouped GEMM makes such uploads right after the early copy
is issued; and in every arm the host gather runs while the GPU idles, which `early` does not hide. The profiled pass
(9a) reports both. The diet changes host-side index work, not the copies, so D1 should read like D0.

| outcome | probability |
|---|---|
| Q1 LICENSED / NO_GAIN / SLOWER / UNTESTED or VOID | 60 % / 22 % / 3 % / 15 % |
| Q2 LICENSED / NO_GAIN / SLOWER / UNTESTED or VOID | 70 % / 12 % / 3 % / 15 % |
| Q1d, Q2d LICENSED | 55 %, 65 % |
| P1 HELD | 92 % |
| P3 HELD | 90 % |

| verdict | licenses | does not license |
|---|---|---|
| reading VOID | nothing; a spare id may be used | any Q, P1, P3 |
| HARNESS_ERROR (the launcher's) | nothing; a spare id may be used | anything |
| a host refusal (rc 15, 16, 18, 13) or rc 41 | nothing: the box did not start the measurement | anything but the refusal |
| REFUSED_MEMORY | the finding that the staged slots do not fit beside this placement on this card | any Q |
| Q1 LICENSED | "`early` shortens the time to the first token over `serial` by g as measured, on Qwen3-30B-A3B at 2,048 tokens with this placement, on this host (its CPU and link stated)" | other placements, models, hosts; a default; a server switch |
| Q1 NO_GAIN | the note that the overlap's gain on this host was under 1.05 | that it helps nowhere |
| Q1 SLOWER | a finding: issuing the copy early slows the first token on this host | |
| Q2 LICENSED | "`serial` staging shortens the time to the first token over the stock route by s as measured", with the same scope | the same |
| Q2 NO_GAIN, SLOWER | as Q1's rows, for the staging | |
| Q1d, Q2d | as Q1 and Q2, with the dispatch diet on | |
| Q UNTESTED (self-pairs) | nothing about that question's speed; a spare id may be used | |
| P1 HELD | "both staging modes give the stock route's bits on this model, placement and card, over these 240 staged requests and 20 staged validations" | other placements or cards |
| P1 FALSIFIED | the finding that a staging mode changes the output; the change does not merge as is | |
| P1 UNTESTED (stock not reproducible) | the finding that the stock route itself is not reproducible request to request on this card; nothing about staging's identity | that staging is byte-equal |
| the profiled pass | a description of the copies' overlap and the uploads' waits on this host, for reading Q1 beside it | a cause of any Q |
| P3 HELD, FALSIFIED | the slots' device cost against the stock route, as measured | |

## Consequence, registered now

- **Q1 and Q2 LICENSED with P1 and P3 HELD:** a RESULTS file in #2315; the module's docstring may cite it. **No claim row
  and no default change** from one host and one placement: a claim row needs a second host's reading, by amendment. The
  pull request then merges with both modes opt-in. A server switch for staging is a separate issue, which must first add
  the slots to the paged server's footprint estimate.
- **Q2 LICENSED, Q1 NO_GAIN or SLOWER:** a RESULTS note; `serial` stays, and `early` stays opt-in only if a reviewer
  judges it worth keeping, else it leaves the pull request by amendment.
- **Q2 NO_GAIN or SLOWER:** a RESULTS note and an issue on where the stock route's time goes; the change merges only if a
  reviewer judges it worth keeping opt-in.
- **P3 FALSIFIED** (with any Q): the change merges opt-in only with the measured device cost stated in the module's
  docstring beside the slot's own bytes, and a server switch must price that cost.
- **P1 FALSIFIED:** a re-run on a spare id first; if it repeats, the change does not merge until it is explained.
- **P1 UNTESTED (stock not reproducible):** identity is not shown: an issue on the stock route's reproducibility, and a
  re-run on a spare id before any merge; Q1 and Q2 stand as read.
- **VOID, REFUSED_MEMORY, HARNESS_ERROR, or a Q UNTESTED (self-pairs) for Q1 or Q2:** a spare id.

## Runs, cost and the guards (the cross-lane rules, `bench/common/README.md`)

1. **The launch commit and the stack.** The launch commit is the head of `registration/mrp` with `main` merged in. The
   stack is that commit's e4b (its package tree the change's on `main`), grouped-nf4-gemm
   `5216f9fb2b9ebf3d0d26c0e5ed2151172e7dad5d`, torch 2.8.0+cu128 (the image's), transformers 5.18.0, bitsandbytes 0.50.2,
   `huggingface_hub>=0.23,<2`, `fastapi>=0.110` (the premise's `tests/test_serve_hybrid_compose.py` needs it), pytest, and
   Qwen/Qwen3-30B-A3B @ `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`. A box launched from a
   later head than an earlier box first gets a pre-run note on #2314 listing every change to the measured path since. If
   another package change lands on `main` after a box runs and before #2315 merges, the lane's spare re-runs on the new
   `main` (AGENTS.md section 10).
2. **Run ids:** reading ids `mrp-5090-1` to `mrp-5090-3`, and retry ids `mrp-5090-r1` to `mrp-5090-r8` for a box after one
   that was created but did not start. A refusal at create uses no id. Ids are labels, not budget.
3. **Outcome classes** as in the cross-lane rules: refused at create (no id, nothing spent); NOT_RUN; refused before the
   install (the floors: rc 15, 16, 18, 13, and the guard fit, rc 41: a single rc 41 is no strike, two consecutive rc 41
   are one); started.
4. **The cap, the stop and the worst.** At most **2** boxes start. **Two strikes** stop the lane (a started box that was
   not read). Each box's worst case is at most **3.40 USD** (the 2 h cap at 1.05 USD per hour and the 65 GB download at
   0.02 USD per GB); a box that does not start costs at most **0.20 USD**. So the lane's worst is 2 x 3.40 + 9 x 0.20 =
   **8.60 USD**, within the **10 USD** the owner line is asked for; the owner line sets the ceiling.
5. **Time.** The wallclock cap is **2 h**; expected about 50 minutes, an estimate (the install and premise, the 61.1 GB
   fetch, the bake, the load, 30 validations, 360 timed requests with the arm switching between them, the profiled pass).
6. **Pins at the frozen commit, once closed:** the lane's tests read its pins at its frozen commit once it records its
   verdict.
7. **Every reducer gate fails closed:** a missing, `None` or empty input reads VOID or UNTESTED, never a pass; each gate has
   a self-test with its evidence removed.
8. **A fetch never imports links:** the kit fetches through tc1_drive's `rsync -az --no-links`. Every large file (the
   checkpoint, the arena) lives outside the directory the driver copies back.

- **Box:** one RTX 5090 at compute capability 12.0, meeting the floors above, under the owner line's spend ceiling.
- **Before any box:** the kit's CPU tests (a rehearsal of the real box script and reducer on a tiny model), an independent
  review of the change and the kit, and the launcher's `--validate` on each filled manifest.
