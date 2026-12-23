# Serving over HTTP (Docker)

*(Moved out of the top-level README for length; linked from it.)* [← back to README](../README.md)

`experts4bit_qlora.serve` wraps the inference path in a FastAPI app so the fine-tune can be
shared by other services instead of each caller paying its own model load — built for a small
GPU that has other tenants. With `OFFLOAD_EXPERTS=1` (the serve default) the OLMoE endpoint
idles at **~1.7 GB GPU**; requests are batch-1 and queue behind a single GPU worker (the offload
residency machinery is deliberately single-flight), so this is an *availability* deployment, not
a throughput one.

**Posture — read before exposing it.** This is a localhost tool for the machine's owner, not a
hardened multi-tenant server. As of 0.6.3 it binds to `127.0.0.1` by default; bind beyond
localhost only on networks you trust (`E4B_HOST=0.0.0.0`), and set `E4B_TOKEN` when you do — then
the generation routes require `Authorization: Bearer <token>` (`/health` stays open for monitors).

```bash
pip install "experts4bit-qlora[serve]"
E4B_ADAPTERS="alpaca=./out/adapter_best.pt" python -m experts4bit_qlora.serve   # 127.0.0.1:8777
# LAN + auth: E4B_HOST=0.0.0.0 E4B_TOKEN=$(openssl rand -hex 16) python -m experts4bit_qlora.serve
```

**Many fine-tunes, one base.** Every adapter in `E4B_ADAPTERS` (plus `base`, the un-tuned model)
is served concurrently over the same NF4 base: adapters live in pinned CPU RAM and hot-swap over
the live LoRA parameters per request (~tens of ms against a multi-second generation), validated
at startup against the model's LoRA key-set — so N fine-tunes cost the VRAM of one. All adapters
must share the server's `R`/`ALPHA` (R is checked structurally; ALPHA is invisible in a `.pt`).
An adapter whose run also trained the router (an `adapter_best.extra.pt` beside it) is refused: the
server swaps LoRA tensors only, and the LoRA part alone is not the model that was evaluated.

- `POST /generate` — `{prompt, adapter?, max_new_tokens?, temperature?, top_p?,
  repetition_penalty?, stream?, seed?}` → `{text, adapter, tokens, tok_per_s, swap_ms, stopped}`,
  or SSE token events with `stream: true`.
- `GET /health` — status, adapters, queue depth, GPU memory; never blocks behind a generation.
- `POST /v1/completions` + `GET /v1/models` — OpenAI-compatible (`model` selects the adapter).
  Deliberately no `/v1/chat/completions`: OLMoE has no chat template; send Alpaca-format prompts
  (`### Instruction:\n...\n\n### Response:\n`).

Guardrails: `E4B_QUEUE_MAX` waiting requests (then 503 + Retry-After), `E4B_MAX_INPUT_TOKENS`
(413), `E4B_MAX_NEW_TOKENS` clamp, `E4B_REQUEST_TIMEOUT_S` (partial text, `stopped: "timeout"`).
The allocator cache is released to the driver between requests (`E4B_EMPTY_CACHE=1`) so bursty
GPU neighbors can use the headroom.

[`deploy/`](../deploy/) has the Dockerfile + compose file (CUDA 12.4 runtime base, the pinned stack
the A2000 numbers were measured with).

**The Python inside the image must be a real 3.11, not Ubuntu's.** Ubuntu 22.04's
`python3.11` apt package is 3.11.0rc1 (Aug 2022), which predates
`sys.get_int_max_str_digits` — torch 2.6's dynamo polyfills decorate it at import, so the
first `import torch._dynamo` (reached through `transformers.integrations.moe` when loading
any MoE model) half-registers, fails, and every later import dies with the misleading
`Duplicate dispatch rule for <built-in function intern>` while the serve healthcheck keeps
passing. The Dockerfile installs 3.11 from deadsnakes and asserts the fixed interpreter at
build time; if you build your own image, keep both.

One deployment note worth setting: the
container should carry `ulimits: memlock: -1`. On the A2000 stack above, a slow offloaded
decode was seen without it; that card is a correctness-only testbed, so the reading is not
quoted as a speed.

**Correction (2026-07-28): the stated *cause* was wrong.** That note used to say the pinned-RAM
homes "silently fall back to pageable" without the rlimit. They do not — `pin_memory()` /
`cudaHostAlloc` is **not** gated by `RLIMIT_MEMLOCK`. Measured on a rented A6000 whose
memlock was capped at **8 MiB soft and hard**: a **15 GiB** pinned arena allocated fine and moved
at 18.7 GB/s (pinned-class H2D). The rlimit gates `cudaHostRegister` (locking pages you already
own), which this path never calls. The slowdown on that host is **not attributed** — set the
ulimit as cheap insurance, and do not use it to explain a slow path without checking
`tensor.is_pinned()` first.

Bind note (0.6.3+): the compose sets `E4B_HOST=0.0.0.0` **inside** the container (a
container-loopback bind is unreachable through the port map — the container's network namespace
is the isolation boundary) and publishes on the **host loopback** (`127.0.0.1:8777:8777`) by
default. To reach it from the LAN, widen the host publish to `8777:8777` and set `E4B_TOKEN`.

## Continuous-batching server (opt-in, v1)

`experts4bit_qlora.serve_paged` is a second, separate server: an OpenAI-compatible `/v1/completions`
(and `/v1/chat/completions` when the tokenizer has a chat template) over the **continuous-batching
engine** -- `ContinuousScheduler` driving `PagedModelRunner` over the FP8 paged KV -- rather than
over HF `generate`. It exists so that request-level serving benchmarks (TTFT, inter-token latency
and throughput under Poisson arrivals, as `vllm bench serve` and `sglang.bench_serving` drive them)
can be run against e4b exactly as they are run against vLLM, SGLang and llama.cpp. **It is the
server the serving campaign benchmarks against**; it is not the shared-GPU availability deployment
above. It serves at most ONE trained adapter, merged at load (`E4B_PAGED_ADAPTER=<dir>`, from 0.57.0): it verifies the
adapter directory before it reads any weight, merges the attention LoRA into the bf16 projections so the adapter adds
no per-token work, and refuses to start, naming each reason, rather than serve the base model in its place. Expert LoRA
is refused for now; [`ADAPTER_PORTABILITY.md`](ADAPTER_PORTABILITY.md) states which pairings are exact.

```bash
pip install "experts4bit-qlora[serve,fast]"
E4B_PAGED_MODEL=Qwen/Qwen3-30B-A3B E4B_PAGED_ARENA=/arenas/qwen3-30b.nf4 E4B_PAGED_CALIB=/calib/placement.json \
  python -m experts4bit_qlora.serve_paged          # 127.0.0.1:8778; /health says "loading" until the stack is built
```

The served stack is the harness's stack, built in the harness's order (`bench/p39/step_decomp.py`,
`bench/p44/serve_stack.build_served_model`): NF4 through the arena, placement solved then every expert
in VRAM (`E4B_PAGED_PLACEMENT=all-vram`, the point every certified serving number was measured at),
the hybrid tier, then the int4 levers read from the **same environment names the lane hook uses**
(`E4B_SERVE_EXP_INT4`, `E4B_SERVE_ATTN_INT4`, `E4B_SERVE_ATTN_INT4_CALIB`, ...), amortisation off,
the paged attention, and the fusions at one assembly point as the harness: `fuse_qkv`
(`E4B_PAGED_FUSE_QKV=1`), which applies the env-gated folds (`E4B_FUSE_T1_GLUE`, `E4B_FUSE_T1_GLUE_R2`,
`E4B_FUSE_ROUTER_EPI`) itself -- the registered B=1 fused stack is `--fuse-qkv` with those flags set -- or,
without it, the three folds called directly. Unset, the four knobs resolve per family at startup: `auto` on
`qwen3_moe` (lane P115 Phase D's SANE read at T == 1, #1379) and on Qwen3.5/3.6-MoE (`qwen3_5_moe_text`, lane FAM's
quality and speed reads, #1362; only the router epilogue engages there) and on Mixtral (`mixtral`, FAM's quality read
and P135's speed read, #1732; the three glue folds engage, no fused q/k/v), and `0` elsewhere, gpt-oss and Granite-MoE
included (FAM read both FAIL); `/health` reports each knob's resolution and its source. Explicit `auto` is structural and quality-licensed only on that list: elsewhere it logs one
warning naming the read the family lacks or failed. `0` on a knob is the way back. A set lever that patches nothing
refuses at startup, and
`GET /health` reports the census (int4 expert layers, int4 attention projections, modules each fusion
patched, decode-graph status per bucket) so a reader can tell which stack answered. Its `prefill_routes` block
reports the prefill routes as the forward resolves them, read at each request: `int4_prefill` (`E4B_INT4_PREFILL`
resolved, `auto` -> `k19` or `loop`), `int4_prefill_above_256_rows` (with `device_grouping` on, `k19` only under
`k19`, else `mtile`), `prefill_attn` (`E4B_PAGED_PREFILL_ATTN` resolved), and the raw `*_env` values. A harness
should record that block, not the box's environment.

Those resolved names describe an int4-b32 store and a layer without sinks or a sliding window. They do not say what a
given model ran. On gpt-oss they read `k19` and `flash` while no call takes either: its MXFP4 store serves rows up to
256 through K21 and rows above through the kept NF4 stacks (`E4B_INT4_KEEP_NF4=1`), and every gpt-oss layer has sinks,
so it keeps the explicit mask. **`prefill_routes.seen` is what ran.**
- `seen.moe` counts each expert-GEMM call's route and row class, for example `mxfp4_k21|le256` or
  `nf4_mtile_captured|gt256`.
- `seen.prefill_attn` counts each prefill attention call's path: `flash`, or `explicit_mask:` with `sinks`, `window`
  or `env`.
- `seen.moe_k19_dispatch` counts K19's calls by tile table and dispatch, for example `chained|gather|gt256` or
  `chained|lean|gt256` (`E4B_PREFILL_LEAN_DISPATCH`'s evidence, below), or `split|lean|gt256` under
  `E4B_K19_PREFILL_BIG_M`.
- `seen.prefill_folds` counts the fused fold calls above 64 rows, by fold (`norm`, `layer`, `attention`;
  `E4B_FUSE_PREFILL_GLUE`'s evidence, below).

All are counted in the Python forward, so eager calls and graph captures count and graph replays do not. A count
says the route ran, not how often a replayed graph did. An engagement check should assert on `seen`.

**Prefill glue (`E4B_FUSE_PREFILL_GLUE`, on by default for `qwen3_moe`; `E4B_PREFILL_LEAN_DISPATCH`, default `auto`).**
The design is `bench/prefill-glue/DESIGN.md`; lane P130 read both knobs (`bench/p130/RESULTS-p130.md`, one RTX 5090,
Qwen3-30B-A3B int4).
- `E4B_FUSE_PREFILL_GLUE` lifts the decode folds' 64-row gate, read once at startup. A prefill's norm,
  residual-and-norm and q/k-norm-and-rotary calls then run the fused kernels decode already uses, instead of
  transformers' eager chain. The router epilogue keeps its gate.
  - It changes prefill arithmetic: decode's single bf16 rounding replaces transformers' two. P130 read it ×1.118
    [1.116, 1.119] per 512-token first-chunk prefill replay, and at parity on P117's teacher-forced instrument (bias
    −0.0035 nats, inside the floor's bar 0.0125).
  - **`serve_paged`'s default is per family:** unset means `1` on `qwen3_moe`, the family read, and `0` on every
    other. `1` or `0` is explicit everywhere. `/health`'s `engine.prefill_glue` reports the resolved mode and its
    source (`default-allowlisted`, `default-off`, `explicit`).
  - The library's fold functions keep unset = `0`, so bench harnesses that call them directly do not move.
- `E4B_PREFILL_LEAN_DISPATCH` (default `auto`) changes K19's prefill rows (`E4B_INT4_PREFILL=k19`, above 256 routed
  rows):
  - gate_up reads the token rows itself (`gather_div`), and down stores into the caller's row order
    (`scatter=order`);
  - the chained 16-row tile table is kept;
  - it is bit-identical by construction on that kernel and table. P130 read it `torch.equal` on every window of the
    served first-chunk prefill graph, with the route asserted through `seen.moe_k19_dispatch`, and ×0.968
    [0.966, 0.970] per 512-token replay;
  - `auto` takes it wherever the installed K19 takes `scatter=` / `gather_div=` and keeps the gather otherwise; `1`
    refuses a kernel package without them; `0` restores the gather and unsort. `prefill_routes.prefill_lean_dispatch`
    reports the setting (`auto`, `1` or `0`);
  - scope: read on Qwen3-30B-A3B. Other families on the int4 K19 prefill route take it on its bitwise contract (the
    same kernel and tile table), not on a read of their own.
- `E4B_K19_PREFILL_BIG_M` (opt-in, default `0`; not read yet) runs K19's prefill calls above 512 routed rows over a
  split tile table (grouped-nf4-gemm#542):
  - each expert's full 32- or 64-row tiles in one launch, its remainder in 16-row tiles in a second launch into the
    same result, over the same `order`, so the gather, scatter and `gather_div` are as on the 16-row table;
  - the padding is the 16-row table's. On Qwen3-30B-A3B a 512-token chunk's rows are bimodal (one expert takes a
    median 398 of 4,096 routed rows), and on the 16-row table that expert runs as ~25 tiles;
  - a 64-row decode step routes 512 rows on a top-8 model, so decode keeps the 16-row table;
  - `prefill_routes.k19_prefill_big_m` reports the setting and `seen.moe_k19_dispatch` counts `split|...` calls. A
    kernel package without the split is refused while the knob is set.
- `E4B_FUSE_PREFILL_GLUE` accepts `0` or `1`; `E4B_PREFILL_LEAN_DISPATCH` accepts `auto`, `0` or `1`;
  `E4B_K19_PREFILL_BIG_M` accepts `0`, `32` or `64`. Anything else is refused.

**First-chunk prefill graph (`E4B_PAGED_PREFILL_GRAPH`, `auto` by default since lane SC2b).** Every first chunk of
exactly `E4B_PAGED_CHUNK_TOKENS` tokens replays one CUDA graph of the prefill forward instead of launching it kernel by
kernel; later chunks, and first chunks of other lengths, run eagerly. A first chunk reads no history, so one graph
serves every slot.

It engages only if it verifies at startup:
- device grouping is on (decode graphs at `max_seqs > 1` on the all-vram placement) and the model has no
  linear-attention state;
- the capture succeeds (a host sync inside the forward fails it);
- on two seeded prompts, each replay equals an eager forward bit for bit, in the logits and in every layer's staged
  K/V.

The three settings:
- **`auto`** (the default) also stands down when the device's free memory after capture is below the graph's private
  pool. The graph keeps its 512-token forward's working set for its life (+3.3 GiB on Qwen3-30B-A3B int4 at 16
  sequences in SC2b), and a later chunk still runs eagerly and needs that working set again. When `auto` stands down,
  the server runs with eager prefill and `/health` says why.
- **`1`** engages, or stops the server at startup with the reason.
- **`0`** prefills eagerly.

`/health`'s `prefill_graph` block reads:
- `status`: `on`, `off`, `refused`, `loading` or `error`;
- `requested`: the setting;
- when engaged, `T`, `replays`, `eager_chunks`, `eager_reasons` (`later_chunk`, `short_chunk`), `pool_mib` and
  `free_after_mib`. The startup check's replays are not counted;
- when refused, `why`.

What SC2b read (#846, `bench/sc2/`, one RTX 5090, Qwen3-30B-A3B int4, 16 sequences, 512-token prompts):
- serial TTFT **1.30-1.65x** faster;
- every request's streamed text byte-identical with the graph off and on, in both draws;
- no regression at any arrival rate;
- the capacity ceiling **unchanged** at 1 req/s. Under load, most of the per-prefill stall on running decodes is work
  outside the graphed forward.

UNVERIFIED: SC2b's figures have no register row; the record is `bench/sc2/`.

The A2000 census behind it is `bench/prefill-graph-census-2026-10-04/`.

**Bulk KV bookkeeping (`E4B_PAGED_BULK_KV`, on by default since lanes SC2c and SC2d; `0` restores the per-layer path).** Each request costs the engine some KV
bookkeeping outside the model forward:
- a slot reset at admission and at finish;
- the prompt's flush into the FP8 pool once its last chunk runs;
- with decode graphs, a claim of every block the slot can reach, at its first decode.

The per-layer, per-block forms issue about **13.5k launches per request** on Qwen3-30B-A3B at 2048 tokens per slot:
96 + 2,448 kernels + 6,240 copies + 4,608 + 96. They are host-issued one after another on the engine thread, and every
resident decode waits for them. `E4B_PAGED_BULK_KV=1` does the same work in a launch count independent of layers and
blocks:
- `Fp8PagedKV.reset_all_layers`;
- `claim_blocks`: one async table write per request;
- `append_prompt`: one quantize per side and one scatter per region per side, per group of layers of one geometry, a
  group bounded at 16 MiB of input per side.

It leaves the same pool bytes, block tables, lengths and free lists as the per-layer path, with the same rows given to
the same slot. `/health`'s `kv_bookkeeping` block reads `requested` and, per path, how many requests' prompt flushes
(`flush_layers`, `flush_bulk`) and first-decode block claims (`ready_layers`, `ready_bulk`, or `ready_at_flush` when
the bulk flush already made them) the server ran. `flush_bulk_fallback` counts the bulk flushes `append_prompt`
wrote per layer after all (a slot already holding tokens, prompts of different lengths, a demoted arena): the same
bytes, without the saving.

**Memory.** A bulk flush allocates up to `Fp8PagedKV.append_prompt_peak_bytes(T)`:
- its largest layer group's stacks and quantize temporaries, 7× its bf16 input per side, a group bounded at 16 MiB per
  side;
- every layer's FP8 K/V, held until the writes.

That is ~216 MiB on Qwen3-30B-A3B at a 2048-token prompt (~138 MiB at 512). Under an eager forward it reuses memory the forward just
returned. Under the first-chunk prefill graph the forward's working set sits in the graph's private pool, so the flush
is additive: the graph's `auto` headroom check counts the bound at the slot's capacity when bulk is on, and
`/health`'s `prefill_graph.bulk_flush_mib` reports it. `tests/test_bulk_kv.py` compares whole pools, and a tiny model decodes the same tokens either way. The
stall census behind it is `bench/stall-census-2026-10-05/` (exploratory: launch counts and bitwise parity on the A2000,
a correctness testbed, and a post-hoc read of SC2b's traces). On Qwen3-30B-A3B, lane SC2c measured serial TTFT 3.8× faster and
capacity up from 2 to 4 req/s, with identical output ([SC2c](../bench/h2h-2026-10-02/sc2c/README.md)). SC2d confirmed identical
output on Qwen3.6-35B-A3B and gpt-oss-20b ([SC2d](../bench/h2h-2026-10-02/sc2d/README.md)). UNVERIFIED: neither has a
register row yet.

**Final-position logits (`E4B_PAGED_LAST_LOGITS=1`, opt-in).** The prefill forward asks the model's LM head for one
position while every prompt token still traverses the decoder and populates K/V. Eager chunks, first-chunk graph
capture and its startup check use the same mode. A forward without an explicit `logits_to_keep` or
`num_logits_to_keep` keyword refuses at startup; a model that returns multiple positions despite the request
refuses on forward. `/health.last_logits` reports the mode, keyword and prefill forward count (including capture
and warmup; replays are counted separately). The default is `0`: the head's GEMM shape changes, so this needs a
served-prefill quality and speed read before a default change. Decode is unchanged.

**Decode lookahead (`E4B_PAGED_DECODE_LOOKAHEAD=1`; opt-in: lane P118 read it SLOWER, one request 1.0198× against a 1.02 bar, `bench/p118/RESULTS-p118.md`).** A decode step reads
its tokens back before the step ends, so the GPU idles while the host emits them, retires finished requests, plans
the next step and copies its inputs in. With the switch on, the scheduler issues the next decode step first and reads
the previous one back after (`PagedModelRunner.issue_decode` / `collect_decode`). A step's input ids are gathered on
the device from each slot's newest token, so no token waits on the host.
- Tokens and finish reasons are the synchronous path's, and no sequence is issued past `max_tokens`.
- A request that stops on a stop id has had one more step computed and discarded (`GET /stats`'
  `lookahead_discarded`). It frees its slot once that step is read back. A request waiting for that slot is admitted
  when the synchronous path would admit it.
- It needs decode graphs (refused at startup otherwise). `/health` reports `engine.decode_lookahead`.

**Per-step trace (`E4B_PAGED_STEP_TRACE=<path>`).** One JSON line per engine step (`engines/step_trace.py`):
- what the step carried: prefill chunks and tokens, prefill-graph replays, decode rows and bucket, slots decoding for
  the first time, admissions, active and queued requests;
- its host time by segment (`ops`, `plan`, `pf_prep`, `pf_forward`, `pf_flush`, `pf_sync`, `pf_emit`, `dec_ready`,
  `dec_prep`, `dec_issue`, `dec_sync`, `dec_mirror`, `dec_emit`, `retire`, `dispatch`), summing to `step_ms`;
- `gpu`: in ms from the step's first event, when the GPU reached `pf_prep` and `dec_prep` and when it finished the
  forward, the flush and the decode (`pf_forward`, `pf_flush`, `dec_issue`). These are read after the step's own
  syncs, so the instrument adds none. The GPU is idle at the two `*_prep` marks, so `pf_forward - pf_prep` is the
  prefill forward's device time.

Its cost is a few `perf_counter` calls and up to six CUDA events a step.

Engine knobs: `E4B_PAGED_MAX_SEQS` (`auto`, below; batch width = KV slots), `E4B_PAGED_MAX_TOKENS_PER_SEQ` (4096;
prompt + output per sequence -- a request past it is a 400, never clamped), `E4B_PAGED_CHUNK_TOKENS`
(512), `E4B_PAGED_MAX_PREFILL_TOKENS` (per-step budget; default = chunk), `E4B_PAGED_PREFILL_EVERY` (1; while a decode row is live, prefill on at most one step in N) + `E4B_PAGED_LOADED_CHUNK_TOKENS` (0 = off; while a decode row is live, caps the chunk and the step's budget), `E4B_PAGED_GRAPHS` (`auto`, the default:
bucketed CUDA-graph decode on scratch slots on a CUDA device of sm_89 or newer at `all-vram`; `0` eager, `1` forced) +
`E4B_PAGED_BUCKETS` (`1,2,4,8,16`, trimmed to `max_seqs`; `auto` follows `max_seqs`, below), `E4B_PAGED_TRACE=<path>`
(one JSON line per finished request: arrival, admitted_at, first_token_at, finished_at, prompt_len,
out_len, finish_reason -- server-side TTFT/ITL beside the client's), `E4B_PAGED_STEP_TRACE=<path>` and
`E4B_PAGED_BULK_KV` (above), `E4B_HOST` / `E4B_PORT` / `E4B_TOKEN`
as above. `GET /stats` returns the scheduler's `stats()` (TTFT p50/p99 **from arrival**, queue wait,
per-stream rate) and the runner's graph statistics.

**The cold tier's floor at `E4B_PAGED_PLACEMENT=solver`.** The solver places experts across VRAM, DRAM and NVMe, and
`E4B_PAGED_HOT_ROWS` (64) is how many NVMe-tier expert rows stay pinned in host RAM. A forward asks the cold tier for
every unique NVMe expert it routes in one request, so the build refuses a `hot_rows` below
`min(F x top_k, the most NVMe experts in any MoE layer)`, where `F = max(E4B_PAGED_CHUNK_TOKENS, max_seqs)` is the most
tokens one forward carries (a prefill chunk is its own forward; decode at `solver` is eager, one token per sequence).
Below it, a long prompt would fail mid-request. The refusal names the floor and every input to it, and `/health`
records them under `levers.hot_rows_floor`. VRAM and DRAM experts never reach the cold tier, so they do not count. On
Qwen3-30B-A3B (128 experts, top-8) at the default chunk of 512, the floor is the busiest layer's NVMe count, so
`E4B_PAGED_HOT_ROWS=128` always meets it. At `all-vram` there is no floor. The default stays 64: raising it pins more
host RAM, which is the operator's choice.

**Quality at `E4B_PAGED_PLACEMENT=solver` (lane P233; opt-in only, never a default).** On Qwen3-30B-A3B at 8.0 GiB VRAM
/ 3.0 GiB DRAM with `E4B_PAGED_HOT_ROWS=128` (23 of 48 MoE layers on the tiered forward), teacher-forced quality against
the same server at `all-vram` reads SOLVER_SANE at group 1 and 8 inside P153's bars (NLL gap +0.0021 and -0.00005 nats,
argmax agreement 0.974 at both, KL 0.0039 and 0.0037), with the TRIPWIRE fired: the agreement is below its 0.98
look-bar and the KL above 0.002. The read's written look finds the disagreement smaller in every window than the
all-vram server's own chunked-prefill floor (KL 0.0100, agreement 0.964), unbiased in NLL, and matched in size at
group 8 by a placement with no DRAM tier. A deployment may run `solver` as an opt-in placement citing this read, with
the agreement below 0.98 stated. One host CPU (AVX2) and one split were read, and no speed was read
(`e4b.serve.p233.solver-placement-quality.qwen3.5090.2026-10-24`,
[`bench/p233/RESULTS-p233.md`](../bench/p233/RESULTS-p233.md)).

**Slots: `E4B_PAGED_MAX_SEQS=auto` by default (lane SC2e, #846; `16` restores the old default).** When the engine
builds, before any weight is read, `auto` takes the widest width lane SC2e read that the serve estimate fits in the
device's free memory (`serve_recipe.choose_max_seqs`):
- **Widths.** 64, 32 or 16 with the default buckets (`auto`, below). 64 or 16 with an explicit list such as
  `1,2,4,8,16`: 32 slots on that list chain every wide step as two 16-row replays, which SC2e did not read.
- **The fit.** `estimate_serve_footprint`'s device total for the width (weights, KV pool and scratch slots, a hybrid's
  per-slot linear-attention state, the bulk KV flush's ceiling), plus a reserve for the first-chunk prefill graph's pool
  (`chunk_tokens x hidden_size x layers x 16 B`: 0.75 GiB on Qwen3-30B-A3B, above the 0.42–0.57 GiB measured), plus
  1.5 GiB, must fit the free memory. On SC2e's box the server used 2.0–2.3 GiB more than the estimate at ready. About
  0.5 GiB of that is the CUDA context, already outside the free memory; the reserve and the margin cover the rest.
- **What it picks for Qwen3-30B-A3B int4.** On an RTX 5090: 64 at 2,048 tokens a slot; 32 at the default 4,096 (64
  needs ~35 GiB). On a 24 GB card: 16. Without a CUDA device, under the solver placement, or when nothing fits: 16, as
  before.
- **What SC2e read** (Qwen3-30B-A3B int4, one RTX 5090, 512-token prompts, 2,048 tokens a slot): 64 slots on the default
  list held the SLO to 8 req/s against 4 at 16 slots, and 64 with `E4B_PAGED_BUCKETS=auto` to 12. Serial TTFT and TPOT
  were within 1 % and serial output byte-identical. Measured on Qwen3-30B-A3B int4 on an RTX 5090; other models get
  the widest width the estimate fits, not separately measured.
- **Outputs under load.** Under load, output text differs from unbatched output: SC2e's 64-slot server produced the
  16-slot server's text on 0.46–0.74 of requests. That comes from batching, not slots, but more slots mean more
  batching.
- `/health` reports `engine.max_seqs` (the width serving), `engine.max_seqs_requested` and
  `engine.max_seqs_resolution` (every candidate's arithmetic and the reason).

**Buckets: `E4B_PAGED_BUCKETS=auto` by default (lanes SC2e and P117, #846; `1,2,4,8,16` restores the old list).**
`auto` captures every power of two below `max_seqs` and then `max_seqs` itself (32 -> `1,2,4,8,16,32`), so the widest
decode step is one graph replay. Up to 16 sequences it reads exactly the old list.
- **Speed.** SC2e's 64-slot server held the SLO to 12 req/s with `auto` and to 8 on the old list, whose 64-row step
  runs as four 16-row replays with a host sync after each (36.5 ms against one 18.4 ms replay).
- **Quality.** P117 ([`bench/p117/RESULTS-p117.md`](../bench/p117/RESULTS-p117.md)) read AT_PARITY. Teacher-forced, one
  64-row piece reads −0.0032 nats against four 16-row pieces (`e4b.serve.p117.wide-bucket-quality.qwen3.5090.2026-10-08`),
  inside the 16-row arithmetic's own neutral perturbations; 32-row pieces and padded 64-row steps pass too.
- **Outputs under load** change more often with wide steps: SC2e's wide-bucket servers produced the 16-slot server's
  text on 0.01–0.12 of requests, at no measured quality cost.
- **Scope.** Measured on Qwen3-30B-A3B int4 on an RTX 5090; other models get the wide buckets on the strength of this
  read, not their own.

**Slots above 16: costs.** An explicit list that stops at 16 runs a decode step over 16 rows as consecutive 16-row
replays and logs that at startup. Costs to weigh before raising either knob:
- **KV pool.** Each slot holds `max_tokens_per_seq` of FP8 KV: 103.5 MiB per slot at 2,048 tokens on Qwen3-30B-A3B
  (`serve_recipe.paged_kv_pool_bytes`), so 16 / 32 / 64 slots hold 1.63 / 3.26 / 6.52 GiB, twice that at 4,096
  tokens. A scratch slot is one KV block, but on a hybrid model it is a full slot of linear-attention state.
- **Routes.** Decode rows above 16 take the paths prefill chunks take today: `Int4Linear` above 16 rows runs cuBLAS on
  its cached bf16 weight, more than 256 routed expert rows (bucket 64 at top-k 8) build the chained tile table, and
  the T=1 folds stop at 64 rows (the server logs a bucket above 64).
- **Graphs.** One more captured graph per bucket; its pool is not priced (`estimate_serve_footprint` says so).

`/health` reports `engine.buckets_requested`, `engine.graph_stats` (per bucket: replays, eager steps, rows, padding
rows) and `levers.kv.pool_mib`, and the step trace counts `dec_pieces` (replays per decode step). Lane SC2e's read is
`bench/h2h-2026-10-02/sc2e/README.md`.

**Decode graphs (#770; lanes P109, P110).** `serve_paged` captures bucketed decode graphs by default
(`E4B_PAGED_GRAPHS=auto`: on a CUDA device at `all-vram`, eager elsewhere; `0` keeps eager decode). This is the path
**every registered serving-speed number** describes: SC1, P96, and P98 to P101.
- **sm_89 or newer.** The graphs need the fused FP8 KV append, whose e4m3 cast Triton compiles only on sm_89+.
  Below that (A100, A6000, RTX 30-series, RTX A2000) `auto` decodes eagerly and the fused append degrades to the eager
  one. `E4B_PAGED_GRAPHS=1` and `E4B_FUSED_KV_APPEND=1` are refused in words.
- **The speed.** P109 ([`bench/p109/RESULTS-p109.md`](../bench/p109/RESULTS-p109.md)) read the default server on one
  RTX 5090, with Qwen3-30B-A3B NF4 at `max_seqs` 16, on an EPYC 7C13 host. Graphs were **×5.60** the eager default
  with 16 concurrent requests (731–748 against 125–131 tok/s) and **×9.02** with one request (99.4 against 10.4–11.0).
  The capture costs +0.055 GiB of peak memory and about 3 s at startup.
- **Why the default waited for P110.** P109 read DIVERGENT:
  - The replay is bit-identical to its own padded eager step.
  - But the graph server's tokens leave the eager default's within 16 tokens on 7 of 16 rows. The cause is the device
    grouping and the bucket padding that graphs bring.
  - Two eager configurations, host and device grouping, diverge as fast without any graphs.
  - Which arithmetic is better is a teacher-forced quality question. P110 answered it.
- **The quality.** P110 ([`bench/p110/RESULTS-p110.md`](../bench/p110/RESULTS-p110.md)) read AT_PARITY. Teacher-forced
  over 48 wikitext windows, the graph arithmetic (device grouping and bucket padding) sits at +0.0004 nats against the
  eager default. That is inside the eager default's own neutral perturbations: a half-batch reads +0.0018, a prefill
  split +0.0005, spreads 0.011–0.013. A halved decode scale reads +1.05. On that, `E4B_PAGED_GRAPHS=auto` became the
  default (#770). Greedy outputs differ from the old eager default's at the bf16 level, at no measured quality cost.
- **Identical tokens are per schedule.** Where this page says an arm decodes identical tokens, both arms ran the same
  prompts at the same lengths in the same arrival order, so every decode step landed in the same graph bucket. The
  served decode is not schedule-invariant: the paged FP8 attention decode plans its split count per bucket, and the
  split-KV combine agrees across split counts within tolerance, not bit for bit. A step can therefore pick a different
  near-tie token when a request's length or its neighbours change the bucket it lands in. A second, much smaller
  difference shows at bucket 1 only (single-row steps), not attributed. Source: P149's follow-up, runs `p149mnt-5090-6`
  and `p149mnt-5090-7`, in the private receipt store.
- **One KV-table selection per step** (lane P111, [`bench/p111/RESULTS-p111.md`](../bench/p111/RESULTS-p111.md)). A
  bucket's step selects every layer's block-table and seq-lens rows once, outside the graph, instead of once per layer
  (`E4B_KV_STEP_SELECT`, on by default; `0` keeps the per-layer form). On the same server and schedule it decodes identical
  tokens 1.036× as fast with 16 concurrent requests and 1.012× with one.
- **Programmatic dependent launch** (lane P113, [`bench/p113/RESULTS-p113.md`](../bench/p113/RESULTS-p113.md)).
  grouped-nf4-gemm's decode-row kernels can launch as programmatic dependents of the kernel before them
  (`GNF4_PDL=1`, sm_90+ NVIDIA). Capped to launches of at most 8 rows (`GNF4_PDL_MAX_ROWS=8`), SC1's int4
  configuration decodes identical tokens (on one schedule) 1.0404× as fast with one request and 1.0000× with 16;
  uncapped it costs 16 requests 2.1 %. The capped form is grouped-nf4-gemm's default from
  0.37.0. The default NF4 server reaches only two of the switched kernels, so it was not read there.

**Single-request decode GEMV (grouped-nf4-gemm 0.43.0; lane P116).** On GPUs with at least 160 SMs, decode at
Qwen3-30B-A3B's NF4 expert shapes uses grouped-nf4-gemm's bandwidth-targeted GEMV: 1.24× as fast at one request (the
smaller of two ABBA pairs) and unchanged at 16, with quality within P110's bar
(`e4b.serve.p116.gemv-bw.qwen3.5090.2026-10-07`). It is grouped-nf4-gemm's default from 0.43.0, and `[fast]` requires
0.43.0 from experts4bit-qlora 0.55.0; `GNF4_GEMV_BW=0` restores dot-pad. From grouped-nf4-gemm 0.47.0, at >= 160 SMs,
the default also takes Mixtral-8x7B's expert shapes (one request 2.41× as fast, the smaller of two ABBA pairs,
`e4b.serve.p141.gemv-bw.mixtral.5090.2026-10-18`), Granite-3.1-3b-a800m's and OLMoE-1B-7B's (1.3979× and 1.5011× on an
RTX 5090 at a 400 W limit, each the smaller of two ABBA pairs, `e4b.serve.p134.gemv-bw.granite.5090.2026-10-18`,
`e4b.serve.p134.gemv-bw.olmoe.5090.2026-10-18`), and the RTX 4090 (128 SMs) at Qwen3-30B-A3B's two shapes only (1.5145×,
the smaller of two ABBA pairs, `e4b.serve.p133.gemv-bw.qwen3.4090.2026-10-18`). The shapes are licensed, not the
families. Every other shape, and every other GPU below 160 SMs, keeps the previous route.

**The same GEMV at 2 to 8 requests (`E4B_NF4_SMALLM_BW`; the default on Mixtral at 2 to 4 tokens).** Steps of 2 to 8
tokens otherwise leave the GEMV for K25, the grouped small-M GEMM. On this route, on the NF4 store with every expert
resident, those steps take one group per (token, slot) row, so each row runs through the bandwidth GEMV exactly as it
would at one request, bitwise. Rows that share an expert each read its weights. The tokens differ from K25's (within
the kernels' tolerance contract).
- **Unset (the default):** Mixtral's NF4 store routes calls of 2 to 4 tokens (buckets 2 and 4), on the RTX 5090 only
  (sm_120 at 170 SMs). Lane P234 read it on one RTX 5090: two requests decode 2.12452× and four 1.76481× as fast,
  within P110's quality bars at group 4 (`e4b.serve.p234.nf4-smallm-bw.mixtral-nf4.5090.2026-10-24`). Served tokens at
  two and four requests change. The default also needs Mixtral-8x7B's expert shapes, (28672, 4096) and (4096, 14336),
  and its routing, 8 experts with top-2, as read from the model's config; checkpoints with the same shapes and routing
  (fine-tunes of Mixtral-8x7B) inherit it unread. Every other family, part (including parts where the bandwidth GEMV
  engages), shape or routing keeps K25 until a read of its own, and `nf4_smallm_bw` names what it saw. Where an
  explicit `1` would refuse (below), the default resolves off instead, naming the reason, and never stops startup.
- **`E4B_NF4_SMALLM_BW=0`:** off on every family, the way back.
- **`E4B_NF4_SMALLM_BW=1`:** 2 to 8 tokens on any family; calls of 5 to 8 tokens are not read for speed. Startup
  refuses it, naming the reason, beside `E4B_NF4_GROUPED_SMALLM=1`, with an int4 or MXFP4 expert store, on a
  placement that is not all-resident, and at any expert shape where the bandwidth GEMV does not engage on the device.

Reported in `nf4_smallm_bw` (its `source`: `explicit`, `default-allowlisted`, or `default-off:` with the reason); which
token counts it routed is `prefill_routes.seen.moe_nf4_smallm_bw`.

**A fixed attention split count (`E4B_ATTN_SPLIT_FIXED=S`, `1` to `32`; opt-in, not yet read).** By default the paged
FP8 attention decode picks its split count from the batch's row count, so a sequence's attention is reduced in a
different grouping at each graph bucket, and its tokens can depend on what else is decoding (lane P223,
[`bench/p223/RESULTS-p223.md`](../bench/p223/RESULTS-p223.md)). With this knob every decode call runs S splits and
passes every other per-call choice of the kernel explicitly (compute mode, fused combine, warps, K tile, stages), so a
call differs across buckets only in its row count. The kernel's split boundaries depend only on a sequence's own length
and S, and its fused combine reduces the splits in a fixed order. P223 read `E4B_ATTN_SPLIT_CAP=1` with
`E4B_PAGED_BUCKETS=2,4,8,16` schedule-invariant at about 3.5× the one-request decode time; a fixed S above 1 is the same
equal-split property at more of a lone sequence's parallelism. No speed or invariance is claimed until a read. It
replaces any split cap, a per-family default included, and is refused beside an explicit `E4B_ATTN_SPLIT_CAP`; never
on speculative verify. Reported in `attn_split_fixed`, per captured bucket.

**Pinned dense GEMMs at 2 to 8 rows (`E4B_DENSE_LT_PIN=o_proj[,router]`; opt-in; selection read, table not yet filled).** At 2 to 8 rows,
cuBLAS's own kernel choice for some dense projections is slower than at one row. This knob routes the named projections'
2..8-row calls through one cuBLASLt algorithm pinned per (cuBLASLt version, compute capability, SM count, shape, rows),
called on the library torch already loaded. The pin table is filled by a registered selection; until then the knob is
refused for want of a pin. Calls without a pin for their row count pass to `F.linear` and are counted; one row and more
than 8 rows are untouched. The selection has been read (lane P228, one RTX 5090, cuBLASLt 120804): in a captured
microbench, its pin runs `o_proj` in a median 0.60 and the router gate in a median 0.28 of `F.linear`'s time at 2 and 4
rows; the router reads 0.88 at 8 rows, where cuBLAS's own choice goes split-K
(`e4b.kernel.p228.dense-lt-pin.o-proj.qwen3.5090.2026-10-23`, [`bench/p228/RESULTS-p228.md`](../bench/p228/RESULTS-p228.md)).
The table is filled by a separate code PR, and no served read has run, so this is not a served speed or quality claim.
- **Refused by name, never degraded silently:**
  - a captured decode bucket without a pin;
  - another cuBLASLt version or device;
  - a configuration cuBLASLt rejects;
  - a non-bf16 operand at a routed call;
  - a second stream;
  - a router not on the router epilogue's forward.
- **The output changes within tolerance** (split-K reorders the sum), so the tokens can differ at 2 to 8 requests and a
  default would need a quality bar.
- **Reported** in `dense_lt_pin`, with calls counted by site, row count and prefill or decode. Design:
  [`bench/dense-small-m/DESIGN.md`](../bench/dense-small-m/DESIGN.md).

**Qwen3 decode defaults by family (lanes P143, P153, P158, P161, P232).** These settings resolve per family at startup.
Unset, `qwen3_moe` takes each one as read on Qwen3-30B-A3B on one RTX 5090; every other family keeps the
old behaviour until a read of its own. Other `qwen3_moe` checkpoints, Qwen3-235B-A22B among them, take the split cap
and the K25 decode by family without a read of their own. `/health`'s `levers` block reports each resolution and its
source (`default-allowlisted`, `default-off` with the reason where one applies, or `explicit`). Some need a newer
grouped-nf4-gemm than `[fast]` requires (0.43.0): the int8 head's GEMV ships in 0.48.0, its multi-row kernel in 0.49.0,
K25's byte-permute decode in 0.50.0 and K25's `c1` plan in 0.56.1. On an older package each resolves off, recorded.
- **Attention split cap (`E4B_ATTN_SPLIT_CAP`, 16 on `qwen3_moe`).** It caps the paged FP8 attention decode at 16
  splits, so buckets 1, 2 and 4 use 16 instead of 32 / 32 / 23 at 4,096-token slots. It is bitwise-identical to the plan
  at contexts up to 1,024 tokens. One request decodes 1.0442× as fast (the smallest of four ABBA pairs) and sixteen are
  unchanged (`e4b.serve.p143.attn-split-cap.qwen3.5090.2026-10-19`,
  [`bench/p143/RESULTS-p143.md`](../bench/p143/RESULTS-p143.md)). `0` turns it off. Reported in `levers.attn_split_cap`.
- **int8 output head (`E4B_INT8_HEAD_BW`, on for `qwen3_moe` at a 151,936 × 2,048 head).** The lm_head is rounded in
  place to its per-row int8 grid, and one-row calls run grouped-nf4-gemm's int8 GEMV. **Outputs change:** the logits
  differ from the bf16 head's at every batch size, so greedy text can differ. One request decodes 1.0520× as fast (the
  smallest of four ABBA pairs), and sixteen read 0.992 (an observed cost, not attributed), with quality inside the
  registered bars (`e4b.serve.p153.int8-head-bw.qwen3.5090.2026-10-19`,
  [`bench/p153/RESULTS-p153.md`](../bench/p153/RESULTS-p153.md)). Other head shapes, including Qwen3-235B-A22B's, stay
  off. Unset, a head the swap refuses (tied, biased, int4, not bf16) or a kernel package without the int8 GEMV resolves
  it off, recorded, never a crash; an explicit `1` refuses them at startup. `0` restores the bf16 head. Reported in
  `levers.int8_head_bw`.
  - **The int8 head at 2 to 8 rows (`E4B_INT8_HEAD_ROWS`, 8 on `qwen3_moe` at the 151,936 × 2,048 head; `1` to
    `8`).** At `1`, a call of 2 to 8 rows runs `F.linear` on the bf16 rounding of the grid, which reads twice the int8
    bytes. Above it, those calls run grouped-nf4-gemm's int8 multi-row kernel (`dense_i8.linear_i8`, K37, 0.49.0 or
    later) over the same codes and scales; one row keeps the int8 GEMV, and more rows keep `F.linear`. **Outputs
    change** at 2 to 8 requests: K37 and `F.linear` round differently within bf16's output rounding of the same grid,
    so greedy text can differ (76 of 112 greedy rows matched in the served read). A captured microbench of the head
    call (lane P229) read GO_ROWS_8: K37 runs the head in a median 0.51 of `F.linear`'s time at 2, 4 and 8 rows
    (`e4b.kernel.p229.int8-head-rows.qwen3.5090.2026-10-23`, [`bench/p229/RESULTS-p229.md`](../bench/p229/RESULTS-p229.md)).
    A served read on Qwen3-30B-A3B's default server (lane P232) read FLIP_ROWS_8, TRIPWIRE none: 2, 4 and 8 requests
    decode 1.0311×, 1.0243× and 1.0165× as fast as at `1` (the smallest of four ABBA pairs at each), inside P153's
    quality bars at every group size (NLL gap at most 0.0001 nats, argmax 3,064 to 3,066 of 3,072)
    (`e4b.serve.p232.int8-head-rows.qwen3.5090.2026-10-24`, [`bench/p232/RESULTS-p232.md`](../bench/p232/RESULTS-p232.md);
    design: [`bench/dense-small-m/DESIGN-K2.md`](../bench/dense-small-m/DESIGN-K2.md)). Same-shape checkpoints inherit
    the default unread; other head shapes and every other family stay at `1`. Unset, it also resolves to `1`,
    recorded, never a crash, when the head is not on its int8 grid, when the kernel package lacks K37, and with
    speculative decode (`E4B_PAGED_SPEC`), whose gate and draft were read with the head on `F.linear`. An explicit `2`
    to `8` is refused at startup in each of those cases (with speculative decode, until a read covers the pair). `1`
    opts out. Reported in `levers.int8_head_bw.rows` (`rows_max` and `source`); which kernel each row count took is
    `levers.int8_head_bw.engagement`.
- **K25's codebook decode (`E4B_K25_LUT`, `prmt` on `qwen3_moe`).** The batched-decode expert GEMM (K25) decodes NF4
  codes through byte-permute table lookups (grouped-nf4-gemm K39, from 0.50.0) instead of the select tree. It is
  bit-identical to the tree. Sixteen requests decode 1.0925× as fast (the smallest of four ABBA pairs), and one is
  unchanged, since K25 is not on the one-request path (`e4b.serve.p158.k25-prmt.qwen3.5090.2026-10-20`,
  [`bench/p158/RESULTS-p158.md`](../bench/p158/RESULTS-p158.md)). On an older kernel package or a ROCm device it
  resolves to the tree, so no install breaks. `tree` opts out, and an explicit `prmt` the package or device cannot serve
  is refused. Reported in `levers.k25_lut`; which decode each K25 call took is `prefill_routes.seen.moe_k25_lut`.
- **K25's tile plan (`E4B_K25_PLAN`, `c1` on `qwen3_moe`; from 0.56.1).** Under the `prmt` decode, K25 runs plan `c1`:
  gate_up at `{block_n 64, kc 256, warps 4, stages 2}` and down at `{block_n 128, kc 128, warps 8, stages 3}`, in place
  of one plan for both. A plan changes tiling and staging, never the values, so the output is bit-identical to today's
  plan. Sixteen requests decode 1.4654× as fast (the smallest of four ABBA pairs), and one is unchanged
  (`e4b.serve.p161.k25-plan-c1.qwen3.5090.2026-10-20`, [`bench/p161/RESULTS-p161.md`](../bench/p161/RESULTS-p161.md):
  one RTX 5090, Qwen3-30B-A3B). Unset, it resolves to `c1` only where K25's decode resolved to `prmt`, and to `today`
  otherwise (an older kernel package, ROCm, `E4B_K25_LUT=tree`), recorded, never a crash. `today` opts out; an explicit
  `c1` under any other decode is refused. `m1` is opt-in on every family (no default takes it): lane P222's selected
  pair ([`bench/p222/RESULTS-p222.md`](../bench/p222/RESULTS-p222.md)), gate_up as `c1`'s and down at
  `{block_n 32, kc 256, warps 4, stages 2}`, with `c1`'s refusals (only under `prmt`; refused with K25 off or absent).
  It has a microbench read only (at Mixtral-8x7B's W16 shapes, one RTX 5090); no served speed is claimed for it.
  Reported in `levers.k25_plan`; which plan each K25 call took (`today`, `c1` or `m1`) is
  `prefill_routes.seen.moe_k25_plan`.

**Prefill on the int4 expert store (#916; lanes P100, P102).** With `max_seqs` 1 the server leaves
`hot_residency.DEVICE_GROUPING` off. Until P102, every prefill chunk's MoE call on the int4 store therefore ran a
Python loop: one reference decode, a cast, a matmul and a copy per routed expert per projection, paid per chunk per
layer.
- **P100** ([`bench/p100/RESULTS-p100.md`](../bench/p100/RESULTS-p100.md)) measured the loop at 73 % of a 512-token
  chunk. The same configuration's TTFT-4096 ranged 4.8-30.1 s across the four hosts measured, because the loop is
  host-sensitive.
- **`E4B_INT4_PREFILL` picks the route:**
  - `auto` (the default since P102): `k19` where K19 can run, else `loop`;
  - `loop`;
  - `batched`: the same weights decoded in slices, bit-identical;
  - `k19`: K19 at every row count, the loop's operands within one bf16 ulp;
  - `mtile`: the grouped int4 M-tile GEMM, int8 activations.
- **P102** ([`bench/p102/RESULTS-p102.md`](../bench/p102/RESULTS-p102.md), RTX 5090, Qwen3-30B-A3B) read
  `DEFAULT=k19`: TTFT-4096 7.21 s → 1.37 s and TTFT-512 0.85 s → 0.11 s. The prefill-shaped NLL stayed within +0.011 /
  +0.007 ppl of the loop on 12 fresh windows (the calibrated K8 rule). UNVERIFIED: no register row; the record is its
  RESULTS.
- With `max_seqs > 1`, prefill rows have always taken the M-tile; `auto` moves them to K19 too.
- **What remained of a k19 prefill:** about 45 % of its device time was prefill attention in fp32 without tensor
  cores. The next paragraph covers it.

**Prefill attention (#960; lane P107).** For a layer without sinks or a sliding window, the paged prefill used to hand
SDPA an explicit boolean lower-right mask with `enable_gqa`. With fewer KV heads than query heads, that combination
rules out the flash and memory-efficient kernels, so SDPA ran its fp32 math backend.
- **`E4B_PAGED_PREFILL_ATTN` picks the route:**
  - `flash` (the default since P107): the same mask as `causal_lower_right(T, t_total)`, which the flash kernel takes in
    bf16. Where no fused kernel applies, SDPA serves the bias itself with the same mask.
  - `math`: the explicit boolean mask (SDPA's fp32 math backend).
- Layers with sinks or a sliding window keep the explicit mask under either value.
- **P107** ([`bench/p107/RESULTS-p107.md`](../bench/p107/RESULTS-p107.md), RTX 5090, Qwen3-30B-A3B) read
  `DEFAULT=flash`:
  - a 4096-token prefill's device time fell from 906 ms to 378 ms;
  - TTFT-4096 fell from 1.98 s to 1.74 s on a CPU-bound EPYC host, where the GPU then idles for most of a prefill;
  - the served-prefill NLL stayed within −0.014 / −0.008 ppl of `math` on 12 fresh windows (the calibrated K8 rule).
  - UNVERIFIED: no register row; the record is its RESULTS.
- The read covers Qwen3-30B-A3B. Other families with plain full-attention layers are covered by the route's CPU
  equivalence tests (`tests/test_paged_prefill_attn_route.py`), not by a reading.
- **What remains:** host-side launch overhead. About 50,000 device-to-device copies per 4096-token prefill remain under
  both routes.

**Limits, stated:** greedy only (`temperature` must be 0 or absent -- a nonzero value is a 400, not
ignored); no `logprobs`, `echo`, `n > 1`, stop strings or penalties (400s); `ignore_eos`,
`min_tokens`, `stop_token_ids`, `max_tokens` and token-id prompts are honoured. Requests past
capacity wait in the scheduler's FIFO queue (no eviction exists in the engine); `E4B_PAGED_MAX_QUEUE`
can cap in-flight requests with a 503. The module docstring records the engine facts a benchmark
reader needs (EOS handling, the per-sequence window, prefill chunking, graphs). Everything above the
GPU seam is tested on CPU with a fake runner (`tests/test_serve_paged.py`); `build_engine` needs a
CUDA box.

**GPU status.** 0.39.0 shipped this server CPU-tested only. Its first GPU run was lane SC1's proof `sc1a-prove-7`
(experts4bit-qlora#846; 2026-10-02, RTX 5090, Granite-3.1-3B with NF4 experts). `build_engine` built the stack, the lever
census was clean, and at B=1 the decode graph captured and the smoke passed. At B=16 the graph for bucket 2 and every
bucket above it failed to capture, and those buckets ran eagerly. The cause: the server never switched on the batched lane's
sync-free device grouping (`hot_residency.DEVICE_GROUPING`), which `bench/p39/step_decomp.py`'s batched lane sets before
capturing. A T > 1 step therefore took the eager grouping's host sync inside the capture. Fixed on main after 0.39.0
(#874). The fix's GPU run is SC1 proof `sc1a-prove-8` (2026-10-02, RTX 5090, e4b `0a2a0c8`; the receipt store `bbfbb31`).
At B=16 all five decode-graph buckets (1/2/4/8/16) captured and the smoke passed. The census reports
`grouping: {device_grouping: true}` at B=16 and the library defaults at B=1. Scope of that evidence: Granite-3.1-3B with
NF4 experts and the unfused fold set. Qwen3-30B-A3B with int4 experts and `fuse_qkv` first runs in SC1's box-A reading.

**Hybrid models (linear attention; read on an RTX 5090 in lanes P97 and P101).** `PagedModelRunner` serves models whose
`config.layer_types` mixes `full_attention` with Gated DeltaNet `linear_attention` layers: Qwen3.5 / Qwen3.6 MoE and
Qwen3-Next.
- **The state.** Each sequence's linear-attention state (the causal-conv window and the recurrent state) lives in a
  per-slot pool (`experts4bit_qlora/engines/linear_state.py`). For each forward, a linear layer receives transformers'
  own `LinearAttentionLayer`, built from the bound rows' pooled state, and its updated state is written back. Only
  attention layers flush K/V to the fp8 pool.
- **What the CPU tests pin** (`tests/test_linear_state.py`): the pool reproduces transformers' DynamicCache to 1e-5
  across chunked prefill and batched decode; and a hybrid model through the runner stays within its all-attention
  control's fp8 error, with greedy tokens equal.
- **Refused:** Mamba-style layers, which transformers also labels `linear_attention` (granite-4.0-h, Nemotron-H, Jamba,
  Bamba); and other state-carrying layer types.
- **`build_engine` for a hybrid checkpoint.** The fp8 KV pool is sized to the attention layers only (paged attention
  maps model layer to pool layer; on Qwen3.6, 10 of 40 layers), and the KV geometry comes from a composite config's
  `text_config`. A CPU test pins the compact pool against a one-layer-per-index pool, bit for bit.
- **On the card (lane P97, [`bench/p97/RESULTS-p97.md`](../bench/p97/RESULTS-p97.md), SUPPORTED).** One RTX 5090,
  through gnf4's fp8 decode kernel, Qwen3.6-35B-A3B, 4 sequences interleaved over 512-token prompts and 255 batched
  decode steps:
  - each sequence's pooled state stays transformers' own: 7.7e-3 relative error at the layers before the first
    attention layer, which see the same tokens on both paths;
  - the whole model tracks transformers' forward at 4.43e-3 nats, argmax agreement 0.972 (OLMoE through the same
    harness: 7.15e-3, 0.974);
  - a slot-mapping mutant reads 4.05 nats.
- **Decode graphs (lane P101, [`bench/p101/RESULTS-p101.md`](../bench/p101/RESULTS-p101.md), SUPPORTED).**
  `E4B_PAGED_GRAPHS=1` serves hybrid models.
  - On one RTX 5090, Qwen3.6-35B-A3B through `build_engine` captured every decode bucket (1, 2, 4, 8, 16) and
    replayed them with no eager step. The graph arm's tokens equal the padded eager step's on all 17 requests.
  - W16 (16 staggered requests) decoded at 449.0 tok/s and W1 (one request) at 79.7, 2.02x and 3.28x plain eager,
    on a Ryzen 9 7950X host. Eager hybrid decode is launch-bound, so its speed, and the ratio, depend on the host
    CPU: P98's EPYC 7663 host ran the same eager arms at about half the speed.
  - The per-slot state is gathered and scattered through the bound bucket's device selector, and the pool is warmed
    and frozen before capture. `tests/test_hybrid_decode_graphs_gpu.py` pins replay against the padded eager step bit
    for bit, on an sm_89+ card.
  - Before the fix, the replays faulted. P98 ([`bench/p98/RESULTS-p98.md`](../bench/p98/RESULTS-p98.md), VOID) hit a
    device-side assert during W16, which P99 ([`bench/p99/RESULTS-p99.md`](../bench/p99/RESULTS-p99.md)) localised to
    bucket 1's first replay.
  - The cause was the MoE engine's single-entry row-to-token index cache: a later bucket's capture warm-up freed the
    index an earlier bucket's graph still read. It is fixed in #918 (#913), with a reproduction test on a non-hybrid NF4 MoE.
- **The Gated DeltaNet kernels: supported and recommended (lane P105,
  [`bench/p105/RESULTS-p105.md`](../bench/p105/RESULTS-p105.md), SUPPORTED; quality and prefill: lane P106,
  [`bench/p106/RESULTS-p106.md`](../bench/p106/RESULTS-p106.md), NEUTRAL).** transformers uses `fla` /
  `causal_conv1d` when they are installed, and its torch path otherwise. For hybrid serving, install the read
  versions:

  ```sh
  pip install flash-linear-attention==0.5.2 causal-conv1d==1.7.0
  ```

  - **Speed.** On one RTX 5090, Qwen3.6-35B-A3B under decode graphs ran 536.5 tok/s against 472.7 on W16 (1.135×), and
    100.7 against 90.1 on W1 (1.118×). That saves 1.6 ms per step at one row and 3.3 ms at sixteen. fla alone carries
    82–83 % of the gain. Every bucket replays exactly as the padded eager step on the kernels.
  - **Correctness.** The paged path's error against transformers running the same kernels stays within 2× an
    all-attention control on every seed of a dense hybrid (`tests/test_linear_state_dense_parity_gpu.py`), on the real
    fp8 kernel.
  - **Quality: no measurable cost (P106).** Both paths ran in one process, compared teacher-forced on wikitext
    (16,384 prompt positions, 512 decode steps) on fp32 log-probs:
    - KL(torch ‖ kernels) 5.7e-3 nats on prompt positions and 4.9e-3 on decode steps, about the fp8 KV's own 4.43e-3
      (P97);
    - argmax agreement 0.969 and 0.973;
    - d_nll +3e-5 and −8e-4 nats.
  - **Prefill (P106).** TTFT at one request runs 1.124× the torch path's at 512 tokens, 1.106× at 2,048 and 1.101× at
    4,096. That is about 32 µs saved per prompt token, roughly 10 % of prefill.
  - **Caveat: token streams differ from the torch path's.** The kernels' arithmetic differs. About 3 % of positions are
    argmax near-ties that flip, so greedy decode diverges from the torch path's after the first one: graph tokens agreed
    with phase t's on 41–57 % of positions. In nats the difference is the one above.
  - **Caveat: chunked prefill depends on chunk boundaries.** fla's chunk kernel moves results by about 3–5e-3 relative
    with where a prompt is split. transformers' own chunked prefill drifts identically.
  - **History.** P103 and P104 ([`bench/p103/RESULTS-p103.md`](../bench/p103/RESULTS-p103.md),
    [`bench/p104/RESULTS-p104.md`](../bench/p104/RESULTS-p104.md)) stopped at their proving rentals on
    `tests/test_linear_state_gpu.py`. That test's single-seed tiny-MoE statistic is bimodal across seeds on every
    kernel set, the torch path included, so its pass is one draw. P105 gates on the dense multi-seed test instead.
- **Not yet done:** only Qwen3.6 has been read on a GPU.
