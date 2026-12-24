# Adapter portability: what a trained adapter means on each serving path

A LoRA adapter corrects one function: the base it was trained against, `Q_train(W)`, plus `s·B·A`. Serving it on any
other base representation `Q_serve(W)` changes what it corrects. The difference `Q_train(W) − Q_serve(W)` is generally
dense (full rank), so it is never free and never fits in the adapter's rank. Every train-to-serve combination below is
therefore labelled one of three ways:

- **exact by construction.** The served function is the trained one, up to the stated rounding.
- **bounded-loss (gated).** The served function differs in a known way. It may only be served behind a measured,
  registered gate, and never under an "exact" claim.
- **refused.** No path exists, or nothing can make it correct.

This is a matrix read from code. It measures nothing. Bounded-loss cells carry no number until their registered read
(the per-format retention premise and the cross-format read) produces one. For measured train/query storage-mode
transfer on the reference path, see [`MODE_DECOUPLED_ADAPTERS.md`](MODE_DECOUPLED_ADAPTERS.md). This document covers
the fast paged server (`serve_paged`), its arena, its levers and its fusions.

Code references are at experts4bit-qlora `4f81f055`, loggetta `90a7697` and grouped-nf4-gemm `c621596`.

## 1. What training produces

| fact | where |
|---|---|
| `QLoRASetup` defaults: `quant_type="nf4"`, `blocksize=64`, `r=8`, `alpha=16`, `adapter_dtype="bf16"`, `train_experts=True`, `train_attention=True`, `attn_4bit=False`. There is no rsLoRA or other scaling field. | `recipe.py:35-63` |
| **Scale** is `alpha / r` for experts and attention alike, applied to `F.linear(F.linear(x, A), B)` in the adapter dtype. | `lora.py:451`, `lora.py:778`, `lora.py:787-798` |
| **Expert base:** each expert is quantized with `F.quantize_4bit(..., blocksize, compress_statistics=False)`, giving an fp32 absmax, and `gate_up` is `cat(gate, up)`. | `_vendor/experts.py:412-417`, `loader.py:1806` |
| **Expert absmax is double-quantized by default** (`E4B_ABSMAX_DQ` unset means on) for resident `grouped_nf4` training at blocksize 64. The fp32 absmax is replaced by an 8-bit nested form, which is lossy against fp32. Expert offload and `TRAIN_ARENA` keep fp32. | `engines/fast.py:1008-1024`, `recipe.py:254-265`, `absmax_dq.py:288` |
| **Expert delta placement:** gate_up's delta is added **before** the SwiGLU epilogue; down's delta is added to the down projection's output. | `lora.py:676-700` |
| **`attn_4bit`:** `bnb.nn.Linear4bit(..., quant_type="nf4")` with bitsandbytes' defaults for blocksize and `compress_statistics` (blocksize 64, nested absmax), quantized on transfer to the GPU. Biased projections are refused. The repository states no determinism guarantee for re-quantizing the same weights. | `lora.py:953-998` |
| **Targets:** experts `gate_up_lora_{A,B}`, `down_lora_{A,B}` (`[E,r,·]`/`[E,·,r]`); attention `{q,k,v,o}_proj.lora_{A,B}` (`[r,in]`/`[out,r]`). The router, `lm_head` and the norms take no LoRA. A full-weight router run is not saved with the adapter. | `lora.py:459-462`, `lora.py:780-781`, `train.py:102-105` |
| **gpt-oss** experts are built bare by e4b's loader (biased, clamped, interleaved MXFP4), so e4b's trainer gives them no expert LoRA. Expert LoRA for that family is grouped-nf4-gemm's `mxfp4_qlora.ExpertsMxfp4LoRA`. | `loader.py:1295-1299`, `loader.py:1729-1735`, `lora.py:220-222` |

**Loggetta's export (`backend-adapter/1`)** writes `adapter.safetensors` and `adapter_manifest.json`. The manifest
carries `resolved_model_revision`, the full `setup` (so `alpha`, `r` and `attn_4bit`), per-file sha256 and per-tensor
shape and dtype (`loggetta/backends/experts4bit_adapters.py:69-80`). `load_adapter` rebuilds the training model at
that revision (`:139-140`).

The manifest does **not** record:
- whether the expert absmax was double-quantized;
- `E4B_TRAIN_FUSE_QKV`;
- the bitsandbytes version.

That is everything needed to rebuild `Q_train(W)` bit for bit, and §4 F1-F2 turn it into requirements.

## 2. What the paged server serves

`build_engine` (`serve_paged.py:1589-1764`), in order:
1. load (`:1643`, `load_moe_4bit_streaming(..., quant_type="nf4", arena=...)`);
2. placement;
3. the levers (`:1667`);
4. the fusions (`:1672`);
5. the dense GEMV route (`:1680`);
6. the int8 `lm_head` (`:1685`);
7. the KV, the runner and graph capture.

| fact | where |
|---|---|
| **No adapter support at this doc's pin** (from 0.57.0 the paged server serves ONE adapter, `E4B_PAGED_ADAPTER`, attention LoRA merged at load: see `SERVING.md` and the 0.57.0 changelog; section 3's merged-at-load row describes it). At the pin, the module docstring said "Not in v1: … adapters", and the config and requests had no adapter field. | `serve_paged.py:120`, `:605-650`, `:1846-1869` |
| **Attention is bf16** unless a lever is set. `E4B_SERVE_ATTN_INT4` (int4-b32, packed from the bf16 weight), `E4B_SERVE_ATTN_INT8` (per-row int8, no bf16 copy kept) and the `*_CALIB` levers (GPTQ-style, calibration-dependent) swap plain `nn.Linear` children of `*Attention` modules. | `serve_paged.py:1290-1357`, `engines/int4_attn.py:391-400`, `engines/int8_attn.py:5-7` |
| **Fusions read `.weight`:** `fuse_qkv` (Qwen3MoeAttention only) copies q/k/v into one `qkv_proj`; the dense GEMV route shares `.weight`. | `engines/qkv_fuse.py:105`, `:140-158`, `engines/dense_gemv_bw.py:46` |
| **The NF4 expert arena** is baked with `F.quantize_4bit(w, blocksize=64, quant_type="nf4")` over `cat[gate; up]`, with any nested absmax **dequantized to fp32** (or stored bf16 where that is lossless). Its index records `snapshot` (a path) and `quantizer` (kind, quant_type, blocksize, bnb and torch versions, absmax dtype). It records **no model revision**, and e4b never compares it with the served revision. | grouped-nf4-gemm `kernel/nvme_bake_nf4.py:128-146`, `:606-628`; `loader.py:1344-1346` |
| **int4 expert stores** (`E4B_SERVE_EXP_INT4`) are repacked from the checkpoint at load, all-VRAM only. gpt-oss keeps its native MXFP4 blocks. | `serve_paged.py:1309-1333`, `engines/int4_experts.py:456-623` |
| **The int8 `lm_head`** (`E4B_INT8_HEAD_BW`, default on for `qwen3_moe`) rounds the head in place. That changes the served base's head whether or not an adapter is present, but adapters never touch `lm_head`. | `serve_paged.py:212-214`, `engines/int8_head_bw.py:13-21` |

## 3. The matrix

### Attention (q/k/v/o)

**These labels are per module.** Every attention adapter was trained inside a whole model whose experts were
`Q_train(experts)`. The served model as a whole computes the trained function only when the expert base matches too.
Under the default training run (double-quantized expert absmax) and today's fp32-absmax arena, it does not (F1). So an
attention-only adapter that is exact at its own projections still runs inside a **bounded-loss** whole model until
one of these holds:
- the expert recipe matches, by a training preset or an arena variant;
- a registered read prices the difference.

A `backend-adapter/1` manifest does not record the absmax form, so a v1 adapter's expert base is **unverified**,
not known to match.

| trained on | served on | label | why |
|---|---|---|---|
| bf16 W (`attn_4bit=false`) | bf16, merged at load before the levers and fusions | **exact by construction**, numerically not bitwise | The same function, with two numerical differences. (1) Merging rounds each merged weight `W + s·B·A` (computed in fp32) once to bf16; that error is reported per projection, never assumed. (2) Training ran the delta UNMERGED, `base(x) + s·B(A(x))` in the adapter dtype (`lora.py:787-788`), with its own roundings, which the merge removes. So outputs are not bitwise equal to training's even at merge error 0. `fuse_qkv` and the GEMV route then copy or share the merged weight exactly. |
| NF4 (`attn_4bit=true`) | the dequantized `Q_train(W)` rebuilt at load, plus `s·B·A`, in bf16 | **exact by construction, conditional**: only if the rebuild matches training's `Q_train(W)` by fingerprint; **refused** otherwise | The correction was learned against `Q_train(W)`. A rebuild needs bitsandbytes' recipe (blocksize 64, nested absmax) and a reproducible quantize. Neither is recorded or guaranteed today (§1), hence a fingerprint check against values recorded at training. |
| NF4 (`attn_4bit=true`) | raw bf16 W, plus `s·B·A` | **bounded-loss (gated)**; refused until a read prices it | It serves the adapter on a base it never saw. The mismatch `W − Q_train(W)` is dense. |
| either | int4 / int8 / calibrated attention levers | **bounded-loss (gated)**; refused until a read gates it | The lever re-quantizes the merged weight, so the correction is rounded with the base. The calibrated levers also depend on their calibration set. |
| biased projections (gpt-oss) | bf16, merged | as the bf16 row, with the bias untouched | `attn_4bit` is refused for biased projections at training, so only the bf16 row applies. Whether a given run attached attention LoRA is read from its tensors. |

### Experts (gate_up, down)

| trained on | served on | label | why |
|---|---|---|---|
| NF4, absmax **fp32** (`E4B_ABSMAX_DQ=0`, expert offload, or `TRAIN_ARENA`) | the NF4 arena of the same revision and recipe, via a fused low-rank epilogue (gate_up delta before SwiGLU, down delta after) | **exact by construction**, once that epilogue exists (it does not today), with the base confirmed by fingerprint | Both sides make the same call: training's `F.quantize_4bit(..., blocksize=64, compress_statistics=False)` (`_vendor/experts.py:412-417`) and the bake's `F.quantize_4bit(w, blocksize=64, quant_type="nf4")` with bitsandbytes' default `compress_statistics=False` (grouped-nf4-gemm `nvme_bake_nf4.py:135`), both with fp32 absmax. A per-adapter fingerprint turns that into a check. The delta lands where training put it. |
| NF4, absmax **double-quantized** (**the default**) | the NF4 arena (fp32 absmax) | **bounded-loss (gated)**, **not exact** | The arena dequantizes with the fp32 absmax, and training saw the 8-bit nested one. `Q_train(W) ≠ Q_serve(W)` by the absmax rounding, in every block. |
| NF4, either absmax | a re-quantized merge `Q_target(Q_train(W) + s·B·A)`, into NF4, int4-b32 or MXFP4 | **bounded-loss (gated)** | Re-quantization can round a small delta away. Its retention is what the per-format premise measures. On the one real adapter measured (change 8 % of the weights), an NF4 merge keeps 72 % of the change; made half as strong it keeps 18 %, a quarter 2 % ([`bench/d0/strength`](../bench/d0/strength/README.md)). The merge writer warns below 50 %. For NF4 the merge is an arena (`experts4bit_qlora.merged_arena`, `bench/d0/ARENA-DESIGN.md`), served only under the opt-in `E4B_PAGED_MERGED_ARENA=1` with the adapter it was merged from (refusal 13 otherwise), until the registered served read gates it. |
| NF4 | int4 expert stores or MXFP4 at serve time, with no merge | **refused** | Without a merge, the delta is simply not applied. |
| any | today's paged server | **refused** (no expert-LoRA path; refusal 1) | Arena loads build bare experts unless `arena_train=True`. A nonzero expert `B` refuses at startup, never silently dropped. The one exception is the merged arena above: the delta is already in its rows, and refusal 13 has matched the adapter to it. |
| gpt-oss, e4b's trainer | any | not applicable | e4b builds the experts bare, so no expert LoRA is trained. |
| gpt-oss, grouped-nf4-gemm's `ExpertsMxfp4LoRA` | today's paged server | **refused** | There is no expert-LoRA path on the paged server, and its own matrix row belongs to the MXFP4 expert path when one is built. |

### Other modules and conditions

| case | label | why |
|---|---|---|
| router, norms, `lm_head` deltas | **refused** | No LoRA is trained on them, and a full-weight router run is not saved with the adapter. |
| the base revision differs from `resolved_model_revision` | **refused** | The adapter corrects one base. `load_adapter` pins it, and the paged server must compare its own base, including the arena, which records no revision today. |
| `quant_type` or `blocksize` differs from the arena's `quantizer` | **refused** | A different `Q_serve(W)`. |
| a manifest without `resolved_model_revision`, or an unknown recipe | **refused** | Nothing to verify against. |
| placement (resident vs host-streamed arena rows) | **no change** | The same arena bytes are read wherever they live. Placement moves data, not math. |
| the int8 `lm_head` default | **allowed**: a base-serving property, reported | It is weight-only, per-row int8 with no activation calibration (each row's scale comes from its own absmax), on a module no adapter touches. So it is identical to the base server's, and the server reports it in `base_match`. A lever that depends on base-model calibration (the `*_INT4_CALIB` levers, the head's included) is refused under an adapter, because an adapter shifts the activations that calibration was fit to. |
| e4b's reference server (`serve.py`, `.pt` adapters) | **out of scope** | It cannot read `backend-adapter/1`, its files carry no `alpha` ("must match by convention", `serve.py:222-223`), and it checks no revision. The reference arm for a cross-format read is `loggetta.load_adapter`. |

## 4. What this asks of the work that follows

- **F1. The expert absmax mismatch.** Today's default training (double-quantized expert absmax) never serves exactly
  on today's arena (fp32 absmax). That holds for an expert adapter, and for the whole model around an attention-only
  adapter. Before any expert path ships, one of two things must change:
  - an arena variant that bakes the double-quantized absmax;
  - an explicit "servable" training preset with `E4B_ABSMAX_DQ=0`.

  Otherwise expert serving stays bounded-loss, behind the retention gate.
- **F2. The manifest must record the recipe** (`backend-adapter/2`): the expert absmax form, `E4B_TRAIN_FUSE_QKV`,
  the bitsandbytes version and, per quantized module, a fingerprint of `Q_train(W)`. Without these, the
  "exact, conditional" attention row cannot be verified.
- **F3. The arena must record its source revision,** so the server can refuse a mismatch rather than trust a path.
- **F4. Each serving lever that re-quantizes weights** (the attention int4/int8/calibrated levers, int4 expert
  stores) is refused under an adapter until a registered read gates it.
- **F5. Exactness is reported, never assumed.** The merge reports the max |merged − (W + s·B·A)| per projection, and the
  attention rebuild reports its fingerprint match.

## 5. What this does not say

- No cell carries a measured number. "Bounded-loss" means a gated read decides, not that the loss is small.
- Nothing here covers model types beyond those named, multi-adapter or per-request serving, or training-quality questions.
  Those belong to the registered reads that follow.

## 6. The manifest that makes it verifiable: `backend-adapter/2`

`backend-adapter/1` records the training setup and the base revision. It does not record what the base was quantized
to, so the server cannot check the base it serves against the one the adapter was trained on (F2). `backend-adapter/2`
keeps every v1 field and adds the ones below. The one field list lives in code, `experts4bit_qlora/adapter_schema.py`
(`V2_FIELDS`), which Loggetta's writer and e4b's reader both cite. It is defined for `backend="experts4bit"` only: a
`/2` manifest from another backend (dense) is refused by name until a section for it is added here.

| field | what it records | what it proves | what it does not prove |
|---|---|---|---|
| `expert_absmax` | the expert absmax form training resolved (`fp32` or `double-quantized`), from the runtime's own record (`FAST_TRAIN_STATS["absmax_dq"]`), never the environment | which absmax form the adapter's experts were trained against | that a server's arena matches it; the fingerprint checks that |
| `train_fused_qkv` | how many attention modules training fused into one q/k/v projection (`TRAIN_QKV_STATS`) | how training ran its attention (equal to rounding, not bitwise) | nothing about the served model |
| `attn_quant` | the attention base as built: `bf16`, or `bnb4` with quant_type, blocksize and nested statistics | which recipe a rebuild of `Q_train(W)` needs | that a rebuild matches; the attention fingerprint checks that |
| `versions` | bitsandbytes, torch, grouped-nf4-gemm, transformers and experts4bit-qlora as imported at training | what to install to reproduce | that another version quantizes identically |
| `lora_scale_applied` | the LoRA scale the attention and expert modules held, read from them (`adapter_schema.lora_scale_applied`) | the scale the merge must use, checked against the setup's alpha/r | nothing beyond that |
| `fingerprints` | per scope (`attention`, `experts`): `scheme_id`, `sha256`, the module count and the seconds it took | see below | see below |
| `run_id`, `created_at` | the producing run and the manifest's UTC time (writer-side) | provenance: the reader refuses a `run_id` that is not a non-empty string and a `created_at` that is not a real `YYYY-MM-DDTHH:MM:SSZ` time | nothing about the weights |

`prepare_qlora_training` adds `expert_absmax`, `train_fused_qkv`, `attn_quant`, `versions` and `lora_scale_applied` to
its report AFTER `enable_fast_train` has run, which is where the absmax form is resolved and q/k/v are fused. The writer
copies them from that report.

### The fingerprint: `quant_fingerprint(model, scope)`, scheme `qfp-v1`

One function, `experts4bit_qlora.adapter_schema.quant_fingerprint`, called by the writer on the training model and by a
reader on the served one. It hashes the base in its CANONICAL form, what dequantize computes, never the storage form.
- **One base, one fingerprint.** Training's fused q/k/v path stores the same NF4 weights with an expanded fp32 absmax,
  and the unfused path with nested 8-bit statistics. Both dequantize bit for bit the same, so they fingerprint alike.
- **A different base, a different fingerprint.** A double-quantized expert absmax and an fp32 one dequantize
  differently, so they fingerprint differently. That is F1 made checkable.

**qfp-v1 pins:**
- **Records:** one per module in scope, sorted by module name (UTF-8 code points). A module's name is its path in the
  model, with or without a LoRA wrapper (an expert stack held as `ExpertsLoRA.base` is named as the served model names
  it).
- **The line:** `name TAB kind TAB shape TAB blocksize TAB sha256(data) TAB sha256(absmax) TAB sha256(code)`. The
  fingerprint is the sha256 of the lines joined by `\n`, with a trailing `\n`.
- **`kind`:**
  - `bnb4:<quant_type>`, a bitsandbytes 4-bit linear: `data` is its packed uint8 bytes; `absmax` is the fp32 absmax as
    `dequantize_4bit` computes it (`dequantize_blockwise(absmax, state2) + offset` when nested); `code` is its fp32
    code table.
  - `dense:<dtype>`, a plain linear: `data` is its weight's bytes, and `absmax` and `code` are empty.
  - `experts<bits>:<quant_type>:<gate_up|down>`, one projection of an expert stack: `absmax` is the full fp32 absmax
    (`absmax_dq.expert_absmax_fp32`); `data` is the first and last `EXPERT_SUBSET_BYTES` (64 KiB) of the stack's
    flattened packed storage, or all of it when smaller; `code` is the fp32 code table.
- **Serialization:** `shape` is the logical shape as decimal integers joined by `x` (an expert stack is `E x N x K`).
  `blocksize` is a decimal integer, `0` for dense. Every tensor is hashed as its contiguous little-endian bytes.

**What each scope proves:**
- **`attention`:** every attention projection's base, in full. Two models with the same attention fingerprint
  dequantize every attention weight to the same values.
- **`experts`:** the full absmax of every stack, plus a fixed byte sample. That is a recipe check: a quant_type,
  blocksize or absmax-form mismatch anywhere changes it. It is not a content proof of the packed bytes outside the
  sample (a test flips one and shows the fingerprint unchanged).

A change to any rule above is a new scheme, not an edit of `qfp-v1`. A reader refuses a scheme it does not know
(`adapter_schema.KNOWN_SCHEMES`) rather than compare unlike hashes.

**Cost.** Hashing reads about 0.5 GB of attention NF4 and about 1.9 GB of expert absmax on Qwen3-30B-A3B (estimates
from the shapes). The real cost is measured at save time, recorded per artifact in `fingerprints.<scope>.seconds`, and
quoted from the registered cross-format read (PA-4), never assumed.

**Where the bytes come from.** `adapter_schema.expert_line` and `adapter_schema.linear_line` are THE canonical
functions. Every writer and every reader (PA-1's arena reader included) MUST compute its lines through them, and PA-1's
arena-versus-training test enforces that for the reader. `quant_fingerprint(model, scope, *, source)` only looks the
tensors up, in one of three sources:
- **`resident`, training with resident experts:** the module's own tensors. An evicted placeholder is refused, and
  the message names `offload_homes`.
- **`offload_homes`, training with expert offload:** each stack is read where its bytes live: resident when staged, and
  its host home when evicted (the same substitution `state_dict` makes). So offload and resident training fingerprint
  alike. A stack with no readable host copy is refused by name, never hashed as empty.
- **`arena`, serving (PA-1):** the paged server's expert stacks are meta-backed, and the bytes live in the arena. So
  the reader's expert fingerprint is computed from the arena's packed bytes and absmax, through the same function:
  `quant_fingerprint(model, "experts", source="arena", arena=<path>)` reads each layer's rows at the offsets the arena
  index records (`rows`, and each segment's `seg_off` / `length`), the k-th expert stack being arena layer k. Its tests
  (`tests/test_adapter_fingerprint_serve.py`) bake a tiny MoE with grouped-nf4-gemm's own `bake_nf4` and require the
  arena-side fingerprint to EQUAL the resident one, and, where `nvme_residency`'s reader runs (Linux), require the
  hashed bytes to equal the bytes that reader hands the server. Training and the bake quantize the same way
  (`quantize_4bit(w, blocksize=64, nf4)` per expert on `cat([gate, up])`), so an fp32-absmax-trained adapter verifies.

**What the reader does with it today.** e4b's paged server verifies a `/2` directory:
- the v1 checks;
- every `V2_FIELDS` entry present;
- the fingerprint scopes the adapter requires: `experts` always, `attention` whenever it carries attention LoRA;
- a known scheme, a sha256, a positive module count and a measured duration per fingerprint;
- the applied attention scale equal to alpha/r.

After the load, and BEFORE the attention LoRA is merged (the merge rewrites those weights) or any lever touches a
module, it compares each fingerprint the manifest records with the served base's (`adapter_dir.fingerprint_check`):
- **attention:** `quant_fingerprint(model, "attention")` on the served model. A mismatch is **refusal 11**, with no
  override: the LoRA would be merged into weights it was not trained on.
- **experts:** the arena source above. A match reads `base_match.experts = verified (qfp-v1 ...)`. A mismatch is
  **refusal 12**. `E4B_PAGED_ADAPTER_ACCEPT_BASE_MISMATCH=experts` serves it anyway, reported in `/health` as
  `mismatch (served under ...)`; `E4B_PAGED_ADAPTER_ACCEPT_UNVERIFIED_BASE` never covers a MEASURED mismatch.
- **the double-quantized training form, and where it is reachable:** training double-quantizes the expert absmax
  only under `expert_kernel=grouped_nf4`, which requires `train_experts=true` (the recipe refuses it otherwise). So a
  dq-trained adapter always carries expert LoRA, and the paged server refuses it with **refusal 1** before this check
  runs. An attention-only adapter, the kind this server serves, keeps the fp32 absmax by construction and verifies by
  its plain fingerprint. The dq branch below (refusal 12 as the dq-vs-fp32 case, F1, with the override) is reachable
  for a `/2` manifest whose expert LoRA is all zero, and serves the expert-serving path to come. Its tests guard that
  path.
- **the fp32 source fingerprint:** a dq-trained adapter's expert fingerprint never equals the fp32 arena's (F1).
  So `compress_expert_absmax_` hashes each stack's FULL fp32 absmax BEFORE compressing it, and the experts fingerprint
  carries `fp32_source`: `{"sha256", "absmax_by_stack"}`, the same qfp-v1 digest with each compressed stack's fp32
  absmax (every other line unchanged), and that absmax's hash per `<stack>.<which>`. It is the fingerprint the base
  had in fp32, so the server compares it with the arena's `sha256` exactly:
  - **equal:** `base_match.experts = verified (source, qfp-v1 ...); trained on double-quantized absmax, served on fp32
    absmax`, served WITHOUT an override. It proves the served BASE is the trained one. It does NOT prove served ==
    trained: the served absmax is fp32 and the trained one was double-quantized, a declared recipe difference whose
    quality effect is UNREAD (D0's cells repack a merged expert delta; they do not read an adapter served on the other
    absmax form, so they do not bound it). That read is a lane of its own.
  - **different:** refusal 12, naming the first stack whose absmax differs; the arena was not baked from this base.
  - **absent** (a `/2` manifest written before the record): refusal 12 as the dq-vs-fp32 case; retraining with a
    release that records it, or at `E4B_ABSMAX_DQ=0`, verifies.

  Why a recorded hash and not a re-compression on the server: the compression's offset is `flat.mean()` on the
  training device, and torch's CUDA reduction splits by the device's SM count, so its fp32 rounding can differ between
  GPU models; the offset is added to every dequantized value. An absmax is a max over 64 weights: exact and
  order-free, so the fp32 absmax's hash should not depend on the device that computes it. What is TESTED is the CPU:
  training's quantizer and the bake reach the same bytes on a real `bake_nf4` arena (CI). A CUDA-trained adapter
  against a CPU-baked arena is read by the GPU smoke before this ships; until that record exists, the cross-device
  claim is the argument above, not a reading.
- `/health` carries `adapter.fingerprints`: per scope, the trained and served sha256, the module counts, the seconds and
  the status.

A v1 manifest records no fingerprint: its expert base stays unverified, refusal 9, with the same named opt-in as before.
An `attn_4bit` adapter stays refused, refusal 8.

## 7. Exporting to the PEFT layout (SGLang)

`python -m experts4bit_qlora.adapter_peft ADAPTER_DIR OUT_DIR` writes a verified adapter directory as a PEFT LoRA
directory (`adapter_model.safetensors`, `adapter_config.json`) that SGLang's MoE LoRA loader reads. It also writes
`e4b_export.json`, the provenance: the source adapter and manifest sha256, the expert absmax form and the scale. The
tensors are copied, never recomputed or cast. SGLang references are at its tag `v0.5.23`.

| e4b tensor | PEFT key (same shape) | how SGLang reads it |
|---|---|---|
| `<stack>.gate_up_lora_A` `[E, r, hidden]` | `base_model.model.<stack>.gate_up_proj.lora_A.weight` | a 3-D gate_up `lora_A` whose first dimension is E is per-expert (`srt/lora/lora_manager.py:764-798`); a stacked gate_up `lora_A` is repeated to `2r` (`srt/lora/lora.py:490-498`) |
| `<stack>.gate_up_lora_B` `[E, 2·intermediate, r]` | `...gate_up_proj.lora_B.weight` | kept as stacked, gate rows first, as training's `proj.chunk(2)` splits them |
| `<stack>.down_lora_{A,B}` `[E, r, intermediate]`, `[E, hidden, r]` | `...down_proj.lora_{A,B}.weight` | per-expert |
| `<proj>.lora_{A,B}` (attention) | `base_model.model.<proj>.lora_{A,B}.weight` | SGLang stacks q, k and v into `qkv_proj` |

`adapter_config.json` carries:
- the setup's `r` and `lora_alpha`. SGLang applies `lora_alpha / r` to every module, as training did.
- `use_rslora: false`;
- the base model id and `resolved_model_revision`.

**Refused, naming the reason (exit 2):**
- a directory that does not verify (refusal 7);
- no `resolved_model_revision`;
- tensors that are neither attention nor expert LoRA;
- an incomplete or inconsistently shaped expert stack;
- a non-gated expert stack: SGLang gives it a single-slot buffer, which the export does not map;
- a one-expert stack. SGLang reads a first dimension of 1 as its shared-outer form, a different parameterization in
  which gate_up's `A` and down's `B` are shared by every expert.
- an attention layer whose q/k/v LoRA lacks q or v. SGLang stacks q, k and v and reads v whenever q is present,
  zero-filling only a missing k. It stacks nothing for a layer without q (`srt/lora/lora.py:281-306`).
- a `lora_scale_applied` that is not `alpha / r`;
- an output path that is not a new or empty directory.

**What is tested, and what is not.**
- `tests/test_adapter_peft.py` runs `ExpertsLoRA`'s own forward on an NF4 stack quantized on the CPU. It then
  recomputes that forward from the exported files, laid out the way SGLang's loader lays them out, on the same
  dequantized base. The two agree to fp32 rounding.
- Each wrong layout fails that comparison: gate and up swapped, experts permuted, alpha doubled, the down delta
  dropped.
- This checks the export against SGLang's documented layout, not against SGLang running. Serving parity is UNREAD.

**On SGLang, the served function is never bit-exact; how close it gets depends on the base.**
- SGLang serves an unquantized base or one of its own quantized formats (FP8, compressed-tensors, ModelOpt NVFP4 through
  Marlin), never NF4. So §3's expert rows apply.
- On a served base equal to training's `Q_train(W)`, the served function is the trained one up to two things: the
  rounding of the factors into SGLang's serving-dtype LoRA buffers (`srt/lora/mem_pool.py:633-709`), and kernel
  arithmetic. On SGLang that base is a bf16 checkpoint of training's own dequantized experts, up to the dequant rounding
  path.
- On any other base it is bounded-loss.
- SGLang's MoE LoRA refuses expert biases, clamped or alpha-scaled SwiGLU, and any activation but SiLU and ReLU2
  (`srt/lora/moe/runner.py:239-258`). So a gpt-oss or DeepSeek-V4 export does not load there. The manifest records no
  architecture, so the export cannot refuse those itself.
- On an RTX 5090 or 4090, routed MoE LoRA runs with `--lora-backend triton_v2 --moe-runner-backend lora_triton`
  (`srt/lora/layers.py:1089-1094`). SGLang's CuTeDSL MoE LoRA kernels are built for sm90 and sm100 only.
