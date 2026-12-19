# P44 — SERVING QUALITY INSTRUMENTS: what would license the measured-but-unlicensed levers on OLMoE, Gemma-4, gpt-oss and Mixtral (pre-registered 2026-09-19, before any box is rented)

Work item: a control-plane change (throughput + training campaign). Lineage: bo7 (`e4b.serve.census.bo7.*`) measured every family's fastest arm but could license only Qwen3's and Granite's positions; the register's own reading of the gap (`finding_throughput_census_bo7`): *speed parity is measured everywhere, licensing lags — the next levers are quality instruments, not kernels.* This lane builds the instruments and runs the gates. It changes no kernel and no default.

## What is measured but unlicensed, and why (from the register)

| family | fastest measured arm | over NF4 (B=1 / B=16) | why unlicensed |
|---|---|---|---|
| OLMoE-1B-7B | `int4all` (RTN int4 experts + calibrated attention + folds) | ×2.07 / ×2.29 | one K8 text (wikitext) only; the two-text clause for calibrated packs (#386) never applied; c4val1 never scored |
| Gemma-4-26B-A4B | `int4_r1epi` | ×1.71 / ×1.70 | **no instrument**: K8 unreadable on this family (±0.1–0.27 "chaos band", `e4b.parity.gemma4.no-reference`, #359) |
| gpt-oss-20b | `store_r12` (native MXFP4 GEMV for single rows) | ×1.29 / — | **no instrument**: wikitext K8 *improves* under quantisation (OOD flattery, −0.13…−0.17 nats), so a pass there is not evidence |
| Mixtral-8x7B | `all` | ×2.60 / ×1.96 | K8 FAIL (+0.116 c4val1; calibrated stack FAIL +0.077 wikitext) |
| Granite-3.1-3B | `calibexp_r12epi` | ×2.16 / ×2.09 | K8 FAIL (c4val1 +0.387; RTN int4 experts +0.063 > 0.05) |

## Two lanes

### P44-a — OLMoE two-text K8, and the per-expert residual census for Granite / Mixtral (one RTX 5090)

The K8 machinery as bo5/bo6/bo7 ran it (`bench/hybrid-g9/step_decomp.py --ppl-source {wikitext,c4val1}`, `k8_bake.py`, the registered 8192-step window, `experts4bit_qlora.k8_gate.verdict` with the 0.05 ppl budget: two-sided for RTN, one-sided for calibrated packs and the negative side trusted only when the calibration text differs from the scoring text — unchanged).

Arms (each a K8 row on BOTH texts):
1. OLMoE `nf4` (control, the licensed position) — wikitext + c4val1.
2. OLMoE `int4all` (RTN) — wikitext + c4val1. **Licenses** iff |Δ| ≤ 0.05 ppl on both.
3. OLMoE `calibexp_all` — the streamed 64k sequential calibration that licensed Qwen3 (bo6c's recipe, `finding_sequential_calibration_closes_the_int4_expert_gap`), calibrated on wikitext-train, scored on wikitext + c4val1. **Licenses** iff Δ ≤ +0.05 on both (one-sided); a negative Δ on wikitext is not trusted (same-domain), a negative Δ on c4val1 is recorded as the OOD-flattery tell.
4. Granite `calibexp_r12epi` and Mixtral `all` — **not re-gated** (their FAIL rows stand; no re-registration out of dissatisfaction). Instead a **per-expert residual census**: for every expert, the GPTQ (or RTN) reconstruction error of its packed rows against the bf16 expert on the calibration activations (`||W_q X − W X||_F / ||W X||_F`, per expert, per layer), written as a row per expert. This is the data a per-expert NF4 fallback (a third method in the recorded gptq/rtn assignment, #530) would be built on; **no fallback is built or gated here**.

### P44-b — a KL-from-bf16 instrument for the families K8 cannot read (one 80 GB-class card)

The instrument exists and is validated (`bench/kl_fidelity.py`, K0 controls: self-KL 0.0, single-byte perturbation detected, analytic second-order agreement 1.0000; `bench/KL-FINDINGS.md`): `KL(P_ref ‖ P_test)` token-weighted over the full vocabulary, fp64, teacher-forced on the frozen 200-prompt set (`bench/kl_prompts.py`, sha256 `eaa7792260b3f10d…`; strata general 72 / technical 55 / code 55 / longctx 18, **reported per stratum**). What this lane adds is a driver (`bench/p44/kl_serve.py`) that scores e4b's SERVING stacks — the arms bo7 timed — against the family's **bf16 reference resident on the same card**, and a registered reading rule.

Arms (each a KL row per stratum against the bf16 reference):
- Gemma-4-26B-A4B-it: `nf4` (control), `r1epi` (the licensed position: exact arithmetic, so its KL must equal `nf4`'s to fp64 noise — an instrument control), `int4_r1epi` (the candidate), `calattn_r1epi`.
- gpt-oss-20b: the reference is the **dequant path of the same shipped MXFP4 bytes** (there is no bf16 original; `kl_paths.py`'s rule, stated on every row): `nf4_r12` (control), `store_r12` (the candidate).
- Mixtral-8x7B-Instruct (bf16 reference 93 GB does NOT fit an 80 GB card resident): **NOT_RUN by registration**; its K8 FAIL stands.

**Reading rule (registered):** a candidate arm **licenses** iff, on every stratum, `KL(bf16 ‖ candidate) ≤ 1.10 × KL(bf16 ‖ nf4 control)` and pooled `KL(bf16 ‖ candidate) − KL(bf16 ‖ nf4) ≤ 0.005` nats/token. The band is relative to the family's own NF4 (the licensed position), so it asks "does the lever cost more knowledge than NF4 already costs", not "is 4-bit free". KL is a fidelity instrument, not a downstream predictor (`KL-FINDINGS.md`): a licence from this rule is labelled `licensed_by: kl-vs-bf16` in the register, distinct from a K8 licence, and the site renders the label.

## Registered predictions (falsifiable)

- **P1** (OLMoE `int4all`): FAILS the two-text gate on c4val1 (|Δ| > 0.05) — RTN int4 experts failed it on Qwen3 (+0.063) and Granite (+0.063); OLMoE's 1B-active experts are in the class Granite's are.
- **P2** (OLMoE `calibexp_all`): PASSES both texts one-sided (the Qwen3 recipe transfers) — if so, OLMoE's licensed position moves from NF4 to the calibrated stack (bo7 measured ×2.07 / ×2.29 for `int4all`; the calibrated pack's speed is the same kernels — "calibration buys quality not speed").
- **P3** (Granite census): the residual distribution is heavy-tailed — ≤ 10 % of experts carry ≥ 50 % of the summed reconstruction error (the premise of a per-expert fallback). Refuted → a per-expert fallback cannot work and the lever is closed.
- **P4** (Gemma-4 `r1epi` control): KL equals `nf4`'s to < 1e-4 nats on every stratum (exact arithmetic).
- **P5** (Gemma-4 `int4_r1epi`): licenses under the reading rule (per-stratum ≤ 1.10× and pooled Δ ≤ 0.005).
- **P6** (gpt-oss `store_r12`): licenses — the MXFP4 store serves the released bytes exactly for single rows, so its KL against the dequant reference should be at the instrument's floor (< 1e-3 nats) — and the row is the first quality verdict for this family that is not OOD flattery.

## Decision rules

Every licence here is a register row with its receipt, `licensed_by` naming the instrument, and the position document moves only when a row licenses; a FAIL is a row. P3 refuted closes the per-expert-fallback lever (LATER item retired with a receipt). No gate, threshold or existing value moves; the KL reading rule is NEW and applies only to families with no K8 instrument.

## Budget and STOP rules

| run | class | $/h ceiling | guard | estimate |
|---|---|---|---|---|
| `p44-a-olmoe` | RTX 5090 | 0.65 | 4 h | $2.60 |
| `p44-b-kl80` | H100 NVL (≥ 80 GB) | 3.10 | 3 h | $9.30 |

Both under the $35 cap. STOP: a card not of the class (refused before install); egress < 20 MB/s (refused, host-limited); the K0 controls failing on the box (no KL row is produced; the instrument's own rule); a fetch alarm. A second host-limited draw on a lane → stop and report.

## Receipts

`receipts/experts4bit-qlora/<date>/<run_id>/`; the register rows under `e4b.serve.p44.*`; `bench/p44/RESULTS-p44.md` quoting only the rows. Harness: `bench/p44/kl_serve.py` (P44-b driver; PR after this pre-registration), the census script `bench/p44/expert_residuals.py`, box/controller runners in the K14 pattern. Amendments dated below, before the data they touch.

## Amendments

### Amendment 1 (2026-09-19, before any box is rented) — harness facts the registration got wrong or left open

1. **K8 window = 2048 steps, not 8192.** Every registered K8 row this lane re-gates or compares against (bo5, bo6, bo7,
   p37, p42: `--ppl-steps 2048 --b1d-loop eager --no-fuse-qkv`, `--prompt-len 512 --gen-tokens 16`) scored a
   2048-step window; the "8192-step window" above was a misstatement of the protocol, corrected here before data.
   `k8_gate.verdict` refuses to pair arms of different step counts, so the two texts inside P44-a share 2048 and the
   deltas are read against the same-window rows on record.
2. **P44-b's scorer is DECODE-SHAPED on both sides** (`kl_fidelity.decode_teacher_forced_logits`: one token per
   forward, KV cache). The arms are serving stacks whose levers engage only at T == 1 (the int4 attention GEMV,
   the glue folds, the router epilogue, the MXFP4 store's single-row route); the prefill scorer would report 0.000
   for every one of them and that would mean "never ran". The reference's per-prompt logits are computed once,
   cached to disk in the model's own output dtype (lossless) and the reference is freed before any arm is built, so
   the bf16 Gemma-4 and a served arm never share the card. Every row records the scorer; every arm records an
   engagement census (Int4Linear count, int4 expert layers, fusion patch counts) and a set lever that engaged nothing
   refuses the row.
3. **P44-b guard 3 h → 4 h ($9.30 → $12.40 at $3.10/h; still under the $35 cap).** Decode-shaped scoring is ~30k
   single-token forwards per side per family; the HF bf16 reference at that shape is the slow side (≈ 25–40 ms/step
   on a 26B-A4B MoE in eager HF), and Gemma-4's 52 GB fetch alone can take 45 min at the 20 MB/s floor.
4. **Calibration text, stated exactly.** `calibexp_all` (OLMoE) calibrates on **wikitext-2 train** with the streamed
   64k sequential recipe (`E4B_SERVE_EXP_INT4_CALIB=1 E4B_CALIB_NSEQ=128 E4B_CALIB_SOURCE=wikitext`); the hook shares
   one source, so that arm's int4 attention pack is wikitext-calibrated too (bo7's timed `calibexp` arms used C4) —
   calibration text only, same kernels, same speed. `int4all`'s attention calibrates on C4 as bo7's timed arm did.
   `k8_gate.verdict(..., calibrated=True, calibration_domain="wikitext")` for `calibexp_all`; two-sided for `int4all`.
5. **Census activations.** Granite's census runs on the hook's default calibration set (32 × 512 C4 tokens — the set
   its timed `calibexp_r12epi` calibrated on) and reads GPTQ residuals where the recipe would pack GPTQ; Mixtral's
   timed arm `all` is RTN and has no calibration set of its own, so its census runs on the same 32 × 512 C4 tokens
   and reads RTN residuals. P3's statistic is read per family on its own method.
6. **Model revisions pinned** (resolved from the Hub on 2026-09-19): OLMoE `7f1c97f4…`, Granite `a0278068…`, Mixtral
   `eba92302…`, Gemma-4 `4d7ae498…`, gpt-oss `6cee5e81…` (`bench/p44/serve_stack.py:MODELS`). Kernel pin: gnf4
   v0.31.0 (`24f8c9fb…`), the consumer CI pin.
7. **The lane hook is P42's, referenced not copied** (`bench/p42/hook/usercustomize.py`, hook v7), staged as `hook/` on the box and pinned by hash in both `staged-*.sha256`.
8. **Arm table in one place.** `bench/p44/serve_stack.py` carries bo7's arm definitions; the K8 shell arms take their
   environment from it and the KL/census drivers build the served model through it, so a K8 row and a KL row of the
   same arm name are the same flags.

Nothing above moves a prediction, a threshold or a reading rule.

### Amendment 2 (2026-09-19 ~04:00Z, after run 2 of P44-b and before run 3) — the hook arms at process start; two instrument controls

Run `p44-b-kl80-2` (H100 NVL, instance redacted-df5940a1, ≈ 24 min, receipt 6c668b9): K0 passed on the box; the Gemma-4 reference (bf16,
`Gemma4ForConditionalGeneration`) was scored decode-shaped over the 200 prompts (5,879 tokens, 303 s); the `nf4` and `r1epi`
arms produced rows; `int4_r1epi` and `calattn_r1epi` were REFUSED by the lever check ("the hook did not apply"); the gpt-oss
family produced nothing (its reference check refused a correct dequant). Three facts, three fixes, no rule moved:

1. **The lane hook arms itself only when a lever flag is set when the interpreter starts** (`bench/p42/hook/usercustomize.py`
   wraps `enable_hybrid_tier` inside `if E4B_SERVE_EXP_INT4 or …` at import). `kl_serve.py` switched the env per arm inside one
   process, so no lever ever applied — the engagement census caught it and refused the rows, as designed. Fix: the parent scores
   the reference once (no lanes) and spawns **one child process per arm** with the arm's env set before Python starts; the child
   asserts its env, builds, checks engagement, scores, writes a partial receipt the parent merges. Every K8/speed arm this campaign
   ran had its env at process start; the KL driver now does too.
2. **transformers 5.x drops `quantization_config` from the config once it has dequantised**, so a check on the config refused the
   correct gpt-oss dequant reference. The proof is now the weights: no packed byte tensor remains and every expert tensor is bf16.
3. **The two rows that WERE measured read KL(bf16 ‖ nf4) = 1.109 and KL(bf16 ‖ r1epi) = 1.084 nats/token, top-1 agreement 0.64.**
   That is not quantisation noise (NF4 rows on OLMoE/Granite/Mixtral in `bench/KL-FINDINGS.md` sit at 1e-2..1e-1), it is not read
   as a verdict, and it is disclosed here before run 3 rather than after. It is one of: the served Gemma-4 model's DECODE path (the
   family whose K8 already sat in a ±0.1–0.27-nat "chaos band", `e4b.parity.gemma4.no-reference`), the served weights themselves,
   or the scorer. Two controls now run after the arms (`--controls 1`, first 40 prompts, counts recorded): **(i)** the reference
   scored decode-shaped vs prefill-shaped on the same prompts — an HF-side cache/positions fault shows here, and a mean over
   1e-2 nats REFUSES the decode scorer for the family; **(ii)** the `nf4` control arm scored PREFILL-shaped against the cached
   decode-shaped reference, beside its decode row — wrong weights are far from bf16 under both shapes, a decode-path fault is far
   under decode only. **Reading:** the reading rule applies to decode rows only when (i) passes; the nf4 decode-vs-prefill gap is
   disclosed on every Gemma-4 row; if (ii) sits at quantisation level while the decode rows do not, the finding is a decode-path
   defect of the served Gemma-4 stack and is filed as such (an issue with the numbers), not a licence verdict.
4. Run 3 is `p44-b-kl80-3`, same class and guard; the `p44-a-olmoe-2` lane (K8 + census, unaffected by 1–3: its arms run
   `step_decomp.py` with the env at process start) continues.

### Amendment 3 (2026-09-19 ~04:25Z, during run `p44-a-olmoe-2`, before any census data) — the census reads prefused stacks; a family may be redrawn alone

`expert_residuals.py` refused Granite ("the plan has no per-expert projections (prefused stacks)"): Granite (like Gemma-4 and
Qwen3-VL) ships one stacked tensor per projection, `plan.experts` is empty and the int4 enabler reads the stacks through
`plan.passthrough` (`_prefused_layers`). That was the census, not the family — the enabler packs Granite this way every time.
The census now reads prefused stacks the same way (`expert_layout` recorded per receipt); nothing about the statistic changes.
`P44A_FAMILIES` lets a redraw run one family (`p44-a-granite`, Granite alone, ≤ 1 h); the OLMoE K8 rows and the Mixtral census
of run 2 stand and are not re-run. P3 is read per family as registered.

### Amendment 4 (2026-09-19 ~04:45Z, after run `p44-a-olmoe-2` finished, before any census data) — the census math falls back to the CPU per row

Run 2's Mixtral census died on its FIRST row with a CUDA OOM (784 MB requested, 98 MB free: the 24 GB resident NF4 model,
a 14336² fp32 Hessian, its GPTQ solve, and the Hessian pass's still-cached allocator blocks on a 32 GB card). The census
now releases the allocator cache after each Hessian pass and computes any row that still does not fit on the CPU, recording
the device per row; the statistic is a property of the bytes, not of where the trace was taken. The six OLMoE K8 rows of run 2
stand (receipt 496cd76): `int4all` c4val1 **+0.255** (FAIL two-sided, P1 holds), `calibexp_all` wikitext −0.055 / c4val1
**+0.443** (FAIL one-sided, P2 REFUTED — the Qwen3 recipe does not transfer; calibrating on wikitext-train made c4val1 worse
than RTN). Granite and Mixtral censuses are redrawn together as `p44-a-census` (`P44A_FAMILIES=granite,mixtral`, ≤ 2 h).

### Amendment 5 (2026-09-19 ~04:55Z, after run 3's controls, before run 4) — the Gemma-4 decode scorer is REFUSED by control (i); the scorer is chosen by the control

Run `p44-b-kl80-3` (H100 NVL, instance 51528...; all four Gemma-4 arms measured, every lever engaged — `INT4EXP enabled: 30
layers`, hook banner in every child): `nf4` 1.1087, `r1epi` 1.0841, `int4_r1epi` 1.1085, `calattn_r1epi` 1.2915 nats/token,
the first three identical to run 2 to four digits. **Control (i): the bf16 REFERENCE scored decode-shaped vs prefill-shaped on
the same 40 prompts (366 tokens) reads KL 0.279 nats/token, top-1 0.83 — against a 1e-2 threshold.** The HF Gemma-4 forward
does not agree with itself between one-token-per-step decoding under `DynamicCache` and a single prefill; whatever the
mechanism (cache/positions handling for this family's layer mix), a scorer that disagrees with itself by 0.28 nats cannot
read a 0.005-nat reading rule. Under amendment 2's rule the **decode scorer is refused for Gemma-4 and every decode row of
runs 2 and 3 is VOID as an instrument reading** — the lever-independent ~1.1 nats was the scorer, not the served model. The
served model is not exonerated by this either; it is simply unmeasured until run 4. Control (ii) (nf4 prefill vs the decode
reference, 0.945) is uninterpretable for the same reason and is not quoted.

Run 4: `kl_serve.py --scorer auto` — control (i) runs FIRST on the loaded reference and picks the scorer per family: decode
when the reference agrees with itself to < 1e-2, prefill otherwise; the choice is recorded (`scorer.used`,
`reference_pass.scorer_selected_by_control`) and the reference cache is suffixed by the scorer so the shapes never mix.
Under the PREFILL scorer the weight-format levers engage (int4 expert stores serve batched rows; the calibrated int4
attention's bytes are what the cached matmul dequantises) and the decode-only fusions (folds, router epilogue) do not:
`r1epi`'s row then equals `nf4`'s by construction and P4 is read as "the fold's arithmetic is exact" only where the decode
scorer is admitted; for Gemma-4 P4 is NOT READ. P5/P6 and the reading rule apply to whichever scorer the control admits,
stated on every row. gpt-oss goes through the same control. Nothing else moves.

## Read (2026-09-19, after runs p44-a-olmoe-2, p44-a-census, p44-b-kl80-5)

`RESULTS-p44.md`. P1 holds (int4all FAILS c4val1 +0.255); **P2 REFUTED** (calibexp_all c4val1 +0.443 — the Qwen3 recipe does not transfer; OLMoE stays NF4); P3 HOLDS on Granite by 0.08 points and is REFUTED on Mixtral's measured half (16/32 layers); P4 NOT READ (Gemma-4's decode scorer refused by control (i) at 0.279 nats); **P5 REFUTED and the Gemma-4 NF4 control itself is 1.077 nats from bf16 — defect #597**; **P6 not met literally (0.0019 vs < 1e-3) but gpt-oss `store_r12` LICENSES under the reading rule** (`licensed_by: kl-vs-bf16`). Register rows `e4b.serve.p44.*` (four).

2026-12-18: infrastructure detail (hosting provider, machine ids) removed from this public copy; the record is kept privately.
