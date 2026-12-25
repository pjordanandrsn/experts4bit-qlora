# TC1 — Qwen3-30B-A3B, one RTX 5090 per box: e4b (main) vs Unsloth 2026.9.14 vs HF 5.18/PEFT 0.21.2 vs axolotl 0.20.0 at matched work, matched init, matched adapter precision and matched 4-bit regime, with the frameworks' native rows on a second box (registered 2026-10-01, before any box is rented)

Issue: experts4bit-qlora#835. Lineage: tp4 (`bench/tp4/TP4-PREREG.md`; amendment 6 = the axolotl arm, registered 2026-09-19, never run) and its re-run on grouped-nf4-gemm 0.32.1 (`bench/tp4/RESULTS-tp4-p46cut.md`, 2026-09-19: Unsloth/e4b 4.490 on this family). Upstream facts: `bench/tc1/UPSTREAM-NOTES.md` (read from source, not assumed). Design review: `bench/tc1/DESIGN-REVIEW.md` (an independent adversarial pass; every HIGH finding is closed below, each MED either closed or carried as a stated limit).

## Why this lane, and what it corrects

1. **The comparator ran its slowest path in every earlier position.** Unsloth's MoE dispatcher prefers `torch._grouped_mm`, which on torch 2.8 runs only on sm_90; on the RTX 5090 / torch-2.8 image P38, tp2 and tp4 all recorded `moe_backend native_torch` (a compiler-disabled per-expert Python loop). Its own code names the fast route ("For max throughput use the grouped_mm backend") and its installer names torch 2.12.x+cu130 for Blackwell. The standing 4.490 compares e4b's fused kernel with that loop.
2. **Adapter precision was not matched in tp4, although its registration said so.** `tp4_arm.py` casts the adapters of non-e4b arms to fp32 and leaves e4b's as built: the committed 4.490 receipt records 192 e4b expert-adapter tensors in bf16 against Unsloth's 576 in fp32. bf16 adapters are cheaper per step and lose small updates to rounding.
3. **Adapter init was not matched.** e4b draws LoRA A from N(0, 1/r); PEFT (and Unsloth through it) from kaiming-uniform with bound 1/sqrt(fan_in): 3-5x the std at r 16. The quality readings on record (e4b lower at N=20 on every family; Unsloth lower at 200 steps in P38) are consistent with an init-scale effect and prove nothing about kernels.
4. **The 4-bit regime was not matched on double-quant** (e4b/HF off; Unsloth's and axolotl's defaults on), and the engagement predicate that protects e4b's number (`kernel_calls_per_step_min`) was satisfied by the loop fallback P46 caught.

## Claim under test

On one RTX 5090, Qwen3-30B-A3B at the pinned revision, the field recipe, the same tokens, the same 642,514,944 trainable parameters (attention + every routed expert, r 16, alpha 16), fp32 adapters, one per-slot LoRA A init, NF4 blocksize 64 on every quantised module with double-quant matched where the frameworks allow it (experts: off in every 4-bit-expert arm, as e4b's; attention: e4b's `quantize_attention_projections_4bit` leaves bitsandbytes' double-quant ON, so the HF arm's `BitsAndBytesConfig` sets it on too — HF quantises attention only — while Unsloth's and axolotl's single config governs experts and attention together and is set off for the experts' sake; the per-module regime is recorded in every receipt), the same bnb AdamW8bit call and schedule, N = 20:
(a) which frameworks train it in the 4-bit MoE regime at all (a refusal, an OOM or an install failure is a row);
(b) whether the loss trajectory is the SAME FUNCTION across frameworks (equivalence bands tied to the in-draw floor);
(c) what each costs (s/step median over steps 11..20, two interleaved draws, quoted as a point and the cross-draw interval; tok/s; peak VRAM; J/step);
(d) on a second box, what each framework's native configuration does on the same problem, labelled, beside the matched rows.

## Fixture (tp4's field recipe, byte-identical where tp4 defined it)

`unsloth/alpaca-cleaned` @ `0fe581eb…` -> `tp4_alpaca.py` (seed 3407, 1,200 train / 48 held-out; `ds_alpaca.json` sha `5324987a…`); tokenised once with the family's tokenizer at the pinned revision, the notebooks' Alpaca template, EOS appended, truncation 2048; N = 20; each step = 4 micro-batches x 2 rows, right-padded to the longest row, labels -100 on pads, rows in fixed order (the padded-length distribution is recorded per arm); eval at step 0 and step N on the first 8 held-out rows, **per-row losses recorded**; r 16 / alpha 16 / dropout 0 / bias none on every attention projection found by structure + every routed expert; bnb AdamW8bit(lr 2e-4, wd 0.001), linear schedule with 5 warm-up steps (steps 0-1 at lr 0 as the notebooks run it); seed 3407; bf16 compute, no autocast; gradient checkpointing on (e4b/HF/axolotl: HF non-reentrant; Unsloth: "unsloth", reentrant with layer-input offload — its own mode, recorded).

Model: `Qwen/Qwen3-30B-A3B` @ `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39` (48 layers, 128 experts, top-8), unpinned fetch with the proof that the staged snapshot equals the pin (e4b#404), else LOAD_FAULT rows.

## Environments (every version in `versions.txt` and every receipt)

- e4b: GitHub `main` at the launch commit + grouped-nf4-gemm at the **v0.34.0 release commit `846b512b905468c08f5748943d08769b572affa2`** (the commit the annotated tag `v0.34.0` points at; `bdcd6ad3…` is the tag object itself); transformers 5.18.0, bitsandbytes 0.50.2, peft 0.21.2 in `venv-e4b` on the image's torch 2.8.0+cu128 / triton 3.4.0 (`pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel`).
- HF: `venv-e4b`'s interpreter — the only difference from the e4b arm is the code path. On torch 2.8 transformers' default `grouped_mm` experts implementation is Hopper-only, so the per-expert Python fallback runs; recorded, and an `hf_best` row on torch 2.14 exists on the second box if any HF row trains.
- Unsloth, two venvs: `venv-unsloth` = `unsloth[cu130-torch2121]==2026.9.14` + `unsloth_zoo==2026.9.9` (torch 2.12.1+cu130, the newest torch its wheel admits; its own pins, transformers <= 5.5.0, recorded) with `UNSLOTH_MOE_BACKEND=grouped_mm` — the comparator; `venv-unsloth-t28` = `unsloth[cu128-torch280]` on the image's torch 2.8 — the field-image configuration every earlier position was measured against, a labelled row. cu130 wheels need driver >= 580 (29 of 30 verified 5090 hosts sampled 2026-10-01 have it); a host below records every cu130 arm as UNSUPPORTED-on-this-host with the driver, no relaunch. Zoo commit recorded; zoo main's #1529 ("never float32") is not in the release — stated.
- axolotl: `axolotl==0.20.0` in `venv-axolotl` built with `uv` (CPython 3.12; torch 2.14.1+cu130 — torch >= 2.13 ships only as cu130 Linux wheels, same driver gate; transformers 5.17.0 / peft 0.21.0 / trl 1.13.0 at its pins), alarm 2,700 s; INSTALL_FAILED rows with the pip log tail, never silent absence.

## Arms

Matched set, box A (`TC1_FAMILIES=qwen3`), in THIS order (the equivalence anchor third so no deadline can eat it):
1. `e4b/fused_attn4_m` — `enable_fast_train(dgrad=True)` (an opt-in, stated: e4b's default `dgrad=False` is a labelled row on box B) + attention 4-bit (structural census), expert adapters cast to fp32, matched init.
2. `unsloth/ckpt_unsloth_m` — `venv-unsloth`, `UNSLOTH_MOE_BACKEND=grouped_mm`, `FastLanguageModel` (FastModel fallback as tp4), `load_in_4bit=True` with `bnb_4bit_use_double_quant=False` where its loader accepts it (the loaded quant state is read back and recorded either way), targets = the notebooks' seven (auto-expanded to the expert stacks), matched init, fp32 adapters, `use_gradient_checkpointing="unsloth"`.
3. `e4b/reference_attn4_m` — the per-expert reference path, fp32 adapters, matched init: the internal parity control and the e4b-side floor for the equivalence bands.
4. `e4b/fused_attn4_m_d2`, 5. `unsloth/ckpt_unsloth_m_d2` — second draws, interleaved.
6. `hf/hf_peft_m` — transformers + BitsAndBytesConfig(nf4, bf16 compute, double-quant ON to match e4b's attention projections; tp4's arm ran it off) + PEFT target_modules (structure) + target_parameters (every 3-D floating expert stack, structure), matched init; its regime (bf16 expert stacks, weight-side PEFT delta) RECORDED, never a VOID.
7. `axolotl/ckpt_axolotl_m` — axolotl 0.20.0's model stack for `load_in_4bit: true, adapter: qlora, quantize_moe_experts: true, bnb_4bit_use_double_quant: false` + `lora_target_parameters` by structure, under this harness's loop, matched init; TP4 amendment 6's predicates.
8. `e4b/fused_attn4_m_prof`, 9. `unsloth/ckpt_unsloth_prof` — 3 warm + 3 profiled steps each (torch.profiler, P45's instrument) with `nvidia-smi dmon` beside: device-busy fraction, device events per step, top kernels (the Unsloth profile must list `_grouped_mm` kernels).
Secondary `_mb1` pair (micro-batch 1 x accum 8) for any framework whose primary matched arm OOMed, as tp4.

Native and labelled rows, box B (`TC1_FAMILIES=qwen3native`), every ratio within this box:
- `e4b/fused_attn4_m` (one draw, the box's own anchor), `e4b/fused_attn4_shipped` (bf16 expert adapters, N(0, 1/r) init: as the loader builds it), `e4b/fused_attn4_m_nodgrad` (`dgrad=False`, e4b's default), `e4b/fused_attn4_m_t212` (e4b + grouped-nf4-gemm installed into `venv-unsloth`'s torch 2.12.1+cu130 — the torch a Blackwell user installs; an install or tripwire failure is a row);
- `unsloth/ckpt_unsloth_best` (grouped_mm + `UNSLOTH_MOE_RECOMPUTE=0` + `UNSLOTH_MOE_GC_REPLAY_PIN=1`, native init: "native kernels under the harness loop" — its trainer loop and packing are NOT measured, stated), `unsloth/ckpt_unsloth_t28` (the field-image configuration), `unsloth/ckpt_unsloth_triton` (`UNSLOTH_MOE_BACKEND=unsloth_triton`; what its dispatcher runs with NF4 experts is what the counters say) (a `use_gradient_checkpointing=True` Unsloth row is not in this cut; P38 measured the two modes 0.2 % apart at seq 512);
- `axolotl/ckpt_axolotl_best` (`plugins: [KernelsPlugin]`, `expert_backend: scattermoe`, `moe_bnb_fast: true`: ScatterMoE keeps the bnb-4-bit experts packed and fuses the LoRA factors — the closest field analogue of e4b's fused path; a plugin that cannot be driven outside `axolotl train` is a refused row with the reason);
- `hf/hf_peft_m_mb1_t214` (the HF arm in `venv-axolotl`'s torch 2.14 with `experts_implementation="grouped_mm"`, only if HF's primary OOMed on box A).
Alarms (deadline-derived, capped): e4b fused 3600, Unsloth 3600, reference 5400, HF 1800, axolotl 2700 (+ install), profiled arms 2400, every labelled row 3600. An arm that cannot fit before the deadline is a `not_run` stub `host-limited`; box B's rows are dropped from the END of its list.

## Validity (VOID never enters a ratio or an equivalence reading)

tp4's rules (L = 48, A = 4) plus: **e4b fused** `n_patched == L`, `kernel_calls_per_step_min >= 2·L·A` AND `lora_path_loop == 0 on every step` (the grouped-LoRA delta on the padded path; the loop share is recorded) and `n_attn4 == structural census`; **Unsloth** `Params4bit_expert_stacks >= 2·L`, `experts_forward_calls_per_step_min >= L·A`, `n_bnb4bit_unwrapped >= L`, the MoE-LoRA banner, and for a grouped_mm arm `torch._grouped_mm` calls per step >= 6·L·A with zero manual-fallback calls; **HF / axolotl** `experts_forward_calls_per_step_min >= L·A` and >= 1 expert parameter adapted by structure (axolotl: `quantized_moe_experts_n >= 2·L` for its 4-bit regime label); **all**: C1 frozen bytes bit-exact over every frozen expert parameter whatever its dtype, with a positive control that flips one byte of a copy of a hashed tensor and runs the same hasher; step count == N; same tokens sha; same trainable count as `e4b/fused_attn4_m`; **matched set**: `adapter_dtypes_after` all fp32, `matched_init.complete`, one identical name-free `matched_init_sha` across every OK arm of the set, double-quant recorded off (or recorded on and the arm labelled, never silently), step-0 held-out within **0.01** of `e4b/fused_attn4_m` reads SAME-BYTES-CLASS, 0.01-0.05 reads NEAR (recorded, still VALID), > 0.05 VOIDs the arm (with B = 0 and lr 0 at step 0 this reads the frozen bytes, not the init), and no dynamo recompile inside steps 11..N (else UNSTABLE).

## Verdict column (mechanical, per attempt)

VALID — OK, validity holds, quality COMPARABLE · VOID — OK, a validity predicate fails · QUALITY_FAIL — validity holds, held-out |delta| at N > 0.05 nats against `e4b/fused_attn4_m` · OOM · UNSUPPORTED — REFUSED / INSTALL_FAILED / LOAD_FAULT · non-readings: HARNESS_ERROR, ALARM, NOT_RUN; UNSTABLE is a flag on a VALID row (draws apart by > 5 %, or recompiles inside the window) that keeps it out of a position.

## Readings (pre-registered)

- **Position** (per comparator, box A): s/step ratio other/e4b as the point (medians over both draws) AND the interval (min, max) over the four cross-draw ratios; quoted only when both arms are VALID and not UNSTABLE and the quality reading is COMPARABLE; peak VRAM delta, J/step ratio, tok/s beside it; the comparator's regime label (which modules are 4-bit, double-quant, backend, delta path, checkpointing mode, torch) in the same sentence.
- **Equivalence** (matched set, pairwise against `e4b/fused_attn4_m`; the fused-vs-reference pair is the e4b-side control): |delta step-0| <= 0.01; **EQUIVALENT** iff median per-step |delta train loss| and |delta held-out at N| are both <= max(0.005, 3 x the in-draw fused-vs-reference |delta| of the same quantity) — if the reference did not run, EQUIVALENT is unreadable and only COMPARABLE (<= 0.05 on both) or DIVERGENT remain; an equivalence narrower than the draw noise floor (max |held-out(d1) - held-out(d2)| within an arm at N) is reported as "inside the draw noise". Also reported: |delta train loss at step 2| (the first init-sensitive step), paired held-out mean +- SE over the 8 rows and the count of rows favouring each arm.
- **Frozen base across frameworks**: dequantised bytes of layer 0 expert 0 (gate_up, down) and layer 0 q_proj, sha per arm: SAME-BYTES / DIFFERENT / N-A (regime differs), with each arm's own flip control shown to detect.
- **Native rows** (box B): every ratio vs that box's `e4b/fused_attn4_m`, labelled with the configuration; `e4b_t212` within 5 % of the torch-2.8 arm closes the torch confound for the equivalence reading, else torch enters the P3 bisection.
- **Where the step goes** (arms 8-9): device-busy fraction, events per step, top kernels; the ratio is stated as a property of (card, host CPU model, torch, fixture) on one host.
- e4b internal parity (fused_m vs reference_m), tp1's band, informational.

## Predictions (falsifiable; competitor estimates biased up)

- P1 matched position Unsloth(grouped_mm, torch 2.12.1)/e4b in **[0.8, 3.0]**: the standing 4.490 was against the loop; the grouped GEMM over dequantised NF4 with the LoRA delta as two more grouped GEMMs should be several times faster than it, and fp32 adapters cost e4b's delta too. Below 1.0: e4b is slower at matched work on this card and the public position is withdrawn. The 4.490 row is superseded by this lane's row whatever the value.
- P1b `ckpt_unsloth_t28` reads within 15 % of tp4's 29.05 s/step **only if** its recorded backend is `native_torch`; if its dispatcher engages the Triton path on this image, the row is a new measurement, not continuity.
- P2 each arm's two draws agree within 5 %; refuted -> UNSTABLE, no position.
- P3 the matched set is EQUIVALENT (e4b fused, e4b reference, Unsloth). Refuted -> no position from this lane; TC4 bisects adapter precision, init, checkpointing mode, attention implementation and torch version (the `e4b_t212` row is the first cut).
- P4 `e4b/fused_attn4_shipped` is 1.05-1.3x faster per step than `e4b/fused_attn4_m` on box B and its held-out loss at N=20 is lower by >= 0.01 nats (init scale); refuted if the matched arm is as good or better.
- P5 HF+PEFT OOMs at the primary recipe and at `_mb1` (bf16 expert stacks on 32 GB).
- P6 axolotl matched arm: INSTALL_FAILED, UNSUPPORTED or OOM; if it trains in the 4-bit regime, axolotl/e4b in [1.5, 6]. `ckpt_axolotl_best` (ScatterMoE): if it trains, in [0.7, 2.5] — the one competitor path that, like e4b's, never dequantises the whole stack.
- P7 `ckpt_unsloth_best` at most 1.3x faster than `ckpt_unsloth_m` at a higher peak VRAM.
- P8 the profiled grouped_mm Unsloth arm is not host-bound (device busy >= 0.5); the profiled e4b arm reads >= 0.5 too (P46 fixed the loop; P45 had read 0.108 before it).
- P9 e4b internal parity PASS; P10 C1 bit-exact in every OK arm with the real-storage control detecting; expert slot hashes SAME-BYTES between e4b and Unsloth (NF4/64, double-quant off on both — attainable: on CPU e4b's per-expert bytes equal bitsandbytes' whole-stack slice); the attention slot SAME-BYTES between e4b and HF (both NF4/64 with double-quant) and DIFFERENT-by-regime for Unsloth/axolotl (their double-quant is off) — recorded either way.

## Decision rules

- P1 and P3 hold -> the training position for this family moves to this lane's matched row (point + interval, fp32 adapters, matched init, matched regime, Unsloth on grouped_mm), superseding `e4b.train.h2h.unsloth.qwen3.5090.2026-09-19`; that row stays measured with the precision/backend note.
- P3 refuted -> no position; TC4 (causal) before any further comparison on this family.
- P1 below 1.0 -> the README/STATUS position is withdrawn pending the cause; nothing is retuned.
- Native rows are reported beside matched rows, never instead of them; TC1c (the H100 matched pair, where `torch._grouped_mm` is native even on torch 2.8) is registered next whatever TC1 reads — the card class is the counterexample the 5090 cannot see; Gemma-4 (e4b's own parity floor, P67) and Mixtral under offload are carried beside any Qwen3 position in the write-up.

## Budget and stop rules

Two RTX 5090 draws on a rented host, rate ceiling $0.69/h, guard 4.5 h each, estimate $3.11 each (< $15). Pre-flight: >= 320 GB disk, >= 98 GB host RAM, >= 40 MB/s. STOP: not a 5090 (refused); a second consecutive pre-flight refusal ends the day's attempts; an arm past its alarm is a row; no relaunch changes the fixture; a cu130 driver gate failure is rows, not a relaunch.

## Out of scope (stated, not hidden)

Unsloth's and axolotl's own trainer loops with packing/padding-free (a different token stream; a follow-up row if wanted); serving; Gemma-4 and Mixtral (TC2); larger rank and the tokens-per-step scaling (TC1b); other card classes (TC1c); DeepSeek-V4 / Kimi-K3; any change to a gate, threshold, licence or registered claim.

## Harness

`bench/tc1/` (`tc1_arm.py`, `tc1_run.sh`, `tc1_drive.sh`, `tc1_reduce.py`; CI tests `tests/test_tc1_arm.py`, `tests/test_tc1_reduce.py`), a copy of tp4's with the additions this document names; `README.md` there lists them and the facts measured while building it (the attention double-quant, the kernel pin, the SAME-BYTES attainability). Every control has a failing case the selftests run. The on-box disk floor stays tp4's 200 GB (the launcher's pre-flight orders 320 GB).

## Amendments

### Amendment 1 (2026-10-01T23:02Z, before any arm has produced a row): the driver floor is a lane refusal and a redraw, not four hours of refused rows

**What the first draws showed.** `tc1-5090-1` / `-2` (22:52Z) were refused by `tc1_drive.sh` before any work: the launch
command lacked `TC1_BOX=A` (a launch defect, not a harness one; $0.0201 + $0.0120). `tc1-5090-3` (22:55Z, the matched
box) drew a host at driver 575.57, the host P86 had already met below the cu130 floor; the run script's gate
correctly marked `cu130_ok=0` and then continued into the fetch, which under the registration would have produced
refused rows for the comparator (`ckpt_unsloth_m`), its second draw and both axolotl arms -- a box with no position. It
was stopped by the operator at 22:58Z ($0.0297, rc 143, teardown proven). `tc1-5090-4` (the native box) failed its
pre-flight on download bandwidth (19.7 MB/s on a host, $0.0154, teardown proven after a provider 429).

**What was wrong.** The registration's stop rule read "a cu130 driver gate failure is rows, not a relaunch". That is the
right rule for an arm, and the wrong rule for a floor every judged arm depends on: the launcher already classifies a
lane's registered host floor (RAM, driver, CPU vendor) as refusal code 18 and excludes that machine on the next draw.

**The amendment.** `tc1_run.sh` refuses with code 18 at the driver gate, before any install or fetch, when the host's
driver is below 580; the receipt names the machine; the next draw passes it as a lane-refusal exclusion. Nothing in the
fixture, the arms, the predicates or the bands changes. The four receipts above stay in the ledger as what they are.
The registered stop rule now reads: a driver below 580 is a code-18 refusal and one redraw with the machine excluded;
a second refusal in the same day ends the lane's attempts for the day.

### Amendment 2 (2026-10-01T23:47Z, before any arm has produced a row): the cu130 Unsloth venv needs PyTorch's cu130 index

**What the first good-host draws showed.** `tc1-5090-7` (the native box, driver 595.91) and `tc1-5090-12` (the matched box,
driver 580.126) both reached the venv builds; on `-7` the `venv-unsloth` pip ran 30 minutes at 99 % CPU with no network
socket and a 25 MB venv: the `unsloth[cu130-torch2121]` extra pins `torch==2.12.1+cu130` and `torchvision` `+cu130`, which
exist only on PyTorch's cu130 index, so pip's resolver backtracked through every candidate it had until its 2,700 s alarm
would have made the comparator INSTALL_FAILED on both boxes. Both were stopped by the operator at 23:46Z
(rc 143; ≈ $0.30 and ≈ $0.10, teardown proven).

**The amendment.** `tc1_run.sh` passes `--extra-index-url https://download.pytorch.org/whl/cu130` on the `venv-unsloth`
install and on the e4b/grouped-nf4-gemm install into it (the `t212` row), exactly as the axolotl venv already did. The
box-side venv builds are otherwise unchanged; the registered torch for the comparator stays 2.12.1+cu130; nothing in the
fixture, the arms, the predicates or the bands moves.

### Amendment 3 (2026-10-02T03:33Z, after the three TC1 boxes produced their rows; before any TC2 / TC1c box and before the TC1 read): the axolotl venv never installed, so the axolotl rows are re-asked on their own box

**What the boxes showed.** `tc1-5090-16` (the matched box) and `tc1-5090-14` (the native box) both reached the axolotl venv build and
both failed it in the same way (`logs/pip_axolotl.log`): uv resolved `axolotl==0.20.0` against PyTorch's cu130 index first and
reported "there is no version of packaging==26.0 ... `packaging` was found on https://download.pytorch.org/whl/cu130, but not at the
requested version" -- uv's default first-index strategy takes every package the extra index carries from that index alone, and the
cu130 index carries an old `packaging`. The arm rows read INSTALL_FAILED -> UNSUPPORTED on both boxes, and the reducer scored P6 HELD
("axolotl UNSUPPORTED") on them. That HELD rests on this harness's install line, not on axolotl: **P6 is re-scored UNTESTED on
`tc1-5090-14` and `tc1-5090-16`**, and the read quotes no axolotl row from either box. Reproduced off-box before this amendment with
uv 0.12.22 resolving for x86_64-manylinux_2_28 / CPython 3.12: the registered line fails with the same message; the same line with
`--index-strategy unsafe-best-match` resolves axolotl 0.20.0, torch 2.14.0+cu130, torchao 0.18.0+cu130, triton 3.8.0, transformers
5.17.0, peft 0.21.0, bitsandbytes 0.50.2, packaging 26.0, xformers 0.0.35 (axolotl's own pins; the cu130 wheels win on version).

Two smaller things the same boxes showed: the reducer read the profiled arms' kernel-table sidecars (`<arm>_prof_profile.json`) as
receipts and printed them as HARNESS_ERROR rows (`e4b/fused_attn4_m_prof_profile`, `unsloth/ckpt_unsloth_prof_profile` on `-16`);
and the native box's `hf/hf_peft_m_mb1_t214` row read NOT_RUN because its gate ("the judged family's `hf_peft_m` OOMed on THIS box")
cannot be read on a box that never runs `hf_peft_m` -- the gate's fact is on the matched box (`-16`: OOM at micro-batch 2 and at
micro-batch 1), so the row was never asked.

**The amendment.**
1. `tc1_run.sh` passes `--index-strategy unsafe-best-match` on the axolotl uv install (the only change to that venv's recipe; the pins,
   the python, the torch route are the registered ones).
2. `tc1_reduce.py` skips `*_profile.json` sidecars when it loads a receipt directory (they are kept in the receipts, as registered; they
   are not rows).
3. A new family token `qwen3axolotl` (`tc1_axolotl_family`) re-asks the axolotl rows on one more RTX 5090 draw, each a position within
   that box against its own `e4b/fused_attn4_m`, in this order: `e4b/fused_attn4_m`, `axolotl/ckpt_axolotl_m` (arm 7's flags), `e4b/fused_attn4_m_d2`,
   `axolotl/ckpt_axolotl_m_d2`, `axolotl/ckpt_axolotl_best` (the scattermoe native-best row), `hf/hf_peft_m_mb1_t214` (gated on the matched
   box's registered OOM record above, so it runs unconditionally here). Two draws of the matched pair so the axolotl matched position carries the
   same cross-draw interval and 5 % stability rule as the Unsloth one; the token builds no Unsloth venv (it runs no Unsloth arm). The reducer
   registers the token (`EXPECTED["qwen3axolotl"]`, the axolotl second draw) and scores P6 from that box when it ran (the judged box's axolotl
   row otherwise, as before). Alarms: fetch 5400, e4b 3600, HF 1800, axolotl 2700 (TC1's). One draw, ceiling $0.69/h, 3 h guard, estimate $2.07.
4. The pin for the new box is this amendment's merge on `main`: e4b 0.38.1, whose `experts4bit/` tree is byte-identical to the
   TC1 boxes' 079a422 (`git diff --stat 079a422 e36968f -- experts4bit/` is empty; the read repeats the check at the merge), with
   grouped-nf4-gemm unchanged at 846b512 (`tc1_drive.sh`'s pin). TC2 and TC1c launch from the same merge for the same reason.

**What does not move.** The fixture, the arms already measured, the predicates, the bands, the Unsloth / HF / e4b rows of `-14`,
`-15` and `-16` (they stand as measured), the decision rules. P6's wording is unchanged; only which box answers it.

### Amendment 4 (2026-10-02T17:38Z, a correction, before any re-run): the axolotl rows were this harness's no-autocast loop, not axolotl

**What was published.** The TC1 read (`e4b.train.h2h.unsloth.qwen3.5090.2026-10-02.axolotl-unsupported`) and the TC3 read said axolotl 0.20.0
at its pins does not train Qwen3-30B-A3B: five attempts on three cards died in the first forward inside transformers' `Qwen3MoeTopKRouter`
(`F.linear`: bf16 activations against an fp32 router weight), and the cause was left open.

**What the source says** (axolotl 0.20.0, transformers 5.17.0, accelerate 1.15.0, read 2026-10-02). axolotl's `ModelLoader` upcasts every
module whose name ends in `.gate` to fp32 on purpose (`loaders/model.py:611-616` -> `_convert_embedding_modules_dtype`, `:1449-1451`,
`before_kbit_train_or_finetune=True`) and the later cast back to bf16 (`:636-642`) leaves `.gate` in fp32. In axolotl's own run that is
safe: its trainer sets `TrainingArguments.bf16`, accelerate's `mixed_precision="bf16"` wraps `model.forward` in `torch.autocast`
(`accelerator.py:1824-1835`), and `F.linear` casts the fp32 weight to bf16 on every call. This harness uses axolotl's loader but drives the
forward itself with no autocast, as registered for every arm ("bf16 compute, no autocast"), so the fp32 router met bf16 activations. The
receipts agree: every failing axolotl arm records `router_gate ... "dtype": "torch.float32"`, the HF and e4b arms bf16. Granite trained
because its router is named `block_sparse_moe.router`. **The failure is the harness's, not axolotl's**, and the published row is retired.

**The fix.** `load_axolotl` casts the frozen fp32 `.gate` weights to bf16 once, after `ModelLoader.load()`
(`axolotl_router_recast`; trainable and quantised gates untouched). That is exactly what autocast computes per call, so the router's
logits and input gradient equal those of axolotl's own trainer, and the "no autocast" rule stays uniform across arms. The receipt
records the count and whether each cast was an exact bf16 round trip (informational; autocast rounds the same way). A recorded
difference that remains, labelled and not a matched-work predicate: axolotl auto-enables its LoRA kernels, which keep fp32 adapter
weights but compute the attention adapters in bf16, where the HF arm computes them in fp32.

**The scattermoe arm.** Its KernelsPlugin fetches `kernels-community` kernels by version at load, and every arm ran with the Hub
offline, so it refused at load on every family. From this amendment only `axolotl/ckpt_axolotl_best` runs with `HF_HUB_OFFLINE=0`, as an
axolotl user's run does; the model revision stays pinned by sha, and the arm records the kernel commits it fetched (`hub_kernels_cached`).

**The re-run.** TC1 amendment 3's `qwen3axolotl` token on one RTX 5090 from this amendment's merge: e4b `fused_attn4_m` x2, axolotl
`ckpt_axolotl_m` x2, the scattermoe native-best, the HF torch-2.14 `grouped_mm` mb1 row. P6 is re-scored on it as registered: axolotl plain
UNSUPPORTED/OOM or axolotl/e4b in [1.5, 6]; scattermoe in [0.7, 2.5] if it trains. A new failure is a row with its own cause. Budget: one
RTX 5090, ceiling $0.69/h, 4.5 h, under $3.20; the standing no-ask tier.

**Not fixed here, recorded.** On Qwen3.6-35B-A3B (`tc1-5090-27`) the axolotl arm refused with `NoMatchingPeftModuleError`: axolotl's
loader read the checkpoint as multimodal (`is_multimodal: true`) and built the vision-language class, whose language layers sit under a
different module path from the `AutoModelForCausalLM` skeleton on which this harness enumerates target names. That refusal is also the
harness's; building the skeleton from the class axolotl loads is the fix, not made in this amendment.

### Amendment 5 (2026-10-02T19:55Z, after the axolotl re-run read, before any box): native-best against native-best on one card

**Why.** The axolotl re-run (`tc1-5090-30`) found the campaign's strongest counterexample to e4b's speed lead: axolotl's scattermoe
native-best stepped at 0.929 x e4b's MATCHED fused path on the RTX 5090 (one draw, axolotl's own init). That compares axolotl's best
configuration with e4b's matched one, and e4b's own native configuration (as shipped: bf16 expert adapters, its own init) was measured
only on another host (0.671 x its matched step, `.shipped-vs-matched`). Before any statement that one framework trains this family fastest
as its users run it, the three native-best configurations run on one box, two interleaved draws each.

**The token** `qwen3nativebest` (TC1_BOX=A): e4b `fused_attn4_shipped`, axolotl `ckpt_axolotl_best` (scattermoe, Hub reachable for its
kernels as amendment 4 allows), Unsloth `ckpt_unsloth_best` (grouped_mm, speed tilt, native init), interleaved, two draws each; then e4b
`fused_attn4_m` once as the box's matched anchor for the validity predicates. The field recipe and tokens as TC1. Not matched work: the
adapter precision and init are each framework's own, and every row says so; held-out losses are reported beside the times, never
judged EQUIVALENT across different inits.

**Prediction P13** (registered before the box; read off the reducer's per-arm medians and draw-stability lines): e4b as shipped is the
fastest native configuration of the three -- axolotl native-best / e4b shipped > 1.0 AND Unsloth native-best / e4b shipped > 1.0, each
over stable pairs (draws within 5 %). Either ratio below 1.0 on stable pairs FALSIFIES it, and that framework's native path is the
fastest of the three on this card, said so. An unstable pair leaves that half UNTESTED.

**Decision rules.** P13 holds -> a labelled native-best row registers e4b shipped as the fastest native configuration on the 5090 for this
family, beside (never replacing) the matched positions; refuted -> the faster framework's native row is the finding, and no "fastest"
statement is made for e4b on this card. Nothing here moves a matched position. Budget: one RTX 5090, ceiling $0.69/h, 4.5 h, under
$3.20; the standing no-ask tier.

### Amendment 6 (2026-10-02T21:27Z, after `tc1-5090-33`'s first five arms, before any re-run): the scattermoe arm's second draw reaches the Hub too

**What happened.** Amendment 4 let `axolotl/ckpt_axolotl_best` reach the Hub for its kernels by matching that tag exactly. Amendment 5's
second draw of the same arm is tagged `ckpt_axolotl_best_d2`, so it ran with the Hub offline and refused at load (`Version 2 of
'kernels-community/rotary' is not available in the local cache`). A harness defect: the arm is the same configuration, and its first
draw on the same box trained (5.128 s/step). With one draw, P13's axolotl half is UNTESTED by its own rule.

**The amendment.** The Hub rule covers both draws (`ckpt_axolotl_best` and `ckpt_axolotl_best_d2`). The axolotl half of P13 is re-asked
on one box with the amendment-5 token minus the Unsloth arms and the matched anchor (`TC1_SKIP`): e4b `fused_attn4_shipped` x2 and axolotl
`ckpt_axolotl_best` x2, interleaved as registered. P13's Unsloth half is scored on `tc1-5090-33`, which holds both Unsloth draws. Budget:
one RTX 5090, $0.69/h, 4.5 h, under $3.20; the standing no-ask tier.

### Amendment 7 (2026-10-02T21:45Z, after `tc1-5090-33`'s full read, before any re-run): the whole native-best box again, with clocks recorded

**What happened.** `tc1-5090-33` ran all seven arms of amendment 5's token. Amendment 5 registered the token in the box script but not in
the reducer, which therefore had no `n_layers` for it and read the matched anchor VOID. With the token registered (below), every arm that
trained is VALID. P13 still reads UNTESTED on both halves by its own rule:

- **The axolotl half.** The second scattermoe draw refused with the Hub offline (amendment 6).
- **The Unsloth half.** e4b shipped's two draws differ by 6.1 % (4.306 and 4.578 s/step) against the 5 % rule. Unsloth's pair agreed
  within 0.5 %.

The second e4b draw ran 5.5-8.5 % slower on every one of steps 11-20, on byte-identical tokens, at a lower mean power (255.7 W against
266.8 W). Unsloth's two draws on the same box differed per step in both directions. The box recorded no clock, temperature or host load,
so it cannot say whether the card or the host slowed.

**The amendment.**

1. The re-run is amendment 5's whole token: all seven arms in the same order. Amendment 6's reduced set (no Unsloth arms, no anchor) is
   withdrawn, because P13's Unsloth half is now as untested as its axolotl half, and one box answers both.
2. P13 is scored on the re-run box alone. `tc1-5090-33`'s rows are reported as that box's reading and are never pooled with the re-run's
   draws.
3. Each second, the box's sampler also records the SM and memory clocks, the GPU temperature, the active clock-event reasons, the host
   load average and the host's aggregate CPU counters (`gpuclk_<arm>.txt`, beside the unchanged `vram_<arm>.txt`). These are descriptive.
   No predicate reads them, and they cannot void an arm.
4. The reducer registers the token: `n_layers` 48, attention census 192, the seven arms in box order, a second draw for each native arm,
   and P13 scored mechanically per half. A half is HELD when its point ratio over two stable draws a side is above 1.0, FALSIFIED at or
   below 1.0, and UNTESTED otherwise. P13 is FALSIFIED when either half is, and HELD when both are.
5. If e4b shipped's pair is unstable again, P13 stays UNTESTED. The instability, with its telemetry, is then the reported finding, and
   no third box runs under this amendment.

Budget: one RTX 5090, $0.69/h ceiling, 4.5 h cap, under $3.20 (`tc1-5090-33` cost $0.51); the standing no-ask tier.

### Amendment 8 (2026-10-02T23:23Z, after `tc1-5090-34`'s read, before any box): e4b shipped against axolotl's scattermoe over 200 steps

**What `tc1-5090-34` showed.** All seven arms of amendment 5's token are VALID. P13 is scored there and is final:

- **The Unsloth half HELD.** Unsloth native-best / e4b shipped is 1.794 [1.790, 1.797]. e4b's draws are 3.277 and 3.279 s/step, and
  Unsloth's are 5.869 and 5.889.
- **The axolotl half is UNTESTED.** The scattermoe draws ran 4.574 and 4.107 s/step, 10.8 % apart.
- **P13 is UNTESTED.** No third box runs for it.

The scattermoe arm's spread has a visible shape. In both draws, steps 1, 3 and 6 took 216, 61-65 and 76-81 s, and later spikes fall on
the same steps in both draws. Dynamo recorded no recompile and no graph break, so the cost sits outside torch.compile. On steps 14-16,
the arm ran 2.98-3.46 s against e4b shipped's 3.02-3.20 s on the same tokens, a ratio of 0.94-0.99 when each side takes its faster draw.
This is consistent with a per-process kernel warm-up keyed on batch shape, such as Triton autotuning in the scattermoe kernels. That
cause is not measured. A 20-step window cannot separate such a warm-up from the steady step, and a user's run is longer than 20 steps.

**The token** `qwen3nativebest200` (TC1_BOX=A) runs these arms in order:

1. e4b `fused_attn4_shipped_200`;
2. axolotl `ckpt_axolotl_best_200`;
3. the second draw of each;
4. e4b `fused_attn4_m_200` as the box's matched anchor.

Every arm uses TC1b's curve recipe: the field recipe for 200 steps, with held-out loss every 40 steps on 16 rows. Each framework keeps
its own init and adapter precision, as in amendment 5. The Hub rule becomes a prefix (`ckpt_axolotl_best*`), so every scattermoe tag
reaches the Hub. The box installs no Unsloth venv, because it has no Unsloth arm.

**The reducer** registers the token with `n_layers` 48, census 192 and the 200-step matched arm as its anchor. That anchor serves the
validity predicates, the trainable count and the 0.05-nat quality gate. TC1b measured e4b shipped 0.026 above matched at step 200.

**Prediction P14** (a new question; P13 is not re-scored): over steps 101..200, axolotl scattermoe native-best / e4b shipped lies in
[0.90, 1.10]. Each side needs two VALID draws whose late-window medians agree within 5 %. The ratio is taken over the per-side medians,
and its interval over the four cross-draw ratios. Outside the band P14 is FALSIFIED. An unstable, missing or non-VALID side leaves it
UNTESTED.

**The ordering reading.** If the whole interval lies above 1.0, e4b shipped steps faster at steady state. If it lies below 1.0, axolotl's
scattermoe does. Otherwise there is no ordering at this resolution. The 11..200 medians are reported beside the late window.

**Decision rules.** Whatever P14 reads, no "fastest" statement is made for e4b, because P13 is UNTESTED. The ordering reading becomes a
labelled native-best row for steady state over 200 steps on this card, beside and never instead of the matched positions. If axolotl is
faster, that is the finding, and the claims register and the solution page say so.

Budget: one RTX 5090, $0.69/h ceiling, 4.5 h cap, under $3.20 (about 2 h of box time estimated); the standing no-ask tier.

### Amendment 9 (2026-10-03T05:31Z, after the P14 read, before any box): P14 on a second host

**Why.** P14 was read on one host, `tc1-5090-35` (a rented host, Intel Xeon E5-2698 v4). TC1's within-box ratios have moved
between hosts before. On `tc1-5090-34`'s AMD EPYC 9334, the scattermoe arm's warm steps 14-16 ran at 0.94-0.99 of e4b shipped, nearer
parity than `tc1-5090-35`'s 0.911. The steady-state ordering is the campaign's main counterexample to e4b, so it is asked once more on
a different host before the register treats it as more than one host's reading.

**The box.** The `qwen3nativebest200` token, unchanged: the same five arms and order, the 200-step curve recipe, and the same pins. The
e4b head is `7c31b88`, the commit `tc1-5090-35` ran, so the harness and the package are byte-identical to that box. A box that lands
on a host is a repeat of the same host, not a second host. That leaves P15 UNTESTED and allows one relaunch under this amendment.

**Prediction P15**, read off the box's own P14 line, with no new reducer code: the second host replicates P14's ordering. That needs
three things on two stable pairs:

1. the late-window ratio, axolotl scattermoe / e4b shipped over steps 101..200, lies in [0.90, 1.10];
2. its whole cross-draw interval lies below 1.0;
3. the box ran on a machine other than a host.

P15 is FALSIFIED if the ratio leaves the band, or if the interval reaches or crosses 1.0. An unstable or missing pair, or a repeat of
the same machine, leaves P15 UNTESTED.

**Decision rules.**

- **HELD.** The `.native-steady-state` row adds the second host's reading, and its statement covers two hosts.
- **FALSIFIED.** The row, STATUS and the solution page say the steady-state ordering between axolotl's scattermoe and e4b as shipped
  is host-dependent, and give both hosts' readings. No single-host ordering is stated as general.

In every case, the two boxes' numbers are never divided into each other.

Budget: one RTX 5090, $0.69/h ceiling, 4.5 h cap, under $3.20 (`tc1-5090-35` cost $1.76); the standing no-ask tier.

### Amendment 10 (2026-10-03T08:42Z, before any box): e4b's grouping and index-copy syncs, A/B on one card (#945)

**Why.** TC1's profiled matched arm on an RTX 5090 was 48 % device-busy, and the profile spent 1.27 s of each 7.28 s profiled step in
`cudaStreamSynchronize` while the GPU still had work queued. The A2000 accounting in #945 traces every one of the step's ~4,400 syncs
to the MoE layer: 13 per layer pass. Five come from e4b's grouping in the forward; five forward and three backward come from
grouped-nf4-gemm's pageable index copies. #946 makes e4b's grouping read its counts back once, and grouped-nf4-gemm#438 adds an opt-in
pinned ring that removes the copies' syncs. Both are value-identical. Together they take a layer pass from 13 syncs to 1. Whether that
moves the 5090 training step is the question.

**The token** `qwen3syncab` (TC1_BOX=A): e4b against itself on one card, at the field recipe for N = 20.

- **Legacy side:** `E4B_GROUPING=legacy GNF4_PINNED_RING=0`.
- **New side:** `E4B_GROUPING=single GNF4_PINNED_RING=1`.
- **Arms:** the shipped arm (`fused_attn4_shipped_*`) and the matched arm (`fused_attn4_m_*`), two draws each, in ABBA order so neither
  side always runs first.
- **Pins:** e4b at a head carrying #946, and grouped-nf4-gemm at the merge of #438 rather than 846b512. Both sides run the same code; only
  the two variables differ.
- **Engagement record:** each arm records the path it ran (`sync_ab`: grouping mode, ring switch, ring staged count).
- **Validity:** the reducer voids an arm whose record contradicts its tag. A legacy arm must show legacy grouping, the ring off and
  nothing staged. A new arm must show single grouping, the ring on and staged > 0. The matched legacy arm is the box's anchor.

**Predictions** (registered before the box): over two VALID draws a side, each side's draws within 5 %, sync1 / legacy s/step (medians
of steps 11..20) lies in [0.75, 0.95], at least 5 % faster and at most 25 %. P16 is the shipped arm and P17 the matched arm. Outside
the band is FALSIFIED; an unstable, missing or non-VALID side is UNTESTED. The interval over the four cross-draw ratios is reported
beside each. The band comes from the profile: the sync wait was about 17 % of a profiled step, and an unprofiled step has less host
work, so the gain is expected to be smaller.

**Decision rules.**

- **Both ratios below 0.95 on stable pairs** (HELD, or FALSIFIED below 0.75): the ring becomes grouped-nf4-gemm's default outside
  capture in its next release, and #945 records the step gain.
- **Either ratio at or above 0.95:** the ring stays opt-in, and #945 records that removing the syncs did not move the 5090 step, so the
  sync wait was not that step's bottleneck.
- **Either way:** held-out losses at N are reported per side. They are expected to agree within the draws' own noise, because both
  changes are value-identical and the fused path's run-to-run nondeterminism (atomics) is the only difference.

Budget: one RTX 5090, $0.69/h ceiling, 2.5 h cap (eight e4b arms of about 5 minutes plus setup), under $1.75; the standing no-ask tier.

### Amendment 11 (2026-10-03T10:02Z, after amendment 10's read, before any box): the steady-state comparison again, with e4b's syncs removed

**Why.** P14 and P15 found axolotl's scattermoe native-best stepping at 0.911 and 0.901 of e4b as shipped over steps 101..200, on
two hosts. Amendment 10 then measured e4b's own fused step at 0.866 (shipped) of its previous form, from removing 12 of 13 host
syncs per MoE layer pass. That changes e4b, not axolotl, so the steady-state ordering may have changed too. Only a new box can
say: no number from one box is divided by another's.

**The box.** The `qwen3nativebest200` token, unchanged (amendment 8's arms, order and 200-step recipe), with:

- e4b at a head carrying #946, whose single-read grouping is the default;
- grouped-nf4-gemm at the merge of grouped-nf4-gemm#439, whose pinned ring is the default outside capture.

No environment variables are set: this measures e4b as a user installs it after both changes.

**Prediction P18** (registered before the box), read off the box's own P14 line with no new reducer code: the late-window ratio,
axolotl scattermoe / e4b shipped over steps 101..200, lies in [0.97, 1.15] on two stable pairs.

- **The reasoning.** P14 and P15 read about 0.90-0.91 against the old e4b, and amendment 10's 13 % gain moves that toward about
  1.05; host variation widens the band.
- **The ordering reading** is reported beside, as in amendment 8: an interval wholly above 1.0 means e4b shipped is faster at steady
  state; wholly below 1.0, axolotl; otherwise no ordering.
- **FALSIFIED** outside the band. **UNTESTED** on an unstable or missing pair.

**Decision rules.** The result is a new register row for the post-#945 code. `.native-steady-state` stays as measured, labelled as
the code before #945. If the interval lies above 1.0, STATUS says e4b as shipped now steps faster than axolotl's scattermoe at
steady state on that host. If it lies below 1.0, the steady-state finding stands for the new code too. If it spans 1.0, STATUS
says the two are at parity within the draw noise. Either way, e4b finishing a 200-step run first and the held-out comparison are
reported as before.

Budget: one RTX 5090, $0.69/h ceiling, 4.5 h cap, under $3.20; the standing no-ask tier.

### Amendment 12 (2026-10-03T10:34Z, before any box): where e4b's step goes after #945, profiled (P19)

**Why.** Amendment 10 removed 12 of 13 host syncs per MoE layer pass, and e4b's step got 13-15 % faster. TC1's only profile of e4b's
fused step (`tc1-5090-16`, matched arm) predates that change: 48 % device-busy, about 141,000 device events and 753,000 CPU ops per
step. The next change to e4b depends on what bounds the step now: kernel-launch volume, the one remaining sync, or the GPU itself.

**The token** `qwen3prof945` (TC1_BOX=A) runs TC1's profile instrument on three arms in this order: 3 warm and 3 profiled steps, with
`nvidia-smi dmon` beside each.

1. e4b shipped with the single-read grouping and pinned ring;
2. e4b matched with the same;
3. e4b matched with the legacy grouping and pageable copies, as the before-picture on the same host.

grouped-nf4-gemm is pinned at the merge of #439. Each arm's `sync_ab` record names its path. That record now carries the ring's
actual state, because #439 made it the default, plus the environment value beside it. The engagement predicate voids an arm whose
record contradicts its tag.

**Readings.**

- **Descriptive:** per arm, the device busy fraction, device events and CPU ops per step, and CPU self time by family.
- **Prediction P19:** the matched arm's device busy fraction on the new path is at least the legacy arm's plus 0.05. FALSIFIED below
  that; UNTESTED if either arm is not VALID or lacks a profile.

**Decision rule.** The next engineering target for #945 follows from the profile.

- **Device events and CPU ops per step still near the before-picture's, with the busy fraction rising but under 0.75:** the step is
  launch-bound, and the next work is launch volume (fusion in the attention and LoRA paths, then graph capture).
- **Busy fraction at or above 0.75:** the GPU is the bound, and the next work is the kernels.

Budget: one RTX 5090, $0.69/h ceiling, 1.5 h cap, under $1.05; the standing no-ask tier.

### Amendment 13 (2026-10-03T11:31Z, before any box): grouped-nf4-gemm's padded LoRA delta trimmed, A/B on one 5090 (P20, P21)

**Why.** Amendment 12's profile (`tc1-5090-41`) read P19 HELD. On the matched arm the device busy fraction rose from 0.595 to 0.740, while device events
(136,969 against 140,809) and CPU ops (750,409 against 753,087) per step stayed near the before-picture. Under that amendment's decision rule
this is the launch-bound branch, and the next work is launch volume in the attention and LoRA paths. The profile also named the first target:

- **Shipped arm** (busy 0.830): 94 ms of its 2.05 s of device time per step went to one scalar-times-tensor kernel, 1,152 calls. That kernel is
  grouped-nf4-gemm's `lora_delta_grouped` multiplying the padded `[G, widest, N]` expert delta by `scaling`, in the forward, the checkpoint
  recompute and the backward. At the field recipe (r16, alpha 16) the scaling is 1.0.
- **Matched arm:** its fp32 counterpart made 5,008 calls and took 228.7 ms. That is the shipped arm's 3,856 fp32 calls plus the same 1,152.

grouped-nf4-gemm#440 trims the padded delta with four changes, each exact:

1. a flat row index;
2. a gather whose backward is a plain scatter (`_GatherRows`; autograd's own is an atomic `index_add_`);
3. no zero fill or slice copy;
4. `scaling` on the gathered rows, skipped at exactly 1.

Forward and gradients are `torch.equal` to the previous body. On an RTX A2000 (a 2-layer Qwen3-MoE at this layer shape, ABBA), launches per step
went 1,424 → 1,344, device time 228.5 → 216.3 ms, and wall time 241.0 → 227.1 ms. `NF4_QLORA_LEAN_DELTA=0` restores the previous body.

**The token** `qwen3leanab` (TC1_BOX=A) runs e4b against itself on the shipped arm and the matched arm, two draws each in ABBA order:

- `*_lean0`: `NF4_QLORA_LEAN_DELTA=0`, the previous body;
- `*_lean1`: `NF4_QLORA_LEAN_DELTA=1`, the trimmed body.

Both sides run the post-#945 sync path (single-read grouping and the pinned ring). The LoRA path selector stays on `auto`, so the measurement
is the shipped behavior. grouped-nf4-gemm is pinned at the merge of #440, e4b at this amendment's merge. Each arm's `lean_ab` record names
three things: the body actually in force, the environment value, and the process's per-path delta call counts. The engagement predicate voids
an arm on any of these:

- its record contradicts its tag;
- the padded path never served it;
- its `sync_ab` record is not the post-#945 path.

**Predictions.**

- **P20** (shipped arm) and **P21** (matched arm): lean1 / lean0 s/step lies in **[0.90, 0.99]**. The figure is the median over two VALID draws
  a side, each side's draws within 5 %; the interval over the four cross-draw ratios is reported beside it. FALSIFIED outside the band;
  UNTESTED if a side is missing, not VALID or unstable.
- **Basis.** The removed multiply alone is 4.6 % of the shipped arm's device time. The rest of the trim removes index sorts, fills and copies.
  The A2000, which is device-bound, measured 0.943 of wall. On the 5090 the step is partly host-bound, so the launch cut counts as well as
  the device time.

**Decision rule.** The trimmed body is already gnf4's default, because it is exact; this box decides whether it stays.

- **Both HELD:** it stays, and a register row records the step-time effect.
- **A stable ratio in (0.99, 1.01] on an arm:** it stays, because it is exact and launches less; the register says no measurable step effect
  on that arm.
- **A stable ratio above 1.01 on either arm:** gnf4's default reverts (`NF4_QLORA_LEAN_DELTA` defaults to 0) until the cause is found.
- **Below 0.90:** FALSIFIED as over-predicted. The body stays, and the read names what else moved.

Budget: one RTX 5090, $0.69/h ceiling, 1.5 h cap, under $1.05; the standing no-ask tier.

### Amendment 14 (2026-10-03T12:14Z, before any box): grouped-nf4-gemm's prefill M-tile height from the group sizes, A/B on one 5090 (P22, P23)

**Why.** Amendment 12's profile (`tc1-5090-41`) puts the grouped GEMM forward at 811 ms of the shipped arm's 2.05 s of device time.
At this fixture's 1,521 real tokens a step, that is under a tenth of either of the card's rooflines. One cause is in its launch rule:
`gemm_4bit_grouped` uses one M-tile height for a whole launch, keyed on the largest group, so a single hot expert puts every group on
128-row tiles. Qwen3's real router does this here. On a 4-layer slice of the checkpoint, trained through e4b's fused step on these
token rows on an RTX A2000, the median group was 35 rows, while the largest group in a call had a median of 155 rows (90th percentile
377).

grouped-nf4-gemm#441 adds `GNF4_PREFILL_TILE_RULE=cost`, which picks the height that minimises `tiles x (96 + BLOCK_M)` over the actual
sizes. Outputs are bit-identical across rules. On the A2000:

- replaying 64 recorded calls took 711.5 ms under `max` and 545.5 ms under `cost`, against 538.5 ms at the best height;
- the 4-layer training step, in ABBA order, took 1.619 / 1.589 s under `max` and 1.484 / 1.493 s under `cost`.

The default stays `max` until this box reads.

**The token** `qwen3tileab` (TC1_BOX=A) runs e4b against itself on the shipped arm and the matched arm, two draws each in ABBA order:

- `*_tilemax`: `GNF4_PREFILL_TILE_RULE=max`;
- `*_tilecost`: `GNF4_PREFILL_TILE_RULE=cost`.

Both sides run the trimmed LoRA delta (#440) on the post-#945 sync path. grouped-nf4-gemm is pinned at the merge of #441, and e4b at this
amendment's merge. Each arm's `tile_ab` record names the rule in force, the environment values and the tile heights it launched
(`PREFILL_BM_STATS`). The engagement predicate voids an arm on any of these:

- its record contradicts its tag;
- it is a cost arm that launched no tile shorter than 128;
- it is not on the trimmed delta and the post-#945 sync path.

**Predictions.** Each figure is the median over two VALID draws a side, each side's draws within 5 %; the interval over the four cross-draw
ratios is reported beside it.

- **P22** (shipped arm): tilecost / tilemax s/step lies in **[0.85, 0.97]**.
- **P23** (matched arm): tilecost / tilemax s/step lies in **[0.88, 0.98]**.

Each is FALSIFIED outside its band, and UNTESTED if a side is missing, not VALID or unstable.

**Basis.** A 23 % cut of the 811 ms forward would be 0.92 of a fully device-bound 2.2 s shipped step. The matched step is longer
(3.1 s), and the forward is the same size within it, so its ratio sits higher. The A2000 measured 0.926 on its 4-layer step.

**Decision rule.**

- **Both stable ratios at or below 0.99:** gnf4's default becomes `cost` (D 96).
- **A stable ratio above 1.01 on either arm:** the default stays `max`.
- **Otherwise:** the rule stays opt-in, and the register says no measurable step effect on that arm.

The prediction verdicts are read beside the rule, not instead of it.

Budget: one RTX 5090, $0.69/h ceiling, 1.5 h cap, under $1.05; the standing no-ask tier.

### Amendment 15 (2026-10-03T12:43Z, before any box): e4b's fused training RMSNorm against the Hugging Face composite, A/B on one 5090 (P24, P25, P26)

**Why.** Amendment 12's profile (`tc1-5090-41`) is launch-bound on the matched arm. After the LoRA delta (#440, amendment 13), the
largest launch item left is the four Hugging Face RMSNorms per layer. Each is a composite of about 8 kernels forward and 10
backward, and gradient checkpointing runs the forward twice. Together that is roughly 20,000 of the shipped step's 134,000 device
events and 17 % of its CPU op time.

#961 adds `E4B_FUSED_RMSNORM=1`: a one-launch Triton forward and a dx-only backward for frozen norms, mirroring the composite's
casts. It is **not bit-identical**, because the row reductions run in another order: on an RTX A2000 about 1 element in 100,000
differs, by one bf16 ulp. On the A2000 (2-layer Qwen3-MoE, ABBA) launches per step went 1,344 → 1,109 and wall 227.6 → 216.4 ms.

**The token** `qwen3rmsab` (TC1_BOX=A) runs e4b against itself on the shipped arm and the matched arm, two draws each in ABBA order:

- `*_rms0`: `E4B_FUSED_RMSNORM=0`, the composite;
- `*_rms1`: `E4B_FUSED_RMSNORM=1`.

Both sides run the trimmed LoRA delta on the post-#945 sync path, with gnf4's default tile rule in force at the pinned gnf4. e4b is
pinned at a main commit carrying #961 and this amendment. Each arm's `rms_ab` record names the environment value and the patched and
called counts. The engagement predicate voids an rms1 arm that did not request, patch and call the fusion, and an rms0 arm that
patched anything.

**Predictions.** Speed figures are the median over two VALID draws a side, each side's draws within 5 %.

- **P24** (shipped arm): rms1 / rms0 s/step lies in **[0.85, 0.97]**.
- **P25** (matched arm): rms1 / rms0 s/step lies in **[0.88, 0.98]**.
- **P26** (quality): on each arm the two sides' mean held-out loss at N agrees within **0.01**. On `tc1-5090-42` the two draws of one
  configuration differed by up to 0.0047.

Each is FALSIFIED outside its band, and UNTESTED if a side is missing, not VALID or unstable.

**Decision rule.**

- **P26 HELD and both stable speed ratios at or below 0.99:** `E4B_FUSED_RMSNORM` becomes on by default.
- **P26 FALSIFIED:** the fusion stays opt-in whatever the speed, and the read names the held-out gap.
- **Otherwise:** it stays opt-in, and the register says no measurable step effect on that arm.

Budget: one RTX 5090, $0.69/h ceiling, 1.5 h cap, under $1.05; the standing no-ask tier.

### Amendment 16 (2026-10-03T13:50Z, before any box): the steady-state comparison again, with e4b after amendments 10–15 (P27)

**Why.** P14 and P15 found axolotl's scattermoe native-best stepping at 0.911 and 0.901 of e4b as shipped over steps 101..200, on
two hosts. Amendment 11 re-asked after #945, but its box (`tc1-5090-40`) read UNTESTED on an unstable host. Since then e4b's own
step has moved four more times, each measured against itself on one 5090:

- #945's host syncs: 0.866 (shipped);
- #440's trimmed LoRA delta: 0.939;
- #441/#442's tile rule: 0.924;
- #965's fused rotary: exact, fewer launches, unmeasured;
- #961's fused RMSNorm, per amendment 15's decision.

None of these changes axolotl. The ordering may have flipped, and only one box can say: no number from one box is divided by
another's.

**The box.** The `qwen3nativebest200` token, unchanged (amendment 8's arms, order and 200-step recipe). e4b is pinned at the main
commit that carries amendment 15's decision, and grouped-nf4-gemm at the main commit carrying #442. No environment variables are
set: this measures e4b as a user installs it then. The launcher's machine ranking (a control-plane change, deployed) orders the offers.

**Prediction P27** (registered before the box), read off the box's own P14 line with no new reducer code: the late-window ratio,
axolotl scattermoe / e4b shipped over steps 101..200, lies in **[1.05, 1.50]** on two stable pairs.

- **The reasoning.** About 0.905 against the old e4b, divided by the product of e4b's measured factors (0.866 × 0.939 × 0.924 ≈ 0.751,
  lower still if the RMSNorm fusion lands), gives about 1.2–1.3. Those factors are 11..20-step medians from other hosts, so the
  band is wide.
- **The ordering reading** is reported beside, as in amendment 8: an interval wholly above 1.0 means e4b shipped is faster at steady
  state; wholly below 1.0, axolotl; otherwise no ordering.
- **FALSIFIED** outside the band. **UNTESTED** on an unstable or missing pair.

**Decision rules.** A stable reading becomes a new register row, the successor of `.native-steady-state` for the post-amendment-15
code; the earlier row stays as measured, labelled as the code before #945.

- **Interval above 1.0:** STATUS says e4b as shipped now steps faster than axolotl's scattermoe at steady state on that host.
- **Interval below 1.0:** the old finding stands for the new code.
- **Interval spanning 1.0:** STATUS says parity within the draw noise.

The 200-step totals and the held-out comparison are reported as before. An UNTESTED box is re-run once, on another host.

Budget: one RTX 5090, $0.69/h ceiling, 4.5 h cap, under $3.20; the standing no-ask tier.

### Amendment 17 (2026-10-03T16:35Z, after amendment 16's read, before any box): P27's ordering on a second host (P28)

**Why.** Amendment 16's box (`tc1-5090-46`, a rented host, AMD EPYC 7663) read P27 HELD: axolotl scattermoe / e4b shipped over
steps 101..200 at **1.238** [1.231, 1.246], e4b faster at steady state. That reverses P14 and P15 for the new code, but on one host.
The campaign's rule is counterexamples before a broad claim, and the 5090 step is host-launch-bound (the same e4b arm has measured
3.2–5.9 s on different hosts). So the ordering is re-asked on a second host, as amendment 9 did for P14.

**The box.** Byte-identical to `tc1-5090-46`: the `qwen3nativebest200` token, e4b pinned at `e5859e9`, grouped-nf4-gemm at
`00929a4`, no environment set. The launcher's machine preference is switched off for this launch (`ADERTHA_PREFER_MACHINES=0`):
with it on, the offer order puts a host first again.

**Prediction P28** (registered before the box), read off the box's own P14 line: on a machine other than a host, the late-window
ratio axolotl scattermoe / e4b shipped over steps 101..200 lies in **[1.05, 1.50]**, with its whole cross-draw interval above 1.0.
That replicates the ordering.

- A box on a host is a repeat: P28 UNTESTED.
- FALSIFIED outside the band, or with an interval that reaches 1.0.
- UNTESTED on an unstable or missing pair.

**Decision rules.**

- **HELD:** the amendment-16 register row records the replication on a second host, and STATUS drops "one host".
- **FALSIFIED:** the row and STATUS say the ordering is host-dependent and name both hosts.
- **UNTESTED:** the row stays one-host, and the box is not re-run inside this amendment.

Budget: one RTX 5090, $0.69/h ceiling, 4.5 h cap, under $3.20; the standing no-ask tier.

### Amendment 18 (2026-10-03T17:12Z, before any box): P27's ordering on a second host, with the machine excluded by evidence (P29)

**Why.** Amendment 17's box (`tc1-5090-47`) landed on a rented host again, the same machine as `tc1-5090-46`. With the
launcher's machine preference off, that machine was still the cheapest RTX 5090 offer. By amendment 17's rule the box is a repeat
and P28 is UNTESTED, and the rule forbids re-running inside that amendment. A control-plane change adds the missing mechanism: a launch
can cite a COMPLETED receipt whose machine it must not reuse (`--avoid-vast-machine-receipt`; manifest field
`avoid_vast_machine_receipts`). The exclusion and its reason are recorded in the new receipt.

**The box.** Byte-identical to `tc1-5090-46`: the `qwen3nativebest200` token, e4b pinned at `e5859e9`, grouped-nf4-gemm at
`00929a4`, no environment set. The manifest cites `receipts/experts4bit-qlora/2026-10-03/tc1-5090-46/receipt.json` in
`avoid_vast_machine_receipts`, so a host is out of the offer search. The launcher's the launcher head carries #139.

**Prediction P29** (registered before the box), read off the box's own P14 line: the late-window ratio axolotl scattermoe / e4b
shipped over steps 101..200 lies in **[1.05, 1.50]**, with its whole cross-draw interval above 1.0. That replicates P27's ordering
on a second host.

- FALSIFIED outside the band, or with an interval that reaches 1.0.
- UNTESTED on an unstable or missing pair.
- UNTESTED if the receipt does not show a host excluded and a different machine bought.

**Decision rules.**

- **HELD:** the amendment-16 register row records the replication on a second host, and STATUS drops "one host".
- **FALSIFIED:** the row and STATUS say the ordering is host-dependent and name both hosts.
- **UNTESTED:** the row stays one-host.

`tc1-5090-47`'s same-host repeat is reported beside as a repeatability reading, never as a second host.

Budget: one RTX 5090, $0.69/h ceiling, 4.5 h cap, under $3.20; the standing no-ask tier.

### Amendment 19 (2026-10-03T22:52Z, before any box): the matched-work positions again, with e4b after amendments 10–15 (P30, P31, P32)

**Why.** TC1's headline matched-work positions were measured on e4b before #945:

- Unsloth (`grouped_mm`) / e4b **1.437** [1.434, 1.440] (`tc1-5090-16`), register `e4b.train.h2h.unsloth.qwen3.5090.2026-10-02`;
- axolotl / e4b **1.416** [1.398, 1.435] (amendment 4), register `e4b.train.h2h.axolotl.qwen3.5090.2026-10-02`.

Since then e4b's matched arm (fp32 adapters, matched init) has stepped faster four times, each measured against itself on one 5090:

- #945's host syncs: 0.847;
- #440's trimmed LoRA delta: 0.911;
- #442's tile rule: 0.968;
- #975's fused RMSNorm: 0.959.

The fused rotary (#965) is exact and unmeasured. Nothing on the other frameworks' side changed. The amendment-16 and -18 boxes
have already shown the native steady-state ordering against axolotl flipping. The matched positions are the campaign's headline,
and only new boxes can re-read them: no number from one box is divided by another's.

**The boxes.** The tokens are unchanged:

- box A runs `qwen3`, TC1's matched set: e4b fused, Unsloth `grouped_mm` and e4b reference, two draws where registered, then HF,
  axolotl and the profiled pair;
- box B runs `qwen3axolotl`, amendment 3's axolotl rows re-asked on their own box.

Both pin e4b at the main commit carrying this amendment, which has every default from amendments 10–15, and grouped-nf4-gemm at the
main commit carrying #442. No environment variables are set.

**Predictions** (registered before the boxes), read off each box's own lines with no new reducer code:

- **P30** (box A): the MATCHED POSITION unsloth/e4b lies in **[1.6, 2.8]**. The point estimate is 1.437 divided by the product of e4b's
  matched factors (≈ 0.716), about 2.0; host variation widens the band.
- **P31** (box A): the box's P3 line is HELD. The matched set (e4b reference, Unsloth) is EQUIVALENT to e4b fused, so the fused
  RMSNorm's near-exact numerics keep e4b inside the equivalence bands.
- **P32** (box B): the MATCHED POSITION axolotl/e4b lies in **[1.6, 2.8]** (1.416 / 0.716 ≈ 1.98).

Each is FALSIFIED outside its band, and UNTESTED where the box quotes no position: an unstable pair, a non-VALID arm or a missing
receipt.

**Decision rules.**

- **A HELD or FALSIFIED reading** becomes a new register row for the post-amendment-15 code, and STATUS quotes it as the current
  position. The 2026-10-02 rows stay active, labelled as the code before #945, as in amendments 11 and 16.
- **P31 FALSIFIED** blocks any position from box A being quoted until the equivalence gap is explained.

Budget: two RTX 5090 boxes, $0.69/h ceiling each, 4.5 h cap each, under $4.20 together; the standing no-ask tier, a single run
under $15.

### Amendment 20 (2026-10-04T02:36Z, before any box): grouped-nf4-gemm's per-pass host reuse, A/B on one 5090 (P33, P34)

**Why.** e4b's fused training step is host-bound on these boxes. In amendment 19's read, the same code's matched arm stepped at 2.147 s
on a Ryzen 9 9950X3D host and 3.973 s on an EPYC 7C13 host, both on an RTX 5090. A profile of the step on an RTX A2000 (4-layer slice, TC1's token rows, every current default) found a MoE
layer pass re-doing host work it had already done:

- the gate_up and down GEMMs each upload `expert_ids`;
- the two LoRA deltas each upload `(rows, ids)` and rebuild the same flat padded-row index (about ten launches);
- the backward's dgrad uploads `expert_ids` twice more: 8 transfers per layer forward + backward, 4 of them repeats;
- the adapters' advanced-index gather backward radix-sorts its indices (about ten launches per adapter).

grouped-nf4-gemm#444 adds `GNF4_HOST_REUSE=1`, which turns on three changes:

- a content-, device- and stream-keyed memo of those uploads, never used under capture;
- a one-entry memo of the delta's device plan;
- a scatter backward for the adapter gather when the ids are distinct.

The forward output and every adapter gradient are `torch.equal` with the flag off and on. Under deterministic mode the input gradient
is too; outside it, the input gradient already varies from run to run with the flag off.

On one `ExpertsLoRA` layer at Qwen3-30B-A3B's shape on the A2000 (three interleaved off/on pairs of 300 repetitions):

- the forward's host median went from 3.193 / 3.150 / 2.947 ms to 2.784 / 2.822 / 2.906 ms;
- the backward's went from 3.003 / 2.871 / 2.720 ms to 2.401 / 2.422 / 2.508 ms.

The default stays off until this box reads.

**The token** `qwen3reuseab` (TC1_BOX=A) runs e4b against itself on the shipped arm and the matched arm, two draws each in ABBA order:

- `*_reuse0`: `GNF4_HOST_REUSE=0`;
- `*_reuse1`: `GNF4_HOST_REUSE=1`.

Every other setting is the current default: the post-#945 sync path, the trimmed LoRA delta, the cost tile rule and the fused RMSNorm.
grouped-nf4-gemm is pinned at the merge of #444, and e4b at this amendment's merge. Each arm's `reuse_ab` record names the flag in
force, its environment value and the process's hit counts (`HOST_REUSE_STATS`). The engagement predicate voids an arm on any of these:

- its record contradicts its tag;
- it is a reuse1 arm whose upload memo or plan memo never hit;
- it is a reuse0 arm on which anything hit;
- it is not on the trimmed delta and the post-#945 sync path.

**Predictions.** Each figure is the median over two VALID draws a side, each side's draws within 5 %; the interval over the four cross-draw
ratios is reported beside it.

- **P33** (shipped arm): reuse1 / reuse0 s/step lies in **[0.92, 0.99]**.
- **P34** (matched arm): reuse1 / reuse0 s/step lies in **[0.93, 0.99]**.

Each is FALSIFIED outside its band, and UNTESTED if a side is missing, not VALID or unstable.

**Basis.**

- On the A2000's host, the layer bench saves about 0.26 ms per forward pass and 0.42 ms per backward pass. Over 48 layers, with each
  forward run twice under checkpointing, that is about 45 ms per micro-batch, or about 180 ms per 4-micro-batch step.
- Against a fully host-bound 2.1–4.0 s step, that is 0.92–0.96 (more saved on a slower host, but a longer step). A step that is partly device-bound passes on less, which is why the
  upper edge sits at 0.99.
- The matched step is longer and carries the same per-pass saving, so its band sits slightly higher.

**Decision rule.**

- **Both stable ratios at or below 0.99:** gnf4's default becomes on.
- **A stable ratio above 1.01 on either arm:** the default stays off.
- **Otherwise:** the flag stays opt-in, and the register says no measurable step effect on that arm.

The prediction verdicts are read beside the rule, not instead of it.

Budget: one RTX 5090, $0.69/h ceiling, 1.5 h cap, under $1.05; the standing no-ask tier.

### Amendment 21 (2026-10-04T03:11Z, before any box): keeping MoE activations instead of recomputing them, A/B on one 5090 (P35, P36, P37)

**Why.** Hugging Face checkpoints each decoder layer whole, so e4b's backward re-runs every MoE forward. On a 4-layer Qwen3-30B-A3B
slice on an RTX A2000 (these token rows, mb2 x accum 4, every current default), the recomputed MoE forwards were 232 of 917 ms of device
time, and 79 of 505 ms of the step's host compute.

e4b#1007 adds `E4B_MOE_KEEP_LAYERS=n`. In the last n decoder layers, only `self_attn` is checkpointed, and the MoE activations are kept
from forward to backward. grouped-nf4-gemm#445 adds `NF4_QLORA_COMPACT_DELTA=1`, which makes the padded LoRA delta save its input rather
than its padded block. Together they cut one MoE layer's saved activations from 229 MB to about 55 MB at 380 tokens with fp32
adapters. Every trainable gradient is `torch.equal` with the policy on and off (deterministic mode).

On the slice, keeping 4 of 4 layers took the step from 1.2545 / 1.2689 s to 0.9697 / 0.978 s, and 2 of 4 to 1.1349 / 1.1383 s. Each
kept layer costs about 113 MB of peak at the slice's largest micro-batch (1,036 padded tokens). This box's largest is 1,110, so about
121 MB per layer. The 5090 arms peak at 25.5 GB (shipped) and 27.2 GB (matched) today, so the kept counts are sized to the headroom:

- **32 layers on the shipped arm:** about +3.9 GB, to about 29.4 GB.
- **16 on the matched arm:** about +1.9 GB, to about 29.2 GB.

**The token** `qwen3keepab` (TC1_BOX=A) runs e4b against itself, two draws each in ABBA order:

- `*_keep0`: the defaults (whole-layer checkpointing);
- `fused_attn4_shipped_keep1`: `E4B_MOE_KEEP_LAYERS=32 NF4_QLORA_COMPACT_DELTA=1`;
- `fused_attn4_m_keep1`: `E4B_MOE_KEEP_LAYERS=16 NF4_QLORA_COMPACT_DELTA=1`.

Every other setting is the default at the pinned commits. grouped-nf4-gemm is pinned at the merge of #445, and e4b at this amendment's
merge (which carries #1007). Each arm's `keep_ab` record names the layers kept and the compact delta's state. The engagement predicate
voids an arm on any of these:

- it is a keep1 arm that did not keep exactly its arm's count with the compact delta on;
- it is a keep0 arm that kept any layer;
- it is not on the trimmed delta and the post-#945 sync path.

**Predictions.** Each figure is the median over two VALID draws a side, each side's draws within 5 %; the interval over the four cross-draw
ratios is reported beside it.

- **P35** (shipped arm, 32 of 48 kept): keep1 / keep0 s/step lies in **[0.80, 0.95]**.
- **P36** (matched arm, 16 of 48 kept): keep1 / keep0 s/step lies in **[0.86, 0.98]**.
- **P37:** on each arm, the keep1 side's median peak is **at most 31.0 GB**, and the two sides' mean held-out at N agree **within
  0.005**. Gradients are identical by construction; the draws differ only by the step's existing nondeterminism.

P35 and P36 are FALSIFIED outside their bands. P37 is FALSIFIED if either keep1 side OOMs or misses either bound. Each is UNTESTED if
a side is missing, not VALID or unstable.

**Basis.**

- Keeping every layer on the slice gave 0.773, and keeping half gave 0.902: about 0.227 per fraction of layers kept on a device-bound
  card.
- On the host-bound 5090 the avoided host work is the recompute's ~16 % of host compute, plus device time where the card is busy.
- Keeping 2/3 of the layers predicts about 0.85–0.90 on the shipped arm, and 1/3 about 0.92–0.95 on the matched arm. The bands widen
  both ways for the host mix.

**Decision rule.** This is a memory-for-time trade, so no default changes on this box. The register records each arm's ratio and peak
as the trade at that count. A HELD P37 with both ratios at or below 0.99 makes `E4B_MOE_KEEP_LAYERS` the recommended setting for cards
with that headroom (README and STATUS). Any other reading leaves it documented as opt-in, with the numbers.

Budget: one RTX 5090, $0.69/h GPU ceiling (the offer's price; 320 GB of disk is billed on top, as on every TC1 box), 1.5 h cap, under
$1.30 with disk; the standing no-ask tier.

### Amendment 22 (2026-10-04T16:15Z, before any box): grouped-nf4-gemm's dense route against its fused kernels, A/B on one RTX 5090, Qwen3-30B-A3B and Mixtral-8x7B (P38–P40)

**Why.** TC2 amendment 7's box D (`tc1-5090-55`) read e4b's reference loop on Mixtral-8x7B at 4.69 s/step against the fused kernels'
5.52 s on the same box. The reference loop dequantizes each expert and runs a dense GEMM. An RTX A2000 replay of the expert GEMMs then
showed grouped-nf4-gemm's fused 4-bit kernels far from efficient at large groups:

| shapes | forward, dense/fused | dgrad, dense/fused |
|---|---|---|
| Mixtral, 1,024 rows per expert | 0.29–0.30 | 0.13–0.14 |
| Qwen3-30B-A3B, 256 rows per expert | 0.57–0.58 | 0.22 |

The fused forward was ahead only at Qwen3's down projection with 64 rows. grouped-nf4-gemm#459 adds `GNF4_TRAIN_GEMM=dense`, an
opt-in route that dequantizes one present expert at a time and multiplies with `torch.mm` on any CUDA card. This amendment reads
it on the full training step.

**The box.** One RTX 5090 with two A/B families, each a matched arm (fp32 adapters, matched init) in two draws a side, in ABBA order.
Side 0 sets `GNF4_TRAIN_GEMM=fused`; side 1 sets `GNF4_TRAIN_GEMM=dense`. Everything else is the default.

- `qwen3denseab`: Qwen3-30B-A3B, TC1's qwen3 token's tokens and recipe.
- `mixtraldenseab`: Mixtral-8x7B-Instruct at TC2's field recipe, resident, with `E4B_ABSMAX_DQ=1` on both sides. That leaves room
  for the dense route's one-expert transient (235 MB at gate_up); box D read 29.03 GB with it.

grouped-nf4-gemm is pinned at #459's merge. Engagement is read off each arm's `route_ab` record: side 1 counts `dense_fwd` and
`dense_dgrad` calls, side 0 counts none.

**Predictions** (registered before the box):

- **P38** (Mixtral): dense/fused s/step lies in **[0.55, 0.90]**, both sides stable. The expert GEMMs dominate this step, and the
  reference loop already reads 0.85.
- **P39** (Qwen3-30B-A3B): dense/fused s/step lies in **[0.85, 1.15]**. This is a wide band on purpose: the device time falls, but
  the loop adds one launch per present expert per projection (up to 128) to a 5090 step that is launch-bound.
- **P40:** on each family, |mean held-out at N, dense − fused| ≤ **0.01**. Both routes share the dequant bytes and differ only in the
  GEMM's accumulation order.

Each is FALSIFIED outside its band, and UNTESTED where a side is unstable or not engaged.

**Decision rules.**

- **P38 and P40 HELD:** grouped-nf4-gemm's `auto` takes the dense route on cards other than sm_90 for calls with at most 16 present
  groups (Mixtral's case, not Qwen3-30B-A3B's). That is grouped-nf4-gemm's own PR, citing this box.
- **P39 HELD with the ratio at or below 0.95:** `auto` takes dense for every group count on non-sm_90 cards.
- **Otherwise:** fused stays for that family.
- No position against another framework is read here. A position follows in its own box once `auto` changes.

**Budget.** One RTX 5090 at the policy rate ($0.85/h), 3 h guard, a 192 GB host floor (Mixtral's checkpoint). About $2.50 with the
download; the standing no-ask tier; the campaign's daily cap is $100, counted 9 am to 9 am Central.

### Amendment 23 (2026-10-04T18:56Z, before any box): where e4b's resident training memory goes, against Unsloth's — a memory census on one RTX 5090 (P41–P43)

**Why.** Every resident matched pair this week put e4b's peak above Unsloth's: Qwen3-30B-A3B 27.21 against 24.27 GB (5090), Qwen3.6-35B-A3B
over 32 GB against 30.47 GB, OLMoE 7.67 against 5.97 GB, and Mixtral 31.07 against 29.12 GB before the absmax was double-quantized. The
fp32 expert absmax explains part of it (`E4B_ABSMAX_DQ=1` brought Mixtral level), and on Qwen3.6 the bf16 non-routed projections explain
another part. The rest is unattributed, and it is what stands between e4b and a resident Qwen3-30B-A3B on a 24 GB card (e4b's micro-batch-1
peak 26.06 GB) and Qwen3.6 at micro-batch 2 on 32 GB.

**The box.** One RTX 5090, token `qwen3memcensus`, Qwen3-30B-A3B, the matched set at micro-batch 1 × accum 8 (the same tokens per step), one
draw per arm, with the harness's memory census on (`--mem-census 1`):

- e4b `fused_attn4_m_mb1` (defaults: fp32 absmax);
- e4b `fused_attn4_m_mb1_dq` (`E4B_ABSMAX_DQ=1`);
- Unsloth `ckpt_unsloth_m_mb1`.

The census records PyTorch's allocator history over the run. At the moment of peak allocated memory it reports:

- the live allocations, grouped by the first frame in e4b, grouped-nf4-gemm, Unsloth, bitsandbytes or the optimizer;
- the static bytes by class: frozen expert weights, absmax, other frozen weights, adapters, gradients, optimizer state.

No speed is read: the census slows the step. Positions stay with the boxes that read them.

**Predictions** (registered before the box):

- **P41** (the instrument): the census finds e4b's fp32 expert absmax within 2 % of the analytic 1.81 GB (29.0 B expert parameters /
  64 × 4 bytes), and the `_dq` arm's within 2 % of that over 3.94 (#1040's measured ratio).
- **P42:** the census attributes at least 90 % of e4b's peak and of Unsloth's to named groups (sites or static classes); anything else is
  reported as unattributed.
- **P43:** after the absmax, e4b's excess over Unsloth at micro-batch 1 lies in **[0.5, 2.5] GB**, and the read names its largest group.

**Decision rules.** This is a measurement, not a position. The read names the excess's largest groups, and each fix that follows is its own
registration with its own A/B.

**Budget.** One RTX 5090 at the policy rate, 2 h guard, about $1 with the download; the standing no-ask tier; the campaign's daily cap is
$100, counted 9 am to 9 am Central.
### Amendment 24 (2026-10-04T19:31Z, before any box): the RTX 5090's fp32 `bmm` host cost and the torch 2.12 environment, on one RTX 5090 (P44–P49)

**Why.** The TC1 profile instrument puts the largest single e4b host row on both 5090 profiles in `aten::bmm`, the padded LoRA delta's
two batched products and their backward (grouped-nf4-gemm `kernel/nf4_qlora.py:_lora_delta_padded`), on the matched arm's fp32 adapters:

| profile | arm | host self per `bmm` call | `bmm` host per step | device per call |
|---|---|---|---|---|
| `tc1-5090-49` (0.42.0) | matched, fp32 | 324 µs | 998 ms | 118 µs |
| `tc1-5090-41` | matched, fp32 | 197 µs | 607 ms | 122 µs |
| `tc1-5090-41` | shipped, bf16 | 15 µs | 47 ms | — |
| `tc1c-h100-15` (0.45.0) | matched, fp32 | 30 µs | 93 ms | 102 µs |

The same 5090 profiles read the launch APIs at 2.5–6 µs a call, so the time is not a blocked launch: it sits in the `bmm` call's own
host code. On `tc1-5090-41` the matched arm's step is 1,085 ms longer than the shipped arm's, and `bmm` alone accounts for 560 ms of
that. An RTX A2000 (sm_86, torch 2.8.0+cu128) replay of the same shapes reads 70–100 µs per fp32 call against 45–60 µs for bf16, with
no gap between new and repeated shapes, so the effect is not general.

TC1's native box (`tc1-5090-14`, 2026-10-02) also ran e4b's matched arm in two environments on one card: 9.336 s/step on the field
image's torch 2.8.0+cu128, and 8.069 s/step in the torch 2.12.1+cu130 venv, 0.864×. That reading was one draw each, on e4b 0.38.0,
and was never attributed. Every 5090 position of record runs e4b on torch 2.8.0+cu128 and Unsloth on torch 2.12.1+cu130.

**Hypothesis.** cuBLAS 12.8 on sm_120 spends a per-shape host search on fp32 batched GEMMs. The padded delta's shape (present groups,
widest group) changes with the routing on every call, so the search is paid on nearly every call. bf16 and the H100 take paths whose
search is cheap or cached.

**The box** (token `qwen3bmmab`). One RTX 5090.

1. **Replay, no model.** `bench/tc1/bmm_bench.py` replays the padded delta's two `bmm` and their backward at the shapes of the 96
   forward calls in `routecalls-qwen3.json` (r 16). It runs once under each environment: venv-e4b (torch 2.8.0+cu128) and venv-unsloth
   (torch 2.12.1+cu130). For each of fp32, bf16, fp32 with `preferred_blas_library("cublaslt")`, and fp32 with TF32, in a fresh process,
   it reads the host time of each forward `bmm` with the queue drained first, so a launch cannot block. The shapes are taken:
   - as recorded (first exposure),
   - again (repeats),
   - as new shapes the process has not used (cold),
   - at one fixed shape,
   - with the widest group rounded up to a multiple of 32.

   The cublasLt and TF32 rows are descriptive. TF32 changes the numerics, so it is not a candidate for the matched arm.
2. **Training A/B** on TC1's qwen3 token's tokens and recipe, ABBA order, two draws a side:
   - the matched arm (fp32 adapters, matched init): `fused_attn4_m_tv0` (venv-e4b) vs `fused_attn4_m_tv1` (venv-unsloth with e4b and
     grouped-nf4-gemm at the box's pins, as TC1's `t212` row);
   - the shipped arm (native bf16 adapters): `fused_attn4_shipped_tv0` vs `fused_attn4_shipped_tv1`.

   The two venvs also differ in transformers (5.18.0 vs 5.5.0) and triton (3.4.0 vs 3.7.1), so this half reads the environment as a
   whole. The replay is what isolates cuBLAS. Engagement: each arm's receipt records the torch its tag names (`env.torch` 2.8.* for
   `_tv0`, 2.12.* for `_tv1`) and the adapter dtype its arm names.

**Predictions** (registered before the box):

- **P44** (the anomaly outside training): under torch 2.8.0+cu128, fp32's median host time per forward `bmm` at the recorded shapes
  is ≥ **100 µs** and ≥ **3×** bf16's.
- **P45** (per shape): under torch 2.8.0+cu128, fp32's median on cold shapes is ≥ **2×** its median on repeated shapes.
- **P46** (the environment): torch 2.12.1+cu130's fp32 cold median is ≤ **0.5×** torch 2.8.0+cu128's.
- **P47** (the matched arm): `_tv1` / `_tv0` s/step lies in **[0.70, 0.95]**, both sides stable (two draws within 5 %).
- **P48** (where the gain lands): the shipped arm's `_tv1` / `_tv0` ratio is at least the matched arm's ratio + **0.05**.
- **P49:** on each arm, |mean held-out at N, `_tv1` − `_tv0`| ≤ **0.01**.

P44–P46 are FALSIFIED outside their bounds and UNTESTED where the replay did not run in that environment. P47–P49 are FALSIFIED
outside their bounds, and UNTESTED where a side is unstable, not VALID or not engaged.

**Decision rules.**

- **P44 FALSIFIED:** the profile's `bmm` time is a load effect, not a property of the call. No grouped-nf4-gemm change follows from this box.
- **P44 and P45 HELD:** grouped-nf4-gemm gets an opt-in that rounds the padded delta's widest group up to a bucket, so the shapes
  recur. It is read in its own A/B box (the replay's bucket rows size it). Padding rows are zero and sliced away, but a different
  shape can select a different kernel, so the change is reorder-class, not bit-identical.
- **P46 HELD:** the docs say that fp32 adapters on an sm_120 card want torch ≥ 2.12 (cu130).
- **P47 and P48 HELD:** the 5090 positions of record carry an environment asymmetry in Unsloth's favour. STATUS names it with this
  box's ratio. A position with both frameworks on torch 2.12.1+cu130 follows in its own box. No position against another framework is
  read here.

**Budget.** One RTX 5090 at the policy rate ($0.85/h), 3 h guard, TC1's 98 GB host floor. Qwen3-30B-A3B's download plus eight arms
and the replay come to about $1.50; this is in the standing no-ask tier.

### Amendment 25 (2026-10-04T21:48Z, after amendment 24's read, before any box): the matched position with both frameworks on one stack, on one RTX 5090 (P50–P52)

**Why.** Every 5090 position on Qwen3-30B-A3B has run e4b and Unsloth in different environments:

- e4b in the field image's: torch 2.8.0+cu128, transformers 5.18.0, triton 3.4.0;
- Unsloth in its own venv: torch 2.12.1+cu130, transformers 5.5.0, triton 3.7.1, because its grouped_mm path needs it.

Amendment 24 (`tc1-5090-66`) read e4b's matched arm at **0.882×** its field-image step in Unsloth's venv (P47 HELD). Its replay showed the
cause is not the padded LoRA delta's `bmm`. e4b requires only `torch>=2.2` and `transformers>=5.0`, so Unsloth's stack is an e4b
environment too. The comparison with the fewest confounds runs both frameworks on that one stack.

**The box** (token `qwen3samestack`). One RTX 5090, TC1's qwen3 tokens and field recipe, the matched set (fp32 adapters, matched init).
In this order:

1. e4b `fused_attn4_m` in venv-unsloth (e4b and grouped-nf4-gemm installed there at the box's pins, as TC1's `t212` row);
2. Unsloth `ckpt_unsloth_m` (grouped_mm, the notebooks' seven targets, as TC1);
3. e4b `reference_attn4_m` in venv-unsloth;
4. e4b `fused_attn4_m_t28` in venv-e4b, then its second draw;
5. Unsloth's second draw;
6. e4b `fused_attn4_m`'s second draw.

HF, axolotl and the profiled arms are not run. Engagement: each e4b receipt records the torch its tag names (`env.torch` 2.12.* for
`fused_attn4_m`, `fused_attn4_m_d2` and `reference_attn4_m`; 2.8.* for `_t28`).

**Predictions** (registered before the box):

- **P50:** with both frameworks on torch 2.12.1+cu130 / transformers 5.5.0, Unsloth/e4b lies in **[1.9, 2.9]**, both pairs stable
  (two draws within 5 %). The basis: amendment 19's 1.997 with e4b on the field image, divided by P47's 0.882, is about 2.26. Hosts
  move both steps.
- **P51:** on this second host, e4b's matched arm in venv-unsloth over venv-e4b lies in **[0.80, 0.95]**, both sides stable. This
  replicates P47.
- **P52:** on one stack the matched set holds. e4b's reference and Unsloth each read EQUIVALENT or INSIDE-DRAW-NOISE against e4b's
  fused arm, and e4b's parity PASSES.

Each is FALSIFIED outside its band, and UNTESTED where a side is missing, unstable or not engaged.

**Decision rules.**

- **P50 and P52 HELD:** this box's ratio becomes the Qwen3-30B-A3B 5090 position to quote (`….qwen3.5090.<date>.same-stack`).
  Amendment 19's 1.997 stays as the reading with e4b in the field image's environment, and STATUS names both environments.
- **P50 FALSIFIED:** the ratio is recorded as a labelled row; the quoted position does not change.
- **P51 HELD:** the environment gain replicates across hosts. Splitting it between torch, transformers and triton is its own registration.

**Budget.** One RTX 5090 at the policy rate ($0.85/h), 3 h guard, TC1's 98 GB host floor. Qwen3-30B-A3B's download plus seven arms come to
about $1.50; this is in the standing no-ask tier.

### Amendment 26 (2026-10-04T22:17Z, before any box): prebound Triton launches, A/B on one RTX 5090 (P53–P55)

**Why.** The H100 profile (`tc1c-h100-15`) put e4b's step at 2.8 s of host time against 1.5 s of device time. Each launch of the
fused RMSNorm and rotary kernels, and of grouped-nf4-gemm's training GEMMs, spends most of its host time in Triton's per-call binding
and in host work that repeats for one grouping.

experts4bit-qlora#1078 (`E4B_TRITON_PREBIND=1`) and grouped-nf4-gemm#468 (`GNF4_TRITON_PREBIND=1`) are opt-in, and both cover Triton
3.4 and 3.6. Each specialization's first launch goes through Triton; later launches call the same compiled kernel's launcher
directly. grouped-nf4-gemm also reuses one grouping's upload, plan and M-tile by value. Outputs are bit-identical (`torch.equal`, and
the same compiled-kernel object). On an RTX A2000 host, the host µs per call fell, flag off → on:

- RMSNorm forward: 152–160 → 117–121;
- the fused GEMM forward: 633–654 → 433–452;
- its dgrad: 448 → 318.

That arithmetic gives an estimated 130–200 ms per step on a 5090 host. It is an estimate; this box measures it.

**The box** (token `qwen3prebindab`). One RTX 5090, venv-e4b (torch 2.8.0+cu128, triton 3.4, a version the prebound path covers),
TC1's qwen3 tokens and field recipe. The shipped and the matched arm, each `_pb0` (both flags 0) against `_pb1` (both flags 1), two
draws a side in ABBA order. Every other setting is the default.

Engagement is read off each receipt's `prebind_ab` record:

- a `_pb1` arm requested both flags, and each side counted prebound launches;
- a `_pb0` arm requested neither and counted none.

**Predictions** (registered before the box):

- **P53** (shipped): `_pb1` / `_pb0` s/step lies in **[0.90, 0.98]**, both sides stable (two draws within 5 %).
- **P54** (matched): `_pb1` / `_pb0` lies in **[0.92, 0.99]**. The fp32-adapter step is longer, so the same saving is a smaller share.
- **P55:** on each arm, |mean held-out at N, `_pb1` − `_pb0`| ≤ **0.005**. The compiled kernels are the same, so only run-to-run
  nondeterminism separates the sides.

Each is FALSIFIED outside its band, and UNTESTED where a side is unstable, not VALID or not engaged.

**Decision rules.**

- **P53, P54 and P55 HELD:** both flags default on, for the Triton versions the prebound path covers; other versions keep Triton's own
  launch. That is one PR in each repository, citing this box.
- **Either ratio above 1.01:** both stay off.
- **Otherwise:** they stay opt-in.
- No position against another framework is read here.

**Budget.** One RTX 5090 at the policy rate ($0.85/h), 3 h guard, TC1's 98 GB host floor; no Unsloth venvs are built. Qwen3-30B-A3B's
download plus eight arms come to about $1.30; this is in the standing no-ask tier.

### Amendment 27 (2026-10-04T22:48Z, after amendment 25's first box): one re-draw of the same-stack box, on another machine

Amendment 25's box (`tc1-5090-67`, Intel Core Ultra 9 285K) read:

- **P52 HELD:** Unsloth and e4b's reference are EQUIVALENT to e4b's fused arm on one stack, and parity PASSES.
- **P50 UNTESTED:** Unsloth's two draws were 18.2 % apart (4.913 / 5.899 s/step).
- **P51 UNTESTED:** e4b's field-image draws were 8.4 % apart (2.305 / 2.507).

e4b's same-stack draws were stable (2.220 / 2.188). The SM clock was steady at 2,437–2,445 MHz on e4b's arms and 2,865 MHz on Unsloth's,
and the host load average stayed near 1.2, so the logs do not show the cause.

**This amendment** re-draws the same token (`qwen3samestack`) once on a different machine. The launcher avoids box 1's machine. The
predictions, bands and decision rules are amendment 25's, unchanged, and the re-draw is read on its own, not pooled with box 1.

**Its reading is final.** If a side is unstable again, P50 and P51 stay UNTESTED, and no further re-draw is made under amendment 25.
Box 1's descriptive medians, Unsloth/e4b about 2.45 and the environment about 0.92, are not readings and are not quoted.

**Budget.** One RTX 5090 at the policy rate, 3 h guard, about $1; this is in the standing no-ask tier.

### Amendment 28 (2026-10-05T00:05Z, after amendment 23's read, before any box): the double-quantized expert absmax as a default, A/B on Qwen3-30B-A3B and Mixtral-8x7B (P56–P58)

**Why.** The memory census (amendment 23, `tc1-5090-65`) found every static class the same in e4b and Unsloth except the expert absmax.
e4b keeps it in fp32 by default: 1.812 GB on Qwen3-30B-A3B. `E4B_ABSMAX_DQ=1` (#1040) stores it in 0.460 GB, as Unsloth does, and
brings e4b's peak to 0.43 GB above Unsloth's.

The switch stayed opt-in after TC2 amendment 7 only because that box's Mixtral position fell outside P18's band. Its own cost was never
read on its own: no A/B of e4b with the switch on against off on one box has run.

**The boxes.** Two RTX 5090s, e4b against itself on the matched arm (fp32 adapters, matched init), resident. `_dq0` sets
`E4B_ABSMAX_DQ=0` and `_dq1` sets `E4B_ABSMAX_DQ=1`, two draws a side in ABBA order. Every other setting is the default.

- `qwen3dqab`: Qwen3-30B-A3B, TC1's tokens and field recipe.
- `mixtraldqab`: Mixtral-8x7B-Instruct at TC2's pin and field recipe.

Engagement: each receipt records the absmax its tag names. A `_dq1` arm has `absmax_dq` true on every MoE layer, and a `_dq0` arm false.

**Predictions** (registered before the boxes):

- **P56** (Qwen3-30B-A3B): `_dq1` / `_dq0` s/step lies in **[0.97, 1.03]** with both sides stable, and the peak falls by
  **[1.25, 1.45] GB** (the census: 1.35).
- **P57** (Mixtral-8x7B): `_dq1` / `_dq0` lies in **[0.97, 1.03]**, both sides stable, and the peak falls by **[1.9, 2.3] GB**.
  The arithmetic is 45.1 B expert parameters / 64 × 4 bytes × (1 − 1/3.94), about 2.10 GB; across boxes, TC2 amendments 6 and 7 read 2.04.
- **P58:** on each family, |mean held-out at N, `_dq1` − `_dq0`| ≤ **0.005**. The double-quantized absmax is not bit-identical, and TC2
  amendment 7 read 0.0017 on Mixtral.

Each is FALSIFIED outside its band, and UNTESTED where a side is unstable, not VALID or not engaged.

**Decision rules.**

- **P56, P57 and P58 HELD:** `E4B_ABSMAX_DQ` defaults on for the resident fused path. Engines that refuse it keep the fp32 absmax. That
  is e4b's own PR, citing these boxes.
- **Either ratio above 1.03:** the switch stays opt-in, and its cost is quoted.
- **Otherwise:** it stays opt-in.
- No position against another framework is read here.

**Budget.** Two RTX 5090s at the policy rate ($0.85/h), 3 h guards. TC1's 98 GB host floor for Qwen3 and 192 GB for Mixtral
(TC2's), about $1.30 and $2.50 with the downloads; this is in the standing no-ask tier.

### Amendment 29 (2026-10-05T00:15Z, after amendment 27's re-draw): the same-stack speed pair over 60 steps (P50, P51 re-asked)

**Why.** Amendment 25's box and its one registered re-draw each lost one speed pair to instability, a different pair each time:

| box | host | unstable pair |
|---|---|---|
| `tc1-5090-67` | Core Ultra 9 285K | Unsloth 18.2 % apart; e4b's field-image arm 8.4 % |
| `tc1-5090-68` | EPYC 7663 | e4b's same-stack arm 7.8 % |

The matched set held on both boxes (P52 HELD twice). By amendment 27's rule P50 and P51 stay UNTESTED under amendment 25. TC1's 20-step
runs take their median over 10 steps (11..20), so a host hiccup of a few steps moves a draw by more than 5 %. The window is what failed;
no prediction was read.

**This amendment** re-asks P50 and P51 with their bands unchanged ([1.9, 2.9] and [0.80, 0.95]), on a longer window:

- `TC1_STEPS=60`, so each arm's median is over steps 11..60 (50 steps);
- everything else as amendment 25's box, except that e4b's reference arm is not run. P52 held on both boxes, and the reference loop at 60
  steps would take about 30 minutes.

One box, on a machine neither earlier box used. Its reading is final, and no re-draw follows under this amendment. If P50 and P52 have
both HELD (P52 on amendment 25's boxes), amendment 25's decision rule applies to this box's ratio.

**Budget.** One RTX 5090 at the policy rate ($0.85/h), 3 h guard, TC1's 98 GB host floor; about $1.80 with the download. This is in the
standing no-ask tier.

### Amendment 30 (2026-10-05T00:52Z, after amendment 26's read): the shipped arm's prebind pair over 60 steps (P53, P55 re-asked)

**Why.** Amendment 26's box (`tc1-5090-69`, Intel Core Ultra 9 285K, a rented host) read P54 HELD: the matched arm stepped 0.973×
with the prebound launches. P53 went UNTESTED because the shipped arm's flags-off draws were 8.3 % apart (1.926 / 1.772 s/step). The
shipped arm's flags-on draws were stable (1.972 / 1.970) and slower than both, so the unread pair points against P53. The 20-step window
takes its median over 10 steps. Two of the last three boxes on that machine lost a pair to instability.

**This amendment** re-asks P53 (shipped `_pb1` / `_pb0` in **[0.90, 0.98]**) and P55's shipped half (|mean held-out at N, `_pb1` −
`_pb0`| ≤ **0.005**), bands unchanged, on a longer window:

- `TC1_STEPS=60`, so each median covers steps 11..60;
- the shipped arm only, `_pb0` / `_pb1`, two draws a side in ABBA order, venv-e4b, every other setting as amendment 26's box;
- on a machine other than a host.

**Its reading is final.** The decision rule is amendment 26's: P53, P54 (HELD on amendment 26's box) and P55 HELD turn both flags on by
default for the Triton versions they cover. Otherwise they stay opt-in, and a FALSIFIED P53 is quoted as the prebound launches' cost on
the shipped arm.

**Budget.** One RTX 5090 at the policy rate ($0.85/h), 3 h guard, TC1's 98 GB host floor; about $1.20 with the download. This is in the
standing no-ask tier.

### Amendment 31 (2026-10-05T01:00Z, after amendment 28's read): Qwen3-30B-A3B's absmax pair over 60 steps (P56, P58 re-asked)

**Why.** Amendment 28 read P57 HELD on Mixtral (`tc1-5090-71`): the double-quantized absmax costs 2.3 % of the step for 2.04 GB.
Qwen3-30B-A3B's box (`tc1-5090-70`, a rented host) lost both speed pairs to instability (5.6 % and 23.8 % apart), and its step times
followed the host's load average (6.6 to 19.4). Its peak drop (1.33 GB) and held-out move (+0.0026) were inside their bands, but P56 is
one prediction and stays UNTESTED.

**This amendment** re-asks P56 (`_dq1` / `_dq0` in **[0.97, 1.03]** and the peak lower by **[1.25, 1.45] GB**) and P58's Qwen3 half
(|Δ held-out| ≤ **0.005**), bands unchanged:

- `TC1_STEPS=60`, so each median covers steps 11..60;
- the token `qwen3dqab` otherwise as amendment 28's box;
- on a machine other than two hosts (amendment 27's, load 30–37) and a host.

**Its reading is final.** The decision rule is amendment 28's: P56, P57 (HELD) and P58 HELD make `E4B_ABSMAX_DQ` the default for the
resident fused path. Otherwise it stays opt-in.

**Budget.** One RTX 5090 at the policy rate ($0.85/h), 3 h guard, TC1's 98 GB host floor; about $1.50. This is in the standing no-ask tier.

### Amendment 32 (2026-10-05T02:08Z, after an unregistered RTX A2000 decomposition): one variable, Triton 3.4 against 3.7.1, on one RTX 5090 (P59–P61)

**Why.** Amendment 24 read e4b's matched arm at **0.882×** in Unsloth's venv (torch 2.12.1, transformers 5.5.0, triton 3.7.1) against
the field image's (torch 2.8.0, transformers 5.18.0, triton 3.4.0). Its replay ruled out the padded LoRA delta's `bmm`.

An unregistered diagnostic on the owned RTX A2000 then split the three. It used a 4-layer real-router slice of Qwen3-30B-A3B, TC1's
tokens and recipe, `tc1_arm.py` unchanged, and three to six interleaved draws per environment:

- torch 2.8 with triton 3.7.1 forced in reads 0.931× torch 2.8 with triton 3.4;
- torch 2.12 at triton 3.7.1 adds nothing (1.011);
- transformers 5.5 against 5.18 adds nothing (1.005).

The device profile puts the gain in grouped-nf4-gemm's kernels: `_dgrad_nf4_grouped` about −40 % and `_gemm_nf4_grouped` about −15 % of
device time under triton 3.7. The A2000 runs that slice device-bound and the 5090 step is host-bound, so the share may not transfer. This
box reads the one variable on the 5090.

**The box** (token `qwen3tritonab`). One RTX 5090, venv-e4b (torch 2.8.0+cu128), TC1's qwen3 tokens and field recipe, `TC1_STEPS=60`
(50-step medians). Each of the matched and the shipped arm runs `_tr0` (venv-e4b's own triton 3.4) against `_tr1` (triton 3.7.1
installed alone into the box's work dir and put first on the arm's `PYTHONPATH`), two draws a side in ABBA order. The prebound launches
are off on both sides (`E4B_TRITON_PREBIND=0 GNF4_TRITON_PREBIND=0`): they cover triton 3.4 / 3.6, and on `_tr0` alone they would be a
second variable. The box avoids three hosts.

Engagement: each receipt's `env.triton` reads 3.4.* on `_tr0` and 3.7.* on `_tr1`, and its `prebind_ab` shows both flags off. A failed
triton 3.7.1 install leaves every `_tr1` arm an `install_failed` row.

**Predictions** (registered before the box):

- **P59** (matched): `_tr1` / `_tr0` s/step lies in **[0.82, 0.95]**, both sides stable. Most of amendment 24's 0.882 is Triton.
- **P60** (shipped): `_tr1` / `_tr0` lies in **[0.85, 0.98]**. The bf16-adapter step is shorter, so the same kernel gain is a different
  share.
- **P61:** on each arm, |mean held-out at N, `_tr1` − `_tr0`| ≤ **0.005**. On the A2000 the step-0 held-out was identical to 5 decimals
  across the two Tritons.

Each is FALSIFIED outside its band, and UNTESTED where a side is unstable, not VALID or not engaged.

**Decision rules.**

- **P59 and P61 HELD:** the 5090's environment gain is Triton's.
  - e4b's docs say that triton ≥ 3.7 (torch ≥ 2.12, or the override this box uses) runs grouped-nf4-gemm's training kernels faster.
  - grouped-nf4-gemm investigates why triton 3.4's code for those kernels is slower: its own registration.
  - The prebound launches gain triton 3.7 coverage, which is grouped-nf4-gemm's and e4b's own PRs.
- **P59 FALSIFIED high (above 0.95):** the A2000 decomposition does not transfer to the host-bound 5090 step, and the 0.882 stays
  unattributed between torch and transformers.
- No position against another framework is read here.

**Budget.** One RTX 5090 at the policy rate ($0.85/h), 3 h guard, TC1's 98 GB host floor; no Unsloth venvs are built. About $1.50 with
the download; this is in the standing no-ask tier.

### Amendment 33 (2026-10-05T02:19Z, after amendment 29's box): load-gated draws, and the same-stack pair re-asked under them (P50, P51)

**Why.** The same-stack speed pair has now gone unread on three boxes, each with one or two unstable pairs:

| box | host | unstable pairs |
|---|---|---|
| `tc1-5090-67` | Core Ultra 9 285K | Unsloth 18 %; e4b's field-image arm 8 % |
| `tc1-5090-68` | EPYC 7663 | e4b's same-stack arm 8 % |
| `tc1-5090-72` | EPYC 7C13, a host, 60-step runs | e4b's same-stack arm 13 %; field-image arm 6 % |

The samplers TC1 amendment 7 put beside every arm show why, on all but the 285K. The step is host-bound, and on these multi-tenant hosts
the host's load average follows the slow draws:

- `tc1-5090-72`: e4b's same-stack draws ran at a median load1 of 22.9 and 11.0;
- `tc1-5090-70`: 6.6 / 7.3 / 12.1 / 19.4 across its four draws;
- `tc1-5090-66`'s shipped pair: 4.0 against 19.0;
- `tc1-5090-68`: 30–37 throughout.

Pairs read stable at a median load1 of about 5 or below. A host, the 285K, lost pairs at a load near 1, a different and unexplained
cause, so it is avoided.

**The instrument.** `tc1_run.sh` now runs each arm through a gate.

- With `TC1_LOAD_GATE` set, an OK arm whose median host load1 over its own run exceeds the gate is set aside to `loadvoid/` and run again,
  at most `TC1_LOAD_RETRIES` more times while the deadline allows.
- The last attempt stands whatever its load. Every attempt writes a `LOADGATE` line, and the reducer prints them.
- Unset, nothing changes, so every box registered before this amendment keeps its instrument.

**The box.** The token `qwen3samestack` as amendment 29 ran it:

- `TC1_STEPS=60`, no reference arm;
- `TC1_LOAD_GATE=6.0` and `TC1_LOAD_RETRIES=2`;
- on a machine other than three hosts.

P50 (Unsloth/e4b on one stack in **[1.9, 2.9]**) and P51 (e4b venv-unsloth / venv-e4b in **[0.80, 0.95]**) are re-asked with their bands
unchanged, read as before: two stable VALID draws a side.

**Its reading is final.** No further re-draw follows under amendments 25, 27, 29 or 33.

**Budget.** One RTX 5090 at the policy rate ($0.85/h), 4 h guard (a voided draw adds up to one arm's time), TC1's 98 GB host floor; about
$2.50 with the download and up to two re-runs. This is in the standing no-ask tier.

### Amendment 34 (2026-10-05T03:26Z, after amendment 32's read): amendment 24's environment gain, split between transformers and torch on the 5090 (P62–P65)

**Why.** Amendment 24 read e4b's matched arm at 0.882× in Unsloth's environment (torch 2.12.1, transformers 5.5.0, triton 3.7.1) against
the field image's (torch 2.8.0, transformers 5.18.0, triton 3.4). An unregistered RTX A2000 decomposition put that gain in triton 3.7.1's
device code. Amendment 32 (`tc1-5090-74`) then read triton 3.7.1 alone at 0.992× on the 5090's matched arm (P59 FALSIFIED) and 0.971×
on its shipped arm (P60 HELD). By that amendment's rule, the gain stays unattributed between torch and transformers on the host-bound
5090 step.

The A2000 profile points at host work in both:

- torch 2.12 removed about 2,300 host events per 4-layer step, mostly in attention with a padded mask;
- transformers 5.5 removed about 560, in the router, where 5.18 casts the routing weights to bf16 and e4b casts them back.

On a 48-layer host-bound step those could matter.

**The box** (token `qwen3envsplit`). One RTX 5090, TC1's qwen3 tokens and field recipe, `TC1_STEPS=60`, load-gated draws
(`TC1_LOAD_GATE=6.0`, `TC1_LOAD_RETRIES=2`), avoiding three hosts. The matched arm in three environments, two
draws each in ABC CBA order:

| side | venv | torch | transformers | triton |
|---|---|---|---|---|
| `_e0` | venv-e4b | 2.8.0 | 5.18.0 | 3.4 |
| `_e1` | venv-e4b-tf55, built on the box exactly as venv-e4b but with transformers 5.5.0 | 2.8.0 | 5.5.0 | 3.4 |
| `_e2` | venv-unsloth + e4b | 2.12.1 | 5.5.0 | 3.7.1 |

The prebound launches are off on every side; they cover triton 3.4 and 3.6 only, so they would be a fourth variable. Engagement: each
receipt records the torch and transformers its side names, and both prebind flags off. A failed venv-e4b-tf55 build leaves `_e1` arms
`install_failed`.

**Predictions** (registered before the box):

- **P62** (transformers alone): `_e1` / `_e0` lies in **[0.90, 1.00]**.
- **P63** (torch 2.12 + triton 3.7, at transformers 5.5): `_e2` / `_e1` lies in **[0.85, 0.99]**.
- **P64** (the whole environment, amendment 24 re-read under the gate): `_e2` / `_e0` lies in **[0.80, 0.95]**.
- **P65:** |mean held-out at N| of `_e1` − `_e0` and of `_e2` − `_e0` are each ≤ **0.005**.

Each speed prediction needs two stable VALID draws per side. Each is FALSIFIED outside its band and UNTESTED where a side is unstable, not
VALID or not engaged.

**Decision rules.**

- **P62 HELD with the ratio at or below 0.97:** e4b finds what transformers 5.18 adds to its step, router casts first, and works around
  it in its own PR with its own A/B.
- **P63 HELD:** e4b's docs say that torch ≥ 2.12 runs its host-bound training step faster on an RTX 5090.
- No position against another framework is read here; amendment 33's box is the same-stack position.

**Budget.** One RTX 5090 at the policy rate ($0.85/h), 4 h guard, TC1's 98 GB host floor, with venv-unsloth built for `_e2`. About $2
with the download and the gate's possible re-runs; this is in the standing no-ask tier.


### Amendment 35 (2026-10-05T04:25Z, after amendment 33's read, before any box): amendment 26's prebound-launch A/B under triton 3.7.1 (P66–P68)

**Why.** Amendments 26 and 30 read the prebound Triton launches on an RTX 5090 under triton 3.4: the matched arm at 0.973× and the shipped
arm at 0.980× of the flags off. By amendment 26's rule both flags became the default for the Triton versions the prebound path covers.
experts4bit-qlora#1108 and grouped-nf4-gemm#471 added triton 3.7. Their evidence is from an RTX A2000 host: outputs bit-identical, and the
host µs per call lower with the flags on (one launch 25–51 → 19–39; grouped-nf4-gemm's fused forward 439–483 → 334–377). No training step
was timed. Triton 3.7.1's own launch is cheaper than 3.4's, so the saving per launch is smaller than amendment 26's A2000 figures.
Amendment 33's same-stack position ran e4b under triton 3.7.1 before #1108, so with the flags unset. Every e4b run in that environment now
takes the prebound path.

**The box** (token `qwen3prebind37`). One RTX 5090, TC1's qwen3 tokens and field recipe, `TC1_STEPS=60`, load-gated draws
(`TC1_LOAD_GATE=6.0`, `TC1_LOAD_RETRIES=2`), avoiding three hosts.

- Amendment 26's eight arms in its ABBA order: the shipped arm and the matched arm, each `_pb0` (both flags 0) against `_pb1` (both
  flags 1), two draws a side.
- Every arm in venv-unsloth with e4b and grouped-nf4-gemm at the box's pins (TC1's t212 install: torch 2.12.1+cu130, transformers 5.5.0,
  triton 3.7.1). Both pins must include #1108 and #471.
- Engagement: amendment 26's `prebind_ab` predicate, and each receipt records torch 2.12.* and triton 3.7.*.

**Predictions** (registered before the box):

- **P66** (shipped): `_pb1` / `_pb0` s/step lies in **[0.97, 1.00]**.
- **P67** (matched): `_pb1` / `_pb0` lies in **[0.97, 1.00]**.
- **P68:** on each arm, |mean held-out at N, `_pb1` − `_pb0`| ≤ **0.005**.

The basis: under triton 3.4 the 5090 read 0.980 (shipped) and 0.973 (matched). On the A2000 the 3.7 saving per call is a third
(RMSNorm) to a half (the fused GEMM) of the 3.4 one, so each ratio is expected near 0.985–0.995, and neither side should be slower. Each speed prediction needs two stable VALID
draws a side. Each is FALSIFIED outside its band and UNTESTED where a side is unstable, not VALID or not engaged.

**Decision rules.**

- **P66, P67 and P68 HELD:** triton 3.7 stays in the prebound path's supported versions, and the register gains a row for the default on
  triton 3.7.
- **Either ratio above 1.01, or P68 FALSIFIED:** triton 3.7 comes out of the supported versions, one PR in each repository, citing this
  box. Runs on 3.7 then keep Triton's own launch.
- **Otherwise** (a ratio in (1.00, 1.01], below 0.97, or UNTESTED): triton 3.7 stays covered and no speed is claimed for it.
- No position against another framework is read here.

**Budget.** One RTX 5090 at the policy rate ($0.85/h), 4 h guard, TC1's 98 GB host floor, venv-unsloth built for the t212 install.
About $2 with the download and the gate's possible re-runs; this is in the standing no-ask tier.

### Amendment 36 (2026-10-05T04:52Z, after amendment 33's read, before any box): grouped-nf4-gemm's compact padded LoRA delta, A/B for peak and speed on one stack (P69–P72)

**Why.** On one stack Unsloth peaks 3.22 GB below e4b (amendment 33: 24.27 vs 27.49 GB). Amendment 23's census put all of that gap in
two places:

- the fp32 expert absmax, 1.35 GB (double-quantizing it is the CLI trainer's default since #1105; the harness keeps it explicit);
- transients, led by grouped-nf4-gemm's padded LoRA delta: its zero-padded input block in the adapters' fp32 (0.62 GB, two live at the
  peak) and the batched products' outputs (0.45 GB, three live).

grouped-nf4-gemm#445 ships `NF4_QLORA_COMPACT_DELTA=1`, opt-in "until a within-box A/B decides the default". The delta becomes one
autograd node that saves its input instead of its padded block, and rebuilds the block in backward. Values and every gradient are
`torch.equal`. On an RTX A2000 (one layer, 380 tokens) it cut the memory saved per layer from 229 to 55 MB with fp32 adapters, and
added about 0.7 ms (+3.5 %) to a layer's backward device time. Under whole-layer checkpointing, one layer at a time holds those saved
blocks, so the expected effect is a lower backward peak, not a lower static footprint. No 5090 step has measured it at TC1's defaults.

**The box** (token `qwen3compactab`). One RTX 5090, TC1's qwen3 tokens and field recipe, `TC1_STEPS=60`, load-gated draws
(`TC1_LOAD_GATE=6.0`, `TC1_LOAD_RETRIES=2`), avoiding three hosts.

- The shipped and the matched arm, each `_cd0` (`NF4_QLORA_COMPACT_DELTA=0`, the default) against `_cd1` (`=1`), two draws a side in
  amendment 26's ABBA order. Every other setting is the default.
- Every arm in venv-unsloth with e4b and grouped-nf4-gemm at the box's pins (TC1's t212 install: torch 2.12.1+cu130, transformers 5.5.0,
  triton 3.7.1), the stack of the quoted position.
- Engagement, read off each receipt: `keep_ab.gnf4_compact_delta` is the side's flag, no layer kept its MoE activations, the padded LoRA
  path ran (`lean_ab.lora_path_calls.padded` > 0), and `env.torch` is 2.12.*.

**Predictions** (registered before the box):

- **P69** (matched, memory): the median peak falls by **[0.3, 2.0] GB** (`_cd0` − `_cd1`). The basis: the census's live padded block,
  0.62 GB at micro-batch 1, no longer held from forward to backward; the rebuilt block is transient.
- **P70** (matched, speed): `_cd1` / `_cd0` s/step lies in **[0.97, 1.02]**.
- **P71** (shipped, speed): `_cd1` / `_cd0` lies in **[0.97, 1.02]**. The rebuild adds device time; the one node replaces about ten
  autograd nodes per projection, so on this host-bound step the two may cancel.
- **P72:** on each arm, |mean held-out at N, `_cd1` − `_cd0`| ≤ **0.005**.

Each prediction needs two stable VALID draws a side. Each is FALSIFIED outside its band and UNTESTED where a side is unstable, not VALID
or not engaged.

**Decision rules.**

- **P69–P72 HELD:** `NF4_QLORA_COMPACT_DELTA` becomes grouped-nf4-gemm's default, in one PR citing this box. The position against
  Unsloth is not restated from this box; a later box reads peaks side by side.
- **P70 or P71 above 1.02:** it stays opt-in.
- **P69 below 0.3 GB:** it stays opt-in. The next memory lever is the padded block's size under a hot expert, not what it saves.
- **Otherwise** (a ratio below 0.97, P69 above 2.0 GB, or UNTESTED): it stays opt-in pending its own registration.
- No position against another framework is read here.

**Budget.** One RTX 5090 at the policy rate ($0.85/h), 4 h guard, TC1's 98 GB host floor, venv-unsloth built for the t212 install.
About $2 with the download and the gate's possible re-runs; this is in the standing no-ask tier.

### Amendment 37 (2026-10-05T06:50Z, after amendment 36's read, before any box): the compact padded LoRA delta again, with its backward releasing each intermediate at its last use, on another host (P73–P76)

**Why.** Amendment 36 (`tc1-5090-80`) found grouped-nf4-gemm's compact delta faster than registered (0.969 matched, 0.970 shipped) and
heavier, not lighter: the matched peak rose 0.229 GB. Its backward held every intermediate until it returned, so the padded output
gradient was still live while the input block and its gradient were rebuilt. grouped-nf4-gemm#473 releases each intermediate at its last
use; no operation, operand layout, dtype or call order changes, and every output and gradient stays `torch.equal`. On an RTX A2000, at
Qwen3-30B-A3B's shapes with a skewed router (one `lora_delta_grouped` call, fp32 and bf16 adapters, 380 and 1,100 tokens), its backward
peak went from 24–55 % above the autograd path's to 2–30 % below it in all eight cells, with time per call unchanged. That is a per-call
reading; the training step's peak is this box's question. A speed default also needs a second host: amendment 36's box was the only one.

**The box** (token `qwen3compactab2`). Amendment 36's box unchanged (the shipped and the matched arm, `_cd0` vs `_cd1`, two draws a side
in ABBA order, every arm in venv-unsloth, 60 steps, load-gated draws, `TC1_LOAD_GATE=6.0`, `TC1_LOAD_RETRIES=2`), with grouped-nf4-gemm
pinned at or after #473's merge, on a machine other than a host (amendment 36's) and the three avoided before (three hosts).
Engagement is amendment 36's.

**Predictions** (registered before the box):

- **P73** (matched, memory): the median peak changes by at most +0.05 GB and falls by at most 0.50 GB (`_cd0` − `_cd1` in
  **[−0.05, 0.50] GB**).
- **P74** (matched, speed): `_cd1` / `_cd0` lies in **[0.95, 0.99]**.
- **P75** (shipped, speed): `_cd1` / `_cd0` lies in **[0.95, 0.99]**.
- **P76:** on each arm, |mean held-out at N, `_cd1` − `_cd0`| ≤ **0.005**.

The basis: #473 changes no operation, so amendment 36's speed (0.969 / 0.970) should carry to another host within a few points, and the
A2000's per-call backward peaks now sit at or below the autograd path's. Each prediction needs two stable VALID draws a side. Each is
FALSIFIED outside its band and UNTESTED where a side is unstable, not VALID or not engaged.

**Decision rules.**

- **P73–P76 HELD:** `NF4_QLORA_COMPACT_DELTA` becomes grouped-nf4-gemm's default, in one PR citing amendments 36 and 37.
- **P73 FALSIFIED above (the peak rises more than 0.05 GB):** it stays opt-in; the release-early change did not reach the step's peak.
- **P74 or P75 above 0.99:** it stays opt-in; the speed did not replicate.
- **Otherwise** (a ratio below 0.95, a drop above 0.50 GB, or UNTESTED): it stays opt-in pending its own registration.
- No position against another framework is read here.

**Budget.** One RTX 5090 at the policy rate ($0.85/h), 4 h guard, TC1's 98 GB host floor, venv-unsloth built for the t212 install.
About $2 with the download and the gate's possible re-runs; this is in the standing no-ask tier.

### Amendment 38 (2026-10-05T08:17Z, after amendment 37's read, before any box): the compact padded LoRA delta's default decision, a third host and a second family (P77–P83)

**Why.** Two boxes have now read grouped-nf4-gemm's compact delta on Qwen3-30B-A3B in venv-unsloth:

| box | host | matched | shipped | matched peak |
|---|---|---|---|---|
| `tc1-5090-80` (amendment 36, before #473) | EPYC 7B13 | 0.969 | 0.970 | +0.229 GB |
| `tc1-5090-83` (amendment 37, with #473) | EPYC 7702P | 0.967 | 0.948 | −0.288 GB |

Amendment 37's rule kept the flag opt-in because the shipped ratio fell below a two-sided band, on the side the decision wanted. A default in
grouped-nf4-gemm changes every family's step, and no family but Qwen3-30B-A3B has been read with the flag. Mixtral-8x7B takes the padded
LoRA path too (TC2 amendment 8's box: 11,264 padded calls), and at default settings it peaks at 31.07 GB of the card's 32.

**The box** (tokens `qwen3compactab3` and `mixtralcompactab`, in that order). One RTX 5090, every arm in venv-unsloth with e4b and
grouped-nf4-gemm at the box's pins (grouped-nf4-gemm at or after #473), 60 steps, load-gated draws (`TC1_LOAD_GATE=6.0`,
`TC1_LOAD_RETRIES=2`), a 192 GB host floor, on a machine other than two hosts (amendments 36 and 37's) and three hosts.

- `qwen3compactab3`: amendment 36's box unchanged, the shipped and the matched arm, `_cd0` vs `_cd1`, two draws a side in ABBA order.
- `mixtralcompactab`: Mixtral-8x7B-Instruct at TC2's pin and field recipe, resident at default settings (the dense route), the matched arm
  only (the shipped arms skipped), `_cd0` vs `_cd1`, two draws a side.

Engagement is amendment 36's (the resolved flag, no kept layers, the padded route, torch 2.12).

**Predictions** (registered before the box), one-sided: the decision needs the flag no slower and no heavier, not a size of gain.

- **P77** (Qwen3, matched): `_cd1` / `_cd0` ≤ **0.99**.
- **P78** (Qwen3, shipped): `_cd1` / `_cd0` ≤ **0.99**.
- **P79** (Qwen3, matched peak): `_cd1` − `_cd0` ≤ **+0.05 GB**.
- **P80** (Mixtral, matched): `_cd1` / `_cd0` ≤ **1.01**. Mixtral routes 2 of 8 experts, so its padded blocks are small and the saving may be
  too; level is allowed.
- **P81** (Mixtral, matched peak): `_cd1` − `_cd0` ≤ **+0.05 GB**.
- **P82, P83:** on each arm of each family, |mean held-out at N, `_cd1` − `_cd0`| ≤ **0.005**.

Each needs two stable VALID draws a side, and is FALSIFIED on the wrong side of its bound and UNTESTED where a side is unstable, not VALID
or not engaged.

**Decision rules.**

- **P77–P83 HELD:** `NF4_QLORA_COMPACT_DELTA` becomes grouped-nf4-gemm's default, in one PR citing amendments 36, 37 and 38 (`=0` keeps
  the autograd path).
- **Any of them FALSIFIED:** it stays opt-in, and the read names which family and which side.
- **Any UNTESTED, none FALSIFIED:** it stays opt-in, and no further box is registered for this flag under these rules.
- No position against another framework is read here.

**Budget.** One RTX 5090 at the policy rate ($0.85/h), 4 h guard, a 192 GB host floor, venv-unsloth built for the t212 install, Qwen3 and
Mixtral downloaded. About $3 with the downloads and the gate's possible re-runs; this is in the standing no-ask tier.

### Amendment 39 (2026-10-05T09:39Z, after TC2 amendment 9's read, before any box): the packed 4,096-token regime with both frameworks on one stack (P84, P85, P86)

**Why.** Every TC1 position reads the field recipe, whose Alpaca rows are short. The receipts record about 1,000–1,400 real tokens per
optimizer step against the recipe's nominal 16,384 (seq 2,048 × micro-batch 2 × accum 4). There the step is host-launch-bound: the
5090's positions, the environment gain and every host lever were read in that regime. Packed training at a full sequence length is common
and puts about 12× the real tokens through each step. The device then does most of the work, and e4b's lead may shrink or reverse:

- e4b's thinnest lead is on the H100 (1.061), where its step is the most device-bound;
- the 2026-10-02 profiles (`…h100.2026-10-02.dispatch-profile`) put Unsloth's 5090 device time per step at 2.31 s against e4b's 2.96 s
  (9.868 × 0.234 against 6.169 × 0.480), e4b's lead then coming from host time;
- e4b's loss is Hugging Face's, which materialises the full-vocabulary logits and upcasts them to fp32. At 4,096 tokens that is about 1.2 GB
  of bf16 logits plus 2.5 GB each for the fp32 copy and its gradient. Amendment 23's census puts e4b's fixed memory at about 24.5 GB.

**The instrument** (bench/tc1, TC1 harness PR for this amendment):

- `TC1_PACK=1`: the field recipe's Alpaca examples, same template, tokenizer and order, extended past the 1,200 + 48 registered rows in
  `tp4_alpaca.py`'s own shuffled order (the prefix is checked byte-for-byte), joined with EOS and cut into rows of exactly `TC1_SEQ`
  tokens; labels are the inputs, no padding, full causal attention across example boundaries. Held-out rows are packed the same way from a
  disjoint pool. Unset, the field recipe's tokens file is byte-identical to before.
- `TC1_FREE_OUTPUTS=1`: each micro-batch's model output is released once its loss is read. Unset, the previous micro-batch's output, its
  logits included, stays referenced through the next forward and the optimizer step, inside every arm's measured peak. Every framework,
  every arm.
- The packed family is read against its own fixture: a receipt that is not packed, not at seq 4,096, not micro-batch 1 × accum 4, not
  16,384 real and 0 padded tokens on every step, or not `free_outputs` is VOID.

**The box** (token `qwen3samestack4k`). TC1 amendment 25's same-stack family as amendment 33 ran it, on the packed rows:

- `TC1_SEQ=4096 TC1_MB=1 TC1_ACCUM=4 TC1_PACK=1 TC1_FREE_OUTPUTS=1`, `TC1_STEPS=30`, held-out at steps 0 and 30 only
  (`TC1_EVAL_EVERY=30`, 8 rows of 4,096 tokens), e4b's reference arm not run;
- e4b's matched arm in venv-unsloth (two draws), Unsloth 2026.9.14 grouped_mm (two draws), e4b's matched arm in venv-e4b (`_t28`, two
  draws), every e4b arm resident at default settings;
- load-gated draws (`TC1_LOAD_GATE=6.0`, `TC1_LOAD_RETRIES=2`), avoiding three hosts.

**Predictions** (registered before the box):

- **P84:** with both frameworks on one stack, Unsloth/e4b lies in **[0.80, 1.60]**, both pairs stable. The band is wide on purpose: the
  field recipe's 2.352 is host time, and the 2026-10-02 device times point the other way.
- **P85:** e4b's matched arm in venv-unsloth over venv-e4b lies in **[0.80, 1.00]**, both sides stable. A device-bound step should gain less
  from torch 2.12's host savings than the field recipe's 0.900.
- **P86:** every e4b arm that runs completes resident (VALID). The estimate sits close to the card, so this is the prediction most at risk.

Each is FALSIFIED outside its band (P86: an e4b arm that OOMs) and UNTESTED where a side is missing, unstable or not engaged.

**Decision rules.**

- **P84 read with both pairs stable, whichever side it favours:** the ratio is recorded as Qwen3-30B-A3B's packed 4,096-token position
  (`e4b.train.h2h.unsloth.qwen3.5090.<date>.packed-4k`), beside the field recipe's 2.352, and STATUS names both regimes. A reading below
  1.00 is said as an e4b loss in that regime.
- **P86 FALSIFIED (e4b OOMs while Unsloth trains):** that is recorded as an e4b loss in that regime, with the peak where it failed. A
  chunked loss for e4b is then its own registration, and so is a 2,048-token packed box.
- **P85** says how much of the torch 2.12 gain survives a device-bound step; it moves no default.

**Budget.** One RTX 5090 at the policy rate ($0.85/h), 4 h guard, TC1's 98 GB host floor, venv-unsloth built for e4b's same-stack arms and
Unsloth. Six arms of 30 steps at an estimated 15–40 s a step: about $3 with the download; this is in the standing no-ask tier.

### Amendment 40 (2026-10-05T11:38Z, after amendment 39's read, before any box): the packed 4,096-token regime again, e4b with its chunked LM loss (P87, P88, P89)

**Why.** Amendment 39 (`tc1-5090-86`) found every e4b arm out of memory at step 1 on packed 4,096-token rows, allocating 2.32 GiB: the
fp32 copy of the full-vocabulary logits in Hugging Face's causal-LM loss. Unsloth trained the same rows at 24.86 GB. experts4bit-qlora#1142
adds an opt-in chunked LM loss (`E4B_CHUNKED_LM_LOSS`, applied by `enable_fast_train`): the loss is computed over token chunks under
non-reentrant checkpointing, so no chunk's logits are kept and the full logits are never materialised. Its loss matches the stock loss to
fp32 rounding, and its gradients sit inside run-to-run noise. On an RTX A2000 a 4-layer slice of the same checkpoint hit the stock path's
exact 2.32 GiB failure at 4,096 tokens and trained through it chunked, at 7.11 GiB.

**The box** (token `qwen3samestack4kce`). Amendment 39's box unchanged — the same packed rows (`TC1_PACK=1 TC1_SEQ=4096 TC1_MB=1
TC1_ACCUM=4 TC1_FREE_OUTPUTS=1`), amendment 25's same-stack arms, e4b's reference not run — with:

- `TC1_E4B_ENV="E4B_CHUNKED_LM_LOSS=1"` on every e4b arm (512-token chunks), e4b's other settings at their defaults;
- `TC1_STEPS=40`, held-out at 0 and 40 only (`TC1_EVAL_EVERY=40`): amendment 39's Unsloth draws were 7.7 % apart over 20 median steps on a
  busy host;
- load-gated draws, avoiding three hosts;
- grouped-nf4-gemm at main, e4b at this amendment's merge (after #1142).

Engagement: amendment 39's packed fixture on every arm, and on every e4b arm the receipt's `chunked_lm_loss` record (new in `tc1_arm.py`:
the variable set, e4b has the loss, training forwards went through it, none fell back at run time).

**Predictions** (registered before the box):

- **P87:** with both frameworks on one stack, Unsloth/e4b lies in **[0.80, 1.60]**, both pairs stable (amendment 39's P84, unread there).
- **P88:** e4b's matched arm in venv-unsloth over venv-e4b lies in **[0.80, 1.00]**, both sides stable (amendment 39's P85).
- **P89:** every e4b arm that runs completes resident (VALID). The chunked loss removes the 2.32 GiB allocation that failed and the bf16
  logits beside it, against amendment 39's 29.5 GiB in use at the failure.

Each is FALSIFIED outside its band (P89: an e4b arm that OOMs) and UNTESTED where a side is missing, unstable or not engaged.

**Decision rules.**

- **P87 read with both pairs stable and P89 HELD, whichever side it favours:** the ratio is recorded as Qwen3-30B-A3B's packed 4,096-token
  position, labelled "e4b with `E4B_CHUNKED_LM_LOSS=1`, opt-in" (`e4b.train.h2h.unsloth.qwen3.5090.<date>.packed-4k-chunked`), beside
  amendment 39's out-of-memory row. A reading below 1.00 is said as an e4b loss in that regime.
- **P89 HELD:** whether the chunked loss becomes e4b's default is its own registration, with its cost read on the field recipe.
- **P89 FALSIFIED:** the chunked loss alone does not fit the regime on 32 GB; the next memory lever (the absmax double-quantized, the
  compact delta) is its own registration.

**Budget.** One RTX 5090 at the policy rate ($0.85/h), 4 h guard, TC1's 98 GB host floor, venv-unsloth built for e4b's same-stack arms and
Unsloth. Six arms of 40 steps at an estimated 12–20 s a step: about $3 with the download; this is in the standing no-ask tier.

### Amendment 41 (2026-10-05T13:16Z, after amendment 39's read, with amendment 40's box running): e4b's chunked LM loss at the field recipe — its default decision (P90–P93)

**Why.** Amendment 39 found e4b at its defaults out of memory on packed 4,096-token rows, on the fp32 copy of the full-vocabulary logits.
experts4bit-qlora#1142 adds `E4B_CHUNKED_LM_LOSS` (opt-in), and amendment 40's box reads whether it fits that regime. A default must also
cost the common case nothing it should not: the field recipe's short rows. On an RTX A2000 4-layer slice, where the LM head is a large
share of the step, the chunked loss cost 2–6 %; on the 48-layer step the head is a far smaller share. Each chunk's logits are recomputed in
backward, and finding the supervised tokens costs one host sync per training forward.

**The box** (token `qwen3chunkab`). One RTX 5090, TC1's qwen3 tokens and field recipe, 60 steps, load-gated draws (`TC1_LOAD_GATE=6.0`,
`TC1_LOAD_RETRIES=2`), avoiding three hosts:

- the shipped and the matched arm, each `_ce0` (`E4B_CHUNKED_LM_LOSS=0`, the default) against `_ce1` (`=1`, 512-token chunks), two draws a
  side in ABBA order;
- every arm in venv-unsloth with e4b and grouped-nf4-gemm at the box's pins (TC1's t212 install), every other setting at its default.

Engagement: each receipt's `chunked_lm_loss` record (amendment 40): `_ce1` arms chunked their training forwards with no run-time fallback,
`_ce0` arms chunked none; `env.torch` 2.12.*.

**Predictions** (registered before the box), one-sided, as amendment 38 learned: the decision needs the switch no slower and no heavier.

- **P90** (matched): `_ce1` / `_ce0` ≤ **1.01**.
- **P91** (shipped): `_ce1` / `_ce0` ≤ **1.01**.
- **P92** (matched peak): `_ce1` − `_ce0` ≤ **+0.05 GB**.
- **P93:** on each arm, |mean held-out at N, `_ce1` − `_ce0`| ≤ **0.005**.

Each needs two stable VALID draws a side, and is FALSIFIED on the wrong side of its bound and UNTESTED where a side is unstable, not VALID
or not engaged.

**Decision rules.**

- **P90–P93 HELD, and amendment 40's P89 HELD:** `E4B_CHUNKED_LM_LOSS` becomes e4b's default in `enable_fast_train` (512-token chunks;
  `=0` keeps the stock loss), in one PR citing amendments 39, 40 and 41.
- **P90–P93 HELD but P89 not HELD:** it stays opt-in; the chunked loss does not by itself buy the regime it is for.
- **Any of P90–P93 FALSIFIED:** it stays opt-in, and the read names which arm and which side.
- **Any UNTESTED, none FALSIFIED:** it stays opt-in pending a re-ask.
- No position against another framework is read here.

**Budget.** One RTX 5090 at the policy rate ($0.85/h), 4 h guard, TC1's 98 GB host floor, venv-unsloth built for the t212 install.
About $2 with the download; this is in the standing no-ask tier.

### Amendment 42 (2026-10-05T13:57Z, after amendment 38's read, before any box): the same-stack position on a second host, on the current code (P94, P95)

**Why.** The Qwen3-30B-A3B position to quote, Unsloth/e4b **2.352** (amendment 33, `tc1-5090-76`), is one box on one host model, an AMD
EPYC 7B13. Two later readings say the host can move e4b's step a lot:

- amendment 38's box (EPYC 9655) stepped e4b's matched arm in 2.17 s, against 3.4–3.9 s on EPYC 7B13 and 7702P hosts, with the same code
  and card;
- TC2 amendment 9 traced most of Mixtral's 0.836 to the host: Unsloth's Mixtral step was 3.0 s on a Core Ultra 9 285K and 3.7 s on an
  EPYC 7B13, while e4b's moved little.

Positions are within-box readings of their host, but a quoted number should survive a second host. The code also moved since amendment
33: the prebound launches now cover triton 3.7 (#1108), so both of e4b's sides take them.

**The box** (token `qwen3samestackh2`). Amendment 33's box unchanged — amendment 25's same-stack family, `TC1_STEPS=60`, no reference arm,
load-gated draws (`TC1_LOAD_GATE=6.0`, `TC1_LOAD_RETRIES=2`) — on the current code (e4b at this amendment's merge, grouped-nf4-gemm at
main), on a machine other than a host (amendment 33's) and three hosts. Nothing else is set.

**Predictions** (registered before the box):

- **P94:** Unsloth/e4b on one stack lies in **[1.9, 2.9]**, both pairs stable (amendment 25's P50 band).
- **P95:** e4b's matched arm in venv-unsloth over venv-e4b lies in **[0.80, 0.95]**, both sides stable (P51's band).

Each is FALSIFIED outside its band and UNTESTED where a side is missing, unstable or not engaged.

**Decision rules.**

- **P94 HELD:** 2.352 stays the position to quote; this box's reading and host are recorded beside it, and STATUS says it held on two
  hosts.
- **P94 FALSIFIED:** STATUS quotes the two hosts' readings as the position's range, each with its host, and the 2.352 row's note says it
  depends on the host. Which of the host and the code moved it is not read from this box.
- **P95** replicates the environment gain once more; it moves no default.

**Budget.** One RTX 5090 at the policy rate ($0.85/h), 4 h guard, TC1's 98 GB host floor, venv-unsloth built. About $2 with the download;
this is in the standing no-ask tier.

### Amendment 43 (2026-10-05T15:34Z, after amendment 40's read, before any box): the packed 4,096-token regime with e4b's chunked loss again, the LoRA loop read as a recorded route (P96, P97, P98)

**Why.** Amendment 40's box (`tc1-5090-91`) showed the chunked LM loss doing its job: every e4b arm trained the packed rows to step 40
at a 32.4–32.6 GB peak, where amendment 39's had OOMed at step 1. But every e4b arm read VOID under TC1's rule that a fused arm's
per-expert LoRA loop never runs. On those rows grouped-nf4-gemm's `auto` route took the loop on every step for about 1.5 % of its delta
calls (at most 2.9 %): the calls whose padded block would exceed its 2 GiB limit (`NF4_QLORA_PAD_BYTES_LIMIT`), which a hot expert's block
does at 4,096 tokens. That is e4b's default route doing what it was built to do; the rule was written for the field recipe, where the loop
never runs, to catch a path that silently fell back.

**The change of instrument** (this family only): a fused e4b arm's per-expert loop is a recorded route, not a VOID, while its share of a
step's delta calls stays at or below **5 %** on every step; above that the arm is VOID as before. The share is printed for every e4b arm.
Every other family keeps the rule, and amendment 40's box reads as it did.

**These bands are not blind.** Read as if VALID, amendment 40's box said Unsloth/e4b 1.43 and the environment 0.892 on an EPYC 7K62. The
bands below were set with those numbers in view; this box is their replication on another host, not a test of a prediction made without
them.

**The box** (token `qwen3samestack4kce2`). Amendment 40's box unchanged — packed rows of exactly 4,096 real tokens (`TC1_PACK=1
TC1_SEQ=4096 TC1_MB=1 TC1_ACCUM=4 TC1_FREE_OUTPUTS=1`), `TC1_E4B_ENV="E4B_CHUNKED_LM_LOSS=1"`, 40 steps, held-out at 0 and 40, amendment
25's same-stack arms, e4b's reference not run, load-gated draws — on a machine other than a host (amendment 40's), three hosts,
A host and 57910.

**Predictions** (registered before the box):

- **P96:** with both frameworks on one stack, Unsloth/e4b lies in **[1.25, 1.65]**, both pairs stable.
- **P97:** e4b's matched arm in venv-unsloth over venv-e4b lies in **[0.84, 0.95]**, both sides stable.
- **P98:** every e4b arm that runs completes resident and VALID under this family's rule.

Each is FALSIFIED outside its band (P98: an e4b arm that OOMs) and UNTESTED where a side is missing, unstable or not engaged.

**Decision rules.**

- **P96 read with both pairs stable and P98 HELD, whichever side it favours:** the ratio is recorded as Qwen3-30B-A3B's packed 4,096-token
  position, labelled "e4b with `E4B_CHUNKED_LM_LOSS=1`, opt-in; grouped-nf4-gemm's loop route at the recorded share"
  (`e4b.train.h2h.unsloth.qwen3.5090.<date>.packed-4k-chunked`), beside amendment 39's out-of-memory row.
- **Amendment 41's default decision reads this box's P98 in place of amendment 40's P89**, which read UNTESTED on the loop rule, not on
  fit. With P98 HELD and amendment 41's P90–P93 HELD, `E4B_CHUNKED_LM_LOSS` becomes e4b's default in `enable_fast_train`.
- **P98 FALSIFIED:** the chunked loss alone does not fit the regime on this host; the read says where it failed.

**Budget.** One RTX 5090 at the policy rate ($0.85/h), 4 h guard, TC1's 98 GB host floor, venv-unsloth built. About $1.6 with the download;
this is in the standing no-ask tier.

### Amendment 44 (2026-10-05T17:12Z, after amendment 41's read, with amendment 43's box running and unread): e4b's chunked LM loss as `auto` — its default decision (P99–P103)

**Why.** The chunked LM loss is what lets e4b train packed 4,096-token Qwen3 rows (amendments 39, 40). At the field recipe it costs the
shipped arm 1.049 of its step (amendment 41, P91 FALSIFIED), so `=1` stays opt-in. experts4bit-qlora#1178 adds `E4B_CHUNKED_LM_LOSS=auto`:
a training forward chunks only when its stock fp32 logits (positions × vocabulary × 4 bytes, read from the labels' shape) would reach
1 GiB, and a smaller one runs the stock forward untouched (`small_calls`). The gate was set from shapes, not timings. TC1's field
micro-batches are 0.29 GiB at the median and 0.64 GiB at the largest over a 60-step run, and the two longest of its 1,200 rows padded
together are 0.86 GiB. One packed 4,096-token row is 2.32 GiB. So on the field recipe `auto` should be the stock path, and on packed rows
it is `=1`'s path exactly: every packed forward is 4,096 positions over the gate, and #1178's tests pin both sides of it. This box reads
the field side. Amendment 43's box, running `=1` on packed rows, reads the packed side (its P98).

**The box** (token `qwen3chunkauto`). Amendment 41's box with `auto` in place of `1`. One RTX 5090, TC1's qwen3 tokens and field recipe,
60 steps, load-gated draws (`TC1_LOAD_GATE=6.0`, `TC1_LOAD_RETRIES=2`), avoiding a host (amendment 41's host, where every attempt
ran above the gate) and three hosts:

- the shipped and the matched arm, each `_ca0` (`E4B_CHUNKED_LM_LOSS=0`, the default) against `_ca1` (`=auto`), two draws a side in ABBA
  order;
- every arm in venv-unsloth with e4b (at a main that has #1178) and grouped-nf4-gemm at the box's pins (TC1's t212 install), every other
  setting at its default.

Engagement: each receipt's `chunked_lm_loss` record. `_ca1` arms have `env` `auto`, a patched model, the `small_calls` counter and no
run-time fallback; `_ca0` arms have nothing patched and no chunked or gated forward; `env.torch` 2.12.*. Whether the gate fired is P99's
to score, not validity's.

**Predictions** (registered before the box, and before amendment 43's box is read), one-sided:

- **P99** (the gate, structural): on every `_ca1` arm, `chunked_calls` 0 and `small_calls` 240 (every training forward of 60 steps × 4).
  FALSIFIED iff a VALID `_ca1` arm chunked a forward (`chunked_calls` > 0: the gate fired). HELD iff every `_ca1` arm is VALID and reads
  exactly 0 / 240. An arm that chunked nothing but gated another count leaves P99 UNTESTED: that is an extra or missing training forward,
  a question about the instrument or the trainer, and the read reports the count.
  (This split was made at review, 2026-10-05T18:44Z, before any box: the first text and the reducer disagreed on an arm that chunked nothing but gated a count other than 240.)
- **P100** (shipped): `_ca1` / `_ca0` ≤ **1.02**.
- **P101** (matched): `_ca1` / `_ca0` ≤ **1.02**.
- **P102** (matched peak): `_ca1` − `_ca0` ≤ **+0.05 GB**.
- **P103:** on each arm, |mean held-out at N, `_ca1` − `_ca0`| ≤ **0.005**.

Under P99 the `_ca1` side runs the stock forward plus one gate check per forward, so P100 and P101 guard against a cost nobody expects.
Their bound, 1.02 rather than amendment 41's 1.01, sits above the default side's draw spread amendment 41 read on the same arms (1.4 % shipped,
0.8 % matched; its chunked side's were 4.8 % and 5.4 % on a loaded host), because this is close to an A/A reading. P100–P103 each need two stable VALID draws a side, and are FALSIFIED on the wrong
side of their bound and UNTESTED where a side is unstable, not VALID or not engaged.

**Decision rules.**

- **P99–P103 HELD, and amendment 43's P98 HELD:** `auto` becomes e4b's default in `enable_fast_train` and the CLI trainer
  (`E4B_CHUNKED_LM_LOSS` unset means `auto`; `0` keeps the stock loss everywhere; `1` or a chunk size chunks every training forward), in
  one PR citing amendments 39, 40, 41, 43 and 44. This rule replaces amendments 41 and 43's rule for `=1`, which amendment 41's read already
  closed (P91 FALSIFIED).
- **P99–P103 HELD but P98 not HELD:** `auto` stays opt-in; the chunked loss does not by itself buy the regime it is for.
- **P99 FALSIFIED:** the gate fired on the field recipe, which the shapes say it cannot. `auto` stays opt-in and the read finds the forward.
- **Any of P100–P103 FALSIFIED:** `auto` stays opt-in, and the read names which arm and which side.
- **Any UNTESTED, none FALSIFIED:** `auto` stays opt-in pending a re-ask.
- No position against another framework is read here.

**Budget.** One RTX 5090 at the policy rate ($0.85/h), 4 h guard, TC1's 98 GB host floor, venv-unsloth built for the t212 install. About
$2.5 with the download; this is in the standing no-ask tier.

### Amendment 45 (2026-10-05T19:17Z, after TC1c amendment 9's read, before any box): OMP_NUM_THREADS at the host's physical cores against the container's CPU allotment (P104, P105, P106)

**Why.** Since phase 3 (F19) every TC1 arm has run with `OMP_NUM_THREADS` set to the host's physical cores, and a rented container can be
held to far fewer. TC1c amendment 9's rented H100 pod was allotted 18 vCPUs and ran 72 threads. e4b's draws there came 18 % and 29 %
apart while Unsloth's held. The provider lists a 5090 rental's share of its host in `cpu_cores_effective` (for example 24 of 96 cores on machine
A host), and the busiest host this campaign used, a host, shows 256 CPUs to a one-GPU container that ran 128 threads. If the allotment is
enforced as a CFS quota, idle OpenMP workers spin into it and the main thread is throttled. e4b's step is the host-bound one, so that would
cost e4b most. It would also be one cause of TC1 amendment 38's unread lead: e4b's step was 37–44 % shorter on a host whose container saw
48 CPUs than on the 256-CPU host. No box has recorded the allotment (#1196 adds it), so this registration is also the probe.

**The box** (token `qwen3ompab`). One RTX 5090, TC1's qwen3 tokens and field recipe, 60 steps, load-gated draws (`TC1_LOAD_GATE=6.0`,
`TC1_LOAD_RETRIES=2`):

- e4b's matched arm and Unsloth's matched arm, both in venv-unsloth (amendment 25's same-stack pair), each `_om0` (`OMP_NUM_THREADS` = the
  host's physical cores, as every box so far) against `_om1` (`OMP_NUM_THREADS` = the container's allotment: the cgroup v2 `cpu.max` quota,
  else the v1 CFS quota, in CPUs rounded up, capped by the affinity count), two draws a side in ABBA order;
- the lane computes the allotment before any install. A host whose allotment is not below its physical cores has no contrast. It refuses
  with rc 18 (a host floor), and the launcher's lane-refusal class names the machine for the next draw.

Engagement: each receipt's `arm_facts` records `omp_num_threads`, and torch's intra-op pool matches it. Both frameworks run on torch 2.12.*.
The scorer requires every `_om1` receipt of a framework to run fewer threads than every `_om0` receipt, else UNTESTED for want of contrast.

**Predictions** (registered before the box), one-sided:

- **P104** (e4b): `_om1` / `_om0` ≤ **0.97**, at least 3 % faster at its allotment.
- **P105** (Unsloth): `_om1` / `_om0` ≤ **1.01**, no slower at its allotment.
- **P106:** on each framework, |mean held-out at N, `_om1` − `_om0`| ≤ **0.005**.

Each needs two stable VALID draws a side. Each is FALSIFIED on the wrong side of its bound, and UNTESTED where a side is unstable, not VALID,
not engaged or without contrast.

**Decision rules.**

- **P104, P105 and P106 HELD:** later TC1 and TC1c boxes run every arm, of every framework, at the container's allotment. The registration
  that does so cites this read. STATUS says that every position quoted before it ran at the host's physical cores. A separate registration
  asks whether e4b should size torch's pool to the container by default, and later registrations re-read the quoted positions under the new
  policy. Until they do, the old positions stay quoted.
- **P104 FALSIFIED:** the thread count is not e4b's lever on that host. The harness keeps the physical cores. TC1c amendment 9's instability
  stays unexplained.
- **P104 HELD, P105 FALSIFIED:** the harness keeps the physical cores (a policy must hold for both frameworks), and the read reports both.
- **Any UNTESTED, none FALSIFIED:** a re-ask is allowed.
- **Three draws in a row refused for no contrast** (each on a new machine): the read records that those provider containers carried no CPU quota
  below their physical cores, and this amendment closes without a box.
- No position against another framework is read here.

**Budget.** One RTX 5090 at the policy rate ($0.85/h), 4 h guard, TC1's 98 GB host floor, venv-unsloth built. About $2.5 with the download;
a refused draw costs about a cent. This is in the standing no-ask tier.
### Amendment 46 (2026-10-05T20:32Z, after RD1's read, before any box): grouped-nf4-gemm's decoded route against its fused kernels, A/B on one RTX 5090, OLMoE and Qwen3-30B-A3B (P107–P111)

**Why.** Lane RD1 read grouped-nf4-gemm's frozen-expert GEMM routes per call on one RTX 5090
(`bench/moegen/rd1/RESULTS-rd1.md`, experts4bit-qlora#1201).
- Its `decoded_cap` arm is `dequant_groups` for a chunk of groups, then one Triton grouped bf16 GEMM launch, with the decode transient capped at
  256 MiB. It was at most 0.85 of the best shipped route at seq 512 and 2048 on 4 of the 7 many-group families: DECODED HELD.
- Across RD1's many-group cells it beat the fused kernels wherever a call had at least 48 rows per present group (0.37–0.98 × v1), and lost
  at 37 or fewer (1.05–2.24 × v1).
- grouped-nf4-gemm#487 ships the route opt-in, as `GNF4_TRAIN_GEMM=decoded`, with `auto` untouched.
- RD1's decision names this box as the route's licence: a per-call win is not a step-time claim.

**The box's first step: the sm_120 gate.**
- **What it runs.** Before any arm, `tc1_decoded_gate` runs grouped-nf4-gemm's compiled tests for the route on the box's card. They run from
  a checkout at `GNF4_SHA` (the installed package's commit) in venv-e4b, the arms' venv:
  - `kernel/test_nf4_route.py -k "decoded or cap_bounds or dequant_groups"`: RD1's fp32-reference gate (the route's error at most 2× the
    dense route's on every call), capped == uncapped bit for bit, the cap's bound on the decode transient, and `dequant_groups`
    bit-equal to `dequant_ref`;
  - `kernel/test_nf4_route_decision.py`: `auto` never answers `decoded`.
- **What counts as passing.** Each run must also pass every test `DECGATE_REQUIRED` names for it. A grouped-nf4-gemm without the route has
  none of those tests, and `-k` alone would then select only the dequant tests and pass. That was rehearsed at gnf4 `054be19`, from before #487.
- **A failure refuses the box before any timing.** That covers a failed or missing test and a gate that cannot run: `BOX_REFUSED
  decoded-gate`, exit 19.
  - 19 is not one of the host-limited codes the launcher admits as machine evidence (13, 14, 17, 18), because a kernel defect names no machine.
  - `decgate.json` is the record.
- **Rehearsed on the seat's RTX A2000** (correctness only, no timing):
  - #487's head passed (24 + 38 tests);
  - `054be19` was refused for missing tests;
  - a SHA that cannot be checked out was refused.

**The box.** One RTX 5090, venv-e4b (torch 2.8.0+cu128, triton 3.4.0, the software RD1 measured), `TC1_STEPS=60`.
- **Draws:** load-gated (`TC1_LOAD_GATE=6.0`, `TC1_LOAD_RETRIES=2`), avoiding four hosts.
- **Pins:** grouped-nf4-gemm at #487's merge; e4b at a main that carries this amendment.
- **Two families:** each runs the fused kernels (`_dec0`, `GNF4_TRAIN_GEMM=fused`) against the decoded route (`_dec1`, `=decoded`,
  `GNF4_DECODED_MAX_BYTES` at its 256 MiB default).
  - Arm: the matched arm (fp32 adapters, matched init), two draws a side in ABBA order, every arm resident, every other setting at its default.
  - Side 0 is what `auto` runs on these calls today, which all have more than 16 present groups.
  - **`olmoedecab`:** OLMoE-1B-7B-0924-Instruct at TC2's pin, through `tc1_prepare` (TC1's field recipe). It has 64 experts, top-8: a
    field micro-batch's median of about 512 positions puts about 64 rows on each expert, above RD1's line.
  - **`qwen3decab`:** Qwen3-30B-A3B, TC1's qwen3 tokens. It has 128 experts, top-8: about 32 rows per expert at the median, below the line.

Engagement is read from each arm's `route_ab` record:
- `_dec1` resolves `decoded` and counts decoded forward and dgrad calls, with no dense forward;
- `_dec0` resolves `fused` and counts no decoded forward (the counter is present, as at #487) and no dense forward;
- every arm's `env.torch` is 2.8.*.

**Predictions** (registered before the box):
- **P107** (the gate, structural): the sm_120 gate passes.
  - FALSIFIED iff it ran and a test failed. The box then ends and P108–P111 are UNTESTED.
  - HELD iff every run exited 0 with no failure, error or skip, and every required test passed.
  - UNTESTED otherwise.
- **P108** (OLMoE): dec1/dec0 s/step ≤ **0.95**, on the median AND on every one of the four cross-draw ratios.
  - P108's HELD moves a default, so it is bounded at the upper end of the instrument's own interval: a median at or below 0.95 with any
    cross-draw ratio above it reads FALSIFIED (this bound was set at review, 2026-10-05, before any box).
  - The expectation is about 0.85: RD1 read 0.79 (skewed) and 0.73 (uniform) × v1 per call at seq 512, and the expert GEMMs (forward,
    recompute, dgrad) are a large part of this step but not all of it.
- **P109** (Qwen3-30B-A3B): dec1/dec0 lies in **[0.97, 1.25]**.
  - Below the line no win of 3 % is expected. Nor should the loss exceed RD1's per-call reading at 512 rows (1.05 skewed, 1.35 uniform)
    on an expert-dominated step.
- **P110:** on each family, |mean held-out at N, dec1 − dec0| ≤ **0.01**.
  - Both routes decode the same bytes; they differ only in the GEMM's accumulation order (matched-set EQUIVALENT).
- **P111:** on each family, matched peak dec1 − dec0 ≤ **+0.30 GB**.
  - The route's decode transient is at most 256 MiB a call; RD1 read 180–327 MiB above the inputs on the many-group shapes.

P108–P111 each need two stable VALID draws a side. They are FALSIFIED outside their bound, and UNTESTED where a side is unstable, not VALID
or not engaged.

**Decision rules.**
- **P107, P108, P110 and P111 HELD:** grouped-nf4-gemm's `auto` takes the decoded route on compute capability (12, 0), the card measured
  (RTX 5090), for a call with more than `DENSE_AUTO_MAX_GROUPS` present groups and at least 48 rows per present group (RD1's per-call line).
  - That is grouped-nf4-gemm's own PR, citing RD1 and this box.
  - Other capabilities, other 12.x parts included, keep today's route until they are measured; so do calls below the line.
    (The scope was narrowed from 12.x to (12, 0) at review, 2026-10-05, before any box.)
  - If P109 is FALSIFIED below 0.97 (Qwen3-30B-A3B gains below the line too), the same PR still lands at 48, which never moves a call that
    lost per call, and a lower line is registered as a re-ask.
  - If P109 is FALSIFIED above 1.25, the read names it; it does not change this rule, which keeps those calls fused.
- **P108 FALSIFIED:** `auto` is unchanged and the route stays opt-in.
- **P110 or P111 FALSIFIED:** `auto` is unchanged, and the read names the family.
- **P107 FALSIFIED:** the box was refused before any arm. The route is fixed in grouped-nf4-gemm before any re-draw.
- **Any UNTESTED, none FALSIFIED:** `auto` is unchanged pending a re-ask.
- No position against another framework is read here.

**Budget.** One RTX 5090 at the policy rate ($0.85/h), a 4 h guard, and TC1's 98 GB host floor.
- No Unsloth venv is built for these tokens.
- About $3 with both downloads (OLMoE about 14 GB, Qwen3-30B-A3B about 61 GB). This is in the standing no-ask tier.

### Amendment 47 (2026-10-06T00:25Z, after amendments 43, 44 and 45's reads, before any box): where e4b's packed-row memory goes, against Unsloth's — the census on packed 4,096-token rows (P112, P113, P114)

**Why.** On packed 4,096-token rows e4b with its chunked LM loss peaked at 32.47 GB against Unsloth's 24.86 (amendment 43), about 1.1 GB
under the RTX 5090's capacity. `auto` (amendment 44, #1203) makes those rows e4b's default path, so that headroom is now the margin on every
long-row run. Part of the 7.6 GB gap is known: TC1's e4b arms run the library default, the fp32 expert absmax, which amendment 23 measured
1.35 GB above Unsloth's double-quantized one. The rest scales with tokens per micro-batch, because amendment 23's field-recipe transient gap
was 0.43 GB. Amendment 23's largest e4b transients were grouped-nf4-gemm's padded LoRA delta, a zero-padded fp32 input block and its
products. Those blocks grow with the hottest expert's rows, and at 4,096 tokens they reach the delta's 2 GiB pad limit (amendments 40 and
43 saw the loop that limit triggers). grouped-nf4-gemm's opt-in compact delta (`NF4_QLORA_COMPACT_DELTA=1`) was built to shrink that
transient. It took 0.29 GB off the field recipe's matched peak (amendment 37), where the block is small.

**The box** (token `qwen3memc4k`). One RTX 5090, amendment 39's packed rows (`TC1_PACK=1`, seq 4,096, micro-batch 1 × accum 4,
`TC1_FREE_OUTPUTS=1`), the matched set, 20 steps, one draw per arm in this order, each with the harness's memory census on
(`--mem-census 1`), every arm in venv-unsloth:

- e4b `fused_attn4_m_p4`: the library's defaults (fp32 absmax, the padded delta, the chunked LM loss as `auto`);
- e4b `fused_attn4_m_p4_lev`: `E4B_ABSMAX_DQ=1` + `NF4_QLORA_COMPACT_DELTA=1`, e4b's two memory levers;
- Unsloth `ckpt_unsloth_m_p4`: TC1's qwen3 Unsloth arm (grouped_mm).

Validity: amendment 39's packed-row predicates. On e4b, the levers its tag names (`absmax_dq`, grouped-nf4-gemm's `gnf4_compact_delta`), and
chunked training forwards with no fallback. The per-expert loop is a recorded route up to 5 % of a step's delta calls (amendment 43). The
census slows the step, so no speed is read.

**Predictions** (registered before the box):

- **P112** (the instrument): the census attributes at least 90 % of each arm's peak to named groups, as amendment 23's P42 did.
- **P113:** e4b's defaults peak **5.0 to 10.0 GB** above Unsloth's (peak allocated). The band was set with amendment 43's 7.6 GB, a
  `peak_vram_gb` reading, in view.
- **P114:** with both levers, e4b's peak is at most **3.0 GB** above Unsloth's: the absmax and the padded delta are most of the gap.

**Decision rules.** This is a measurement, not a position. The read names each excess's largest class and groups at the peak.

- **P114 HELD:** the levers close most of the packed gap. A registered A/B reads the compact delta's speed on packed rows, the regime
  where it matters, and asks for a size-gated default the way amendment 44 did for the chunked loss.
- **P114 FALSIFIED:** the read names what is left, and the next registration targets it.
- Positions stay with the boxes that read them.

**Budget.** One RTX 5090 at the policy rate ($0.85/h), 3 h guard, TC1's 98 GB host floor, venv-unsloth built. About $1.5 with the download;
this is in the standing no-ask tier.

### Amendment 48 (2026-10-06T03:19Z, after amendment 47's read, before any box): grouped-nf4-gemm's bucketed LoRA-delta padding on packed rows (P115–P118)

**Why.** Amendment 47's census put 6.10 GB of e4b's packed-row excess over Unsloth in grouped-nf4-gemm's padded LoRA delta. The delta pads
every expert's rows to the hottest expert's count: about 380,000 padded rows against 32,768 routed rows at the down projection. The compact
delta left the same-width block in place. grouped-nf4-gemm#490 adds `NF4_QLORA_PAD_BUCKETS=1` (opt-in). It sorts the groups by rows, cuts
buckets in which the widest group has at most twice the narrowest's rows, and pads each bucket only to its own widest, so the padded rows are
at most twice the real rows. Values are equal to rounding (the `bmm` shapes differ). On an RTX A2000, on the delta alone at the down
projection's shape (fp32 adapters, 32,768 Zipf-skewed rows), it took the delta's forward-and-backward peak from 8.77 to 1.06 GiB. That is
an engineering check on #490, not a TC1 reading.

**The box** (token `qwen3padbk`). One RTX 5090, amendment 39's packed rows (`TC1_PACK=1`, seq 4,096, micro-batch 1 × accum 4,
`TC1_FREE_OUTPUTS=1`), 40 load-gated steps (`TC1_LOAD_GATE=6.0`, `TC1_LOAD_RETRIES=2`), every arm in venv-unsloth at e4b's defaults (the
chunked LM loss as `auto` chunks these rows), grouped-nf4-gemm at a main that has #490:

- the shipped and the matched arm, each `_pk0` (`NF4_QLORA_PAD_BUCKETS=0`, one padded block) against `_pk1` (`=1`, buckets), two draws a side
  in ABBA order.

Engagement: grouped-nf4-gemm's per-path counters on each receipt (`lean_ab.lora_path_calls`). `_pk1` arms make bucketed calls and no
single-block padded call; `_pk0` arms the reverse. The chunked loss serves the packed rows on every arm, and `env.torch` is 2.12.*. The
per-expert loop is a recorded route up to 5 % of a step's delta calls (amendment 43). #490 leaves `auto`'s route rule sizing the single
block, so the same calls take the loop on both sides.

**Predictions** (registered before the box), one-sided:

- **P115** (matched peak): `_pk0` − `_pk1` ≥ **3.0 GB**. Buckets take at least 3 GB off the fp32 arm's peak.
- **P116** (matched): `_pk1` / `_pk0` ≤ **1.02**.
- **P117** (shipped): `_pk1` / `_pk0` ≤ **1.02**.
- **P118:** on each arm, |mean held-out at N, `_pk1` − `_pk0`| ≤ **0.005**.

Each needs two stable VALID draws a side. It is FALSIFIED on the wrong side of its bound and UNTESTED where a side is unstable, not VALID or
not engaged.

**Decision rules.**

- **P115–P118 HELD:** buckets buy the packed regime without a speed or quality cost there. Before they can be a default, the field recipe's
  short rows must be shown not to pay for the extra launches (a few more `bmm`s per projection on a host-bound step). A size-gated `auto`
  (bucket only where the single block would be large) and its field-recipe A/B are the next registration, as amendment 44 did for the
  chunked loss.
- **P115 FALSIFIED:** buckets do not buy the packed regime's memory on a full step. They stay opt-in, and the read says where the peak went.
- **P116 or P117 FALSIFIED:** they cost speed on packed rows. They stay opt-in, and the read names the arm.
- **Any UNTESTED, none FALSIFIED:** a re-ask is allowed.
- No position against another framework is read here.

**Budget.** One RTX 5090 at the policy rate ($0.85/h), 4 h guard, TC1's 98 GB host floor, venv-unsloth built. About $3 with the download;
this is in the standing no-ask tier.

**The re-ask** (2026-10-06T05:14Z, after the first box's read, before it runs). The first box, `tc1-5090-101`, read every `_pk1` arm VOID. The
arm's `lora_loop_share` divided the loop's calls by the sum of loop, padded and grouped_mm calls, and grouped-nf4-gemm#490's `padded_bucketed`
calls were not in that sum, so the loop read 1.000 where it served 1.5 % of calls. `tc1_arm.py` now sums every `lora_path_*` counter. The
re-ask is the same box (token, arms, order, steps, gate, predictions and decision rules unchanged) on the fixed arm, on a host other than
A host.

### Amendment 49 (2026-10-06T07:21Z, after amendment 48's re-ask read, before any box): grouped-nf4-gemm's bucketed padding at the field recipe (P119–P122)

**Why.** Amendment 48's re-ask (#1249) read `NF4_QLORA_PAD_BUCKETS=1` on packed 4,096-token rows with all four predictions HELD. The matched
arm stepped 0.893 of the single padded block's time with its peak 4.29 GB lower, and the shipped arm stepped 0.933. Its decision rule left
one question before a default: whether TC1's field recipe pays for the extra `bmm` launches buckets add (a few per projection), on a step
that is host-bound at about 1,000–1,400 real tokens. That rule anticipated a size-gated `auto` and its field-recipe A/B. This registration
asks the simpler question first: whether buckets cost the field recipe anything at all, applied everywhere. If they do not, a gate buys
nothing, and the default needs none. If they do, the gate is registered next as amendment 48 anticipated.

**The box** (token `qwen3fieldbk`). Amendment 41's box design with buckets in place of the chunked loss. One RTX 5090, TC1's qwen3 tokens and
field recipe (seq 2,048, micro-batch 2 × accum 4), 60 load-gated steps (`TC1_LOAD_GATE=6.0`, `TC1_LOAD_RETRIES=2`), every arm in
venv-unsloth at e4b's defaults, grouped-nf4-gemm at a main that has #490, avoiding a host:

- the shipped and the matched arm, each `_fb0` (`NF4_QLORA_PAD_BUCKETS=0`) against `_fb1` (`=1`), two draws a side in ABBA order.

Engagement: grouped-nf4-gemm's per-path counters on each receipt. `_fb1` arms make bucketed calls and no single-block padded call; `_fb0`
arms the reverse. `env.torch` is 2.12.*. TC1's no-loop rule applies as written: the field recipe never takes the loop.

**Predictions** (registered before the box), one-sided:

- **P119** (matched): `_fb1` / `_fb0` ≤ **1.01**.
- **P120** (shipped): `_fb1` / `_fb0` ≤ **1.01**.
- **P121** (matched peak): `_fb1` − `_fb0` ≤ **+0.05 GB**.
- **P122:** on each arm, |mean held-out at N, `_fb1` − `_fb0`| ≤ **0.005**.

Each needs two stable VALID draws a side, is FALSIFIED on the wrong side of its bound, and is UNTESTED where a side is unstable, not VALID
or not engaged.

**Decision rules.**

- **P119–P122 HELD, with amendment 48's re-ask HELD:** bucketed padding becomes grouped-nf4-gemm's default (`NF4_QLORA_PAD_BUCKETS` unset
  means buckets; `0` keeps the single block), in one grouped-nf4-gemm PR citing amendments 47, 48 and 49. e4b picks it up through its
  grouped-nf4-gemm floor.
- **P119 or P120 FALSIFIED:** buckets cost the field recipe. They stay opt-in, and a size-gated `auto` (buckets only where the single
  block would be large) and its field-recipe A/B are registered next, as amendment 48 anticipated.
- **P121 or P122 FALSIFIED:** they stay opt-in, and the read names the arm.
- **Any UNTESTED, none FALSIFIED:** they stay opt-in pending a re-ask.
- No position against another framework is read here.

**Budget.** One RTX 5090 at the policy rate ($0.85/h), 4 h guard, TC1's 98 GB host floor, venv-unsloth built. About $2.5 with the download;
this is in the standing no-ask tier.

**The re-ask** (2026-10-06T08:48Z, after the first box's read, before it runs). The first box, `tc1-5090-103`, read P119-P122 UNTESTED: the single
block's draws were 12-21 % apart. The re-ask is the same box (token, arms, order, steps, gate, predictions and decision rules unchanged) on
another host, with one instrument added on every arm, both sides alike: `TC1_PAD_CENSUS=1`. It records each grouped-LoRA delta call's single
padded block (rows and bytes, per projection) from host facts, at a few microseconds of host arithmetic per call. Those sizes are what a
size-gated `auto` would be placed between, if P119 or P120 falls on the slow side.

### Amendment 50 (2026-10-06T10:45Z, after amendment 49's re-ask read, before any box): bucketed padding as `auto` — its default decision (P123–P125)

**Why.** Amendment 48's re-ask read grouped-nf4-gemm's bucketed padding on packed 4,096-token rows: 0.893 of the single block's step on
the matched arm, 4.29 GB off its peak, 0.933 on the shipped arm, all HELD. Amendment 49 and its re-ask could not settle its speed at TC1's
field recipe: the single block's own draws came 8–21 % apart on two hosts. The re-ask's census (49,152 delta calls per arm) measured every
field call at 9,040 routed rows at most (median 3,968). Routed rows are a call's tokens × top-k, a property of the batch's shape, not of the
router: TC1's largest field micro-batch is 1,130 positions (× 8 = 9,040). Every packed call carries 4,096 × 8 = 32,768.
grouped-nf4-gemm#491 adds `NF4_QLORA_PAD_BUCKETS=auto`, which buckets a call only when it carries at least 16,384 routed rows. Under it the
field recipe runs the single block op for op (#491's tests pin a call under the gate as the single block bit for bit), and packed rows run
the buckets amendment 48 measured. This box reads the field side's structure.

**The box** (token `qwen3fieldauto`). Amendment 49's box with `auto` in place of `1`. One RTX 5090, TC1's qwen3 tokens and field recipe, 60
load-gated steps, every arm in venv-unsloth at e4b's defaults, grouped-nf4-gemm at a main that has #491, avoiding two hosts and
A host:

- the shipped and the matched arm, each `_fa0` (`NF4_QLORA_PAD_BUCKETS=0`) against `_fa1` (`=auto`), two draws a side in ABBA order.

Engagement: each receipt records the bucket mode grouped-nf4-gemm resolved (`gnf4_pad_buckets_mode`, `auto` on `_fa1` with its row gate,
`0` on `_fa0`; the arm adds this record) and the per-path counters. The single-block path serves the delta on every arm; `env.torch` 2.12.*.

**Predictions** (registered before the box). They read structure and values from the VALID receipts, with no draw-stability requirement:

- **P123** (the gate): every `_fa1` arm makes 0 bucketed calls and as many single-block calls as its arm's `_fa0` receipt. FALSIFIED iff a
  VALID `_fa1` arm bucketed a call; HELD iff all four are VALID and do neither.
- **P124:** on each arm, |mean held-out at N, `_fa1` − `_fa0`| ≤ **0.005**.
- **P125** (matched peak): the median of `_fa1`'s two peaks − the median of `_fa0`'s ≤ **+0.05 GB**.

**Speed is reported, not scored.** Under P123 both sides run the same delta ops; `_fa1` adds one integer comparison per call. Amendment 49's
two boxes showed this baseline's own draws 8–21 % apart at the field recipe, so a speed band here would read the baseline's noise, not the
gate. The read reports both sides' medians.

**Decision rules.**

- **P123–P125 HELD, with amendment 48's re-ask HELD:** `auto` becomes grouped-nf4-gemm's default (`NF4_QLORA_PAD_BUCKETS` unset means
  `auto`; `0` keeps the single block everywhere; `1` buckets every call), in one grouped-nf4-gemm PR citing amendments 47, 48, 49 and 50.
- **P123 FALSIFIED:** the gate fired at the field recipe, which the shapes say it cannot. `auto` stays opt-in, and the read finds the call.
- **P124 or P125 FALSIFIED:** `auto` stays opt-in, and the read names the arm.
- **Any UNTESTED, none FALSIFIED:** `auto` stays opt-in pending a re-ask.

**What this box can and cannot show** (maintainer, 2026-10-06T10:48Z, before the box).
- The shapes and #491's tests make P123–P125 close to certain, so these are an **integration check**, not a test of an
  uncertain hypothesis. What it can catch: `auto` not reaching grouped-nf4-gemm in the real training loop (hence the
  resolved-mode record), a field call larger than the census saw, or a peak or held-out change the shapes don't predict.
- The default flip changes behaviour only on calls of **≥ 16,384 routed rows**. The evidence for those calls is
  amendment 48's: one model (Qwen3-30B-A3B, top-8), packed 4,096-token rows, one RTX 5090. A recipe of another model
  that crosses the gate flips on grouped-nf4-gemm's correctness tests alone. For example, gpt-oss at 4,096 tokens ×
  top-4 is exactly 16,384, and the gate's `>=` fires there.
- So the default-flip PR carries #1250's conditions: the changelog states that evidence scope; the bucketed path's
  correctness tests cover every expert geometry grouped-nf4-gemm ships for; and the flip lands in a release, with
  `NF4_QLORA_PAD_BUCKETS=0` documented as the way back.
- **Order.** This registration merges after the amendment 49 re-ask read (#1258) and grouped-nf4-gemm#491 are on main;
  it rests on both.

**Budget.** One RTX 5090 at the policy rate ($0.85/h), 4 h guard, TC1's 98 GB host floor, venv-unsloth built. About $1.5 with the download;
this is in the standing no-ask tier.

### Amendment 51 (2026-10-06T12:29Z, after amendment 50's read, before any box): the packed 4,096-token position on one stack at e4b's defaults (P126–P129)

**Why.** On packed 4,096-token rows the register holds two Qwen3-30B-A3B readings. Amendment 39's: e4b at its then-defaults ran out of
memory at step 1, an e4b loss. Amendment 43's: a labelled 1.278 with `E4B_CHUNKED_LM_LOSS=1` set by hand. Since then two defaults changed by
registered rule. The chunked LM loss runs as `auto` (amendment 44, #1203), and on these rows every forward chunks. grouped-nf4-gemm's
bucketed padding runs as `auto` (amendment 50, grouped-nf4-gemm#492), and on these rows every delta call buckets. Amendment 48 read buckets
at 0.893 of the single block's step and 4.29 GB lighter. Nothing now needs to be set for e4b to train these rows. This box reads the
position at e4b's defaults.

**The box** (token `qwen3samestack4kd`). Amendment 43's box with nothing set (no `TC1_E4B_ENV`). One RTX 5090, amendment 39's packed rows
(`TC1_PACK=1`, seq 4,096, micro-batch 1 × accum 4, `TC1_FREE_OUTPUTS=1`), 40 load-gated steps, TC1 amendment 25's same-stack arms: e4b's
matched arm in venv-unsloth and in venv-e4b (`_t28`), Unsloth's matched arm, two draws each, e4b's reference skipped, e4b and
grouped-nf4-gemm at mains that have #1203 and #492, avoiding three hosts.

Engagement on every e4b arm: both defaults served the rows by themselves. The chunked loss ran with `E4B_CHUNKED_LM_LOSS` unset (chunked
forwards, no fallback). Bucketed padding ran with `NF4_QLORA_PAD_BUCKETS` unset, grouped-nf4-gemm resolved `auto`, and every padded call
was bucketed. The per-expert loop is a recorded route up to 5 % of a step's calls (amendment 43).

**Predictions** (registered before the box). The bands were set with amendment 43's 1.278 and 0.915 and amendment 48's 0.893 and 28.23 GB
in view; the registration says so.

- **P126:** Unsloth/e4b on one stack in **[1.25, 1.80]**.
- **P127:** e4b's environment ratio (venv-unsloth / venv-e4b) in **[0.84, 0.98]**.
- **P128:** every e4b arm that ran completed resident (no OOM).
- **P129:** e4b's matched arm (venv-unsloth) peaks at most **29.5 GB** (the median of its two draws).

P126 and P127 need two stable VALID draws a side, as amendment 25 reads them.

**Decision rules.**

- **P126 read with both pairs stable and P128 HELD, whichever side it favours:** the ratio is recorded as Qwen3-30B-A3B's packed
  4,096-token position at e4b's defaults (`e4b.train.h2h.unsloth.qwen3.5090.<date>.packed-4k-defaults`). It supersedes amendment 39's
  out-of-memory row as the default-settings reading. That row stays as the record of the code before #1203 and #492. Amendment 43's labelled
  row stays as the reading with the chunked loss set by hand and no buckets.
- **P128 FALSIFIED:** e4b at its defaults does not fit these rows on this host. The read says where, and amendment 39's row stays the
  default-settings reading.
- **P129** is a memory reading beside the position; it moves no default.

**Which defaults, exactly** (maintainer, 2026-10-06T12:31Z, before the box).
- The box measures e4b at its defaults with grouped-nf4-gemm at a **main** carrying #492. Until grouped-nf4-gemm releases #492 and
  experts4bit-qlora's floor moves to that release, a user installing e4b does not get bucketed padding by default.
- So the row names the grouped-nf4-gemm commit (or release) the box ran, and its claim says "with grouped-nf4-gemm <version>".
- STATUS presents it as the default-settings position only once e4b's floor carries the release with #492. Until then it reads "at
  e4b's defaults with grouped-nf4-gemm main <sha>, unreleased".
- The box launches after grouped-nf4-gemm#492 merges. Your waiter checks that.

**Budget.** One RTX 5090 at the policy rate ($0.85/h), 4 h guard, TC1's 98 GB host floor, venv-unsloth built. About $2 with the download;
this is in the standing no-ask tier.

### Amendment 52 (2026-10-06T14:27Z, after amendment 51's read, before any box): bucketed padding on packed rows in the field image's torch 2.8 (P130–P133)

**Why.** Amendment 51 read e4b at its defaults on packed rows at 10.06 s/step in venv-unsloth (torch 2.12.1, triton 3.7.1), and at 13.62
in the field image's venv-e4b (torch 2.8.0, triton 3.4). That is an environment ratio of 0.739; P127 was FALSIFIED against [0.84, 0.98].
Amendment 43 read the same ratio at 0.915 with the chunked loss and no buckets. Between the two boxes e4b in torch 2.12 got faster and e4b
in torch 2.8 slower. They ran on different hosts, so that comparison is a lead, not a reading. Bucketed padding (grouped-nf4-gemm#490,
`auto` by default since #492) is what changed. Amendments 48 and 50 read it in torch 2.12 only, and the default applies to every torch.

**The box** (token `qwen3padbk28`). Amendment 48's box in venv-e4b. One RTX 5090, packed 4,096-token rows, 40 load-gated steps, e4b's
defaults otherwise (the chunked loss `auto`), grouped-nf4-gemm at the box's pin, avoiding three hosts:

- the shipped and the matched arm, each `_k0` (`NF4_QLORA_PAD_BUCKETS=0`) against `_k1` (`=1`), two draws a side in ABBA order, every arm in
  venv-e4b.

Engagement: as amendment 48, with `env.torch` 2.8.*.

**Predictions** (registered before the box), one-sided, as amendment 48 registered them:

- **P130** (matched): `_k1` / `_k0` ≤ **1.02**.
- **P131** (shipped): `_k1` / `_k0` ≤ **1.02**.
- **P132** (matched peak): `_k0` − `_k1` ≥ **3.0 GB**.
- **P133:** on each arm, |mean held-out at N, `_k1` − `_k0`| ≤ **0.005**.

**Decision rules.**

- **P130–P133 HELD:** buckets cost torch 2.8 nothing on packed rows. P127's gap lies elsewhere, and the read says where to look next.
- **P130 or P131 FALSIFIED:** buckets cost torch 2.8 on packed rows. grouped-nf4-gemm's `auto` default then needs a gate on that
  environment or a fix. The read names the arm, and the next registration is the gate or the fix. Until that registration reads, the
  read itself adds one line to e4b's `docs/STATUS.md` and grouped-nf4-gemm's `docs/STATUS.md`: packed-row training under torch 2.8
  should set `NF4_QLORA_PAD_BUCKETS=0`, with the measured ratio. That line is docs only, and the default does not change on it.
- **P132 or P133 FALSIFIED:** the read names it; the torch-2.12 default is not touched by a torch-2.8 reading alone. A P133 miss is
  a numerics question, not a speed one, so the next step is a $0 correctness check of the bucketed delta under torch 2.8 / triton 3.4
  on the A2000, before any rented box.
- **Any UNTESTED, none FALSIFIED:** a re-ask is allowed.

**Budget.** One RTX 5090 at the policy rate ($0.85/h), 4 h guard, TC1's 98 GB host floor. About $1.5 with the download; this is in the
standing no-ask tier.

### Amendment 53 (2026-10-06T17:47Z, after amendment 52's read, before any box): where torch 2.8's extra time goes at e4b's defaults on packed rows (P134–P136)

**Why.** Amendment 51 read e4b at its defaults on packed rows at 0.739 of its torch-2.12 step in the field image's torch 2.8 (P127
FALSIFIED). Amendment 52 then showed that bucketed padding is not that cost. In torch 2.8 the buckets step 0.983 (matched) and 0.939
(shipped) of the single block's step. Its GPU traces, reported and not scored, point elsewhere. Over each arm's training window the
median nvidia-smi utilisation was:

- matched arm: 97 % on the single block, 87 % with buckets;
- shipped arm: 97 % and 96 %;
- amendment 48's torch-2.12 arms: 96–98 % with buckets, on both arms and both hosts;
- amendment 51's host, e4b at its defaults: 97–98 % in torch 2.12, 75–76 % in torch 2.8.

A diagnostic count on an RTX A2000 (sm_86; it counts, it does not time) found:

- the bucketed delta issuing the same kernels under torch 2.8 and torch 2.11: 115 per forward and backward of both projections, against
  the single block's 66;
- no added synchronisation and no cudaMalloc / cudaFree;
- the same counts with fp32 and bf16 adapters.

So the idle time is not an extra launch, sync or allocation that sm_86 shows. This box asks the 5090 where torch 2.8's added time goes.

**The box** (token `qwen3prof28`). One RTX 5090, packed 4,096-token rows, 40 load-gated steps. The matched arm (fp32 adapters, matched
init) with e4b's defaults otherwise, avoiding three hosts. Three sides, two draws each, in A B C C B A order:

- `q212`: venv-unsloth (torch 2.12), buckets `auto`;
- `q28`: venv-e4b (torch 2.8), buckets `auto`;
- `q28k0`: venv-e4b, `NF4_QLORA_PAD_BUCKETS=0` (the single block).

Every arm carries amendment 12's profile instrument: three warm steps, then steps 3–5 under torch.profiler with CPU and CUDA activity.
The timed s/step stays the median of steps 11..40, so the profiled steps sit outside it. There is no per-micro-batch timing, since its
syncs would drain the queue the profile reads.

Engagement (`prof28_why`): the torch the side names. `q212` / `q28` must have `NF4_QLORA_PAD_BUCKETS` unset, resolved `auto`, and every
padded call bucketed. `q28k0` must have it set to 0, resolved 0, with single-block calls and none bucketed. The chunked LM loss must serve
the packed rows with its variable unset. The per-expert loop is a recorded route (≤ 5 %). The profile summary is not part of validity: an
arm without one is VALID, and its P135 / P136 reading is UNTESTED.

**Predictions** (registered before the box):

- **P134:** s/step `q212` / `q28` ≤ **0.92**. The environment ratio at the defaults; amendment 43 read 0.915 without buckets, amendment
  51 0.739 with them.
- **P135:** D = timed `q28` − timed `q212`, the per-step time torch 2.8 adds: the median s/step of steps 11..40 in ms, as medians of two
  draws. The share of D that is not device time, 1 − (device `q28` − device `q212`) / D, is ≥ **0.5**. D ≤ 0 leaves nothing to attribute
  (UNTESTED). Device time is the profiler's device self time per profiled step, summed over streams.
- **P136:** the device busy fraction of `q28` ≤ `q28k0`'s − **0.03**. The fraction is device ms per profiled step over the TIMED ms per
  step.
- **Why the timed step, not the profiled wall** (maintainer review, before any box). torch.profiler adds host overhead to every op it
  records, and that overhead differs between torch versions and grows with the launch count. The bucketed delta issues 115 kernels to
  the single block's 66 on the A2000 count. A profiled wall would therefore push P135 and P136 toward HELD from the instrument alone.
  The profile's device time comes from CUPTI kernel durations, which the profiler does not stretch. The profiled wall and the busy
  fraction against it are reported beside each reading, never scored.

Reported, not scored:

- per arm, the CPU self ms per profiled step by op family, and the device ms by family;
- the family deltas `q28` − `q212` and `q28` − `q28k0`, largest increase first (`prof28_family_deltas`);
- the nvidia-smi utilisation medians.

**Decision rules.**

- **P135 HELD:** the added time is host-side. The read names the CPU op family whose self time grows most from `q212` to `q28`, and the
  next registration targets it. If that is the batched matmul's host path (`aten::bmm` and its launches), the candidate is a
  shape-stable bucket ladder in grouped-nf4-gemm, read on packed rows in both torches. The ladder rounds bucket widths up to a fixed set,
  so repeated calls see repeated shapes.
- **P135 FALSIFIED:** the added time is device time. The read names the device family that grows most, and the next registration targets
  it. Candidates are triton 3.4's code for grouped-nf4-gemm's kernels against triton 3.7's, and the fp32 batched GEMMs of cuBLAS in cu128
  against cu130.
- **P134 FALSIFIED:** on this host, torch 2.8 at the defaults is no further behind than amendment 43's ratio without buckets. Amendment
  51's 0.739 is then host-dependent, and STATUS says so beside it. P135 and P136 are still read.
- **P136 FALSIFIED:** under the profiler the buckets do not lower torch 2.8's device busy share. Amendment 52's nvidia-smi reading stays
  an observation, and the read says which instrument disagrees.
- No default changes on this box; it is a diagnostic. **Any UNTESTED, none FALSIFIED:** a re-ask is allowed.

**Budget.** One RTX 5090 at the policy rate ($0.85/h), 4 h guard, TC1's 98 GB host floor. Six arms: about $2 with the download.

*Note (2026-10-06, before amendment 53's box reads):* the RTX A2000 count in amendment 53's *Why* is committed with its script, as a
diagnostic that licenses nothing: [`../h2h-2026-10-02/tc1/a2000-bucket-counts/`](../h2h-2026-10-02/tc1/a2000-bucket-counts/README.md)
(`bench/tc1/bucket_count.py`). Its millisecond fields are not readings. One correction to the *Why*: fp32 and bf16 adapters give close
counts, not the same ones. With buckets, fp32 runs 115.3 kernels / 113.3 launch calls per iteration and bf16 112.5–113.7 / 111.7. The
torch-version comparison stands: identical with fp32 adapters, and equal launch calls with bf16. Nothing registered changes.

### Amendment 54 (2026-10-06T20:04Z, after amendment 53's read, before any box): two remedies for torch 2.8's host time at e4b's defaults (P137–P140)

**Why.** Amendment 53 read e4b's matched arm at its defaults on packed rows at 0.790 of its torch-2.12 speed in torch 2.8. 59.7 % of the
added 2.63 s per step is not device time, and the CPU family that grew most is the batched matmul. `aten::bmm` makes the same ~26,750
calls a step in both torches, about 23,750 of them added by the buckets. Profiled, it takes about 268 µs of self time per call
in torch 2.8 against 86 µs in torch 2.12. Two earlier readings bear on why:

- **Amendment 24** (RTX 5090, a replay with no model): an fp32 `bmm` costs 119 µs of host time on a shape the process has not used,
  against 38 µs on a repeated one, under torch 2.8 and 2.12 alike. The router gives nearly every bucket a new shape: the bucket's group
  count and width both move from call to call.
- **A diagnostic count on an RTX A2000** (cuBLAS 12.8, sm_86, counts only;
  [`../h2h-2026-10-02/tc1/a2000-cublas-api/`](../h2h-2026-10-02/tc1/a2000-cublas-api/README.md)): every fp32 `bmm` asks cuBLASLt's
  heuristic for an algorithm, gets 0 back, and falls back. A bf16 call gets 21. That is the same for repeated and new shapes.

Torch 2.12 ships cuBLAS 13 (cu130), torch 2.8 cuBLAS 12.8 (cu128). In training, torch 2.12's 86 µs is below the replay's 119 µs for a new
shape, so torch 2.12 is not paying the new-shape cost on every call, and torch 2.8 pays more than it. (268 µs is profiled CPU self time,
which also counts waits on a full launch queue, so it is an upper bound on host work and this comparison is a lead.) One reading of that: cuBLASLt's
heuristics cache (8,192 entries by default) holds the step's shapes under cuBLAS 13 and thrashes under 12.8. This box puts two remedies
against the defaults, one per reading, without settling the mechanism first:

- `c1`: `CUBLASLT_HEURISTICS_CACHE_CAPACITY=262144`, a bigger cache, no code change;
- `c2`: grouped-nf4-gemm's bucket ladder (`NF4_QLORA_PAD_BUCKETS_LADDER=1`, grouped-nf4-gemm#498). It rounds each bucket's width and
  group count up to quarter-octave rungs, so shapes repeat: over 40 Zipf(1) routings of 4,096 tokens, 227 distinct bucket shapes
  become 41.

**The box** (token `qwen3ladder28`). One RTX 5090, packed 4,096-token rows, 40 load-gated steps. The matched arm (fp32 adapters, matched
init) in venv-e4b (torch 2.8), e4b's defaults otherwise, avoiding three hosts. Three sides, two draws each, in
A B C C B A order:

- `c0`: the defaults;
- `c1`: the cuBLASLt cache raised to 262,144 entries;
- `c2`: the ladder.

Every arm carries amendment 12's profile instrument (steps 3–5, outside the timed steps 11..40), so the read can report `aten::bmm`'s
host time per call on each side.

Engagement (`ladder28_why`): torch 2.8; buckets `auto` with every padded call bucketed; the chunked loss serving the rows unset; and the
one change the side names, and no other. `c0` sets neither, `c1` only the cache, `c2` only the ladder, resolved on, by a
grouped-nf4-gemm that has it. The receipt records both settings (`lean_ab`).

**Predictions** (registered before the box), one-sided:

- **P137:** s/step `c2` / `c0` ≤ **0.95**.
- **P138:** s/step `c1` / `c0` ≤ **0.97**.
- **P139:** on `c1` and `c2`, |mean held-out at N − `c0`'s| ≤ **0.005**.
- **P140:** `c2`'s matched peak ≤ `c0`'s + **1.5 GB** (medians of two draws). The ladder pads at most 1.56× the buckets' rows.

Reported, not scored: each side's `aten::bmm` self time per profiled call and the CPU family deltas against `c0`, and the nvidia-smi
utilisation medians.

**Decision rules.**

- **P137, P139 and P140 HELD:** the ladder recovers torch 2.8's host time. The next registration is its default decision, read in torch
  2.12 and on the shipped arm, on packed rows and at the field recipe.
- **P138 HELD with P139:** the bigger cache recovers it with no code change. e4b's STATUS and grouped-nf4-gemm's STATUS each gain one line
  for torch 2.8 users, with the measured ratio, and the next registration asks whether e4b should set it for them.
- **P137 and P138 both FALSIFIED:** shape novelty is not the in-training cost. The read reports both sides' `aten::bmm` time per call,
  and the next candidate is fewer, wider buckets: fewer calls rather than repeated shapes.
- **P140 FALSIFIED with P137 HELD:** the ladder's speed costs memory. The read reports both, and its default question waits for the
  memory to be read on the shipped arm.
- **P139 FALSIFIED on `c2`** (maintainer review, before any box): the ladder pads with zero groups and should not move training at all, so
  a held-out shift is a defect signal, not a trade-off. Before any default question, a $0 correctness check of the laddered delta against
  the unladdered one comes first: values and gradients, under torch 2.8 / triton 3.4 on the RTX A2000.
- No default changes on this box. **Any UNTESTED, none FALSIFIED:** a re-ask is allowed.

**Budget.** One RTX 5090 at the policy rate ($0.85/h), 4 h guard, TC1's 98 GB host floor. Six arms: about $2 with the download.

### Amendment 55 (2026-10-06T22:11Z, after amendment 54's read, before any box): amendment 47's packed-row memory census at the current defaults (P141–P143)

**Why.** At e4b's defaults on packed 4,096-token rows the matched arm peaks at 28.23 GB against Unsloth's 24.86 (amendment 51, a
`peak_vram_gb` reading): 3.37 GB more. Amendment 47's census read the gap before bucketed padding, at +7.47 GB of peak allocated. It
found 1.35 GB in the fp32 expert absmax and 6.10 GB in transients, almost all grouped-nf4-gemm's padded LoRA delta (the input block and
its products). Buckets took 4.29 GB off the matched peak (amendment 48), and became grouped-nf4-gemm's default (#492). What is left of
the gap has not been attributed. Neither lever amendment 47 read can be reused as it stood:

- the compact delta is a single-block body, and with buckets on, the buckets win, so it no longer applies;
- the double-quantized expert absmax (`E4B_ABSMAX_DQ=1`) is the trainer's default (`python -m experts4bit_qlora.train`) but not the
  library's, which TC1's arms run.

This box names the remaining excess before any lever is built for it.

**The box** (token `qwen3memc4kb`). Amendment 47's box at the current code. One RTX 5090, packed rows (`TC1_PACK=1`, seq 4,096,
micro-batch 1 × accum 4, `TC1_FREE_OUTPUTS=1`), the matched set, 20 steps. One draw per arm, in this order, each with the memory census
on (`--mem-census 1`), every arm in venv-unsloth:

- e4b `fused_attn4_m_p4d`: the library's defaults. That is the fp32 absmax, bucketed padding `auto`, and the chunked LM loss `auto`.
- e4b `fused_attn4_m_p4d_dq`: the same with `E4B_ABSMAX_DQ=1`.
- Unsloth `ckpt_unsloth_m_p4d`: TC1's qwen3 Unsloth arm (grouped_mm).

Validity (`memc4kb_why`) applies amendment 39's packed-row predicates and amendment 47's census and torch checks. On e4b it also
requires:

- the absmax the tag names;
- the delta not compact;
- every padded call bucketed under `auto` with its variable unset;
- the chunked loss serving the rows unset.

The per-expert loop is a recorded route (≤ 5 %). No speed is read.

**Predictions** (registered before the box):

- **P141** (the instrument): the census attributes at least 90 % of each arm's peak to named groups.
- **P142:** e4b's defaults peak **2.0 to 5.0 GB** above Unsloth's (peak allocated). The band was set with amendment 51's 3.37 GB, a
  `peak_vram_gb` reading, in view.
- **P143:** with the double-quantized absmax, e4b's peak is at most **2.5 GB** above Unsloth's.

**Decision rules.** This is a measurement, not a position. The read names the excess's largest class at the peak and e4b's largest
live groups.

- **If the bucketed delta's blocks are the largest remaining excess**, the next registration is a compact bucketed delta in
  grouped-nf4-gemm. That delta would save each bucket's input rather than its padded block. It is read on packed rows for peak and
  speed.
- **P143 HELD:** the double-quantized absmax closes most of what is left. The next registration asks whether the library should default
  to it on packed rows, the way amendment 28 read its speed.
- **Otherwise** the read names what is left, and the next registration targets it.
- **P141 FALSIFIED on an arm** (maintainer review, before any box): the census can't account for that arm's peak, so its excess is
  not attributed. The read reports the unattributed share, and no lever registration follows from that arm's groups until the
  instrument is fixed and re-read.
- Positions stay with the boxes that read them.

**Budget.** One RTX 5090 at the policy rate ($0.85/h), 3 h guard, TC1's 98 GB host floor, venv-unsloth built. About $1.5 with the
download.

### Amendment 56 (2026-10-06T23:37Z, after amendment 55's read, before any box): the double-quantized absmax as a library default on packed rows, with each run's peak split by phase (P144–P148)

**Why.** Amendment 55's census held P143. With `E4B_ABSMAX_DQ=1`, e4b's packed-row peak is 2.01 GB above Unsloth's, against 3.36 GB at the
library's defaults. By its rule, the next registration asks whether the library should default to the double-quantized absmax on packed
rows. The trainer (`python -m experts4bit_qlora.train`) already does, for resident training, on amendments 28 and 31's field-recipe
readings: 1.4 % of the step for 1.34 GB on Qwen3-30B-A3B. Its speed on packed rows has not been read.

The census also found something else. e4b's run peak is its held-out evaluation, where the stock LM loss holds the full fp32 logits;
Unsloth's is a training backward. So the packed peak comparison so far set e4b's evaluation against Unsloth's training step. The census
keeps only the snapshot that set the run's peak, so e4b's training-phase peak has never been recorded. This box records it.

**The instrument** (`tc1_arm.py --phase-peaks 1`). The run's peak allocated is split into three phases:

- `setup`: the load, up to the first held-out evaluation;
- `eval`: every held-out evaluation;
- `train`: the training steps between them.

At each boundary the allocator's max is folded into its phase and reset, so each phase is read on its own and `peak_vram_gb` stays the
run's max. The receipt field is `peak_vram_gb_phases`. The flag is refused with `--mem-census 1`, whose snapshots read that max.

**The box** (token `qwen3dqpack`). One RTX 5090, packed 4,096-token rows, 40 load-gated steps, held-out at steps 0 and 40. The matched
arm in venv-unsloth (torch 2.12), with e4b's defaults otherwise, avoiding three hosts. In this order:

- e4b `fused_attn4_m_a0`: the fp32 expert absmax (the library's default);
- e4b `fused_attn4_m_a1`: `E4B_ABSMAX_DQ=1`;
- e4b `fused_attn4_m_a1_d2` and `fused_attn4_m_a0_d2`: their second draws (A B B A);
- Unsloth `ckpt_unsloth_m_pp`: TC1's qwen3 Unsloth arm (grouped_mm), one draw.

Every arm runs with `--phase-peaks 1`. Validity (`dqpack_why`): torch 2.12. On e4b it also requires the absmax the side names, every
padded call bucketed under `auto` with its variable unset, and the chunked loss serving the rows unset. The per-expert loop is a recorded
route (≤ 5 %). The phase record is not part of validity: without it, P147 and P148 read UNTESTED.

**Predictions** (registered before the box):

- **P144:** s/step `a1` / `a0` ≤ **1.02**.
- **P145:** the run's peak (median of each side's draws) falls by at least **1.2 GB** from `a0` to `a1`.
- **P146:** |mean held-out at N, `a1` − `a0`| ≤ **0.005**.
- **P147:** e4b `a1`'s training-phase peak (median of its draws) is at most **1.0 GB** above Unsloth's training-phase peak.
- **P148:** on every e4b draw the evaluation phase's peak exceeds the training phase's.

**Decision rules.**

- **P144, P145 and P146 HELD:** a library PR makes `enable_fast_train` compress the expert absmax by default for resident training,
  with the trainer's guards: off under expert offload and the training arena, a model the compressor refuses keeps its fp32 absmax, and
  `E4B_ABSMAX_DQ=0` turns it off. That PR states the evidence scope in its changelog and STATUS (maintainer review, before any box):
  one model, one RTX 5090, torch 2.12 / triton 3.7 (venv-unsloth). Under the field image's torch 2.8 the packed-row speed of the
  compressed absmax is unread here, just as bucketed padding's was until amendment 52.
- **P144 FALSIFIED:** the library default stays fp32. STATUS gives the packed-row cost beside the trainer's default.
- **P147 HELD:** STATUS says that on packed rows e4b's training-phase memory is within 1 GB of Unsloth's, and that the run-peak gap is
  e4b's evaluation. The next candidate is an opt-in chunked loss for no-grad evaluation. It has to be opt-in, because such a forward
  returns no logits and a caller computing metrics from them would break.
- **P147 FALSIFIED:** the read gives the training-phase gap, and the next registration is a census of the training phase.
- **P148 FALSIFIED:** amendment 55's finding does not hold on every draw, and the read says where the run peak fell instead.
- Positions stay with the boxes that read them. **Any UNTESTED, none FALSIFIED:** a re-ask is allowed.

**Budget.** One RTX 5090 at the policy rate ($0.85/h), 4 h guard, TC1's 98 GB host floor, venv-unsloth built. Five arms: about $2 with
the download.

### Amendment 57 (2026-10-07T01:36Z, after amendment 56's read, before any box): the memory census of the training phase on packed rows (P149–P152)

**Why.** Amendment 56 split each run's peak by phase. On packed 4,096-token rows, with the double-quantized absmax, e4b's training phase
peaks at 26.79 GB against Unsloth's 24.86: +1.92 GB (P147 FALSIFIED). By its rule, the next registration is a census of the training
phase. Amendment 55's census could not attribute it, because its snapshot was taken at the run's peak, which was the held-out evaluation
after step 20, 0.09 GB above training.

**The box** (token `qwen3memc4kt`). Amendment 47's census box (packed rows, `TC1_FREE_OUTPUTS=1`, the matched set, 20 steps, one draw
per arm, `--mem-census 1`, every arm in venv-unsloth), with `TC1_EVAL_EVERY` above `TC1_STEPS`. No evaluation then runs inside the
census window: the step-0 evaluation comes before training, with no optimizer state, and the final one after the census closes. The
family refuses to run otherwise. In this order:

- e4b `fused_attn4_m_p4t`: `E4B_ABSMAX_DQ=0`, the fp32 expert absmax;
- e4b `fused_attn4_m_p4t_dq`: `E4B_ABSMAX_DQ=1`;
- Unsloth `ckpt_unsloth_m_p4t`: TC1's qwen3 Unsloth arm (grouped_mm).

The absmax is set explicitly on both e4b arms, so the box reads the same whatever the library default is when it runs. Validity:
amendment 55's `memc4kb_why` (the absmax the tag names, the bucketed default, the chunked loss unset, the census present). No speed is
read.

**Predictions** (registered before the box):

- **P149:** the census attributes at least 90 % of each arm's peak.
- **P150:** e4b fp32's peak allocated is **2.0 to 4.5 GB** above Unsloth's, set with amendment 56's 3.28 GB (phase peaks) in view.
- **P151:** e4b absmax-dq's peak is at most **2.5 GB** above Unsloth's (amendment 56: +1.92).
- **P152:** every arm's census peak falls in a training step (a phase `s<N>.mb<M>.forward|backward|optimizer`, never an evaluation).

**Decision rules.** This is a measurement, not a position. The read names the excess's largest class and e4b's largest live groups at the
training peak, and the next registration targets the largest e4b-only group, whichever it is.

- **P152 FALSIFIED:** the census did not read the training phase. The read says where the peak fell, and the box is re-asked with that
  phase excluded.
- **P149 FALSIFIED on an arm** (maintainer review, before any box), as amendment 55: that arm's excess is not attributed. The read
  reports the unattributed share, and no lever registration follows from its groups until the instrument is fixed and re-read.
- Positions stay with the boxes that read them. **Any UNTESTED, none FALSIFIED:** a re-ask is allowed.

**Budget.** One RTX 5090 at the policy rate ($0.85/h), 3 h guard, TC1's 98 GB host floor, venv-unsloth built. About $1.5 with the
download.

### Amendment 58 (2026-10-07T04:36Z, after amendment 57's read, before any box): checkpoint inputs in pinned host memory on packed rows (P153–P157)

**Why.** Amendment 57's census put e4b's 1.91 GB training-phase excess over Unsloth (packed rows, double-quantized absmax) in three
places:
- each checkpointed decoder layer's input kept on the GPU, 47 × 16.8 MB = 0.79 GB, the largest single group;
- the routed-expert combine's backward, 1.07 GB;
- grouped-nf4-gemm's bucketed delta block, 0.90 GB.

By its rule, the next registration targets the first. `E4B_CKPT_OFFLOAD=1` (#1298) keeps those inputs in pinned host memory: the reentrant
checkpoint inside `save_on_cpu`. Its gradients equal the default checkpointing's exactly on CPU, and on CUDA through e4b's fused experts.
Separately, #1296 cut the combine backward's temporaries by 0.40 GB with the same bytes, measured on its own on an RTX A2000. Both are on
main for this box, so the read also says what the combine change did to the training peak.

**The box** (token `qwen3ckptoff`). One RTX 5090, packed 4,096-token rows, 40 load-gated steps, held-out at 0 and 40. The matched arm in
venv-unsloth (torch 2.12), at e4b's defaults otherwise: the double-quantized absmax, buckets `auto`, the chunked loss `auto`. Avoiding
Three hosts. In this order:
- e4b `fused_attn4_m_o0`: `E4B_CKPT_OFFLOAD=0`;
- e4b `fused_attn4_m_o1`: `E4B_CKPT_OFFLOAD=1`;
- their second draws, `_o1_d2` then `_o0_d2` (A B B A);
- Unsloth `ckpt_unsloth_m_oo`: one draw.

Every arm runs with `--phase-peaks 1`. Validity (`ckptoff_why`) requires torch 2.12 and e4b's defaults as recorded: the absmax compressed,
every padded call bucketed, the chunked loss serving the rows. It also requires the checkpoint the side names: `o1` routes all 48 layers
(the receipt's `ckpt_offload_layers`), `o0` routes none.

**Predictions** (registered before the box):
- **P153:** e4b's training-phase peak (median of the draws) falls by at least **0.6 GB** from `o0` to `o1`.
- **P154:** s/step `o1` / `o0` ≤ **1.05**. The copies are synchronous, one per layer each way.
- **P155:** |mean held-out at N, `o1` − `o0`| ≤ **0.005**.
- **P156:** `o0`'s training-phase peak is at most **1.7 GB** above Unsloth's. Amendment 57 read +1.92 before #1296.
- **P157:** `o1`'s training-phase peak is at most **1.0 GB** above Unsloth's.

**Decision rules.**
- **P153, P154 and P155 HELD:** the next registration reads it at TC1's field recipe, where each layer's input is smaller and the copies
  cost relatively more, before any default.
- **P154 FALSIFIED with P153 HELD:** the saving costs too much as written. The next step makes the copies asynchronous (a side stream
  and an event), and the box is re-asked.
- **P153 FALSIFIED:** the read says what the training peak held instead.
- **P155 FALSIFIED** (maintainer review, before any box): the offloaded checkpoint's gradients equal the in-GPU checkpoint's exactly
  (#1298's tests), so a held-out shift is a defect signal, not a trade-off. Before any further registration, a $0 correctness check of
  the offloaded path against the plain one comes first, at the packed-row shape on the RTX A2000.
- **P157 HELD:** STATUS says that with it, e4b's packed-row training memory is within 1 GB of Unsloth's.
- No default changes on this box. **Any UNTESTED, none FALSIFIED:** a re-ask is allowed.

**Budget.** One RTX 5090 at the policy rate ($0.85/h), 4 h guard, TC1's 98 GB host floor, venv-unsloth built. Five arms: about $2 with
the download.

### Amendment 59 (2026-10-07T06:07Z, after amendment 58's read, before any box): checkpoint inputs in pinned host memory at the field recipe (P158–P161)

**Why.** Amendment 58's box read `E4B_CKPT_OFFLOAD=1` on packed rows. P153, P154 and P155 HELD: the training-phase peak fell 0.739 GB
at 1.003× the step, and held-out moved +0.0002. By its rule, this registration reads the switch at TC1's field recipe before any default.
There each layer's input is a few hundred tokens, so the copies are small, but there are as many of them a step and the step is shorter.
The field box this reads against (amendment 50's, box 107) padded its micro-batches to 67–565 tokens, median 260. So the 47 inputs kept
across a step at the longest micro-batch are 2 × 565 × 2,048 × 2 bytes = 4.6 MB each, about 0.22 GB, against 16.8 MB on packed rows.

**The box** (token `qwen3ckptofff`). One RTX 5090 at TC1's field recipe: Qwen3-30B-A3B, seq 2048, micro-batch 2 × accum 4, 60
load-gated steps, held-out every 20. Every arm in venv-unsloth (torch 2.12), at e4b's defaults otherwise: the double-quantized absmax,
buckets `auto`, the chunked loss `auto` (both stay stock at this recipe, amendments 44 and 50). Avoiding two hosts and
A host. In this order:
- e4b `fused_attn4_shipped_f0` then `_f1`: the shipped arm, `E4B_CKPT_OFFLOAD=0` then `=1`;
- e4b `fused_attn4_m_f0` then `_f1`: the matched arm, the same pair;
- their second draws, `m_f1_d2`, `m_f0_d2`, `shipped_f1_d2`, `shipped_f0_d2` (A B B A on each arm).

Every arm runs with `--phase-peaks 1`. Validity (`ckptoff_why`, its field-recipe form) requires torch 2.12, the absmax compressed, every
padded call through the single block with none bucketed, no chunked loss call, and the checkpoint the side names: `f1` routes all 48
layers (`ckpt_offload_layers`), `f0` routes none.

**Predictions** (registered before the box):
- **P158:** the matched arm's s/step `f1` / `f0` ≤ **1.01**, amendment 49's bar for a default at this recipe.
- **P159:** the shipped arm's s/step `f1` / `f0` ≤ **1.01**.
- **P160:** on each arm, |mean held-out at N, `f1` − `f0`| ≤ **0.005**.
- **P161:** the matched arm's training-phase peak (median of the draws) falls by at least **0.10 GB** from `f0` to `f1`.

**Decision rules.**
- **All four HELD:** before offloading becomes e4b's default (`E4B_CKPT_OFFLOAD` unset = on, `=0` off), one more read is required
  (maintainer review, before any box). This box and amendment 58 read torch 2.12 only. The default would also apply to the field
  image's torch 2.8, where amendments 53-54 found the step host-bound on some hosts, which is the regime where synchronous host copies
  cost the most. So the next registration reads `f0` against `f1` at the field recipe in venv-e4b (torch 2.8), with a premise gate: the
  `f0` arm's device busy fraction against its timed step must be at most 0.9, or the speed reading is UNTESTED, not HELD. The default
  flip then follows in a library PR that cites all three reads and states their scope: one model, RTX 5090, both torches.
- **P158 or P159 FALSIFIED, with P160 HELD:** the copies cost the short rows too much. The next step is a size gate,
  `E4B_CKPT_OFFLOAD=auto`: offload only a micro-batch above a token threshold, as the chunked loss and the bucketing do. Its own field read
  (auto never engages here) comes before it becomes the default.
- **P161 FALSIFIED, the rest HELD:** the field recipe's training peak is not set while the inputs are alive. The read says what holds it,
  and the size gate above is the next step.
- **P160 FALSIFIED:** as amendment 58: a $0 correctness check of the offloaded path against the plain one on the RTX A2000 comes first.
- No default changes on this box. **Any UNTESTED, none FALSIFIED:** a re-ask is allowed on another host.

**Budget.** One RTX 5090 at the policy rate ($0.85/h), 4 h guard, TC1's 98 GB host floor, venv-unsloth built. Eight field-recipe arms:
about $2 with the download.

### Amendment 60 (2026-10-07T06:29Z, after amendment 58's read, before any box): the held-out loss from the logits in chunks on packed rows (P162–P165)

**Why.** Amendment 58's read left e4b's packed-row run peak in its held-out evaluation: 26.877 GB on every e4b draw, above the training
phase's 26.59 GB (25.85 GB with `E4B_CKPT_OFFLOAD=1`). Unsloth's evaluation phase peaked at 21.85 GB. A `torch.no_grad` forward with labels
runs Hugging Face's loss, which upcasts the whole logits to fp32 and takes the log-softmax of the copy. On an RTX A2000 at Qwen3's
vocabulary and 4,096 tokens that is 4.637 GiB above the bf16 logits. `E4B_CHUNKED_EVAL_LOSS=1` (#1302, opt-in) runs such a forward without
labels, returns the stock logits and takes the loss from them in 512-token fp32 chunks. That is 0.580 GiB above the logits, with the loss
bit-identical at 2,048 and 4,096 tokens there (`bench/chunked-lm-loss/receipts/eval_loss_peak_a2000.json`). This box reads it in the run.

**The box** (token `qwen3evalce`). One RTX 5090, packed 4,096-token rows, 40 load-gated steps, held-out at 0 and 40 (amendment 58's
command). e4b's matched arm in venv-unsloth with `E4B_CKPT_OFFLOAD=1` and its defaults otherwise: the double-quantized absmax, buckets
`auto`, the chunked training loss `auto`. Avoiding three hosts. In this order:
- e4b `fused_attn4_m_e0`: `E4B_CHUNKED_EVAL_LOSS=0`;
- e4b `fused_attn4_m_e1`: `E4B_CHUNKED_EVAL_LOSS=1`;
- their second draws, `_e1_d2` then `_e0_d2` (A B B A);
- Unsloth `ckpt_unsloth_m_ee`: one draw.

Every arm runs with `--phase-peaks 1`. Validity (`evalce_why`) requires amendment 58's predicates for its `o1` side: torch 2.12, the
absmax compressed, every padded call bucketed, the chunked training loss serving the rows, all 48 layers offloaded. It also requires
the eval switch the side names: `e1` records `E4B_CHUNKED_EVAL_LOSS=1` with at least one held-out forward through it, and `e0` records
`0` with none.

**Predictions** (registered before the box):
- **P162:** the evaluation-phase peak (median of each side's draws) falls by at least **3.5 GB** from `e0` to `e1`. The A2000 measured
  4.06 GiB (4.36 GB) of the loss's own transient.
- **P163:** on every `e1` draw the evaluation-phase peak is below the training-phase peak, so the run peak is training's.
- **P164:** |step-0 held-out `e1` − `e0`| ≤ **0.0001** on each draw pair (`e1` / `e0`, `e1_d2` / `e0_d2`). Amendment 58's four e4b
  draws read 1.28851 alike at step 0, so a larger difference is the loss, not the run.
- **P165:** |mean held-out at N, `e1` − `e0`| ≤ **0.005**.

The run peak against Unsloth's is reported, not scored.

**Decision rules.**
- **All four HELD:** `E4B_CHUNKED_EVAL_LOSS` becomes on by default (unset = on above the gate, `0` off), in a library PR that cites this
  read. At TC1's field recipe the evaluation rows stay under the 1 GiB gate, so the field recipe's held-out is unchanged by construction.
  That PR states its scope (maintainer review, before any box): one model, one RTX 5090, torch 2.12. Its changelog also says that,
  above the gate, a user's held-out loss can move at the scale of fp32 summation order, bounded by this box's P164 and P165 readings,
  so evaluations compared across the flip are not byte-identical.
- **P164 or P165 FALSIFIED:** the loss differs by more than rounding, a defect signal. A $0 check of the full evaluation forward against
  stock on the RTX A2000 comes before any further registration.
- **P162 or P163 FALSIFIED:** the read says what holds the evaluation phase instead, and the switch stays opt-in.
- No default changes on this box. **Any UNTESTED, none FALSIFIED:** a re-ask is allowed.

**Budget.** One RTX 5090 at the policy rate ($0.85/h), 4 h guard, TC1's 98 GB host floor, venv-unsloth built. Five packed arms (amendment
58's box cost $0.82): about $1–2 with the download.

### Amendment 61 (2026-10-07T06:48Z, after amendment 58's read, before any box): the routed-expert combine over row chunks on packed rows (P166–P169), and a CUDA host floor

**Why.** Amendment 57's census put the routed-expert combine's backward among the groups above Unsloth's training peak on packed rows.
#1296 trimmed one fp32 copy from it. #1304 runs the combine's row-wise fp32 work (the forward's scatter and weight multiply, the
backward's weight-gradient sum and down-gradient scale) over row chunks of about 32 MiB once the whole `[tokens*k, hidden]` image would
reach 128 MiB, at least 16 rows a chunk. On an RTX A2000 at the packed shape it is byte-identical (forward and both gradients
`torch.equal`, 1,024- to 32,768-row chunks), and the combine backward's peak fell from 0.805 to 0.269 GB, the forward's transient from
768 to 320 MiB. It is on by default above the gate, so this box reads a shipped default: what it does to the training peak and the step.

**The box** (token `qwen3combck`). One RTX 5090, packed 4,096-token rows, 40 load-gated steps, held-out at 0 and 40 (amendment 58's
command). e4b's matched arm in venv-unsloth with `E4B_CKPT_OFFLOAD=1` and its defaults otherwise. Avoiding two hosts and
A host. In this order:
- e4b `fused_attn4_m_c0`: `E4B_COMBINE_CHUNK=0` (the whole-tensor combine);
- e4b `fused_attn4_m_c1`: the default (row chunks);
- their second draws, `_c1_d2` then `_c0_d2` (A B B A);
- Unsloth `ckpt_unsloth_m_cc`: one draw.

Every arm runs with `--phase-peaks 1`. Validity (`combck_why`) requires amendment 58's predicates for its `o1` side, plus the combine
the side names. `c1` records the variable unset with chunked forwards and backwards (the receipt's new `combine_chunk`); `c0` records `0`
with none.

**Predictions** (registered before the box):
- **P166:** the training-phase peak (median of each side's draws) falls by at least **0.3 GB** from `c0` to `c1`.
- **P167:** s/step `c1` / `c0` ≤ **1.02**, amendment 48's packed-row bar. The chunks add launches: 8 a call at this shape.
- **P168:** |step-0 held-out `c1` − `c0`| ≤ **0.0001** on each draw pair, and |mean held-out at N| ≤ **0.005**. The combine is
  byte-identical, so a larger step-0 difference is a defect signal.
- **P169:** `c1`'s training-phase peak is at most **0.7 GB** above Unsloth's. Amendment 58 read +0.983 with the offload alone.

**Decision rules.**
- **P166, P167 and P168 HELD:** the default stands, and STATUS gives the packed-row training gap with it.
- **P167 FALSIFIED:** the chunks cost the step too much. A small library PR turns the chunking OFF by default (`E4B_COMBINE_CHUNK=1`
  opts in) until a re-ask holds (maintainer review, before any box): #1304 ships it on before any step reading, and a measured
  slowdown should not stay on by default. The next step raises the chunk size (fewer launches), and the box is re-asked.
- **P168 FALSIFIED:** a $0 A2000 check of the full combine at this shape comes first.
- **P166 FALSIFIED:** the read says what holds the training peak instead.
- **Any UNTESTED, none FALSIFIED:** a re-ask is allowed.

**A CUDA host floor (harness).** `tc1-5090-119` drew a host (driver 595.58). It passed the driver gate, then the image's torch
raised CUDA error 803 ("system has unsupported display driver / cuda driver combination"). Every venv inherits that torch, so the e4b
tripwire failed with rc 9, a harness code that names no machine, and the next draw could land on it again. `tc1_run.sh` now probes the
image's torch right after the driver gate. When torch imports but cannot use the GPU, the box refuses with code 18 (`BOX_REFUSED
cuda=unusable`), a registered host floor beside amendment 1's driver floor, so the receipt names the machine for exclusion. An image
without an importable torch is not refused there: that is the image, not the host. Nothing in any fixture, arm, predicate or band changes.

**Budget.** One RTX 5090 at the policy rate ($0.85/h), 4 h guard, TC1's 98 GB host floor, venv-unsloth built. Five packed arms: about
$1–2 with the download.

### Amendment 62 (2026-10-07T08:13Z, after amendments 59 and 61 were read, before any box): what made the field recipe's step faster (P170–P173)

**Why.** Amendment 59 registered the risk that keeping checkpoint inputs in host memory would slow TC1's field recipe. It did the opposite:
on `tc1-5090-120` the switch stepped **0.948** (matched) and **0.916** (shipped) of the default. The switch changes two things at once:
- the checkpoint flavour: Hugging Face's non-reentrant checkpoint becomes PyTorch's reentrant one, whose first forward runs without
  building an autograd graph;
- where the inputs live: the GPU, or pinned host memory through synchronous copies.

On packed rows (amendment 58) the step was unchanged (1.003). That fits a host-side saving, which a GPU-bound step hides, but it was not
measured. By the campaign's rule a win is investigated causally before it is explained, so this box separates the two halves.
`E4B_CKPT_OFFLOAD=reentrant` (new, a diagnostic and never a default) routes the same layers through the reentrant checkpoint alone, with
the inputs left on the GPU.

**The box** (token `qwen3ckptre`). One RTX 5090 at TC1's field recipe (seq 2048, micro-batch 2 × accum 4, 60 load-gated steps,
held-out every 20). The shipped arm, the larger effect, in venv-unsloth (torch 2.12) at e4b's defaults otherwise, with `--phase-peaks 1`.
Avoiding three hosts. In this order:
- `fused_attn4_shipped_r0`: `E4B_CKPT_OFFLOAD=0` (Hugging Face's checkpoint);
- `_rr`: `=reentrant` (the reentrant checkpoint, inputs on the GPU);
- `_r1`: `=1` (the reentrant checkpoint, inputs in host memory);
- then `_r1_d2`, `_rr_d2`, `_r0_d2`.

Validity (`ckptre_why`) requires amendment 59's field-recipe form: torch 2.12, the double-quantized absmax, every padded call through the
single block, no chunked loss call. It also requires the checkpoint the side names, from the receipt's new `ckpt_offload_funcs`:
- `r0` routes no layer;
- `rr` puts all 48 on `reentrant_checkpoint`;
- `r1` puts all 48 on `offloaded_checkpoint`.

**Predictions** (two VALID, stable draws a side):
- **P170:** `rr` / `r0` ≤ **0.96**: the reentrant checkpoint alone carries the speed-up.
- **P171:** `r1` / `rr` in **[0.98, 1.02]**: the copies themselves neither help nor hurt the step by more than 2 %.
- **P172:** `r1` / `r0` ≤ **0.96**: amendment 59's shipped-arm 0.916 replicates on another host.
- **P173:** the largest |mean held-out at N| difference between any two sides ≤ **0.005**.

**Decision rules.**
- **P170 and P171 HELD:** the speed-up is the checkpoint flavour. STATUS says so. The next registration asks whether the reentrant
  checkpoint should also be the default where the offload is skipped (a dense-offloaded model) or unavailable (the CLI trainer).
- **P170 FALSIFIED with P172 HELD:** the copies themselves make the step faster. The next box profiles the step (amendment 53's
  instrument) on `r0` against `r1` before anything is explained.
- **P172 FALSIFIED:** the speed-up does not replicate on this host. Amendment 59's default stands on its memory reading. The next step reads
  host dependence (the CPU of both boxes) before any explanation.
- **P173 FALSIFIED:** a $0 A2000 check of the three checkpoints' gradients comes first; the tests already pin them exactly.
- **Any UNTESTED, none FALSIFIED:** a re-ask on another host.

**Budget.** One RTX 5090 at the policy rate ($0.85/h), 4 h guard, TC1's 98 GB host floor, venv-unsloth built. Six field-recipe arms:
about $1.5 with the download.

### Amendment 63 (2026-10-07T10:03Z, after amendment 59's read, before any box): the offload at the field recipe in torch 2.8 (P174–P177)

**Why.** Amendment 59's rule (maintainer review, before its box) asks for one more read before `E4B_CKPT_OFFLOAD` can become e4b's
default. Amendments 58 and 59 read torch 2.12 only. The default would also apply to the field image's torch 2.8, where amendments 53–54
found the step host-bound on some hosts, which is where synchronous host copies would cost the most. This is that read, with the premise
gate the rule names. A flip pushed earlier was withdrawn in review for exactly this reason.

**The box** (token `qwen3ckptoff28`). One RTX 5090 at TC1's field recipe (seq 2048, micro-batch 2 × accum 4, 60 load-gated steps,
held-out every 20). Every arm runs in venv-e4b (torch 2.8) at e4b's defaults otherwise, with `--phase-peaks 1` and amendment 53's profile
instrument (`--profile-steps 3 --profile-warm 3`, outside the timed steps). Avoiding three hosts. In amendment 59's
order:
- the shipped arm `fused_attn4_shipped_g0` (`E4B_CKPT_OFFLOAD=0`) then `_g1` (`=1`);
- the matched arm `fused_attn4_m_g0` then `_g1`;
- the second draws `m_g1_d2`, `m_g0_d2`, `shipped_g1_d2`, `shipped_g0_d2`.

Validity requires amendment 59's field-recipe predicates in torch 2.8 (`ckptoff_why` with `torch_prefix="2.8"`) and a profile on every arm.

**The premise gate** (the rule's words): on each arm, the `g0` side's device busy fraction against its timed step must be at most **0.9**
(the median over its two draws of device ms per profiled step / timed ms per step, amendment 53's busy_t). If it is above that, the host
is not host-bound, and that arm's speed reading is UNTESTED, not HELD.

**Predictions** (two VALID, stable draws a side):
- **P174:** the matched arm's `g1` / `g0` ≤ **1.01**, gated on the matched `g0`.
- **P175:** the shipped arm's `g1` / `g0` ≤ **1.01**, gated on the shipped `g0`.
- **P176:** on each arm, |mean held-out at N, `g1` − `g0`| ≤ **0.005**.
- **P177:** the matched training-phase peak (median of the draws) falls by at least **0.10 GB**.

**Decision rules.**
- **All four HELD:** the offload's default flip follows in a library PR that cites amendments 58, 59 and 63 and states their scope (one
  model, RTX 5090, both torches), after amendment 62 has said which half of the switch carries amendment 59's speed-up. If amendment 62
  puts it on the reentrant checkpoint alone, that PR registers the reentrant default's own read instead.
- **P174 or P175 FALSIFIED, with P176 HELD:** the copies cost a host-bound torch 2.8 step. The next step is the size gate amendment 59
  names (`E4B_CKPT_OFFLOAD=auto`), or asynchronous copies, before any default.
- **P174 or P175 UNTESTED for the premise:** a re-ask, on a host the launcher's records show host-bound in torch 2.8 (amendment 53's).
- **P176 FALSIFIED:** a $0 A2000 gradient check under torch 2.8 comes first.

**Budget.** One RTX 5090 at the policy rate ($0.85/h), 4 h guard, TC1's 98 GB host floor. Eight profiled field-recipe arms in venv-e4b:
about $2 with the download.

### Amendment 64 (2026-10-07T12:06Z, after amendments 62 and 63 were read, before any box): the reentrant checkpoint as e4b's default checkpoint (P178–P183)

**Why.** Amendment 62's read put amendment 59's field-recipe speed-up on the checkpoint flavour. The reentrant checkpoint alone stepped
**0.900** of Hugging Face's, and adding the host-memory inputs cost 1.019 on top (shipped arm, torch 2.12, `tc1-5090-127`). Amendment
63 then read the offload in torch 2.8 at the field recipe on a host-bound box: all four HELD, with a much smaller gain (0.994 matched,
0.985 shipped, `tc1-5090-125`). By amendment 63's rule, because amendment 62 put the speed-up on the reentrant checkpoint alone, this
registration reads the reentrant checkpoint's own default case before any default changes. Neither regime here has been read for it:
- packed rows, where amendment 58 found the offload costing 1.003 and saving 0.74 GB;
- the field recipe in torch 2.8.

**The boxes.** Two RTX 5090 boxes, each running amendment 62's three sides with two draws a side (`r0 rr r1 r1 rr r0`) and
`--phase-peaks 1`, avoiding three hosts. The sides are:
- `r0`: `E4B_CKPT_OFFLOAD=0`, Hugging Face's checkpoint;
- `rr`: `=reentrant`, the reentrant checkpoint alone;
- `r1`: `=1`, the reentrant checkpoint with its inputs in host memory.

The two boxes:
- token `qwen3ckptre4k`: the matched arm on packed 4,096-token rows in venv-unsloth (torch 2.12), amendment 58's command;
- token `qwen3ckptre28`: the shipped arm at the field recipe in venv-e4b (torch 2.8), amendment 63's command, every arm profiled.

**The premise gate on P182** (added in review, before any box, as amendment 63's): amendment 62 did not say whether the reentrant
checkpoint's 0.900 is device time or host time, and on a GPU-bound box a host-time difference reads about 1.00 either way. So P182 is read
only when the `r0` side's device busy fraction against its timed step (the median over its two draws of device ms per profiled step /
timed ms per step, amendment 53's busy_t) is at most **0.9**; above that P182 is UNTESTED, not HELD or FALSIFIED. A `qwen3ckptre28` arm
without a profile is VOID.

Validity is `ckptre_why` in each regime's form (packed: every padded call bucketed, the chunked loss serving; field: neither) plus the
checkpoint function the side names.

**Predictions** (two VALID, stable draws a side). On packed rows:
- **P178:** `rr` / `r0` ≤ **1.01**.
- **P179:** |training-phase peak `rr` − `r0`| ≤ **0.05 GB**: the flavour alone does not move memory (at the field recipe it read
  23.321 GB on both).
- **P180:** `r1` / `rr` ≤ **1.01**: the copies cost at most 1 % on long rows.
- **P181:** the largest |mean held-out at N| difference between two sides ≤ **0.005**.

At the field recipe in torch 2.8:
- **P182:** `rr` / `r0` ≤ **1.00**.
- **P183:** held-out as P181.

**Decision rules.**
- **P178, P179, P181, P182 and P183 HELD:** the reentrant checkpoint becomes e4b's default checkpoint under `enable_fast_train` (unset =
  reentrant, `1` adds the host-memory inputs, `0` Hugging Face's), in a library PR that cites amendments 58, 59 and 62–64 and states
  their scope (one model, RTX 5090, torch 2.12 and 2.8). It keeps the guards built for the offload (a dense-offloaded model is left
  alone; silent without checkpointing). The offload itself stays an opt-in memory lever.
- **P180 also HELD:** STATUS recommends `E4B_CKPT_OFFLOAD=1` for long rows (0.74 GB for at most 1 %).
- **P178 or P182 FALSIFIED:** the reentrant checkpoint is not a universal default. The read names the regime where it costs, and a
  regime-gated default is registered next.
- **P179 FALSIFIED:** the read says what the flavour changed in memory before any default.
- **P182 UNTESTED for the premise:** a re-ask, on a host the launcher's records show host-bound in torch 2.8 (amendments 53 and 63's).
- **P181 or P183 FALSIFIED:** a $0 A2000 gradient check of the three checkpoints comes first.
- **The library PR, whatever the speed reads** (added in review): its changelog says that a reentrant checkpoint does not support
  `torch.autograd.grad` or `backward(inputs=...)`, and that it now calls the model's `enable_input_require_grads()` by default; it names
  `E4B_CKPT_OFFLOAD=0` as the way back.

**Budget.** Two RTX 5090s at the policy rate ($0.85/h), 4 h guards, TC1's 98 GB host floor. Six packed arms and six profiled field-recipe
arms: about $3.5 with the downloads.

### Amendment 65 (2026-10-07T18:44Z, after amendment 64's read, before any box): the training-phase census at the new defaults (P184–P188)

**Why.** Since amendment 57's census, three things moved e4b's packed-row training step:
- the combine runs over row chunks (#1304), 2 % faster, but its peak moved only −0.009 GB (amendment 61);
- the reentrant checkpoint is the default (#1311), 0.980 of the step with an identical peak (amendment 64);
- the offload (`E4B_CKPT_OFFLOAD=1`) takes 0.74 GB off for 1.023 of the reentrant step.

At the defaults e4b's training phase still peaks about 1.72 GB above Unsloth's 24.86 GB, and 0.98 GB above it with the offload.
Amendment 57's census predates all three. In its absmax-dq arm, past the checkpoint inputs (0.79 GB) and the combine's backward
(0.54 GB), the next e4b-only group at the peak was grouped-nf4-gemm's bucketed LoRA delta (`nf4_qlora.py:672 _lora_delta_bucketed`,
0.53 GB). Whether that now holds the gap decides the next lever.

**The box** (token `qwen3memc4kr`). One RTX 5090, packed 4,096-token rows, 20 steps, `TC1_EVAL_EVERY` above `TC1_STEPS` (amendment
57's command: the final held-out evaluation runs after the census closes), every arm in venv-unsloth (torch 2.12) with `--mem-census 1`,
one draw each, no speed read:
- e4b `fused_attn4_m_p4r`: e4b's defaults (the reentrant checkpoint, the double-quantized absmax, buckets `auto`, the chunked loss);
- e4b `fused_attn4_m_p4r_off`: the same with `E4B_CKPT_OFFLOAD=1`;
- Unsloth `ckpt_unsloth_m_p4r`.

Validity (`memc4kr_why`): amendment 55's predicates for the defaults, plus the checkpoint the tag names. `p4r` has all 48 layers on
`reentrant_checkpoint` with the variable unset; `p4r_off` has all 48 on `offloaded_checkpoint` with it set to 1.

**Predictions:**
- **P184:** at least 90 % of each arm's peak attributed (amendment 47's instrument bar).
- **P185:** e4b defaults' training-phase peak − Unsloth's in **[1.3, 2.1] GB**.
- **P186:** with the offload, e4b's peak − Unsloth's ≤ **1.2 GB**.
- **P187:** every census peak falls in a training step.
- **P188:** on the offload arm, the largest non-static group live at the peak is a grouped-nf4-gemm LoRA-delta site (`nf4_qlora.py`).

**Decision rules.**
- **P188 HELD:** the next lever is the bucketed delta's block. Candidates include computing the delta into its output in place, or
  over bucket chunks, in grouped-nf4-gemm. It is registered with its own A/B.
- **P188 FALSIFIED:** the next lever targets the group the census names instead.
- **P184 FALSIFIED:** the census does not explain enough of the peak to aim a lever; the instrument is read before anything else.
- **P185 or P186 out of band:** the read states the gap as measured on this box; nothing is decided on it alone.
- **P188 is read only on an attributed training-step peak** (added in review, before any box): the offload arm's own census must
  hold its peak in a training step (its P187 leg) with at least 90 % of it attributed (its P184 leg); otherwise P188 is UNTESTED and
  no lever is aimed from it.

**Budget.** One RTX 5090 at the policy rate ($0.85/h), 4 h guard, TC1's 98 GB host floor, venv-unsloth built. Three census arms of 20
steps: about $1.2 with the download.

### Amendment 66 (2026-10-07T20:14Z, after amendment 65's read, before any box): grouped-nf4-gemm's compact bucketed delta on packed rows (P189–P194)

**Why.** Amendment 65's census put the rest of e4b's packed-row gap to Unsloth in transient memory, and its largest part in
grouped-nf4-gemm's bucketed LoRA delta. With the offload, sites `nf4_qlora.py` 672, 673 and 679 held about 1.70 GB at the training peak,
against Unsloth's whole transient of 1.73 GB. grouped-nf4-gemm#505 adds `NF4_QLORA_COMPACT_BUCKETS=1`, the bucketed delta as one
autograd node. Its output and every gradient are `torch.equal` to the autograd body's (CPU and RTX A2000). It holds 1.8 MiB from forward
to backward where the autograd body holds 188 MiB, and its backward peak is 357 MiB against 433 (A2000, fp32 adapters). The single-block
compact delta stayed opt-in because it trades host work for device work (amendment 38). This node replaces many autograd nodes per
bucket and rebuilds the block once in backward, so its step cost is for this box to read.

**The box** (token `qwen3cbk`). One RTX 5090, packed 4,096-token rows, 40 load-gated steps, held-out at 0 and 40 (amendment 58's
command). Every arm runs in venv-unsloth (torch 2.12) at e4b's defaults (the reentrant checkpoint, the double-quantized absmax, buckets
`auto`, the chunked loss, the combine over row chunks) with `--phase-peaks 1` and the profile instrument (3 warm and 3 profiled steps,
before the timed window), avoiding three hosts. In order:
- the shipped arm `fused_attn4_shipped_k0` (`NF4_QLORA_COMPACT_BUCKETS=0`) then `_k1` (`=1`);
- the matched arm `fused_attn4_m_k0` then `_k1`;
- the second draws `m_k1_d2`, `m_k0_d2`, `shipped_k1_d2`, `shipped_k0_d2`;
- Unsloth `ckpt_unsloth_m_kk` (one draw).

Validity (`cbk_why`) requires torch 2.12 and e4b's packed defaults as recorded: the absmax compressed, every padded call bucketed, the
chunked loss serving the rows, and the reentrant checkpoint on all 48 layers with `E4B_CKPT_OFFLOAD` unset. It also requires the delta
the side names, from the receipt's new `compact_buckets`: `k1` with compact calls recorded, `k0` with none. Every e4b arm carries a
profile.

**Predictions** (two VALID, stable draws a side):
- **P189:** the matched training-phase peak (median of the draws) falls by at least **0.5 GB** from `k0` to `k1`.
- **P190 / P191:** `k1` / `k0` ≤ **1.01** on the matched / shipped arm.
- **P192:** on each arm, step-0 held-out within **0.0001** per draw pair and held-out at N within **0.005**. The node is the same bytes,
  so a larger step-0 difference is a defect signal.
- **P193:** the matched `k1` training-phase peak is at most **1.0 GB** above Unsloth's. At these defaults it is +1.72 without the node.
- **P194:** on each arm, device ms per profiled step `k1` / `k0` (medians of the draws) ≤ **1.01**.

**Added by the maintainer before any box (2026-10-07T20:23Z): P194 and the profile.** The node removes host work (many autograd nodes
per bucket) and adds device work (the block rebuilt once in backward). On a host-bound box that device work can hide in host slack, so
P190 / P191 could HOLD here while a device-bound host pays the whole increase. Device time per profiled step is that host's step cost,
whatever this box's busy fraction, and it is paired: the same steps on the same rows on both sides. P190 / P191 also report `k0`'s
device busy fraction of the timed step, descriptively. This is the mirror of amendment 63's premise gate: a remedy that moves work onto
the device needs its device cost read directly.

**Decision rules.**
- **P189–P192 and P194 HELD:** `NF4_QLORA_COMPACT_BUCKETS` becomes grouped-nf4-gemm's default (unset = on, `0` off), in a grouped-nf4-gemm PR
  that cites this read and states its scope (one model, RTX 5090, torch 2.12, packed rows; the field recipe never buckets under `auto`).
- **P190, P191 or P194 FALSIFIED:** it stays opt-in, as a memory lever with its measured cost.
- **P189 FALSIFIED:** the read says what holds the peak with the node on.
- **P192 FALSIFIED:** a $0 A2000 check of the node at the packed shape comes first.

**Budget.** One RTX 5090 at the policy rate ($0.85/h), 4 h guard, TC1's 98 GB host floor, venv-unsloth built. Eight packed e4b arms and one
Unsloth arm: about $2 with the download.

### Amendment 67 (2026-10-07T23:04Z, after amendment 66's read, before any box): the packed-row position at the new defaults (P195–P199)

**Why.** Five defaults changed since amendment 51 read the default-settings packed position:
- the double-quantized absmax (#1292);
- the reentrant checkpoint (#1311);
- the combine over row chunks (#1304);
- the chunked held-out loss (#1307);
- grouped-nf4-gemm's compact bucketed delta (grouped-nf4-gemm#508).

Amendment 66's box read e4b's matched arm at these defaults at 8.97 s/step, against Unsloth's 11.54 (one Unsloth draw), with a training
peak 1.04 GB above Unsloth's. This box reads the position the way a quotable position is read: two draws a side, plus the opt-in offload
as the memory lever.

**The box** (token `qwen3pos67`). One RTX 5090, packed 4,096-token rows, 40 load-gated steps, held-out at 0 and 40 (amendment 58's
command), every arm in venv-unsloth (torch 2.12) with `--phase-peaks 1`, avoiding three hosts. In order:
- e4b `fused_attn4_m_pd` (the defaults);
- Unsloth `ckpt_unsloth_m_pv`;
- e4b `fused_attn4_m_po` (`E4B_CKPT_OFFLOAD=1`) and its second draw;
- Unsloth's second draw;
- e4b `pd`'s second draw.

Validity (`pos67_why`): torch 2.12, and on e4b every new default as recorded. That means the double-quantized absmax, every padded call
bucketed, the chunked training and held-out losses, the combine over row chunks, and the compact bucketed delta. It also requires the
checkpoint the tag names: `pd` the default reentrant checkpoint, `po` the offloaded one on all 48 layers.

**Predictions** (two VALID, stable draws a side):
- **P195:** s/step Unsloth / e4b defaults in **[1.15, 1.45]**. Amendment 66's single Unsloth draw read 1.287.
- **P196:** e4b defaults' training-phase peak at most **1.2 GB** above Unsloth's.
- **P197:** with the offload, at most **0.5 GB** above.
- **P198:** the offload costs at most **1.03** of the defaults' step. Amendment 64 read the copies at 1.023 of the reentrant step.
- **P199:** |mean held-out at N, e4b defaults − Unsloth| ≤ **0.01**.

**Decision rules.**
- **P195 HELD:** STATUS quotes Unsloth/e4b at the defaults as the packed-row position on one stack. It replaces amendment 51's, with this
  box's host and scope.
- **P196 / P197:** STATUS states the memory position as measured: at the defaults, and with the offload as the lever.
- **P195 FALSIFIED:** the read states the measured ratio and says which default moved it, before any position is quoted.
- **P199 FALSIFIED:** the arms' quality is compared before any position is quoted.

**Budget.** One RTX 5090 at the policy rate ($0.85/h), 4 h guard, TC1's 98 GB host floor, venv-unsloth built. Four e4b arms and two Unsloth
arms: about $1.5 with the download.

### Amendment 68 (2026-10-08T01:21Z, after amendment 67's read, before any box): the packed-row position profiled (P200–P204)

**Why.** Amendment 67 (`tc1-5090-135`) read Unsloth / e4b at the new defaults at **1.773** against a registered [1.15, 1.45] (P195
FALSIFIED). By its rule, the read names what moved the ratio. No e4b default did:
- e4b stepped 9.04 s, against 8.97 s on amendment 66's box.
- Unsloth stepped 16.03 s, against 11.54 s there.

The box ran on a rented host (AMD EPYC 7K62), which also ran `tc1-5090-91` and `tc1-5090-112`. Unsloth's packed step was
16.03, 16.30 and 16.03 s on those three boxes. On four other machines it was 11.14–11.65 s (`tc1-5090-115`, `-122`, `-130`, `-133`).
On the same machine, e4b's matched arm went 11.20 (box 91) → 10.41 (box 112, its defaults then) → 9.04 s as defaults landed.

Amendment 66's profile (`tc1-5090-133`, i9-14900K) gives a mechanism. Per profiled step, Unsloth ran 7.66 M CPU ops and 759 k device
events, against e4b's 1.08 M and 161 k. Its device time was 0.880 of its timed step, against e4b's 0.992. A step carrying about 7× the
host work should lengthen on a host with slower cores while its GPU work stays put. That is untested on a host itself, because no
Unsloth arm there was profiled. This box reads the position with both frameworks profiled, so the GPU-side ratio is separated from the host.

**The box** (token `qwen3pos68`). Amendment 67's packed command and arms, without the offload arm: e4b `fused_attn4_m_pd` (the
defaults) and Unsloth `ckpt_unsloth_m_pv`, two draws each in ABBA order (pd pv pv pd). Every arm is profiled
(`--profile-steps 3 --profile-warm 3`) with `--phase-peaks 1`. One RTX 5090, venv-unsloth (torch 2.12), 40 load-gated steps,
avoiding three hosts. No machine is chosen: the launcher's ranking picks the host.

Validity (`pos68_why`): amendment 67's predicates on `pd`, plus a profile with CPU ops on every arm, Unsloth's included.

`busy_t` is device ms per profiled step divided by the timed s/step (steps 11..N), as in amendment 53.

**Predictions** (two VALID profiled draws a side, medians):
- **P200:** device ms per profiled step, Unsloth / e4b defaults, in **[1.06, 1.24]**. Amendment 66's box read 10152 / 8897 = 1.141. The
  GPU-side ratio should not depend on the host.
- **P201:** e4b's `busy_t` exceeds Unsloth's by at least **0.08**. Amendment 66's box read 0.992 against 0.880.
- **P202:** Unsloth's CPU ops per profiled step are at least **5×** e4b's. Amendment 66's box read 7.07×.
- **P203** (read only if Unsloth's s/step is at least **14.0**, a slow host for Unsloth as on a host): Unsloth's `busy_t` is at
  most **0.75**, and its device ms per profiled step is within **8 %** of amendment 66's 10152. Below 14.0 s, P203 is UNTESTED.
- **P204:** |mean held-out at N, e4b defaults − Unsloth| ≤ **0.01**.

The s/step ratio is descriptive and quoted with its host.

**Decision rules.**
- **P200, P201 and P202 all HELD:**
  - STATUS quotes the packed-row position as the device-time ratio, Unsloth's GPU work per step over e4b's, with no host attached.
  - Beside it, STATUS gives the wall-clock ratio per measured host: 1.287 on the i9-14900K (amendment 66, one Unsloth draw), 1.773 on
    A host (amendment 67), and this box's.
  - STATUS says Unsloth's packed step carries several times e4b's host work, so its wall time depends on the host.
- **P203 HELD:** STATUS attributes amendment 67's ratio to host time.
- **P203 FALSIFIED:** the read says Unsloth's GPU work itself grew on the slow host, and the host explanation is withdrawn.
- **P200 FALSIFIED:** the device ratio is host-dependent too. STATUS quotes per-host ratios only.
- **P201 or P202 FALSIFIED:** the read says the host-work explanation does not hold, and amendment 67's ratio stays unexplained.
- **P204 FALSIFIED:** quality is compared before any position is quoted.

Amendment 67's memory reads stand (P196 and P197 HELD). P198 (the offload at 1.041 of the step against ≤ 1.03) is not re-read: the offload
stays opt-in.

**Budget.** One RTX 5090 at the policy rate ($0.85/h), 4 h guard, TC1's 98 GB host floor, venv-unsloth built. Two e4b arms and two
Unsloth arms, all profiled: about $1.2 with the download.

### Amendment 69 (2026-10-08T05:46Z, after amendment 68's read, before any box): the field recipe's same-stack position at the new defaults, profiled (P205–P209)

**Why.** STATUS's field-recipe position is Unsloth / e4b **2.352** on one stack (amendment 33, 2026-10-05), replicated at 2.468 on a second
host (amendment 42). Both readings predate the reentrant checkpoint, which stepped e4b's shipped arm 0.900 at the field recipe in torch 2.12
(amendment 62). Amendment 68 showed on packed rows that the wall ratio is the device ratio times the ratio of the two frameworks' GPU-busy
shares: the GPU-side ratio replicated across two hosts (1.141, 1.160), while the wall ratio moved with the host. The field recipe should be
more host-sensitive still. `tc1-5090-16` profiled Unsloth there with its GPU busy for 0.427 of the timed step.

**The box** (token `qwen3pos69`). TC1's field recipe and tokens (alpaca, seq 2048, micro-batch 2 × accum 4) over 60 steps, both frameworks
in venv-unsloth (torch 2.12): e4b `fused_attn4_m_fd` (matched set, every default unset) and Unsloth `ckpt_unsloth_m_fv` (matched set,
grouped_mm), two draws each in ABBA order (fd fv fv fd). Every arm is profiled (`--profile-steps 3 --profile-warm 3`). One RTX 5090,
`TC1_LOAD_GATE=6.0`, `TC1_LOAD_RETRIES=2`, avoiding three hosts. The launcher's ranking picks the host.

Validity (`pos69_why`): torch 2.12; on e4b every default present and unset as recorded. That covers the double-quantized absmax, the
reentrant checkpoint on all 48 layers, the chunked losses, the combine chunks, grouped-nf4-gemm's bucket mode and its compact bucketed delta.
Their size gates need not fire on these rows. Every arm, Unsloth's included, must carry a profile with CPU ops.

**Predictions** (two VALID profiled draws a side, medians). Every bound is a ratio within the box; amendment 68's P203 showed an absolute
time carried from another box tests the card.
- **P205:** device ms per profiled step, Unsloth / e4b, in **[1.7, 2.7]**. Basis: `tc1-5090-16`'s Unsloth at 4218 ms, against e4b's
  matched arm at 1.92 s in torch 2.8 (`tc1-5090-125`, amendment 63): about 2.2. Cross-box and cross-torch, hence the width.
- **P206:** s/step Unsloth / e4b in **[2.3, 3.3]** on the box's host. Basis: 2.352 and 2.468 before the checkpoint's 0.900.
- **P207:** Unsloth's CPU ops per profiled step at least **8×** e4b's. Basis: 7.43 M against e4b's 0.54–0.75 M.
- **P208:** the s/step ratio over the device ratio, which equals e4b's busy share over Unsloth's, is at least **1.05**. That is, Unsloth
  loses more of its step to the host.
- **P209:** |mean held-out at N, e4b − Unsloth| ≤ **0.01**.

**Decision rules** (amended in review, before any box). What the quantity measures chooses it, not whether P205's band was right.
- **P207 and P208 HELD** (Unsloth loses more of its step to the host): STATUS replaces "the Qwen3-30B-A3B position to quote" with the field
  device-time ratio, named as what it is: "Unsloth spends N× e4b's GPU time per step; wall-clock M× on <host>". The earlier wall readings
  (2.352, 2.468) stay as history. P205 is scored as a prediction only.
- **P208 HELD, P207 FALSIFIED:** the same quote. The read says the host share is not explained by CPU op count.
- **P208 FALSIFIED** (wall ≈ device): STATUS quotes this box's wall ratio, which is then not host-sensitive.
- **P206 alone FALSIFIED:** the wall ratio is reported as this host's. It does not block the quote.
- **P209 FALSIFIED:** quality is compared before any position is quoted.

**Budget.** One RTX 5090 at the policy rate ($0.85/h), 4 h guard, TC1's 98 GB host floor, venv-unsloth built. Four profiled 60-step arms:
about $1.2 with the download.

### Amendment 70 (2026-10-08T13:24Z, after amendment 69's read, before any box): grouped-nf4-gemm's single padded block on its ladder at the field recipe (P210–P214)

**Why.** At TC1's field recipe e4b's GPU is busy for under half its step: 0.49, against 0.33 for Unsloth (amendment 69, `tc1-5090-137`).
In that box's profile, grouped-nf4-gemm's padded LoRA delta ran about 3,076 `aten::bmm` calls a step. Each took about 172 µs of CPU self
time, above its 120 µs of device time.

Below the bucket gate, every call takes the single padded block, whose two `bmm`s run at `[G, widest, K]`. The router makes nearly every
`(G, widest)` new, and a cuBLAS batched product pays host time per new shape: 119 µs against 38 µs repeated (amendment 24). On packed rows
the bucket ladder cut `aten::bmm`'s CPU time per call about tenfold, but that host was GPU-bound and the step did not move (amendment 54).
grouped-nf4-gemm#513 adds `NF4_QLORA_SINGLE_LADDER=1` (opt-in): the single block runs at `[_ladder_up(G), _ladder_up(widest), K]`. Its
padded groups take zero adapters and zero rows, and values and gradients equal the single block's to rounding.

**The box** (token `qwen3sladder`). TC1's field recipe and tokens over 60 load-gated steps, e4b at its defaults in venv-unsloth (torch 2.12),
`NF4_QLORA_SINGLE_LADDER` 0 (`l0`) against 1 (`l1`). It runs the shipped and the matched arm, two draws a side in ABBA order, every arm
profiled with `--phase-peaks 1`, and no Unsloth arm. One RTX 5090, avoiding three hosts.

Validity (`sladder_why`):
- torch 2.12;
- e4b's defaults: the double-quantized absmax, and the reentrant checkpoint on all 48 layers with `E4B_CKPT_OFFLOAD` unset;
- the single padded block serving every call, with no bucketed call;
- the side's ladder: `l1` with laddered calls recorded, `l0` set to 0 with none;
- a profile with `aten::bmm`'s row on every arm.

**Predictions** (two VALID draws a side, medians):
- **Premise:** P210 and P211 are read only if the matched `l0`'s `busy_t` is at most **0.85** (a host-bound box); otherwise UNTESTED.
- **P210 / P211:** s/step `l1 / l0` at most **0.97** on the matched arm and on the shipped arm.
- **P212:** `aten::bmm`'s CPU self time per call `l1 / l0` at most **0.5** on the matched arm.
- **P213:** device ms per profiled step `l1 / l0` at most **1.05** on each arm (the padding adds device work).
- **P214:** on each arm, step-0 held-out within **0.0005** per draw pair and held-out at N within **0.005**.

**Decision rules.**
- **P210, P211, P213 and P214 HELD:** `NF4_QLORA_SINGLE_LADDER` becomes grouped-nf4-gemm's default (`0` restores the single block).
- **P212 HELD with P210 or P211 FALSIFIED:** the read says the `bmm`'s host time was not what held the step, names what the profile shows
  instead, and the flag stays opt-in.
- **P212 FALSIFIED:** the ladder did not repeat the shapes on real routing, and the read says why before anything else is registered.
- **Premise unmet:** the speed predictions are UNTESTED, and the box is redrawn once.

**Budget.** One RTX 5090 at the policy rate ($0.85/h), 4 h guard, TC1's 98 GB host floor, venv-unsloth built. Eight profiled 60-step e4b
arms: about $1.5 with the download.

### Amendment 71 (2026-10-08T16:08Z, after amendment 70's read, before any box): `NF4_QLORA_SINGLE_LADDER=auto` at the field recipe (P215–P219)

**Why.** Amendment 70 (`tc1-5090-138`, a rented host, host-bound: the matched arm's GPU busy for 0.417 of its step) read
`NF4_QLORA_SINGLE_LADDER=1` at TC1's field recipe:
- **The fp32-adapter (matched) arm** stepped **0.797** (P210 HELD). `aten::bmm`'s CPU self time per call fell from 305 µs to 24.5 µs (P212
  HELD), for 4.1 % more device time and 0.33 GB more peak.
- **The bf16-adapter (shipped) arm** stepped **1.015** (P211 FALSIFIED). Its `bmm` already took about 28 µs a call, so the padding's 3.2 %
  of device time bought nothing.

The per-new-shape host cost is cuBLAS's fp32 batched product's. grouped-nf4-gemm#514 adds `NF4_QLORA_SINGLE_LADDER=auto`, which takes the
ladder exactly when the adapters are fp32 and is the single block op for op otherwise. This box asks whether `auto` is safe as the default
on another host, including a GPU-bound one, where the ladder's device cost is not hidden.

**The box** (token `qwen3slauto`). Amendment 70's design with `l1` replaced by `la` (`NF4_QLORA_SINGLE_LADDER=auto`). TC1's field
recipe over 60 load-gated steps, e4b at its defaults in venv-unsloth (torch 2.12), `=0` (`l0`) against `=auto` (`la`). It runs the
shipped arm (bf16 adapters) and the matched arm (fp32 adapters), two draws a side in ABBA order, every arm profiled with `--phase-peaks 1`.
One RTX 5090, avoiding three hosts, and amendment 70's a host, so it reads a second host.

Validity (`slauto_why`): amendment 70's predicates, plus the setting the side names. `l0` must show no laddered call. `la` must show
laddered calls on the matched arm and none on the shipped arm.

**Predictions** (two VALID draws a side, medians):
- **P215:** matched s/step `la / l0`, with the bound set by the box's host:
  - at most **0.97** if the matched `l0`'s `busy_t` is at most 0.85 (host-bound);
  - otherwise (GPU-bound) at most **1.05**: the ladder's device cost, about 4 %, is the most it may cost there.
- **P216:** shipped s/step `la / l0` in **[0.98, 1.02]**: `auto` does not engage on bf16 adapters, so the ops are the same.
- **P217:** matched `aten::bmm` CPU self time per call `la / l0` at most **0.5**.
- **P218:** device ms per profiled step `la / l0`: at most **1.06** on the matched arm, in [0.98, 1.02] on the shipped arm.
- **P219:** on each arm, step-0 held-out within **0.0005** per draw pair and held-out at N within **0.005**.

**Decision rules.**
- **P215, P216 and P219 HELD:** `auto` becomes grouped-nf4-gemm's default (unset = `auto`; `0` the single block; `1` always). The read
  reports the matched arm's peak beside P218.
- **P215 FALSIFIED on a GPU-bound box:** `auto` stays opt-in. The read states the device cost that was not hidden.
- **P216 FALSIFIED:** `auto` touched the bf16 path; the read finds out how before anything else.

**Budget.** One RTX 5090 at the policy rate ($0.85/h), 4 h guard, TC1's 98 GB host floor, venv-unsloth built. Eight profiled 60-step e4b
arms: about $1.7 with the download.

### Amendment 72 (2026-10-08T21:18Z, after amendment 71's read, before any box): amendment 71's box on a third host (P220, P221)

**Why.** Amendment 71 (`tc1-5090-139`, a rented host, host-bound: the matched `l0`'s GPU busy 0.475 of its step) held P217
(`bmm` CPU per call 0.120), P218 (device 1.043 matched, 1.002 shipped) and P219 (held-out unchanged). P215 and P216 went UNTESTED. The
host's load rose through the box: seven draws were voided, three second draws stood at load1 13.0–14.1, and three arms' draws differed
by 7.1–9.5 %, over the 5 % rule. So `auto` stays opt-in, and the speed question is still open.

**The box.** Amendment 71's token `qwen3slauto`, unchanged: same arms, order, steps, load gate (6.0, two retries) and profiling. It runs
on a third host, off a host (amendment 70) and a host (amendment 71) on top of amendment 71's lists. grouped-nf4-gemm is pinned
at amendment 71's `3ce2ecd`. e4b is main at launch; its package changes since amendment 71's `d0ae243` are on the serving path only
(the decode folds' guards and the router epilogue's probe). No new reducer code.

**Predictions**, read off this box's own rows by the merged reducer:
- **P220:** this box's P215 row is HELD.
- **P221:** this box's P216 row is HELD.

Its P217–P219 rows are reported beside.

**Decision rules.**
- **P220 and P221 HELD, and this box's P219 row HELD:** `auto` becomes grouped-nf4-gemm's default, as amendment 71 set out.
- **P220 FALSIFIED on a GPU-bound box:** `auto` stays opt-in. The read states the device cost that was not hidden.
- **P221 FALSIFIED:** `auto` touched the bf16 path; the read finds out how before anything else.
- **P220 or P221 UNTESTED again:** `auto` stays opt-in, and no further re-run is registered on host-load grounds. Two loaded hosts in a
  row would say this box cannot settle a 5 % question on rented hosts, and that goes back to the design.

**Budget.** As amendment 71: one RTX 5090 at the policy rate ($0.85/h), 4 h guard, TC1's 98 GB host floor. Amendment 71 billed $2.75
with seven load re-runs; expect $1.7–3.

### Amendment 73 (2026-10-21T21:40Z, after a $0 timeline read of amendment 69's box, before any box): what holds the field recipe's memory gap (descriptive; no predictions)

**Why.** `e4b.train.h2h.unsloth.qwen3.5090.2026-10-08.field-device-ratio` quotes e4b's peak at 26.16 GB against Unsloth's 24.27 GB. That
field is `peak_vram_gb`, the allocator's `max_memory_allocated` since `reset_peak()`, and `tc1_arm.py` calls the reset after setup and the
step-0 evaluation. So it covers the 60 steps and their in-loop evaluations and excludes the load. Nothing has said what holds the 1.89 GB.

A $0 read of amendment 69's box (`tc1-5090-137`) aligned its 1 Hz device-memory samplers to clocks the arms recorded. The samplers are
nvidia-smi `memory.used`, kept in the private receipt store (sha256 below). The clocks are the box's launch stamp, Kineto's profiler start
and stop, `step_ms` and the prologue's phase seconds.
- The device-level gap opens during the load in both draws: 2366 MiB (draw 1) and 2394 MiB (draw 2) in the load phase, against 1928
  MiB (draw 1) and 2006 MiB (draw 2) over the arm.
- e4b's trace passes Unsloth's load maximum within 1 s of e4b's own "quantized experts on 48/48 MoE layers" line.
- The record has no clock after the profiler stops, so the later phases were not read.
- The reading is device-level, allocator cache plus CUDA context. It says when, not what.

So there are two gaps, and they are different quantities:
- **Q1:** the device-level gap at the load.
- **Q2:** the claim's allocator gap over the training window.

The census answers each in its own terms. Neither is read as evidence about the other.

**Prior, not a prediction.** Amendment 65's box (`tc1-5090-130`, packed rows, e4b 0.48.0) recorded equal allocated bytes at the end of
setup, 19.298 GB for e4b against 19.302 GB for Unsloth. e4b's allocator reserved 0.74 GB more (20.183 vs 19.447 GB). That is another release
on other rows. It is a reason to split allocated from reserved here.

**The box** (token `qwen3pos69mc`). Amendment 69's arms, recipe and tokens exactly:
- TC1's field recipe: alpaca, seq 2048, micro-batch 2 × accum 4, 60 steps, 8 held-out rows every 20 steps (`TC1_STEPS=60`). The family
  refuses any other window.
- Both frameworks run in venv-unsloth (torch 2.12.1+cu130): e4b `fused_attn4_m_fd` (matched set, every default unset) and Unsloth
  `ckpt_unsloth_m_fv` (matched set, grouped_mm).
- One draw each, fd then fv, with `--mem-census 1` (amendment 23's instrument) and `--profile-steps 0`.
- The libraries are the claim's: `E4B_SHA=737f02ff45319f06116f75c6d4e5ed29970e5c5e` and
  `GNF4_SHA=8371c38dc6a4ebfbf54c850bf9cbb53a4120a258` (0.49.0 / 0.43.0), plus Unsloth 2026.9.14 with unsloth_zoo 2026.9.9 as `tc1_run.sh`
  pins them. The harness is main's at this amendment's merge.
- One RTX 5090 by the launcher's ranking, avoiding three hosts (amendment 69's list). `TC1_LOAD_GATE=6.0`,
  `TC1_LOAD_RETRIES=2`.

No shakedown is needed. Amendment 23's instrument has recorded real censuses on this harness and card (`tc1-5090-65`, `-100`, `-112`,
`-114` and `-130`). Every one has the trace recorded and 0.9994–1.0 of its peak attributed.

**Validity** (`pos69mc_why`):
- amendment 69's predicates without its profile: torch 2.12, and e4b's field defaults present and unset as recorded;
- no profile on either arm;
- the versions the claim's box recorded: experts4bit-qlora 0.49.0, grouped-nf4-gemm 0.43.0, unsloth 2026.9.14;
- a census on the receipt.

An errored census is recorded, not VOID, and that side reads "—". A harness refusal or crash is NOT_RUN: no data, and nothing is read.

**What the read reports.** It is descriptive: `pos69mc_block`, then amendment 23's tables for the two arms. GB = 1e9 bytes.
1. **Reproduction.** Each arm's `peak_vram_gb` against the claim's two draws (e4b 26.156–26.165, Unsloth 24.273). Within 0.10 GB, it
   reproduces the claim. Outside that, everything below is this box's gap, and the read says so.
2. **Q1, the end of setup.** Each side's allocated and reserved bytes from the static census, e4b − Unsloth for each, and the classes behind
   them.
   - The allocated row says whether resident tensors differ. The reserved row says how much the allocator holds beyond them.
   - CUDA context and non-PyTorch device memory are not in the census and are not read.
   - The timeline's load-phase gap, 2366 MiB (draw 1) and 2394 MiB (draw 2), is cited beside these rows, never reconciled with them.
3. **Q2, the training window.** Each side's peak allocated bytes and e4b − Unsloth. Also where the peak sits (step, micro-batch, forward,
   backward or evaluation), the attributed fraction, and the live-at-peak groups. Below 0.90 attributed, a side's groups are reported as
   thin and not read.

Neither Q1 nor Q2 is read as evidence about the other.

**Decision rules.** None: the read describes and decides nothing. A fix is a separate PR. It must show lower peak memory with the held-out
loss unchanged, on one box.

**Budget.** One RTX 5090 at the policy rate ($0.85/h, GPU plus storage, the launcher's ceiling), a 2 h guard, TC1's 98 GB host floor.
- **Time.** `tc1-5090-137` spent 5 min on venvs, 6 min on the fetch and 8.7 min on an e4b arm. The Unsloth arm without its profiler is
  about 14 min. The census adds 6–19 s an arm (`tc1-5090-65`, `-130`). About 50 min in all: about $0.7.
- **Download.** the provider bills it per GB, on top of the hourly rate. The box pulls Qwen3-30B-A3B (about 61 GB) plus its venvs; TC1 boxes have
  pulled 60–90 GB each. The launcher buys only offers at or under $0.011/GB and reserves its default 100 GB: + 100 GB × $0.011 = $1.10
  at most, about $0.8 expected.
- **Worst case:** 2 h × $0.85 + 100 GB × $0.011 = **$2.80**. Expected about $1.5.

The samplers the timeline read (sha256, private receipt store, `tc1-5090-137`):

```
1e7876069731ab08b4ac02fe8099463ca0cb3ea8b0b5d2cd43cea62724c8e9a2  vram_qwen3pos69_e4b_fused_attn4_m_fd.txt
8d9b2a6d3beab92f3cfcec4772d487ccba066ac7d5ec8368d9d2d92e8c4268d5  vram_qwen3pos69_e4b_fused_attn4_m_fd_d2.txt
7136155214a4057586dce6967b6e0e2a0e356767177219782440d3483e4b4689  vram_qwen3pos69_unsloth_ckpt_unsloth_m_fv.txt
66d75a58a3e91ff181514ec63af723a7e7061a06ee9a385fa14057e73eb84032  vram_qwen3pos69_unsloth_ckpt_unsloth_m_fv_d2.txt
```

**Amendment 73 fold (2026-10-21T22:59:56Z, before any box): the rate.** The budget above calls $0.85/h "the policy rate". It is not:
$0.85/h was the RTX 5090 policy ceiling on 2026-10-08, and the owner raised the ceiling to $1.05/h on 2026-10-19. The launcher runs at
min(declared, ceiling).
- **The declared rate is $1.05/h, the policy ceiling.** It covers GPU plus storage for the 220 GB disk ordered. No offer at or under
  $0.85/h with that disk was on the market after the merge.
- **Download** is unchanged: + 100 GB × $0.011/GB = $1.10, the launcher's buy cap and its default estimate.
- **Worst case:** 2 h × $1.05 + $1.10 = **$3.20**. Nothing else changes: the arms, the window, the pins, the exclusions, the disk, the
  guard and what the read reports.

### Amendment 74 (2026-10-22T03:23Z, after amendment 73's read, before any box): grouped-nf4-gemm's padded-delta switches at today's pins, with the census (descriptive; one fixed rule)

**Why.** Amendment 73's box (`tc1-5090-152`, at the field-device-ratio claim's commits; read in #1975) found the field recipe's 1.883 GB peak gap all
transient. Every resident class was the same size on both sides at the peak, and 2.044 GB of e4b's transient was grouped-nf4-gemm's
padded LoRA delta: the zero-padded input block and its product (`nf4_qlora.py` 582–584 at `8371c38`). At this recipe a delta call carries
about 4,000 routed rows (amendment 49's census), so the bucket gate (`NF4_QLORA_PAD_BUCKETS=auto`, 16,384 rows) never fires. The single
padded block serves every call, in the adapters' dtype: fp32 on the matched arm.

Two switches already exist, and each was read once at this recipe before the code it now runs on:
- `NF4_QLORA_COMPACT_DELTA=1` (amendments 36–38): the matched peak 0.29–0.31 GB lower, 1.3–1.6 % slower on a fast host. It stayed opt-in.
- `NF4_QLORA_PAD_BUCKETS=1` (amendment 49): matched 27.49 → 27.19 GB. That was before grouped-nf4-gemm's compact bucketed node (#505,
  amendment 66), which is now the bucketed path's default.

The defaults have also moved. At grouped-nf4-gemm `a83f6bb3` (0.49.0, e4b CI's pin), `NF4_QLORA_SINGLE_LADDER` is `auto`: with fp32 adapters
it rounds the single block's group count and width up its rungs, to at most 1.25 × 1.25 its rows (amendment 72). The compact delta turns
the ladder off. A default change lands on the code users get, so this box runs at today's pins. Its fd arm RE-MEASURES the field gap
there. Amendment 73's claim stays its own record at its own commits.

**The box** (token `qwen3pos74pd`). Amendment 73's recipe, window and instrument, e4b only:
- TC1's field recipe: alpaca, seq 2048, micro-batch 2 × accum 4, 60 steps, 8 held-out rows every 20 (`TC1_STEPS=60`). The family refuses any
  other window.
- e4b's matched arm (`--adapter-dtype fp32 --lora-init matched`) in venv-unsloth (torch 2.12.1+cu130), `--mem-census 1`, `--profile-steps 0`.
  Four arms, one draw each, in this order:
  - `fused_attn4_m_fd`: today's defaults (the ladder `auto`);
  - `fused_attn4_m_fd_sl0`: + `NF4_QLORA_SINGLE_LADDER=0`;
  - `fused_attn4_m_fd_cd1`: + `NF4_QLORA_COMPACT_DELTA=1` (compact, which also takes the ladder off);
  - `fused_attn4_m_fd_pb1`: + `NF4_QLORA_PAD_BUCKETS=1` (every call bucketed, through the compact bucketed node).
- **Dropped, with the reason.** An arm with both `PAD_BUCKETS=1` and `COMPACT_DELTA=1` would repeat `pb1`. The compact delta acts only on the
  single padded block (`_lora_delta_padded`), and with `PAD_BUCKETS=1` every call takes the bucketed path.
- The libraries: e4b is main at launch (the drive's `E4B_SHA`, the launching checkout's HEAD). grouped-nf4-gemm is
  `GNF4_SHA=a83f6bb3a3a69aef8981fb81b6361bf62b06f6e7`, and the family refuses any other. The harness is main's at this amendment's merge.
- One RTX 5090 by the launcher's ranking. A pin names only a machine whose listing has held across at least two screen sweeps
  and 180 s, with its latest read fresh, on an offer that read listed. `TC1_LOAD_GATE=6.0`, `TC1_LOAD_RETRIES=2`.

**Validity** (`pos74_why`). An arm off any of these is VOID and reported as VOID:
- amendment 69's field defaults without a profile;
- grouped-nf4-gemm 0.49.0 as the arm records it;
- a census on the receipt;
- **binding:** the path the arm's own counters record (`lean_ab.lora_path_calls`, `single_ladder`, `keep_ab.gnf4_compact_delta`,
  `compact_buckets.calls`). fd has the single block alone, laddered calls on the ladder's unset default, and the compact delta off. sl0 has
  the single block, the ladder at 0 with no laddered call, and the compact delta off. cd1 has the single block, the compact delta resolved
  on, and no laddered call. pb1 has every padded call bucketed with `PAD_BUCKETS=1` resolved, the compact bucketed node serving calls,
  and the compact delta off.

A harness refusal or crash is NOT_RUN: no data, and nothing is read. This is the first TC1 box with e4b at 0.56, so its first arm is also
its shakedown.

**What the read reports** (`pos74_block`, then amendment 23's tables for the four arms; GB = 1e9 bytes). For each arm:
- the peak allocated bytes, and their Δ against fd;
- **the padded-delta bytes:** the live bytes at the peak in groups whose site is `nf4_qlora.py` lines 606–969 at `a83f6bb3`. That span holds
  `_lora_delta_padded`, its ladder, the bucketed deltas and both compact nodes, and nothing else that allocates.
  `tests/test_tc1_reduce.py` checks the span against the installed grouped-nf4-gemm;
- the share of fd's padded-delta bytes it removes;
- held-out at N, and its Δ against fd;
- the end-of-setup allocated and reserved bytes;
- s/step, **recorded, never gated:** TC1's field draws have been unstable on rented hosts.

Amendment 73's 2.044 GB is reported beside, never as the rule's base.

**The gate and the rule** (fixed now):
- **Gate:** an arm whose held-out at N moves more than **0.005** from fd's is reported, and it is never a candidate.
- **Rule:** an arm is a **CANDIDATE** for a default change when it passes the gate, removes at least **50 %** of THIS box's fd padded-delta
  bytes, AND lowers its peak allocated against fd by at least **half of the bytes it removed**. A candidate is not a flip. A default change
  needs its own registered two-card read with speed first.
- **Moved, not saved:** a switch can move the transient instead of removing it: into a site outside the span, a torch internal or a new
  buffer. An arm whose span bytes fall while its peak does not is reported with both numbers, and it is never a candidate.
- **No candidate:** the fix is new code in grouped-nf4-gemm, a group-chunked single block, with this box as its baseline.
- **A VOID fd:** no rule is read.

**Budget.** One RTX 5090 at the declared $1.05/h (GPU plus storage for the 220 GB disk, the RTX 5090 policy ceiling), a 2 h guard, TC1's 98
GB host floor.
- **Time:** about 11 min of venvs and fetch (`tc1-5090-152`) and 4 e4b arms at about 9 min each: about 50 min.
- **Download:** + 100 GB × $0.011/GB = $1.10 at most, the launcher's buy cap and default estimate.
- **Worst case:** 2 h × $1.05 + $1.10 = **$3.20**. Expected about $1.5.

### Amendment 75 (2026-10-22T09:53Z, after amendment 74's read, before any box): the 4090-fit read: the compact delta, the chunked LM loss and both, reserved and device peaks first (descriptive; one fixed rule)

**Why.** The goal is TC1's field recipe, unchanged, on a 24 GiB RTX 4090. Amendment 74's box (`tc1-5090-154`, read in #1979) measured how far
that is at today's pins:
- fd's nvidia-smi peak was 26,218 MiB, its reserved peak 26.814 GB and its allocated peak 26.500 GB. A 4090's nvidia-smi total is 24,564 MiB,
  so fd is 1,654 MiB over before any headroom, and 2,678 MiB over for 1 GiB of it.
- cd1 (`NF4_QLORA_COMPACT_DELTA=1`) took the padded delta out of the live set at the peak (2.348 GB to 73 kB), and peak allocated fell 0.639 GB.
  The peak moved to the LM-loss backward: torch's `cross_entropy` site (0.687 GB) and an autograd group with no Python frame (1.374 GB),
  both vocab-shaped.
- cd1's reserved peak rose 0.021 GB and its device peak 20 MiB. The gap between reserved and allocated grew from 0.314 GB to 0.974 GB.

Amendment 74's rule read cd1 as "moved, not saved". That rule cannot tell a relocated peak (the target gone, the peak now set by another
transient) from a transient moved into another site. This amendment registers the successor rule. It reads the reserved and device peaks
first, because those decide a fit.

**The recipe is fixed.** Every arm keeps the model pin, 60 steps, seq 2048, micro-batch 2 × accum 4, the adapter targets, fp32 matched
adapters, resident experts, the optimizer and the loss masking. A smaller batch or seq, a quantization change, expert offload, CPU paging or
fewer trainable layers would each be a separately labelled and separately priced variant. None is in this box.

**Feasibility, stated before the box.** On box 154 the static classes live at the peak came to 23.162 GB: the frozen experts and their
absmax, the other frozen weights, the adapters and their grads, the optimizer state and the buffers. The CUDA context and other non-PyTorch
device memory (the device peak minus reserved) came to 0.677 GB on both arms. On a 4090 that leaves the reserved peak at most 25.080 GB, so
transients plus the allocator's gap must fit in 1.918 GB, or 0.844 GB with 1 GiB of headroom. cd1 carried 2.699 GB of transient above the
statics at its peak and a 0.974 GB gap. The chunked loss targets 2.061 GB of that transient. Even if it all goes and the gap stays at cd1's,
the fit is marginal, and 1 GiB of headroom needs the gap to shrink as well. The 4090's own context is not measured here. This box predicts
none of these numbers; it measures them.

**The box** (token `qwen3pos75cl`). Amendment 74's recipe, window, instrument and pins, e4b only:
- TC1's field recipe: alpaca, seq 2048, micro-batch 2 × accum 4, 60 steps, 8 held-out rows every 20 (`TC1_STEPS=60`). The family refuses any
  other window.
- e4b's matched arm (`--adapter-dtype fp32 --lora-init matched`) in venv-unsloth (torch 2.12.1+cu130), `--mem-census 1`, `--profile-steps 0`.
  Four arms, one draw each, in this order:
  - `fused_attn4_m_fd`: today's defaults;
  - `fused_attn4_m_fd_cd1`: + `NF4_QLORA_COMPACT_DELTA=1`;
  - `fused_attn4_m_fd_cl1`: + `E4B_CHUNKED_LM_LOSS=1`, which chunks every training forward. Auto's 1 GiB gate leaves this recipe on
    the stock loss: each training call carries about 1,100 padded positions, not 4,096, and the gate needs 1 GiB / (151,936 x 4) =
    1,767. fd's and cd1's stock-loss validity holds while no micro-batch exceeds that;
  - `fused_attn4_m_fd_cd1cl1`: both.
- The libraries: e4b is main at launch (the drive's `E4B_SHA`). grouped-nf4-gemm is `a83f6bb3a3a69aef8981fb81b6361bf62b06f6e7` (0.49.0),
  and the family refuses any other. The harness is main's at this amendment's merge.
- One RTX 5090 by the launcher's ranking. A pin names only a machine whose listing has held across at least two screen sweeps and 180 s,
  with its latest read fresh, on an offer that read listed. `TC1_LOAD_GATE=6.0`, `TC1_LOAD_RETRIES=2`.

**Validity** (`pos75_why`). An arm off any of these is VOID and reported as VOID:
- amendment 74's predicates for the delta path the arm names: fd's for fd and cl1, cd1's for cd1 and cd1cl1;
- **binding, the loss:** cl1 and cd1cl1 record `E4B_CHUNKED_LM_LOSS=1` with every training forward chunked: chunked calls, no small or stock
  call, no run-time refusal. fd and cd1 record the stock loss under auto's gate: small calls, no chunked call. The held-out loss stays at its
  default on every arm.

A harness refusal or crash is NOT_RUN: no data, and nothing is read.

**What the read reports** (`pos75_block`, then amendment 23's tables for the four arms; GB = 1e9 bytes). For each arm, first:
- the reserved peak (the census's `peak_reserved_bytes`);
- the nvidia-smi peak: the largest `memory.used` the arm's 1 Hz sampler read, beside a 4090's 24,564 MiB total.

Then:
- peak allocated;
- the padded-delta bytes at the peak (amendment 74's span);
- the LM-loss backward's bytes at the peak: torch's `cross_entropy` site, and the autograd groups with no Python frame whose size is
  vocab-shaped (a whole multiple of the head's 151,936, within 64 bytes; box 154's was 151,936 x 9,040). Unattributed-backward bytes of
  any other size are reported beside it and never counted as the loss;
- the largest transient at the peak;
- held-out at N, and its Δ against fd;
- host RSS high-water;
- s/step, **recorded, never gated.**

The census lists the top 40 groups at the peak. With `peak_window.n_groups`, the read bounds the bytes in the unlisted groups by their
count times the smallest listed group.

**The successor rule** (fixed now). It reads three comparisons, each against a parent and a target group G:
- cd1 against fd, with G the padded delta;
- cl1 against fd, with G the LM-loss backward;
- cd1cl1 against cd1, with G the LM-loss backward.

cd1cl1 against fd is reported beside, never a verdict.

cl1 against fd is EXPECTED to read "nothing to credit". fd's peak sits in the padded delta, and box 154 saw no live LM-loss group there.
Only the delta's removal (cd1) brings the loss backward to the peak, so cd1cl1 against cd1 is the comparison that decides the loss.

For each comparison:
1. **The live sets first.** RELOCATED: G is live at the parent's peak (at least 16 MiB listed) and absent at the arm's. Absent means its
   listed bytes plus the unlisted bound stay under 16 MiB, and for the LM-loss backward the arm's non-vocab-shaped unattributed bytes
   count too. The census sums every frameless block into one group, so a mixed group's loss part cannot be told apart. With G not
   live at the parent's peak, there is nothing to credit.
2. **The credit, up to the next transient.** RELOCATED: the whole allocated drop is credited, since the peak fell to the next transient, and
   it must reach 0.10 GB. If G may still be live, the drop must reach half of G's bytes removed (amendment 74's credit).
3. **CANDIDATE:** the drop is credited, AND the reserved peak and the device peak each fall by at least 0.10 GB against the parent, AND
   held-out at N is within 0.005 of fd.

A candidate goes to a separately pre-registered RTX 4090 acceptance box at the same recipe: 60 steps, no OOM, the free headroom recorded,
1 GiB aimed. No default flips before that box and the quality and speed gates. With no candidate, the read names which condition failed for
each comparison. The next lever is its own amendment.

`tests/test_tc1_reduce.py` reads box 154's committed cells and samplers through the rule. cd1 against fd reads RELOCATED, with the 0.639 GB
drop credited, but reserved and device each rose 20 MiB: no candidate.

**Budget.** One RTX 5090 at the declared $1.05/h (GPU plus storage for the 220 GB disk, the RTX 5090 policy ceiling), a 2 h guard, TC1's 98
GB host floor.
- **Time:** about 11 min of venvs and fetch and 4 e4b arms at about 9 min each: about 50 min (box 154 cost $0.914).
- **Download:** + 100 GB × $0.011/GB = $1.10 at most, the launcher's buy cap and default estimate.
- **Worst case:** 2 h × $1.05 + $1.10 = **$3.20**. Expected about $1.5.

### Amendment 76 (2026-10-22T17:05Z, after amendment 75's read, before any box): grouped-nf4-gemm#584's reordered compact-delta backward, before vs after, two draws a side (descriptive; one fixed rule)

**Why.** Amendment 75's box (`tc1-5090-155`, read in #1992) found no arm that fits a 24 GiB RTX 4090. The best arm, cd1cl1 (the compact
delta and the chunked LM loss), peaked at 25,727 MiB on the device, 1,163 MiB over a 4090's 24,564 MiB total. At its peak,
grouped-nf4-gemm's `_CompactPaddedDelta.backward` held two 0.811 GB buffers together: the rebuilt zero-padded block `x` (line 940) and its
grad `gx` (line 942). grouped-nf4-gemm#584 reorders that backward: it computes the adapters' product before the block's grad and frees
`x` between them, with byte-identical gradients. This amendment reads what the reorder does to the field recipe's peaks.

**The pair isolates the change.** BEFORE is grouped-nf4-gemm main just before #584 (`c62159642cbae5c1bd281f04c8b1e4101a5e557a`).
AFTER is #584's merge (`75421b30a13332c12611f428c66531a7bbb13cbd`), its direct child. The only code that differs between them is
`kernel/nf4_qlora.py`'s reorder. `nf4_qlora.py` is byte-identical from amendment 75's `a83f6bb3` to BEFORE, so amendment 75's numbers stay
comparable as context, not as the control. Both commits carry the release string 0.50.0.

**The box** (token `qwen3pos76co`). Amendment 75's recipe, window, instrument and arm, e4b only:
- TC1's field recipe: alpaca, seq 2048, micro-batch 2 × accum 4, 60 steps, 8 held-out rows every 20 (`TC1_STEPS=60`). The family refuses any
  other window.
- e4b's matched arm (`--adapter-dtype fp32 --lora-init matched`) in venv-unsloth (torch 2.12.1+cu130), with `NF4_QLORA_COMPACT_DELTA=1` and
  `E4B_CHUNKED_LM_LOSS=1` (amendment 75's cd1cl1), `--mem-census 1`, `--profile-steps 0`.
- **Two draws a side, in ABBA order:** gb, ga, ga_d2, gb_d2. venv-unsloth holds one grouped-nf4-gemm at a time, so the family reinstalls it
  between the sides (`--no-deps`) and re-reads the installed commit. A failed switch leaves that side's arms NOT_RUN.
- `GNF4_SHA` is BEFORE and `GNF4_SHA_B` is AFTER. The family refuses any other pair. e4b is main at launch.
- **The pre-check, before any arm:** the AFTER commit's `kernel/test_compact_delta.py` runs on this box's GPU. That covers byte-equality
  against the old order, the TorchDispatchMode liveness census and the CUDA peak test. A failure, or a CUDA case that skips, refuses the
  family at cents. pytest goes into its own `--target` directory, on `PYTHONPATH` for the pre-check only, so the measured venv is not
  changed. Its package set (`pip freeze --all`) is read before and after the pre-check, and any difference refuses the family.
- One RTX 5090 by the launcher's ranking. A pin names only a machine whose listing has held across at least two screen sweeps and 180 s,
  with its latest read fresh, on an offer that read listed. `TC1_LOAD_GATE=6.0`, `TC1_LOAD_RETRIES=2`.

**The CPU floor, in the pre-flight** (P224's lesson, applied before data; superseded by amendment 77). A box whose container CPU allotment is under **42** refuses
before any venv or fetch (`BOX_REFUSED`, rc 18). The floor is sized from box `tc1-5090-155`, which ran amendment 75's four arms at an
allotment of 47 (48 physical cores) in 36.6 min:

| phase | box 155, min | scales with CPU |
|---|---|---|
| create to the box script, the fetch, the end | 3.2 + 4.4 + 0.8 = **8.4** | no |
| the venvs | 6.25 | yes |
| the pre-check and the two grouped-nf4-gemm switches (estimated) | 3 + 2 | yes |
| four arms, 5.9 + 5.5 + 5.1 + 5.25 = 21.8, each run **three** times (the load gate's two re-runs) | 65.4 | yes |

The CPU-bound part is 76.65 min at 47. Scaled as 47/A, the guard holds with 25 % headroom when 1.25 × (8.4 + 76.65 × 47/A) <= 120,
that is A >= 41.1, so the floor is **42**. At the floor, the run with no re-runs projects to 8.4 + 33.05 × 47/42 = 45.4 min. The
scaling is linear. P224's quantize phase slowed super-linearly at a quarter of the quota; at the floor the allotment is within 1.12x of
box 155's, and the 25 % headroom is what covers that. A refusal costs the minutes to the box script, about $0.06.

**Validity** (`pos76_why`). An arm off any of these is VOID and reported as VOID:
- amendment 75's predicates for cd1cl1: the compact-delta path, and the chunked LM loss on every training forward;
- grouped-nf4-gemm's release string 0.50.0;
- **binding, the code:** the arm's recorded grouped-nf4-gemm commit and the sha256 of the `nf4_qlora.py` it imported are its side's. The
  arm writes both as `env.gnf4_code`, new in `tc1_arm.py`.

A harness refusal or crash is NOT_RUN: no data, and nothing is read.

**What the read reports** (`pos76_block`, then amendment 23's tables for the four draws; GB = 1e9 bytes). For each draw, first:
- the reserved peak;
- the nvidia-smi peak, beside a 4090's 24,564 MiB total.

Then:
- peak allocated;
- **G:** the live bytes at the peak in the compact backward's lines (`nf4_qlora.py` 921–969 BEFORE, 921–973 AFTER);
- how many of the two block sites hold at least 16 MiB there (940 and 942 BEFORE, 944 and 948 AFTER);
- the LM loss's bytes with the held bf16 logits named (`linear.py:134`'s vocab-shaped group, which amendment 75's target missed);
- the largest transient at the peak;
- held-out at N;
- s/step, recorded and never gated.

Then each side's medians and spreads.

**The rule** (fixed now), after against before, on the medians of two draws:
1. **The live sets first.** RELOCATED: G is live at both before-draws' peaks and absent, with the unlisted tail, at both after-draws'.
2. **The credit.** RELOCATED, the median allocated drop must reach 0.10 GB. If G may still be live, which the expected outcome is (one
   block left), the drop must reach half of G's median bytes removed.
3. **CANDIDATE:** the drop is credited, AND the median reserved and device drops each clear the larger of 0.10 GB and that measure's spread
   (the larger |draw 1 − draw 2| of the two sides), AND the after median's held-out is within 0.005 of the before median. Amendment 75's
   one draw put the reserved drop inside draw-to-draw variation; the spread term answers that.

**The 4090 arithmetic, reported and never a verdict.** For each side: the median nvidia-smi peak against 24,564 MiB, and the zero-gap
projection (median allocated plus the CUDA context, which is device minus reserved) against it. A CANDIDATE is a credited saving, not a
fit. A 4090 box needs its own registration.

**Expected, not graded.** About one block (about 0.81 GB) off the allocated peak, unless another transient sets the next peak. On
amendment 75's numbers that would put cd1cl1's zero-gap projection under a 4090's total, but not its device peak at amendment 75's
allocator gap.

**Budget** (superseded by amendment 77)**.** One RTX 5090 at the declared $1.05/h, a 2 h guard, TC1's 98 GB host floor.
- **Time:** about 11 min of venvs and fetch, about 3 min of pre-check, four arms at about 9 min each, and two reinstalls: about 55 min.
- **Worst case:** 2 h × $1.05 + 100 GB × $0.011/GB = **$3.20**. Expected about $1.5.

**Explore boxes are not this read.** While this registers, an explore box (the owner's explore tier: not a reading, never quoted as a
finding) runs amendment 75's arms on a real RTX 4090. Once this is pushed, explore boxes may run this family on a real RTX 4090 as well.
Nothing they show changes this rule or this box, and none of their numbers is cited in this read. A 4090 fit is claimed only through its
own registration.

### Amendment 77 (2026-10-23T20:08Z, after amendment 76's registration, before any box): amendment 76's host floor screens single-thread speed, under a 3 h guard

(The number 77 was once drafted for a thread-pinning change in a pull request closed unmerged. It was never registered.)

**Why.** Amendment 76 sized its pre-flight floor on the container's CPU allotment (42). By the maintainer's ruling of 2026-10-23, the
floor screens single-thread speed instead: the launcher's `cpu_loop_mops`, which it measures on every box. The allotment and the thread
pools are recorded (`arm_facts.threads`), never screened.

**The floor.** Box `tc1-5090-155` read **25.91 Mops** (its launcher host facts, in the private receipt store). Amendment 76's phase table
is unchanged: 8.4 min that does not scale with the CPU, and 76.65 min that does, with every arm run three times. This amendment ASSUMES
the CPU-bound part scales as 25.91/M; the 25 % headroom is what covers departures from that.

| guard | 1.25 × (8.4 + 76.65 × 25.91/M) <= guard | floor | worst |
|---|---|---|---|
| 2 h | M >= 22.67 | 23 Mops | $3.20 |
| 2.5 h | M >= 17.80 | 18 Mops | $3.72 |
| **3 h** | M >= 14.65 | **15 Mops** | **$4.25** |

Registered: the **3 h guard** and the **15 Mops** floor. It admits slower hosts for about $1 more worst case.

**The probe.** The pre-flight, before any venv or fetch, times the launcher's own `cpu_loop_mops` loop (the same body as
`bench/p225/p225_probe.py`): the median of 5 runs of at least 2 s each. `summary.txt` gets a `SINGLE_THREAD` line. Under 15 Mops, or an
unreadable reading, the box refuses (`BOX_REFUSED`, rc 18, a host floor; no data is read). The launcher's own `cpu_loop_mops` from the
same box is recorded beside it in the receipt.

**Budget** (supersedes amendment 76's): one RTX 5090 at the declared $1.05/h, a 3 h guard, TC1's 98 GB host floor. Worst case
3 h × $1.05 + 100 GB × $0.011/GB = **$4.25**. Expected about $1.5.

Everything else is amendment 76's: the arms, the pre-check, the validity predicates, the rule, the window and the read.

### Amendment 78 (2026-10-24T01:30Z, after amendment 77, before any box): the field recipe on a 24 GiB RTX 4090 (the fit reading)

**Why.** The goal is that TC1's matched field recipe trains on a real 24 GB RTX 4090, with no change to the recipe. Amendment 75's
box (`tc1-5090-155`) found no arm that fits. Since then, three levers that change no recipe term have landed or been found in
grouped-nf4-gemm and e4b: the compact delta (#584 and #585), the chunked LM loss in smaller chunks, and per-bucket padding of the LoRA
delta through the compact bucketed node. Explore boxes, kept in the private receipt store, informed this design. They are design input
only: no number from them is used here or in the rule.

**The arm (one a box): pb1cl256.** e4b's matched arm at the field recipe for 60 steps (amendment 73's window: eval every 20 on 8 rows),
with:
- `NF4_QLORA_PAD_BUCKETS=1`: every LoRA delta padded per bucket (`_pad_buckets`: a bucket's width is at most twice its narrowest group's)
  through the compact bucketed node, instead of every group padded to the widest;
- `E4B_CHUNKED_LM_LOSS=256`: the training loss in 256-token chunks;
- `NF4_QLORA_COMPACT_DELTA=1`, as set (with every call bucketed, it serves no call);
- `TC1_STEP_MEM=1` and `--mem-census 1`; no profile.
No recipe term changes: the model and its revision, the 60 steps, sequence 2048, micro-batch 2, accumulation 4, r 16, the adapter targets,
fp32 matched adapters, expert residency, the optimizer and the loss masking are TC1's. The arithmetic order differs from the shipped arm,
so a training trajectory may differ slightly.

**Pins.** The launch commit and the stack under test are this amendment's merge. grouped-nf4-gemm `efdda943` (#587's merge: #584 and
#585, with the corrected compact-delta test), release 0.50.0, bound by commit and the sha256 of the `nf4_qlora.py` it installs.
Qwen3-30B-A3B at `ad44e777`. The tokens must equal `tc1-5090-155`'s (sha `bfc742f6…`, train-only sha `604f3140…`), else the box refuses.

**Before the arm, each refusing at cents:**
1. the card: `memory.total` must be 23,500 to 24,600 MiB, a 24 GiB card. Outside it the box refuses before any staging (rc 18, a host
   floor). The market screen bands the listing's `gpu_ram` the same way, since the GPU name alone admits a 48 GB "RTX 4090";
2. the pre-check: `efdda943`'s `kernel/test_compact_delta.py` and `kernel/test_compact_buckets.py` on this GPU. A failure, a skipped
   CUDA case, or a change to venv-unsloth's package set refuses. The clone sits outside the fetched work dir and is removed after;
3. a probe: the installed `nf4_qlora`, read in venv-unsloth with the arm's variable, must report bucketed padding on, the lean delta
   on, the compact bucketed node on, and bucketing for any call;
4. the tokens, as above.

**Draws: two read boxes on two different machines.** One machine is not a capability. The kit enforces it: each box's manifest lists
every earlier read draw's committed receipt under `avoid_vast_machine_receipts`, and the launcher refuses a launch whose cited receipt is
absent or not a completed run of the same class. The reducer also checks it.

**The rule** (`tc1_reduce.py`: `pos78_draw` per box, `--pos78-lane DIR_1 [DIR_2 [DIR_3]]` for the verdict over the started boxes in
launch order). Per box:
- COMPLETE: a VALID trained row with all 60 steps and a step record for each. VALID binds the code (commit and file hash), the path
  (every LoRA call width-bucketed, with no single-block, loop or grouped_mm call, and the compact bucketed node's calls equal to the
  bucketed calls) and the loss (every training forward chunked at 256), on amendment 69's field defaults;
- OOM: the arm died of an out-of-memory error at a step of the 60, and its record proves the arm ran as registered. An OOM row carries
  no trained-row path record, so the arm writes one for it (`oom_path`): the knobs as the process saw them and the counters up to the
  OOM. The binding is torch 2.12; grouped-nf4-gemm's version, commit and `nf4_qlora.py` hash; the three knobs
  (`NF4_QLORA_PAD_BUCKETS=1`, `NF4_QLORA_COMPACT_DELTA=1`, `E4B_CHUNKED_LM_LOSS=256`, with no bucket ladder and the compact bucketed
  node at its default) and the modes they resolved to; every LoRA call so far width-bucketed through the compact bucketed node, at least
  one; the chunked loss patched, with no forward on the stock or small loss; a loss and a step record for each completed step; and the
  census. Its step and the allocator's own line are kept;
- VOID: a trained or OOM row off its registration, a card outside the band, a row whose recorded GPU is not an RTX 4090 (the band
  alone admits a 24 GiB RTX 3090), an unread machine id, or a missing pass line for the pre-check, the probe or the tokens in the box's
  summary;
- NO_READ: no trained or OOM row (a refused pre-check, a dead box).

Over the started draws, in launch order:
1. **NOT_FIT** on the first OOM draw. FIT needs both draws to complete, so one bound OOM on a 24 GiB card decides the lane, and no
   further box starts. This holds at any step, step 1 or 2 included. The one exception: an OOM on a machine an earlier draw read
   complete is VOID and a strike, never NOT_FIT. The kit's avoid list should make it impossible, so it means the enforcement failed,
   and two records that disagree about one machine are not a clean answer. The verdict flags such a draw for a person;
2. a VOID or NO_READ draw is a strike. It never pairs and does not count toward the pair. So is a COMPLETE draw on a machine an
   earlier draw read (the kit avoids every read machine). Two consecutive strikes stop the lane: **NOT_READ**;
3. the first two COMPLETE draws on different machines pair. **VOID** if their steps 1-2 losses are not bitwise equal. B starts at zero
   and the first learning rate is 0, so those two forwards are the same, and a miss is a plumbing fault. The check is between COMPLETE
   draws only, never an OOM draw;
4. otherwise **FIT**;
5. **NOT_READ** if the cap's three started boxes give fewer than two read draws. Until then the lane is open, and the next box avoids
   every machine already read.

**No headroom floor.** But the claim row and the results text quote the least of each of three headrooms over the draws the verdict
used (both paired draws; on NOT_FIT, the OOM draw's steps before its OOM), so "fits" is never read as "fits with room": usable minus max allocated, usable minus max reserved, and `memory.total` minus device used. Usable is
`memory.total` minus the step's CUDA context (its device used minus its reserved).

**Reported, never a bar.** Held-out loss after 60 steps, beside `tc1-5090-155`'s cd1cl1 (0.75489). That is not like-for-like (a
different family, arm and card), and no quality claim follows from this amendment. s/step is recorded.

**The claim's scope.** A FIT covers this fixture only: Qwen3-30B-A3B at `ad44e777`, the alpaca tokens above, sequence 2048,
micro-batch 2, accumulation 4, r 16, the pb1cl256 levers, and a 24 GiB card by both its listing and its `memory.total`. The longest
padded micro-batch in these tokens is 565 tokens (step 22, from `tc1-5090-155`'s record). Datasets with longer batches are not covered.

**bench/common's registration rules, stated:**
1. launch commit and stack: this amendment's merge, with grouped-nf4-gemm `efdda943`;
2. run ids: `tc1-4090-1` to `tc1-4090-3` (one for every box the cap allows to start), and retry ids `tc1-4090-r1` to `tc1-4090-r8`.
   No code parses an id's number;
3. outcome classes as in bench/common's table. A refusal at create or a NOT_RUN uses an id and is never a strike. The runner's card
   refusal (rc 18) is a host refusal before the install;
4. the cap: at most **three** boxes START. A strike is a started box that was not read; two consecutive strikes stop the lane. One bound
   OOM ends the lane. The third started box is the last, whatever it reads;
5. boot slack: a 1.5 h guard against about 30 minutes of phases leaves far more than 540 s;
6. once closed, the tests assert this amendment's literal pins at its frozen commit;
7. every gate fails closed: a missing memory.total, GPU name, machine id, gate line, step record, path counter, knob, loss record or
   code record reads VOID or NO_READ, on a trained row and on an OOM row, and the reducer self-test (case 132) removes each one;
8. the fetch imports no links (`tc1_drive.sh`'s `--no-links`, rule 8).

**Budget.** One RTX 4090 a box, at a declared $1.00/h with 220 GB of storage, a 1.5 h guard, and up to 100 GB downloaded at no more
than $0.02/GB. The lane must fit the $15 rail, so the download price is capped and the eight retry ids are kept: a box that does not
start is this market's common case. The cap is enforced in two places, which read one constant:
- the kit's screen (`bench/tc1/pos78_kit.py`, `offer_why`) admits only one GPU, a listing `gpu_ram` of 24,000 to 24,600 MiB, at most
  $1.00/h with the 220 GB disk, and download at no more than $0.02/GB;
- the launch template (`bench/tc1/pos78_manifest_template.json`) carries `max_download_usd_per_gb` 0.02, and the launcher drops any
  offer that bills download above it.
`tests/test_tc1_pos78_kit.py` refuses an offer at $0.021/GB and checks that the template carries the screen's caps.
- **A started box:** 1.5 h × $1.00 + 100 GB × $0.02 = **$3.50**, the guard running from the create.
- **A box that does not start** (a NOT_RUN at the launcher's pre-flight, or the runner's refusal before its install: the card band, the
  GPU class, the disk, the driver) costs its time to the refusal plus its download before it. The time is at most:
  - 600 s for the provider to run the instance (the launcher's pre-flight timeout);
  - 420 s for ssh (the template's `ssh_ready_s`; bench/common rule 5);
  - 180 s for the pre-flight's four bandwidth windows of 45 s each;
  - 120 s to stage the kit (rule 5's margin);
  - 120 s for the runner's refusal, the evidence pull and the destroy.
  That is 1,440 s = 0.4 h × $1.00 = $0.40. The download is the pre-flight's probe files, at most 1.17 GB (75 MB and up to 105 MB from
  the generic endpoints, and 440 MB and 548 MB from the HF CDN), × $0.02 = $0.03 rounded up. Each such box costs at most **$0.43**.
- **The lane:** bench/common rule 4 bounds the boxes by the ids: three reading ids plus r1 to r8 is 11 boxes, of which at most three
  start. So the lane's worst is 3 × $3.50 + 8 × $0.43 = $10.50 + $3.44 = **$13.94**, inside the $15 rail. A refusal at create uses no
  id and costs $0.

A default change (bucketed padding or the 256-token chunk on 24 GiB cards) is not part of this amendment. It needs its own PR, citing
this reading.

### Amendment 79 (2026-10-24T15:21Z, after amendment 78's read, before any box): the field recipe's same-stack position at the 0.58.0 release, against Unsloth 2026.10.8 (one fixed rule)

**Why.** Release day's head-to-head row for training. STATUS's field-recipe position is amendment 69's: at e4b 0.49.0 and Unsloth
2026.9.14, Unsloth spent 1.92x e4b's GPU time per step, and 2.80x wall-clock on an EPYC 7713 (`tc1-5090-137`). Both frameworks have
released since. This amendment reads amendment 69's box again at the released pins, so the position quoted beside 0.58.0 is measured on
0.58.0.

**The box** (token `qwen3pos79`, `tc1_pos79_family`). Amendment 69's, unchanged in every recipe term. That is TC1's field recipe and
tokens (alpaca, seq 2048, micro-batch 2 x accum 4, r 16, fp32 matched adapters, `matched:3407`) over 60 steps. Both frameworks run in
venv-unsloth (torch 2.12.1+cu130, from `unsloth[cu130-torch2121]`). e4b runs `fused_attn4_m_fd` and Unsloth runs `ckpt_unsloth_m_fv`
(grouped_mm), with two draws each in ABBA order (fd fv fv fd). Every arm is profiled (`--profile-steps 3 --profile-warm 3`), with
`TC1_LOAD_GATE=6.0` and `TC1_LOAD_RETRIES=2`. One RTX 5090. The axolotl venv is not built, since no arm uses it.

**The pins: constants of the reviewed kit, never launch-time values.** `tc1_run.sh` (`POS79_*`), `tc1_reduce.py` (`POS79_*`), the launch
template and this text carry one value each, and `tests/test_tc1_pos79.py` holds them equal:
- e4b: `experts4bit-qlora` 0.58.0, a git install at v0.58.0's peeled tag commit `f15cb7d695cf7148067c6bcea543484f31dc3abd` from
  github.com/pjordanandrsn/experts4bit-qlora (the tag object peels to it; read with `git ls-remote` at the tag line). The t212 tripwire
  asserts the installed commit, and the commit is the byte proof.
- grouped-nf4-gemm: 0.51.0, a git install at v0.51.0's peeled tag commit `30adb1bfa76f95f9ce4a4c29734b8f36de907eca` from
  github.com/pjordanandrsn/grouped-nf4-gemm, asserted the same way.
- Unsloth: unsloth 2026.10.8 and unsloth_zoo 2026.10.8 from PyPI, PyPI's latest at registration. A newer Unsloth is a new reading, not
  this one. They are installed by the kit's existing line (`TC1_UNSLOTH_VERSION`, `TC1_UNSLOTH_ZOO_VERSION`), and proven before any arm,
  as below.
- transformers, peft, bitsandbytes, trl and torch are whatever `unsloth[cu130-torch2121]==2026.10.8` resolves. They are recorded in
  `versions.txt` and on every receipt, never pinned by us and never ruled.

The box refuses (rc 78, before any staging) when `E4B_SHA`, `GNF4_SHA`, `TC1_UNSLOTH_VERSION` or `TC1_UNSLOTH_ZOO_VERSION` is not the
kit's, when the kit's e4b commit is unfilled, when another token shares the box, or when the release proof is not staged. It also
refuses when either of the harness's two ways of handing an arm extra environment carries anything (`TC1_E4B_ENV`, every e4b arm;
`TC1_ARM_EXTRA_ENV`, one arm). It records the pins and the helper's sha256 as a `POS79_PINS` line, and both of those as a
`POS79_ARM_ENV` line.

**The release proof.** `bench/tc1/release_proof.py` (sha256 `aff3fc80db8d35bbf94a9aaeed125c9d424cfe93bf16eb0e6868b6f9d03f13e0`) is
byte-identical to loggetta's `bench/release_proof.py` at loggetta#126's merge. It is staged with the kit.
- **When it runs:** after every install, the e4b install into venv-unsloth included, and before any arm (`pos79_release_proof`).
- **The bytecode prefix:** the kit first exports `PYTHONPYCACHEPREFIX` and `RELEASE_PROOF_FRESH_PYCACHE` as one fresh, empty
  `/tmp/tc1-pycache-*` directory. pip's own compile, earlier, stays in-tree, which the proof's rule (b) allows.
- **How it runs:** venv-unsloth's python, from `$W`, in this environment, as the arms run. It proves `unsloth==2026.10.8` and
  `unsloth_zoo==2026.10.8`: the published wheel's RECORD on disk, every top-level name importing from the proven install, and the fresh
  prefix.
- **Its record:** the JSON goes to `release_proof_unsloth.json`, and an OK line naming the prefix goes to the summary.
- **A refusal** ends the box (rc 9), and no arm runs.

Every arm then reads under that prefix, which stays exported for the rest of the box. The box also records the knob environment every
arm inherits (`POS79_KNOB_ENV`: the name of every `E4B_*`, `NF4_QLORA_*` and `GNF4_*` variable). The family hands its arms no extra
environment, so the box's environment is theirs. `tc1_arm.py` is unchanged: bench/q235's kit pins it by sha256.

**Validity** (`pos79_why`, per row):
- torch 2.12;
- the kit's pins as the arm recorded them (the four versions, and grouped-nf4-gemm's installed commit);
- on e4b, a chunked-LM-loss record with no run-time refusal: a lever that refused at run time changes the arm though no knob is set;
- the registered tags;
- a profile with CPU ops on every arm.

A row off any of these is VOID.

**The box facts** (`pos79_box`, each fail-closed):
- the `POS79_PINS` line at the kit's pins and the helper's sha256;
- one `RELEASE_PROOF OK` line, and its fresh `/tmp/tc1-pycache-*` prefix;
- one `POS79_ARM_ENV` line reading `e4b=[] extra=[]`;
- one `POS79_KNOB_ENV` line, with no e4b or grouped-nf4-gemm knob in it bar the harness's own `E4B_SHA`, `E4B_VENV`, `GNF4_SHA` and
  `GNF4_SHA_B`. Every default is therefore unset. Amendment 69 asserted the values 0.49.0's defaults resolved to; this amendment reads
  0.58.0's defaults as 0.58.0 resolves them, so those values are not carried over;
- the proof's JSON: one record per proven dist, at its version, `RECORD equal` with no `first_diff`, `pycache_fresh` true, the summary's
  prefix, and its own name among the imports;
- `versions.txt`'s t212 lines at the e4b and grouped-nf4-gemm commits;
- the host CPU (`box.json`).

**The rule** (`score_pos79`, in this order; the first that applies is the reading):
1. **NOT_READ**: a box fact fails;
2. **NOT_READ**: fewer than two VALID profiled draws a side;
3. **UNSTABLE**: a side's draws differ by more than TC1's stability bound, |d1 - d2| / mean <= 0.05 for e4b and 0.10 for Unsloth, on
   s/step or on device ms per profiled step;
4. **QUALITY_DIFFERS**: |mean held-out at N, e4b - Unsloth| > 0.01 (amendment 69's P209 bar, here a gate before any ratio);
5. otherwise **QUOTED**, amendment 69's quote. The device ratio comes first, the wall ratio second, named with the host:
   "Unsloth spends D x e4b's GPU time per step (device ms per profiled step, medians of two draws); wall-clock W x on <host CPU>".

**Reported, never a bar.** What 0.58.0's e4b defaults resolved to on each e4b draw (`pos79_resolved`: the double-quantized absmax,
the checkpoint's layers and functions, grouped-nf4-gemm's bucket mode and compact bucketed delta, the chunked-loss and combine-chunk
features), beside the quote. CPU ops per profiled step, busy_t, peak GB, J/step, the per-draw values, and amendment 69's readings beside
this one (1.92x device, 2.80x wall on an EPYC 7713). The two readings come from two releases on two hosts, so the difference between them
is not read as either framework's change.

**The quote's scope.** One RTX 5090, one host CPU, TC1's field recipe on Qwen3-30B-A3B at `ad44e777`, these pins. It says nothing about
another recipe, model, card or host, or another release of either framework.

**bench/common's registration rules, stated:**
1. **Launch commit:** this amendment's merge. The stack under test is the pins above, installed from the canonical repositories and PyPI.
2. **Run ids:** `tc1-5090-pos79` for the started box, and `tc1-5090-pos79-r1` for a box that does not start. No code parses an id.
3. **Outcome classes:** as in bench/common's table. A refusal at create or a NOT_RUN uses an id and is never a strike. The pin gate
   (rc 78) and the proof (rc 9) are kit refusals.
4. **The cap:** at most **one** box STARTS. A started box that is not read leaves the row NOT_READ ("not read today"), and it is not
   re-run under this amendment.
5. **Boot slack:** a 3.5 h guard against amendment 69's box at about 1.2 h leaves far more than 540 s.
6. **Frozen pins:** once the row is read, the tests assert this amendment's pins at its frozen commit.
7. **Fail closed:** every gate fails closed. A missing pin line, proof record, prefix, knob line, commit line, profile or host reads
   VOID or NOT_READ, and the reducer self-test (case 133) removes each one.
8. **The fetch imports no links** (`tc1_drive.sh`'s `--no-links`).

**Budget.** One RTX 5090 at a declared $1.00/h with 220 GB of storage, a 3.5 h guard, and up to 100 GB downloaded at no more than
$0.02/GB. The screen (`bench/tc1/pos79_kit.py`, `offer_why`) and the launch template carry the same caps.
- **The started box:** 3.5 h x $1.00 + 100 GB x $0.02 = **$5.50**.
- **A box that does not start:** at most 1,440 s at the box rate plus 1.17 GB of probes, **$0.43** (amendment 78's arithmetic).
- **The row:** one started box plus one retry id is **$5.93**, inside the $6 cap for this row.

### Amendment 80 (2026-10-25T02:27Z, after amendment 79's NOT_READ, before any box): e4b#2129's confirmation read -- amendment 79's box at the 0.58.1 release, every distribution proven by its bytes, a version-aware engagement check, and a card floor (one fixed rule)

**Why.** Amendment 79 read NOT_READ. Both Unsloth 2026.10.8 draws were VOID on F15 v1, which counts `torch._grouped_mm`, and
2026.10.8 sends every expert GEMM of this model through its own Triton grouped GEMM instead (e4b#2129). The same box's card held a flat
2400 MHz SM clock with NVML's *Reliability* reason set on every sample, the 1st percentile of TC1's 76 RTX 5090 boxes. So its device time
can't be compared across boxes. This amendment reads the position again with both defects closed, before any figure from amendment 79's
VOID rows is used as anything but a diagnostic. A new predicate is never applied backwards to rows it would rescue: amendment 79's rows
stay VOID.

**The box** (token `qwen3pos80`, `tc1_pos80_family`). Amendment 79's, unchanged in every recipe term:
- TC1's field recipe and tokens (alpaca, seq 2048, micro-batch 2 x accum 4, r 16, fp32 matched adapters, `matched:3407`) over 60 steps;
- both frameworks in venv-unsloth (torch 2.12.1+cu130);
- e4b `fused_attn4_m_fd` and Unsloth `ckpt_unsloth_m_fv` (grouped_mm), two draws each in ABBA order (fd fv fv fd);
- every arm, e4b and Unsloth alike, profiled at the same steps, **21..23**, counting from 1 (`--profile-steps 3 --profile-warm 20`: the
  warm count is a 0-based loop index; amendment 79's `--profile-warm 3` profiled steps 4..6). **Why**, chosen before any amendment-80 data:
  - amendment 79's first Unsloth draw printed "Mega-cache no trusted bundle ... will compile locally and save" and saved a 42 MB bundle,
    and its second draw printed "Mega-cache loaded bundle";
  - their profiled steps 4..6 differed 16 % in kernels-only device time (1670 vs 1417 ms), almost all of it memcpy and fill (342 vs
    109 ms), while their s/step medians differed 1.2 %;
  - steps 21..23 sit past that transient, and after it the second draw runs the kernels the first compiled.
  The timed s/step median stays steps 11..60, so the three profiled steps sit inside it: a known overhead on 3 of its 50 steps, which a
  median absorbs. Each Unsloth draw's Mega-cache lines (compiled locally, or loaded a bundle) are reported beside its row, never ruled;
- `TC1_LOAD_GATE=6.0` and `TC1_LOAD_RETRIES=2`, on one RTX 5090. No axolotl venv.

**The pins: constants of the reviewed kit.** `tc1_run.sh` (`POS80_*`), `tc1_reduce.py` (`POS80_*`), the launch template and this text
carry one value each, and `tests/test_tc1_pos80.py` holds them equal. The box refuses any other value before staging (rc 78), and so does
the drive before any box is rented.
- The arms' distributions, **all from PyPI**: `experts4bit-qlora` **0.58.1**, `grouped-nf4-gemm` **0.51.0**, `unsloth` **2026.10.8** and
  `unsloth_zoo` **2026.10.8**.
- `E4B_SHA` = `605d21e67958fa94d5e73fc3a95ffcb5c8eae02d` (v0.58.1's peeled tag commit) and `GNF4_SHA` =
  `30adb1bfa76f95f9ce4a4c29734b8f36de907eca` (v0.51.0's). These are venv-e4b's git install; no arm of this box imports from it. They
  also name the source the released wheels were built from.

**The release proofs.** `bench/tc1/release_proof.py` (sha256 `aff3fc80db8d35bbf94a9aaeed125c9d424cfe93bf16eb0e6868b6f9d03f13e0`,
loggetta's frozen helper) proves all four distributions against PyPI's published wheels: the RECORD compare on disk, the import
origins, and a fresh bytecode prefix.
- A **fail-fast** copy runs right after the installs, under a throwaway prefix.
- The **binding** copy runs in the arms' own import environment (venv-unsloth's python, cwd `$W`) as the last step before the first arm.
  It exports its fresh prefix, which every arm inherits.
- Either refusal ends the box (rc 9). The t212 tripwire asserts the pinned versions and an index install (no `direct_url.json`).

**The host floors, before any install, each a refusal with rc 18** (the launcher excludes the machine on its next draw):
- amendment 77's single-thread floor, 15 Mops;
- **the card's loaded SM clock**: `bench/common/card_clock.py` (sha256 `1dae29569b776f7ce4595e07b1582011ed8ed1b7068b07ce7cb484aa8ed266ac`) runs a 20 s bf16 matmul burn sampled by nvidia-smi.
  It passes when all three hold:
  - the busy SM median is **>= 2700 MHz**;
  - no hard reason is set on **any** sample: HwSlowdown 0x8, SwThermalSlowdown 0x20, HwThermalSlowdown 0x40, HwPowerBrakeSlowdown 0x80,
    BoardLimit 0x200 or Reliability 0x400;
  - SwPowerCap 0x4 is clear on **>= 95 %** of busy samples. A healthy 575 W card can touch it briefly under a full-power burn, and
    refusing that would spend the only retry for nothing.
  The bit names are NVML's, copied from `nvidia_ml_py-13.615.71`, `pynvml.py` lines 2190-2199 and 2215-2226. tc1-5090-136, a card
  capped with SwPowerCap at a 2377 MHz median, still refuses on its median (`tests/test_card_clock.py`).
- **Why 2700 MHz:** among TC1's 76 committed RTX 5090 runs, 59 had a training-time busy median at or above it (62 at 2600, 70 at 2500).
  Amendment 79's box read 2400. A burn clock sits above a training median, so the pass rate on a normal card should be higher. A card
  that refuses uses the retry id.

**Validity** (`pos80_why`, per row, each fail-closed). This adds to TC1's standing predicates. F15 v1's `torch._grouped_mm` bar is
**reported, not binding** for this family, printed as "F15 v1 (reported, not binding)":
1. torch 2.12, and the four pins as the arm recorded them;
2. the registered tags; e4b's chunked LM loss with no run-time refusal; the arm's full `_profile.json` beside its receipt;
3. **F15 v2 on each Unsloth arm** (`bench/tc1/f15v2.py`, sha256 `e32f6bcb8c09abb4b09f918cfc55f7b70ad6488400bd61e297440ceb5c4de3ff`; it reads the full profile). E = the arm's own expert-module forward
   count (recompute included). The bars are **exact** (`==`): the clean records sit exactly at them, and a double dispatch is a defect too.
   - Triton path: grouped GEMM launches (`_grouped_gemm_kernel`) == **9E** and dW launches (`_grouped_wgrad_kernel`) == **2E**. Both are
     derived from the release-proven unsloth_zoo 2026.10.8 source, as f15v2.py's docstring cites line by line.
   - torch path: == 11E, registered for unsloth_zoo 2026.9.9 only (observed, not derived). On 2026.10.8 a torch-path dispatch has no bar
     and VOIDs.
   - A mixed dispatch VOIDs. E == 2·L·A, and the manual fallback counter is 0.
   - Any other count VOIDs the draw. A counted row ranked below the profile's kept 80 counts 0, so it can only VOID.
4. **The card floor on every draw:** the arm's own `gpuclk_<arm>.txt` (card_clock.summarize_log) has a busy SM median >= 2700 MHz, with
   the refusing reasons clear on >= 95 % of busy samples. Otherwise that draw is VOID.

**The box facts** (`pos80_box`, each fail-closed; a failure reads NOT_READ):
- the POS80_PINS line at the pins and the three helpers' digests;
- one fastcheck and one binding RELEASE_PROOF OK line, the binding prefix a fresh `/tmp/tc1-pycache-*`;
- `release_proof_pos80_binding.json`: one record per distribution, RECORD equal, its wheel and version, a fresh prefix equal to the
  summary's, and its entry module among the imports (`experts4bit_qlora`, `nf4_qlora`, `unsloth`, `unsloth_zoo`);
- POS80_ARM_ENV empty, and POS80_KNOB_ENV naming no knob bar the harness's own;
- versions.txt's two PyPI t212 lines;
- one passing CARD_CLOCK burn line at 2700 MHz, min_clean 0.95, with hard_bits_every_sample true;
- the SINGLE_THREAD line >= 15;
- the host CPU.

**Device time, kernels only.** `tc1_arm.summarize_profile` sums every CUDA-typed event into `device_ms`, the `Optimizer.step#…`
user-annotation span included. That span overlaps the optimizer kernels it encloses (e4b#2129 deliverable 2, confirmed by independent
review). This family's device time is the recorded `device_ms` minus the profile's user-annotation rows, by name
(`f15v2.kernels_only_device_ms`), because the stored profile keeps no annotation flag. It fails closed: exactly one `Optimizer.step#` row
with count == profiled_steps is required, else the draw is VOID. It also refuses a profile marked `device_ms_method ==
"kernels_only_at_source"` (amendment 81's), which it would otherwise correct twice; this box's profiles are legacy, since its kit pins
this amendment's merge. The recorded total and the removed annotation ms
are printed beside it. TC1 amendment 81 corrects the instrument at its source, separately.

**The rule** (`score_pos80`, in this order; the first that applies is the reading):
1. **NOT_READ** on any box fact, or without two VALID profiled draws a side;
2. **UNSTABLE** when either side's draws differ by more than TC1's stability rule (|d1-d2|/mean <= 5 % e4b, 10 % Unsloth), on s/step or on
   kernels-only device ms;
3. **QUALITY_DIFFERS** when |mean held-out at step 60, e4b - Unsloth| > 0.01 (amendment 69's P209);
4. **QUOTED** otherwise: Unsloth / e4b kernels-only device ms per profiled step first, then the wall ratio (s/step, median of steps
   11..60), named with the host CPU. The verdict states which side is ahead, losses as well as wins.

**Predictions** (TC1's P225 and P226, registered before any box):
- **P225:** F15 v2 reads ENGAGED on both Unsloth draws.
- **P226:** the quoted device ratio Unsloth / e4b is **< 1.00**, Unsloth ahead. That's the direction amendment 79's VOID rows suggested,
  registered so that it can be falsified, not because it is assumed.

**The quote's scope.** One RTX 5090 that cleared the card floor, one host CPU, TC1's field recipe on Qwen3-30B-A3B at `ad44e777`, and
these pins. It says nothing about another recipe, model, card or host, or another release of either framework. Amendment 69's and 79's
readings are reported beside it, never divided into it.

**bench/common's registration rules, stated:**
1. **Launch commit:** this amendment's merge.
2. **Run ids:** `tc1-5090-pos80` for the started box, and `tc1-5090-pos80-r1` for a box that does not start, a card-floor refusal
   included. No code parses an id.
3. **Outcome classes:** as in bench/common's table. The pin gate (rc 78) and the proofs (rc 9) are kit refusals. The host floors (rc 18)
   are host refusals, never strikes.
4. **The cap:** at most one box STARTS. A started box that isn't read leaves the row NOT_READ.
5. **Boot slack:** a 3.5 h guard against amendment 79's box at about 1.2 h (4,386 s from create to teardown).
6. **Frozen pins:** once the row is read, the tests assert this amendment's pins at its frozen commit.
7. **Fail closed:** every gate fails closed, and `tests/test_tc1_pos80.py` removes each piece.
8. **The fetch imports no links.**

**Budget.** One RTX 5090 at a declared $1.00/h with 220 GB of storage, a 3.5 h guard, and up to 100 GB downloaded at no more than
$0.02/GB. The screen (`bench/tc1/pos80_kit.py`, `offer_why`) and the launch template carry the same caps.
- **The started box:** 3.5 h x $1.00 + 100 GB x $0.02 = **$5.50**.
- **A box that does not start**, the host floors included: at most 1,470 s at the box rate plus 1.17 GB of probes, **$0.44**.
- **The row:** one started box plus one retry id is **$5.94**, inside the $6 cap for this row.

### Amendment 81 (2026-10-25T16:40Z, $0, no box): device time is kernels-only at the source, and TC1's 26 profiled runs are re-derived kernels-only with their own reducers (one fixed rule)

**Why.** `tc1_arm.summarize_profile` summed every CUDA-typed row of torch's `key_averages()` into `device_ms`, the `Optimizer.step#…`
user-annotation span included. That span covers the optimizer kernels it encloses, which are rows of their own, so their time was counted
twice (e4b#2129 deliverable 2, confirmed by independent review). torch 2.8's own device total leaves annotations out
(`profiler_util.py`, the `is_user_annotation` key that `key_averages` groups by). Every TC1 `device_ms`, `device_busy_fraction`,
`device_by_family_fraction` and `memcpy_fraction_of_device` recorded so far carries the span: 0.3 % to 4.8 % of a cell's device time over the
26 runs below.

**At the source** (`bench/tc1/tc1_arm.py`). A row torch flags `is_user_annotation` is left out of `device_ms`, the memcpy figure and the
family fractions, and its time is reported as `user_annotation_ms`; the row is still listed, marked `"user_annotation": true`. The summary
says which method it used: `device_ms_method` is `kernels_only_at_source` when torch flags every CUDA row, `all_cuda` (the legacy sum,
on a torch that does not carry the flag), or `no_device_rows` for a profile with no CUDA row, which exercised neither method. `bench/tc1/f15v2.kernels_only_device_ms` refuses a profile whose method is not `all_cuda`, so no
figure is ever corrected twice. Amendments 78, 79 and 80 ran the arm before this change: their tests now read `tc1_arm.py` at their
frozen commits (`Q235_FROZEN`, `POS79_FROZEN`, `POS80_FROZEN`), and staging amendment 78's kit from the live tree refuses. Amendment 80's
box pins its own merge, so its profiles are legacy and its rule subtracts the span itself.

**The re-derivation** (`bench/tc1/device_rederive.py`, `$0`). Every committed TC1 run whose cells carry a profile is read twice by the
run's OWN reducer: the byte-exact `tc1_reduce.py` its box staged, from the private receipt store, sha256-checked against
`bench/tc1/am81-rederive/staged-reducers.txt` (bench/common rule 6).
1. **Proof step.** The as-recorded pass must print the run's committed `RESULTS-tc1.md` byte for byte below its title line, else the run
   is UNREPRODUCED and is not corrected.
2. **The correction.** Each profiled cell is rewritten kernels-only, from its full `_profile.json`:
   - `device_ms` is recorded minus the annotation rows (`f15v2`: exactly one `Optimizer.step#` row, count == profiled steps);
   - `device_busy_fraction` is the new `device_ms` over the same wall;
   - `device_by_family_fraction` is re-attributed exactly. Each annotation row's ms comes out of its own `family` field, never
     re-classified, and every other family keeps its absolute ms, unrounded. An annotation row outside `optimizer` REFUSES the receipt (it
     needs a ruling, never a wider rule);
   - `memcpy_fraction_of_device` is `memcpy_ms` over the new `device_ms`;
   - `device_ms_method` is `kernels_only_rederived`.
3. **The input assertion.** The corrected pass may differ from the recorded one only in those five profile fields of profiled cells. Each
   is recomputed from its formula, families in ms to float epsilon, with their total conserved: sum(new) x new device = sum(old) x old
   device - annotation ms. Anything else REFUSES the receipt. So does any of these:
   - an unparseable cell. A JSON Lines record file that its reducer reads line by line, like amendment 79's `release_proof_unsloth.json`,
     is not a cell, unless a record carries a profile;
   - a missing `_profile.json`;
   - a cell whose `device_ms` is not its profile's.
4. **A committed receipt is never edited.** Both passes run on temporary copies. Every file under `bench/*/receipts` and every reducer
   read are hashed before and after the batch; any change refuses every run, and nothing is written.
5. **What is kept.** Each run's corrected cells, and `rederive.json` (the record: what moved per cell, the annotation rows with their
   names, families and ms, the RESULTS diff, and the corrected RESULTS' sha256 below its title), in `bench/tc1/am81-rederive/<run>/`.
   `--check` lays the copies over the committed receipt, re-runs the reducer and must reproduce that sha256. The report is
   `bench/tc1/am81-rederive/REDERIVE-REPORT.md`.
6. **Reading the diff.** Flips are read per diff hunk. Table rows are paired by their first cell, other lines by position, and a verdict
   is a bold word or a one-word upper-case table cell. Three further checks:
   - **near bar:** a printed comparison whose corrected margin is below the run's annotation share is listed;
   - **unparsed:** a changed prediction line with no comparison the tool parses is listed, to be read by hand;
   - **reworded:** a paired line whose words change with its numbers masked (a branch whose bar is not printed) is listed.

**What it found** (26 runs: 13 RTX 5090 TC1 boxes, tc1-5090-16 to -141; amendment 79's tc1-5090-pos79-r1; 9 H100 tc1c boxes; and
P129's tc1-5090-146, -147 and -150):
- 26 reproduced, 0 refused, **0 verdict flips**, 0 unpaired verdict lines. `--check`: 26 OK.
- 119 annotation rows were removed, every one `Optimizer.step#` in `optimizer`. No other family's absolute ms moved: review's
  acceptance check reads PASS on every family line.
- **The headlines that move:**
  - P205 (amendment 69): Unsloth / e4b device ms per profiled step 3259.1 / 1693.9 = **1.924 -> 3203.2 / 1639.9 = 1.953**, in [1.7, 2.7]
    as before. P208: 1.457 -> 1.435, vs >= 1.05.
  - P200 (amendment 68): 11649.4 / 10042.8 = **1.160 -> 11613.2 / 10006.7 = 1.161**, in [1.06, 1.24]. P203 stays FALSIFIED (+14.7 % ->
    +14.4 % vs |.| <= 8 %).
- **Near a bar, still HELD:**
  - P213 m: 1.041 -> 1.046 vs <= 1.05;
  - P218: 1.043 -> 1.045 (tc1-5090-139) and 1.055 -> 1.056 (tc1-5090-141), vs <= 1.06;
  - P174: 0.994 vs <= 1.01, an s/step ratio that does not move.
- **A bar not printed, read by hand:** P215's host-bound branch (`SLAUTO_HOST_BOUND_MAX` 0.85 in the reducer). The matched l0's busy_t
  goes 0.884 -> 0.871 on tc1-5090-141, still GPU-bound, and 0.475 -> 0.460 on tc1-5090-139, still host-bound. The busy premises of
  P174/P175, P182 and P210/P211 move by at most 0.015 and stay inside their bars.
- **Reworded:** only tc1-5090-110's two family lines, whose largest-first order changes as the optimizer's figure falls.
- **A slightly negative optimizer share:** 55 of the 119 corrected cells carry an `optimizer` fraction just below 0 (down to
  -1.5 ms). The recorded fraction is rounded to 4 dp, and the annotation's own ms is subtracted from it exactly, so the rounding can
  take it a hair below zero. The family check reads the absolute ms, and conservation holds.

- P203 stays FALSIFIED. The reducer compares Unsloth's corrected 11613.2 ms with amendment 66's all-CUDA constant 10152.2 and prints
  +14.4 %. Both sides kernels-only, against amendment 66's own corrected 10125.2, the gap is +14.7 %, as first read. Amendment 66's
  device ratio, 1.141, reads 1.141 kernels-only too.

**The quoted figures** (`device_rederive.py --quotes`; the table is `bench/tc1/am81-rederive/QUOTES.md`, generated on the register and
documents as they stood at `f372d65f`, before this amendment). Two methods find every figure that moves:
- **reducer:** each number that changes on a paired line of a run's RESULTS diff;
- **cell:** each corrected cell's busy fraction, device ms (total and per profiled step) and memcpy fraction, against its committed
  value. This finds figures a row quotes straight from a cell that the reducer never prints, such as e4b's busy fraction on
  tc1-5090-16 and the H100 boxes.

A register row quotes a figure when it prints the figure in its claim, value, unit, notes or conditions, and names the run (its id or
a family token other than the bare `qwen3`). A document line quotes one in a form whose rounding moves (as printed, 2 dp, 1 dp, a
percent), with the run, a family token or the citing row's id within its paragraph.

The table holds 16 register rows and 34 document lines. Each line was read by hand.

**The register** (`docs/claims-schema.md`'s successor and notes rules):
- **13 rows** quote a moved figure in their claim. Each gets a successor `<id>.am81` with the kernels-only figures, its evidence
  (the receipt, then `bench/tc1/am81-rederive/<run>/rederive.json` and the report) and `supersedes`. Successors drop rented machine
  ids. The predecessor changes only `status` (superseded) and `superseded_by`:
  `h2h.unsloth.qwen3.5090.2026-10-02.host-variance`, `h2h.unsloth.qwen3.h100.2026-10-02.dispatch-profile`,
  `env-gap.torch28.profile.qwen3.5090.2026-10-06`, `ckpt-offload.field-torch28.5090.2026-10-07`,
  `ckpt-flavour.default.5090.2026-10-07`, `h2h.unsloth.qwen3.5090.2026-10-08.packed-4k-device-ratio` (1.160 -> **1.161**),
  `h2h.unsloth.qwen3.5090.2026-10-08.field-device-ratio` (1.924 -> **1.953**), `single-ladder.field.5090.2026-10-08`,
  `single-ladder-auto.field.5090.2026-10-08`, `single-ladder-auto.gpu-bound.5090.2026-10-08`,
  `p129.fused-qkv.qwen3.5090.2026-10-10`, `p129.fused-qkv.second-host.5090.2026-10-10`, `h2h.unsloth.qwen3.h100.2026-10-04.route-v2`
  (each `e4b.train.`).
- **3 rows** quote one only in their notes. Each gets one correction sentence in notes, naming the corrected value and its am81-rederive
  path, with every other field unchanged: `h2h.unsloth.qwen3.5090.2026-10-02`, `h2h.unsloth.qwen3.h100.2026-10-04` and
  `h2h.unsloth.qwen3.h100.2026-10-04.moe-keep`.
- `tests/test_tc1_am81_register.py` reads the register at `f372d65f` and holds all of this field by field. It also re-runs
  `--quotes` on the tree: every old figure left is meant to be there, each with its reason. A quote left behind is a mutant it kills.

**Quotes that move with their entry** (schema: "when a quote moves, the entry moves"):
- README.md (the field ratio 1.92x -> 1.95x, packed 1.160x -> 1.161x);
- docs/CHOOSING.md (1.924x -> 1.953x);
- docs/REPRODUCE.md (1.924x -> 1.953x twice, 1.160x -> 1.161x twice);
- docs/STATUS.md (1.92x -> 1.95x; e4b's busy 0.49 -> 0.47 beside Unsloth's 0.33, unchanged; 1.160x -> 1.161x);
- every citation of the 13 ids in docs/STATUS.md and docs/capabilities.json.
docs/COMPARATORS.md, docs/FAMILIES.md and llms-full.txt are regenerated.

**Where the old figures stand, as written** (records of what was read, never edited; read them kernels-only here):
- docs/STATUS-RECORD.md, frozen at 0.50.0: lines 176, 194, 196, 221, 229, 299, 370 and 374;
- the TC1 and TC1c lane READMEs' amendment readings (`bench/h2h-2026-10-02/tc1/README.md`, `bench/h2h-2026-10-02/tc1c/README.md`);
- the published RESULTS files: `bench/h2h-2026-10-02/tc1/RESULTS-tc1-{combined,prof945,prof28,ckptoff28,ckptre64-field28,cbk,pos68,
  pos69,sladder,slauto,slauto-h3}.md` and `bench/p129/RESULTS-p129-a{2,3,4}.md`, and every receipt's own `RESULTS-tc1.md`;
- released CHANGELOG sections;
- TC1 amendments up to 80.

**bench/common's registration rules, stated:**
1. **Launch commit:** none. No box is rented; the tool reads committed receipts and the store's staged reducers.
2. **Frozen pins:** amendments 78-80's tests read `tc1_arm.py` at their frozen commits.
3. **Fail closed:** every gate above refuses, and `tests/test_device_rederive.py` kills a mutant of each:
   - pro-rata families;
   - a forgotten memcpy fraction;
   - an unchanged busy fraction;
   - an extra field;
   - an in-place correction;
   - a touched neighbouring receipt;
   - a torn cell;
   - a wrong reducer;
   - a tampered copy.
   `tests/test_tc1_am81.py` reads a real committed profile: at-source equals f15v2, f15v2 refuses an at-source profile, and an unflagged
   torch falls back to `all_cuda`.
4. **The fetch imports no links.**

**Budget.** $0.

### Amendment 82 (2026-10-25T22:00Z, code amended 2026-10-26, $0, no box): a dataset refusal is TC1 lane code 29, never the launcher's disk code 13 (one fixed rule)

**Why.** The launcher excludes a rented machine when the driver exits one of its host codes: 13 (disk), 14 (egress), 17 (power cap),
18 (host floor). It reads 13 as free space on `/root` under the checkpoint floor. `tc1_run.sh` also finished 13 in three other places:
- the alpaca dataset fetch failing (line 790);
- the alpaca dataset's sha256 not matching its pin (792);
- the clinical dataset's sha256 not matching its pin (798).
None of them is a host property. A sha mismatch at a pinned revision is upstream or build state, so on 13 every host would be excluded in
turn while the same mismatch repeated. A plain fetch failure, even at the 900 s alarm, is not a measured host property either. The
registered egress code is 14, which carries a measured pull rate under the floor, and a lane that wants egress evidence measures the rate
and uses 14. The TC1 harness extension (e4b#2146) moved `tc1_drive.sh` onto `bench/common/drive_tail.sh`, which passes host codes through
as the old tail did. That surfaced this, and the maintainer ruled (a): remap.

**The rule:**
1. The three sites finish **29**, a TC1 lane code with a DATASET reason. The disk floor (line 363, `BOX_REFUSED disk=`) stays 13.
   - The ruling first named 21. That was corrected before merge: `tc1_drive.sh` itself exits 21 on a start failure (line 154), as do
     158 drivers under `bench/`. So "command exited 21" would have meant either the driver's start failure or the box's dataset
     refusal. That is the ambiguity `drive_tail.sh` keeps out for 23, 24 and 26.
   - 29 is free in `tc1_run.sh`, `tc1_drive.sh` and `bench/common`. Elsewhere it has only three lane-local uses (P146, P149, P223),
     none a cross-lane convention.
2. `tc1_drive.sh`'s `drive_finish` lane list gains 29: `9 12 15 19 29 78 130`. Without it, `drive_finish` would turn 29 into 26.
3. `tests/test_tc1_exit_codes.py` reads `tc1_run.sh`'s own text and holds three rules:
   - every literal `finish N` is a host code on a line stating a host-floor reason (`BOX_REFUSED`, `host floor`, `host-limited`), or one
     of TC1's lane codes (0 9 12 15 19 29 78 130);
   - 13 appears exactly once, at the disk floor;
   - the driver's lane list equals the script's non-zero lane codes;
   - no lane code is a code the driver exits on its own (every literal `exit N` in `tc1_drive.sh` and `bench/common/drive_tail.sh`),
     except 0 and 78, which mean the same on both sides (success, and a config refusal).
   A mutant of each rule is caught: the old dataset 13, a host code with no reason, an unregistered code, 29 missing from the list, and
   21 put back (it collides with the driver's start failure).

**Scope.** No reading changes: these are refusals before any arm runs. TC1 boxes from here on, P237's and P238's included, run under this
rule. Earlier receipts keep the codes they recorded.

**Budget.** $0.

### Amendment 83 (2026-10-26T03:30Z, $0, no box): the card floor's clock binds; SwPowerCap is recorded, and Reliability refuses only when persistent (one fixed rule)

**Why.** The store holds exactly two `card_clock.py` burns, both P238's shakedown (2026-10-26):
- `p238-shake-1`, a card at a 430 W limit: busy median 2,493.5 MHz, SwPowerCap on 100 % of busy samples. It refused, rightly.
- `p238-shake-r1`, a stock 575 W card: busy median **2,827 MHz**, above the 2,700 floor. It refused on the bits alone: SwPowerCap on
  98.6 % of its busy samples, and Reliability (0x400) set on one sample.

Amendment 80's burn rule held SwPowerCap to 95 % of busy samples and Reliability to every sample. Neither bar was ever tested on a real
burn: its "brief power cap" test sprinkled SwPowerCap at 1-in-33 into a training log. A sustained 8192^2 bf16 matmul is power-bound, so a
healthy card sits at its limit with SwPowerCap set. The first healthy card burned failed the bar, and the clock, not the bits, is what
separates the two cards.

**The evidence** (a $0 scan of every per-second clock log in the private receipt store, read by `card_clock.py`'s own parser at
amendment 80's bytes; `bench/tc1/am83_scan.py` and its counts-only output `bench/tc1/am83_scan.json`; no run, machine or GPU id):
- **RTX 5090, busy median >= 2,700 MHz (a healthy clock):** 422 training logs from 76 runs (179,249 busy samples).
  - SwPowerCap was on more than 5 % of busy samples in **117 of 422** logs (28 %): 53 of 293 at a 575 W limit, 64 of 129 below it.
    The per-log maximum was 83.5 %. Amendment 80's per-draw bar would have VOIDed 28 % of healthy training logs.
  - Reliability was set in 3 logs, at **37 %, 73 % and 81 %** of busy samples. All three are one 475 W card at 2,827-3,045 MHz whose
    busy samples alternate Reliability and SwPowerCap. On it, Reliability behaves as a power-limit reason, not as a slow card.
  - Any other slowdown bit (HwSlowdown, SwThermalSlowdown, HwThermalSlowdown, HwPowerBrakeSlowdown, BoardLimit): **0 logs**.
- **RTX 5090, busy median < 2,700 MHz:** 182 logs from 40 runs. Reliability was set in 6 logs, **every one at 100 %** of busy samples
  (amendment 79's box at a flat 2,400 MHz, and the same 475 W card's two sub-floor logs). SwPowerCap was over 5 % in 51 logs, so it does
  not separate either side.
- **RTX 4090, busy median >= 2,500 MHz:** 10 logs from 7 runs. SwPowerCap at most 12 % (1 log over 5 %); no Reliability. These are too
  few to calibrate a 4090: each lane registers its own floor per card class.
- **Serving:** the store holds no per-second log with reason bits. The SC1 sampler records none. The only serving reasons are 14 phase
  start/end snapshot files (51 busy rows, a median draw of 75 W), too few to set a bar.

**The rule.** This supersedes amendment 80's host-floor bullet on the card's loaded SM clock, its validity item 4 and its box-fact burn
line. Amendment 80's text above is unchanged. The other host floors stand.
- **The card's loaded SM clock**: `bench/common/card_clock.py` (sha256 `14494c6d045f5840457fb26477c83435f17ecfdf35438a0cfcbd703d6547eba8`), in its `clock`
  mode. The CLI's `--mode` defaults to `clock`, visible in each call line. `passes()` takes `mode` keyword-only with no
  default, so a Python caller names its rule and a call written for amendment 80 raises TypeError instead of changing meaning. It runs the same 20 s bf16 matmul burn, sampled by nvidia-smi, and it passes when all three hold:
  - the busy SM median is >= 2700 MHz;
  - no slowdown bit is set on **any** sample: HwSlowdown 0x8, SwThermalSlowdown 0x20, HwThermalSlowdown 0x40, HwPowerBrakeSlowdown 0x80,
    or BoardLimit 0x200;
  - Reliability 0x400 on **>= 95 %** of busy samples refuses: it is persistent. The share is counted, and its denominator is the busy
    samples (SM above 1000 MHz). The healthy-clock maximum on record is 81 % and every sub-floor log sits at 100 %, so 95 % lies in that
    gap. Do not set it below about 90 % without a new observation.
  - SwPowerCap 0x4 is **recorded and never refuses**.
  The burn's JSON keeps every field `summarize()` wrote under amendment 80 (`samples`, `busy_samples`, `sm_median`, `sm_p10`, `sm_max`,
  `mem_median`, `reasons_seen`, `reasons_seen_mask`, `busy_clean_fraction`, `busy_soft_clean_fraction`, `hard_reasons_any_sample`), with
  the same names and meanings. It adds the busy-sample counts and fractions of SwPowerCap and Reliability, `any_sample_bits_seen`, and
  every sample's (sm, mask), so each clause re-derives from the burn itself. On the burn line itself, the `clock` mode REPLACES
  amendment 80's two rule fields, `min_clean` and `hard_bits_every_sample`, with `mode`, `persistent_share` and
  `any_sample_bits_every_sample`; the named `pct_clean` mode writes amendment 80's two fields as before. `--min-clean` is still accepted
  and binds only `pct_clean`.

4. **The card floor on every draw:** the arm's own `gpuclk_<arm>.txt` passes the same `clock` rule. Otherwise that draw is VOID.
- **The box fact:** one passing CARD_CLOCK burn line at 2700 MHz, mode clock, persistent_share 0.95, with any_sample_bits_every_sample true.

**What the guards are.** The Reliability bar and the any-sample bits are guards that **no record above the floor has ever tripped**.
Every persistent-Reliability log on record is also sub-floor, so the clock already refuses all of them, and no log carried an any-sample
bit. They stay because a future card above the floor with persistent Reliability, or a thermal slowdown, should not pass silently. They
do not separate any card on record.

**A burn summary written before this amendment** (both of P238's) holds no per-sample Reliability share. In the `clock` mode that clause
reads UNREAD and the summary refuses, saying so: `p238-shake-r1`'s share lies anywhere from 1/72 to 72/72, and none is assumed.
`tests/test_card_clock.py` asserts each clause of both records separately. The boundary is proven on real per-second bytes: the 475 W
card's 81 % log passes; amendment 79's log with its clock lifted above the floor refuses at 100 %; and a 474/475-of-500 pair cut from
that log passes at 94.8 % and refuses at exactly 95 %, so `>` for `>=` is caught. The synthetic SwPowerCap-sprinkle cases are removed.

**Amendment 80's bars by name.** `card_clock.py`'s `pct_clean` mode keeps them unchanged, for a lane that registers them explicitly. It is
never the default. `REFUSE_BITS`, `SOFT_BITS`, `HARD_BITS` and `BUSY_MHZ` keep their values, since SC2f's judge-run reads them. SC2f, SC2h
and SC2i's serving bars are their own lanes' to re-register from the serving evidence above (SC2f Amendment 9).

**The re-pins.** Every kit that stages `card_clock.py` moves to these bytes before it launches:
- TC1's pos80 kit, here: `tc1_reduce.py`'s `POS80_HELPER_SHA256` and its per-draw and burn-line reads, `tc1_run.sh`'s burn call
  (`--mode clock`), and the manifest template's guard;
- P238, by its own amendment;
- P237, in its kit;
- G3's closed check needs nothing: its pin test reads the kit's merge (e4b#2151).
Every launch gated by the card floor was held until its kit re-pins.

**Scope.** No reading changes. Only amendment 80's pos80 reducer applied the old bars, and no pos80 box has run: the store's only burns are
P238's two shakedown refusals, which are host refusals with no strike. TC1 boxes from here on run under this rule.

**Budget.** $0.

2026-12-18: infrastructure detail (hosting provider, machine ids) removed from this public copy; the record is kept privately.

### Amendment 84 (2026-12-23T19:10Z, $0, no box; before any qwen3pos80 box): amendment 80's box can be launched from today's `main` -- its rule reads the at-source device time, its shared stack is pinned, and it names a new launch commit (one fixed rule)

**Why.** Amendment 80's box has never run, and no commit on `main` can both run it and read it:
- **Amendment 80's own launch commit, its merge `b8f618b1`,** carries the card rule that amendment 83 replaced. Amendment 83 records that
  the first healthy card ever burned failed that rule, and that every kit staging `card_clock.py` must re-pin before it launches.
- **Every later commit** carries amendment 81's arm, which writes `device_ms` kernels-only and says so
  (`device_ms_method` = `kernels_only_at_source`). Amendment 80's rule refuses that mark, so that nothing is subtracted twice. All four
  draws would be VOID and the box NOT_READ, whatever it measured.
- **The shared training stack was never pinned.** The kit pins the four distributions under test and leaves the rest to the resolver. The
  same install line gives bitsandbytes 0.51.0, peft 0.22.0 and accelerate 1.16.0 today. bitsandbytes 0.51.0's release notes list a
  behaviour change in this recipe's optimizer: the order in which the CUDA AdamW, 8-bit included, applies decoupled weight decay.

**The rule.** It adds to amendment 80 as amended by 82 and 83, whose texts above are unchanged. The four arms, their order, every recipe
term, the four pinned distributions, the bars, P225 and P226 are amendment 80's.

1. **Device time** (this supersedes amendment 80's paragraph "Device time, kernels only"). This family's device time is the profile's
   `device_ms` over its profiled steps, **as the arm recorded it**, with nothing subtracted (`tc1_reduce.py`, `_pos80_device_ms`). A draw
   is VOID unless all of these hold:
   - `device_ms_method` is exactly `kernels_only_at_source`. A missing field, `all_cuda`, `no_device_rows` and `kernels_only_rederived`
     are all refused, so two draws can never be read by two methods;
   - the profile is whole (a summary over a whole number of profiled steps, and both kernel lists), and `device_ms` is a finite number
     above 0;
   - the kept rows hold exactly one `Optimizer.step#` row, counted once a profiled step. Every row whose name marks an annotation carries
     the arm's `user_annotation` flag, since an unflagged one is still inside `device_ms`;
   - `user_annotation_ms` is the flagged rows' own time, to 0.06 ms;
   - the profile is **the draw's own**. The arm writes one summary twice, into `_profile.json` and into its receipt, and the two agree in
     every field. The receipt names that file, stands under its own arm's file name (else it is unreadable), and the window is amendment
     80's: 3 profiled steps after 20. P225 is not scored from a profile this clause refuses.

   The figure is held to the receipt, not added up again from the rows: an e4b profile that lost its kernel rows but still matches its
   receipt is read.
   `f15v2.py` is not edited: its digest stands, and its refusal of an at-source profile still protects every other caller.
2. **Finite figures.** A draw whose s/step median, held-out loss or device time is missing, NaN or infinite is VOID (s/step and device time
   must also be above 0). JSON receipts can carry NaN, and every comparison with NaN is false. Without this clause a NaN draw passes the
   stability and quality bars and the box is quoted. If the device time is the NaN, the quote's last line reads "e4b ahead".
3. **The shared stack is amendment 79's:** `bitsandbytes` **0.50.2**, `peft` **0.21.2**, `accelerate` **1.15.0**, `transformers` **5.17.0**, all
   four in venv-unsloth, the one environment all four arms run in, so e4b and Unsloth share them by construction. `transformers` has not
   moved since: today's resolve still gives 5.17.0. It is pinned because it decides the model code both frameworks train, and without a pin
   a box that resolved a later major version would still have been quoted.
   - Both installs into that environment carry the four pins, and the tripwire after the second asserts them and writes them to
     `versions.txt`. A miss is an install failure, and the box ends before any arm (rc 9).
   - The box fact: `versions.txt` has the lines `bitsandbytes(t212) 0.50.2`, `peft(t212) 0.21.2`, `accelerate(t212) 1.15.0` and
     `transformers(t212) 5.17.0`, else NOT_READ.
   - Per draw: the bitsandbytes, peft and transformers the arm recorded are these, else VOID. The arm does not record accelerate.
4. **The card floor** is amendment 83's, in amendment 80's place: `card_clock.py` at sha256
   `14494c6d045f5840457fb26477c83435f17ecfdf35438a0cfcbd703d6547eba8`, its `clock` mode, on the burn and on every draw.
5. **A dataset refusal is rc 29** (amendment 82), a lane code. It is not a host refusal, and it excludes no host.
6. **Launch commit:** this amendment's merge, in place of amendment 80's. The arms' distributions stay PyPI's wheels, so the launch commit
   fixes the kit, not the code under test.
7. **Peak memory** gets no bar. Each draw's `peak_vram_gb` is printed beside its row and is never ruled.

**The evidence** ($0; no box):
- **What this torch writes.** The receipt store holds seven profiles written after amendment 81, from P238's two shakedown boxes
  (`p238-shake-r5`, `-r6`) on torch 2.12.1+cu130 and unsloth_zoo 2026.10.8, both frameworks. All seven say `kernels_only_at_source`, and
  each has exactly one flagged annotation row, `Optimizer.step#AdamW8bit.step`, counted 3 in 3 profiled steps.
- **The two readings are one figure.** Amendment 79's four real profiles, read by amendment 80's subtraction as recorded, and by this rule
  once marked as amendment 81's arm marks them. Device ms per profiled step:

  | draw | subtraction | as recorded at source |
  |---|---|---|
  | e4b `fd` | 1979.485 | 1979.500 |
  | Unsloth `fv` | 1670.206 | 1670.200 |
  | Unsloth `fv_d2` | 1416.981 | 1416.967 |
  | e4b `fd_d2` | 1971.779 | 1971.767 |

  The differences, at most 0.016 ms, are the arm's rounding to 0.1 ms. These rows stay VOID, as amendment 79 read them: they show that two
  methods agree, and no position is read from them. `tests/test_tc1_am84.py` also feeds the same rows to the arm's own
  `summarize_profile` and requires what it writes to read the same.
- **Amendment 79's accelerate.** That box did not record it. Its Unsloth install line, resolved for Linux x86_64 and Python 3.11 with PyPI
  limited to files uploaded before 2026-10-24, gives all seven versions the box did record (torch 2.12.1+cu130, triton 3.7.1,
  transformers 5.17.0, bitsandbytes 0.50.2, peft 0.21.2, torchao 0.18.0+cu130, huggingface_hub 1.33.0), and accelerate 1.15.0. So 1.15.0 is
  a reconstruction, not a reading.
- **What else has moved since.** Between that resolve and today's, torch, triton, transformers, tokenizers, trl, datasets, safetensors,
  numpy and torchao are the same. Besides the four pinned here, the packages that differ are helpers (download, console, parsing,
  data-frame). They are not pinned. pip runs quietly here, so its log names no version, which is how amendment 79's accelerate was lost.
  This box writes every installed version to `logs/pip_freeze_unsloth.txt`.

**What the new launch commit changes on the measured path** (bench/common rule 1: every change since `b8f618b1` to the files the box
stages, and why the reading stands):
- **amendment 81:** `device_ms` leaves out the annotation span. Rule 1 above reads it.
- **amendment 82:** the dataset refusals' exit code. No arm has started by then.
- **amendment 83:** the card floor.
- **e4b#2146**, the harness extension: an observe-only hook and three options, none set here. The step body builds its micro-batches in one
  shared function, from the same rows in the same order, and an unset hook costs one call that returns at once at each step's edge, on
  both frameworks' arms alike.
- **e4b#1610:** the frozen-base probe of an offloaded expert stack. No arm offloads.
- **On the controller, never on the box:** the driver tail (e4b#2141, and #2146's use of it), the token check's reading of one new Hub field
  (e4b#2285), and a fault classifier the driver does not call (e4b#2179).
- **this amendment:** the reducer, the four pins, the tripwire's four lines and the version list. `tc1_arm.py` is not touched. The reducer's
  report also prints when an Unsloth arm was skipped, failed or timed out. Before, that row's stub ended the report with an error.

**Scope.** No reading changes: no qwen3pos80 box has run. Amendment 80's quote scope stands, with the shared stack above added to its pins.
unsloth 2026.10.8 is no longer that project's newest release; the quote covers it and no other. The run ids, outcome classes, cap, guard
and budget are amendment 80's.

**Budget.** $0.

### Amendment 85 (2026-12-24T22:40Z, before any qwen3pos85 box): the main branches of e4b and Unsloth on one RTX 5090, each in its own training loop (one fixed rule)

**The question.** At TC1's field recipe on one RTX 5090, how do e4b and Unsloth compare in GPU time and wall time per step, each at the head of its main branch at 19:07 UTC on 24 December 2026 and in its own training loop?

**Why now.** TC1's last valid reading is of Unsloth 2026.9.14, in a training loop of ours. Amendments 79 and 80 both read NOT_READ through faults in our own instruments, and both faults fell on Unsloth. In amendment 80's void draws Unsloth 2026.10.8 was the faster and the smaller. Unsloth now has features that only its own trainer turns on.

| | |
|---|---|
| Compared | GPU time and wall time per step, each by one rule that reads the same whichever side is ahead |
| Reported, not compared | peak memory, and step 27, where Unsloth takes another kernel path |
| Not claimed | another recipe, model, card, CPU, torch version or commit, a longer run, a run set in epochs, and either side as its users get it from PyPI |
| Not tested | Unsloth's automatic offloading. The model fits on this card, and nothing asks for it |

Every sentence that quotes the result carries both commits, the torch version and the date. The result is never set beside TC1's older rows as a before and an after: they differ in torch, training loop, loss weighting, adapter precision and Unsloth's release.

#### How each side trains

| | Unsloth | e4b |
|---|---|---|
| Loop | its own `SFTTrainer`, at its defaults | a plain loop around `enable_fast_train(dgrad=True)`, the fast path its README gives |
| Padding | none, unless its own check of the model turns that off | each micro-batch to its longest row |
| Adapters | its own default precision, which its trainer sets | its own default precision: bf16 on the experts, fp32 on attention |
| Same for both | the rows and their order, the adapters' rank and starting values, AdamW and its settings, the loss weighted by the step's tokens, gradients clipped at 1.0 | |

- Both train on the same 95,002 tokens in 60 steps. e4b's batches hold 129,460 positions and Unsloth's 95,482, plus some filler that its graph probe adds in the first steps. So a ratio per trained token is the ratio per step.
- e4b's command-line trainer, `python -m experts4bit_qlora.train`, is not used. It sorts rows by length and so pads less, but then the two sides would not train on the same rows in the same order.
- **Each side trains its adapters at its own default precision**, because that is what its user gets. Both are read in every arm but the last, before step 1 and after the last step, and the result names both as read. This is the type the adapters are stored in. The type they are multiplied in and that of their gradients are not read.
  - What bears on it is recorded in the same arms, reported and never judged: the autocast of each side's loop, torch's three settings for fp32 products before step 1 and after the last step (`float32_matmul_precision`, the GPU's `fp32_precision`, and whether TF32 is allowed), and the names of the matrix kernels in each profile. Neither side's default is changed.
  - A kernel's name gives a type and not whose product ran in it. So the page says what both sources settle, and calls the rest unknown.
    - **e4b** multiplies its adapters in the type they are stored in. Each product casts its input to it (`experts4bit_qlora/engines/train_qkv_fuse.py:185`, `experts4bit_qlora/lora.py:1081`, and `_lora_delta_*` in grouped-nf4-gemm's `kernel/nf4_qlora.py`), and its loop runs without autocast.
    - **Unsloth's expert adapters** are multiplied in 16 bits wherever they run in its `_grouped_gemm_kernel`. For this model every route there takes bf16 or fp16 operands only (`unsloth_zoo/temporary_patches/moe_utils.py:921-932` and `:2303-2309`, `moe_lora_fold.py:90-92`).
    - Its other adapter products, attention included, are not settled here.
  - Unsloth turns its adapters to bf16, and rounds their steps stochastically, when fp32 ones and their gradients would take more than a quarter of the card's free memory (`unsloth/models/loader.py:1719-1866`, `unsloth/optimizers/bf16_stochastic_rounding.py:2296-2399`). By that rule we expect bf16 here. If it stays at fp32, that is its default too and is read as such. e4b does not round stochastically.
  - "Matched" is said of the rows, the number of updates, the rank, and the starting values compared as bf16, and of nothing else. TC1's older matched rows set both sides to fp32.
- **Unsloth tries the model before it lays rows end to end**, with three short forwards on random tokens before step 1. If rows leak into each other, its trainer pads (`unsloth/trainer.py:949-1021`, `unsloth/models/rl.py:6410-6511`). We expect it to pass and can't know that without a card. If it pads, that is its default here: the draws count, the page says so, and the bars below still hold, because no padded micro-batch on steps 28 to 30 is over 1,024 positions.
- TC1's older rows weighted each micro-batch alike, did not clip, and ran both sides in one shared loop.
- With `num_train_epochs` Unsloth also packs rows, if its check of the model allows that. A fixed number of steps turns that off. It is not measured here.
- Our code adds nothing inside Unsloth's layers and no trainer callback, because Unsloth turns features off when it finds unknown ones. Our one optimizer hook carries the mark by which Unsloth knows hooks that leave the gradients alone.
- Unsloth picks its expert backend itself, and the receipt must show `grouped_mm`.

#### The box

Token `qwen3pos85`: amendment 80's box as amended by 82 and 84, with the changes below.

- **Recipe:** Qwen3-30B-A3B at `ad44e777`, 60 steps, alpaca, seq 2048, micro-batch 2 x accumulation 4, r 16, `--adapter-dtype native`, starting values `matched:3407`.
- **Arms:** e4b `fused_attn4_m_fd` and Unsloth `ckpt_unsloth_m_fv`, in one environment. All run 60 steps, because Unsloth's choice to record graphs depends on the steps that are left.

| order | arm | profiled steps | use |
|---|---|---|---|
| 1, 2 | e4b, Unsloth (`_prof`) | 28 to 30 | **judged**, GPU time; also the gate |
| 3 to 6 | e4b, Unsloth, Unsloth, e4b | none | **judged**, wall time |
| 7, 8 | Unsloth, e4b (`_prof_d2`) | 28 to 30 | **judged**, GPU time |
| 9, 10 | e4b, Unsloth (`_s27`) | 27 | reported only |
| 11 | Unsloth with `UNSLOTH_GC_KEEP_LAYERS=0` (`_keep0`) | none | reported only |
| 12 | Unsloth in the older rows' shared loop (`_oldloop`) | none | reported only |

Arm 12 never reaches the point at which Unsloth's trainer changes its adapters. So it may differ from the timed draws in precision as well as in the loop, and it explains nothing about them.

- **The arms that time and the arms that profile are separate processes.** No judged second comes from an arm that ran the profiler.
- **Why steps 28, 29 and 30:** they hold the mean work of steps 11 to 60 within 0.2 % on both sides. The steps that earlier amendments profiled, 23 to 25, are 12.5 % lighter.
- **Not built on this box:** the torch 2.8 environment that older tokens install. No arm here uses it.
- **When a draw is repeated:** only for the host. An arm that finished while the host's median load was over 6.0 is set aside and run again, at most twice (`TC1_LOAD_GATE=6.0`, `TC1_LOAD_RETRIES=2`). The last attempt stands. The gate reads the load and never a result, and the report lists every attempt.
- **No draw is repeated for any other reason.** If one of the eight judged draws fails after the gate, the box runs on and reads NOT_READ.
- A failure in arms 9 to 12 changes nothing in the reading.

#### The versions

Both sides are the head of their main branch at 19:07 UTC on 24 December 2026. Both are unreleased, and the page says so. These commits stay fixed: neither side is moved for a later one.

| package | commit | calls itself |
|---|---|---|
| `experts4bit-qlora` | `6923073f25cc51602ef44c4044f8852e11f32cde` | 0.60.0 |
| `grouped-nf4-gemm` | `51a3abe43c4d19200aa3061605fba2a7fa310fca` | 0.53.0 |
| `unsloth` | `551bc0aff2078cafad8da0fc0d37d5db2376cc99` | 2026.12.16 |
| `unsloth_zoo` | `b049e54bb2a1b760dff3165a7b1f4a908c36ae2d` | 2026.12.13 |

| the rest of the environment | the kit's pin | at registration |
|---|---|---|
| `torch`, with Unsloth's extra `cu130-torch2141` | 2.14.1+cu130 | the same |
| `bitsandbytes`, `peft`, `accelerate`, `transformers`, `trl`, `triton`, `datasets`, `torchao` | 0.51.0, 0.22.0, 1.16.0, 5.18.0, 1.20.0, 3.8.0, 4.8.5, 0.18.0 | the same |

- **A version proves nothing here.** Each commit still carries the version of the release before it, or of the one to come. So `source_proof.py` asks git for the commit's file list and compares every file that pip recorded with it, before any arm. A file in the package folders that pip did not record fails the check. All four commits stand in every receipt.
- **The package under test is e4b's tree `c161040fff18edcb67432476d5b610216771c160`**, the package at that commit. The results page lists the package changes since then.
- **torch 2.14.1 on both sides** is what Unsloth's install line picks when no torch is named. TC1's older rows ran on 2.12.1. None of e4b's published readings is on 2.14.1.
- If either side does not run on it, the box ends without a reading. There is no return to 2.12.1.
- **At registration** every version in the second table was still published and not withdrawn.
- The last row of the second table is what pip resolves with it. `torchao` is pinned at install and not checked afterwards.

#### What must be on in Unsloth's draws

A judged draw of Unsloth is not VALID when one of these is missing or unread:

- **No padding** in any micro-batch, or padding in all of them with the verdict of Unsloth's own check beside it. And the expert backend `grouped_mm`.
- **Nothing that our arm switched off:** no callback that stops its cache of decoded weights, and no optimizer hook of ours that stops it from folding the gradient clip into its optimizer step.
- **Its own state, step by step:** the layers it kept, the cache's counts, and whether its graphs were `on` or `off`.

- **Its adapters' precision** before step 1 and after the last step, the same at both, and its rounding either on for every bf16 adapter or off for all.

For e4b, a judged draw is not VALID when its adapters are away from its default precision. And all eight judged draws must start from the same adapter values, compared as bf16.

How far each feature then goes is Unsloth's own decision, so it is reported and never judged:

- **Kept layers.** It lets as many layers as fit in free memory keep their activations.
- **The cache of decoded weights** gets what memory is left, which may be none. A cache that serves nothing is a healthy run. The result gives the share of the reads it counted.
- **Recorded CUDA graphs can't switch on in this run.** Unsloth weighs what they save in the steps that are left against the cost of recording them. By its own rule, as we read it, a run with these rows needs about 110 steps at the very least, and this one has 60. They may switch on in a full pass over a few thousand rows, which this run doesn't test. The page says so.

#### Unsloth's kernel launches

Unsloth decides again before each forward which layers keep their activations (`unsloth/models/_utils.py:15812`, `:15534`). So the expert forwards in a step, **F**, are not fixed. P is layers x accumulation, 48 x 4 = 192. A kept layer runs its experts once a micro-batch and any other layer twice, so F is 384 less the kept layers, summed over the step's micro-batches, and **192 <= F <= 384**. The kept layers are read from the marks that Unsloth's own checkpointing obeys.

With graphs off, and for micro-batches of at most 1,024 positions, a step launches exactly:

| kernel | launches a step | at F = 384 | source, in `unsloth_zoo/temporary_patches/` |
|---|---|---|---|
| `_nf4_grouped_kernel` | 2F + 2P | 1,152 | `moe_nf4_grouped.py:744`, `moe_utils.py:7204-7247` |
| `_grouped_gemm_kernel` | 4F + 4P | 2,304 | `moe_utils.py:7400-7426` |
| `_grouped_wgrad_kernel` | 4P | 768 | `moe_utils.py:1061` |
| `aten::_grouped_mm` | 0 | 0 | |

- **The bars are equalities**, summed over steps 28, 29 and 30. The marks and the profile are independent, so each checks the other.
- **They come from the source only. No run has confirmed them.** On a mismatch this amendment has no answer: the counts are published, no side is named and no ratio is given.
- **With graphs on**, Unsloth's own state is the proof and the launches are only reported. Fewer launches than F = 192 gives, or more than F = 384 gives, mean that the profiler did not see every kernel. Then only the wall time is read.
- The torch op is held to zero only where the profile's list was not cut short.
- **Step 27** holds the one Unsloth micro-batch over 1,024 positions, as long as Unsloth does not pad. It is in the wall time and not in the GPU time. Arms 9 and 10 profile it with no bar.
- **The proof covers the profiled steps** of each profiled draw, not every step. A counter in every step would stop Unsloth from recording graphs, so there is none. e4b keeps its own counter, one Python addition a call.
- **The profiler may change Unsloth's run**, because it uses memory outside torch's allocator, and Unsloth reacts to such memory. Only the wall time is read when, on steps 28 to 30, a profiled draw differs from the two timed draws in one of these ways:
  - its F lies more than 5 % outside theirs, in either direction (`_utils.py:14876-14911`);
  - its cache's share lies more than 5 points outside theirs, in either direction;
  - its cache counted a number of reads that lies more than 5 % outside theirs, in either direction, because a cache that was dropped counts none;
  - Unsloth emptied its cache over such memory on those steps, and more often than in either timed draw (`unsloth/kernels/dequant_cache.py:466-477`).

#### The card and the gate

- **Before install:** power limit at least **575 W**, and a busy median of at least **2700 MHz** in the burn. Otherwise rc 18, a host refusal.
- **Also before install: a driver below 615**, or rc 18. In our clock logs from driver 615, every busy sample that was not held back by the power limit carried the flag `Reliability`. No log from drivers 580 to 610 has it. Amendment 83's clock rule refuses that flag from 95 % of the busy samples on, so there it would refuse most sound cards. We assume the same of newer drivers. An unreadable driver is refused too.
- **Every arm** is judged at 2700 MHz on the clock samples inside steps 2 to 60. Step 1 is left out on both sides, as a precaution: it compiles, and how long that takes on this torch is not known. A REFUSE or UNREAD draw on either side makes the box NOT_READ.
- **The gate** is arms 1 and 2, judged as they are judged at the end, e4b's own fast path included. If either fails, no other arm runs and the box reads NOT_READ.
- **Files:** `card_clock_timed.py` at `b1049675e97001ca06e8ead32c57074d6444cfcfcc10098e067507dd75ea23c4`, `card_clock.py` at `14494c6d045f5840457fb26477c83435f17ecfdf35438a0cfcbd703d6547eba8`, `source_proof.py` at `1eb9d4341c5abfdeadcc51b7aba21ed91a3b8f58a61880b596374f690a4bbade`, and `release_proof.py`, whose checks it uses, at `aff3fc80db8d35bbf94a9aaeed125c9d424cfe93bf16eb0e6868b6f9d03f13e0`.

#### The rule

A draw is VALID under amendment 80's rule as amended by 83 and 84, with the bars above. The first that applies is the reading.

1. `NOT_READ`: any box fact fails, the gate fails, or any of the eight judged draws is not VALID, or they did not all start from the same adapter values.
2. `STATES_DIFFER`: Unsloth's four judged draws were not all alike in one of these: its graphs (on, off, or changed after step 10), its adapters' precision, its stochastic rounding, or its padding. The draws are listed apart and never averaged.
3. `QUALITY_DIFFERS`: the two sides' mean held-out losses at step 60 differ by more than 0.01. No side is named.
4. `WALL_ONLY`: the GPU time can't be read: the profiler changed Unsloth's run, or did not see every kernel with graphs on. The wall time is published alone and no side is named.
5. `READ`: GPU time per profiled step (kernels only) and wall time per step (median of steps 11 to 60) are each judged alone.
   - **UNSTABLE** when the two draws of either side differ by more than 5 % ((higher - lower) / mean).
   - **AHEAD**, with the side, when its median is lower by at least **5 %** ((higher median - lower median) / higher median).
   - **NO DIFFERENCE SHOWN** otherwise. That does not say that the two are equal.

**What two draws can show.** A side's two draws may lie 5 % apart, and beyond that its figure is not used. Two draws show that a side repeats itself on this box. They give no confidence interval, and nothing about other boxes. In amendment 80 the draws lay 0.3 % and 0.4 % apart in wall time and 0.03 % and 0.5 % in GPU time. A gap under 5 % is never claimed, however well the draws agree.

**A headline names a side** only when at least one of the two reads AHEAD, neither is UNSTABLE, and both medians point the same way. Amendment 80 allowed Unsloth 10 % between draws and e4b 5 %. Here both have 5 %.

**Peak memory is reported and never ranked.** Unsloth spends free memory on speed, so its peak partly shows how large the card is. Both peaks are printed with that reason, the kept layers and the graph state. Arm 11 shows Unsloth's peak when it keeps no layer.

#### Predictions

None of them sets or moves a bar. The numbers are free on `main` on 2026-12-24.

- **P239:** Unsloth's launches are exactly the ones above in both profiled draws. With graphs on it is untested.
- **P240:** GPU time per step reads Unsloth AHEAD.
- **P241:** wall time per step reads Unsloth AHEAD. It is tested under WALL_ONLY as well, which is a prediction's result and no claim.

#### What gets published

`pos85.py` writes the sentences and the conditions under them, so the wording is fixed before the run. A ratio is the higher figure over the lower, with the slower side named, and GPU time and wall time always stand together.

| reading | published |
|---|---|
| a headline names a side | both ratios, both sides' figures, and beside any ratio that missed its bar, that it did |
| READ, no headline | "no side is named", what each measure reads, and both sides' figures. No ratio |
| WALL_ONLY | both sides' wall time and why the GPU time is missing. No side and no ratio |
| QUALITY_DIFFERS | both sides' figures. No side and no ratio |
| STATES_DIFFER | each draw's own figures. No average, side or ratio |
| NOT_READ | the README's row stays, and says that the attempt of that date gave no valid reading, and why |

Every READ result replaces the README's first results row, and the 1.95x row of 2026-10-08 moves to the dated history. If e4b is slower, that comes first on the results page and in the row.

#### Running it

- **Launch commit:** the head of `registration/tc1-am85`, which carries this text and the kit. No result is cited until this pull request is on `main` with green CI. **Run ids:** `tc1-5090-pos85`, then `-r1`, `-r2` and `-r3` for boxes that do not start, a host refused by the checks before install included. Offers that list a lower power limit are left out before renting.
- **The package-tree rule** (AGENTS.md section 10) does not void this run when `main`'s package differs from the registered tree, now or at the merge. Both sides were fixed at the same moment, e4b's commit is on `main`'s own first-parent history, and the box installs e4b by that commit and no package code from the launch commit. The results page names the installed tree and `main`'s tree at the merge, lists the package changes between them, says of each whether it touches the measured path and why, and claims nothing about a newer e4b.
- **`registration.json`** records the launch commit's package tree, which the box does not install. When this was written that tree was `c5d14b1581b3e2a8acf4d615c3d2076304c434ed`.
- **One box starts at most.** If it is not read, another attempt needs its own amendment. A box whose gate fails ends rc 0.
- **Exit codes:** pins 78, proofs and install 9, host floors 18, dataset 29.
- **Time and spending limits** for all four ids are in `pos85_manifest_template.json`.
- Once the row is read, its tests assert these pins at the frozen commit.

**Not tested:** either framework on a card at this torch, Unsloth's launch counts, and its trainer with this kit's hooks. **Tried on a CPU:** the four installs by commit, in a throwaway Linux container on torch 2.14.1 without CUDA. pip found no conflict, every installed file was its commit's, and both libraries imported. Unsloth's own trainer then ran 12 steps on a tiny random model with this kit's arm file. On a CPU it uses another trainer class, which pads its batches, and another optimizer. So that shows only that the rows arrive in our order, that the loss is weighted by the update's tokens, that none of our callbacks is there, and that the receipt is complete. `tests/test_tc1_trainer_arm.py` runs both loops on a tiny model on a CPU, with a stand-in for Unsloth's trainer. `tests/test_tc1_pos85.py` uses amendment 80's receipts with the new fields written in.
