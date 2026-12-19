# P46 — THE ADAPTER PATH: does batching the per-expert LoRA delta remove the host bill P45 found? (pre-registered 2026-09-19, before any box is rented)

Work item: a control-plane change (throughput + training campaign). Lineage: P45 (`bench/p45/RESULTS-p45.md`, run `p45-qwen3prof-2`): e4b's Qwen3-30B-A3B field-recipe training step is host-bound — GPU busy 10.8 %, ~1M device events and ~273k `aten::mm` per optimizer step, the per-expert LoRA adapter matmuls run as a Python loop (`nf4_qlora._lora_delta_grouped_loop`) with their autograd. The kernel package already carries a padded-`bmm` path for that delta (`lora_delta_grouped`, measured 3.0× on the end-to-end step at E=256 on an A2000 when it shipped) behind a padding-waste guard (`_PAD_WASTE_LIMIT = 4`): under the field recipe's router skew the guard sends `auto` to the loop. grouped-nf4-gemm's P46 change (#369, main `d8f737a`) made the path a recorded choice — `NF4_QLORA_LORA_PATH` = `auto` | `padded` | `loop` | `grouped_mm` (two `torch._grouped_mm` calls over the jagged groups, no padding), `NF4_QLORA_PAD_WASTE_LIMIT`, and `LORA_PATH_STATS` counters that every training step's kernel-call census now carries (`lora_path_*` keys). This lane measures the three paths at the field fixture with the parity anchor beside them. No default changes here; the decision rule says what the next release ships.

## Arms (one RTX 5090, `TP4_BOX=F`, family `qwen3lora`, 20 steps each, timed, no profiler, same tokens file)

| arm | path | what it is |
|---|---|---|
| `reference_attn4` | per-expert reference forward (no fused kernel) | tp1's parity anchor (B2/C2) |
| `fused_attn4` | `auto` (the shipped rule) | P45's arm; the census must show `lora_path_loop > 0`, `lora_path_padded = 0` per step |
| `fused_attn4_pad` | `padded` | the padded `bmm` path forced on |
| `fused_attn4_gmm` | `grouped_mm` | the jagged path; **may refuse on sm_120** (torch's grouped-GEMM kernel coverage) — a refusal is a recorded row, not a failure of the lane |

Fixture = the field recipe (alpaca, seq 2048, mb 2 × accum 4, r 16, α 16, adamw_8bit, linear warm-up 5), the same tokens sha as P43/P45. e4b at this PR's merge commit; gnf4 at the P46 merge (`d8f737a608a30112707a593d815be1df3da8f479`, unreleased — a lane pin, stated in the receipt); transformers 5.17.0, torch 2.8.0+cu128.

## Registered predictions (falsifiable)

- **P1 (mechanism):** `fused_attn4` (`auto`) takes the loop on every step at this fixture: `lora_path_loop ≥ 1` and `lora_path_padded = 0` in every step's census. Refuted → P45's attribution of the ~273k matmuls to the loop was wrong and the lane stops to re-read.
- **P2 (the padded path):** `fused_attn4_pad` trains at **≤ 0.55×** the s/step of `fused_attn4` (median over steps 11+; from 29.3 s to ≤ 16 s — the A2000 E=256 measurement was 3.0×, the field fixture has 4× more rows per expert, so the prediction is deliberately below the shipped figure). Refuted at > 0.8×.
- **P3 (the jagged path):** `fused_attn4_gmm` either refuses (recorded, P3 NOT READ) or trains at ≤ 0.45× of `fused_attn4`.
- **P4 (parity, the gate):** every fused arm is within tp1's B2/C2 band of `reference_attn4` on the same tokens: |Δ held-out final| ≤ 0.05 nats AND median per-step |Δ loss| ≤ 0.05. An arm outside the band is refused as a lever whatever its speed.
- **P5 (memory):** `fused_attn4_pad` peak VRAM ≤ 1.4 × `fused_attn4`'s (the shipped path's +36 % at E=256 is the prior).

## Decision rules

- P1 ∧ P2 ∧ P4(pad) → the padding-waste guard is the defect: the next grouped-nf4-gemm release moves `auto` to the padded path at this skew (raise `_PAD_WASTE_LIMIT` to the measured ratio or replace the rule with a rows-per-group cutoff), e4b's field-recipe H2H is re-run (tp4 box B) on the new cut, and the training position moves only from THAT receipt.
- P3(gmm) ∧ P4(gmm) faster than pad → `grouped_mm` becomes `auto` where torch has the kernel, padded elsewhere; same re-run.
- ¬P2 ∧ ¬P3 → the loop is not the lever P45 named; the lane reports what the census then says.
- ¬P4 on an arm → that arm is refused, whatever its speed (the parity gate is the gate).

## Budget and STOP rules

| run | class | $/h ceiling | guard | estimate |
|---|---|---|---|---|
| `p46-qwen3lora` | RTX 5090 | 0.65 | 2 h | $1.30 |

Under the $35 cap. STOP: not a 5090 (refused); egress below the floor; a fetch alarm → `not_run`; the gnf4 cut on the box lacking `LORA_PATH_STATS` → the family refuses before any arm (tripwire). A second host-limited draw → stop and report.

## Receipts

`receipts/experts4bit-qlora/<date>/p46-qwen3lora/tp4/` — `qwen3_e4b_{reference_attn4,fused_attn4,fused_attn4_pad,fused_attn4_gmm}.json`; read by `bench/p46/p46_reduce.py` (P1–P5 against the numbers above). Amendments dated below, before the data they touch.

## Amendments

(none yet)

## Amendments

### Amendment 1 (2026-09-19 ~08:30Z, AFTER the data — disclosed as such) — P1's `padded = 0` clause

P1 as registered demanded `lora_path_loop ≥ 1 AND lora_path_padded = 0` on every step. The run shows the loop on every step (652–768 of 768 calls) AND 8–116 padded calls per step: the `auto` guard is evaluated per (layer, projection, micro-batch) call and a minority of calls had skew under 4×. The reducer reads P1 REFUTED and that stays in `RESULTS-p46.md`. What the clause was written to establish — that P45's ~273k per-step `aten::mm` are the adapter loop, i.e. the loop serves the large majority of calls — the census shows directly (≥ 85 % of calls every step). The registered consequence of a refuted P1 ("P45's attribution was wrong; stop and re-read") described the loop NOT being taken, which is not what happened, so the decision rule is applied with P1 read as loop-dominant; this amendment is the record that the reading was chosen after the data. P2, P4 and P5 hold as registered and would carry the decision on their own.

## Read (2026-09-19)

`RESULTS-p46.md`: P2 HOLDS (padded 0.173× auto's s/step: 4.22 vs 24.46 s), P4 HOLDS on both fused arms, P5 HOLDS (identical peak), P3 NOT READ (`torch._grouped_mm` is sm_90-only; the 5090 refuses), P1 refuted at the letter / loop-dominant in substance (amendment 1). Decision: the waste guard is the defect → grouped-nf4-gemm `auto` moves to a structural (padded-bytes) guard; tp4 box B re-run on that cut; the position moves from that receipt only.

### Amendment 2 (2026-09-19 ~11:55Z, before the box-A draw) — the re-run extends to the other field-recipe families

The decision rule named **box B** (qwen3, qwen3_5) for the re-run on the new grouped-nf4-gemm cut, and box B's Qwen3 rows are in (`tp4-b-p46cut-4`: e4b fused **6.47 s/step** against 29.3 on the old cut, Unsloth 29.05, internal parity 0.0005). But `lora_delta_grouped` is on the adapter path of **every** family that trains through `enable_fast_train`, so the cut's effect is a per-family question and box B answers it for one family. **Box A (granite, olmoe, gpt-oss) is re-run on the same cut** (`tp4-b-p46cut-A`, RTX 5090, 3 h, ≤ $2.55, `TP4_BOX=A TP4_FAMILIES='granite olmoe gptoss'`; the `qwen3anchor` and `notrun` entries are dropped — the anchor is tp2's fixture and is not what this cut touches, and box B already carries a Qwen3 tie).

Registered predictions for that draw, before it runs:

- **A1**: every family whose e4b arm was VALID in tp4 (2026-09-10/11) is VALID again and **faster** on this cut: granite < 2.853 s/step, olmoe < 4.6867. Refuted if any is slower than its tp4 row by more than its box-to-box variance (tp4 measured ±14 % across hosts, so > 1.14× is a refutation).
- **A2**: the improvement is **smaller** than Qwen3's 4.5×, because the padding-waste guard bites hardest under router skew at 128 experts and these families have 64 (granite) and 64 (olmoe). Registered alternative: any family ≥ 3× → the guard was mis-tuned across the board, not just at Qwen3's shape.
- **A3**: e4b internal parity (fused vs e4b's own dense reference, tp1's rule) holds on every family that produced both arms — |Δ held-out| ≤ 0.05 and median per-step |Δ| ≤ 0.05. **A refuted A3 on any family stops the release**: a faster arm that fails its own parity control is not a position.
- gpt-oss's e4b fused arm stays a refused stub by citation (bare experts, no `ExpertsLoRA`) — recorded, not a finding.

Positions are quoted only from `tp4_reduce.py` over both boxes' receipts, under its own validity rules, as before.

### Amendment 3 (2026-09-19 ~14:20Z, before the box-C draw) — the last two families, and what they test that the others could not

Box A and box B covered granite, olmoe, gpt-oss, qwen3 and qwen3_5 on the 0.32.1 cut (`bench/tp4/RESULTS-tp4-p46cut.md`). **Gemma-4 and Mixtral are the two families left**, and each carries a question the others could not answer:

- **Gemma-4 is the one family whose e4b internal parity FAILS.** tp4's own rows (`tp4-c-4`, N=20, the same fixture) read fused held-out 0.94445 against the dense reference's 1.04273 — **Δ 0.0983**, twice the 0.05 band, which is [#558](https://github.com/pjordanandrsn/experts4bit-qlora/issues/558). Every family measured today passes that control at 0.002 or better. This draw asks whether the kernel change touches it.
- **Mixtral is the one family where Unsloth is faster** (tp4: 4.3369 vs e4b's 12.8975 s/step, ratio 0.336), because e4b's arm runs under expert offload at 5.30 GB against Unsloth's resident 30.28 GB. This draw asks whether the adapter-path change narrows a gap that is bounded by streaming, not by dispatch.

Registered predictions, before the draw:

- **C1 (Gemma-4 speed):** e4b `fused_attn4` < **17.5977** s/step (its tp4 row, same fixture and N). Refuted above 1.14× that, the box-to-box variance tp4 measured.
- **C2 (#558 survives the kernel change) — the one that matters:** Gemma-4's internal parity |Δ held-out| **stays above 0.05**. P47–P51 established that this family's problem is the quantised model itself — sensitivity spanning 159× across expert layers, positional rather than magnitudinal — and the adapter path is not implicated, so a change to the adapter path should not move it. **Registered alternative: it drops below 0.05**, which would mean the per-expert adapter loop *was* implicated after all and #558 closes on this cut. Either way the issue gets its first measurement since the change.
- **C3 (Mixtral stays Unsloth's):** e4b `fused_attn4` < 12.8975 s/step, and the `unsloth/e4b` ratio rises from 0.336 but **stays below 1** — the gap there is expert streaming, not adapter dispatch. Refuted if the ratio crosses 1 (e4b faster), which would say offload was never the binding constraint.
- **C4 (Mixtral parity holds):** its internal parity stays under 0.05 (tp4 read 0.00087).

`tp4-b-p46cut-C`, RTX 5090, 5 h, ≤ $3.45. `TP4_BOX=C` runs gemma4 and mixtral at the field recipe; the ~142 GB of checkpoints is why the guard is 5 h and why the runner's 200 GB disk floor matters. Positions, as always, are quoted only by `tp4_reduce.py` under its own rules, and **a Gemma-4 position is quoted only if C2's alternative fires** — a family failing its own parity control does not get a position whatever its speed.


2026-12-18: infrastructure detail (hosting provider, machine ids) removed from this public copy; the record is kept privately.
