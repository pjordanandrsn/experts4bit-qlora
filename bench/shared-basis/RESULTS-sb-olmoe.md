# SB read: `sb-olmoe-cpu-1` (five OLMoE expert adapters, on a CPU)

Registered in [`SHARED-BASIS-PREREG.md`](SHARED-BASIS-PREREG.md) with [Amendment 1](SHARED-BASIS-PREREG-AMENDMENT-1.md).
The registration was pushed before any adapter value was read. Amendment 1 was pushed before any output of this read was
opened. The question: do the experts' LoRA factors share a low-dimensional subspace beyond what independent random
subspaces would?

**No usable shared basis, and no licence.** On the side where training writes into the hidden space (`dn_out`, down's `B`
columns), the overlap is real: every layer of every adapter beats its null at the smallest p the 200 draws can give,
1/201. But it is small:
- The best 16-direction basis (`k` = 2r) holds at most 0.239 of the pooled energy.
- The median expert keeps at most 0.223 of its own energy there.
- Even 64 directions hold at most 0.51.

On the two primaries the excess over the null mostly falls short of the registered 0.05 margin, so **P1 is FALSIFIED**
and the side's outcome is NULL_RESULT. **P3 is UNTESTED**: no adapter's init could be reconstructed, so the learned part
of `A` could not be separated from its random start.

**The read.**
- Five adapters (the registration's table): S3N and S3D, D0's fixture pair; S4N and S4D, a second run of the same recipe;
  QA, an independently trained OLMoE adapter. All are OLMoE (64 experts, top-8, 16 MoE layers), r = 8, bf16. Each was
  read in place and matched its registered sha256.
- `bench/shared-basis/sb_analyze.py` at `530edd47` (sha256 `db4ab753…`, the registered run module), one process per
  adapter, the registered draws (200, 50 and 20). The verdicts were reduced by `sb_analyze.py reduce` at `817727f8`
  (Amendment 1).
- One CPU, torch 2.14.1, CPU capability DEFAULT, Python 3.14.8, on 2026-12-16. Each adapter took about 790 s.
- **USD 0.** No box was rented.

Receipts: [`receipts/sb-olmoe-cpu-1/`](receipts/sb-olmoe-cpu-1/README.md).

## The predictions

| id | prediction | cells | measured | verdict |
|---|---|---|---|---|
| P1 | `dn_out` is DETECTED | S3N, S3D | DETECTED in 1 of 16 layers (S3N) and 2 of 16 (S3D); all 32 cells had power | **FALSIFIED** |
| P2 | raw `gu_in` is NOT_DETECTED | S3N, S3D | NOT_DETECTED in 16 of 16 on both | HELD |
| P3 | `gu_in_delta` is DETECTED | S3N, S3D | no init reconstructed: C1 and C2 correlate −0.0021 (S3N) and −0.0022 (S3D) with the trained `A` | **UNTESTED** |
| P4 | `gu_out` and `dn_in` are NOT_DETECTED | S3N, S3D, each side | NOT_DETECTED in 16 of 16, all four cells | HELD |
| P5 | labels agree run to run, at least 90 % | S3N~S4N, S3D~S4D | 32 of 32 cells on each pair (`gu_out`, `dn_out`) | HELD |
| P6 | `dn_out` is DETECTED on the independent run | QA | DETECTED in 16 of 16 | HELD |

**Outcomes** (Amendment 1's rules, in order):
- **`dn_out`: NULL_RESULT** (rule 4): NOT_DETECTED in 15 of 16 (S3N) and 14 of 16 (S3D) layers.
- **`gu_in_delta`: NONE** (rule 5): P3 UNTESTED.
- **No licence is granted.**

All 64 experts were counted in every layer of every adapter, and every cell passed the power check.

## `dn_out`: real, small, and short of the margin

The excess is `F(2r)` minus the null's 0.99 quantile. That quantile sits about 0.001 above the null's median, so the
excess is the distance from chance. Ranges are over the 16 layers.

| adapter | excess, (b) weighted | excess, (b′) unweighted | `F(2r)` | median per-expert capture at 2r | pairwise mean cos², as a multiple of `r / n` | labels |
|---|---|---|---|---|---|---|
| S3N | +0.033 to +0.078 | +0.029 to +0.076 | 0.115 to 0.179 | at most 0.135 | 1.49 to 3.28 | 1 DETECTED, 15 NOT |
| S3D | +0.033 to +0.079 | +0.028 to +0.076 | 0.115 to 0.180 | at most 0.142 | 1.48 to 3.33 | 2 DETECTED, 14 NOT |
| S4N | +0.034 to +0.078 | +0.029 to +0.076 | 0.115 to 0.179 | at most 0.143 | 1.48 to 3.28 | 1 DETECTED, 15 NOT |
| S4D | +0.033 to +0.078 | +0.028 to +0.076 | 0.115 to 0.178 | at most 0.145 | 1.48 to 3.29 | 2 DETECTED, 14 NOT |
| QA | +0.065 to +0.127 | +0.055 to +0.107 | 0.159 to 0.239 | at most 0.223 | 1.79 to 5.07 | 16 DETECTED |

- On the primaries the excess sits between +0.03 and +0.05 in 14 or 15 layers. It clears the registered margin only in
  the last layers (15 on S3N; 14 and 15 on S3D), which are also the most shared.
- The p-value is 1/201 in every one of these 80 cells, the smallest the draws can show.
- So the registered outcome's sentence, "no sharing beyond chance on that side", overstates this read. The data show
  sharing beyond chance that is smaller than the registered bar. The bar, not the p-value, decides, and it stands.
- QA clears the margin in every layer. It was trained by another recipe: 150 optimizer steps of 4 micro-batches each,
  on the base model, experts only. Its token count is not in its log.
- No `dn_out` cell is USABLE anywhere: `F(2r)` never reaches 0.50 and the median capture never reaches 0.50.

## The other sides

- **Raw `gu_in` is the init.** Its `F(2r)` is 0.066 on all five adapters, which is the null's own value. Its pairwise
  overlap is 0.98 to 1.00 of `r / n`.
- **`gu_out` and `dn_in`** (each expert's own coordinates) sit at their nulls on every adapter: excess between −0.002
  and +0.000.
- **The ΔA sides were not computed.** Neither registered candidate reproduces any adapter's initial `A`: correlations
  −0.0021 and −0.0022 (S3x and S4x, seed 42) and −0.0035 (QA, seed 0). A correlation near zero means the draw itself is
  not the one training started from; it says nothing about how far `A` moved. Why the draw differs is UNKNOWN. The
  P224 fixtures were built by Loggetta over e4b 0.56.1 on a GPU host; the RNG state or device at the init, or torch
  2.8's draw, may differ from the candidates.

## Also recorded, with no bar (not registered)

S3N and S4N share their seed, data order and init, so the share of `A` entries that came out bit-identical bounds how
much `A` moved in either run (`descriptive/a_identity_S3N_S4N.json`):
- **`A`:** 70.7 % (`gate_up_lora_A`) and 71.1 % (`down_lora_A`) of entries are bit-identical; the tensors differ by
  0.31 % relative.
- **`B`:** 1.0 % of entries are bit-identical; the tensors differ by 23 % to 25 %.

This fits `A` staying near its random start in bf16, which is why raw `A` reads as pure null (P2). The labels still
reproduce (P5) despite the large run-to-run difference in `B`. QA's `adapter_best.pt` holds the same tensors as its
`adapter_last.pt` (`descriptive/qa_best_vs_last.json`).

## What it licenses

Nothing. By Amendment 1, `dn_out` is NULL_RESULT and `gu_in_delta` is NONE. No shared-basis pilot is registered on this
read, and no claim is added to `docs/claims.json`. The registration's Level 3 plan (a Qwen3-30B-A3B training run that
saves its init) is not licensed by this read. It would answer P3 and needs its own amendment and owner line.

## What it does not show

- **One model family, lightly trained.** S3x and S4x saw 102,400 tokens (200 steps). The larger overlap on QA says only
  that the recipe or the training length matters; this read does not separate the two.
- **Whether training's change to `A` is shared.** P3 is UNTESTED.
- **A null that matches the hidden states' anisotropy.** Experts drawn independently from one anisotropic distribution
  would also beat this null; the `dn_out` excess may be no more than that.
- **Quality.** Nothing here trains with a shared basis or measures a loss.
- **The adapters themselves are not public.** The five per-adapter outputs are here with their command lines' paths
  redacted, and the verdict reduces from them byte for byte. The adapter bytes are in the receipt store and on the
  lab NAS, by sha256.
