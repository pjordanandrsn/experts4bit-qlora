# SB: do trained per-expert LoRA adapters share a low-dimensional subspace across experts? (a read of existing adapters on CPU; registered before any adapter's values were read)

Registered 2026-12-16 against experts4bit-qlora `575fa66b51db37c50cb33d914ecb0aca41647c27` and grouped-nf4-gemm
`f0f78573e8a8fee5ee3dcced55f00af9b65c24ac` (both `main`).

- **Lane: SB** (shared basis). `git grep -I -i -w SB` on `main` finds only the identifiers `sb` and `sB` in 99 lines of Python,
  none a lane name, and no issue title carries it.
- **Issue: UNKNOWN.** None is filed yet. The maintainer files it; its number replaces this line by amendment.
- **Budget:** Levels 1 and 2 run on a CPU and cost nothing. Level 3 (a training run, below) is **not authorized** by this
  document: it needs an owner line naming a box class and a spend ceiling, and its own amendment, before anything is rented.
- **What was seen before registering:** for each adapter, its file size and sha256, its safetensors header where it has one,
  and its training log or manifest. No tensor value of any adapter was read. The code, its tests and one independent review
  used synthetic factors only.
- **Freeze:** this document is pushed, alone, before any adapter value is read. Its bars are frozen from that push. A change
  after it is a dated amendment in a sibling file.

## The question

e4b trains one LoRA per expert: for expert `e`, `ΔW_e = s · B_e A_e` with rank `r`, every expert's factors independent
(`ExpertsLoRA`, `lora.py` 514-521; `gate_up_lora_A [E, r, hidden]`, `gate_up_lora_B [E, gate_up_out, r]`,
`down_lora_A [E, r, inter]`, `down_lora_B [E, hidden, r]`). Do the experts' subspaces overlap more than independent random
subspaces would: the row spaces of the `A_e` (the input side), and separately the column spaces of the `B_e` (the output
side)?

If they overlap strongly on a side that lives in the hidden space, one shared basis with a small per-expert map could replace
the per-expert factor there (`A_e ≈ C_e A_S`, or `B_e ≈ B_S C_e`). A token's `top_k` experts would then share one `A_S x` (or
one `B_S` after the routed sum), and `C_e A_S` exports back to an ordinary per-expert `r x hidden` factor exactly. If the
subspaces do not overlap beyond chance, the idea is dead, and that is a legitimate, cheap result.

On the adapters read here (OLMoE: E = 64, top-8, hidden H = 2048, `r` = 8), with shared dimension `k`:

- per token, the gate_up `A` work is `8 · 8 · H` per-expert against `k · H + 8 · 8 · k` shared, so compute breaks even at
  `k` ≈ 62 (`64 H / (H + 64)`);
- per layer, the factor holds `E · r · H` numbers per-expert against `k · H + E · r · k` shared, so memory breaks even at
  `k` ≈ 410 (`E r H / (H + E r)`);
- at `k` = 2r = 16, the shared form costs about 0.26 of the per-expert compute and 40,960 numbers instead of 1,048,576.

So the labels read `k` = 2r. No claim is made about quality, speed or any shipped path. Nothing here changes code under
`experts4bit_qlora/`.

## The adapters

### What exists (searched 2026-12-16)

Searched: every e4b checkout and worktree on the owner's Mac, the receipt store, the MoEFactory reproduction workspace and
its repository (which commits no adapters), and the lab NAS's GPU workspace (bounded, read-only).

| id | adapter | model | rank, scope | trained | eligible |
|---|---|---|---|---|---|
| **S3N** | receipt store, run `p224-shake-3`, `fixture-nodq/adapter.safetensors`, 121,656,416 B, sha256 `af236d7f908bb31883e3b49199083d25e12bda1837ecbb1a803b07d39f65fe8a` | OLMoE-1B-7B-0924-Instruct at `7f1c97f4`: E = 64, top-8, H = 2048, I = 1024, 16 MoE layers | r = 8, alpha 16, bf16; experts and attention | `python -m loggetta train` over e4b 0.56.1, torch 2.8.0+cu128 (`bench/p224/p224_run.sh` 210-215): 200 steps x 512 tokens (102,400 tokens) of `tatsu-lab/alpaca` at `dce01c9b`, lr 2e-4 (6 warmup steps, cosine to 2e-5), AdamW, seed 42, fp32 expert absmax, experts resident, grouped_nf4 kernel | yes: **primary** |
| **S3D** | the same run, `fixture-dq`, sha256 `89851c3c44401a47942fdbbcd35faf76072a4b1e08cc98c858d199339e99876b` | the same | the same | the same, double-quantized expert absmax | yes: **primary** |
| **S4N** | run `p224-shake-4`, `fixture-nodq`, sha256 `f69c5befe6e0ecedfdfdbcbcf1275169a0b88a24457f5e5681ea7f7bc2727974` | the same | the same | the same recipe, seed and token stream, a second run | yes: **reproducibility control** |
| **S4D** | run `p224-shake-4`, `fixture-dq`, sha256 `3a7d68fd58b213e8965a1f4adf7c97c302e0e845b5c0027c46de20a72b04dc50` | the same | the same | the same, double-quantized absmax | yes: **reproducibility control** |
| **QA** | lab NAS, `adapter_last.pt` of an Alpaca run on 2026-07-06, 117,461,738 B, sha256 `80cb05096c994a8909e92e8a30bf972288cb56c22ee4ab33df8642e5bda7444b` | OLMoE-1B-7B-0924 (the base model, not Instruct) | r = 8 (58,720,256 expert parameters = 16 · 64 · 8 · 7,168), experts only, 2 bytes per parameter | e4b's `train.py` with expert offload: 150 optimizer steps x grad-accum 4 of Alpaca, sequences up to 192 tokens, lr 2e-4 cosine with warmup; held-out loss 1.3984 to 1.1162 (its log). The e4b tree, torch version and seed are UNKNOWN (the nearest earlier `main` commit is `91f0ccda`, whose `train.py` defaults the seed to 0) | yes: **independent run** |
| | the same run's `adapter_best.pt`, sha256 `f37e120669162ff84197db63376e2d1139e70acdc0b6d9acf21d8eda3f76076a` | | | saved at the same final step, by its log | not a unit: read only to check its tensors equal QA's |
| | the same NAS: `smoke-out` (10 steps), `tb-out-0`, `-1024`, `-2048` (15 steps), `tb-out-oom` (8 steps) | OLMoE-1B-7B-0924 | r = 8 | | no: fewer than 100 steps |
| | the MoEFactory pilot, `r1/adapter.pt` and `r2/adapter.pt` | Qwen3-30B-A3B-Base | r = 1 and 2 | 2 optimizer steps | no: 2 steps |
| | `adapter_REF` and `abba_adapter_*` of runs p224 and p225x | OLMoE and Qwen3 | r = 8 | | no: attention LoRA only, no expert tensors |

S3N and S3D are D0's fixture (`bench/d0/RESULTS-d0.md`: the expert delta's held-out improvement is about 0.33 nats). S3x and
S4x share the recipe, the token stream and the seed, so they are not independent evidence: they measure how much a cell's
label moves from one run of the same recipe to the next. QA is the one independently trained adapter: another base model
variant, trainer path, data packing and residency.

None of these adapters is in this repository, and none is copied into it by this lane.

### Eligibility (applied before reading values; a failure is reported, never worked around)

- **Adapter:** `ExpertsLoRA` tensors (`gate_up_lora_{A,B}`, `down_lora_{A,B}`) for every MoE layer of the model, one tensor
  per slot, with consistent shapes (`gate_up_out` equal to `inter` or `2 · inter`); a training log or manifest naming the
  model and at least **100 optimizer steps**; its sha256 equal to the table's (a mismatch VOIDs the adapter: `run` checks it).
- **Expert, per layer:** counted iff its `gate_up_lora_B` and its `down_lora_B` each have a non-zero element. One counted set
  per layer serves all sides of that layer. On a ΔA side (below), an expert whose ΔA is entirely zero is also left out.
- **Cell:** VOID if fewer than **16** experts are counted, or if any tensor of the layer is not finite (every side of that
  layer, the ΔA sides included).

## The statistics, exactly

Per (adapter, layer, side). Values are upcast from their stored dtype to float64, exactly. For counted expert `e` the factor
is `X_e`, an `r x n` matrix whose rows span the side's subspace in `R^n`:

| side | `X_e` | `n` on OLMoE | the space |
|---|---|---|---|
| `gu_in` | `gate_up_lora_A[e]` | 2048 | hidden (shared by every expert) |
| `gu_out` | `gate_up_lora_B[e]` transposed | 2048 | the expert's own gate and up coordinates |
| `dn_in` | `down_lora_A[e]` | 1024 | the expert's own intermediate coordinates |
| `dn_out` | `down_lora_B[e]` transposed | 2048 | hidden |
| `gu_in_delta`, `dn_in_delta` | `A[e] − A0[e]`, only where the init is reconstructed (below) | 2048, 1024 | as `gu_in`, `dn_in` |

The input side is the row space of `B_e A_e` (the row space of `A_e` when `B_e` has rank `r`); the output side is its column
space. Write `X_e = P_e diag(σ_e) V_e` (thin SVD; `V_e` has orthonormal rows). An expert's numerical rank counts the `σ` above
`1e-6` times its largest.

- **(b) The stacked spectrum, weighted.** The eigenvalues `λ_1 ≥ λ_2 ≥ …` of `Σ_e V_e^T diag(σ_e²) V_e`, the squared singular
  values of the stacked `[X_1; …; X_E]`. The energy captured by the top `k` is `F(k) = Σ_{i≤k} λ_i / Σ_i λ_i`, reported for
  `k` in {r, 2r, 4r, 8r}. It weights experts by their stored factor's size, so it depends on the LoRA gauge
  (`A → G A`, `B → B G⁻¹`).
- **(b′) The stacked spectrum, unweighted:** the same with `σ_e` replaced by 1 on each of the expert's numerically non-zero
  directions. This is pure subspace overlap, invariant to `X_e → G_e X_e` for any invertible `G_e`, and it cannot be hidden
  by a few large experts.
- **(a) Principal angles, every pair of full-rank experts** (descriptive). For `e < f`, the cosines are the singular values of
  `V_e V_f^T`. Reported: the quantiles (0.05 to 1) over pairs of the mean squared cosine (`‖V_e V_f^T‖_F² / r`) and of the
  largest squared cosine, the median of the first and the 95th percentile of the second, each with its null's 0.01, 0.5 and
  0.99 quantiles. A pair sees only its own two subspaces, so (a) has little power against a shared component that is a small
  part of each expert; (b) and (b′) pool all of them, which is why they decide.
- **(c)** The output side is the same computation on the `B` columns (`gu_out`, `dn_out`).
- **Per-expert capture:** with `U` the top-2r eigenvectors of (b), each counted expert's `‖X_e U‖_F² / ‖X_e‖_F²`; reported as
  median, 25th percentile and minimum.

**The nulls, all by seeded simulation:**

- **(b):** each counted expert keeps its own `σ_e` and gets a fresh, independent, uniformly random orthonormal `r`-frame in
  `R^n` (Gaussian `n x r`, QR, signs fixed by `R`'s diagonal): random rank-`r` subspaces of the same dimension that keep how
  energy is split between experts and within each expert. 200 draws; generator
  `torch.Generator().manual_seed(20261216 + 100 · layer + j)`, with `j` the side's index in (`gu_in`, `gu_out`, `dn_in`,
  `dn_out`, `gu_in_delta`, `dn_in_delta`).
- **(b′):** the same with unit weights. It depends only on the experts' ranks and `n`, so it is drawn once per (rank profile,
  `n`): 200 draws, seed `20261216 + 50 + n`.
- **(a):** the analytic mean of the mean squared cosine between independent uniform `r`-subspaces of `R^n` is `r / n`; the
  distributions come from 50 simulated layers of Haar frames (the (b) seed plus 75).

**The label of a cell.** Each of (b) and (b′) gets its own label from `F(2r)` and the 0.99 quantile `q99` of its own null
(torch's linear interpolation): UNTESTED if `q99 > 0.95`; DETECTED if `F(2r) ≥ q99 + 0.05`; else NOT_DETECTED. Then:

- **VOID** under the eligibility rules above.
- **DETECTED** if (b) or (b′) is DETECTED.
- **NOT_DETECTED** if neither is DETECTED, at least one is NOT_DETECTED, and the cell passes the **power check**.
- **UNTESTED** otherwise.
- **The power check:** 20 planted layers. Each counted expert keeps its weights and gets the frame
  `√0.75 · H_e + √0.25 · M_e S` re-orthonormalized, with `H_e` a Haar `r`-frame, `S` one Haar 2r-frame shared by all experts,
  and `M_e` a Haar `r`-frame in `R^2r` (seed: the (b) seed plus 25). A planted layer is detected if (b) or (b′) on it clears the
  cell's own `q99 + 0.05`. The cell passes if more than 10 of the 20 are detected: a quarter of every expert's energy in a
  shared 2r subspace would have shown.
- **USABLE** (a flag on a DETECTED cell) if (b)'s `F(2r) ≥ 0.50` AND the median per-expert capture is at least **0.50**: a
  2r-dimensional basis holds half of the side's pooled energy and half of the typical expert's.
- Also reported: (b)'s and (b′)'s `F` and null median and `q99` at every `k`, the excess `F(2r) − q99`, (b)'s p-value
  `(1 + #{null ≥ F(2r)}) / 201`, the top singular values, the total energy and the planted medians.

**What DETECTED means.** More energy in 2r directions than independent isotropic subspaces would pool. Experts drawn
independently from one anisotropic distribution are DETECTED too, and so are small clusters of experts that share private
subspaces. At these sizes the null's `q99` sits within about 0.002 of its median, so the rule reads, in effect, "0.05 above
the null's centre", and the p-value is `1/201` for almost any real structure: the margin, not the p-value, is the bar.

### The init, and the ΔA sides

`A` starts as normal noise with std `1/r`, and `B` at zero (`lora.py` 514-521). Stored in bf16, an update of the learning
rate's size (2e-4) is below half a unit in the last place for every `|A| ≥ 1/16`, about 62 % of the init's entries, so much of
`A` may never move and its row spaces would then be the init's. Shared structure that training added to `A` would hide under
that noise. Where the init can be reconstructed, `A − A0` removes it.

- **Candidates, tried in this order:** **C1**: `torch.manual_seed(seed)`, then for each MoE layer in order, `normal_(std=1/r)`
  into a fresh bf16 `[E, r, hidden]` tensor, then into a fresh bf16 `[E, r, inter]` tensor: what `ExpertsLoRA.__init__` does
  when the loader builds the layers in order (Level 1 checks it, bit for bit, against the shipped class). **C2**: the same
  drawn in fp32 and cast to bf16 (on the reading host, torch 2.14.1, C2 equals C1 bit for bit, so it adds nothing there).
  The seed: 42 for S3x and S4x (their manifests), 0 for QA (`train.py`'s default at `91f0ccda`, line 116, before the load at
  line 121; QA's own seed is UNKNOWN). How the seed reaches the draw is not assumed: the acceptance test decides.
- **Acceptance:** the first candidate whose Pearson correlation with the trained `A` is at least **0.5** on every `A` tensor
  of every layer (a non-finite correlation fails it). A wrong draw correlates about 0 (about a million elements per tensor).
  If neither is accepted, the ΔA sides are not computed for that adapter, and what needs them is UNTESTED. The trainers ran
  torch 2.8.0 (S3x, S4x) and an UNKNOWN version (QA); if a candidate fails only because torch's normal draw differs between
  versions, one re-ask may register a C3 (C1 under the training torch) by amendment.
- Reported per layer where accepted: the fraction of `A` elements bit-identical to the init, and `‖A − A0‖ / ‖A0‖`.

## Predictions

Each is scored per adapter on its 16 layers. **Rule for one adapter and side:** VOID if every layer is VOID (or the adapter
is missing or VOID); UNTESTED if fewer than **12** layers are testable (DETECTED or NOT_DETECTED); otherwise HELD if the
predicted label holds in at least **75 %** of the testable layers (rounded up), else FALSIFIED. A prediction over several
cells takes the worst of them, in this order: any FALSIFIED, else any VOID, else any UNTESTED, else HELD.

| id | prediction | cells |
|---|---|---|
| **P1** | `dn_out` (down's `B` columns, in the hidden space) is **DETECTED**. | S3N, S3D |
| **P2** | `gu_in` (gate_up's raw `A` rows) is **NOT_DETECTED**: the init dominates it. | S3N, S3D |
| **P3** | `gu_in_delta` (gate_up's `A − A0`) is **DETECTED**. UNTESTED for an adapter whose init is not reconstructed. | S3N, S3D |
| **P4** | `gu_out` and `dn_in`, which live in each expert's own coordinates, are **NOT_DETECTED**. | S3N, S3D, each side |
| **P5** | The labels reproduce run to run on the sides training writes: over the `gu_out` and `dn_out` cells (and the ΔA sides where both inits are reconstructed) testable in both, S3N and S4N give the same label in at least **90 %**, and so do S3D and S4D. Raw `gu_in` and `dn_in` are left out: S3x and S4x share their init, so they would agree by construction. UNTESTED below 24 such cells; VOID if an adapter of the pair is missing or VOID. | S3N~S4N, S3D~S4D |
| **P6** | `dn_out` is **DETECTED** on the independent run. | QA |

Why these directions (a reason, not a bar): an expert's down output and gate_up input are both in the residual stream's
coordinates, which every expert shares, and their gradients come from the same anisotropic hidden states and residual
gradients; Adam's per-coordinate normalization may flatten that anisotropy, which is why P1 and P3 are asked rather than
assumed. Expert intermediate coordinates have no reason to align across experts of a model trained without upcycling (P4).
P2 says the init noise in raw `A` outweighs anything training added there. The null for P5's comparison is drawn with the same
seeds for both adapters of a pair, so null noise cannot by itself make them disagree.

## Outcomes, and what each licenses

For each hidden side, `dn_out` (with P1 and P6) and `gu_in_delta` (with P3 and QA's `gu_in_delta` by P6's rule), the first
rule that applies is the outcome. `verdicts.json` records it.

| # | outcome | when | licence |
|---|---|---|---|
| 1 | **WITHHELD** | P4 or P5 FALSIFIED (both sides); P2 FALSIFIED (the input side only: structure in raw `A` beyond the init's confounds ΔA's reading, and says nothing about `B`) | Nothing. Published at full volume; an amendment must explain it before any pilot. |
| 2 | **PILOT** | the side is USABLE in at least 75 % of at least 12 testable layers in BOTH S3N and S3D, AND it is DETECTED on QA by the prediction rule | A shared-basis training pilot for that side may be **registered** (a new document, with its own owner line and budget). This lane runs no pilot. |
| 3 | **SHARED_NOT_LICENSED** | the side's prediction (P1 or P3) is HELD, rule 2 not met | Structure beyond chance that is too diffuse for a 2r basis, not shared by the typical expert, or not replicated on QA. Reported; nothing licensed. |
| 4 | **NULL_RESULT** | the side is NOT_DETECTED in at least 75 % of at least 12 testable layers in BOTH S3N and S3D (for `gu_in_delta`, both inits reconstructed) | No sharing beyond chance on that side in these adapters, from cells that had the power to see it. Nothing licensed, and no further read of that side on adapters of this training length is proposed. It does not license Level 3. |
| 5 | **NONE** | anything else: mixed labels, UNTESTED or VOID cells, a missing init | Nothing licensed. One re-ask of the affected cells may be registered by amendment, naming what made them UNTESTED or VOID. |

No claim is added to `docs/claims.json` by this document. A row is added, if ever, with its receipt in a receipts pull request.

## Level 1: CPU, the shipped analysis (`bench/shared-basis/sb_analyze.py`, tests in `tests/test_sb_analyze.py`)

The tests import the shipped module from its file and run its functions; the init check runs the shipped `ExpertsLoRA`. They
re-type no formula, and the file has no skip path. Synthetic factors: 20 experts, `r` = 4, `n` = 256, 60 null draws and 10
power draws (the registered 200 and 20 are pinned as constants, not used, to keep the suite fast).

- **L1-a planted:** experts whose factors put 60 % of their energy in one shared 4-dimensional subspace are DETECTED by (b)
  and USABLE (three seeds); planted in `down_lora_B`'s columns, `dn_out` is DETECTED and `gu_in` of the same layer is
  NOT_DETECTED; 16 experts sharing one subspace beside 4 heavy random experts are DETECTED through (b′).
- **L1-b random:** independent Gaussian factors with log-normal per-expert scales (sigma 1), and independent factors with
  steep own spectra (one strong direction each), are NOT_DETECTED in every seeded layer (10 and 5).
- **L1-c the analytic null:** the simulated mean squared cosine of Haar frames is `r / n` within three standard errors.
- **L1-d closed forms:** experts sharing one subspace give `F(r) = 1`; disjoint coordinate blocks with expert weights
  `1 … 24` give `F(r) = 24² / Σw²` and `F(2r) = (24² + 23²) / Σw²`, to 1e-9.
- **L1-e gauge:** `X_e → G_e X_e` leaves (a) and (b′) unchanged to 1e-9.
- **L1-f eligibility, labels and power:** an expert with a zero `B` is not counted; 15 counted experts VOID the cell; a NaN
  VOIDs it; a statistic between its null's median and `q99 + 0.05` is NOT_DETECTED, above it DETECTED, and a null `q99` above
  0.95 is UNTESTED; the combination rule in each case; 64 factor rows in `R^40` fail the power check (UNTESTED), 80 rows in
  `R^256` pass it (NOT_DETECTED).
- **L1-g init:** C1 equals, bit for bit, the `A` tensors that three shipped `ExpertsLoRA` modules draw over CPU-quantized NF4
  stacks built in layer order after `torch.manual_seed(42)`; a trained copy (init plus small noise) is accepted; seed 43 is
  not (correlation below 0.1); one wrong tensor among right ones fails the candidate.
- **L1-h the reducer:** the 12-layer floor, the 75 % share over testable layers only, the worst-of order, each outcome row
  (PILOT, SHARED_NOT_LICENSED, NULL_RESULT, NONE, and WITHHELD by P2, P4 and P5 with P2 reaching only the input side), P6
  required for a pilot, and P5's agreement (both-sided cells only, the 24-cell floor, the raw `A` sides left out).
- **L1-i the reader:** one adapter written as `.safetensors` and as `.pt` reads to the same tensors; attention LoRA keys are
  ignored; a duplicate slot is refused; the output sides have shape `[E, r, n]`.
- **L1-k end to end:** `run` on a written 3-layer adapter (C1 init plus motion; a shared ΔA planted in layer 1's gate_up, a
  shared `B` in layer 2's down; attention keys present) finds the init, labels DETECTED exactly the two planted cells, reports
  the motion, and says the output is not a reading. `run` refuses an unregistered name, a non-empty output directory, and a
  sha256 other than the registered one (VOID).
- **L1-j mutants. Each is applied to a fresh copy of the shipped module and must turn at least one of its listed checks red**
  (a raise counts as red):
  - the output sides read `B` without transposing (L1-a, L1-i);
  - the null keeps the observed frames; the null applies one common rotation to every expert (L1-a);
  - the null flattens each expert's own spectrum (L1-b);
  - the energy uses `σ` instead of `σ²` (L1-d);
  - (b′) uses the raw factor rows, not orthonormal ones (L1-e);
  - the weighted statistic alone labels the cell (L1-a, the heavy-expert case);
  - no power check (L1-f); experts with a zero `B` are counted (L1-f); the threshold reads the null's median (L1-f);
  - UNTESTED layers are counted as testable (L1-h);
  - the init draws down's `A` before gate_up's; the init is accepted on its best tensor (L1-g);
  - ΔA adds the init; ΔA uses the next layer's init (L1-k);
  - the outcome ignores the independent run; P2 withholds nothing (L1-h);
  - P5 counts one-sided cells; P5 without its 24-cell floor; P5 scored on the raw `A` sides (L1-h).
- A Level 1 failure stops the lane.

## Level 2: the read (CPU, no cost)

- `python bench/shared-basis/sb_analyze.py run --fixture S3N=… --fixture S3D=… --fixture S4N=… --fixture S4D=…
  --fixture QA=… --init S3N=42 --init S3D=42 --init S4N=42 --init S4D=42 --init QA=0 --out <empty dir>`, all 16 layers, the
  registered draws, then `reduce` over the five outputs. One process per adapter is allowed; every draw is seeded per
  (layer, side), so the order does not matter. One run.
- `run` checks each adapter's sha256 against the table (a mismatch VOIDs it) and records the torch version, the CPU
  capability, the Python version, the module's sha256, the draws and the command line. `verdicts.json` says whether the five
  outputs form a reading (all five registered, at the registered draws).
- The adapters are read in place; QA is read from a copy whose sha256 is checked on both ends. Before the run, QA's
  `adapter_best.pt` tensors are compared with QA's (reported; either way only QA is a unit).
- The raw outputs go into a receipt directory in a later pull request, with a RESULTS file. Not in this one.

## Level 3: a training run on the target model (registered here as a plan; NOT authorized)

Only if an outcome above is PILOT (to replicate it on the target model before a pilot), or if the owner asks for the question
on Qwen3-30B-A3B. It needs an owner line (box class and ceiling) and an amendment with its harness before any spend.

- **Model and adapter:** Qwen3-30B-A3B (48 MoE layers, E = 128, top-8, hidden 2048, gate_up 1536), `r` = 8, alpha 16, bf16
  adapters (the default), experts only.
- **Trainer:** the one P224's fixture step used (`python -m loggetta train` over e4b, `--fix expert_residency=device --fix
  expert_kernel=grouped_nf4`), its schedule as that trainer plans it (recorded, not chosen here).
- **Data:** `tatsu-lab/alpaca` at `dce01c9b`, text, 8 sequences of 128 tokens per optimizer step, **1,000 steps** (1,024,000
  tokens, ten times S3N's), lr 2e-4, seed 42.
- **Saved:** the adapter at steps 0, 100, 300 and 1,000 (about 0.63 GB each in bf16), so `A0` is exact and the read can follow
  the labels over training.
- **Cost:** the step time is UNKNOWN in this repository. The lane-start brief quoted about 1.07 s per 8 x 128 step on
  Qwen3-30B-A3B from HTG's receipts, which are not here; before an owner line is asked, that figure is read from the receipt
  (or from the run's own first steps on a shakedown). At that rate 1,000 steps are about 18 minutes, plus the model download
  and load. TC1's RTX 5090 sessions cost up to $2.75 each (`bench/h2h-2026-10-02/tc1/README.md`). The ask would be a ceiling
  of $5, as SV1's.

## Stop rules

- No re-run to move a verdict; the draws and seeds are fixed above.
- An adapter whose sha256 differs from the table's is not analysed, and its cells are VOID.
- A change to `sb_analyze.py` after the registration push, before the read, is an amendment with its own Level 1 pass.
- Anything this document did not foresee is a dated amendment in a sibling file, before the read it affects.

## Not in scope

- Any change to `ExpertsLoRA`, the trainer or a kernel; any shared-basis training. Those come only through an outcome above.
- Attention LoRA, routers, and adapters of other models.
- A null that matches the hidden states' anisotropy. Beating the isotropic null is necessary for a shared basis to pay, not
  sufficient; the pilot, if licensed, decides sufficiency.
- Whether a shared, frozen random `A` trains as well as per-expert `A`s. P2's outcome bears on it but does not test it.
