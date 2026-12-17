# LIN: does LoRA's `A` draw change how a Qwen3.6-35B-A3B adapter trains? (registered before any run)

Lane LIN is item 1 of #2242. Its feature is the selectable `A` draw (`init=` / `E4B_LORA_INIT`) added by the same pull
request. This registration is pushed alone on `registration/lin` before any box exists, and it names the arms, the
measurements, the bars and the boxes. The feature's default draw is unchanged byte for byte. This lane moves no default:
whatever it reads, a change of default is a separate decision with its own issue.

## The question

e4b draws each adapter's `A` from N(0, (1/r)²) and sets `B` to 0. A fan-in draw, U(±1/√d_in), is the common alternative.
At Qwen3.6-35B-A3B's widths the two differ in scale by √(3·d_in)/r: 39.2 at r = 2 for gate/up (d_in = 2048) and 19.6
for down (d_in = 512). Does that scale change what training does with the adapter, through clipping, the size of the
update and the held-out loss after a fixed budget, at ranks 2, 4, 8 and 16?

## What exists today (read from source)

- **The draw.** `experts4bit_qlora/lora.py`:
  - `ExpertsLoRA.__init__` calls `init_lora_A_` on `gate_up_lora_A` (`[E, r, hidden]`) and `down_lora_A`
    (`[E, r, intermediate]`), and `B` is zeros.
  - `LoRALinear` (the attention adapters) does the same on `lora_A` (`[r, in]`).
  - `LORA_INITS = ("normal", "fanin_uniform", "fanin_normal")`.
  - `normal` makes exactly the call it always made: `nn.init.normal_(a, std=1/r)`.
- **The trainer.** The box runs the package trainer, `experts4bit_qlora/train.py`, unchanged:
  - **Seed:** `SEED` seeds torch before the model and adapters are built, so each seed draws its own `A`.
  - **Data:** Alpaca (`tatsu-lab/alpaca`) with a response-only loss. Training uses `train[:N_TRAIN]` (2,000 examples), and
    the held-out set is the 64 examples after it (`train.py:510-511`). `eval_loss` is the mean response-only loss over
    those 64.
  - **Optimizer:** `torch.optim.AdamW(lr=LR)` with its default betas (0.9, 0.999), eps 1e-8 and weight decay 0.01.
  - **Schedule:** `get_cosine_schedule_with_warmup` with `max(5, STEPS // 10)` warmup steps (`train.py:587-588`).
  - **Clipping:** `clip_grad_norm_(trainable, 1.0)` (`train.py:719`).
  - **Defaults:** `SEQ` 192, `GRAD_ACCUM` 4, `LR` 2e-4, `R` 8, `ALPHA` 16, `EVAL_EVERY` 50.
- **The model.** `Qwen/Qwen3.6-35B-A3B` at revision `995ad96eacd98c81ed38be0c5b274b04031597b0`, the revision RFM
  Amendment 4 pinned (`bench/rfm/rfm_family.py`): 40 layers, 256 routed experts, top-8, hidden 2048, expert intermediate 512.

## The premise, measured on a CPU before this registration

`ExpertsLoRA` at Qwen3.6's widths (hidden 2048, intermediate 512), with 8 experts, top-2 and 256 tokens. The input,
routing and upstream gradient are the same for every draw. Shown is the RMS of the first backward's dL/dB under
`normal`, divided by the same RMS under each fan-in draw (torch 2.15 CPU):

| r | over `fanin_normal`, gate/up | down | over `fanin_uniform`, gate/up | down | √(3·d_in)/r, gate/up | down |
|---|---|---|---|---|---|---|
| 2 | 39.19 | 19.60 | 37.92 | 19.35 | 39.19 | 19.60 |
| 4 | 19.60 | 9.80 | 19.02 | 9.73 | 19.60 | 9.80 |
| 8 | 9.80 | 4.90 | 9.97 | 4.82 | 9.80 | 4.90 |
| 16 | 4.90 | 2.45 | 4.90 | 2.44 | 4.90 | 2.45 |

- **Against `fanin_normal` the ratio is exact.** Both are normal draws from the same stream, so one `A` is a scalar
  multiple of the other, and dL/dB is linear in `A` while `B` is zero.
- **Against `fanin_uniform` it is within 3.3%** (a different draw). The reported measurement this follows up was 38.75
  and 19.5 at r = 2.

This is the premise, not a result of the lane. The lane asks what the trainer does with it.

## Mechanism the predictions rest on

1. **B's update does not depend on the scale.** While `B` is zero, dL/dB = s·g·(A·x)ᵀ (s = alpha/r) scales with `A`,
   and dL/dA = s·Bᵀ·g·xᵀ = 0. AdamW's update is m̂/(√v̂ + eps). For gradients far above eps that is invariant to scaling
   every gradient by one constant. Clipping scales the whole gradient by one factor, so it does not change that.
   - **Against `fanin_normal`:** `A` is c·A_normal with c = r/√(3·d_in). Every step's `B` gradient is c times
     `normal`'s, so `B`'s updates are the same, and the delta weight ΔW = s·B·A is c times `normal`'s.
   - **Against `fanin_uniform`:** the same holds in distribution, but not element for element.
2. **A learns at a fixed absolute size.** Once `B` moves, dL/dA = s·Bᵀ·g·xᵀ does not depend on `A`'s scale. AdamW
   moves `A` by about `LR` per element under either draw. Relative to `A`, that is 1/c times larger under a fan-in
   draw. So `normal` trains mostly `B` against a nearly fixed random `A`, while a fan-in draw retrains `A` as well.
3. **The schedule's first step is zero.** Warmup starts at a learning rate of 0, so the first optimizer step changes
   nothing. Every update measure below is taken at the **first optimizer step with a non-zero learning rate** (the
   second step under `train.py`'s schedule). The kit's CPU rehearsal confirms this count before any box.

## The arms and the runs

- **Arms:** the draw ∈ {`normal`, `fanin_uniform`, `fanin_normal`} × r ∈ {2, 4, 8, 16} × `SEED` ∈ {0, 1, 2}, which
  is 36 processes. Each is one `python -m experts4bit_qlora.train`.
- **The same in every arm:**
  - `MODEL` and the revision above; `ALPHA = 2·r`, so alpha/r is 2 at every rank, as the recipe's 16/8;
  - `LR` 2e-4, `STEPS` 200, `GRAD_ACCUM` 4, `SEQ` 192, `N_TRAIN` 2000, `EVAL_EVERY` 50;
  - the training path the trainer takes for this model on the box (stated in the kit and identical across arms);
  - only `E4B_LORA_INIT`, `R`, `ALPHA` and `SEED` vary.
  - The draw applies to every adapter the trainer builds: the expert adapters and, since `TRAIN_ATTENTION` defaults to
    1 (`train.py:414`), the attention adapters at the same rank. P1 to P3 are read on the expert adapters.
- **Boxes:** one box per seed, each running the 12 (draw × rank) processes in a fixed order. The order rotates the
  draw within each rank: `normal`, `fanin_uniform`, `fanin_normal` at seed 0; `fanin_uniform`, `fanin_normal`,
  `normal` at seed 1; and so on. That way no draw always runs first on a fresh disk cache.
- **What the kit records, without changing the trainer.** It wraps `clip_grad_norm_` and uses an optimizer step hook:
  - per step: the training loss, the global gradient norm before clipping, whether it clipped, the learning rate and
    the step's wall time;
  - at the first backward: the RMS of every module's `B` gradient, pooled over layers and experts, separately for
    gate/up and down;
  - at the first non-zero-learning-rate step: the RMS of `B`'s update, and ‖ΔW‖_F per module, computed as
    trace((BᵀB)(AAᵀ)) on the r×r products;
  - at the end: ‖A_T − A_0‖_F / ‖A_0‖_F;
  - `eval_loss` at steps 0, 50, 100, 150 and 200, and the peak allocated memory.

## The rule (`bench/lin/lin_reduce.py`)

A run is **VOID** if any of these hold: its receipt is missing; its installed package tree is not the lane head's; the
lane head was not current `main` merged with this branch at launch (AGENTS.md section 10); or its model revision is not
the one above. A run whose training loss becomes NaN is **DIVERGED**, which is a result, not a void. A prediction is
**UNTESTED** where a void leaves fewer than three seeds for an arm.

| | what | bar | kind |
|---|---|---|---|
| P1 | first-backward `B`-gradient RMS, `normal` over `fanin_normal` | √(3·d_in)/r within 1%, per rank, gate/up and down | STRICT |
| P1u | the same, over `fanin_uniform` | within 5% | STRICT |
| P2 | `B`'s update RMS at the first non-zero step, `normal` over `fanin_normal` | within [0.99, 1.01] | STRICT |
| P2u | the same, over `fanin_uniform` | within [0.90, 1.10] | STRICT |
| P3 | ‖ΔW‖_F at that step, `normal` over `fanin_normal` | √(3·d_in)/r within 2% | STRICT |
| P3u | the same, over `fanin_uniform` | within 25% | REPORTING |
| P4 | share of the 200 steps clipped, at r = 2 | `normal` ≥ each fan-in draw | REPORTING |
| P5 | held-out loss at step 200, fan-in draw minus `normal`, as the mean over seeds (Δ) | see below | STRICT |
| P6 | peak memory and median step time across the three draws at one rank | memory within 0.5%, time within 3% | STRICT |
| P7 | ‖A_T − A_0‖/‖A_0‖, fan-in draw over `normal` | reported per rank | REPORTING |

**P5.**
- **Per rank and per fan-in draw:** Δ is DIFFERENT when |Δ| > max(0.01, 3·SE), where SE = √(s_f²/3 + s_n²/3) from the
  three seeds' held-out losses. Otherwise it reads NO DIFFERENCE DETECTED.
- **The prediction:** at r = 2 both fan-in draws read DIFFERENT with Δ > 0 (worse at this learning rate), and |Δ| at
  r = 16 is smaller than at r = 2.
- **FALSIFIED** if either half fails.
- The held-out losses at steps 0 to 150 and the training curves are reported, not graded.

## How each bar was set

- **P1, P2 and P3 against `fanin_normal`:** exact in arithmetic, so they test the mechanism. The bars cover bf16 rounding
  of `A` (relative 2⁻⁸ per element, pooled over 40 × 256 experts) and AdamW's eps, which is far below any `B` gradient
  the CPU premise saw. The CPU premise met 0.1%.
- **The `fanin_uniform` bars:** a different draw. The CPU premise came within 3.3% on 1/40 of one layer, so 5% gives room.
  ΔW mixes a direction change as well, hence 25% and REPORTING.
- **P5's floor of 0.01 nats:** the size of gap earlier lanes treated as a loss difference worth reading (HTG's P5 bar).
  3·SE guards against three seeds being too few to settle smaller gaps.
- **P6:** the arms differ only in `A`'s values, so memory and work are identical. 3% is the self-pair band XMB
  registered ([0.97, 1.03]), wider than RPR's ±0.3%, which held on one box of three.

## Predictions (written before any data)

- **P1, P2, P3:** HELD at every rank.
- **P4:** `normal` clips at least as often as either fan-in draw at r = 2. Its pre-clip norm starts about 30 to 40 times
  larger, since gate/up dominates the pooled norm.
- **P5:** HELD as stated. The reasoning: at `LR` 2e-4, a fan-in draw starts with an effective delta update 39 times
  (gate/up) and 20 times (down) smaller at r = 2, and only 4.9 and 2.4 times smaller at r = 16. Retraining `A` (P7)
  recovers part of that, not all, in 200 steps.
- **P6:** HELD.
- **P7:** the fan-in draws move `A` far more relative to its start: by roughly 1/c in the first steps, less later.

## Consequence, registered now

- **Claim rows.** `e4b.train.lin.init-scale.qwen36.<card>.<date>` for P1 to P3. `e4b.train.lin.init-heldout.qwen36.<card>.<date>`
  for P5, stating the per-rank verdicts, the learning rate and the budget they hold at. No row extends a reading to
  another learning rate, schedule, budget or model.
- **If P5 is FALSIFIED** because the fan-in draws are no worse at r = 2, the scale is not costing quality at this
  budget, and nothing follows here. If they are better, a separate issue may propose another default, with its own
  registration.
- **Decision rule for the pull request.** The feature merges with these results in one pull request whatever they read.
  The default stays `normal`.

## Runs, cost and the guards

- **Card.** An RTX 5090 (32 GB) if the package's footprint estimate (`recipe.estimate_qlora_footprint`, #2225), for r = 16 at the
  settings above, leaves at least 10% headroom. Otherwise an H100 NVL. The choice is an amendment pushed alone before
  any box.
- **Machine.** Rental machine 34917 is excluded: its timing pairs left the band on two boxes (`xmb-5090-1`, `rpr-5090-2`).
- **Cost.** Three boxes, one per seed, about 3 h each. The worst case per box is held at or under 15 USD by the
  launcher's rails, and the run stops at its deadline.
- **Order of work.** The kit is cut on this branch after this commit. Its CPU rehearsal runs the reducer on a tiny
  model: every arm, the step hook's first-non-zero-step count, and a VOID or DIVERGED row. Then a $0 GPU fit check.
  Then the boxes, on the lane head with current `main` merged in right before launch.
- **No other change to the package lands** between the boxes' launch and this pull request's merge (AGENTS.md section 10).
  If one does, the lane runs its spare after `main` is merged in.
