# LIN Amendment 1: the card, the harness as built, and one correction to P2 and P3 (before any run)

This amends `LIN-PREREG.md`. It is pushed alone on `registration/lin` after the registration and before any kit commit is
pushed or any box exists. No data from this lane exists. Each change below follows from reading the kit against the
registration, or from an arithmetic error in the registration's mechanism. None follows from a measurement.

## 1. The card is an H100 NVL

The registration chose an RTX 5090 if the package's footprint estimate leaves at least 10% headroom at r = 16, and an
H100 NVL otherwise.

- **The estimate.** `estimate_qlora_footprint` gives 35.30 GiB (37.90 GB) for Qwen3.6-35B-A3B at r = 16, 2,048 tokens
  per micro-batch, on the trainer's reference kernel. It uses the pinned config fixture.
- **On 32 GiB** that is −10.3% headroom. The estimate prices absmax at fp32, which `train.py` compresses by default;
  corrected, about 33.9 GiB, still −5.9%. Neither figure prices the recompute memory of the 30 linear-attention layers.
- **So the card is an H100 NVL (94 GB) for every box.** Rental machine 34917 stays excluded.

## 2. The harness as built (no change to the trainer's values)

- **In-process trainer.** Each arm runs `experts4bit_qlora.train.main()` in its own process (`bench/lin/lin_measure.py`),
  not the `python -m` entry. This lets the recording install before the trainer starts. Everything recorded comes from
  wrappers that return the real function's value unchanged, or hooks that only read:
  - wrappers on `clip_grad_norm_`, the trainer's loader, `eval_loss`, `encode_alpaca` and `log`;
  - a forward pre-hook and a forward hook on the model, both returning nothing;
  - a post-accumulate-grad hook on every `B`;
  - optimizer step pre- and post-hooks.
  The forward pre-hook synchronizes the device once per step for the step time, the same in every arm.
- **Model revision.** `train.py` has no revision setting. `MODEL` is the snapshot directory fetched once at revision
  `995ad96eacd98c81ed38be0c5b274b04031597b0`. The box checks the snapshot's `config.json` sha256 before any process,
  and then runs offline.
- **Fixed, the same in every arm:** `OUT`, and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, an allocator setting
  that changes no value.
- **Data.** Alpaca has no pinned revision. Each receipt records the sha256 of the encoded training rows and of the
  64 held-out rows.
  - A process whose digests differ from its box's first process is **VOID**.
  - P5 compares across boxes, so it is **UNTESTED** unless all three seeds' digests are equal.

## 3. Correction to the mechanism, and to P2 and P3

The registration says clipping "does not change" AdamW's invariance to the gradient's scale. That holds for one AdamW
step, but the first step with a non-zero learning rate is AdamW's **second** step. The first step had a learning rate
of 0, but it still updated AdamW's moments. With clip factors a₁ and a₂ at steps 1 and 2, and β₁, β₂ as registered, the
step-2 update is, element by element:

  √(1+β₂)/(1+β₁) · (β₁·k·g₁ + g₂) / √(β₂·k²·g₁² + g₂²), with k = a₁/a₂.

- **What cancels.** A common scale on g₁ and g₂ cancels, so `fanin_normal`'s exact c-scaling still drops out.
- **What doesn't.** Where `normal` and `fanin_normal` have different k, the updates differ by more than rounding.
- **The fix:**
  - Each receipt records the pre-clip global norm and the clip factor min(1, 1.0/norm) at steps 1 and 2.
  - P2 and P3 against `fanin_normal` are graded **STRICT**, with their registered bars ([0.99, 1.01]; 2%), only in the
    (seed, rank) cells where the two arms' k agree within 0.1%.
  - Every other cell is **REPORTING**, with both k values shown.
  - Where no cell is gradeable, P2 and P3 are **UNTESTED**.
  - P2u and P3u are unchanged, and P1 is unaffected because it is read before any clipping.
- **The registration's prediction becomes:** HELD in every gradeable cell. Where `normal` clips at steps 1 and 2 with
  k ≠ 1 and `fanin_normal` does not, the reported ratio departs from 1 (P2) and from √(3·d_in)/r (P3), and departs
  further as |k − 1| grows.

## 4. The rule, made definite

- **P1 to P3:** graded per seed × projection (gate/up, down) × rank. A prediction is HELD if every gradeable cell is
  within its bar.
- **P6:** per box and rank, max/min over the three draws of peak memory and median step time.
- **P5:** uses the step-200 held-out loss the trainer computes in its loop. Its r = 16 half compares |Δ| at r = 16 to
  |Δ| at r = 2 separately for each fan-in draw.
- **Process order in a box:** ranks ascending; within a rank, the draw order rotates by seed as registered. The seed is
  read from the run id (`lin-s<seed>-…`).
- **A DIVERGED arm:**
  - Its P4, P5 and P7 entries read DIVERGED.
  - Any P5 comparison that includes it is UNTESTED, so a divergence at r = 2 leaves P5's first half UNTESTED.
  - Its finite P1 to P3 values, all taken before any divergence can occur, stay graded.
  - P6 is unaffected.
- **The box refuses (exit 9)** a lane head that does not hold current `main`, rather than running processes that would
  be VOID.

## 5. Boxes and time

Per-process time is not known. The trainer's reference loop and the linear-attention layers' torch path may be slow, so
the lane first measures it.

- **Pre-flight.** One H100 NVL box, `lin-pre-1`: one process at r = 16, `normal`, `SEED` 0, `STEPS` 20, `EVAL_EVERY` 10.
  It measures load time, step time and eval time. Its numbers are read for no prediction, and its worst case is at
  most 3 USD.
- **The projection.** T = load + 200 × step + 5 × eval per process.
- **Box plan, fixed now:**
  - If 12·T ≤ 5 h: one box per seed, three boxes.
  - Else if 6·T ≤ 5 h: each seed splits into two boxes by rank, {2, 4} and {8, 16}, six boxes. All three draws of a
    rank stay on one box, so P6 is read within a box.
  - Else: the lane stops, and a further amendment is needed before any box.
- **Limits.** Each box's deadline is 1.3 × its projected time, at most 6 h. Its worst case is at most 15 USD by the
  launcher's rails.
