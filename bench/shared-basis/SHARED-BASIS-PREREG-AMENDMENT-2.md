# SB Amendment 2 (2026-12-16): a Qwen3-30B-A3B box whose runs save their init (registered before it starts)

Amends [`SHARED-BASIS-PREREG.md`](SHARED-BASIS-PREREG.md) (registered at `a7c24e7f`) and
[Amendment 1](SHARED-BASIS-PREREG-AMENDMENT-1.md) (`817727f8`). It replaces the registration's Level 3 plan. Written
after the OLMoE read and before any part of this box exists outside this repository.

- **Issue: UNKNOWN.** Not filed yet; the maintainer files it, and its number replaces this line by a later amendment.
- **Budget: none authorized.** A run needs an owner line on the issue naming the box class and a spend ceiling. This
  document's estimate and worst case are below; the ask would be one RTX 5090 and USD 5.
- **What the OLMoE read left open** (`RESULTS-sb-olmoe.md`, on its own branch): down's `B` columns overlap across experts
  beyond chance but short of the 0.05 margin (P1 FALSIFIED), and no init could be reconstructed (P3 UNTESTED). This box
  trains adapters that save their init, so ΔA is exact, and reads them with the registered statistics, unchanged.
- No statistic, null, seed rule, threshold or verdict rule changes.

## The runs

- **Model:** `Qwen/Qwen3-30B-A3B` at `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39` (SV1's and HTG's pin): 48 MoE layers,
  128 experts, top-8, hidden 2048, gate_up 1536, intermediate 768. bf16 compute; its NF4 arena is baked on the box.
- **Pins:**
  - experts4bit-qlora at the launch commit (`tc1_drive.sh` derives it; the box's tripwire checks pip's record of it);
  - grouped-nf4-gemm at `30adb1bfa76f95f9ce4a4c29734b8f36de907eca` (HTG's, e4b CI's), refused otherwise;
  - transformers 5.18.0, bitsandbytes 0.50.2, and the image's torch 2.8.0+cu128.
- **The training path: hybrid training, HTG's, all experts on the GPU.**
  - It is `load_moe_4bit_streaming(..., arena, arena_train=True)`, then `enable_hybrid_train(model, arena,
    placement_manifest(48, 128, 1.0), hot_rows=128)`: every one of the 6,144 expert rows on the hot bus.
  - Gradient checkpointing as `gradient_checkpointing_enable()`. `E4B_HYBRID_TRAIN_GATHER` at its default, `rows`; the
    tripwire asserts it.
  - **Why this path:** it is e4b's one training path with a receipt on this model, this card, this batch shape and these
    pins. HTG's M4 (`bench/htg/receipts/htg-5090-1/receipts/step_R_1.json` and `step_R_2.json`, on `main` since
    `c8a5ca10`) has a median step of
    1.0849 s and 1.0850 s and a training-phase peak of 24,425,264,640 B allocated (22.75 GiB of the card's 32,607 MiB),
    at 8 x 128 tokens, bf16, e4b at `575fa66b` with grouped-nf4-gemm at `30adb1bf`, torch 2.8.0 and transformers
    5.18.0.
  - Its load-and-train code is HTG's harness, which already has a CPU rehearsal; this kit's rehearsal reuses its stand-ins.
  - TC1's records of e4b's fused trainer on this model and card (`bench/h2h-2026-10-02/tc1/README.md`) are at other pins
    and batch shapes.
  - Real text routes less evenly than HTG's random ids, so the peak may sit above 22.75 GiB. It is recorded, not
    predicted.
- **Adapters:** `ExpertsLoRA` at r = 8, alpha 16, experts only. That is 314,572,800 trainable numbers. Nothing else
  trains: the script freezes any other parameter and counts it.
  - **They train in fp32 over bf16 compute,** not in the loader's bf16.
    - **Why:** in bf16, an AdamW step of the learning rate's size rounds away on every `A` entry above about 1/16 in
      size. Training would move only the small entries of each expert's own random init, so `A - A0` would be a
      per-expert rounding mask rather than what training learned.
    - **Evidence:** the OLMoE fixtures, trained in bf16, kept 71 % of `A` bit-identical between two runs of one
      recipe. A simulation of this schedule, in an independent review of this kit, kept 62 % to 74 % of `A`
      unchanged, with the bf16 motion pointing 0.42 to 0.60 (cosine) along the fp32 motion.
    - **Supported:** the hybrid path computes the delta in the adapters' dtype and casts it back
      (`engines/batched.py`, `_lora_delta_padded`: fp32 adapters over bf16 compute is the shipped configuration). The
      seam reads the four tensors off the module at every call, so `sb_train.py` replaces them with fp32 copies
      before drawing the init.
    - **Cost:** about 2.4 GiB more GPU memory (fp32 parameters, gradients and AdamW state). That puts the expected
      peak near 25 GiB, against HTG's 22.75 GiB in bf16. Not predicted; recorded.
    - **Comparison:** the OLMoE adapters were bf16, so the two reads are of different recipes. This one reads what
      the gradient moves.
- **The init:** `sb_train.py` draws it from the run's seed, so the run defines it: `A` normal with std 1/r, `B` zero,
  module by module in model order. It is saved, not reconstructed.
- **The text:**
  - **Builder:** `bench/tp4/tp4_alpaca.py`, which `tc1_drive.sh` stages for every run. Its source is
    `unsloth/alpaca-cleaned` at revision `0fe581eb`, file sha256 `bd844b82…`; it refuses another file.
  - **Pin:** its output `ds_alpaca.json` must hash to `5324987afa4042556953026289e8dbdbe8a936b32832ed9e603b9192b706a2fb`,
    TC1's registered value, or the box stops (33).
  - **Rows:** the training text is every row of that source in tp4's shuffled order (seed 3407) except tp4's 48 held-out
    rows. Each row is rendered with the Unsloth notebooks' Alpaca prompt (`bench/tc1/tc1_arm.py`'s `ALPACA_PROMPT`)
    with EOS after it, concatenated, and cut into rows of 128 tokens.
  - **Split:** run Q1 reads rows 0 to 7,999 and Q2 rows 8,000 to 15,999, so the two runs see disjoint text, 8 rows per
    step. Each receipt records the token stream's sha256.
- **Two runs:** Q1 with seed 42, Q2 with seed 43. Each runs 1,000 optimizer steps (1,024,000 tokens, ten times the OLMoE
  fixtures'):
  - optimizer `torch.optim.AdamW`;
  - lr 2e-4 after a 30-step linear warmup, then cosine to 2e-5 at step 1,000;
  - weight decay 0.001 (TC1's), gradient-norm clip 1.0;
  - full-sequence loss.
- **Snapshots:**
  - **When:** Q1 after steps 0 (before any update), 100, 300 and 1,000; Q2 after steps 0 and 1,000.
  - **What:** every expert LoRA tensor in its fp32, as safetensors keyed by module name.
  - **Size:** 1,258,291,200 B of tensor data each (48 x 128 x 8 x (2,048 + 1,536 + 768 + 2,048) = 314,572,800 numbers,
    4 B each). The six together are 7.55 GB.
  - **Where:** outside the directory the driver copies back, deleted when the box finishes. They are never fetched;
    their sha256 are in the run's receipt (`sb-train/1`) and its snapshot list.

## The read, on the box

- **Code:** the pinned bytes below. The tripwire refuses any other bytes of the two Python files.

  | file | sha256 |
  |---|---|
  | `bench/shared-basis/sb_analyze.py` | `63d4904706d69a56d08ed40625aff9b4253120652130d6360e6b80c08c2033e6` |
  | `bench/shared-basis/sb_train.py` | `cb017f7be97e0957fe44629e4a810311a4c242e943226b63a7d1d7a73398f315` |
  | `bench/shared-basis/sb_run.sh` | `265491bec08318d2975070f7e7fe7d754d5a2d7af5e8aecc76eab2f68388c42c` |

  `sb_analyze.py` changes from `817727f8` only in what it reads and how it reduces:
  - a reader that seeks to the tensors it needs, and a layer and side filter;
  - the init from the run's own step-0 snapshot;
  - fragments of one reading merged;
  - the Qwen reducer.

  The per-cell evaluation is textually unchanged, and on the OLMoE outputs this file's `reduce` writes the committed
  `verdicts.json` byte for byte.
- **Layers:** every third MoE layer, 0, 3, …, 45. That is 16 layers, so the registered 16-layer rules apply unchanged.
  The reason is cost: one cell at Qwen's size took about 41 s on one core on synthetic factors.
- **Readings:**
  - `Q1_early` (Q1 after step 100), `Q1_mid` (after 300), `Q1` (after 1,000) and `Q2` (Q2 after 1,000).
  - `Q1` and `Q2` read all six sides. `Q1_early` and `Q1_mid` read `dn_out`, `gu_in_delta` and `dn_in_delta`.
  - ΔA is `A` minus the same run's step-0 snapshot, exactly (both fp32).
- **The init is accepted** if the step-0 snapshot holds every layer read, in the trained shapes, with every `B` zero and
  every `A` finite, and its sha256 is the one the run recorded. Otherwise the ΔA sides are not computed, and what needs
  them is UNTESTED.
- **Unchanged:** the statistics, nulls, seeds (keyed on the layer's index in the model), labels, power check and USABLE
  of the registration and Amendment 1.
- **Binding:**
  - Each process checks its snapshot's sha256 against the run's record; a mismatch VOIDs the fragment.
  - Fragments merge only if they agree on what was read and how, and hold no layer twice.
- **Processes:**
  - 8 per `Q1` and `Q2` reading (two layers each), and 4 per `Q1_early` and `Q1_mid` reading (four layers each), each
    single-threaded.
  - Q1's 16 start when Q1 has trained, and run at lower priority beside Q2's training. Q2's 8 start when Q2 has trained.
- **A reading** (`reading` true in `verdicts.json`) requires all of:
  - the four outputs, each with all 16 layers and its registered sides;
  - each bound to its run's recorded snapshot and init: `Q1_early`, `Q1_mid` and `Q1` share one init file's sha256,
    and `Q2`'s is another;
  - the registered draws (200, 50 and 20) and steps (100, 300, 1,000, 1,000);
  - all written under one environment by the same `sb_analyze.py` that reduces them.

## Predictions, restated for Qwen

The statistics, bars and verdict rules are the registration's. **Rule for one reading and side:**
- VOID if every layer is VOID or the reading is missing;
- UNTESTED if fewer than **12** layers are testable;
- otherwise HELD if the predicted label holds in at least **75 %** of the testable layers (rounded up), else FALSIFIED.

A prediction over several cells takes the worst, in the order FALSIFIED, VOID, UNTESTED, HELD.

| id | prediction | cells |
|---|---|---|
| **P1** | `dn_out` (down's `B` columns) is **DETECTED**. | Q1 |
| **P2** | `gu_in` (gate_up's raw `A` rows) is **NOT_DETECTED**. | Q1 |
| **P3** | `gu_in_delta` (gate_up's `A` minus its init) is **DETECTED**. UNTESTED only if Q1's step-0 snapshot is not accepted. | Q1 |
| **P4** | `gu_out` and `dn_in` are **NOT_DETECTED**. | Q1, each side |
| **P5** | Q1's and Q2's labels agree in at least **90 %** of the `gu_out`, `dn_out`, `gu_in_delta` and `dn_in_delta` cells testable in both. UNTESTED below 24 such cells; VOID if a reading is missing. The runs differ in seed and text, so this asks more than the OLMoE P5 did (one recipe run twice). | Q1~Q2 |
| **P6** | `dn_out` is **DETECTED** on the second run. | Q2 |

**The trajectory: descriptive, with no bar.** For `dn_out`, `gu_in_delta` and `dn_in_delta` after steps 100, 300 and
1,000 of Q1, `verdicts.json` reports:
- the label counts;
- the medians (0.5 quantiles, interpolated) over the 16 layers of `F(2r)`, of both excesses and of the median
  per-expert capture;
- for the ΔA sides, the median relative motion of `A` and the median share of its entries left unchanged.

No direction is predicted: the OLMoE read gives no basis for one. It licenses nothing.

Why these directions: as registered. The OLMoE read found down's overlap real but under the margin after 102,400
tokens, and larger on its more heavily trained adapter. This box asks again after 1,024,000 tokens, with the init in
hand.

## Outcomes, with Qwen's roles

For `dn_out` (with P1 and P6) and for `gu_in_delta` (with P3, and Q2's `gu_in_delta` by P6's rule), the first rule that
applies is the outcome. `verdicts.json` records it.

| # | outcome | when | licence |
|---|---|---|---|
| 1 | **WITHHELD** | P4 or P5 FALSIFIED (both sides); P2 FALSIFIED (the input side only) | Nothing. Published at full volume; an amendment must explain it before any pilot. |
| 2 | **PILOT** | the side is USABLE in at least 75 % of at least 12 testable layers of Q1, it is DETECTED on Q2 by the prediction rule, and P4 and P5 are HELD | A shared-basis training pilot for that side may be **registered** (a new document, with its own owner line and budget). This box runs no pilot. |
| 3 | **SHARED_NOT_LICENSED** | the side's prediction (P1 or P3) is HELD, rule 2 not met | Overlap beyond chance that is too diffuse, not the typical expert's, or not replicated on Q2. Reported; nothing licensed. |
| 4 | **NULL_RESULT** | the side is NOT_DETECTED in at least 75 % of at least 12 testable layers on BOTH Q1 and Q2 (for `gu_in_delta`, both inits accepted) | No overlap clearing the registered margin on that side, in two runs, from cells with the power to see it. Nothing licensed. |
| 5 | **NONE** | anything else | Nothing licensed. One re-ask of the affected cells may be registered by amendment, naming the cause. |

No claim is added to `docs/claims.json` by this document.

## The box

- **The kit:**
  - `bench/shared-basis/sb_run.sh`, started by `bench/tc1/tc1_drive.sh` as its `TC1_RUNNER`;
  - `sb_train.py` and the extended `sb_analyze.py`;
  - `sb_manifest_template.json`. Its command carries no `E4B_SHA`; it declares `lane_record.min_disk_gb` and the worst
    case; its `work_id` is the issue, to be filled.
- **Exit codes:**
  - 0, a reading's four outputs and a verdict;
  - 9: a grouped-nf4-gemm commit other than the pin, a staged file other than its pinned bytes, a torch other than
    the image's 2.8.0+cu128, the install or the tripwire;
  - 13: the free-disk floor, the launcher's host code for a disk fault;
  - 18: the CPU floor (below), the launcher's host-floor code;
  - 10: the model fetch; 31: the bake; 33: the dataset; 34: run Q1 failing (nothing to read);
  - 11: incomplete (run Q2 failing, an analysis process failing, or fewer than four readings);
  - 35: no verdict.

  0 means every process succeeded and the reducer wrote a verdict. Whether that verdict is a reading is its own
  `reading` field, read by the results. The driver passes 9, 13 and 18 through and reports the others as 26.
- **The free-disk floor: 130 GB.** That covers the model (57 GB, HTG's fetch), the arena (16.3 GB), the six snapshots
  (7.55 GB), the install and headroom. A box under it is refused before anything is installed.
- **The CPU floor: 12 usable CPUs** (`nproc`, or a cgroup quota below it). The read is about 160 single-core minutes
  in 24 processes. A box with fewer CPUs would run into the deadline, so it is refused before anything is installed.
  The launcher's manifest has no CPU field.
- **Timeouts follow the deadline.** Each process's alarm is its own cap (3,600 s for a training run, 10,800 s for an
  analysis process) or the launcher's deadline less 15 minutes, whichever comes first, so the merge, the reducer and
  `finish` always run.
- **Fetched back:** `receipts/`, `reading/`, `frag/`, `logs/`, `summary.txt`, `forensics.txt`, `versions.txt` and
  `data/ds_alpaca.json`. Never the snapshots, the arena or the model.
- **Expected time on the box: about 75 minutes.**
  - Install and tripwire, about 2 minutes; the dataset, about 1; the model fetch, about 9 (HTG's took 9); the bake,
    about 1.5.
  - Each run about 22 minutes: 1,000 steps at about 1.1 s plus load and snapshots. Real text may be slower than HTG's
    random ids.
  - Q2's eight analysis processes after Q2, about 15 minutes: two layers x six sides each, 40 to 60 s per cell on one
    core. The analysis as a whole is about 160 core-minutes at this Mac's speed.
  - **Recorded, not comparable:** Q2's step times are taken while Q1's analysis runs beside it at lower priority, so
    they are not comparable with Q1's or HTG's.
  - **Expected in the driver's heartbeat:** during the analysis tail, the GPU is idle and the summary can stand still
    for longer than its 900 s stall notice. The driver only reports that.
- **Cost:**
  - **Worst case: USD 4.60.** That is the deadline's 3.0 h at the manifest's USD 1.00/h cap, plus 80 GB of downloads at
    USD 0.02/GB.
  - **Expected: about USD 1.5** (about 1.5 h billed). HTG's box cost USD 0.473 for a run of about 20 minutes.
  - **The ask:** one RTX 5090 and USD 5, as SV1's and HTG's.
- **Level 1:**
  - `tests/test_sb_analyze.py` covers this amendment's paths: the seeking reader, the init from a file, fragments and
    merge, and the Qwen reducer and its reading. It adds nine mutants, 36 in all, each caught.
  - `tests/test_sb_box_smoke.py` runs `sb_run.sh` itself in a sandbox. The rehearsal uses `tp4_alpaca.py`'s real build,
    real training steps on transformers' tiny `Qwen3MoeForCausalLM` (48 layers, 128 experts, top-8) under the shipped
    `enable_hybrid_train`, real snapshots, and the real `sb_analyze.py` in 24 processes, merged and reduced.
  - It rehearses every exit code above, and the alarms' arithmetic against a deadline.
  - Its staged script runs 6 steps where the box runs 1,000, so its verdict is not a reading. A test shows the steps are
    the only reason.
  - Not reached: a GPU, the real loader, tier, arena, kernels and tokenizer, and `tc1_drive.sh` itself.

## Stop rules

- No re-run to move a verdict. A box that ends without a reading licenses nothing; one re-run of the same kit may be
  registered by amendment, naming the cause.
- A change to `sb_analyze.py`, `sb_train.py` or `sb_run.sh` after this amendment is pushed is a new amendment, with
  its own pins and Level 1 pass.
