# DRAFT of TC1 amendment 85: the current releases of e4b and Unsloth on one RTX 5090

> **Not registered.** Nothing here binds a run and no box may launch from it. It becomes amendment 85 when the maintainer moves it into `TC1-PREREG.md` with every OPEN item filled.

**The question.** At TC1's field recipe on one RTX 5090, how do the newest releases of e4b and Unsloth compare in GPU time and wall time per step, when each trains the way its own users run it?

**Why now.** TC1's last valid reading is of Unsloth 2026.9.14, in a training loop of ours. Amendments 79 and 80 both read NOT_READ through faults in our own instruments, and both faults fell on Unsloth. In amendment 80's void draws Unsloth 2026.10.8 was the faster and the smaller. Unsloth's current release has features that only its own trainer turns on.

| | |
|---|---|
| Compared | GPU time and wall time per step, each by one rule that reads the same whichever side is ahead |
| Reported, not compared | peak memory, and step 27, where Unsloth takes another kernel path |
| Not claimed | another recipe, model, card, CPU, torch version or release, and a run set in epochs |

Every sentence that quotes the result carries both versions, the torch version and the date.

## How each side trains

| | Unsloth | e4b |
|---|---|---|
| Loop | its own `SFTTrainer`, at its defaults | a plain loop, the documented route for this card and model |
| Padding | none, its default | each micro-batch to its longest row |
| Same for both | the rows and their order, AdamW and its settings, the loss weighted by the step's tokens, gradients clipped at 1.0 | |

- Both train on the same 95,002 tokens in 60 steps. e4b's batches hold 129,460 positions and Unsloth's 95,482. So a ratio per trained token is the ratio per step.
- TC1's older rows weighted each micro-batch alike, did not clip, and ran both sides in one shared loop.
- With `num_train_epochs` Unsloth also packs rows. A fixed number of steps turns that off. It is not measured here.
- Our code adds nothing inside Unsloth's layers, and no trainer callback, because Unsloth turns features off when it finds unknown ones. It picks its expert backend itself, and the receipt must show `grouped_mm`.

## The box

Token `qwen3pos85`: amendment 80's box as amended by 82 and 84, with the changes below.

- **Recipe:** Qwen3-30B-A3B at `ad44e777`, 60 steps, alpaca, seq 2048, micro-batch 2 x accumulation 4, r 16, fp32 matched adapters, `matched:3407`.
- **Arms:** e4b `fused_attn4_m_fd` and Unsloth `ckpt_unsloth_m_fv`, in one environment. All run 60 steps, because Unsloth's choice to record graphs depends on the steps that are left.

| order | arm | profiled steps | use |
|---|---|---|---|
| 1, 2 | e4b, Unsloth (`_prof`) | 28 to 30 | **judged**, GPU time; also the gate |
| 3 to 6 | e4b, Unsloth, Unsloth, e4b | none | **judged**, wall time |
| 7, 8 | Unsloth, e4b (`_prof_d2`) | 28 to 30 | **judged**, GPU time |
| 9, 10 | e4b, Unsloth (`_s27`) | 27 | reported only |
| 11 | Unsloth with `UNSLOTH_GC_KEEP_LAYERS=0` (`_keep0`) | none | reported only |
| 12 | Unsloth in the older rows' shared loop (`_oldloop`) | none | reported only |

- **The arms that time and the arms that profile are separate processes.** No judged second comes from an arm that ran the profiler.
- **Why steps 28, 29 and 30:** they hold the mean work of steps 11 to 60 within 0.2 % on both sides. The steps that earlier amendments profiled, 23 to 25, are 12.5 % lighter.
- **When a draw is repeated:** only for the host. An arm that finished while the host's median load was over 6.0 is set aside and run again, at most twice (`TC1_LOAD_GATE=6.0`, `TC1_LOAD_RETRIES=2`). The last attempt stands. The gate reads the load and never a result, and the report lists every attempt.
- **No draw is repeated for any other reason.** If one of the eight judged draws fails after the gate, the box runs on and reads NOT_READ.
- A failure in arms 9 to 12 changes nothing in the reading.

## The versions

The newest release of each on PyPI on the day of registration. The box starts within 7 days, or a further amendment reads them again. A newer Unsloth before registration means that its launch counts are read again from its source.

| distribution | the kit's pin, newest on 2026-12-24 | at registration |
|---|---|---|
| `experts4bit-qlora` | 0.60.0 (tag commit `2d22a5ba2fef978e969d9cb404265eb9e41e8484`) | OPEN |
| `grouped-nf4-gemm` | 0.52.0 (tag commit `5216f9fb2b9ebf3d0d26c0e5ed2151172e7dad5d`) | OPEN |
| `unsloth` | 2026.12.16, extra `cu130-torch2141` | OPEN |
| `unsloth_zoo` | 2026.12.13 | OPEN |
| `torch` | 2.14.1+cu130 | OPEN |
| `bitsandbytes`, `peft`, `accelerate`, `transformers`, `trl`, `triton`, `datasets`, `torchao` | 0.51.0, 0.22.0, 1.16.0, 5.18.0, 1.20.0, 3.8.0, 4.8.5, 0.18.0 | OPEN |

| wheel | sha256, proven on the box |
|---|---|
| `experts4bit_qlora-0.60.0-py3-none-any.whl` | `d665fbc3552b571413349a752fe437fde1e8d3a1d2d319ee2f173bc596b8b18b` |
| `grouped_nf4_gemm-0.52.0-py3-none-any.whl` | `ae413b1bbcc201c51bcc87a930477ef51f84527f6e1a3a5db989d403afa6db20` |
| `unsloth-2026.12.16-py3-none-any.whl` | `7d963528992447d7ae8c1f0e5480397ac0c9c9ae701d8af115630c5a0e25e5de` |
| `unsloth_zoo-2026.12.13-py3-none-any.whl` | `af170645d342da5f68eae943c431249890690eb8da2db051d49ad6fc3958c403` |

- **The package under test is the published e4b 0.60.0**, built from package tree `44c439136f8c7e92b7671b1b62e7d9bb7cda5476`. The arms install it from PyPI, not from `main`, whose tree on registration day is OPEN. The result speaks of the release and says nothing about later code. The results page lists the package changes since then.
- **torch 2.14.1 on both sides** is what Unsloth's install line picks when no torch is named. TC1's older rows ran on 2.12.1, so a change from them is not all Unsloth's. None of e4b's published readings is on 2.14.1.
- If either side does not run on it, the box ends without a reading. There is no return to 2.12.1.
- The last row of the first table is what pip resolves with it. `torchao` is pinned at install and not checked afterwards.

## What must be on in Unsloth's draws

Each of its judged draws records these four, and is not VALID when one of them is unread or missing:

- **No padding** in any micro-batch.
- **Recorded CUDA graphs**, a feature that needs this torch: `on` or `off` after step 10, whichever Unsloth chose. A longer run may choose otherwise.
- **Kept layers.** It lets as many layers as fit in free memory keep their activations. With graphs off, some layer must be kept after step 10.
- **The decoded-weight cache.** With graphs off, it must have served weights after step 10. A replayed graph never asks it.

## Unsloth's kernel launches

Unsloth decides again before each forward which layers keep their activations (`unsloth/models/_utils.py:15750`, `:15472`). So the expert forwards in a step, **F**, are not fixed. P is layers x accumulation, 48 x 4 = 192. A kept layer runs its experts once a micro-batch and any other layer twice, so F is 384 less the kept layers, summed over the step's micro-batches, and **192 <= F <= 384**. The kept layers are read from the marks that Unsloth's own checkpointing obeys.

With graphs off, and for micro-batches of at most 1,024 positions, a step launches exactly:

| kernel | launches a step | at F = 384 | source, in `unsloth_zoo/temporary_patches/` |
|---|---|---|---|
| `_nf4_grouped_kernel` | 2F + 2P | 1,152 | `moe_nf4_grouped.py:744`, `moe_utils.py:7152-7195` |
| `_grouped_gemm_kernel` | 4F + 4P | 2,304 | `moe_utils.py:7348-7374` |
| `_grouped_wgrad_kernel` | 4P | 768 | `moe_utils.py:1061` |
| `aten::_grouped_mm` | 0 | 0 | |

- **The bars are equalities**, summed over steps 28, 29 and 30. The marks and the profile are independent, so each checks the other.
- **They come from the source only. No run has confirmed them.** On a mismatch this amendment has no answer: the counts are published, no side is named and no ratio is given.
- **With graphs on**, Unsloth's own state is the proof and the launches are only reported. Fewer launches than F = 192 gives, or more than F = 384 gives, mean that the profiler did not see every kernel. Then only the wall time is read.
- The torch op is held to zero only where the profile's list was not cut short.
- **Step 27** holds the one Unsloth micro-batch over 1,024 positions. It is in the wall time and not in the GPU time. Arms 9 and 10 profile it with no bar.
- **The proof covers the profiled steps** of each profiled draw, not every step. A counter in every step would stop Unsloth from recording graphs, so there is none. e4b keeps its own counter, one Python addition a call.
- **The profiler may change Unsloth's run.** Unsloth stops keeping layers when memory outside torch's allocator grows (`_utils.py:14814-14849`), and the profiler uses such memory. If a profiled draw keeps no layer on steps 28 to 30 where both timed draws keep some, only the wall time is read.

## The card and the gate

- **Before install:** power limit at least **575 W**, and a busy median of at least **2700 MHz** in the burn. Otherwise rc 18, a host refusal.
- **Every arm** is judged at 2700 MHz on the clock samples inside steps 2 to 60. Step 1 is left out on both sides, as a precaution: it compiles, and how long that takes on this torch is not known. A REFUSE or UNREAD draw on either side makes the box NOT_READ.
- **The gate** is arms 1 and 2, judged as they are judged at the end, e4b's own fast path included. If either fails, no other arm runs and the box reads NOT_READ.
- **Files:** `card_clock_timed.py` at `b1049675e97001ca06e8ead32c57074d6444cfcfcc10098e067507dd75ea23c4`, `card_clock.py` at `14494c6d045f5840457fb26477c83435f17ecfdf35438a0cfcbd703d6547eba8`, `release_proof.py` at `aff3fc80db8d35bbf94a9aaeed125c9d424cfe93bf16eb0e6868b6f9d03f13e0`.

## The rule

A draw is VALID under amendment 80's rule as amended by 83 and 84, with the bars above. The first that applies is the reading.

1. `NOT_READ`: any box fact fails, the gate fails, or any of the eight judged draws is not VALID.
2. `STATES_DIFFER`: Unsloth's graphs were on in some of its four judged draws and off in others, or changed after step 10. The draws are listed apart and never averaged.
3. `QUALITY_DIFFERS`: the two sides' mean held-out losses at step 60 differ by more than 0.01. No side is named.
4. `WALL_ONLY`: the GPU time can't be read, for one of the two reasons above. The wall time is published alone and no side is named.
5. `READ`: GPU time per profiled step (kernels only) and wall time per step (median of steps 11 to 60) are each judged alone.
   - **UNSTABLE** when the two draws of either side differ by more than 5 % ((higher - lower) / mean).
   - **AHEAD**, with the side, when its median is lower by at least **5 %** ((higher median - lower median) / higher median).
   - **NO DIFFERENCE SHOWN** otherwise. That does not say that the two are equal.

**What two draws can show.** A side's two draws may lie 5 % apart, and beyond that its figure is not used. Two draws show that a side repeats itself on this box. They give no confidence interval, and nothing about other boxes. In amendment 80 the draws lay 0.3 % and 0.4 % apart in wall time and 0.03 % and 0.5 % in GPU time. A gap under 5 % is never claimed, however well the draws agree.

**A headline names a side** only when at least one of the two reads AHEAD, neither is UNSTABLE, and both medians point the same way. Amendment 80 allowed Unsloth 10 % between draws and e4b 5 %. Here both have 5 %.

**Peak memory is reported and never ranked.** Unsloth spends free memory on speed, so its peak partly shows how large the card is. Both peaks are printed with that reason, the kept layers and the graph state. Arm 11 shows Unsloth's peak when it keeps no layer.

## Predictions

None of them sets or moves a bar. The numbers are free on `main` on 2026-12-24.

- **P239:** Unsloth's launches are exactly the ones above in both profiled draws. With graphs on it is untested.
- **P240:** GPU time per step reads Unsloth AHEAD.
- **P241:** wall time per step reads Unsloth AHEAD.

## What gets published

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

## Running it

- **Launch commit:** this amendment's merge. **Run ids:** `tc1-5090-pos85`, then `-r1`, `-r2` and `-r3` for boxes that do not start. Offers that list a lower power limit are left out before renting.
- **One box starts at most.** If it is not read, another attempt needs its own amendment. A box whose gate fails ends rc 0.
- **Exit codes:** pins 78, proofs and install 9, host floors 18, dataset 29.
- **Time and spending limits** for all four ids are in `pos85_manifest_template.json`.
- Once the row is read, its tests assert these pins at the frozen commit.

**Not tested:** an install of these versions, either framework on a card at this torch, Unsloth's launch counts, and its trainer with this kit's hooks. `tests/test_tc1_trainer_arm.py` runs both loops on a tiny model on a CPU, with a stand-in for Unsloth's trainer. `tests/test_tc1_pos85.py` uses amendment 80's receipts with the new fields written in.
