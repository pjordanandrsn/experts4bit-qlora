# DRAFT of TC1 amendment 85: the current releases of e4b and Unsloth on one RTX 5090

> **Not registered.** Nothing here binds a run and no box may launch from it. It becomes amendment 85 when the maintainer moves it into `TC1-PREREG.md` with every OPEN item filled.

**The question.** At TC1's field recipe on one RTX 5090, how do the newest releases of e4b and Unsloth compare in GPU time and wall time per step?

**Why now.** TC1's last valid reading is of Unsloth 2026.9.14. Amendments 79 and 80 both read NOT_READ through faults in our own instruments, and both faults fell on Unsloth. In amendment 80's void draws Unsloth 2026.10.8 was the faster and the smaller.

| | |
|---|---|
| Compared | GPU time and wall time per step, each by one rule that reads the same whichever side is ahead |
| Reported, not compared | peak memory, and the steps on Unsloth's other kernel path |
| Not claimed | another recipe, model, card, CPU, torch version or release |

Every sentence that quotes the result carries both versions and the date.

## The box

Token `qwen3pos85`: amendment 80's box as amended by 82 and 84, with the changes below.

- **Recipe:** Qwen3-30B-A3B at `ad44e777`, 60 steps, alpaca, seq 2048, micro-batch 2 x accumulation 4, r 16, fp32 matched adapters, `matched:3407`.
- **Arms:** e4b `fused_attn4_m_fd` and Unsloth `ckpt_unsloth_m_fv`, in one environment, each at its release's defaults for this recipe.
- `TC1_LOAD_GATE=6.0`, `TC1_LOAD_RETRIES=2`.

| order | arm | steps | profiled | use |
|---|---|---|---|---|
| 1, 2 | e4b, Unsloth (`_gate`) | 28 | 23 to 25 | the gate |
| 3 to 6 | e4b, Unsloth, Unsloth, e4b | 60 | 23 to 25 | **judged** |
| 7, 8 | e4b, Unsloth (`_s22`) | 22 | 22 | reported only |
| 9 | Unsloth with `UNSLOTH_GC_KEEP_LAYERS=0` (`_keep0`) | 60 | 23 to 25 | reported only |

A failure in arms 7 to 9 changes nothing in the reading.

## The versions

The newest release of each on PyPI on the day of registration. The box starts within 7 days, or a further amendment reads them again. A newer Unsloth before registration means that its launch counts are read again from its source.

| distribution | the kit's pin, newest on 2026-12-24 | at registration |
|---|---|---|
| `experts4bit-qlora` | 0.60.0 (tag commit `2d22a5ba2fef978e969d9cb404265eb9e41e8484`) | OPEN |
| `grouped-nf4-gemm` | 0.52.0 (tag commit `5216f9fb2b9ebf3d0d26c0e5ed2151172e7dad5d`) | OPEN |
| `unsloth` | 2026.12.16 | OPEN |
| `unsloth_zoo` | 2026.12.13 | OPEN |
| `torch` | 2.12.1+cu130 | 2.12.1+cu130 |
| `bitsandbytes`, `peft`, `accelerate`, `transformers`, `trl`, `triton`, `torchao` | 0.51.0, 0.22.0, 1.16.0, 5.18.0, 1.20.0, 3.7.1, 0.18.0 | OPEN |

| wheel | sha256, proven on the box |
|---|---|
| `experts4bit_qlora-0.60.0-py3-none-any.whl` | `d665fbc3552b571413349a752fe437fde1e8d3a1d2d319ee2f173bc596b8b18b` |
| `grouped_nf4_gemm-0.52.0-py3-none-any.whl` | `ae413b1bbcc201c51bcc87a930477ef51f84527f6e1a3a5db989d403afa6db20` |
| `unsloth-2026.12.16-py3-none-any.whl` | `7d963528992447d7ae8c1f0e5480397ac0c9c9ae701d8af115630c5a0e25e5de` |
| `unsloth_zoo-2026.12.13-py3-none-any.whl` | `af170645d342da5f68eae943c431249890690eb8da2db051d49ad6fc3958c403` |

- The last row of the first table is what pip resolves for these releases with this torch. `torchao` is pinned at install and not checked afterwards.
- Unsloth's install line with no torch named picks torch 2.14.1 on 2026-12-24 (OPEN at registration). The results page states it beside 2.12.1.

## Unsloth's kernel launches

This release lets as many layers as fit in free memory keep their activations, and decides again before each forward (`unsloth/models/_utils.py:15750`, `:15472`). So the expert forwards in a step, **F**, are not fixed: our arm counts them. P is layers x accumulation, 48 x 4 = 192. **192 <= F <= 384**, and 384 - F layer-forwards were kept. For micro-batches of at most 1,024 token slots, padding included, a step launches exactly:

| kernel | launches a step | at F = 384 | source, in `unsloth_zoo/temporary_patches/` |
|---|---|---|---|
| `_nf4_grouped_kernel` | 2F + 2P | 1,152 | `moe_nf4_grouped.py:744`, `moe_utils.py:7152-7195` |
| `_grouped_gemm_kernel` | 4F + 4P | 2,304 | `moe_utils.py:7348-7374` |
| `_grouped_wgrad_kernel` | 4P | 768 | `moe_utils.py:1061` |
| `aten::_grouped_mm` | 0 | 0 | |

- **The bars are equalities**, summed over steps 23, 24 and 25, with F as counted at each step.
- **They come from the source only. No run has confirmed them.** On a mismatch this amendment has no answer: both sets of counts are published, no side is named and no ratio is given.
- F and the kept layers are reported for every arm. A different F in two draws is not void.
- **11 of the 60 steps** hold a micro-batch over 1,024 slots (6, 18, 22, 27, 32, 36, 38, 40, 52, 54, 58), and Unsloth runs those on another path. The judged GPU time leaves them out. The wall time, steps 11 to 60, includes 10 of them. Arms 7 and 8 profile step 22, which holds one, and report it as recorded, with no bar.
- **The counter** adds one to a Python integer, or inside a compiled block to a tensor on the CPU. It never reads the device or waits for it. The step stamps come from one file on both sides.
- **The profiler must not change the run** (OPEN: for the maintainer to accept or strike). Unsloth stops keeping layers for good when memory outside torch's allocator grows (`_utils.py:14814-14849`), and the profiler uses such memory. An Unsloth arm is refused when it kept layers in the ten steps before the profiler and in no step after it, although a later step has a micro-batch as short as one of those.

## The card and the gate

- **Before install:** power limit at least **575 W**, and a busy median of at least **2700 MHz** in the burn. Otherwise rc 18, a host refusal.
- **Every arm** is judged at 2700 MHz on the clock samples inside its timed steps. A REFUSE or UNREAD draw on either side makes the box NOT_READ.
- **The gate:** arms 1 and 2 run the draws' own flags and are judged by the same code. If either fails, no draw runs and the box reads NOT_READ. Too few clock samples is not a failure there, because 28 steps are short. No figure from a gate arm is quoted.
- **Files:** `card_clock_timed.py` at `b1049675e97001ca06e8ead32c57074d6444cfcfcc10098e067507dd75ea23c4`, `card_clock.py` at `14494c6d045f5840457fb26477c83435f17ecfdf35438a0cfcbd703d6547eba8`, `release_proof.py` at `aff3fc80db8d35bbf94a9aaeed125c9d424cfe93bf16eb0e6868b6f9d03f13e0`.

## The rule

A draw is VALID under amendment 80's rule as amended by 83 and 84, with the launch bars and the card rule above. The first that applies is the reading.

1. **NOT_READ:** any box fact fails, the gate fails, or a side has fewer than two VALID draws.
2. **QUALITY_DIFFERS:** the two sides' mean held-out losses at step 60 differ by more than 0.01. No side is named.
3. **READ:** GPU time per profiled step (kernels only) and wall time per step (median of steps 11 to 60) are each judged alone.
   - **UNSTABLE** when the two draws of either side differ by more than 5 % ((higher - lower) / mean).
   - **AHEAD**, with the side, when its median is lower by at least **5 %** ((higher median - lower median) / higher median).
   - **NO DIFFERENCE SHOWN** otherwise. That does not say that the two are equal.

**A headline names a side** only when at least one of the two reads AHEAD, neither is UNSTABLE, and both medians point the same way. Amendment 80 allowed Unsloth 10 % between draws and e4b 5 %. Here both have 5 %.

**Peak memory is reported and never ranked.** Unsloth spends free memory on speed, so its peak partly shows how large the card is. Both peaks are printed with that reason and the kept layers. Arm 9 shows what Unsloth needs when it keeps none.

## Predictions

None of them sets or moves a bar. The numbers are free on `main` on 2026-12-24.

- **P239:** Unsloth's launches are exactly the ones above, in the gate arm and in both draws.
- **P240:** GPU time per step reads Unsloth AHEAD.
- **P241:** wall time per step reads Unsloth AHEAD.

## What gets published

`pos85.py` writes the sentences, so the wording is fixed before the run. A ratio is the higher figure over the lower, with the slower side named, and GPU time and wall time always stand together with the sentence on the 11 steps.

| reading | published |
|---|---|
| a headline names a side | both ratios, both sides' figures, and beside any ratio that missed its bar, that it did |
| READ, no headline | "no side is named", what each measure reads, and both sides' figures. No ratio |
| QUALITY_DIFFERS | both sides' figures. No side and no ratio |
| NOT_READ | the README's row stays, and says that the attempt of that date gave no valid reading, and why |

Every READ result replaces the README's first results row, and the 1.95x row of 2026-10-08 moves to the dated history. If e4b is slower, that comes first on the results page and in the row.

## Running it

- **Launch commit:** this amendment's merge. **Run ids:** `tc1-5090-pos85`, then `-r1`, `-r2` and `-r3` for boxes that do not start. Offers that list a lower power limit are left out before renting.
- **One box starts at most.** If it is not read, another attempt needs its own amendment. A box whose gate fails ends rc 0.
- **Exit codes:** pins 78, proofs and install 9, host floors 18, dataset 29.
- **Time and spending limits** for all four ids are in `pos85_manifest_template.json`. The guard is amendment 80's 3.5 h; its box took 0.51 h.
- Once the row is read, its tests assert these pins at the frozen commit.

**Not tested:** an install of these versions, either framework on a card, and Unsloth's launch counts. The rehearsals in `tests/test_tc1_pos85.py` use amendment 80's receipts with the new counts written in.
