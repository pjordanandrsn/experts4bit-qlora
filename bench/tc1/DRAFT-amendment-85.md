# DRAFT of TC1 amendment 85: the current releases of both frameworks, read again under rules that favour neither

> **Not registered.** Nothing here binds a run, and no box may launch from it. It becomes amendment 85 only when the maintainer moves it into `TC1-PREREG.md`, with every OPEN item filled.

**Why.** TC1 has no valid reading of any Unsloth release after 2026.9.14. Amendment 79 read NOT_READ because our engagement counter did not know the new release's kernel path. Amendment 80 read NOT_READ because our card rule counted the seconds a card waits, which leans against the faster side. Both faults were in our instruments, and both fell on Unsloth. In amendment 80's void draws Unsloth 2026.10.8 was the faster and the smaller of the two. This amendment asks the question again, with releases that are current on both sides, and with rules that read the same whichever side is ahead.

## The question

At TC1's field recipe on one RTX 5090, how do the newest releases of e4b and Unsloth compare in GPU time per step and wall time per step? Peak memory is reported and not compared (below).

**Not claimed, whatever the result:** another recipe, model, card, host CPU or torch version, or any other release of either framework. Unsloth released on 2026-12-18, 19, 21, 23 and 24, so the result will be older than its newest release within days. Every sentence that quotes it carries both versions and the date.

## The box

Token `qwen3pos85`. Amendment 80's box as amended by 82 and 84, with these changes: the versions, Unsloth's engagement bars, the profiled steps, the card rule, a gate before the draws, and one set of bars for both sides.

- TC1's field recipe on Qwen3-30B-A3B at `ad44e777`, 60 steps: alpaca, seq 2048, micro-batch 2 x accumulation 4, r 16, fp32 matched adapters, `matched:3407`.
- One environment for all arms, so the two frameworks share torch and every library.
- e4b `fused_attn4_m_fd` and Unsloth `ckpt_unsloth_m_fv`, **two draws each**, in the order e4b, Unsloth, Unsloth, e4b. Both run at their release's defaults for this recipe. For Unsloth that includes its choice of how many layers keep their activations.
- Every draw is profiled at steps 23, 24 and 25 (`--profile-steps 3 --profile-warm 22`).
- `TC1_LOAD_GATE=6.0`, `TC1_LOAD_RETRIES=2`.

| order | arm | steps | profiled | use |
|---|---|---|---|---|
| 1, 2 | one gate arm a side (`_gate`), e4b first | 28 | 23 to 25 | the gate |
| 3 to 6 | e4b, Unsloth, Unsloth, e4b | 60 | 23 to 25 | **judged** |
| 7, 8 | one arm a side (`_s22`) | 22 | 22 | reported only |
| 9 | Unsloth with `UNSLOTH_GC_KEEP_LAYERS=0` (`_keep0`) | 60 | 23 to 25 | reported only |

Arms 7 to 9 run last. One that fails or finds no time left changes nothing in the reading.

## The versions

**The rule:** the newest release of each on PyPI on the day of registration, read that day and written here as exact pins. The box starts within 7 days of registration, or the pins are read again by a further amendment. A release that appears after registration changes nothing. A newer Unsloth release before registration means that the section on its kernel launches is read again from that release's source.

| distribution | newest on 2026-12-24, and the kit's pin | at registration |
|---|---|---|
| `experts4bit-qlora` | 0.60.0 (tag commit `2d22a5ba2fef978e969d9cb404265eb9e41e8484`) | OPEN |
| `grouped-nf4-gemm` | 0.52.0 (tag commit `5216f9fb2b9ebf3d0d26c0e5ed2151172e7dad5d`) | OPEN |
| `unsloth` | 2026.12.16 | OPEN |
| `unsloth_zoo` | 2026.12.13 | OPEN |
| `torch` | 2.12.1+cu130 | 2.12.1+cu130 |
| `bitsandbytes`, `peft`, `accelerate`, `transformers`, `trl`, `triton`, `torchao` | 0.51.0, 0.22.0, 1.16.0, 5.18.0, 1.20.0, 3.7.1, 0.18.0 | OPEN |

- **torch** is amendments 79 and 80's. Unsloth's newest release still offers it. The reading is limited to it.
- **The last row** is what pip resolves from Unsloth's own install line for these versions with that torch, together with our two releases. It was resolved on 2026-12-24 from the indexes' metadata, with nothing installed. `torchao` is pinned at install and not checked afterwards, because the box removes it when its import breaks Unsloth's.
- **What a plain install picks:** the same line with no torch named resolves to torch 2.14.1 on 2026-12-24 (OPEN on the day of registration). The results page states it beside 2.12.1.
- `release_proof.py` proves the first four distributions against PyPI's wheels, as in amendment 80.

The four wheels were read on 2026-12-24, each at the sha256 that PyPI publishes:

| wheel | sha256 |
|---|---|
| `unsloth-2026.12.16-py3-none-any.whl` | `7d963528992447d7ae8c1f0e5480397ac0c9c9ae701d8af115630c5a0e25e5de` |
| `unsloth_zoo-2026.12.13-py3-none-any.whl` | `af170645d342da5f68eae943c431249890690eb8da2db051d49ad6fc3958c403` |
| `experts4bit_qlora-0.60.0-py3-none-any.whl` | `d665fbc3552b571413349a752fe437fde1e8d3a1d2d319ee2f173bc596b8b18b` |
| `grouped_nf4_gemm-0.52.0-py3-none-any.whl` | `ae413b1bbcc201c51bcc87a930477ef51f84527f6e1a3a5db989d403afa6db20` |

## Unsloth's kernel launches, from its source

This release measures the card's free memory and lets as many layers as fit keep their activations, which saves their recompute (`unsloth/models/_utils.py:15750`). It decides again before each training forward (`:15472`). So the number of expert forwards in a step, **F**, is not fixed. Our arm counts it.

P is layers x accumulation, 48 x 4 = 192. A layer that is recomputed runs its experts twice for a micro-batch and a kept layer once, so **192 <= F <= 384**, and 384 - F layer-forwards were kept in that step. For micro-batches of at most 1,024 token slots, padding included, a step launches exactly:

| kernel | launches a step | at F = 384 | where |
|---|---|---|---|
| `_nf4_grouped_kernel` | 2F + 2P | 1,152 | `unsloth_zoo/temporary_patches/moe_nf4_grouped.py:744`, `moe_utils.py:7152-7195` |
| `_grouped_gemm_kernel` | 4F + 4P | 2,304 | `moe_utils.py:7348-7374` |
| `_grouped_wgrad_kernel` | 4P | 768 | `moe_utils.py:1061` |
| `aten::_grouped_mm` | 0 | 0 | torch's own path is not taken |

- **The bars are equalities.** The profile is one count over its three steps, so each bar is the sum of its formula over steps 23, 24 and 25, with F as our arm counted it at each step.
- **They come from the source only. No run has confirmed them.** Our CPU rehearsals write these counts themselves, so they show that our reader works and nothing about Unsloth.
- **A mismatch means that this amendment has no answer.** The counts are published beside the ones registered here, no side is named and no ratio is given. A mismatch says that we read the source wrongly, not that Unsloth is at fault.
- If F differs between two draws of one side, that is reported and is not void. The stability bar decides whether the times agree. F and the kept layers are reported for every arm.

**What this leaves out.** 11 of the 60 steps hold a micro-batch over 1,024 slots (6, 18, 22, 27, 32, 36, 38, 40, 52, 54, 58), and Unsloth runs those on another kernel path. The profiled steps hold none. So that this flatters nobody, one more arm a side profiles step 22, which holds one. Its GPU time and its launches are reported as recorded. They have no bar and are not judged. The wall time covers steps 11 to 60, 10 of the 11 included, and the report also gives it apart for those steps and for the others.

**The counter does not slow Unsloth.** It adds one to a Python integer for each expert forward, or, inside a compiled block, one to a tensor on the CPU. It never reads the device or waits for it. The step stamps are one clock reading before each step, outside its timing, from the same file on both sides.

**One more way our own instrument could interfere** (added in the kit, for the maintainer to accept or strike). Unsloth stops keeping layers for good when memory outside torch's allocator grows (`unsloth/models/_utils.py:14814-14849`), and the profiler's buffers are such memory. An Unsloth arm is refused when it kept layers in the ten steps before the profiler and in no step after it, although a later step has a micro-batch as short as one of those. In the gate arm that is a gate failure, and in a draw it is NOT_READ.

## The card

`bench/common/card_clock_timed.py` at `b1049675e97001ca06e8ead32c57074d6444cfcfcc10098e067507dd75ea23c4`, with `card_clock.py` at `14494c6d045f5840457fb26477c83435f17ecfdf35438a0cfcbd703d6547eba8` and `release_proof.py` at `aff3fc80db8d35bbf94a9aaeed125c9d424cfe93bf16eb0e6868b6f9d03f13e0`.

- **Before install:** the enforced power limit is at least **575 W**, and the burn's busy median is at least **2700 MHz** in `clock` mode. Otherwise rc 18, a host refusal.
- **Every arm** is stamped by `TC1_ARM_HOOK=card_clock_timed:make` and judged at 2700 MHz on the samples inside its timed steps, both sides alike.
- **UNREAD** (under 20 samples, or no usable stamps) or **REFUSE** on any draw makes the box NOT_READ. The other side's draws are then not quoted either.

## The gate, before the four draws

One short arm a side, e4b first: 28 steps with the draws' own flags and profiled steps. Each is judged by the same code as the draws, so Unsloth's launches must meet the bars and every pin must hold. If either arm fails, no draw runs and the box reads NOT_READ. **Too few clock samples does not fail the gate:** 28 steps are short, and the faster side has the fewest. A slow card does, and so do missing stamps. No time, memory or loss from a gate arm is quoted.

In amendment 79 the first Unsloth arm on the box saved its compiled kernels and the second loaded them. The gate arm takes that first place, so both draws should load them. Each arm's own log lines on that, and on kept layers, are printed in the report.

Amendments 79 and 80 each paid for four full draws before an instrument fault appeared.

## Validity

As amendment 80's rule, as amended by 83 and 84, except that:

- the engagement bars are the ones above;
- the card clause is the section above;
- **the stability bar is 5 % for both sides.** Amendment 80 allowed Unsloth 10 % and e4b 5 %;
- each arm's environment holds only the `UNSLOTH_*` settings that the harness gives it;
- each arm's `peak_vram_gb` is finite and above 0.

## The rule

The first that applies is the reading.

1. **NOT_READ** on any box fact, any gate failure, or fewer than two VALID draws on either side.
2. **QUALITY_DIFFERS** when the two sides' mean held-out losses at step 60 differ by more than 0.01 in either direction. The figures are printed. No side is named.
3. **READ** otherwise. GPU time per profiled step (kernels only, at source) and wall time per step (median of steps 11 to 60) are then each judged alone, by one rule:
   - **UNSTABLE** when the two draws of either side differ by more than 5 % ((higher - lower) / mean). No side is named.
   - **AHEAD**, with the side, when its median is lower by at least **5 %** ((higher median - lower median) / higher median).
   - **NO DIFFERENCE SHOWN** otherwise. That is not a claim that the two are equal.

- Swapping the two sides' figures swaps the names in the result and changes nothing else. A test holds this.
- Why 5 %: it is the most that two draws of one side may differ, so a smaller gap between the sides could be draw noise. With both bars met, a side that reads AHEAD has both of its draws below both of the other side's.
- **A headline names a side** only when at least one of the two reads AHEAD, neither is UNSTABLE, neither reads the other side AHEAD, and both medians point the same way. Otherwise the figures are printed, no side is named and no ratio is given.

## Peak memory

**Reported, never ranked.** No sentence says which side used less. Unsloth spends free memory on speed, so its peak partly shows how large the card is. The two peaks are printed with that reason and with the kept layers. Arm 9 runs Unsloth with `UNSLOTH_GC_KEEP_LAYERS=0`, so that a reader sees what it needs as well as what it uses. Its time and its peak are reported only.

## Predictions

Registered so that each can fail. P240 and P241 point to Unsloth, because amendment 80's void draws did. None of them sets or moves a bar.

- **P239:** Unsloth's launches are exactly the ones above, in the gate arm and in both draws.
- **P240:** GPU time per step reads Unsloth AHEAD.
- **P241:** wall time per step reads Unsloth AHEAD.

(P239 to P241 are free on `main` on 2026-12-24. The maintainer confirms them at registration.)

## What gets published, fixed now

`pos85.py` writes the sentences, so the wording is fixed before the run. GPU time and wall time always stand together, whichever way each one reads. The README's first results row is replaced in every READ case. The 1.95x row of 2026-10-08 then moves to the dated history with its versions.

| reading | the sentence |
|---|---|
| a headline names a side | "On <date>, on one RTX 5090 (<host CPU>) at TC1's field recipe, e4b <version> and Unsloth <version> on torch <version>: <slower side> took <x>x <faster side>'s GPU time a step and <y>x its wall time." Then both sides' figures. A ratio whose own measure did not pass the bar says so beside it. |
| READ with no headline | the same opening, "no side is named", what each measure reads, and both sides' figures. No ratio. |
| QUALITY_DIFFERS | that the two did not reach the same held-out loss, and both sides' figures. No side is named and no ratio is given. |
| NOT_READ | the row stays as it is, and its last sentence says that the attempt of <date> gave no valid reading, and why. |

Every one of the first three is followed by the sentence on the 11 steps: Unsloth runs them on another path, the GPU time leaves them out and the wall time includes them. A ratio is always the higher figure over the lower one, with the slower side named. If e4b is slower, that is the first line of the results page and the first thing in the README's row.

## bench/common's registration rules, stated

1. **Launch commit:** this amendment's merge.
2. **Run ids:** `tc1-5090-pos85` for the started box. `-r1`, `-r2` and `-r3` are for boxes that do not start. The power limit makes refusals common: of the 85 RTX 5090 boxes in `clock_window_scan.json`, 30 would fail the new card rule (28 on power limit, 2 more on clock under load). At that rate a single retry leaves about a 12 % chance that no box starts. Three leave about 2 %. Offers that list a lower power limit are left out before renting, and the box's own check stays, since a listing can be wrong.
3. **Outcome classes:** as bench/common's table. Pins are rc 78, proofs and install rc 9, host floors rc 18, a dataset refusal rc 29. A box whose gate fails has done its work and ends rc 0, with the reading NOT_READ.
4. **The cap:** at most one box STARTS. A started box that is not read leaves the row NOT_READ, and another attempt needs its own amendment.
5. **Boot slack:** amendment 80's 3.5 h guard. Its box took 0.51 h, and this one adds two gate arms and three short or single arms.
6. **Frozen pins:** once the row is read, its tests assert this amendment's pins at its frozen commit.
7. **Fail closed:** every gate fails closed, and the kit's tests remove each piece in turn.
8. **The fetch imports no links.**

**Budget.** A ceiling of USD 7.00 in total for all four run ids, refused hosts included. The worst case is 6.82: 5.50 for the started box at its guard and 0.44 for each of three that do not start.

## The kit

- `bench/tc1/pos85.py`: the pins, the launch formulas, the gate, the rule and the published sentences.
- `tc1_run.sh`: the `qwen3pos85` token. `tc1_drive.sh`: its files and its pins, asked before a box is rented.
- `tc1_reduce.py`: one line, so that this family's launches are read by `pos85.py`. Every other family reads as before. `tc1_arm.py`, `f15v2.py`, `card_clock.py` and `card_clock_timed.py` are unchanged.
- `pos85_manifest_template.json`: the launch terms, with no box named.
- `tests/test_tc1_pos85.py`: the rehearsals, on amendment 80's real receipts with the new counts written in.

**Not tested:** an install of these versions, either framework on a card, and Unsloth's launch counts.

## Decided by the maintainer on 2026-12-24

torch 2.12.1+cu130, the 5 % bars, three retry ids and the ceiling above. Unsloth's defaults are kept, with the conditions on its launches, step 22, the counter, peak memory and the KEEP_LAYERS arm as written here. The rows marked OPEN are read on the day of registration.
