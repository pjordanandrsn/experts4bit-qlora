# DRAFT of TC1 amendment 85: the current releases of both frameworks, read again under a card rule that favours neither

> **Not registered.** Nothing here binds a run, and no box may launch from it. It becomes amendment 85 only when the maintainer moves it into `TC1-PREREG.md`, with every OPEN item filled, after `bench/common/card_clock_timed.py` is on `main`.

**Why.** TC1 has no valid reading of any Unsloth release after 2026.9.14. Amendment 79 read NOT_READ because our engagement counter did not know the new release's kernel path. Amendment 80 read NOT_READ because our card rule counted the seconds a card waits, which leans against the faster side. Both faults were in our instruments, and both fell on Unsloth. In amendment 80's void draws Unsloth 2026.10.8 was the faster and the smaller of the two. This amendment asks the question again, with releases that are current on both sides, and with rules that read the same whichever side is ahead.

## The question

At TC1's field recipe on one RTX 5090, how do the newest releases of e4b and Unsloth compare in GPU time per step, wall time per step and peak memory?

**Not claimed, whatever the result:** another recipe, model, card, host CPU or torch version, or any other release of either framework. Unsloth released on 2026-12-18, 19, 21, 23 and 24, so the result will be older than its newest release within days. Every sentence that quotes it carries both versions and the date.

## The box

Token `qwen3pos85`. Amendment 80's box as amended by 82 and 84, with four changes: the versions, the card rule, a gate before the draws, and one set of bars for both sides.

- TC1's field recipe on Qwen3-30B-A3B at `ad44e777`, 60 steps: alpaca, seq 2048, micro-batch 2 x accumulation 4, r 16, fp32 matched adapters, `matched:3407`.
- One environment for all arms, so the two frameworks share torch and every library.
- e4b `fused_attn4_m_fd` and Unsloth `ckpt_unsloth_m_fv`, **two draws each**, in the order e4b, Unsloth, Unsloth, e4b. Both run at their release's defaults for this recipe.
- Every draw profiled at steps 21..23 (`--profile-steps 3 --profile-warm 20`).
- `TC1_LOAD_GATE=6.0`, `TC1_LOAD_RETRIES=2`.

## The versions

**The rule:** the newest release of each on PyPI on the day of registration, read that day and written here as exact pins. The box starts within 7 days of registration, or the pins are read again by a further amendment. A release that appears after registration changes nothing.

| distribution | newest on 2026-12-24 | at registration |
|---|---|---|
| `experts4bit-qlora` | 0.60.0 (2026-12-19) | OPEN |
| `grouped-nf4-gemm` | 0.52.0 (2026-12-20) | OPEN |
| `unsloth` | 2026.12.16 (2026-12-24) | OPEN |
| `unsloth_zoo` | 2026.12.13 (2026-12-24) | OPEN |

- **torch:** 2.12.1+cu130, as in amendments 79 and 80. Unsloth's newest release still offers it, and every check in the kit was made on it. The reading is limited to 2.12.1.
- **What a plain install picks:** Unsloth's own install line, with no torch named, picks torch OPEN on the day of registration. The results page states it beside 2.12.1. On 2026-12-24 `unsloth` 2026.12.16 requires `torch<2.15.0,>=2.4.0`, and the newest torch on PyPI under that limit is 2.14.1. That is read from PyPI's metadata, not from an install.
- **bitsandbytes, peft, accelerate, transformers, trl, triton, torchao:** what pip resolves from Unsloth's own install line for these versions on the day of registration, then pinned exactly. OPEN: this draft has not resolved them. Two limits are known today: `unsloth` 2026.12.16 accepts transformers up to 5.18.0 and trl up to 1.20.0, while transformers' newest is 5.27.1.
- `release_proof.py` proves the four distributions in the table against PyPI's wheels, as in amendment 80.

## Before registration, at $0

1. **Unsloth's engagement counts are derived again from the pinned wheel.** `f15v2.py` knows 2026.10.8 (9E grouped GEMM launches and 2E dW launches a profiled step) and 2026.9.9. The new release's expert path is read from its own source, line by line, and its bars are registered for that version alone, in a new file. `f15v2.py` keeps its bytes. If the new source gives no exact count, this amendment is not registered.
2. **e4b's standing predicates are checked against 0.60.0** in the same way: the fused path, the chunked LM loss and the matched adapters. The arm's flags must mean in 0.60.0 what they meant in 0.58.1.
3. The resolved environment installs, and both frameworks import, on a CPU machine.

### Read from the wheels on 2026-12-24

| wheel | sha256, equal to PyPI's |
|---|---|
| `unsloth-2026.12.16-py3-none-any.whl` | `7d963528992447d7ae8c1f0e5480397ac0c9c9ae701d8af115630c5a0e25e5de` |
| `unsloth_zoo-2026.12.13-py3-none-any.whl` | `af170645d342da5f68eae943c431249890690eb8da2db051d49ad6fc3958c403` |
| `experts4bit_qlora-0.60.0-py3-none-any.whl` | `d665fbc3552b571413349a752fe437fde1e8d3a1d2d319ee2f173bc596b8b18b` |
| `grouped_nf4_gemm-0.52.0-py3-none-any.whl` | `ae413b1bbcc201c51bcc87a930477ef51f84527f6e1a3a5db989d403afa6db20` |

**Item 1 stopped here: this release has no fixed count.** With nothing set, `unsloth` 2026.12.16 decides from free memory, again before each training forward, how many layers keep their activations and skip the recompute (`unsloth/models/_utils.py:15750`, `:15472`). The expert forwards a step are then not fixed at 2 x layers x accumulation. Under item 1's own rule this amendment is not registered until the maintainer decides what replaces the fixed bar. The profiled steps are open for the same reason: step 22 holds one micro-batch that takes a different kernel path from the rest.

## The card

`bench/common/card_clock_timed.py`, pinned by sha256 at registration, with `card_clock.py` at `14494c6d045f5840457fb26477c83435f17ecfdf35438a0cfcbd703d6547eba8`.

- **Before install:** the enforced power limit is at least **575 W**, and the burn's busy median is at least **2700 MHz** in `clock` mode. Otherwise rc 18, a host refusal.
- **Every draw** is stamped by `TC1_ARM_HOOK=card_clock_timed:make` and judged by `check-draw --floor 2700` on the samples inside its timed steps, both sides alike.
- **UNREAD** (under 20 samples, or no usable stamps) or **REFUSE** on any draw makes the box NOT_READ. The other side's draws are then not quoted either.
- The sampler writes about one row every 1.1 s. 60 steps give 20 samples as long as a step takes half a second or more.

## The gate, before the four draws

One short arm a side, e4b first: 24 steps, the same flags, profiled at steps 21..23. Each must show its engagement counts at the registered bars and usable stamps, and the card rule must not read REFUSE. If either arm fails, the box stops there and reads NOT_READ, and no draw runs. **Too few clock samples does not fail the gate:** 24 steps are short, and the faster side has the fewest. No time, memory or loss from a gate arm is quoted. In amendment 79 the first Unsloth arm on the box saved its compiled kernels and the second loaded them. The gate arm takes that first place, so both draws should load them. Each draw's own log line says whether it did, and is printed beside its row.

This is the difference from amendments 79 and 80, which each paid for four full draws before an instrument fault appeared.

## Validity

As amendment 80's rule, as amended by 83 and 84, except that:

- the engagement bars are the new release's (above);
- the card clause is the section above;
- **the stability bar is 5 % for both sides.** Amendment 80 allowed Unsloth 10 % and e4b 5 %;
- each draw's `peak_vram_gb` must be finite and above 0.

## The rule

The first that applies is the reading.

1. **NOT_READ** on any box fact, any gate failure, or fewer than two VALID draws on either side.
2. **QUALITY_DIFFERS** when the two sides' mean held-out losses at step 60 differ by more than 0.01 in either direction. The figures are printed. No side is called ahead.
3. **READ** otherwise. Each of the three measures is then judged alone:

| measure | bar for a side to be AHEAD |
|---|---|
| GPU time per profiled step (kernels only, at source) | both of its draws are lower than both of the other side's, and its median is lower by at least **5 %** |
| wall time per step (median of steps 11..60) | the same, **5 %** |
| peak memory (`peak_vram_gb`) | both of its draws are lower than both of the other side's, and its median is lower by at least **1 %** |

- "Lower by p %" is (higher median - lower median) / higher median, whichever side is higher. Swapping the two sides' figures swaps the names in the result and changes nothing else. A test holds this.
- A measure that meets neither side's bar reads **NO DIFFERENCE SHOWN**, with its figures. That is not a claim that the two are equal.
- A measure whose draws differ by more than 5 % on either side ((higher - lower) / mean) reads **UNSTABLE** and names no side. Peak memory uses 1 %.
- Why 5 %: it is the most that two draws of one side may differ, so a smaller gap between the sides could be draw noise.

## Predictions

Registered so that each can fail. All four point to Unsloth, because amendment 80's void draws did. None of them sets or moves a bar.

- **P239:** Unsloth's engagement counts sit exactly at the registered bars, in the gate arm and in both draws.
- **P240:** GPU time per step reads Unsloth AHEAD.
- **P241:** wall time per step reads Unsloth AHEAD.
- **P242:** peak memory reads Unsloth AHEAD.

(P239 to P242 are free on `main` on 2026-12-24. The maintainer confirms them at registration.)

## What gets published, fixed now

All three measures are published together, in one place, whichever way each one reads. The README's first results row is replaced in every READ case. The 1.95x row of 2026-10-08 then moves to the dated history with its versions.

| reading | the README's sentence |
|---|---|
| a side is AHEAD | "On <date>, on one RTX 5090 at TC1's field recipe, **<side> <version>** took <a> of GPU time a step against <b> for <other side> <version>." The same for wall time and peak memory. |
| NO DIFFERENCE SHOWN | "... <a> for e4b <version> and <b> for Unsloth <version>: no difference shown at our 5 % bar." |
| UNSTABLE or QUALITY_DIFFERS | the figures with the reason. No side is named as ahead. |
| NOT_READ | the row stays as it is, and its last sentence says that the attempt of <date> gave no valid reading, and why. No side is named as ahead. |

If e4b is slower, or uses more memory, that is the first line of the results page and the first thing in the README's row. A ratio is always the higher figure over the lower one, with the slower side named.

## bench/common's registration rules, stated

1. **Launch commit:** this amendment's merge.
2. **Run ids:** `tc1-5090-pos85` for the started box. `-r1`, `-r2` and `-r3` are for boxes that do not start. The power limit makes refusals common: of the 85 RTX 5090 boxes in `clock_window_scan.json`, 30 would fail the new card rule (28 on power limit, 2 more on clock under load). At that rate a single retry leaves about a 12 % chance that no box starts. Three leave about 2 %. Offers that list a lower power limit are left out before renting, and the box's own check stays, since a listing can be wrong.
3. **Outcome classes:** as bench/common's table. Pins are rc 78, proofs and install rc 9, host floors rc 18, a dataset refusal rc 29.
4. **The cap:** at most one box STARTS. A started box that is not read leaves the row NOT_READ, and another attempt needs its own amendment.
5. **Boot slack:** amendment 80's 3.5 h guard. Two gate arms of 24 steps are added to its four draws.
6. **Frozen pins:** once the row is read, its tests assert this amendment's pins at its frozen commit.
7. **Fail closed:** every gate fails closed, and the kit's tests remove each piece in turn.
8. **The fetch imports no links.**

**Budget.** A ceiling of USD 7.00 in total for all four run ids, refused hosts included.

## The kit, not built

- `tc1_run.sh`: a `qwen3pos85` family from `tc1_pos80_family`, the new pins, `card_clock_timed.py burn` in the host floors, the hook's two variables on every arm, and the gate.
- The new release's engagement bars, in their own file.
- `tc1_reduce.py`: `pos85` validity, the rule above, and the published sentences.
- The drive, the staged pins and the lane-queue file.
- Tests: amendment 80's and 84's cases carried over; the swap test on every measure; each result reached from both directions with made-up figures; an UNREAD, a REFUSE and a gate failure each giving NOT_READ with no side named; a CPU rehearsal of the box script with every exit code.

## Decided by the maintainer on 2026-12-24

torch 2.12.1+cu130, the bars (5 %, 5 % and 1 %), three retry ids, and the ceiling above. The rows marked OPEN are read on the day of registration.
