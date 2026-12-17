# RFM, Amendment 5 (2026-12-16, before its box starts): Mixtral's P2 re-asked once, at a 4,096-token fixture

A sibling of `RFM-PREREG.md` and its amendments, none of which is edited. No bar moves.

## Why

Amendment 4's box `rfm-mixtral-l40s-1` read P1 and P3 HELD. Its P2 was **UNTESTED**: 153 local flips over layers 1 to 31,
below the registration's floor of **200** (`RFM-PREREG.md`, P2's rule). The registration allows one re-ask of an UNTESTED
prediction by amendment, naming the cause.

**The cause:** too few local flips at 2,048 tokens. Amendment 4 projected about 2,840 for Mixtral (`RFM-PREREG-AMENDMENT-4.md`,
101), but that borrowed Qwen3-30B-A3B's layer-1 rate, and Mixtral's router makes 2 choices of 8 where Qwen3's makes 8 of 128.
That projection named the risk: "a family whose flips fall below it reads P2 UNTESTED".

## What this amendment registers

**One box,** `rfm-mixtral-l40s-2`: Mixtral-8x7B-Instruct-v0.1 at Amendment 4's pin
(`eba92302a2861cdc0098cc54bc9f17cb2c47eb61`), on one L40S.

**The fixture is the only change: 4,096 tokens instead of 2,048.**
- It is the first 4,096 ids of the same rendered text, in Amendment 4's form: the TC1 Alpaca text tokenized with Mixtral's
  own tokenizer, shaped as **16 x 256** instead of 8 x 256.
- Its first 2,048 ids are `rfm-mixtral-l40s-1`'s fixture. The box records the token-id hash of both the 4,096 ids and that
  2,048-id prefix.
- At 153 local flips per 2,048 tokens the box expects about 306. The 200 floor is unchanged, and a box under it reads P2
  UNTESTED again, with no further re-ask.

**What scales with the token count, and nothing else:**
- the bottom decile `D10(L)` is `ceil(0.1 x 4096)` = **410** decisions per layer (it was 205);
- decisions per pass are 131,072 (local 126,976);
- the reducer reads the token count from each receipt's fixture (batch x seq), not from a constant, and refuses a box whose
  receipts disagree on it.

**Unchanged:** every definition and arm; the four processes (R1, C1, R2, C2) in the registration's order; RFM's pins and
held-fixed settings; Amendment 4's family table, tripwire, download block and box floors; and every bar:
- P1(a): local at most 0.5 times accumulated, pooled;
- P1(b): 26 of 30 layers;
- P2(a): at least 0.50 of the local flips in their layer's D10;
- P2(b): at least 0.90 within 4 bf16 ulps, with a flip rate within them at least 5 times the rate beyond (Amendment 1);
- P2's floor of 200;
- P3.

## How this box is read

**P2** is read as Amendment 4 reads it, on this box at 4,096 tokens: HELD or FALSIFIED, and UNTESTED under 200 local flips
or under Amendment 1's rule. P3 must be HELD for P2 to be read (the registration's rule: the lane is VOID unless P3 is
HELD).

**P1** on this box is **reported, not a verdict.** `rfm-mixtral-l40s-1` already read P1 HELD at 2,048 tokens. A second
reading of a prediction that already has a verdict would be a re-run, which the stop rules forbid. So this box's P1 is a
description at the larger fixture, and it neither confirms nor replaces the first box's verdict.

**What it licenses.** For Mixtral at the 4,096-token fixture, P2 licenses exactly as Amendment 4 licenses P2 for a family,
for this architecture (Ada) and this fixture only.
- A HELD adds Mixtral to P2's licence.
- A FALSIFIED is published at full volume.
- UNTESTED or VOID licenses nothing, and no further re-ask follows.
- Nothing about the 2,048-token fixture changes.

## The kit

Amendment 4's launch commit (`6d3867e1`), plus this file, plus one change made after this text is pushed: a staged
fixture file `bench/rfm/fixture-4k/rfm_fixture.env`.
- Staged on this box only, it sets the batch to 16. Without it, the kit's behaviour and the bytes of every receipt it
  writes are those of Amendment 4's kit.
- The reducer derives the token count and `D10` from the receipts.
- Its tests cover both fixtures and the prefix hash.

## Cost

- **Worst case:** 4.00 USD by the launcher's formula: 2.0 h at 1.00 USD/h plus 100 GB at 0.02 USD/GB, Amendment 4's
  Mixtral terms.
- **Disk:** the floor stays 130 GB, since R1's work files grow by about 1 GB at 4,096 tokens and the floor rounds up to the
  next 10. Disk ordered: 160 GB.
- **VRAM:** Amendment 4's estimate of 28.6 GiB grows by about 1.5 GiB, to about 30 GiB against the L40S's 45.0 GiB. R1
  keeps every layer's captured input on the GPU (`rfm_measure.py`, 195) and stacks them there (269). At 4,096 tokens the
  captures and the stacked copy are about 1 GiB each, where they were about 0.5 GiB each at 2,048. The no-grad forward's
  activations also grow.
- **A pre-flight refusal** with nothing installed (`NOT_RUN`) may be replaced once, by `rfm-mixtral-l40s-3` on the same
  terms.
- The owner line goes on #2199.
