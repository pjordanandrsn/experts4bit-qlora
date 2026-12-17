# RFM, Amendment 8 (2026-12-17, before its box starts): Mixtral's P2 on Hopper at the 4,096-token fixture

A sibling of `RFM-PREREG.md` and its amendments, none of which is edited. No bar moves. This file is committed and
pushed alone on `registration/rfm-a8`, on top of Amendment 5's kit (`bf64694d`), before its box starts.

## What happened

Amendment 7's box `rfm-mixtral-h100nvl-1` (H100 NVL, Hopper) read Mixtral at 2,048 tokens: P1 HELD, P2 UNTESTED and P3
HELD. P2 was UNTESTED for the reason Amendment 7 expected: 143 local flips on layers 1-31, under the registration's
200-flip floor. The card was not the cause, and Amendment 7 said its UNTESTED P2 was not Amendment 5's re-ask.

Amendment 5's re-ask, `rfm-mixtral-l40s-2` (L40S, Ada), read the first 4,096 ids and reached the floor: 286 local
flips, P2 HELD.

## The re-ask

This is the one re-ask of Amendment 7's P2. The cause it names is the flip count at 2,048 tokens. The remedy is the
one Amendment 5 registered for Ada: read twice the tokens.

- **`rfm-mixtral-h100nvl-4k-1`:** one H100 NVL (Hopper, sm_90), family `mixtral`. It runs Amendment 5's kit and
  fixture exactly as `rfm-mixtral-l40s-2` ran them: the launch commit carries `bf64694d`'s files plus this one. Its
  terms are Amendment 5's: the first 4,096 ids (16 x 256), D10 = 410, and P2's three bars unchanged.
- **P1 is a description, not a verdict, at this fixture**, as Amendment 5 registers. This holds whatever label the
  box's verdict file writes. The kit's reducer predates the later correction that writes such a P1 as REPORTED (pull
  request #2234), so the file may say HELD. It is read and published as REPORTED.
- **P3 is graded as registered.** If arm R does not repeat itself, the run is VOID.

## What is known before it starts

Stated before `rfm-mixtral-h100nvl-4k-1` exists, so it cannot be mistaken for a later reading:

| box | tokens | local flips | share in bottom decile | share within 4 ulps | rate within / beyond |
|---|---|---|---|---|---|
| `rfm-mixtral-h100nvl-1` (Hopper) | 2,048 | 143 | 1.000 | 0.972 | 1,569x |
| `rfm-mixtral-l40s-2` (Ada) | 4,096 | 286 | 1.000 | 0.941 | 722x |

The Hopper box at 2,048 tokens would have met P2's other bars had its flip count reached the floor. What this box
tests is P2 at a count that can be read, on Hopper.

## What it licenses

- **P2 HELD:** adds Hopper to Mixtral's P2 licence at 4,096 tokens.
- **P2 FALSIFIED:** published at full volume, and Mixtral's P2 licence stays at Ada for 4,096 tokens.
- **P2 UNTESTED or VOID:** the read stops. This is the only re-ask of Amendment 7's P2.
- **P1 and P4:** descriptions.
- **P3:** graded on this box, as registered.

## Pre-flight refusals

A box refused at the launcher's pre-flight with nothing installed (`NOT_RUN`) may be replaced once by
`rfm-mixtral-h100nvl-4k-2`, on the same terms.

## Cost

Worst case 9.00 USD: 2.0 h at 3.50 USD/h, plus 100 GB at 0.02 USD/GB. The owner line is on #2199.
