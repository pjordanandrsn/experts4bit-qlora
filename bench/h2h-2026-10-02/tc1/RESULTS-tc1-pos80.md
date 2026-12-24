# TC1 amendment 80: e4b 0.58.1 against Unsloth 2026.10.8 at the field recipe, NOT_READ

Pre-registration: [`../../tc1/TC1-PREREG.md`](../../tc1/TC1-PREREG.md), amendment 80 as amended by 82, 83 and 84 (launch commit `0804ea22`).
One RTX 5090 that cleared the card floor before install ran TC1's field recipe on Qwen3-30B-A3B over 60 steps: two profiled draws a side in
ABBA order, in one environment (torch 2.12.1+cu130), with every distribution proven against PyPI's wheels: e4b 0.58.1, grouped-nf4-gemm 0.51.0, unsloth and
unsloth_zoo 2026.10.8. The shared stack is amendment 79's: bitsandbytes 0.50.2, peft 0.21.2, accelerate 1.15.0, transformers 5.17.0. Total spend:
USD 1.664.

**In short.** The registered reading is NOT_READ, so nothing here is a position. What the box recorded still points one way, and it is not e4b's way. This
comparison is unregistered, and its Unsloth draws are void: Unsloth's took 1.330 and 1.326 s a step and peaked at 24.221 GB; e4b's took 2.084 and
2.092 s and peaked at 26.500 GB. Nothing on this box suggests that e4b 0.58.1 is faster or smaller than Unsloth 2026.10.8 at this recipe. A slow card
is what the void rule guards against, and a slow card makes a step longer, not shorter.

The report is the reducer's, and it rebuilds from the committed copy: [`receipts/tc1-5090-pos80/public/RESULTS-tc1.md`](receipts/tc1-5090-pos80/public/RESULTS-tc1.md).

## The verdict

> **Amendment 80 rule: NOT_READ**
> - two VALID profiled draws a side are registered: e4b ok, Unsloth missing

No position, ratio or equivalence is quoted: the registration quotes a position only when the box facts hold and both sides have two VALID
draws. Amendment 80 registers one started box, so this row stays NOT_READ.

| prediction | verdict | evidence |
|---|---|---|
| P225 | **HELD** | ckpt_unsloth_m_fv: ENGAGED (E 384/step on the triton path); ckpt_unsloth_m_fv_d2: ENGAGED (E 384/step on the triton path) |
| P226 | **UNTESTED** | the rule read NOT_READ, so no ratio is quoted |

## Why the Unsloth draws are void (unregistered reading of the logs)

The card floor asks for a median clock of 2700 MHz over every second in which the clock is above 1000 MHz. That includes the seconds in which the arm
loads weights, checks them or finishes up. In those seconds the card's median was 2400 MHz at about 61 W, in all four arms.

| draw | validity | s/step | GPU ms a step | peak GB | clock the rule reads, MHz | clock at 50 % GPU use or more, MHz | clock below 50 % use, MHz |
|---|---|---|---|---|---|---|---|
| e4b, draw 1 | VALID | 2.084 | 1905.3 | 26.500 | 2872.0 over 199 s | 2880 over 104 s | 2400 |
| unsloth, draw 1 | VOID | 1.330 | 1330.5 | 24.221 | 2433.5 over 204 s | 2902 over 74 s | 2400 |
| unsloth, draw 2 | VOID | 1.326 | 1330.9 | 24.221 | 2415.0 over 190 s | 2902 over 73 s | 2400 |
| e4b, draw 2 | VALID | 2.092 | 1895.8 | 26.500 | 2872.0 over 207 s | 2880 over 107 s | 2400 |

Under load, both sides ran above the floor on this card. The rule's median fell toward those seconds in the Unsloth arms because they spent less than
half of their counted seconds under load. An arm that finishes its steps sooner has fewer such seconds, so the rule leans against the faster side.

This changes nothing above: the draws stay void and are not scored again. A floor that counts only the timed steps has to be registered before a later box.

## What it covers

One RTX 5090, one host CPU (Intel(R) Xeon(R) 676X), TC1's field recipe on Qwen3-30B-A3B at `ad44e777`, and the versions above. It says nothing about another recipe,
model, card or host, or another release of either project. Unsloth 2026.10.8 was no longer that project's newest release when this box ran. Amendment
69's and 79's readings stand beside it and are not divided into it.
