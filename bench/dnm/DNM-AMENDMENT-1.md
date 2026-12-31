# Amendment 1 to lane DNM's plan: the losses get a bar that fits them, and fp32 as their judge

**Written on 2026-12-26, after the first box (`dnm-5090-1`) and before the second (`dnm-5090-2`), which decides.** The arms, the gradients' rule, the turns, the verdicts and "What follows" of [the plan](DNM-PREREG.md) stay as they are.

## What happened

The first box ran to its end. The gradients of B, C and D were `AS NEAR AS A` in all seven groups. No change got a time, because the plan wants every single loss within 3 % of A's, and some were up to 3.8 % away.

That bar was wrong. It was set without knowing how far rounding alone moves the loss of one update. Every arm repeated its own losses exactly, so the differences come from the arms and not from chance in a run. Over the 32 updates, with a mean loss of 0.4382 in A:

| | mean difference | 95 % interval | higher in | beyond 3 % |
|---|---:|---:|---:|---:|
| B against A | +0.0009 | −0.0015 to +0.0033 | 19 of 32 | 1 of 32 |
| C against A | +0.0041 | +0.0017 to +0.0066 | 25 of 32 | 3 of 32 |
| C against B | +0.0032 | +0.0010 to +0.0054 | 22 of 32 | 3 of 32 |

D had C's losses exactly. **So leaving out the mask may raise the loss a little, by about 0.9 %, and not by chance.** That is asked below, not waved through.

**What was known when these bars were chosen:** the losses above, the gradients and A's own times. The long turns' times of B, C and D were not opened. But the reading printed B against A on the three short lengths, where the losses are not checked, and the author of this text had seen those lines. The bars were set by someone who had not.

## 1. What shows that the arms did the same work

| | the plan | now |
|---|---|---|
| the loss of one update, against A's | within 3 % | within 10 % |
| the mean loss of all timed updates, against A's | no bar | within 3 % |
| the layers kept in each micro-batch | reported | the same as A's |
| rows, positions, route, mask and chunks | as counted | unchanged |

An arm that breaks one of these gets no time, and now none on the short lengths either.

## 2. Which arm's loss is right?

After the gradients, the same process takes the loss of the same 32 updates once more: forward alone, by e4b's plain path, with the whole model in fp32, and with the mask. The adapters add nothing, as in the timed turns.

For every arm the reading then has the difference from fp32, with its sign and without, as means over the updates with 95 % intervals. An arm gets **no yes** if

- its mean distance from fp32 is more than twice A's, or
- its losses are higher than fp32's with an interval above 0, and A's are not.

Its times are still told, as `NO YES`, and the cause is looked for before anything is built. The same holds if this part could not be read: with fewer than 16 updates, or if A itself is more than 3 % of the loss away. How far each arm lies from A is reported and decides nothing.

There is no forecast for this part.

## 3. The box

- One RTX 5090, `dnm-5090-2`, with the whole plan again. **It alone decides.** The first box's times may be opened afterwards and stand beside it.
- Three machines of the plan's list. Their list has the sha256 `1924a8c6f73f045b23683f542b3d18a61a7d3083622af47d66123f39e899433d`.
- At most 1,200 s for the gradients with the losses in fp32, and as before 1,500 s for the times. With less than 3,600 s left at the door nothing is begun.
- A machine that is refused before anything of ours ran may be replaced. After that there is no other try without a new amendment.
