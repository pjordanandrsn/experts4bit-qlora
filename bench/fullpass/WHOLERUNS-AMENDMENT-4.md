# Amendment 4 to the whole runs' plan: does e4b's fast path round, or is it wrong?

**Written on 2026-12-26, after the development box's two gradient checks and before any calculation in fp32.** It adds one small box. The race waits for its answer.

**What happened.** On e4b's development box the check compared the fast path with e4b's own plain loop, on the documented start. 575 of 576 adapter gradients were within the bar of 0.03. One was not: the first half of the `gate_up` adapter of expert 16 in layer 4 was 0.045 away. The plain loop repeated itself exactly. All other distances were inside their bars: experts' outputs 0.0105, attention 0.0045, routers 0. By Amendment 3 the box wrote that down and went on. The receipt has distances only. So it can't say whether the fast path or the plain loop is the one further from the truth.

**No bar goes up because one run gave 0.045.** Instead the same gradients are calculated a third time.

## The third calculation

- It is e4b's plain loop in fp32: the stored 4-bit weights decoded to fp32, the adapters and the tokens lifted to fp32. In the tests it agrees with a separate fp64 calculation of one expert to 1 part in 100,000.
- It gets what each expert module was given in the fast path's own step, and that step's gradient of the module's output. **So it judges each expert module's calculation, and not what adds up over a step.** What both paths share, it can't judge: the stored weights, the router's choice, the adapters' form.
- For every expert's four adapters the receipt then has the size of the gradient in fp32, the number of tokens that the expert got, and three distances: fast path to fp32, plain loop to fp32, fast path to plain loop.

## The box

One RTX 5090, one start, three processes. Each runs the registered check unchanged and then the third calculation. No speed is measured, nothing is trained to its end and nothing is scored.

| process | settings | rows |
|---|---|---|
| again | the documented start | those of the development box, so that layer 4's expert 16 comes up again |
| other | those that the development box chose | the 48 rows after them |
| planted | the same | the first rows again, with Amendment 1 of `FULLPASS-PREREG.md`'s four faults in the fast path. The one for experts makes one expert's gradient 10% too large |

**The settings it chose** stand in `whole_exact.json`: micro-batches of 4,096 tokens, two for each update, and `keep_layers_under_gb` at 30. On these the same check found no gradient beyond 0.03, and the furthest was 0.018. So the one that stood out belongs to the documented start, and the first process reads that one.

## The rule

Adapters whose expert got no token are counted and left out before a distance is read. Then, in each process and without the planted adapter:

| compared: distance from fp32 | the fast path's may be | if more |
|---|---|---|
| the middle adapter's | 1.5 times the plain loop's | `FAULT` |
| the one that 99 of 100 stay within | 1.5 times | `FAULT` |
| the mean of the 1 in 100 furthest | 1.5 times | `FAULT` |
| the mean of the 25 furthest | 2 times | `CANNOT_TELL` |
| the furthest | 2 times | `CANNOT_TELL` |

- **Both means are over the same adapters on both paths,** the ones furthest off on either path. So the choice favours neither.
- **`ROUNDING`** needs all five in all three processes, and the planted error found at its own place at more than twice the plain loop's furthest. Anything else that is no `FAULT` is `CANNOT_TELL`.
- **A finding that is no distance** makes the reading `NOT_READ`: a missing gradient, a fused part that did not run, a plain loop that does not repeat itself. It is reported as a fault of its own kind.

**Why not simply look at expert 16.** That was the first proposal: a fault if the fast path is more than 1.5 times as far from fp32 as the plain loop, for the adapter that stood out. But it stood out because the two are far apart, and then one of them is usually much further off than the other. A simulation of rounding alone, with errors of the same size on both paths, calls that a fault in 22 to 56% of the cases. With the rule above, the three rows that say `FAULT` never did so in 1,600 made-up runs, and the two that say `CANNOT_TELL` did in 0 to 5% and 0 to 18%. Three processes are read, so with the heaviest tails the box could end undecided in a third to nearly half of the cases, though nothing is wrong. That costs another look and hides nothing. `python bench/wholeruns/whole_exact.py simulate` repeats it, with its seed. The tails of the real distances are not known, so these are examples and no error rates.

**What it can miss.** A fault in a few experts that is hidden among larger rounding errors. In the simulation, an error of 0.10 in 16 adapters was named in at least 80% of the runs for seven of the eight kinds of tail, and in 30% for the heaviest.

## What follows

- **`ROUNDING`:** e4b's settings stand as the development box chose them. Later checks of the experts' gradients, on the race's settings among them, use this rule in place of the bar of 0.03. The other kinds of modules keep their bars.
- **`FAULT`:** no race. The cause is looked for in e4b's fast path, and the finding is published with it.
- **`CANNOT_TELL`:** no race on it. The named adapters are looked into, and another reading needs an amendment.
- **"Few tokens" is a guess until then.** The table by tokens shows whether the two paths are further apart where an expert got few. It decides nothing.

**Predictions.** G1: `ROUNDING`. G2: the adapters beyond 0.03 belong to experts with fewer than 16 tokens. G3: expert 16 of layer 4 is again beyond 0.03 on the same rows.

**Limits:** 6,660 seconds for all steps, 1,200 of them for each process. The development box's check took about five minutes, and the third calculation has not been timed on a card.
