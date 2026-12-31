# DNM: on long micro-batches, does e4b's step get shorter if an expert is decoded once, and if the attention gets no padding mask?

- Pins: experts4bit-qlora `45ef056d8596a766cd1df095db8563a7cf2b4355` and grouped-nf4-gemm `fff2909bf4c3ed6ca2fc1582ab4876111a5b383b`, the two commits of the
  [whole runs'](https://github.com/pjordanandrsn/experts4bit-qlora/blob/b24998b9913366787da91f9569a5ccf95cd28ab8/bench/fullpass/WHOLERUNS-PREREG.md) development boxes. No package is changed. Install, proof, model, rows, floors and training loop are theirs too, and torch is 2.14.1.
- Issue: [#2403](https://github.com/pjordanandrsn/experts4bit-qlora/issues/2403). A run needs the maintainer's authorization on it. One box: `dnm-5090-1`.
- A change after registration is a dated amendment in its own file, written before the run it affects.

## Why

The whole runs train on real rows in micro-batches of up to 4,096 positions. e4b's kernels were tuned on short ones. From profiles of other lanes, two parts look dear at this length:

1. **The frozen experts are decoded again in every tile.** The longer the batch, the more tiles share one expert. grouped-nf4-gemm already has a route that decodes an expert once a call and then multiplies.
   It is not the default: [on short batches](../../docs/STATUS-RECORD.md) it made the step of this model 1.066 times as long.
2. **The attention gets a padding mask.** With it, PyTorch can't take its fastest kernel. Rows are padded on the right and attention looks back only, so no token ever sees a padded place.

This box asks what each is worth in a real step, and whether the gradients stay as near to fp32 as they are today.

## The arms

All have the settings that the development box chose: micro-batches of 4,096 tokens, two for each update, `attn_4bit`, `keep_layers_under_gb` 30.

| arm | what differs | asks |
|---|---|---|
| A | nothing: the whole runs' recipe | |
| B | `GNF4_TRAIN_GEMM=decoded` | B against A: decoding once |
| C | B, and the model is called without the mask | C against B: the mask |
| D | C with `GNF4_DECODED_MAX_BYTES=67108864` | D against C: do smaller chunks help, which fit the card's cache? |

An arm is a state of one process and one model. How many layers it keeps under the limit is priced for each arm with its own route. The mask's memory is priced in every arm, so C and D can't turn what they save there into more kept layers.

**The route's time here is an upper bound for this code.** Its memory for plans holds 64 entries and a pass of this model needs 96, so most are made again in the backward. It also makes several small uploads a layer where today's route makes one.

## 1. The gradients

The rule is the whole runs' newer one ([Amendment 4](https://github.com/pjordanandrsn/experts4bit-qlora/blob/b24998b9913366787da91f9569a5ccf95cd28ab8/bench/fullpass/WHOLERUNS-AMENDMENT-4.md)), taken to the attention as well. It doesn't ask for equal bytes: another route rounds differently.

- Arm A runs one forward and backward on two real micro-batches, both with padding, with seeded adapters. What each attention and each expert module was given is kept, and the gradient of its output.
- Every module then runs again on just that, under A, B, C and D, and last on e4b's plain path in fp32, with weights, adapters and tokens in fp32.
- Three things are compared with fp32: the gradients of the adapters, one expert at a time; each module's output, at the tokens; and the gradient it passes down. Experts and attention are judged apart, and so are the two gradients that an expert module passes down, to its tokens and to its routing weights: seven groups.
- In the middle of a group an arm may be 1.5 times as far from fp32 as A, and 2 times in the mean of the 25 furthest and in the furthest.
- The experts' adapters are about 24,000. There the 99th of 100 and the mean of the 1 in 100 furthest may be 1.5 times as far too. The other groups have 96 to 384 members, too few for that. There the 90th of 100 may be 1.5 times as far.
- **Planted:** one expert's adapter and one attention adapter, each a tenth too strong. Both have to read more than 2 times A's furthest.

| verdict on an arm | when | then |
|---|---|---|
| `AS NEAR AS A` | every bar holds in every group | its time is read |
| `CANNOT TELL` | only a bar of 2 times is broken, or a planted fault was not seen | its time is reported, as `NO YES` |
| `WORSE THAN A` | a bar of 1.5 times is broken, or a gradient is missing | **no time of it is named** |
| `NOT READ` | A's own middle is more than 0.03 from fp32, a module is missing, or an arm's counts are not its own | no time but A's is named |

**What an arm did is counted, not assumed,** in the gradients and in every turn of the times. An arm is void unless `decoded_fwd` and `decoded_dgrad` show its route, every attention module got the mask or got none, as the arm says,
at least one chunk was decoded for each product, and D decoded in more chunks than C. Without this, a setting that did nothing would look like a change that is worth nothing. (On a micro-batch without padding transformers leaves the mask out by itself. None of the 64 that are timed is one.)

**What this can't see:** what small differences add up to over many steps. With this route's weights, rounded to bf16, held-out loss at step 0 [once rose by 0.0094](../h2h-2026-10-02/tc1/RESULTS-tc1-decoded.md) on this model.
After 60 steps it was level: 0.0035 and 0.0022 lower, where two runs of today's route differ by 0.0027. No reference arm stood beside them.
So **a yes here is a yes to building it, not to a default.** A default needs whole trainings.

## 2. The times

- The whole runs' 480 rows in their order make 32 updates, in 8 blocks of 4. In a cycle every arm runs one block. The learning rate is 0, so all do the same work, and every loss has to be within 3 % of A's.
- 16 cycles count, after 2 cycles to warm up. The orders are `ABDC`, `BCAD`, `CDBA` and `DACB`: every arm is four times at every place, and behind every other. Every block comes twice, in two orders.
- A cycle doesn't count if others keep more than 12 cores of the host busy, whatever its times are. Up to 8 more are run in their place. For a time to be read, at least 12 have to count.
- A change's worth is the difference within a cycle, a micro-batch. The two cycles of a block have the same rows and count as one answer, so the 95 % interval is over the 8 blocks, or over 6 or 7 where cycles are lacking.

| verdict on a change | when |
|---|---|
| `PAYS` | the whole interval is above 3 % of A's time |
| `PAYS LITTLE` | the whole interval is above 0 |
| `NOTHING SHOWN` | the interval holds 0 |
| `COSTS TIME` | the whole interval is below 0 |

**From which length on?** The route has to be chosen by length if it is to be built. So A and B also run on the four real micro-batches nearest to 512, 1,024 and 2,048 positions, 8 pairs each.
The answer is the positions of the shortest from which on every longer kind saves time, and why it stops there: a length that was not read stops it too. For the whole runs it hardly matters: of their 408 micro-batches one is shorter than 3,000 positions. It is for users with short rows.

**Also reported for each arm:** the most memory it held, how many layers it kept, how often the allocator had to try again, and the card's time by kernel from a profile of its own.

## What is expected

Worked out from other lanes' profiles, for a micro-batch of 3,774 positions, in ms:

| | today | with the change |
|---|---|---|
| the frozen experts' products | 675 | 379 |
| the attention | 146 | 21 |
| a whole micro-batch | 1,340 | 920 |

1. B is 1.0 to 1.4 times as far from fp32 as A. In [lane RD1](../moegen/rd1/RESULTS-rd1.md) the route's products were 1.34 to 1.36 times as far ([receipt](../moegen/rd1/rd1-rp-5090-2/receipts/rd1.json)), and the bar is 1.5.
2. Decoding once saves 200 to 400 ms, leaving out the mask 80 to 140 ms.
3. A's attention runs PyTorch's memory-efficient kernel and C's runs flash. **Nobody has looked yet,** and the profiles say which.
4. Decoding once saves nothing at 512 and something at 2,048.
5. B holds at most 0.3 GB more than A.

D has no forecast: nobody has tried it.

**An open disagreement.** Today's input gradient at 4,096 positions should take 6.0, 8.2 or 10.0 ms a layer, by three earlier readings. If 8.2 is right, today's products take about 770 ms and not 675. A's profile settles it.

Measured and expected stand side by side in the reading, unless the card ran below 2,700 MHz.

## What follows

Only `PAYS` builds something, and what is built is off by default.

| the box says | then |
|---|---|
| decoding once `PAYS` | it is built: the route is chosen by the batch's sizes, from the length found here |
| no mask `PAYS` | it is built: the mask is left out where every row is padded on the right |
| only no mask `PAYS` | the same, but its worth is timed on today's route first, because no arm here has that |
| D `PAYS` against C | the smaller chunk goes with the route |
| `PAYS LITTLE`, `NOTHING SHOWN` or `COSTS TIME` | that change is not built, and the profiles say where the forecast was wrong |
| `CANNOT TELL` on the gradients | nothing of that arm is built before the named modules are looked into |
| `WORSE THAN A` on B | decoding once is not built as it is. The mask's worth is not read either, since C has B's route, and needs an arm of its own |
| `NOT READ` | nothing follows |

What both save together, C against A, is reported and decides nothing.

Whatever is built is checked again on its own, and nothing of this goes into a release that is already on its way.

## The box

One RTX 5090. The machines are named beforehand, and the sha256 of their list is `17ea8f1a871043b99a247ca55f08fa186c77f6e553c0c6397d33fcd595a52987`.

At most 900 s for the gradients and 1,500 s for the times. With less than 3,000 s left at the door nothing is begun. If the gradients fail the times still run, but without a finished receipt of the gradients no speed but A's is named.
A machine that is refused before anything of ours ran may be replaced. After that there is no second try without an amendment.

**Not tested:** other cards, other models, whole trainings, and how the times look on a card with less memory.
