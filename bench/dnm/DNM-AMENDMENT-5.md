# Amendment 5 to lane DNM's plan: the padding is left out of the experts

**Written on 2026-12-29, after the fifth box and before the sixth (`dnm-5090-6`).** On [the fifth box](RESULTS-dnm.md) half of all positions in the trainer's micro-batches were padding, and a step's time followed its share of padding and not its length. Since then e4b has a switch that leaves the padding out of the experts, `E4B_TRAIN_PAD_EXPERTS=0`, off by default. It has only run in tests without a card.

**This box asks how much time the switch saves in e4b's own trainer, and whether the experts' gradients stay as near to fp32 as today's.**

## 1. The arms

| arm | `GNF4_DECODED_FROM_ROWS=on` | `E4B_TRAIN_PAD_MASK=0` | `E4B_TRAIN_PAD_EXPERTS=0` | |
|---|---|---|---|---|
| A | | | | today |
| C | yes | yes | | the two earlier switches |
| P | | | yes | the padding left out of the experts |
| Q | yes | yes | yes | all three |

The packages are two development commits: experts4bit-qlora `27ddca8c9eff805aff23e925950c9cb6405a3fc9` and grouped-nf4-gemm `d86d7b7bcac468ccb48780164fa1a9bc5c57fb8c`.

## 2. The times

The fifth box ran each setting in a process of its own, so its times decided nothing. **Now the arms take turns within one run of the installed trainer.** Its own loop makes every step, and its own clock times it (`TR1_CENSUS=1`).

- The trainer's stream hands out the same rows once for every arm. Between two steps the arm changes.
- The trainer starts with the padding left out. In arms A and C its question for the real places is answered with none, as for a micro-batch without padding. In arms C and Q the forward is called without the mask, as the trainer calls it then. The kernels read their switch at every call.
- `LR=0`, and the adapters begin with small values in place of zeros. So all arms have the same weights, and every adapter works.
- The settings are the fifth box's: Qwen3-30B-A3B, alpaca, 4,096 positions a micro-batch at most, two micro-batches a step, both loops.

| loop | timed | each under the four arms |
|---|---|---|
| one by one | 24 groups of rows | twice, in two different orders |
| layer-major, experts offloaded | 20 groups of rows | once |

- A group is one step's two micro-batches. Every arm comes equally often at every place, and equally often behind every other. Two groups come before and are not counted.
- What is judged is what an arm saves within a group. The two passes of a group are one answer. The interval is the two-sided 95 % one over the groups.
- **A group's turn counts** if all four arms made it, the host's others used 12 cores or fewer in the middle, and no step made more forwards than one and its recompute. Layer-major checks itself with more of them at the first micro-batches of a kind. There have to be at least 16 groups.
- **Every step has to show its arm:** the route of its frozen products (in C and Q decoded once wherever a micro-batch gives the experts 2,048 rows or more), the mask that every attention module got, and exactly the padding of its micro-batches left out of every expert call, in the recompute too.
- Every loss has to lie within 10 % of A's on the same rows, and an arm's mean within 3 %.
- The length of the whole gradient has to lie within 10 % of A's on the same rows. That also covers the recompute.

## 3. The gradients

As in [Amendment 3](DNM-AMENDMENT-3.md), on the trainer's own rows. What the experts of A got is taped once, and then they run on just that under A, P and Q, and in fp32 with every position.

- 9 pairs of full micro-batches with padding, that the times don't use. There have to be at least 8.
- Every second layer, 24 in all. Three arms of all 48 would need more memory than the machines have.
- **The experts' adapters:** the middle distance of each over the pairs has to hold all five bars of the plan, 1.5 times and 2 times A's. Each pair by itself has to hold the three bars of 1.5 times.
- **On the first pair also** what the experts gave out at the tokens, and what they passed down to the tokens and to the routing weights. There the plan's bars for a few hundred hold.
- A missing gradient or a broken bar of 1.5 times is `WORSE THAN A`. A broken bar of 2 times is `CANNOT TELL`. Otherwise an arm is `AS NEAR AS A`.
- **Planted:** one expert's adapter a tenth too strong, in P. It has to read more than 2 times A's furthest.
- Attention, router, norms and head see every position in every arm, so nothing is measured on them. C was judged on the fourth box.

## 4. The verdict

For each loop, three questions: the padding left out alone (P against A), the same beside the two earlier switches (Q against C), and all three (Q against A).

| verdict | when |
|---|---|
| `PAYS` | the whole interval is at 3 % of the time without it, or above |
| `PAYS LITTLE` | the whole interval is above zero |
| `NOTHING SHOWN` | the interval has zero in it |
| `COSTS TIME` | the whole interval is below zero |
| `NO YES` | the arm's gradients are not `AS NEAR AS A`, or were not read. The time is said |
| `NOT READ` | an arm did something else than its name says, or too few groups count, or a receipt is missing |

## 5. What follows

| the box says | then |
|---|---|
| the padding left out `PAYS` one by one | the switch may go into a release, off by default, once whole trainings have run with it set from outside. They are the next step |
| it `PAYS` beside the two earlier ones | those trainings run with all three |
| it is anything else than `PAYS` there, but it `PAYS` alone | they run with this one alone |
| `NO YES` | the gradients' own row decides. If they are `NOT READ`, nothing is decided |
| layer-major is anything else than `PAYS`, one by one `PAYS` | the switch's text says that it is of no known use there |
| one by one `PAYS LITTLE`, `NOTHING SHOWN` or `COSTS TIME` | it is not released, and the cause of the slow steps is looked for elsewhere |
| `WORSE THAN A` or `CANNOT TELL` | no release has it until the cause is known |
| `NOT READ` | nothing is decided |

A default needs whole trainings, whatever is said here.

**Reported, and decides nothing:** which way the adapters went at every call (one padded block, padded by groups of like size, or expert by expert), how many calls were decoded once, each arm's longest step, the peak of the card's memory, tokens a second, how the time follows padding and tokens in each arm, and a profile of A, P and Q.

## What is expected

1. **P saves 30 to 50 % of A, one by one.** The kernels then have half the rows. Padding tokens are alike, so in A they should all go to a few experts. The adapters' padded block is as wide as its largest expert, and beyond 2 GiB each expert is computed by itself. If that is the cause, A goes expert by expert in many calls and P in hardly any.
2. Q saves as much of C. About two thirds of the micro-batches have 2,048 tokens or more, and there all calls are still decoded once. In the others some are not. So the two earlier switches save somewhat fewer milliseconds beside P than beside A.
3. Layer-major saves less, 20 to 40 %, because it also moves the experts to the card.
4. The time of A follows the share of padding, and the time of P follows the tokens.
5. P holds no more memory than A.
6. Both arms are `AS NEAR AS A`, and no loss is more than 1 % from A's. The experts get the same tokens in the same order, and only the sizes of the blocks differ.

## 6. The box

- One RTX 5090, `dnm-5090-6`. It has to pass the plan's floors, and for 20 s others may keep no more than 12 of the host's cores busy.
- At most 1,500 s for the times one by one, then 900 s for the gradients and 1,080 s for layer-major. A part is not begun with less than 420 s left. With less than 3,600 s left at the door nothing is begun.
- What one part loses the others keep.
- A machine that is refused before anything of ours ran may be replaced. After that there is no other try without a new amendment.
