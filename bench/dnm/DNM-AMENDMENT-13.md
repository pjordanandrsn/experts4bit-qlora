# Amendment 13 to lane DNM's plan: whole decoder layers kept instead of recomputed, in e4b's own trainer

**Written on 2026-12-29, before the box that it is for (`dnm-5090-15`).**

Gradient checkpointing runs every decoder layer twice: once forward, and once more in the backward. `keep_layers_under_gb` keeps the last layers of a micro-batch instead, as many as fit under a limit of allocated memory. How many that is comes from a formula and the micro-batch's size. [Lane KBL](../kbl/RESULTS-kbl.md) measured it on this card in a loop of its own: 16 to 18 % off a step under 24 GB, with the same gradients, byte for byte.

**Until now `python -m experts4bit_qlora.train` had no switch for it.** `E4B_TRAIN_KEEP_LAYERS_GB` is new, and off by default. KBL's number says little about it here:

- KBL's micro-batches had 360 to 760 places in the middle, and 73 % of the layer passes were kept. The trainer's have up to 2,048 by default, and fewer layers fit.
- The padding is now left out of the experts, and so a recompute costs less than it did there.
- In KBL a compact form of the adapters was on in one arm only, and how much of the gain was its own wasn't measured. Here it plays no part: with buckets in every call the kernels don't read that setting.

**This box asks what the setting saves beside this lane's four settings, whether the memory stays under the limit, and whether the gradients are the same bytes.**

## 1. The arms

All four have `GNF4_DECODED_FROM_ROWS=on`, `E4B_TRAIN_PAD_MASK=0`, `E4B_TRAIN_PAD_EXPERTS=0` and `NF4_QLORA_PAD_BUCKETS=1`.

| arm | beside them | what it is |
|---|---|---|
| A | nothing | every layer is recomputed |
| Q | nothing | A once more: how well the clock reads zero |
| P | `E4B_TRAIN_KEEP_LAYERS_GB=26` | as many layers as fit under 26 GB |
| C | `E4B_TRAIN_KEEP_LAYERS_GB=28` | as many as fit under 28 GB |

PyTorch's cache and CUDA's own memory come on top of a limit. In KBL that was about 2.2 GB (1.5 reserved and not allocated, and 0.7 estimated for CUDA). The card has 33.6 GB in the same unit. So 28 GB leaves about 3 GB free. 30 would leave about 1.4 and isn't tried.

## 2. The gradients

A process of its own for each token budget, with the trainer's deterministic mode (`E4B_TRAIN_DETERMINISTIC=1`). **Without it a step doesn't repeat itself on a card:** on the thirteenth box the same step with the same setting had another length of its gradient in up to 4 of 24 groups, each time by one place of its 16-bit number.

- For each of the two token budgets four groups of rows, two micro-batches each. At 4,096 places some micro-batches have products that are decoded once. At 2,048 more layers are kept.
- For each group A makes the first step and the last one, and the others are in between. The weights don't change (the learning rate is 0).
- The gradients of all 576 adapters are held against A's, byte for byte, before they are clipped.

| verdict | when |
|---|---|
| `SAME BYTES` | in every group |
| `OTHER BYTES` | in one group or more |
| `NOT READ` | A's two steps differ in a group, a step isn't what its arm says, or P or C kept no layer in any of the groups |

## 3. The times

As in [Amendment 10](DNM-AMENDMENT-10.md): e4b's own trainer, one by one, and the four arms take turns inside one training, on the same rows and with the same weights. This part runs without the deterministic mode, as a user's training does.

| `TOKEN_BUDGET` | micro-batches | layers that the formula keeps, of 48, in the mean |
|---|---|---|
| 2,048 places | 24 groups of two, twice each | 17 under 28 GB, 7 under 26 GB |
| 4,096 places | 24 groups of two, twice each | 12 under 28 GB, 7 under 26 GB |

- The numbers of layers are computed on the thirteenth box's rows, which this box takes too.
- A group counts under the same rules as before, and at least 16 groups are needed.
- **The orders are new:** `AQCP`, `QAPC`, `CPAQ`, `PCQA`. Every arm is once at every place. A step with kept layers may leave the card's memory in a state that costs the next step time. In the earlier orders A would carry most of that. Here A follows such a step in one of four turns only, and Q in two. How much longer a step of A or Q takes behind kept layers is published.
- **What is new in the check of a step:** the card's program writes down how many layers each micro-batch kept. All other counts have to fit to that number: the runs of the layers, the padding that was left out, and the adapters' calls. Arms A and Q may keep none.

**Two questions are judged:** what the setting saves under 28 GB (A against C), and under 26 GB (A against P).

| verdict | when |
|---|---|
| `PAYS` | the whole 95 % interval of what is saved is at 3 % of the time or above, and still is after taking off what Q differs from A in the mean, whichever way |
| `PAYS LITTLE`, `NOTHING SHOWN`, `COSTS TIME` | as in the lane's plan. A saving that Q's difference takes below the bar is `PAYS LITTLE` |
| `OVER ITS LIMIT` | in any step of the training, counted or not, the arm had more allocated than its limit, or one of its steps ran out of memory. The limit is then not one, whatever the time says |
| `NO YES` | the arm's gradients at this token budget aren't `SAME BYTES` |
| `NOT READ` | too few groups, a step that isn't what its arm says, or no reading of Q. Also if a step of A or Q runs out of memory |

## 4. What follows

| the box says | then |
|---|---|
| `PAYS` for a limit at a token budget | the trainer's text may name `E4B_TRAIN_KEEP_LAYERS_GB` with that limit for that budget on a card of 32 GB, beside the four settings, with the time and the memory |
| `PAYS` for both limits | the text names the one that saves more, and says what the other one saved |
| `PAYS LITTLE`, `NOTHING SHOWN` or `COSTS TIME` | nothing is recommended for that limit and budget, and the changelog says what was measured |
| `OVER ITS LIMIT` | nothing is recommended for that limit, and the formula is looked at before anything else is |
| `NO YES` | nothing is recommended, and the help text says that the gradients aren't the same with the padding left out, until the cause is known |
| `NOT READ` | nothing is decided |

No default changes without the owner. **What this can't see:** a whole training, today's settings without the other four, other models, cards with less memory, and rows longer than those of alpaca. A whole training isn't needed to see whether it learns as much if the gradients are the same bytes.

## What is expected

1. **`SAME BYTES` for all three, at both budgets.** On a processor, with the tiny model of the tests, they are. No run on a card has had the deterministic mode together with the four settings. If an operation refuses it, there is no reading and no yes.
2. **At 2,048 places: under 28 GB `PAYS`, with 7 to 11 % saved.** A micro-batch takes about 660 ms with the four settings. The frozen products of one run through all layers take about 125 ms of the card's time, and with the adapters, the attention and the routing about 170 to 200. That is 3.5 to 4.2 ms for each kept layer, and KBL read 2.8 to 3.5 for shorter micro-batches. Under 26 GB 25 to 30 ms, about 4 %, and `PAYS` isn't sure.
3. **At 4,096 places: under 28 GB 6 to 9 % of about 800 ms,** and about 4 % under 26 GB.
4. Q against A: nothing.
5. Under 28 GB at most 28.0 GB allocated and about 29.5 GB reserved. In KBL the peak was 0.2 GB under its limit. On the thirteenth box, without kept layers, the closest peak was 0.08 GB below the formula. So both limits should hold, but only just.
6. **What speaks against it:** the formula prices a layer with its padding. More would fit than are kept, so this isn't the most that keeping can save.

## 5. The box

- One RTX 5090, `dnm-5090-15`, with experts4bit-qlora `ce0bcda7f612523e77f8031fc0f5c36ad47095ba` and grouped-nf4-gemm `d86d7b7bcac468ccb48780164fa1a9bc5c57fb8c`. The first is the newest commit of this branch's package, with the new switch. The other boxes' was older. In all four arms it no longer holds a micro-batch's output during the backward.
- It has to pass the plan's floors, and for 20 s others may keep no more than 12 of the host's cores busy.
- In this order: the gradients at 2,048 places (480 s at most), the times at 2,048 places (900 s), the gradients at 4,096 places (480 s), the times at 4,096 places (900 s). None is begun with less than 420 s left. 900 s for the install, as in [Amendment 11](DNM-AMENDMENT-11.md). With less than 2,100 s left at the door nothing is begun.
- What one part loses the others keep. But without the gradients at a budget there is no yes to its times.
- A machine that is refused before anything of ours ran may be replaced. After that there is no other try without a new amendment.
