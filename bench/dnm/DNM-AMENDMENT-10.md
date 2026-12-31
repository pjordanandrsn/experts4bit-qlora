# Amendment 10 to lane DNM's plan: the adapters padded by buckets in short micro-batches too

**Written on 2026-12-29, before the box that it is for (`dnm-5090-11`).**

The kernels multiply all adapters of a layer in one batched product. For that every expert's rows are padded. There are two ways:

- **one block:** every expert is padded to the busiest one's rows,
- **buckets:** experts with similar numbers of rows share a block, so no block is wider than twice its narrowest expert.

Unset, `NF4_QLORA_PAD_BUCKETS` takes buckets from 16,384 routed rows on. With eight experts a token those are 2,048 tokens. That number lies between two sizes that were measured: at 32,768 rows buckets took 4.3 GB off the peak and 11 % off a step, and at about 4,000 rows they weren't better.

**The earlier boxes point the other way for short calls.** TC1's amendment 49 asked it at about 4,000 routed rows a call (9,040 at most), on two boxes. It ended without a verdict, because the runs with one block lay too far apart. The runs with buckets didn't, and in all four comparisons buckets were slower: by 17 and 28 % with the shipped settings, by 7 and 6 % with the matched ones. That was before the kernels had their compact node for buckets, and the calls were shorter than most here (3,800 to 13,800 rows at 2,048 places, about 10,400 in the mean).

**Since the padding is left out of the experts, more calls are short.** A micro-batch of 4,096 places has about 1,950 tokens, and one of 2,048 places, the trainer's own default, about 1,300. On the sixth box:

- a micro-batch below 2,048 tokens took 159 ms more than the line that the longer ones follow, with the padding left out alone (standard error 15 ms), and 230 ms more with all three switches (28 ms). This was found in the receipts afterwards and wasn't planned,
- by its counts of the experts' tokens, two micro-batches taken together, one block would hold 5.7 times the real rows, and buckets 1.35 times.

The one block is the likeliest cause of the 159 ms. It isn't the only thing that changes at this border:

- With the three switches short calls also lose most of the decoding once per expert, which needs 128 rows for each expert. That is about the 70 ms between the two numbers, and buckets can't give them back.
- Calls with buckets have another node in the backward than calls with one block. So a saving here is one of `NF4_QLORA_PAD_BUCKETS=1` as it is built, and not of the smaller padding alone. This box can't tell the two apart.

[Amendment 8](DNM-AMENDMENT-8.md) said that every micro-batch costs 355 ms whatever is in it. That was wrong. With a term for the tokens in short micro-batches the fixed part can't be told from zero one by one: 25 ms, with a standard error of 80.

**This box asks whether buckets in every call make short micro-batches cheaper, and whether the adapters' gradients stay as near to fp32.** `NF4_QLORA_PAD_BUCKETS=1` exists in the kernels and is off. No package code changes.

## 1. The times

e4b's own trainer, one by one, as on the sixth box ([Amendment 5](DNM-AMENDMENT-5.md)): four arms take turns inside one training, on the same rows and with the same weights.

| arm | settings | buckets |
|---|---|---|
| A | today's | from 2,048 tokens on |
| P | today's | in every call, `NF4_QLORA_PAD_BUCKETS=1` |
| Q | the three switches: `GNF4_DECODED_FROM_ROWS=on`, `E4B_TRAIN_PAD_MASK=0`, `E4B_TRAIN_PAD_EXPERTS=0` | from 2,048 tokens on |
| C | the three switches | in every call |

| `TOKEN_BUDGET` | micro-batches | tokens in one | short ones | what is new for whom |
|---|---|---:|---:|---|
| 2,048 places | 24 groups of two, twice each | about 1,300 | all | A and P differ, Q and C differ |
| 4,096 places | 24 groups of two, twice each | about 1,950 | a third, once the padding is left out | Q and C differ. A and P do the same, so their difference shows how well the clock reads zero |

- A group counts under the same rules as in Amendment 5, and at least 16 groups are needed.
- **What is new in the check of a step:** the kernels' own counts have to show its way. An arm with buckets has no call with one block. An arm without has buckets in long micro-batches only. A block of more than 2 GiB goes expert by expert in every arm.
- At 2,048 places a profile of Q and one of C are taken behind the timed groups.

**Three questions are judged:** what buckets save beside the three switches (Q against C), what they save with today's settings (A against P), and what all four settings save (A against C).

| verdict | when |
|---|---|
| `PAYS` | the whole 95 % interval of what is saved is at 3 % of the time or above |
| `PAYS LITTLE`, `NOTHING SHOWN`, `COSTS TIME` | as in the lane's plan |
| `NO YES` | an arm of the question isn't as near to fp32 as today's |
| `NOT READ` | too few groups, or a step that isn't what its arm says |

## 2. The gradients

As in Amendment 5: 9 pairs of micro-batches from the trainer's own stream, every second layer, each arm's gradients of the experts' adapters held against fp32, and a planted fault that has to be seen. A reading needs at least 8 pairs. What is different:

- The arms are A, P and C.
- **The micro-batches have 2,048 places.** With 4,096 P would do the same as A, because its calls are long there.
- **The kernels' counts have to show here too which way the adapters of each arm went.** Otherwise the pairs are `NOT READ`.
- An arm that is `AS NEAR AS A` has gradients as near to fp32 as today's, by the lane's own bars.

## 3. What follows

| the box says | then |
|---|---|
| buckets `PAYS` beside the three switches at a budget, and its gradients are `AS NEAR AS A` | the trainer's text may name `NF4_QLORA_PAD_BUCKETS=1` for that budget, with the time and the memory. A lower number of rows from which buckets start by themselves is then worth a plan of its own, for calls of the sizes measured here and no shorter ones |
| `PAYS` with today's settings too | the same without the switches |
| `PAYS LITTLE`, `NOTHING SHOWN` or `COSTS TIME` | nothing is recommended for that budget, and what makes short micro-batches dear is still open |
| `NO YES` | nothing is recommended |
| `NOT READ` | nothing is decided |

No default changes without the owner. **What this can't see:** a whole training, other models, other cards, adapters in fp32, for which the kernels round the one block's size up, and packed rows without padding.

## What is expected

1. **At 2,048 places: `PAYS` is likelier than not, and not sure.** By the sixth box buckets could save 60 to 130 ms of about 640 beside the three switches (10 to 20 %), and 160 at most. By TC1's boxes they could cost as much. With today's settings they save more, because there the padding goes to the same few experts and makes the one block wider still.
2. **At 4,096 places: 30 to 70 ms of about 840 beside the three switches (3 to 8 %),** since a third of the micro-batches is short. `PAYS` isn't sure there. A against P: nothing.
3. **The gradients `AS NEAR AS A`.** Every real row is multiplied by the same numbers, and only the products' shapes change. Most calls of these pairs are too short to be decoded once, so C says little about buckets together with that.
4. The peak falls by about 1.5 GB for C against Q at 4,096 places. On the sixth box it was 23.8 GB for steps without a short micro-batch and 25.3 GB with two.
5. **What speaks against it,** beside TC1's boxes: a call has about nine buckets in place of one block, and so more and smaller products to launch. On a slow host that may cost what the card saves.

## 4. The box

- One RTX 5090, `dnm-5090-11`, with the same two commits as on the eighth and the ninth box: experts4bit-qlora `f506c0a8c8898649213a80d7ca9045ce63b40854` and grouped-nf4-gemm `d86d7b7bcac468ccb48780164fa1a9bc5c57fb8c`. It has to pass the plan's floors, and for 20 s others may keep no more than 12 of the host's cores busy.
- In this order: the times at 2,048 places (900 s at most), the gradients (900 s), the times at 4,096 places (1,200 s). None is begun with less than 420 s left. With less than 2,700 s left at the door nothing is begun.
- What one part loses the others keep.
- A machine that is refused before anything of ours ran may be replaced. After that there is no other try without a new amendment.
