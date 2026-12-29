# Lane DNM, results: both changes save time, and neither gets a yes yet

**Read on 2026-12-29.** The [plan](DNM-PREREG.md) and its [Amendment 1](DNM-AMENDMENT-1.md) were public before this box ran. It alone decides. Kit: `59f3c1f21`.

**The verdict, by the plan's rules: `NO YES` for decoding an expert once and for leaving out the padding mask.** The times alone would say `PAYS` for both. The gradients say `CANNOT TELL`, because of one expert out of about 23,300 adapter gradients. No speed is claimed from this page, no default changes, and nothing of it is in a release.

## The times

Qwen3-30B-A3B, one RTX 5090, micro-batches of about 3,800 positions, 16 cycles over 8 blocks of rows, learning rate 0. In ms a micro-batch:

| arm | time | the change | saves | 95 % interval |
|---|---:|---|---:|---:|
| A, today | 1,340 | | | |
| B, each expert decoded once | 1,140 | decode once | 200 | 196 to 203 |
| C, and no padding mask | 1,037 | no mask | 104 | 89 to 119 |
| D, and chunks of 64 MiB | 1,036 | smaller chunks | 0 | −5 to 6 |

C against A is 304 ms (290 to 317), 23 % of today's time. Memory and the number of kept layers are the same in all four.

**Decoding once costs time on short micro-batches:** 65 ms of 255 at 512 positions and 14 of 440 at 1,024. At 2,048 it saves 41 of 884. So it could only ever be chosen by length.

The mask does what was expected of it: without it PyTorch takes its flash kernel, and the attention's time on the card goes from 112 to 29 ms.

## The gradients

| against fp32 | today's furthest | decoded once | bar |
|---|---:|---:|---:|
| experts' adapters: the middle one | 0.0048 | 0.0051 | 1.5 times |
| the 1 in 100 furthest, mean | 0.0075 | 0.0087 | 1.5 times |
| the 25 furthest, mean | 0.0102 | 0.0133 | 2 times |
| **the furthest** | **0.0160** | **0.0338** | **2 times** |

All other bars hold in all seven groups. The three arms share this one number, because all three decode once.

**The plan asks to look into the module that is named before anything is built.** It is the `gate_up` adapter of expert 103 in layer 18, with 244 tokens:

| distance from fp32 | today, first box | decoded once, first box | today, this box | decoded once, this box |
|---|---:|---:|---:|---:|
| its first half (A) | 0.0227 | 0.0224 | 0.0160 | 0.0338 |
| its second half (B) | 0.0102 | 0.0198 | 0.0107 | 0.0252 |

- It is the furthest expert on both boxes, and on today's path as well. Something about it is sensitive to rounding whatever the path.
- It is not a small gradient that makes a small error look large. The gradient is three times the layer's median, and the error 7 to 20 times the median, on both paths.
- **Decoding once is about twice as far off in three of the four readings.** That is a pattern and not one unlucky draw, so the verdict stands.
- A likely cause: this route rounds the weights to bf16 before it multiplies, and today's does not. An expert that gets one very large activation would show that most. **Not shown here.**

**The mask is not what is in doubt.** In the attention's three groups, C is within 2.1 % of today's distances. It has no yes because it was only tested on top of decoding once. The plan says what follows: an arm of its own, on today's route.

## The losses

Mean distance from the losses in fp32, over 32 updates (mean loss 0.4408): today 0.0054, decoded once 0.0041, and without the mask as well 0.0037. All arms are `AS NEAR AS A`. Without the mask the loss is 0.0041 higher than today's, as on the first box, and nearer to fp32.

## The first box beside it

Its times of B, C and D were opened after this box had decided. They are 199 ms for decoding once and 104 ms for the mask. **Both boxes ran on the same machine,** so this shows that the reading repeats, and nothing about other machines.

## Against the forecast

| ms a micro-batch | expected | read |
|---|---:|---:|
| the frozen experts' products, today | 675 | 554 |
| the same, decoded once | 379 | 327 |
| the attention, with and without the mask | 146 and 21 | 112 and 29 |
| a micro-batch with both changes | 920 | 1,037 |

Today's input gradient takes 5.6 ms a layer, so of the three earlier readings the one of 6.0 was nearest. The saving fell short because today's products were cheaper than thought.

## What follows

- The kernels' switch that decodes once from a length on, and the trainer's `E4B_TRAIN_PAD_MASK=0`, exist on development branches. Both are off by default, and neither is recommended.
- The next reading has to give the mask an arm on today's route, repeat the gradients over several different batches, and record how large the activations are that reach expert 103 of layer 18.

**Not tested:** another machine, another card, another model, a whole training, and what small differences add up to over many steps.
