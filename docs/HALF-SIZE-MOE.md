# Training a half-size MoE

A published mixture-of-experts model can be cut to half its experts and still be trained with this package. The cut model
loads in 13.3 GB instead of 21.8 GB. Trained on SQL it scored within 4.5 points of the whole model, the margin set before the
test, and the gradients of 0 of 5 runs broke down, as with the whole model. This page says what the cut is, how to train it, and
what was measured.

## The model

| | |
|---|---|
| Model | [`Nickyang/Qwen3.6-35B-A3B-RAZOR-19B-A3B-E128of256`](https://huggingface.co/Nickyang/Qwen3.6-35B-A3B-RAZOR-19B-A3B-E128of256), revision `d897617a6431c5c8fca70fd646cb14f7632162e8` |
| What it is | Qwen3.6-35B-A3B with 128 of the 256 experts of each layer kept. The kept weights are the original ones; nothing was trained |
| Who made it | The authors of *RAZOR: Pruning Replaceable Experts in LLMs* ([arXiv 2609.30465](https://arxiv.org/abs/2609.30465)). It is not ours |
| Licence | Apache-2.0, as its model page states. The texts used to choose the experts have their own terms, listed there |

## Train it

Download the pinned revision, then point `MODEL` at the folder. The trainer takes no revision itself.

```bash
hf download Nickyang/Qwen3.6-35B-A3B-RAZOR-19B-A3B-E128of256 \
  --revision d897617a6431c5c8fca70fd646cb14f7632162e8 --local-dir ./qwen3.6-half
MODEL=./qwen3.6-half python -m experts4bit_qlora.train
```

Nothing else is special. The log names the base's size: `quantized experts on 40/40 MoE layers (128 experts each)`.

## Memory

| | whole, 256 experts | cut, 128 experts |
|---|---|---|
| Loaded, NF4 experts resident, rank-2 adapters ([logs](../bench/nmoe/receipts/nmoe-5090-1-r1)) | 21.75 GB | 13.30 GB |
| Most allocated in training: rank 2, experts and attention, up to 2,048 tokens per micro-batch ([result](../bench/hsr/RESULTS-hsr.md)) | 27.3 GB | 17.3 GB |
| Most reserved in the same runs | 27.7 GB | 17.8 GB |

## Score

Both models were trained on SQL five times, with new seeds, and tested on 2,304 questions ([result](../bench/hsr/RESULTS-hsr.md)).

| mean of five runs | whole, 256 experts | cut, 128 experts |
|---|---|---|
| right answers | 73.0 % | 73.6 % |
| runs whose gradients broke down | 0 of 5 | 0 of 5 |
| training tokens per second, RTX 5090 | 1,215 | 1,405 |

The cut starts lower and catches up: untrained, 533 against 562 of the first 800 questions are right. After training the
difference is 0.6 points, with one-sided 95 % bounds of 2.1 above and 0.8 below the whole model, and the gradients of 0 of 5 runs
broke down for either. So the cut is not shown to be better, and it is shown to lose less than 4.5 points.

- **One task, one recipe, one cut.** Training was not measured on another task, or on a 24 GB card.
- **Untrained, the cut loses on LeetCode problems** ([result](../bench/mcr/RESULTS-mcr.md)). Of 2,077 LeetCode problems the whole
  model solved 76.3 % and the cut 62.9 %, with thinking off and at most 1,024 tokens an answer, a limit the cut ran into nearly three
  times as often. On math and on shorter code tasks it lost 1.2 to 3.2 points. Whether training closes the gap was not tested.
- **Measured before release 0.61.0**, whose loader and training path have changed since. The test was not repeated.
- **An earlier single run missed its bar** ([result](../bench/rct/RESULTS-rct.md)). The score met it, 563 against 588 of 800 right.
  The held-out loss fell 80 % as far as the whole model's, where 90 % was required. In the five runs it fell 80 to 82 % as far, so they
  would miss that bar too, though it was not a bar of this test: the cut starts at a lower loss, 0.506 against 0.587, and ends about where
  the whole model does. The earlier run's gradients also broke down for a while. That did not come back, and its cause is not known.

## An adapter belongs to its base

An adapter trained on 128 experts is refused on the 256-expert model, and the reverse, by inference and by the server. An
adapter file with attention LoRA alone records the number, because its shapes do not show it. Files without that record, as
older releases wrote them, load as they did, with a log line that says the base's size cannot be checked. A log line also says
when a model's own layers differ in their number of experts: then no adapter is checked.

A folder whose config and weights disagree on the number of experts is refused at load.
