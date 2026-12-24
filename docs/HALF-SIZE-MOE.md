# Training a half-size MoE

A published mixture-of-experts model can be cut to half its experts and still be trained with this package. The cut model
loads in 13.3 GB instead of 21.8 GB. This page says what the cut is, how to train it, and what it costs.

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
| Estimate for training, rank 2, 512 tokens per micro-batch | 24.1 GB | 15.3 GB |

The estimate reads the experts from the model's own config: `estimate_qlora_footprint(describe_moe("./qwen3.6-half"), QLoRASetup(r=2), tokens_per_microbatch=512)`.

## Score

**Score against the whole model after training: _blank until the registered test reports._**

One earlier run is published: trained on SQL, the cut answered 563 of 800 questions right against 588 for the whole model, and it
missed its bar, because its held-out loss fell 80% as far as the whole model's where 90% was required ([result](../bench/rct/RESULTS-rct.md)).

## An adapter belongs to its base

An adapter trained on 128 experts is refused on the 256-expert model, and the reverse, by inference and by the server. An
adapter file with attention LoRA alone records the number, because its shapes do not show it. Files without that record, as
older releases wrote them, load as they did, with a log line that says the base's size cannot be checked.

A folder whose config and weights disagree on the number of experts is refused at load.
