# Two ideas for merging a light adapter into 4 bits: neither helps

A merge into the stored 4-bit weights loses most of a light adapter ([`../strength`](../strength/README.md)). Two published ideas were
tried on the same real adapter, on a CPU. Nothing was built.

| idea | what it does to the adapter's change | verdict |
|---|---|---|
| Rotate what `down_proj` reads, then round | keeps 99 %, and adds rounding noise to every weight | closed for merging |
| Keep the 4-bit codes, refit only the block scales | keeps 1.6 % at every strength | closed |

**For a light adapter, load it without merging:** `loggetta.load_adapter`.

## Rotation before the rounding

After [arXiv 2609.32429](https://arxiv.org/abs/2609.32429), from its text: a block Hadamard of 128, plus the six strongest directions of
the product moved into the part that a zero point absorbs. One layer (8 of 16) of OLMoE-1B-7B-Instruct, NF4 weights, `down_proj` alone.

Error: the squared distance of the layer's output to that of the adapter served live, in % of the output's square. **The layer's inputs are a
stand-in, see Limits.**

**As this package serves, with exact activations:**

| `down_proj` | strength 1 | 0.5 | 0.25 | 0.1 |
|---|---|---|---|---|
| its change left out | 0.56 | 0.14 | 0.04 | 0.01 |
| merged as today (keeps 74, 20, 2, 2 %) | **0.31** | 0.14 | 0.04 | 0.01 |
| merged with a rotation (keeps 99 % or more) | 0.54 to 0.55 | 0.54 to 0.56 | 0.54 to 0.55 | 0.53 to 0.55 |

The rotated weights are off their 4-bit grid, so every one of them is rounded again. That noise is the same at every strength, and never
smaller than what leaving the change out costs, give or take 0.02. Keeping the adapter beside a rotated base has the same noise.

**With 4-bit activations into `down_proj`, which this package does not do,** the rotation helps:

| `down_proj`, merged | strength 1 | 0.5 | 0.25 | 0.1 |
|---|---|---|---|---|
| as today | 1.59 | 1.40 | 1.29 | 1.25 |
| Hadamard alone | 1.00 | 1.09 | 1.04 | 1.15 |
| one rotation for the layer | 0.99 | 0.96 | 0.98 | 0.97 |
| one rotation per expert | **0.93** | **0.92** | **0.93** | **0.91** |

## New scales, old codes

After [arXiv 2609.04526](https://arxiv.org/abs/2609.04526), from its text. With its codes fixed, a block of 64 weights has one free
number, so the best fit follows 1/64 (1.56 %) of a change that does not point along the codes. Measured on four layers and every fourth
expert: **1.56 % at every strength**. Today's merge keeps 70, 18, 2.0 and 1.6 % there.

## Limits

- One adapter and one layer (four for the scales). The weaker strengths are the same adapter scaled down, not lightly trained ones.
- **The inputs are a stand-in.** The experts and the adapter are the Instruct model's; the layer's inputs and routing come from the plain
  OLMoE-1B-7B-0924 on WikiText-2 (12,288 tokens to fit, 4,096 held out). The share kept does not depend on them.
- The rotation starts from the stored 4-bit weights, as the merge does. Rotating the original weights was not measured.
- Weights are rounded to the nearest level; the paper uses GPTQ. MXFP4 was not measured, and no loss was read.

## Re-running

[`inputs.py`](inputs.py), [`rotation.py`](rotation.py) and [`fixed_codes.py`](fixed_codes.py) need only a CPU. Their outputs, with INT4 weights,
rank 8 and the whole expert in 4 bits, are in [`receipts/`](receipts/). The adapter and its base are those of
[`../strength`](../strength/README.md).

The predictions and the rule for closing the idea were written before the run. Two predictions missed: an adapter beside a rotated base was
expected to beat the merge, and they are equal; and the Hadamard alone was expected to bring most of the gain with 4-bit activations, which
it did not at the weakest strength.
