# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Less padding in a training loop that takes its rows in the data's own order and a fixed number of them a step.

``python -m experts4bit_qlora.train`` does not use this: its micro-batches already come from rows sorted by length."""


def pair_by_length(groups):
    """The rows of one optimizer step dealt out again, like lengths together: ``(groups, weights)``.

    ``groups`` holds one list of rows (``input_ids``, ``labels``) per micro-batch. The longest rows go to the micro-batch that held the
    longest one, the next longest to the next, and each keeps its number of rows. So the step trains the same rows, and no micro-batch
    is wider than it was. Where that would leave a micro-batch without a trained token, whose loss is nan, the groups stay as they came.

    **Use the weights.** ``weights`` is each micro-batch's share of the step's trained tokens: ``(loss * weight).backward()``, or the
    ``weights`` of :func:`~experts4bit_qlora.engines.layer_major.layer_major_step`. A micro-batch's loss is the mean over its own trained
    tokens, so with ``1 / len(groups)`` a row would count more or less depending on the rows beside it. With these weights every trained
    token of the step counts the same, paired or not. A loop that used ``1 / len(groups)`` before therefore trains on another weighting of
    its rows from now on. To compare paired with unpaired, give both these weights. A causal loss never predicts a row's first token, so
    that label is not counted.

    **Memory can rise.** Under ``E4B_CHUNKED_LM_LOSS=auto`` a micro-batch whose logits stay below 1 GiB keeps them whole until its backward.
    Pairing makes some micro-batches smaller, so more of them may do so, and ``layer_major_step`` holds all of a step's at once.
    ``E4B_CHUNKED_LM_LOSS=1`` takes every loss in chunks.
    """
    width = lambda rows: max(len(r["input_ids"]) for r in rows)  # noqa: E731
    left, out = sorted((r for g in groups for r in g), key=lambda r: len(r["input_ids"]), reverse=True), [None] * len(groups)
    for i in sorted(range(len(groups)), key=lambda i: width(groups[i]), reverse=True):
        out[i], left = left[:len(groups[i])], left[len(groups[i]):]
    count = lambda groups: [sum(t != -100 for r in rows for t in r["labels"][1:]) for rows in groups]  # noqa: E731
    trained = count(out)
    if not all(trained):
        out, trained = [list(g) for g in groups], count(groups)
    if not sum(trained):
        raise ValueError("pair_by_length: no row of this step has a label to train on")
    return out, [n / sum(trained) for n in trained]
