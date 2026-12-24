# What is left of an adapter after a merge into 4 bits

A merge adds the adapter's change to the stored NF4 weights and rounds to the nearest level again. A change smaller than half
the step to the next level is rounded away. So how much training survives depends on how strong the adapter is.

## One real adapter

OLMoE-1B-7B, rank 8, 200 steps, the adapter behind [`RESULTS-d0.md`](../RESULTS-d0.md), merged into its own NF4 base. The
first row covers all 6.4 billion expert weights. In the others the same change is made weaker, on layers 0, 7 and 15.

| strength | change / weight | changes smaller than half a step | change left after the merge |
|---|---|---|---|
| as trained | 8.2 % | 87 % | **72 %** |
| x 0.7 | 5.6 % | 94 % | 43 % |
| x 0.5 | 4.0 % | 97 % | **18 %** |
| x 0.35 | 2.8 % | 98 % | 5 % |
| x 0.25 | 2.0 % | 98 % | 2 % |
| x 0.1 | 0.8 % | 98 % | 2 % |

D0 read this adapter's loss after the merge as retained. That holds at this strength; it does not carry over to a light adapter.

## A tiny model, end to end

A 2-layer OLMoE with 8 experts, trained, saved, loaded and merged on a CPU, at six learning rates and three seeds. The last
three columns are the distance (KL, mean of the seeds) to the adapter served live; lower is better.

| change / weight | change left, merged into the stored weights | change left out | merged into the stored weights (default) | merged into the original weights |
|---|---|---|---|---|
| 0.4 % | 2 % | 0.0001 | 0.0001 | 0.0003 |
| 1.3 % | 2 % | 0.0011 | 0.0020 | 0.0023 |
| 4.2 % | 20 % | 0.0072 | 0.0046 | 0.0038 |
| 8.7 % | 76 % | 0.0558 | 0.0047 | 0.0053 |
| 14.0 % | 94 % | 0.18 | 0.0044 | 0.0073 |
| 34.9 % | 99 % | 1.39 | 0.0092 | 0.0148 |

- **From 4 % up**, both merges were closer to the live adapter than leaving the change out, in every seed.
- **At 0.4 % and 1.3 %**, merging into the original weights kept the change (98 % or more) and was still no closer than leaving
  it out, in any seed: the rounding noise moved the model more than the experts' change did.
- Only the strongest adapters had learned the new facts (27, 21 and 20 of 30). Both merges kept them, give or take one.

## What to do with a light adapter

- Load it without merging: `loggetta.load_adapter`.
- Or merge with `source="checkpoint"`, which adds the change to the original weights. That keeps the change on average, but the
  rounding noise can still outweigh a very light one, as in the first two rows above.

`merged_arena.write` warns when less than half of the change is left.

Two ideas that do not fix the merge are measured in [`../rotation`](../rotation/README.md).

## Limits

Only one real adapter was measured; the weaker rows are the same adapter scaled down, not lightly trained ones. No loss was read
on a real model here. INT4 and MXFP4 targets were not measured.

## Re-running

[`kept.py`](kept.py) and [`roundtrip.py`](roundtrip.py) need only a CPU; their outputs are in [`receipts/`](receipts/). The real
adapter and its base are not in this repository; `kept.json` holds their sha256.
