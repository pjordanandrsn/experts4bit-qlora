# KML read: keeping layers saves 7 to 11 %, and nothing is recommended for a 32 GB card

**Question.** What does it cost and save to keep a layer's forward for the backward, on Qwen3-30B-A3B and one RTX 5090?

**Answer.** The last 16 layers kept whole bring a step from 2.40 to 2.14 s for 3.5 GB more. `E4B_MOE_KEEP_LAYERS` at all 48 layers was the setting that the docs might have
recommended. It ran the 60 steps and **ran out of memory on the longest text**, so no recommendation is made and no default moves.

| arm | what is kept | s a step, two draws | over D, four ratios | peak in the run | verdict |
|---|---|---|---|---:|---|
| D | nothing, today's defaults | 2.4017, 2.3925 | | 23.00 GB | |
| C | nothing, compact adapter form | 2.3693, 2.3821 | 0.987 to 0.996 | 23.00 GB | no bar |
| M24 | the MoE half of 24 layers | 2.2138, 2.2051 | 0.918 to 0.925 | 26.46 GB | INCONCLUSIVE: the bar is 0.90 |
| W16 | 16 whole layers | 2.1361, 2.1394 | 0.889 to 0.894 | 26.48 GB | PASS |
| M48 | the MoE half of 48 layers | 2.0679, one draw | not read | 29.90 GB | DOES NOT FIT |
| W32 | 32 whole layers | 1.9273, one draw | not read | 29.94 GB | DOES NOT FIT |

No arm meets this card's goal of 1.975 s with under 24.0 GB in the same run. Peaks are what PyTorch allocated.

**W16 is a measurement, not a feature.** The package has no setting that keeps a fixed number of whole layers.

Registered in [`KML-PREREG.md`](KML-PREREG.md) ([#2379](https://github.com/pjordanandrsn/experts4bit-qlora/issues/2379)), run on 2026-12-25 on one RTX 5090 with an EPYC 7702P:
[`receipts/kml-5090-1/`](receipts/kml-5090-1/README.md).

## Where M48 and W32 ended

Both finished the 60 steps, whose longest micro-batch has 1,130 positions, and then the first pass over the longest one that the text can form, 1,510 positions. The second pass, with the first
one's gradients held as in a real step, asked for 876 MiB with 595.69 MiB (M48) and 539.69 MiB (W32) free. Their times are single draws and describe those 60 steps only. No ratio is given.

## What a kept pass costs and saves

| | MoE half (M24) | whole layer (W16) |
|---|---|---|
| saved over C, ms a pass | 1.62 to 1.84 | 3.59 to 3.84 |
| held, kB for each padded position and layer | 126.8 | 191.6 |
| saved for each GB held, ms a step | 34 to 39 | 50 to 53 |

Whole layers gave more for a GB at the smaller budget. The larger one was not read, so the better kind is **not decided**. Short micro-batches come first: a kept pass holds memory in
proportion to its length and saves nearly as much time in a short one (3.3 to 3.8 ms) as in a long one (3.7 to 4.2 ms).

## Gradients

Seven readings of one step give six comparisons, one of them the reference against itself. Each is 576 of 576 adapters, the same bytes. That step reached 21,844 of the 24,576 expert
slices; for the other 2,732 it says nothing. Held-out loss moved by -0.0029 (M24) and +0.0006 (W16), within the 0.005 allowed.

**Missed predictions:** M48 and W32 were expected to fit, a kept MoE half to save 2.0 to 3.2 ms a pass, and the compact form alone to cost up to 3 %.

## Limits

One host, one model, one recipe, two draws an arm. Nothing here is about 24 GB cards, longer rows or fp32 expert adapters, and nothing compares with another trainer.

**Next:** a choice for each micro-batch by its length, under a memory limit, is registered as [#2387](https://github.com/pjordanandrsn/experts4bit-qlora/issues/2387).
