# VSQ: does a model trained with every speed setting answer as well as one trained without them?

**DRAFT.** Nothing is registered and no model has answered an item. The data were counted, by function and by overlap, to make the items. The pins marked OPEN are not chosen yet.

This is **not the recipe of the speed claim**. That one trains on four micro-batches of two rows a step. Here a step is one micro-batch of eight short rows, because the
path without speed settings pays by the micro-batch, about 13 s each in lane TC1, and hardly for its length. So this lane says nothing about gradient accumulation.

- Pins: experts4bit-qlora OPEN and grouped-nf4-gemm OPEN (the two releases that the lane asks about), torch 2.14.1+cu130, Triton 3.7.1, and the stack of `bench/kml/kml_box.py`.
- Model: Qwen3-30B-A3B at `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`. Card: one RTX 5090.
- Data: ViGGO (`GEM/viggo`, revision `c851cd5f`, CC BY-SA 4.0; Juraska, Bowden and Walker, 2019). The full revision and the three files' digests are in `vsq_reduce.py`, the items' in `vsq_items.json`.
- Work item: OPEN. A run needs the maintainer's authorization on it.
- After registration a change is a dated amendment in its own file, written before the run it affects.

## The question

The speed settings change the order in which numbers are added, and with it the last bits of every gradient. Their gradients and losses have been compared before. **Whether the trained
model answers as well has not.** The margin is fixed here, before any data: 2.5 points of the test score.

## The task

A sentence about a video game becomes its meaning, `function(attribute[value], ...)`. Made-up example: "Moss is a good puzzle game." is `inform(name[Moss], rating[good], genres[puzzle])`.

- **An answer is right** if its function, its attributes and all their values are the reference's. Order, case and spacing do not count. The first complete call counts, whatever stands before it.
- Printed beside it, never the verdict: the share that also keeps the reference's order, and the share that can be read at all.
- `vsq_select.py` makes the items: all 1,083 test sentences; 708 of 714 development sentences, without the six whose meaning is in the test; and 4,752 training sentences that share no
  sentence, no meaning (also with the two names left out) and no near copy with either. Of 5,103, 335 were near copies, 7 repeats, and 9 are the examples below.

Two of these rules were set after the data were counted, by overlap and by function, and **before any model had answered an item**:

| rule | why |
|---|---|
| a development sentence whose meaning is in the test is left out; the test stays whole | the published split repeats nine meanings between the two parts. The development sentences decide whether this task serves at all, so they must not be test sentences in other words |
| a meaning without a value, such as `request_attribute(esrb[])`, may be shared; its sentences may not | the whole set has ten, every one in the test. Otherwise nobody would be trained on that function, and the test asks for it 36 times |

The second rule could carry the result unseen. So those 36 sentences, which are all of `request_attribute`, have **a line of their own** beside the total and the other 1,047: both sides, the
untrained model, and every pair. That line is printed and never the verdict.

## The two sides

| | plain | fast |
|---|---|---|
| experts | one after another (`expert_kernel="reference"`) | the fused kernels, with every default of the release |
| layers kept | none | `keep_layers_under_gb=24.0` |

**Everything else is the same**: `prepare_qlora_training` builds both. NF4 experts and attention, rank 16, alpha 16, bf16 expert adapters and fp32 attention adapters, gradient checkpointing,
AdamW-8bit at 2e-4 with weight decay 0.001, five warm-up steps and then a straight line down, gradients clipped at 1.0, 100 steps of eight rows, the loss averaged over the answers' tokens.

**A pair** is one training of each side with the same seed: the same 800 rows in the same order and the same starting adapter, both checked by digest. The seed of a pair changes all three.
The side that trains first alternates. Then one process reads both adapters, on one freshly loaded model and one path, the fused one.

## First the pilot

It uses the development items only, and seed 20, which no pair uses.

1. The untrained model answers, with the task described and one example for each function. Above 80 % there is no room for the gain asked for, and the pilot ends.
2. The plain side trains 100 steps. If a step takes more than 30 s (the median of steps 2 to 4) the pilot ends: at that speed the pairs do not fit their time.
3. The fast side trains five steps, for its path only. No score is read from it.
4. The plain adapter is read at step 50 and step 100.

**The pairs are run only if step 100 is at least 20 points above the untrained model.** Otherwise ViGGO does not serve this question, and more steps are not tried. The step is 100 whatever step 50 shows.
The margin is an eighth of that smallest gain.

## Then eight pairs

Seeds 21 to 24 on one machine and 25 to 28 on another, on the test items. One machine would need about seven hours. The first one also has the untrained model answer the
test, with both prompts.

**The verdict** reads the mean of the eight differences, fast minus plain, and its one-sided 95 % bounds by Student's t with seven degrees of freedom.

| the bounds | what is said |
|---|---|
| the lower one is above -2.5 points | **as good**, within 2.5 points. If the upper one is below zero as well, the page says that it is a little lower |
| the upper one is below -2.5 points | **worse** |
| neither | **not decided**: no sign of a difference and no sign of none |
| fewer than eight pairs | **incomplete**: no bound is computed, and what ran is published |

- If the two sides are truly equal, "as good" comes out 99 % of the time when pairs scatter by 1.5 points, 94 % at 2.0 and 82 % at 2.5. If the fast side is truly 2.5 points worse, it comes out 5 % of the time.
  The five pairs of lane HSR, another task and model, scattered by 1.3 points.
- **The 1,083 test sentences do not stand in for seeds.** A second interval draws pairs and whole meanings again, the same on both sides. It is printed, for readers who ask about new sentences.
- No score is looked at before a pair is complete, no pair is added, and the margin is never widened.

## What is void

A training counts only if it ran all 100 steps, every loss was a number, every adapter got a gradient, the frozen experts, embedding and head did not change, and its path was its side's: no fused expert stack and
no kept layer on the plain side; all stacks fused and **at least one layer kept** on the fast one. A pair counts only if both started from one adapter, one model and the same rows.
A side that is not the plan's ends the run before the pair is read.

A training that dies without its record is run once more with its seed. A pair never spans two machines, both machines must hold the same base model, by digest, and
the result names the machine of each pair.

**A machine counts from its first reading or training.** A refusal at the door, a failed install or download, or a loss before that is not a start. From then on what it says is kept and reported, a void
one too, and no other machine is taken because a result was slow or bad. A machine that is lost is replaced only for the pairs it did not finish.

## What follows

| what came out | what is changed next |
|---|---|
| as good | the release notes may say so, with the margin, the task, the model and "one micro-batch of eight rows" |
| worse | no claim, and an issue. Then the parts one by one, each against the plain side in a lane of its own: kept layers off first, then the fused backward, then the compressed scales |
| not decided | no claim. The scatter that was measured sets the number of pairs of a new lane with new seeds. These eight are not added to it |
| incomplete | the pairs that ran are published. A new grant may buy the missing seeds of this list, and no others |
| the pilot gains less than 20 points | ViGGO is dropped. The next task is Banking77, with a pilot of its own |
| the untrained model leaves no room | the same |
| a step is too slow | nothing is learned about the task, and no second pilot is run on a faster machine. The measured step says what the pairs would take. They are asked for at that, or the lane ends |
| no layer is kept | the rows are too long for the setting. The limit is not raised; the micro-batch goes to four rows in an amendment, and the pilot starts again |
| the sides start differently | a fault of the kit. It is mended and rehearsed; nothing was read |

## Time

| | estimate | limit |
|---|---:|---:|
| pilot | 1.2 h | 1.4 h |
| four pairs on one machine, two machines | 3.9 h each; 5.2 h if a plain step takes 30 s | 5.3 h each |

They assume 25 minutes to install and load, and 18 s a plain step. That is worked out, not measured: 20 steps of lane TC1 took 59 s each, with four micro-batches, on another machine. **The pilot's own
times, reading included, replace this estimate before the pairs are asked for.** A machine stops at its limit; a pair starts only if it fits. The ceiling for everything together, machines
that were refused included, is on the work item. The pairs start only if what is left of it covers both machines at their limits.

## Limits

- One model, one task with short answers, one card, one micro-batch size. Nothing about gradient accumulation, long rows or other models.
- "As good" means within 2.5 points on this test. It does not mean equal.
- The plain side is the package's own slow path, not another trainer.

## Files

`vsq_data.py` prompts, scorer and item rules · `vsq_select.py` the items · `vsq_run.py` training and reading · `vsq_reduce.py` settings, gates, verdict · `vsq_box.py`, `vsq_run.sh` the machine's side ·
`tests/test_vsq.py`, `tests/test_vsq_smoke.py`, `tests/test_vsq_box.py`. The rows are not committed. The published receipts carry each answer's id and score, not its text.
