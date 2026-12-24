# Full pass on one RTX 5090: e4b and Unsloth, from a cold start to scored answers

**Draft of 2026-12-24. Not registered, and nothing here has run.** It is registered when its text and kit stand on a `registration/` branch, before any box.

**Question.** Each side trains Qwen3-30B-A3B once over the same 3,000 tool-call examples. How long does that take from a cold start to a saved adapter, and which adapter answers more of 821 new test items right?

**Not claimed, whatever comes out:** that two sides are equal; anything about another model, card, dataset or rank; how fast either library answers; how fast Unsloth is when it packs rows, which is its default for whole epochs and is off here.

## Before it can run

TC1 amendment 85 compares the same two commits over 60 steps. This plan starts only after that result is read. If it shows that Unsloth did not run as its source says, this text is amended first.

## The two sides

Commits, versions, torch, loops, optimizer, rank and starting values are those of amendment 85 (`bench/tc1/TC1-PREREG.md`). Each side keeps its own default adapter precision.

| | Unsloth `551bc0af` | e4b `6923073f` |
|---|---|---|
| Loop | its own `SFTTrainer`, at its defaults, `packing=False` | a plain loop around `enable_fast_train(dgrad=True)` |
| Padding | none, unless its own check of the model asks for it | to the longest row of a micro-batch |
| Saves with | `model.save_pretrained` | `experts4bit_qlora.train.save_adapter` |

What differs from amendment 85, on both sides alike:

- **3,000 rows, each once:** 375 steps of 4 micro-batches of 2 rows, in the frozen order. The learning rate warms up over 5 steps and falls to zero at step 375.
- **Only the answer is trained.** The prompt is masked. An update's loss is the sum over its trained tokens, divided by their number.
- e4b's batches hold 1,685,388 positions and Unsloth's 1,368,774 without padding.

## Rows and test items

`bench/fullpass/fullpass_set.json`, sha256 `e76510db2a8a12fbd9df23f8944bbfe94f5ad558ba1d4ead83dfa9e8c243f5f6`, is frozen. It names the training rows and their order, 64 calibration rows, 821 test items, the raw prompt, the decoding batches and the scorer. The box makes the rows again from the data file, and any difference stops it.

- The 821 items are all that were left. None was scored before, repeats or nearly repeats a used question, or offers a function that a used item offers.
- **The untrained model also answers in the chat form.** On another model it got 5.0% right on the raw prompt and 69.5% on the chat prompt (`bench/sapi/RESULTS-sapi.md`). So most of a gain on the raw prompt is the answer's format, and the results page says that first.

## One program answers for both

**The answering program is ours, and the page says so.** It is SAPI's greedy decoder (`bench/sapi/sapi_run.py`, `complete`) on e4b's 4-bit model. It answers for both adapters and for the untrained model, in one process.

- **Why one program:** both adapters then sit on the same base weights and run through the same kernels, so a gap in answers can only come from the training.
- **Why it could still be unfair:** our adapter was trained on these kernels and Unsloth's was not. The test in each library's own loader, below, is there to show that.
- **Adapters go in unrounded.** After its save, each training process writes its adapter once more in one common form (`bench/hp1/hp1_lib.py`, `export_canonical`), in fp32, which holds bf16 values exactly. The program keeps both in fp32.
- **Batches of 32, at most 320 new tokens,** in the frozen batches. An answer stops early only when its score can't change.

### The test in each library's own loader

Each side loads its *saved* adapter in a new process of its own library, the way its user would: `FastLanguageModel.from_pretrained` on the saved folder, and `experts4bit_qlora.infer.load_for_inference`. It answers the **first 32 calibration rows** in their frozen order, as one batch, greedy. No test item is used.

The common program answers the same 32 rows twice with each adapter: as one batch of 32, and in batches of 8.

- **Rule, for each side:** let *a* be the rows whose score differs between the common program's two passes, and *b* those whose score differs between the library's own answers and the common program's batch of 32. The side passes if **b is at most a + 3**.
- **If a side fails, or its library does not load the adapter or finish in 10 minutes, the quality reading is UNRESOLVED.** Both sets of answers are shown.
- **Why 3 are allowed:** rounding alone changes some scores. In SAPI 4 of 128 did when the batch size changed. At that rate a sound side fails this test 1.7% of the time at most. Without the allowance it would fail about a third of the time.
- **e4b's test is the easier one,** because the common program runs e4b's model too. The test that matters is Unsloth's.
- **What it can't see:** if 20% of a library's scores really changed, it would fail at least 91% of the time when a is 0, but a change of 10% passes more often than not. So each library also takes the loss on all 64 calibration rows, and the page prints it beside the common program's. That figure decides nothing.

## Order on the box

1. Pins, proofs of both installs and the card's checks, as in amendment 85.
2. The common program answers the first batch of the untrained raw pass. That times a decoding step. **The box stops here if the rest would not fit the time left.**
3. e4b trains, then Unsloth. Anything the first run leaves warm on the box then helps Unsloth, not us.
4. Each library's own loader answers the 32 rows.
5. The common program answers the 32 rows twice and the 821 items once with each adapter.
6. The untrained model answers the 821 items on the raw prompt, then on the chat prompt. **The reading needs all four passes.** If the time runs out before the last one ends, the answers are published without a quality reading.

## Time

**The headline is the time from starting the training process to the closed adapter file**, for each side, on the wall clock. Its parts stand beside it: loading, the first step, the other 374 steps, saving.

- **Cold start** means a new process with empty kernel caches. The model's files are read once before each side, so neither waits for the disk.
- Our own checks run after the save. Setting the matched starting values has to happen before step 1. It is timed, taken out on both sides, and the page gives the figure with it as well.
- **One run a side.** The ratio has no interval. A gap under 5% is not called one.
- **Time is claimed as a gain only if the quality reading allows it:** the two sides within the 2-point bar, and each at least 5 points over the untrained model on the raw prompt. Otherwise both times are printed without a claim.

## Quality

The rule is code: `reading()` in `fullpass_set.py`, joined by item id.

1. First the difference between the sides in points, with its 95% interval. The wider of two intervals counts: per item, and per group of items that share a function.
2. Then the 2-point bar. If 15% of the pairs disagree, the interval is about 2.65 points either way. Two equal sides would then miss the bar about 14% of the time, and two sides 3 points apart would pass it about 23% of the time. So **a pass is never called equal**, and a miss is called a difference only when the interval leaves out zero.
3. Each side's gain over the untrained model on the raw prompt, with the gain over the chat form beside it.
4. The difference once more without the five test items closest to used questions. It decides nothing.

## What must hold

| check | if it fails |
|---|---|
| pins, install proofs, card and clock, as in amendment 85 | no reading |
| every row once, in its registered step and micro-batch, with the registered labels and loss divisor, as each side really ran it | no reading |
| 375 steps on both sides, every loss and adapter value finite | no reading |
| adapter types the same before step 1 and after the last step, and e4b's at its default | no reading |
| **one base:** the digest over every frozen weight, as each library decodes it, is the same after e4b's training, after Unsloth's, and in the common program | no quality reading |
| the saved file, the common form and what the program loaded hold the same adapter values | no quality reading |
| both sides pass the test in their own loader | quality UNRESOLVED |
| each pass has each of its ids exactly once, in the registered batches | that pass is not read |

- HP1 found one base digest for both libraries on this model, at older versions (`bench/hp1/HP1-PREREG.md`). Amendment 80 found the same bytes in the three weights it compared. The whole digest is not yet known for these commits.
- **Unsloth's own state is reported and not judged:** layers kept, its cache's counts, whether its graphs switched on. In 60 steps they can't, in 375 they may. Amendment 85's launch formulas don't hold here, because 477 of the 1,500 micro-batches are longer than 1,024 positions, and none are registered in their place.

## Predictions

- **F1:** both adapters gain at least 5 points over the untrained model on the raw prompt.
- **F2:** the two sides are within 2 points of each other.
- **F3:** Unsloth's time from start to saved adapter is the shorter one, by more than 5%.
- **F4:** both sides pass the test in their own loader.

## What gets published

One results page, whichever way it falls, and a loss for e4b comes first in it. It says in its opening lines that most of the gain is format, that the answering program is ours, and that each side ran once. It is not set beside our older rows as a before and an after.

- **The set's limits stand on the page:** the dataset's system text was dropped, and with it the date it gave for 615 of the 821 test items. In 55 test items the right answer holds a year that the prompt never shows. Both lower both scores alike.
- Receipts hold every answer with its score, both sides' step times, every digest above, and no model weights.

## Running it

- **One box starts at most.** A run that is not read needs an amendment and a new run id.
- **Before each stage the box works out what the rest needs** at the speeds it has measured, and stops rather than run past its limit. The limits are in the manifest template.
- **Still to be built and tested before registration:** saving, masked labels and the late checks in the trainer arm; the common program; the two own-loader tests; the reducer; the box script; a CPU rehearsal with both real libraries.

## The later pair from a 12 GB card

Two adapters trained on an RTX 3060 are answered later by the same program and set, on another RTX 5090, under their own plan. Two rules are fixed here, before either box runs:

- **The untrained model answers one batch again:** the first 32 test items of the frozen raw batches, in one batch.
- **If more than 2 of the 32 change score, this box's untrained scores are not reused there,** and that page says so. This catches a gross difference only: with 10% of all items really changed it would still pass about 37% of the time.
