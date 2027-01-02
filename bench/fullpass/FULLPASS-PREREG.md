# Full pass on one RTX 5090: e4b and Unsloth, from a new process to scored answers

**Draft of 2026-12-24. Not registered, and nothing here has run.** It is registered when its text and kit stand on a `registration/` branch, before any box.

**Question.** Each side trains Qwen3-30B-A3B once over the same 3,000 tool-call examples. How long does that take from starting the process to a saved adapter, and which adapter answers more of 821 new test items right?

**Not claimed, whatever comes out:** that two sides are equal; anything about another model, card, dataset or rank; how fast either library answers; how fast Unsloth is when it packs rows, which is its default for whole epochs and is off here.

**A second plan** stands beside this one: [whole runs from a clean machine](WHOLERUNS-PREREG.md), with Axolotl as a third side. It runs later and changes nothing here.

## Before it can run

TC1 amendment 85 compared the same Unsloth with e4b's main at `6923073f`, before its release, over 60 steps, and [its result](../h2h-2026-10-02/tc1/RESULTS-tc1-pos85.md) is read: Unsloth's step took 2.008 s of wall time and e4b's 2.457 s, without start-up. Unsloth's step probably also held the router's load-balancing loss. Here that term is off (`router_aux_loss_coef`, below). This plan waits for e4b's release 0.61.0.

## The two sides

Commits, versions, torch, loops, optimizer, rank and starting values are those of amendment 85 in `bench/tc1/TC1-PREREG.md`, but for e4b's commit. That is release 0.61.0's, and nothing starts before `bench/fullpass/fullpass_pins.json` names it. Unsloth's `main` is read again on the day that release is out. If its training code has changed, both Unsloth packages are pinned anew in the same file by an amendment here, and the results page says that both sides were renewed. Each side keeps its own default adapter precision.

**Training and answering share one environment on both sides.** The same library quantizes one attention weight differently from one torch build to another (`bench/hbd/RESULTS-hbd.md`), so a second environment could change the base weights.

| | Unsloth `551bc0af` | e4b 0.61.0 |
|---|---|---|
| Loop | its own `SFTTrainer`, at its defaults but for the list below | a plain loop around `enable_fast_train(dgrad=True)` |
| Padding | none, unless its own check of the model asks for it | to the longest row of a micro-batch |
| Saves with | `model.save_pretrained` | `experts4bit_qlora.train.save_adapter` |

What differs from amendment 85, on both sides alike:

- **3,000 rows, each once:** 375 steps of 4 micro-batches of 2 rows, in the frozen order. The learning rate warms up over 5 steps and falls to zero at step 375.
- **Only the answer is trained.** The prompt is masked. An update's loss is the sum over its trained tokens, divided by their number.
- e4b's batches hold 1,685,388 positions and Unsloth's 1,368,774 without padding.

**Every argument of Unsloth's trainer that is not its default:**

- **The recipe of amendment 85, the same on both sides:** micro-batches of 2 rows, 4 to an update, `max_steps=375`, `adamw_8bit`, learning rate 2e-4, 5 steps of warm-up, linear decay, weight decay 0.001, seed 3407, the rows in the order given, and the loss logged every step.
- **`packing=False`.** For whole epochs its default packs rows and drops the tokens left over at the end, so the two sides would not train on the same rows.
- **`completion_only_loss=True`,** with each row's mask as TRL's own `completion_mask` column. A ready-made `labels` column gives the same labels, but Unsloth then pads every micro-batch, which would cost it time.
- **`router_aux_loss_coef=0.0`.** For a mixture of experts TRL adds the router's load-balancing loss to the training loss by default, here with a weight of 0.001. e4b's loop has no such term. Both sides train on one registered loss, so it is off. That takes work off Unsloth and none off e4b: with 0.0 the model is not asked for its router's outputs either.
- **`save_strategy="no"`.** By default the trainer also writes a checkpoint at the last step, the adapter once more and the optimizer's state: 2.6 GB in amendment 85's receipts. e4b's loop writes nothing like it. Both sides then time one save of the adapter and nothing else. This too takes work off Unsloth.

## Rows and test items

`bench/fullpass/fullpass_set.json`, sha256 `e76510db2a8a12fbd9df23f8944bbfe94f5ad558ba1d4ead83dfa9e8c243f5f6`, is frozen. It names the training rows and their order, 64 calibration rows, 821 test items, the raw prompt, the decoding batches and the scorer. The box makes the rows again from the data file, and any difference stops it.

- The 821 items are all that were left. None was scored before, asks a used question word for word, or offers a function that a used item offers. None is a near copy by the set's rule, which is at least 60% of its three-letter groups shared. A reader judged five of them close to used questions all the same.
- **The untrained model also answers in the chat form.** On another model it got 5.0% right on the raw prompt and 69.5% on the chat prompt (`bench/sapi/RESULTS-sapi.md`). So much of a gain on the raw prompt may be the answer's format. If the chat form alone gives more than half of a side's gain, the results page opens with that.

## One program answers for both

**The answering program is ours, and the page says so.** It is SAPI's greedy decoder (`bench/sapi/sapi_run.py`, `complete`) on e4b's 4-bit model. It answers for both adapters and for the untrained model, in one process.

- **Why one program:** both adapters then sit on the same base weights and run through the same kernels, so a gap in answers comes from the two adapters and not from two base models or two decoders. With one run a side, chance in training is part of that gap.
- **Why it could still be unfair:** our adapter was trained on these kernels and Unsloth's was not. The test in each library's own loader, below, is there to show that.
- **Adapters go in unrounded.** After its save, each training process writes its adapter once more in one common form (`bench/hp1/hp1_lib.py`, `export_canonical`), in fp32, which holds bf16 values exactly. The program keeps both in fp32.
- **Batches of 32, at most 320 new tokens,** in the frozen batches. An answer stops early once a complete list of calls has been read, for every side alike. Text after that point is never seen. (The set file says that the score "can't change" by then. That is not quite so, and this sentence is the right one.)

### The test in each library's own loader

Each side loads its *saved* adapter in a new process of its own library and answers the **first 32 calibration rows** in their frozen order, as one batch. No test item is used.

- **Unsloth:** `FastLanguageModel.from_pretrained` on the saved folder. The folder names the base by its local path, because a hub name would load another, already quantized copy.
- **e4b:** the package's own calls, in training's order: the 4-bit load, attention to 4 bits, attention adapters in fp32, `enable_fast_train(dgrad=True)`, which also compresses the scale values and has to take all 48 expert stacks, then the saved file.
- **That is not today's one-call path.** A user of `load_for_inference` gets attention in bf16, and this adapter was trained on 4-bit attention. The results page says so.
- **Both answer with the common program's decoder settings:** SAPI's `complete`, greedy, the same end tokens, the same early stop and at most 320 new tokens.

The common program answers the same 32 rows twice with each adapter: as one batch of 32, and in batches of 8.

- **Rule, for each side:** let *a* be the rows whose score differs between the common program's two passes, and *b* those whose score differs between the library's own answers and the common program's batch of 32. The side passes if **a is at most 3 and b is at most a + 3**. The page prints *a*, *b* and which rows they share.
- **Why *a* has a limit:** above 3 the common program does not agree with itself. Without the limit the test would get easier the noisier our own program is.
- **If a side fails, or its library does not load the adapter or finish within 10 minutes, loading included, the quality reading is UNRESOLVED.** Both sets of answers are shown. The times stand all the same.
- **e4b's test is the easier one,** because it shares the common program's kernels. It checks the saved file and little else. The test that matters is Unsloth's.
- **Why 3 are allowed:** rounding alone can change a score. On an RTX 5090, 1 of 64 tool-call answers changed its score between batches of 32 and 16 (`nmoe-5090-1-r1`: another model, chat prompt, untrained). One count that small allows a true rate up to about 8%.

What the rule does, if rows flip independently and the common program's own two passes agree (*a* = 0). **These are scenarios, not promises:**

| share of scores that change | the side fails |
|---|---|
| 1 in 64 | 0.2% of the time |
| 3% | 1.5% |
| 5% | 7% |
| 8% | 25% |
| 10% | 40% |
| 20% | 91% |

So a real change of 10% passes more often than not. Each library also takes the loss on all 64 calibration rows, and the page prints it beside the common program's. By the scatter between loaders in `bench/hp2/RESULTS-HP2.md`, about 0.03 a row, that can show a shift of roughly 0.01 and nothing smaller. It decides nothing.

## Order on the box

1. Pins, proofs of both installs and the card's checks, as in amendment 85.
2. Every Python file of the installed packages is compiled. Then each side runs its first three steps in a process of its own, and their gradients are checked (below). Nothing of this is timed, and a side that fails ends the box.
3. The common program answers the first batch of the untrained raw pass, the 32 longest prompts. That times a decoding step, and these answers are thrown away. **The box stops here if the rest would not fit the time left.**
4. e4b trains, then Unsloth. Before each, the card idles for 3 minutes while the model's files and the packages are read into memory, and its temperature is printed. With the check under *Time*, what the first run leaves in the host's memory can only help Unsloth.
5. Each library's own loader answers the 32 rows. Its 10 minutes end with the answers, which are on disk before it takes the loss.
6. The common program answers the 32 rows twice and the 821 items once with each adapter.
7. The untrained model answers the 821 items on the raw prompt, then on the chat prompt. **The reading needs all four passes.** If the time runs out before the last one ends, the answers are published without a quality reading.

Steps 6 and 7 are one process.

**The first gradients.** Each side runs the same loop, model, starting values and rows as in its training, for three steps. Every trained tensor must have a finite gradient in each step, every B half one that is not all zero in step 1, and every A half in step 3. Before that an A half has none: B starts at zero, and the first learning rate is zero. The two sides' values are not compared, because their kernels and their rounding differ.

**e4b's fast path against its own plain loop,** in the same process, in training mode, through `bench/common/grad_gate.py`. All adapters get the same small non-zero values, so that no gradient is zero by design. The path that will be timed then runs the four micro-batches of the first step, forward and backward. For each expert stack and attention module, and in the first micro-batch each router and norm, four things are kept: the inputs, the output, the gradient of the output, and the gradient the module passed down through its inputs. The fast path is then switched off with e4b's own `disable_fast_train`, and each module runs alone on the kept inputs and output gradients, twice.

- **The bar:** in each of the 576 adapter tensors, each expert's own gradient from the fast path is at most 0.03 of the plain one's size away from it, and so are each attention adapter's, each module's output and each gradient it passed down. An expert whose adapters lost their gradient fails, however small its share, and so does one position in an output, in a gradient passed down or in a sum (below) that is zero on one side alone.
- **Why the gradient passed down too:** each module is replayed on the output gradient that the fast path itself produced. A module that passes a wrong one down would leave its own adapters right, and the layers below would agree with it. Nothing else here would show that.
- **And between the modules** lie the sums with the residual and, around each layer, its checkpoint, whose second run must read what the first one read. So in the first micro-batch what each module was given must be what the ones below gave back, added up, as far as the last norm, which runs once. The gradient that its output was given must be what the ones above passed down. **The bar for these sums is 0.005:** one is a single addition in bf16, which rounds a value by at most 1/256 (0.0039). Nothing between these modules changes the type.
- **It must have been the fast path, and then not:** e4b's fused rotary, q/k/v and norms each count their calls. All three must have run at least once a layer and micro-batch in the first reading, and never in the second. By then no attention module, no part of one, no router and no norm may have a forward other than its class's own.
- **The two plain readings must be the same bytes.** Their backward runs in e4b's deterministic mode, because summing on a card is otherwise not repeatable. The fast path is read before that mode is on. The check's process does have `CUBLAS_WORKSPACE_CONFIG=:4096:8` set from its start, which the timed one has not.
- **Why not zero:** both paths compute in bf16 and add the same products in another order. **Why 0.03:** lane RLG compared an earlier release of the fused experts with the plain loop on this model, module by module, with e4b's other fused parts off. Its worst expert was 0.0159 apart on an RTX 5090 (`bench/rlg/receipts/rlg-5090-2`) and 0.0171 on an L40S (`rlg-l40s-2`), its worst gradient passed down 0.0073 and 0.0075. **For attention modules and norms the 0.03 is not measured,** so Amendment 1 has it read on a card first. The nearest is lane P129, where the fused q/k/v alone was 0.0067 apart in its output and 0.0106 in the gradient passed down, against the largest entry. A refusal here stops the box before anything is timed.
- **Why module by module:** end to end, a rounding step can flip a choice of the router, and gradients then differ by whole experts. Even with the router's choices and weights held fixed, RLG's worst gradient of a layer's routing weights was 0.084 apart end to end on the RTX 5090, against 0.0069 for one module alone. In lane XN3 two groupings of the same sum were about 0.30 apart at the median tensor.
- **The timed training must have taken that same step:** its receipt names the batch, the frozen start, the commits and the loss, and the reader holds them against the check's.
- **Not seen by it:** a fault smaller than the bar, also where it is large in a small share of a sum, such as what one expert with few tokens passes down; one that appears only after the first step, or between modules, in a router or in a norm outside attention only after the first of the four micro-batches; one outside these modules (the first layer's input, the loss and its gradient at the last norm); one in the router's own code or in the frozen weights, which both paths share; and an expert that got no token in that step. The page gives the number of those.

## Time

**The headline is the time from starting the training process to the closed adapter file**, for each side, on the wall clock. Its parts stand beside it: starting up, loading, the first step, the other 374 steps, saving.

- **The process starts new, but not on a new machine.** Kernel caches are empty. The model's files and the installed packages are already in the host's memory, every Python file in them has been compiled, and a throwaway process has imported each side's code once. So neither side waits for the disk or for Python to compile. **The longer way is not measured:** download, install and the first read from disk.
- **That the files are in memory is checked.** Right before each start the box prints the share of them that is resident. Under 99% it reads them once more, and it stops if that does not help. The host must have at least 100 GB of memory that the box may use. In TC1's receipts a whole box with this model peaked at 97.6 GB (`tc1-5090-91`).
- Our own checks run after the save. Setting the matched starting values, and taking their digest, has to happen before step 1. It is timed, taken out on both sides, and the page gives the figure with it as well.
- **One run a side.** The ratio has no interval. A gap under 5% of the slower side's time is not called one. The 5% is a line for saying it, not a measured spread, and the page says both things together.
- **Any larger gap is stated, whichever side it favours and whatever the quality reading says:** this side took so much less time to a saved adapter.
- **One addition needs the quality reading:** "to an adapter that scored no more than 2 points lower on these items", or that scored higher. The faster side must also gain at least 5 points over the untrained model on the raw prompt. The interval and the gain over the chat form stand in the same sentence. It never says "as good".

## Quality

The rule is code: `reading()` in `fullpass_set.py`, joined by item id. It is printed only when every check below allows it.

1. First the difference between the sides in points, with its 95% interval. The wider of two intervals counts: per item, and per group of items that share a function.
2. Then the 2-point bar. If 15% of the pairs disagree, the interval is about 2.65 points either way. Two equal sides would then miss the bar about 14% of the time, and two sides 3 points apart would pass it about 23% of the time. So **a pass is never called equal**, and a miss is called a difference only when the interval leaves out zero. The interval covers these test items, not a second training run, and the reading says so.
3. Each side's gain over the untrained model on the raw prompt, with the gain over the chat form beside it. If the chat form alone gives more than half of the raw gain (`mostly_format`), the page opens with that.
4. The difference once more without the five test items that a reader judged close to used questions. It decides nothing.

## What must hold

| check | if it fails |
|---|---|
| pins, install proofs, card and clock, as in amendment 85 | no reading |
| right before each start, at least 99% of the model's files and the packages are in memory | the box stops, no reading |
| both sides start from the same adapter values, by one digest | no reading |
| the first gradients of each side, and e4b's fast path against its plain loop, as under *Order on the box* | the box stops, no reading |
| every row once, in its registered step and micro-batch, with the registered labels and loss divisor, as each side really ran it. Unsloth divides outside the model, so its divisor is the count that its own trainer logs | no reading |
| the losses of steps 1 and 2 within 25% of each other: the learning rate of step 1 is zero, so both show the untrained model. This catches another loss or other labels, and nothing small | no reading |
| the recipe as registered, as each trainer held it and as the learning rate really went; no loss of the router's | no reading |
| Unsloth's rows without padding, or padded because its own check asked for it, and never both ways in one run | no reading |
| no micro-batch of e4b's done twice. Unsloth repeats one when memory runs out, which is its own way, and the page gives the number | no reading |
| 375 steps on both sides, every loss and adapter value finite | no reading |
| each side in its own loop, on its own fast path: e4b's kernels on all 48 expert stacks and its fused rotary embedding in use, Unsloth's trainer with the expert backend amendment 85 requires (`grouped_mm`), and no callback or hook of ours that turns part of Unsloth off | no reading |
| adapter types the same before step 1 and after the last step, and e4b's at its default | no reading |
| **one base:** one digest over all 12,723 frozen weights as each library decodes them (name, shape, type and bytes of each) is the same after e4b's training, after Unsloth's, and in the common program | no quality reading |
| the saved file, the common form and what the program loaded hold the same adapter values | no quality reading |
| both sides pass the test in their own loader | quality UNRESOLVED, times stand |
| each pass has each of its ids exactly once, in the registered form, batches and length limit, and names the adapter file it loaded by its digest, or none | no quality reading |
| the scorer is the frozen file, apart from the part that only runs SQL queries, and gives every stored answer the score that stands beside it | no quality reading |

- **Nobody has yet compared the whole base of these commits.** At older versions their decoded fingerprints matched on cuts of 2, 4 and 8 layers of this model, within one torch build (`bench/hbd/RESULTS-hbd.md`). A fingerprint there is two sums per weight, not a digest of its bytes. Amendment 80 found the same bytes in the three weights of layer 0 that it compared on the full model.
- **Unsloth's own state is reported and not judged:** layers kept, its cache's counts, micro-batches repeated, whether its graphs switched on. In 60 steps they can't, in 375 they may. Amendment 85's launch formulas don't hold here, because 477 of the 1,500 micro-batches are longer than 1,024 positions, and none are registered in their place.

## Predictions

- **F1:** both adapters gain at least 5 points over the untrained model on the raw prompt.
- **F2:** the two sides are within 2 points of each other.
- **F3:** Unsloth's time from start to saved adapter is the shorter one, by more than 5%.
- **F4:** both sides pass the test in their own loader.

## What gets published

One results page, whichever way it falls, and a loss for e4b comes first in it. It says in its opening lines that the answering program is ours, that each side ran once, and how much of each gain the chat form alone gives. It is not set beside our older rows as a before and an after.

- **The set's limits stand on the page:** the dataset's system text was dropped, and with it the date it gave for 615 of the 821 test items. In 55 test items the right answer holds a year that the prompt never shows. Both lower both scores alike.
- Receipts hold every answer with its score, both sides' step times, every digest above, and no model weights.

## Running it

- **One box starts at most.** A run that is not read needs an amendment and a new run id.
- **Before each stage the box works out what the rest needs**, the passes at the speed of the first batch, and stops rather than run past its limit. A training that has begun is stopped only when going on would cost the passes after it. The limits come with the kit.
- **What no box has shown yet.** The kit is written, and it ran from end to end on a CPU with both real libraries and a small random model. There the two programs' checks for a CUDA card were stood in for. Not shown: any of it on a graphics card; Unsloth's 4-bit weights, which it does not make on a CPU, and so that both sides hold the same ones; how fast Unsloth answers a padded batch of 32, so the 10 minutes are set without it; that the limits fit a whole run.

## The later pair from a 12 GB card

Two adapters trained on an RTX 3060 are answered later by the same program and set, on another RTX 5090, under their own plan. These rules are fixed here, before either box runs:

- **The base weights are compared twice, by their digests.** If the 3060's training base differs from the base that answers for it on the later RTX 5090, that pair gets no quality reading. If this box's base differs from the later one, this box's untrained scores are not reused there.
- **The untrained model answers one batch again:** the first 32 test items of the frozen chat batches, in one batch. On the raw prompt it is mostly wrong, so its scores could hardly change there.
- **If more than 2 of the 32 change score, this box's untrained scores are not reused there either,** and that page says so. The number of changed texts is printed beside it. This catches a gross difference only: with 10% of all items really changed it would still pass about 37% of the time.

## Amendment 1: a small box first reads what the gradient check's bars should be

*Written before the check has run on any card.* Under *Order on the box* the bars are 0.03 for a module and 0.005 for a sum between two modules. For whole attention modules, norms and routers nobody has measured how far e4b's fast path is from its plain loop when nothing is wrong. A bar that is too tight stops the full pass for nothing, and one that is too loose lets a fault through. So one RTX 5090 runs the check alone, on the same model, before the full pass is filed (`fullpass_drive.sh bar`).

It runs the full pass's own box script, up to the rows and then the check, in three processes:

1. **Clean, step 1:** the full pass's own command, unchanged.
2. **Clean, step 189:** the same check on the rows of the middle step, so that one lucky batch does not set a bar.
3. **Planted:** step 1's rows again, with four faults in the fast path. They go in after the three training steps and come out before the plain loop runs.

| kind | layer | planted fault |
|---|---|---|
| experts | 9 | in one adapter stack, one expert's gradient is 10% too large: of the experts that have one, the one of middle size |
| attention | 19 | the gradient passed down is 10% too large, and the output is right |
| norms | 29 | the output of the norm after attention is 10% too large, and with it the gradient passed down |
| sums between modules | 39 | what the attention is given is 2% larger than what the norm below it gave back |

**The rule for a bar.** Experts, attention, norms, routers and the sums between modules each get their own. It is 1.5 times the largest distance of that kind in the two clean processes, over outputs, gradients passed down and adapter gradients, rounded up to 0.001.

- For a kind of module it is never under 0.03. If the rule gives more than 0.05, the check is not usable for that kind: the full pass then only prints the distance there, and says so.
- For the sums it is never under 0.005 and not usable above 0.01. One addition in bf16 rounds by up to 0.0039, and a fault that adds up there is smaller than one inside a module.

**Can the bars tell right from wrong?** Each planted fault must be read at its own place, at 1.5 times its kind's bar or more, and nothing else in that process may be beyond a bar. Otherwise the reading is `CANNOT_TELL`, and the full pass is not filed on these bars.

**A finding that is no distance sets no bar.** A missing gradient, a position that is zero on one side alone, a fused part that did not run or a plain loop that does not repeat itself is a fault. The reading is then `NOT_READ`, and the fault is reported.

**What it does not show.** It is a calibration: no speed, no quality and no comparison comes from it, and it is not a start of the full pass. It is one card and two batches. The packages are not compiled beforehand, which changes no value. e4b is at the commit in `fullpass_bar_pins.json`, before the release that the full pass will use. If that release computes something else, the full pass's own check has to show it.

**Afterwards** the bars go into `fullpass_train.py` (`BARS`) by this rule, in an amendment of their own, before the full pass is filed. The check compares the 576 adapter tensors under one bound, the larger one of experts and attention, and then holds each of the two to its own.

**Predictions.** B1: every bar comes out at its lowest value, 0.03 and 0.005. B2: all four planted faults are read as above.
