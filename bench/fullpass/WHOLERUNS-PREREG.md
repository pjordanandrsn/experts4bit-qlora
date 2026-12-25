# Whole runs on an RTX 5090: from a clean machine to a fixed quality, against Unsloth and Axolotl set up by their own guides

**Draft of 2026-12-25. Not registered, no kit yet, and nothing here has run.** It is a plan of its own beside [the full pass](FULLPASS-PREREG.md), which runs first and stays as it is, with two sides.

**Question.** On a clean machine with one RTX 5090, how long does each trainer take, everything included, to a saved adapter of Qwen3-30B-A3B that reaches a level fixed beforehand? Two answers are asked for: e4b against Unsloth, and e4b against Axolotl.

**Not claimed, whatever comes out:** which of the other two is faster; that adapters which reach the level are equally good; that the model got better at tool calls in general; the shortest time possible; anything about another card, model, dataset or rank.

## What shapes the design

**Most of the learning comes early.** In lane SAPI, on tool calls with another model and rank 2, held-out loss had made 96% of its fall after 50 of 200 steps (0.270, then 0.046, 0.041, 0.037 and 0.038). On SQL it was 94%. The moment at which such a curve crosses a level is either early and trivial or late and a matter of chance. **So every run has a length fixed beforehand, and it counts if its finished adapter reaches the level.** Adapters saved at each quarter are read after the clock and shown, and they decide nothing.

**Machines differ more than runs do.** On five RTX 5090 boxes with one recipe (TC1's `qwen3samestack` rows, e4b 0.46 to 0.48), e4b's step was up to 1.86 times as long on one as on another, while Unsloth's time over e4b's stayed between 2.31 and 2.47, a scatter of 3%. So all sides run on each box, and only the ratio within a box is read. **That scatter is of steps only.** Whole runs add installing, downloading and loading, and nobody has measured how much more they scatter.

## The three sides

Each side is the newest public release on the day this plan is registered, installed with the command on its own page.

| | e4b | Unsloth | Axolotl |
|---|---|---|---|
| starts from | the training path of its README | the settings on its [mixture-of-experts](https://unsloth.ai/docs/basics/faster-moe) and [Qwen3](https://unsloth.ai/docs/basics/qwen3-how-to-run-and-finetune) pages | its [4-bit example](https://github.com/axolotl-ai-cloud/axolotl/blob/v0.22.0/examples/qwen3.5/35b-a3b-moe-qlora.yaml) for the sister model Qwen3.5-35B-A3B, with adapters on the experts as its README shows |
| change 1 | rows paired by length | its other kernel backend | the ready NVFP4 copy of the model, with ScatterMoE |
| change 2 | whole layers kept by length | the router's loss term off | activations stay on the card |
| change 3 | 8 rows in one micro-batch | 8 rows in one micro-batch | 8 rows in one micro-batch |

- **Their defaults stay on,** unlike in the full pass: packing, and the router's loss term where a trainer adds one.
- **Unsloth's pages disagree about 4 bits.** One advises against 4-bit training of such models for now and names 63 GB for 16 bits. The other gives 17.5 GB in 4 bits. A 5090 has 32 GB, so all sides train in 4 bits, and the results page says this.
- **Unsloth lists a ready 4-bit copy** (16.7 GB instead of 61.1 GB) and says that such copies have trouble loading for these models. We try it as an extra trial for that side, because it would save it most of its download.
- **Axolotl's own example for this very model** uses a kernel that its documentation does not yet offer on consumer cards of this generation. That is why it starts from the sister model's.

**One recipe for all, taken from the other two.** Rank 16, alpha 32, learning rate 2e-4, warm-up over 10% of the steps, a cosine schedule, one epoch: Axolotl's example has these values, Unsloth's [guide](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide) recommends or allows each, and e4b's own trainer has the same schedule. Eight rows an update is Axolotl's product and inside Unsloth's range of 4 to 16. Weight decay is Unsloth's 0.01; Axolotl's example has none. Only the answer is trained. **A trainer that packs makes far fewer updates:** 3,000 examples fill about 84 updates of eight 2,048-token rows, instead of 375. The target below shows whether that is enough, and point 6 there says what happens if it isn't.

## Equal effort, written down

- **Four trials a side, 480 examples each, on one box:** the documented start, then the three changes one after another. A change is kept if it is faster by more than a tie. The documented start then runs once more.
- **Faster means the predicted whole time:** the download, computed at 1 Gbit/s, plus loading, start-up and the trial's 480 examples as measured, plus 2,520 more at the pace of the trial's second half. A long warm-up counts here, as it would for a user.
- **A tie** is a gap under 2%, or under the gap between the two runs of the documented start if that is larger. On a tie the documented setting stays. Two percent, because repeats are not closer than that: in TC1's boxes 1 to 152, 209 arms ran twice on one RTX 5090, and the median step differed by more than 1% in 46% of them and by more than 2% in 28%.
- **`EFFORT.md` is published** with the page: for each setting its source or the word "default", what was tried, what was not, and the hours spent on each side. It says that we know our own library far better, which no log can even out.
- Other projects are described in our own words, with links. None of their code goes into this repository.

## The development box: settings, target and length

It runs once, before the race, and everything it decides is frozen in an amendment. **It reads development items only:** SAPI's 800 tool-call test items. None is among the 3,000 training rows, the 64 calibration rows or the 821 test items, and no test item offers a function that one of them offers.

1. The trials above.
2. e4b's chosen settings pass the full pass's gradient check, or the documented start is used.
3. Each side trains once on 3,000 examples and once on 1,000, with its chosen settings.
4. **The target** is a mean loss per answer token on the development items. "Untrained" always means the common program's 4-bit base, the same for all sides. It lies 90% of the way down from the untrained model to the second-best of the sides' 3,000-example adapters. So neither the best nor, with three sides, the worst decides it. **It is an operational target and nothing more:** 90% is a convention, and no measured spread stands behind it.
5. **The length** of a side is 1,000 examples if that adapter made 95% of the same way, and 3,000 otherwise. The gap between 90 and 95 is there so that a length isn't chosen on the edge.
6. **A side that misses the target with 3,000 examples gets one try with packing off,** whichever side it is. Packing makes fewer updates, and no side should drop out over a default. The target stays where it was. If that adapter reaches it, the side is raced with 3,000 examples and packing off, and the page says so beside its default. If not, or if the side did not pack in the first place, it is not raced, and the page says that once the cause has been read.

## The race

- **Six boxes,** a fixed number, all published, with no early stop. Three sides have six orders, and each order runs once, so of any two sides each goes first on three boxes. Each box has its own seed, the same for all sides.
- **The clock** starts at the install command and stops at the closed adapter file. Each side has an empty environment, empty caches and its own download. Install, download, conversion, loading, kernel tuning, training and saving are inside. Scoring is outside.
- **A run reaches the level** if its adapter is at or under the target on the development items and answers at least 5 points more of the 821 test items right than the untrained model does on the same raw prompt.
- **The 821 test items are not untouched:** the full pass has read them once by then. No setting, target or length of this plan is chosen from them, and each adapter answers them once.
- **An adapter is scored on the base it was trained on.** The common program of the full pass answers if a side's base weights are its own, byte for byte. Otherwise the side's own library answers with the same decoder settings, and the page says which.
- **One command** builds the environments, runs the sides, scores them and prints the result beside ours. Our boxes use that same command. Before the race, a reviewer who has only the page runs it in an empty container.

## When something goes wrong

Fixed here, before any time is seen. **A box counts as a start from the first test of our own code on its card,** and from then on its result is kept and published, a void one too. **No box is taken again because it was slow or its result was bad.** The network is tested before that point, at 1 Gbit/s or more; if it slows down later, the time stands. The cause of every stop is read from its log and written down before the times of that box are opened.

| what happens | what it counts as |
|---|---|
| the box is refused or lost before that point | no start; another box, same order and seed |
| the machine itself fails later (card or disk fault, box lost) | the whole box is void; that order and seed are repeated once |
| the model does not arrive, after the tool's own retries | as a machine fault; the retries are inside the clock |
| a trainer does not install, load or make its first update | **our set-up failing, not its result,** until someone has read the cause. If the fault is ours, the box is void and repeated once. If not, it is a miss |
| our own time limit cuts a run short | not a miss, but no time either: the box stands as incomplete and is not repeated |
| a trainer runs out of memory or stops by itself | a miss, with the time it really spent |
| a finished adapter does not reach the level | a miss, with the time it really spent |

**A miss stays a miss.** It is not run again, and no time is made up for it.

**The time limit has to be wide enough,** since one cut run costs a pair its mean. The race is registered only if the limit is at least 1.2 times what the development box's figures predict for the slowest order.

## Reading

For each pair, e4b against Unsloth and e4b against Axolotl:

1. **How many of six runs reached the level,** for each side, stands first.
2. **The mean ratio of the two times is given only if both sides reached it on all six boxes.** With a miss or a missing box there is no mean and no faster side: the page shows every run with its outcome and its time.
3. The ratio is a mean of logarithms over **six paired observations**. Steps, windows and quarters of a run are not further ones. Its interval is 97.5%, so that both answers together hold at 95%.
4. **A side is called faster** if that interval leaves out 1, the gap is at least 5%, and the computed time agrees. The difference that matters is 10%.

| ratio scatters between boxes by | a 10% gap is seen | a 15% gap |
|---|---|---|
| 3% | over 99% of the time | over 99% |
| 5% | 94% | over 99% |
| 8% | 57% | 92% |
| 12% | 27% | 60% |

The page prints the scatter that the six boxes really had. If it is wide, the honest answer may be that no side is called faster.

- **Two times always stand together:** the measured one, and a **computed** one that counts each side's downloaded bytes at 1 Gbit/s. The computed one is called that everywhere, and no headline rests on it alone. If the two disagree on who is faster, neither side is.
- **If two sides have different lengths, the first lines say so.** The ratio is then a time to the target and not the speed of the same work.

## Content and form

Much of a gain on the raw prompt may be the answer's form. On another model the untrained score was 5.0% on the raw prompt and 69.5% in the chat form. So the page shows, for every adapter and for the untrained model on both prompts: answers that parse as calls, answers that are right, and right ones among those that parse. The chat form is there as a diagnostic.

**If the form is more than half of a side's gain, that is the first sentence,** and the time is called "time to the raw-prompt output" throughout. No general improvement is claimed.

## Predictions

- **W1:** all three sides install, load and train on the development box.
- **W2:** 1,000 examples are enough for each side.
- **W3:** with that length, more than half of each side's time passes before its first update.
- **W4:** all 18 runs reach the level.
- **W5:** e4b and Unsloth: neither is called faster. e4b and Axolotl: e4b is.

Our earlier rows against Axolotl are of old releases, and W5 is not taken from them.

## Before it can be registered

- The full pass has been read, and its times show that the limits of a box fit.
- The three releases are pinned, with e4b's at 0.61.0 or later.
- The kit exists, has run from end to end on a CPU with small models, and has a separate review. Not written yet: the trials, the race and its reader, Axolotl's side of all of it, and the one command.
