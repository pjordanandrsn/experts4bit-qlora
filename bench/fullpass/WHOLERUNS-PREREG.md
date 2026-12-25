# Whole runs on an RTX 5090: from a clean machine to a fixed quality, against Unsloth and Axolotl set up by their own guides

**Version of 2026-12-25, for the three development boxes. The race is not registered yet: [what it still needs](#before-the-race-can-be-registered) stands at the end. The programs are written and tested on a CPU, and nothing has run on a card.** It is a plan of its own beside [the full pass](FULLPASS-PREREG.md), which stays as it is, with two sides, and is read before the race.

**Question.** On a clean machine with one RTX 5090, how long does each trainer take, everything included, to a saved adapter of Qwen3-30B-A3B that reaches a level fixed beforehand? Two answers are asked for: e4b against Unsloth, and e4b against Axolotl.

**We are not neutral.** e4b is ours, and it was tuned on this very model and card. The other two were not. The results page says so in its first lines.

**Not claimed, whatever comes out:** which of the other two is faster; that adapters which reach the level are equally good; that the model got better at tool calls in general; the shortest time possible; anything about another card, model, dataset or rank.

## What shapes the design

**Most of the learning comes early.** In lane SAPI, on tool calls with another model and rank 2, held-out loss had made 96% of its fall after 50 of 200 steps (0.270, then 0.046, 0.041, 0.037 and 0.038). On SQL it was 94%. The moment at which such a curve crosses a level is either early and trivial or late and a matter of chance. **So every run has a length fixed beforehand, and it counts if its finished adapter reaches the level.**

**Machines differ more than runs do.** On five RTX 5090 boxes with one recipe (TC1's `qwen3samestack` rows, e4b 0.46 to 0.48), e4b's step was up to 1.86 times as long on one as on another, while Unsloth's time over e4b's stayed between 2.31 and 2.47, a scatter of 3%. So all sides run on each box, and only the ratio within a box is read. **That scatter is of steps only.** Whole runs add installing, downloading and loading, and nobody has measured how much more they scatter.

## The three sides

Each side is the newest public release on the day this plan is registered, installed with the command on its own page. **All three run on the same build of torch.** Unsloth's command lets the machine's driver choose the build (`--torch-backend=auto`), so we name it there (`cu130`), which is what the other two install. A box on which the three differ is not used.

| | e4b | Unsloth | Axolotl |
|---|---|---|---|
| starts from | its one-call recipe for a fast training (`prepare_qlora_training`), its trainer's batches of 2,048 tokens, and no offloading, which its [guide](../../docs/solutions/qlora-fused-moe-experts.md) keeps for 12 and 24 GB cards | the settings on its [mixture-of-experts](https://unsloth.ai/docs/basics/faster-moe) and [Qwen3](https://unsloth.ai/docs/basics/qwen3-how-to-run-and-finetune) pages | its [example for this model](https://github.com/axolotl-ai-cloud/axolotl/blob/v0.22.0/examples/qwen3/30b-a3b-nvfp4-lora.yaml), on the ready NVFP4 copy (18.1 GB) |
| an update | 4 micro-batches of up to 2,048 tokens | 8 micro-batches of 2 rows | 1 packed row of 2,048 tokens |
| updates in 3,000 examples | 168 or more | 188, or 151 and more when it packs | 669 or more |
| change 1 | whole layers kept by length | its other kernel backend | SonicMoE's `dequant` backend, named instead of chosen by itself |
| change 2 | 2 micro-batches of 4,096 tokens | the router's loss term off | ScatterMoE |
| change 3 | one micro-batch of 8,192 tokens | 2 micro-batches of 8 rows | its fused attention kernel |

- **The size of an update follows each side's own page,** and no trial changes it. Unsloth's comes from its [guide](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide), which recommends 2 times 8.
- **All sides train in 4 bits,** so e4b's attention is set to 4 bits as well (`attn_4bit=True`). Its recipe's own default holds the attention in 16.
- **Their defaults stay on,** unlike in the full pass. Axolotl's example packs. Unsloth's release packs too (`unsloth/trainer.py`, 2026.12.16) and shrinks the batch so that an epoch keeps at least 80% of its updates; its [page](https://unsloth.ai/docs/blog/3x-faster-training-packing) still describes packing as an option.
- **e4b's start is a script, not a command.** Its own trainer reads one built-in set only, and its README sends other rows to [Loggetta](https://github.com/pjordanandrsn/loggetta/blob/main/docs/TRAINING.md), another tool of ours, which picks its own settings. We race the library, so the script is ours and short, and the page says in one sentence that e4b's README sends a user with own rows to Loggetta, and that this race does not measure Loggetta.
- **Axolotl's start may not run on this card.** Its page puts the example at about 31 GiB, and the card has 32 GB. Its documentation offers SonicMoE for data-centre cards, says that consumer cards of this generation are not supported yet, and lists the `dequant` backend for any CUDA card, as the faster one for models of this size. So it is tried.
- **What Axolotl's run delivers depends on the kernel.** With SonicMoE its example trains merge-aware. By its [page](https://github.com/axolotl-ai-cloud/axolotl/blob/v0.22.0/docs/nvfp4_lora.qmd) the merged checkpoint is then the trained model, and the adapter alone can score worse than the untrained base. So with that kernel `axolotl merge-lora` belongs to the run, its time is inside the clock and printed, and the merged checkpoint is scored. ScatterMoE has no merge-aware training, so there the adapter is scored on its base, as for the other sides.
- **Unsloth's trainer can also leave packing off by itself,** for example with some ways of masking. Every run's receipt says whether it packed, and how many rows and updates it made.
- **Unsloth's pages disagree about 4 bits.** One advises against 4-bit training of such models for now and names 63 GB for 16 bits. The other gives 17.5 GB in 4 bits. A 5090 has 32 GB, so 4 bits it is, and the results page says this.
- **Unsloth lists a ready 4-bit copy** (16.7 GB instead of 61.1 GB) and says that such copies have trouble loading for these models. We try it as a fourth change for that side, because it would save it most of its download.

**The rest of the recipe is common:** rank 16, alpha 32, learning rate 2e-4, warm-up over 10% of the updates, a cosine schedule, one epoch, only the answer trained. Axolotl's example has these values, Unsloth's guide recommends or allows each, and e4b's own trainer has the same schedule. Weight decay is Unsloth's 0.01; Axolotl's example has none.

**A limit of this:** one learning rate over such different numbers of updates favours the side that makes more of them.

## Equal effort, written down

- **Trials of 480 examples each, on that side's development box:** the documented start twice, then the three changes one after another, each on top of what was kept. A change is kept if it is faster by more than a tie. The start runs twice first because the gap between its two runs is what a tie is measured by.
- **A trial that runs out of memory, doesn't run, or ends with a loss that is no number** loses: the setting is not kept, and the page shows what happened. A last loss of exactly 0 counts as no number too, since Hugging Face's Trainer prints that in its place by default. If that is the documented start itself, the first change that runs takes its place and runs twice.
- **Faster means the predicted whole time:** the download, computed at 1 Gbit/s, plus loading, start-up and the trial's 480 examples as measured, plus 2,520 more at the pace of the trial's second half. A long warm-up counts here, as it would for a user.
- **A tie** is a gap under 2%, or under the gap between the two runs of the documented start if that is larger. On a tie the documented setting stays. Two percent, because repeats are not closer than that: in TC1's boxes 1 to 152, 209 arms ran twice on one RTX 5090, and the median step differed by more than 1% in 46% of them and by more than 2% in 28%.
- **`EFFORT.md` is published** with the page: for each setting its source or the word "default", what was tried, what was not, and the hours spent on each side. It says that we know our own library far better, which no log can even out.
- Other projects are described in our own words, with links. None of their code goes into this repository.

## The development boxes: settings, target and length

**They run e4b's release from its exact commits, before it is published;** the race runs published packages only, and its program refuses a commit. **If the published package folders are not byte for byte those of the commits, e4b's development box is void and is repeated before any race,** and the program that sets up the race asks for that comparison. Until the packages are out, e4b's predicted time counts what the install really fetched, both repositories included: about 240 MB more than the two packages, which is 2 seconds at 1 Gbit/s and the same in every trial of e4b.

**Each side has a box of its own,** with one RTX 5090, before the race. Whatever compares two times stays on one machine: all trials and trainings of a side. No time is compared between sides here, only losses and scores on the same items. Everything is decided in one step, after all three boxes are home, and frozen in an amendment.

**They read development items only:** SAPI's 800 tool-call test items. None is among the 3,000 training rows, the 64 calibration rows or the 821 test items, and no test item offers a function that one of them offers. "Untrained" always means the common program's 4-bit base, the same for all sides.

**First comes what everything else rests on,** so that a fault in it shows before a training is paid for: the side's install, the untrained model's score, e4b's documented start through the full pass's gradient check, and after the first trial that worked, eight items answered by what it trained. The box ends there if one of these fails. Axolotl can deliver in two forms, a merged checkpoint or an adapter, so each is tried on eight items; a form that can't be scored loses its trials, and the box goes on with the other. The check names the packages it ran on by version and commit; right after the install, every file of theirs is held against git's own record of that commit.

**e4b's box goes first and installs the other two as well,** to show early whether they can be installed at all. If one can't, that is written down, and e4b's box goes on: each side is judged by its own box alone. One thing does end it: another library that brings another build of torch, since all three have to run on the same one.

On each box:

1. The trials above. If e4b's chosen settings are not its documented start, they go through the gradient check too, and the start is used if the gradients differ. A check that gave no answer needs a named cause like any other stop.
2. The side trains on 3,000 examples and on 1,000, with its chosen settings. **If packing left it fewer than 188 updates over the 3,000, the number that 16 rows an update make, it does both a second time with packing off.** That can happen to Unsloth. It can't to Axolotl, whose packed row is an update of its own: without packing it would make 3,000 updates of one example. This rule helps the competitors, not us.
3. The untrained model's loss is read, and e4b's documented start runs once, on the other two boxes as well. The first has to agree on all three boxes, in the base weights' digest and to 0.001 in the loss. Otherwise losses from different boxes are not compared, and no target is set. The second shows how fast each machine is.

**Nothing is decided from what is left over.** Every trial, training, check or score that is missing gets a cause from an independent reader first. If the machine, the network, the box's hours or our kit is the cause, that box is run again. Only what the side's own library or its own instructions caused counts as "not kept" or "not passed". The receipt says whose program it was that stopped, and **a failure of another side's library on that box, ours included, is never held against it:** the box is run again. **So it is if one of our own time limits stopped something there.** That is our doing and not the library's, so the limit is raised first. On Unsloth's box this has a ceiling: with every step at its limit, 900 seconds of the six hours are left. A score whose loss is no number is missing.

Then, from the three boxes together:

4. **The target** is a mean loss per answer token on the 800 development items. It lies 90% of the way down from the untrained model to the worse of the **two competitors'** adapters after 3,000 examples. If a side trained them twice, the better one counts. Ours has no part in it. An adapter that fails the five-point test on the first 400 development items sets no target; then the other competitor's does, and if both fail, there is no race. The same holds for a competitor whose library could not finish a run on 3,000 examples.
5. **It is an operational target and nothing more:** 90% is a convention, and no measured spread stands behind it.
6. **What passes:** a run on 1,000 examples with 95% of the way, so that a length isn't chosen on the edge, and a run on 3,000 with the target itself. Both need the five points.
7. **Of a side's runs that pass, the one with the shortest predicted whole time is raced.** If none passes, the side is not raced, and the page says so once the cause has been read. **e4b and one competitor are enough for a race.**

**Three limits of this:**

- A loss that turns into no number in the very last update stands in no log, because that loss was printed before the update. The scores show it, but only the first trial of each form is scored, so a later trial could be kept with it. The two trainings with those settings would then most likely show it.
- Packing, target and length are all chosen on the same 800 items, the 400 among them, so a loss there flatters a little. Only the 821 test items take no part in any choice.
- Each side's settings are chosen on one machine, and its best ones may differ on another. In the race all sides run on the same machines.

**Refused machines:** e4b's box may be replaced once if the machine is refused before it counts as a start. The other two are replaced only after a new approval.

## The race

- **Six boxes,** a fixed number, all published, with no early stop. Of any two sides each goes first on three boxes, and each box has its own seed, the same for all sides:

| box and seed | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| three sides | e4b, Unsloth, Axolotl | e4b, Axolotl, Unsloth | Unsloth, e4b, Axolotl | Unsloth, Axolotl, e4b | Axolotl, e4b, Unsloth | Axolotl, Unsloth, e4b |
| two sides (X: the other one) | e4b, X | X, e4b | e4b, X | X, e4b | e4b, X | X, e4b |

- **A receipt counts only if it is from this race:** the releases, the build of torch, settings, examples, time limits, orders and seeds of the plan, the same model files, the untrained model's digest and loss, and rows and updates within 10% of the development run's. Any other is refused, and a box can't be handed in twice.
- **The clock** starts at the install command and stops at the closed adapter file, or at the closed merged checkpoint where that is the trained model. Each side has an empty environment, empty caches and its own download. Install, download, conversion, loading, kernel tuning, training and saving are inside. Scoring is outside. **The time from the end of the installation is printed as well,** since Axolotl also offers a ready image for rented cards.
- **A run reaches the level** if its adapter is at or under the target on the development items and answers at least 5 points more of the 821 test items right than the untrained model does on the same raw prompt.
- **The 821 test items are not untouched:** the full pass has read them once by then. No setting, target or length of this plan is chosen from them, and each adapter answers them once.
- **An adapter is scored on the base it was trained on.** The common program of the full pass answers if a side's base weights are its own, byte for byte. Otherwise the side's own library answers with the same decoder settings, and the page says which. **e4b has no such way out:** the common program scores it, or nothing does until an amendment says otherwise. On a small model its recipe and the common program made the same base, digest for digest, once both stored the experts' scales in the short form that is their default on a card. The first box shows whether that holds there.
- **Another loader can give an adapter another loss.** With Axolotl 0.20.0, on a model of two layers, one adapter's loss differed by 0.040 between ScatterMoE, which it was trained on, and a plain PEFT load. So the page names the program that scored each side.
- **The card's clock, power draw and temperature** are read every five seconds while a side trains, and printed beside its times. They decide nothing. A box whose clock lay below 2,700 MHz under load is named. The busy threads of the whole machine are read and printed in the same way, since a neighbour on a shared host can slow a run down. **A development trial counts as run on a busier machine if more than 4 threads above the mean of the documented start's two runs were busy;** a change kept or dropped there is named as such, and that decides nothing either.
- **One command** builds the environments, runs the sides, scores them and prints the result beside ours. Our boxes use that same command. Before the race, a reviewer who has only the page runs it in an empty container.

## When something goes wrong

Fixed here, before any time is seen. **A box counts as a start from the first test of our own code on its card, in the race from its first clock,** and from then on its result is kept and published, a void one too. **No box is taken again because it was slow or its result was bad.** Before that point the box has to show one RTX 5090, not the laptop's and not the D, a driver from 580 to 614, a network of 1 Gbit/s, 100 GB of usable memory and 300 GB of free disk; if the network slows down later, the time stands.

**Every stop's log is published, and an independent reader names its cause, not we,** before the times of that box are opened. "Our kit" means the programs of this plan. It never means the e4b library.

| what happens | what it counts as |
|---|---|
| the box is refused or lost before that point | no start; another box, same order and seed |
| the machine itself fails later (card or disk fault, box lost), even after a side has finished | the whole box is void; that order and seed are repeated once |
| the network fails or a public server is down, after the tool's own retries | as a machine fault; the retries are inside the clock |
| the box's paid hours run out before a side's own limit | as a machine fault |
| the untrained model has no score, or is not the development boxes' | the whole box is void: our kit's fault or the machine's, never a side's |
| a package version is missing, gated or in conflict with another | the library's own instructions: a miss |
| a side does not install, load or make its first update | **our set-up failing, not its result,** until the reader has named the cause. Our kit: the box is void and repeated once. The library or its own instructions: a miss |
| a library crashes or runs out of memory later, e4b as well | a miss, with the time it really spent |
| a side reaches our time limit | by the cause that the reader names. The network, the machine or our kit held it up: as above, the box is void. Otherwise not a miss, but no time either: its run stands as incomplete and is not repeated |
| a finished adapter does not reach the level | a miss, with the time it really spent |
| a finished adapter gets no score | by the cause that the reader names, as above. If our time limit or another side's library is the cause, the box is void: it is no miss of the side that trained it |
| our own work after the adapter file is closed fails or takes too long | nothing: the run is finished, and its time stands. But without a count of the rows it trained on, that pair is not compared |

- **A miss stays a miss.** It is not run again, and no time is made up for it. Each side is judged for itself, also if two fail on one box.
- **A repeat that is void too is not repeated.** That box is then missing.
- **The time limit is set for each side,** at no less than twice what its development box predicts for it, scaled to the slowest of the three boxes by e4b's documented start, since the same step took up to 1.86 times as long on another box.

## Reading

For each pair, e4b against Unsloth and e4b against Axolotl:

1. **How many of six runs reached the level,** for each side, stands first.
2. **The mean ratio of the two times is given only if both sides reached it on all six boxes.** With a miss or a missing box there is no mean and no faster side: the page shows every run with its outcome and its time.
3. The ratio is a mean of logarithms over **six paired observations**. Steps, windows and quarters of a run are not further ones. Its interval is 97.5%, so that both answers together hold at 95%.
4. **A side is called faster** if that interval leaves out 1, the gap is at least 5%, and the computed time agrees. The difference that matters is 10%.

| ratio scatters between boxes by | 10% faster is seen (ratio 0.90) | 10% slower (1.10) | 15% faster (0.85) | 15% slower (1.15) |
|---|---|---|---|---|
| 3% | over 99% of the time | over 99% | over 99% | over 99% |
| 5% | 94% | 88% | over 99% | over 99% |
| 8% | 57% | 48% | 92% | 82% |
| 12% | 27% | 22% | 60% | 46% |

- **A mean is not certain.** If 2% of the runs miss, only 78% of such races give a pair its mean.
- **The 97.5% rests on normal scatter,** which six boxes can't show. So all six ratios are printed beside it.
- The page prints the scatter that the six boxes really had. If it is wide, the honest answer may be that no side is called faster.
- **Two times always stand together:** the measured one, and a **computed** one that counts each side's downloaded bytes at 1 Gbit/s. The computed one is called that everywhere, and no headline rests on it alone. If the two disagree on who is faster, neither side is.
- **If two sides have different lengths or updates, the first lines say so.** The ratio is then a time to the target and not the speed of the same work.

## The headline, fixed beforehand

Both answers stand in one sentence, the faster tool is named first, and a loss of e4b is the title.

| what came out | what the page says |
|---|---|
| a side is faster | "From a clean machine to a held-out loss of L on tool calls, X took N% less time than Y on six RTX 5090 boxes (97.5% interval A to B; training alone: ratio R)." |
| undecided | "Neither side was faster," with the interval |
| a miss, a missing box or a missing count of rows in the pair | how many of six runs reached the level, and no word on speed |

If more than half of the time passes before the first update, the page never says that a side trains faster.

## Content and form

Much of a gain on the raw prompt may be the answer's form. On another model the untrained score was 5.0% on the raw prompt and 69.5% in the chat form. So the page shows, for every adapter and for the untrained model on both prompts: answers that parse as calls, answers that are right, and right ones among those that parse. The chat form is there as a diagnostic.

**If the form is more than half of a side's gain, that is the first sentence,** and the time is called "time to the raw-prompt output" throughout. No general improvement is claimed.

## Predictions

- **W1:** all three sides install, load and train on their development boxes, Axolotl not with its documented start but with a change.
- **W2:** 1,000 examples are enough for each side.
- **W3:** with that length, more than half of each side's time passes before its first update.
- **W4:** all 18 runs reach the level.
- **W5:** e4b and Unsloth: neither is called faster. e4b and Axolotl: e4b is.

Our earlier rows against Axolotl are of old releases, and W5 is not taken from them.

## Before the race can be registered

The development boxes start earlier, since they compare no times between sides. Only the last two points hold for them too.

- The full pass has been read, and its times show that the limits of a box fit.
- The three releases are published and pinned, with e4b's at 0.61.0 or later, and its packages are the files that its development box ran.
- **Every box's steps fit into its hours, each at its own time limit,** the development boxes' too. A box may run for six hours at most. The machine's start, the time limits of the sides, the checks, the downloads and the scoring, the untrained model's included, have to fit into that together and be paid for in full. If they don't, the race is not registered as it is written here.
- The kit exists, has run from end to end on a CPU with small models, and has a separate review. Written, and tested on a CPU: the [settings](../wholeruns/whole_sides.py), the [clock](../wholeruns/whole_clock.py), the [training](../wholeruns/whole_train.py) and [scoring](../wholeruns/whole_score.py) scripts and the [two decisions](../wholeruns/whole_read.py). So is the [program that runs a box](../wholeruns/whole_box.py), from end to end, with stand-ins for all three libraries. With small models on a CPU, e4b's training, its gradient check and the scoring have run for real, and so has Unsloth's training, but through the other trainer that it uses there. Not yet: any side's whole install, any run of Axolotl, and anything on a card.
