# Amendment 5 to the whole runs' plan: two layers first, and a fault in our reading stays ours

**Written on 2026-12-26, after Axolotl's first development box had ended and before Unsloth's had started.** No trained model of either side had been scored. It changes how these two boxes run and what counts against a setting there. How the race is decided stays as it was.

**What happened.** Axolotl 0.22.0 installed, and its documented start trained on this card to its end: 480 examples, 112 updates, then its own merge. **So our prediction W1, that it would not train with its documented start, was wrong, in Axolotl's favour.** Then our own scoring program stopped. It had built a config without the training rows, and Axolotl refuses such a config even if it is only to answer. That program had never run against the real library before.

Our box then made it worse, twice. Its receipt named Axolotl as the one that had stopped. And it wrote the same failure down for the third setting, fused attention, which **never ran**. Both faults are our kit's. The box counts as a start, so it is kept, published as void with this cause, and run again. Nothing it trained was scored, and nothing is left of it but logs and configs.

**One result of it is Axolotl's own.** With ScatterMoE, the first change, it finished one update and ran out of memory in the next:

> `torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 1.16 GiB. GPU 0 has a total capacity of 31.40 GiB of which 800.56 MiB is free.`

The change stays on the list, and the next box tries it again.

## What changes

- **The config for reading** is the one the run was trained with. Only the model's path changes. For a merged model the adapter's keys go too, and with them the merge-aware switch, which needs an adapter.
- **A rehearsal comes first.** Before the 61 GB are fetched, everything between the settings and a parsed answer runs once on the card. It uses the first two layers of the side's own model, copied byte for byte, so the number formats and widths are the real ones. On 160 examples the documented start trains, merges, loads in its own library, gives eight losses and answers eight items. If Unsloth leaves an adapter in the common form, the common program answers with it as well. Each change only has to start.
- **Any fault there ends the box, as the kit's,** after everything has been tried, so that one box shows all of them. The receipt holds the error. If a log shows that the library itself cannot start with a change, an amendment takes that change off the list before the next box. No time and no score of the rehearsal is used for anything.
- **The receipt counts the layers that e4b kept in memory.** Its own box wrote that counter down before the first update, so it says 0 for every run. By the library's own prices it should have kept 13 to 16 of the 48 layers at 4,096 tokens and 30 to 36 at 2,048. That is computed, not counted. From now on the counter is read after the last update.
- **A failed reading costs no setting its trial.** The trial's time stands, the other settings are tried, and the two long runs are read again at the end. A trial loses only if it did not train to its end, or if its trained model was read and has no loss that is a number.
- **On a development box our scoring program is ours in whatever library it runs.** Where it stops, the receipt says "kit". An independent reader still names the cause. In the race the receipt names the library it stopped in, and the plan's rule for a lost score holds unchanged.
- **Limits.** The rehearsal gets 900 seconds in all. To make room, the untrained model's loss gets 400 seconds instead of 600: it took 190 on this box. After a training of Axolotl's only its rows are counted, and that gets 120 seconds instead of 400. In the worst case the steps now take 5.54 hours on Axolotl's box and 5.70 on Unsloth's, where 60 seconds of the six hours are left.

**What the rehearsal cannot show:** whether 48 layers fit into the card's memory, how fast they answer, or a fault that only the full model has.

**What Amendment 4 said of the one gradient that stood out was half right.** It was 0.045 apart, and Amendment 4 says that it belongs to the documented start. Its box has read it again, on another machine:

| the same rows | tokens of that expert | size of its gradient in fp32 | the two paths apart |
|---|---:|---:|---:|
| the documented start | 185 | 0.0021 | 0.022 |
| the chosen settings | 187 | 0.0141 | 0.003 |

So it does belong to the start, and not to few tokens. The error itself is about equally large in both. (The second line is from the process with the planted errors, none of which lies in this expert.) The start groups these rows into other micro-batches, and there this one gradient is seven times as small, so the same error weighs seven times as much. But it was under the bar this time, with everything else equal. The timed path adds up gradients in no fixed order, as the package's own documentation says, and two of our trials with the same settings, rows and seed on one machine print different losses from the third update on. **One check on one run is one draw.** That box is published by itself, with its own rule.
