# Amendment 3 to the whole runs' plan: a time limit of ours that was a guess

**Written on 2026-12-25, before any score or training had been measured.** It changes how e4b's development box runs, and nothing about how the race is decided. A second part, for Unsloth's and Axolotl's boxes, follows before they start.

**What happened.** e4b's development box installed everything, passed the proof of its packages, loaded the model and began to score the untrained one. That score reached our own time limit of 780 seconds, and the box ended there. The limit was a guess: nobody had timed this step on this card. The untrained model rarely ends an answer by itself, so nearly every batch runs to the cap of 320 tokens. The fault is our kit's. By the plan this box counts as a start, so it is kept, published as void with this cause, and run again. No score came out of it and nothing was trained.

**The changes for e4b's box:**

- **Limits.** The untrained model's development score gets a limit of its own, 2,400 seconds. A trained model's score may take as long as it did before, or one and a half times what the untrained score took on the same box if that is more. What we do after a training's clock has stopped, a digest of all base weights among it, gets 400 seconds instead of 120.
- **A line for every batch and every hundred losses.** After the first batch the log gives the time that all answers take if every one runs to the cap. If the untrained model's do not fit into the time left, that score stops at once, with the figure.
- **Order.** The plan puts the untrained model's score before any training. Now the first short run of the documented start comes first, then e4b's gradient check, then the untrained score, then the other trials. A fault in a training then shows after minutes. The eight items are answered after the untrained score, as before.
- **Threads.** In a rented container torch starts one thread for every other processor of the whole machine, also where the container may use far fewer. Our scores, digests and checks now use as many threads as the container has processors. The timed trainings are left as each side's own user would have them, and the results say how many threads e4b and Unsloth had.
- **The gradient check's bars.** The bars for whole attention modules, norms and routers have never been calibrated on the full model. If distances beyond these bars are all that the check finds, a development box writes every one down and goes on. Anything else that it finds stops the box as before. **No bar is met by this.** No race is planned until an amendment has fixed the bars from these distances, and nothing is claimed from a setting whose distance has no explanation.

**Still open.** The limits for the 821 test answers, 1,200 seconds and 2,100 for the untrained model on both prompts, are guesses of the same kind. They are set from what the development boxes measure, before any race. Unsloth's box no longer fits into six hours with these limits, so the kit refuses to start it until the second part is written.

**Spend:** at most $8.50 for e4b's boxes with everything that ended early, and $19.00 for all three sides.
