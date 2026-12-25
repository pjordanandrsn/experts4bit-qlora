# HSR read: trained on SQL five times, the half-size Qwen3.6-35B-A3B kept up with the whole model (PASS)

**Question.** Does RAZOR's published cut of Qwen3.6-35B-A3B, 128 of 256 experts per layer, train on SQL as well as the whole model?

**Answer.** Yes, within the margin set before the run. The cut scored 0.6 points above the whole model (one-sided 95 % bounds: 2.1 points above and 0.8 points below), within the margin of 4.5 points, and the gradients of 0 of 5 cut runs and 0 of 5 whole-model runs broke down in training. Its loss on the test answers was 0.0010 nats lower, which chance could explain.

| line | read | bar | |
|---|---|---|---|
| score, points of right answers the cut loses | -0.6, upper bound 0.8 | at most 4.5 | met |
| stability, runs whose gradients broke down | cut 0 of 5, whole 0 of 5 | cut at most 1 | met |
| speed, training tokens per second, cut over whole | 1.156, lower bound 1.138 | above 1.10 | met |
| memory, most the cut held in training | 17.24 GiB | at most 22.5 GiB | met |
| memory saved at the peak, smallest of five | 9.97 GB allocated, 9.85 GB reserved | at least 8.3 and 7.0 GB | met |
| learning, smallest fall of the loss in ten runs | 0.357 nats | at least 0.25 | met |

**What this licenses:** with this recipe on this task the cut trains to within 4.5 points of the whole model, at the measured speed and
memory. It does not say that the cut is better.

Registered in [`HSR-PREREG.md`](HSR-PREREG.md) and [Amendment 1](HSR-PREREG-AMENDMENT-1.md) (#2355), run on one RTX 5090:
[`receipts/hsr-5090-2/`](receipts/hsr-5090-2/README.md).

## The five pairs

Whole model / cut. Right answers are of 2,304.

| seed | right | loss on the test answers, nats | training tokens per second | peak allocated, GB | step tested |
|---|---|---|---|---|---|
| 11 | 1,702 / 1,722 | 0.1462 / 0.1459 | 1,211 / 1,410 | 27.28 / 17.22 | 200 / 200 |
| 12 | 1,699 / 1,711 | 0.1470 / 0.1476 | 1,243 / 1,408 | 27.22 / 17.19 | 200 / 200 |
| 13 | 1,695 / 1,692 | 0.1470 / 0.1477 | 1,224 / 1,395 | 27.24 / 17.18 | 200 / 200 |
| 14 | 1,632 / 1,694 | 0.1610 / 0.1488 | 1,195 / 1,399 | 27.28 / 17.25 | 100 / 200 |
| 15 | 1,677 / 1,657 | 0.1469 / 0.1528 | 1,203 / 1,413 | 27.24 / 17.27 | 200 / 200 |

- **Spread between seeds:** 1.3 points for the whole model and 1.1 for the cut, 0.0064 and 0.0026 nats. The plan had assumed 0 to 2 points
  and 0.003 to 0.012 nats.
- **One answer changed when all were scored again.** The machine's SQLite 3.50.3 refused a query of the whole model (seed 14) that 3.54.1,
  the version the plan names, runs and finds right. The machine's own count is therefore 1,631 for that run. The verdict is the same.

## Published beside the score, without a vote

**Loss.** On the test answers the cut's loss is 0.0010 nats lower than the whole model's (one-sided 95 % bounds: 0.0068 lower and 0.0047
higher). It is not shown to be higher, and the upper bound is within the 0.015 nats the plan named. The plan says why this does not decide:

> In RCT's SQL run the cut's training loss was already 0.0166 nats higher over the last 60 steps, and nobody has tied such a margin to right
> answers. A gap that close to 0.015 cannot be placed on either side of it by this test. What the test can show is whether the cut's loss is
> higher at all.

**Load.** The five loads of each model:

| | whole | cut |
|---|---|---|
| seconds, the first load and the longest of the other four | 52 and 29 | 28 and 21 |
| peak while loading, allocated / reserved | 23.25 / 23.50 GB | 14.05 / 14.17 GB |

## After the fact

Nothing here was registered, and none of it changes the verdict.

- **The 0.6 points are mostly one seed.** Seed 14 gives 62 of the 71 answers the cut is ahead by, and without it the cut is 0.1 points above.
- **The gradients did jump, but came back.** A breakdown was five steps in a row above ten times the recent median. There were
  10 such steps in the cut's five runs, the largest norm 1,744, and 6 in the whole model's, the largest 245. No run had more than two in a row.
- **The cut started lower and gained more.** Untrained, on the first 800 items, it was 562 of 800 right for the whole model and 533 for the cut.
  After training the five runs average 589.0 and 593.6 on the same items: 3.4 points gained, and 7.6.

## Against the earlier run

RCT trained the same cut once and stopped (STOP_SQL). That verdict stands. Its score, 25 of 800 fewer right, met its bar. What missed was the
fall of the held-out loss: 80 % of the whole model's, where 90 % was required.

**These five runs would miss that bar too.** It was not a bar of this test, and this was read after the fact:

| seed | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|
| fall of the held-out loss, cut over whole | 81 % | 80 % | 82 % | 81 % | 81 % |
| lowest held-out loss, cut less whole, nats | +0.0021 | +0.0087 | -0.0018 | +0.0050 | +0.0021 |

The cut has less to lose. Its held-out loss starts at 0.506 against 0.587, and ends about where the whole model's does.

The breakdown of the gradients that RCT saw did not come back. Why it happened then is not known.

## Which package this is about

The box installed package tree `c161040fff18edcb67432476d5b610216771c160`, `main`'s own when the registration was pushed, at commit
`eb72379df128004f46c8f691cd35113606271114`. `main` has changed since, also in files this run used (the loader, the fused training path, the
chunked loss: #2350, #2362, #2363). So these numbers are about that tree and claim nothing about a newer one.

## What it does not show

- Any other task, recipe, seed count or cut. 142 of the 2,304 items share a table definition with a training row, for both models alike.
- That the cut trains on a 24 GB card. The cut ran under a limit of 22.5 GiB on a 32 GB card.
- Anything with experts kept in host memory. All experts were on the card.

## Boxes that ended early

Two boxes before this one ended before any model was downloaded, together about 1 % of the ceiling; all three used about half of it.

- `hsr-5090-1` could not be reached after it started. Nothing ran.
- `hsr-5090-1-r1` stopped in the set-up: its SQLite has no `MEDIAN()`, which one reference needs. Amendment 1 followed.

## Checked

The verdict recomputes from the receipts, and the tables and counts above are read from them (`tests/test_hsr_results.py`). All 24,640
answers, the 1,600 untrained ones included, were scored a second time on another machine. No default changes.
