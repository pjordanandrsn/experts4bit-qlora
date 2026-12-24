# The card-clock floor and the seconds a card waits (2026-12-24)

**No verdict, claim or figure changes here.** This note says which published rows rest on a box where the old reading of the card-clock floor would have treated the two frameworks differently. The new reading is `bench/common/card_clock_timed.py`. It binds only lanes registered after it.

## What was wrong

TC1's floor asks whether the rented RTX 5090 runs at full speed: the median clock must be at least 2,700 MHz. The median was taken over the whole log, which also holds loading, evaluation and other waiting. A card that waits drops its clock. So a framework that finishes its steps sooner has more waiting in its log, and can fail on a healthy card.

[Amendment 80](RESULTS-tc1-pos80.md) is the only TC1 comparison that rule has judged. It voided both Unsloth draws there (2,434 and 2,415 MHz) and passed both e4b draws (2,872 MHz). Under load, the same card ran at 2,902 MHz for Unsloth and 2,880 MHz for e4b. Amendment 80 stays NOT_READ: it was registered under that rule. Its page says that a floor over the timed steps alone has to be registered before a later box. This is that floor.

## How often, and against whom

`bench/tc1/clock_window_scan.py` read 480 stored TC1 training logs from 85 RTX 5090 boxes both ways. These logs have no step stamps, so seconds with GPU use of 50 % or more stand in for the timed steps. A further 55 logs had fewer than 20 such samples, or none recorded, and are not counted.

| | logs | refused on the whole log | refused under load |
|---|---:|---:|---:|
| e4b | 420 | 122 | 16 |
| Unsloth | 60 | 12 | 2 |

- No log passes on the whole log and fails under load.
- 28 of the boxes ran both frameworks. On the whole log, 7 of them would have refused one framework and passed the other (by the median of each side's draws). **Six of the seven went against e4b, and one against Unsloth.** Counting a side as passed only when every draw passes, it is 5, four of them against e4b.
- Under load it is 1 of 28: `tc1-5090-113`, whose power limit was 450 W instead of 575 W. e4b read 2,696 MHz there and Unsloth 2,835 MHz.
- Slow cards are still refused. Amendment 79's box (`tc1-5090-pos79-r1`), the slow card the floor was written after, fails both readings on 4 of 4 logs. It is not in the counts above.

## The published rows on those seven boxes

Every row was measured before the floor was registered (2026-10-24), so the rule decided none of them. They keep their status. Clocks are medians in MHz.

| box | whole log, e4b / Unsloth | power limit | rows in `docs/claims.json` |
|---|---|---|---|
| `tc1-5090-34` | 2,542 / 2,928 | 575 W | `e4b.train.h2h.unsloth.qwen3.5090.2026-10-02.native-vs-native`; also named by `e4b.train.h2h.axolotl.qwen3.5090.2026-10-02.native-steady-state` and `….scattermoe-native` |
| `tc1-5090-49` | 2,595 / 2,985 | 575 W | `e4b.train.h2h.unsloth.qwen3.5090.2026-10-03`, `e4b.train.h2h.axolotl.qwen3.5090.2026-10-03` |
| `tc1-5090-53` | 2,407 / 2,850 | 400 W | `e4b.train.h2h.unsloth.mixtral.5090.2026-10-04` (superseded), `e4b.train.h2h.unsloth.qwen3_5.5090.2026-10-04` |
| `tc1-5090-56` | 2,512 / 2,925 | 575 W | `e4b.train.h2h.unsloth.mixtral.5090.2026-10-04.absmax-dq`, `e4b.train.h2h.unsloth.qwen3_5.5090.2026-10-04.fit-mb1-dq-frozen4` (both are memory figures) |
| `tc1-5090-67` | 2,441 / 2,865 | 470 W | none |
| `tc1-5090-113` | 2,658 / 2,835 | 450 W | `e4b.train.absmax-dq.packed-4k.5090.2026-10-07` (its ratio is e4b against e4b) |
| `tc1-5090-pos80` | 2,872 / 2,424 | 575 W | none (amendment 80, NOT_READ) |

## Rows on cards that are slow under load

These boxes fail under load too, so the new reading would refuse them. The clock is not one-sided there, but a row's absolute times come from a slower card than a stock RTX 5090.

| box | clock under load | power limit | rows in `docs/claims.json` |
|---|---|---|---|
| `tc1-5090-35` | 2,407 (3 of 3 logs) | 575 W | `e4b.train.h2h.axolotl.qwen3.5090.2026-10-02.native-steady-state` and `….scattermoe-native` (its second host) |
| `tc1-5090-136` | 2,377 (4 of 4, both frameworks) | 575 W | `e4b.train.h2h.unsloth.qwen3.5090.2026-10-08.packed-4k-device-ratio.am81`, the README's packed row |
| `tc1-5090-141` | 2,512 (8 of 8) | 400 W | `e4b.train.single-ladder-auto.gpu-bound.5090.2026-10-08.am81` |
| `tc1-5090-155` | 2,644 (1 of 4) | 400 W | `e4b.train.4090-fit-read.field.5090.2026-10-22` (a memory figure) |

Whether a slow card moves a ratio between two frameworks has not been measured.
