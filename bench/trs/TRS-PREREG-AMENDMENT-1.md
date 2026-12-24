# TRS pre-registration, Amendment 1: a second box, and none with driver 615 or newer (grouped-nf4-gemm#625)

**Status: REGISTERED before `trs-5090-2` exists.** The kit is grouped-nf4-gemm's `bench/real-tiles/` at
`c2ce39ec22718c77353e89944a9dc14971868ef3`, and its `PREREG-trs-AMENDMENT-1.md` is the draft of this text. Written after `trs-5090-1-r3` ended. `TRS-PREREG.md` is not edited.

## What happened

- **Three boxes were refused before the install,** as planned: under load the cards held 1,702, 2,385 and about 950 MHz, and the floor is 2,700.
- **`trs-5090-1-r3` started and gave no answer.** The gate HELD. After bf16 the run ended as `STOPPED_AFTER_BF16`, with C4 and C2 UNTESTED. That stands.
- **The clock rule refused both arms, but not for the clock.** Their steps ran at 2,872 (`ship`) and 2,865 MHz (`cap`). The driver's clock-event flag 0x400, "Reliability", was set on 62 of 62 and 57 of 57
  busy samples, and the rule refuses from 95 % on.

**On these cards the flag comes with the driver.** Every training clock log on file of an RTX 5090, with at least 20 busy samples:

| driver | runs | logs | idle samples with the flag | busy samples with the flag | busy samples with neither flag nor power cap |
|---|---|---|---|---|---|
| 580 to 610 | 96 | 605 | 0 of 29,384 | 0 of 238,454 | 214,328 |
| 615.71 and 620.73 | 3 | 10 | 477 of 477 | 2,559 of 2,669 | **0** |

So with a new driver a step that is not power-bound carries the flag on every sample, and the rule refuses it at any clock. Only three machines had such a driver. What the flag means to its maker is not known here,
and 611 to 614 were not seen.

## What changes

1. **One more started box.** Its reading id is `trs-5090-2`. Ids `trs-5090-2-r1` to `-r8` are only for a box that ended before its install was done, one box each.
2. **One more check of the host, before the clock:** a card whose driver is 615 or newer, or cannot be read, is refused with code 18.
3. **The box's time limit is 1 hour,** down from 1.5. By the first box's times a whole run takes 24 minutes, and 32 at 500 Mbit/s, the slowest link asked for.
4. **The ceiling stays $2.50 in total** over all ids of both readings. $0.50 of it is spent.

In the kit only the runner `trs_run.sh` changes, by that check. `kernel/` and the five scripts it names are the same files.

## What does not

The bars, the rows and their order, the readings, the clock rule with its flag and its floor, and what each outcome licenses. **No rule that judges a result is loosened.**

## What was seen before this was written

The first box's verdict file reports these medians of repeated steps, with bf16 adapters. No bar read them:

| tokens | `ship` | `cap` |
|---|---|---|
| 4,096 | 2,117 ms | 2,038 ms |
| 2,048 | 1,061 ms | 982 ms |

- **They count for nothing.** They are not pooled with the second box and support no proposal. The bars' own readings were not computed.
- X and M read HELD for bf16 there. That does not count either: the second box reads all four bars anew, with both dtypes.
- The change does not favour an arm. The flag refused both, and a box that is refused has no times.
