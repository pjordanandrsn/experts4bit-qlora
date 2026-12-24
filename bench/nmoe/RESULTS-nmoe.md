# NMOE read: cut to 128 experts, the release loses too much on SQL and API calls (DROP_TRAILS)

Registered in [`NMOE-PREREG.md`](NMOE-PREREG.md) and [Amendment 1](NMOE-PREREG-AMENDMENT-1.md) (#2331) and run once, on one RTX 5090:
[`receipts/nmoe-5090-1-r1/`](receipts/nmoe-5090-1-r1/README.md). Qwen3.6-35B-A3B in NF4, greedy, chat prompt with thinking off, no training.

**Verdict: DROP_TRAILS.** In NF4 on these items, the 128-expert release loses more than the registered 4 points on both tasks: 336 items on
SQL and 102 on API calls, against 32 allowed. The frozen cut of the same size, the control, stays inside that line on both (11 and 17). The
release does not lead the control, it trails it by 410 items. There is no step 2 with it.

We found no fault of ours that explains the loss, but one is not excluded: see [below](#is-the-loss-ours).

| right answers of 800 | experts per layer | SQL | API calls |
|---|---|---|---|
| original (`orig256`) | 256 | 568 (71.0%) | 555 (69.4%) |
| Nested-MoE release, first 128 (`rec128`) | 128 | 232 (29.0%) | 453 (56.6%) |
| frozen cut, RAZOR's list (`razor128`) | 128 | 557 (69.6%) | 538 (67.2%) |
| Nested-MoE release, uncut (`rec256`) | 256 | 579 (72.4%) | 559 (69.9%) |

| difference in items (points, paired standard error; won / lost) | SQL | API calls | registered bar |
|---|---|---|---|
| `rec128` against the original | -336 (-42.0, 1.9; 15 / 351) | -102 (-12.8, 1.5; 31 / 133) | at least -32 on each task |
| `razor128` against the original | -11 (-1.4, 0.9; 22 / 33) | -17 (-2.1, 1.1; 27 / 44) | the same line, reported only |
| `rec256` against the original | +11 (+1.4, 0.6; 16 / 5) | +4 (+0.5, 0.8; 25 / 21) | none |
| `rec128` against `razor128` | -325 (-40.6, 2.0; 29 / 354) | -85 (-10.6, 1.5; 34 / 119) | at least +32 over both, and two standard errors |

- **Lead of the release over the frozen cut, both tasks together:** -410 of 1,600 items (-25.62 points, standard error 1.24).
- **The frozen cut itself within 32 items of the original on both tasks:** yes.
- **Scoring:** 1 of 128 repeated items changed score with half the batch size, against a limit of 10.
  The original's lower share is 69.4%, against a floor of 50%.
- **Answers that did not run or parse** (SQL, API): `orig256` 0.4%, 1.5%; `razor128` 0.6%, 3.6%; `rec128` 48.4%, 15.8%; `rec256` 0.5%, 1.6%.
- **Memory:** the expert modules hold 15.48 GiB with 256 experts and 7.74 GiB with 128, a difference of 7.74 GiB (the plan's
  formula: 7.74 GiB, and 7.76 with the routers).
  Peak allocated while answering, batches of 32: `orig256` 28.73 GiB; `razor128` 20.86 GiB; `rec128` 20.86 GiB; `rec256` 28.73 GiB.

## Is the loss ours?

**What breaks is the form, not the subject.** 387 of `rec128`'s 800 SQL answers do not run; in the other arms it is 3 to 5.
Of those 387, 254 have no `FROM` at all: `SELECT SUM(vaccinations) WHERE location = 'Rural'`. No SQL answer of another arm lacks it. API
calls lose their form in a similar way: `location(city="Los Angeles", venue="")` where the original writes `location={"city": "Los Angeles"}`.

Ruled out:

- **Wrong files.** All 53 files the box used are the published revision's, by digest, the 42 weight files included.
- **Wrong experts.** The kept ids hash to the value the release's authors publish for 128 experts. The ids name the stored rows: each of the
  release's 10,240 router rows is nearest to the same-numbered row of the original (`release-check.json`).
- **A bad cut or load.** All 1,026 tensors of the cut were read back and compared with their source. The loader starts from empty tensors,
  stops if one is left empty and reports any it skips; it reported none (`rec128.log`). `razor128` went through the same cutter and loader
  and holds the same number of bytes. The release's own weights read well uncut (`rec256`).
- **Prompt, batching or scoring.** Every arm got the same token ids in the same batches (`prompts_sha256` in `arm-*.json`), and the same
  scorer. SQL prompts that needed no padding failed about as often as the rest: 38 of 83, against 349 of 717. That count was made after the
  run from the public tokenizer and is not in the receipts.

Not ruled out:

- **A fault only this cut would show.** NMOE did not run the release on a benchmark its authors report, nor compare its cut with a file made
  by their exporter. Either would test our cut directly.
- **NF4.** The release at 128 experts was not read in bf16. NF4 did no such harm to the same weights uncut, or to the other cut.
- **Thinking off.** The release was tuned with thinking on. All arms ran with it off, and only this one suffered.

**This does not contradict the release's own claim.** Its authors tuned it on questions about images. At 128 experts they report 97.9% of
the original's mean score over seven image benchmarks and two text-only science benchmarks, and they claim nothing for SQL or API calls.
NMOE cannot say whether the ranking, the tuning or something else costs the most here.

## What it does not show

- Anything about other tasks, long prompts, images, thinking mode, bf16 weights, or any trained model.
- Why the release and the frozen cut differ or agree. They differ in ranking, in calibration data and in recovery at once.
- What RAZOR's current code would select. The control is the list its authors published, and it was made from text that includes code
  and tool calls, so on these two tasks it is a strong control.
- Any speed. None was registered.
- That other orders of the items or other decoding settings give the same scores. One was read.

## Checked

The verdict, both tables, the lines under them and the counts of broken answers recompute from the receipts (`tests/test_nmoe_results.py`).
Before publication a second scorer, written separately from the registered rules and sharing no code with the kit, gave the same score on all
6,528 answers. No default, claim or release changes.
