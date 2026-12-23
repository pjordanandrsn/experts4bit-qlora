# NMOE read: UNKNOWN (UNKNOWN)

Registered in [`NMOE-PREREG.md`](NMOE-PREREG.md) and [Amendment 1](NMOE-PREREG-AMENDMENT-1.md) (#2331) and run once, on one RTX 5090:
[`receipts/nmoe-5090-1-r1/`](receipts/nmoe-5090-1-r1/README.md). Qwen3.6-35B-A3B in NF4, greedy, chat prompt with thinking off, no training.

**Verdict: UNKNOWN.** UNKNOWN

| right answers of 800 | experts per layer | SQL | API calls |
|---|---|---|---|
| original (`orig256`) | 256 | UNKNOWN | UNKNOWN |
| Nested-MoE release, first 128 (`rec128`) | 128 | UNKNOWN | UNKNOWN |
| frozen cut, RAZOR's list (`razor128`) | 128 | UNKNOWN | UNKNOWN |
| Nested-MoE release, uncut (`rec256`) | 256 | UNKNOWN | UNKNOWN |

| difference in items (points, paired standard error; won / lost) | SQL | API calls | registered bar |
|---|---|---|---|
| `rec128` against the original | UNKNOWN | UNKNOWN | at least -32 on each task |
| `razor128` against the original | UNKNOWN | UNKNOWN | the same line, reported only |
| `rec256` against the original | UNKNOWN | UNKNOWN | none |
| `rec128` against `razor128` | UNKNOWN | UNKNOWN | at least +32 over both, and two standard errors |

- **Lead of the release over the frozen cut, both tasks together:** UNKNOWN.
- **The frozen cut itself within 32 items of the original on both tasks:** UNKNOWN.
- **Scoring:** UNKNOWN of 128 repeated items changed score with half the batch size, against a limit of 10.
  The original's lower share is UNKNOWN, against a floor of 50%.
- **Answers that did not run or parse** (SQL, API): UNKNOWN.
- **Memory:** the expert modules hold UNKNOWN GiB with 256 experts and UNKNOWN GiB with 128, a difference of UNKNOWN GiB (the plan's
  formula: 7.74 GiB, and 7.76 with the routers). Peak allocated while answering, batches of UNKNOWN: UNKNOWN.

## What it does not show

- Anything about other tasks, long prompts, images, thinking mode, bf16 weights, or any trained model.
- Why the release and the frozen cut differ or agree. They differ in ranking, in calibration data and in recovery at once.
- What RAZOR's current code would select. The control is the list its authors published, and it was made from text that includes code
  and tool calls, so on these two tasks it is a strong control.
- Any speed. NMOE timed nothing.
- That other orders of the items or other decoding settings give the same scores. One was read.

## Checked

The verdict, both tables and the lines under them recompute from the receipts (`tests/test_nmoe_results.py`). No default, claim or
release changes.
