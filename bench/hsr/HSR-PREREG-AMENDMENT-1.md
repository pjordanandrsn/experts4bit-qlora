# HSR Amendment 1 (2026-12-24): one SQLite for the score

Amends [`HSR-PREREG.md`](HSR-PREREG.md), registered at `f9d2236d`. Written after two boxes ended before any model was downloaded, so
before the lane has a single answer. **Items, digests, rows, seeds, recipe, lines and margins stay as they are.**

**What happened.** `hsr-5090-1` never answered. The set-up of `hsr-5090-1-r1` failed: a frozen reference did not run in that image's
SQLite. The reference of `sql-test-1424` calls `MEDIAN()`, which SQLite has only if it was built with `ENABLE_PERCENTILE`. The items were
frozen under such a build; the box's image has another. The box did not name the item, so that it was this one is inferred:

| all 2,304 references under | built with `ENABLE_PERCENTILE` | do not run |
|---|---|---|
| SQLite 3.46.1, 3.51.0 | no | 1, `sql-test-1424` |
| SQLite 3.53.1, 3.54.1 | yes | 0 |

## A1. A build without `median()` gets the scorer's

`bench/sapi/sapi_data.py` registers a plain aggregate `median()` where, and only where, SQLite has none. Tests hold both to the same
results. All 2,304 references now run under each version above. **One difference stays:** as a window function (`median(x) OVER (…)`) the
added one is refused with an ordinary error, so the box may count such an answer as wrong. The score that decides (A2) uses SQLite's own.

## A2. The score is SQLite 3.54.1's

The box still scores its answers and records its SQLite version, but no decision on a box reads a score. After the last run
`hsr_reduce --data` scores every stored answer again under SQLite 3.54.1 with `ENABLE_PERCENTILE` and `ENABLE_MATH_FUNCTIONS`, and
refuses any other. **That score decides, whatever the box said.** RESULTS says how many answers moved.

## A3. The next box

By the plan's own rule it is `hsr-5090-2` and starts with seed 11. RESULTS names both earlier boxes.

## Earlier lanes

SAPI and RCT were scored in the same image as the failed box. All 4,064 stored SQL answers of their receipts were scored again under the
four versions, with the scorer as it was and as it is now: no score and no recorded reason differs.
