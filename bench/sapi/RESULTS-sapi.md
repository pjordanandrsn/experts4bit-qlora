# SAPI read: 200 steps of a rank-2 adapter move SQL by 2.5 points and API calls by 1.4 on Qwen3.6-35B-A3B (STOP_NO_GAIN)

Registered in [`SAPI-PREREG.md`](SAPI-PREREG.md) (#2320) and run once, on one H100: [`receipts/sapi-h100-1/`](receipts/sapi-h100-1/README.md).

**Verdict: STOP_NO_GAIN.** A pilot on stacking an SQL and an API adapter needs two adapters that each add at least 5 points. Neither
did, so there is no pilot with this recipe.

| 800 test items each | base, raw prompt | base, chat prompt | SQL adapter | API adapter |
|---|---|---|---|---|
| SQL | 554 (69.2%) | **568 (71.0%)** | **588 (73.5%)** | 558 (69.8%) |
| API calls | 40 (5.0%) | **556 (69.5%)** | 288 (36.0%) | **567 (70.9%)** |

- **SQL:** +2.5 points over the base's better form, paired standard error 1.3 (62 items won, 42 lost).
- **API calls:** +1.4 points, standard error 1.4 (67 won, 56 lost). That is not distinguishable from zero.
- **Loss fell much more than the score rose:** held-out loss went from 0.584 to 0.146 (SQL) and from 0.270 to 0.037 (API). It is read on
  the raw prompt, where the untrained model scored 5.0% on API calls. Trained on that prompt, it reaches what the chat prompt gave it
  for nothing. 72% of its raw-prompt answers did not parse, so most of what the API adapter learned looks like the answer's format.
- **Few of the base's errors were format errors:** in the chat form 0.5% of its SQL did not run and 1.9% of its API answers did not
  parse. The rest were wrong answers, and the adapters fixed about as many as they broke.
- **Scoring was steady enough:** 4 of 128 repeated items (3.1%) changed score with the batch size, against a limit of 5%.

**The stack check would also have failed.** It is reported because the next attempt has to deal with it; it did not decide the verdict.
Fused against reference logits with both halves loaded differed by 0.0523 (relative L2), just over the bar of 0.05. Each half alone
against its own adapter differed by 0.031 (SQL) and 0.047 (API). Dropping a half moved the logits by 0.47 and 0.67, so the halves are
in use. This run does not say where the differences come from.

## What it does not show

- That these tasks cannot be learned: one recipe (rank 2, 200 steps, one seed) was read. More steps, a higher rank or the chat prompt as
  the training format are untested.
- Whether stacking keeps both skills. No stacked adapter was scored.

## Checked

The verdict recomputes from the receipts (`tests/test_sapi_results.py`). Before publication a second scorer, written separately and sharing
no scoring code, gave the same score on all 6,400 answers. No default, claim or release changes.
