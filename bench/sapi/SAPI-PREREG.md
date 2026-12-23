# SAPI: is there room to train an SQL and an API specialist on Qwen3.6-35B-A3B?

Work item and owner line: issue #2320. This document is pushed alone, before the harness and before any measurement. The
harness follows on the same branch (`sapi_ids.json` SHA-256
`245d9989e381e6756037ce29468a98d19ab43430a32f6c09e7af35a287236675`), and the box runs that branch's head. SAPI is the first
stage of a pilot that asks whether two small expert-LoRA adapters, trained apart on SQL and on API calls, can be stacked
into one that does both. The pilot is worth running only if the base model leaves room on both tasks, a small adapter
gains on each, scoring is affordable, and a stacked adapter runs on the fused GPU path. SAPI reads those four things. It
says nothing about whether stacking keeps both skills, and it does not score the stacked adapter on either task.

## Model, stack and path

- `Qwen/Qwen3.6-35B-A3B` at `995ad96eacd98c81ed38be0c5b274b04031597b0`, config SHA-256
  `93a4693fa9d8392fbfccd4b3c9873f4bfdcb14fdede978b123d07d19675efe99`.
- e4b main `99e470bf7cbd5f3462516efa9c3db7183d432d5b` (package tree
  `87e5276ec7ffb9d8f241eb9e57790b7ff9634659`, digest of its Python files
  `1afe49a000548cdf0349b7b87d90cc1fe86fa28821643ad78b5604c00a090ac7`). grouped-nf4-gemm 0.52.0 at
  `5216f9fb2b9ebf3d0d26c0e5ed2151172e7dad5d`. torch 2.8.0+cu128, triton 3.4.0, transformers 5.18.0,
  bitsandbytes 0.50.2, datasets 5.2.0.
- The launch commit is the head of `registration/sapi` with this main in it. The run records that commit, the
  installed stack, the snapshot and the card before it starts, and any pin that differs is VOID.
  If main or the stack has to move first, an amendment lists each change to the path and why the reading stands.
- One H100 (NVL, PCIe or SXM), all experts resident in NF4 with compressed absmax. The package trainer is run unchanged
  (`train.main()`, `FAST_TRAIN=1`). Generation uses Hugging Face `generate` on the same patched model, so scoring and
  training share the fused expert path and its grouped adapter delta.

## Items

Both datasets are Apache-2.0. `sapi_ids.json` freezes each file's revision and SHA-256, the ids of every item in order,
and a digest of each part. The box rebuilds the items and refuses a different digest.

- **SQL**: `gretelai/synthetic_text_to_sql`. An item is kept if its reference is a SELECT that runs in SQLite on the
  item's own schema and rows and returns at least one non-null value. Training items come from the first
  24,000 rows of the dataset's training file, test and validation items from its test file and training rows 24,000 to
  48,000.
- **API**: `Team-ACE/ToolACE`. An item is the first turn of a conversation, kept if the answer is a list of calls that
  parses and uses only offered functions and known arguments.
- Prompts are at most 768 tokens and references at most 256, so no example is cut.
- SQL test and validation items must be able to show a mistake. Each reference is edited one mistake at a time: a WHERE,
  HAVING, ORDER BY, LIMIT, DISTINCT or AND/OR term left out, or an aggregate, comparison (`=` in a WHERE included) or sort
  direction swapped. An item is kept only if at least one edit runs, every edit that runs scores as wrong, and neither
  `SELECT 0` nor `SELECT 1` scores as right. This keeps 3,910 of 16,256 candidates. Training items are not filtered this
  way, so the test leans towards filtered, aggregated and sorted queries.
- 800 test and 64 validation items per task. 8,000 SQL and 3,000 API training items. Order is a hash of the id. No
  training item shares any of these with a test or validation item: the normalised question; for SQL, the CREATE TABLE
  text; for API, the name of any offered function, ignoring case, spaces and punctuation. A training question that shares
  at least 60% of its character trigrams with a held-out question of its task is left out too.

## Scoring

- An answer that starts at once (SELECT, WITH ... AS, a parenthesis; for API a bracket) runs to the next fence or `###`
  header. Otherwise the answer is the first fenced block. An opening like "Select the rows like this:" before a fence is
  prose.
- SQL is correct if the first statement of the answer, run read-only on a fresh in-memory copy of the item's database,
  returns the reference's rows: the same multiset, or the same sequence when the reference orders its result.
- API is correct if the answer's calls equal the reference's as a multiset of names and arguments. Values are compared
  as literals; 2 and 2.0 are equal, "2" and 2 are not.
- Greedy decoding in batches of 128, at most 320 new tokens. A row stops once its scored answer cannot change.
- The base is scored in two prompt forms: the raw prompt the specialists train on, and the same text in the model's chat
  template with thinking off. Its better form on each task is the one a specialist has to beat.

Limits: tables have few rows, so a wrong query of a kind the edits do not cover (an outer join for an inner one, say) can still match by luck. An API answer
that fills an optional argument differently is wrong. Both apply equally to every arm. A gain may be learned format as
well as skill, so the result reports the share of base answers that did not parse or run.

## Runs

Three processes, in order, seed 3.

1. **sql.** The untrained model answers both tests in both forms. The first 64 items of each test are answered again
   (raw form, batches of 32) to measure how often the batch size alone changes a score. If the base is above 85% on either
   task in either form, or the scores are unsteady, the run ends here and nothing is trained. Otherwise the SQL specialist is trained and answers both tests.
2. **api.** The API specialist is trained and answers both tests.
3. **stack.** A rank-4 model holds both rank-2 adapters side by side on the rank axis, at the same scale of 2. On eight
   validation prompts, the last position's logits are compared: each half alone against that adapter by itself, and both
   halves on the fused path against the reference path. Dropping a half is the control.

Each specialist: rank 2, alpha 4, experts and attention, LR 2e-4, STEPS 200 with 20 warmup, SEQ 1024, TOKEN_BUDGET 2048,
GRAD_ACCUM 4, bf16 adapters, the package's default (normal) A draw. The checkpoint is the one with the lowest validation loss at steps 50, 100, 150
and 200, reloaded from its file before it is scored.

## Verdict

`sapi_reduce.py` decides, in the order of the table. Every pass must hold exactly the frozen item ids in order. Any missing, malformed or mismatched evidence, an out-of-memory back-off, a
non-finite loss or a path other than the fused one is **VOID**.

| verdict | when | what follows |
|---|---|---|
| STOP_NO_HEADROOM | the base is above 85% on a task in either form | no pilot on these tasks |
| UNSTEADY | more than 5% of the 128 repeated items change score with the batch size | fix scoring first |
| REPRICE | the run stopped itself because the rest did not fit the time left | propose a new budget |
| STOP_NO_GAIN | a specialist does not gain at least 5 points on its own task over the base's better form | no pilot with this recipe |
| STACK_FAIL | a logit comparison in the stack check differs by more than 0.05 (relative L2) | fix the path first |
| STACK_UNTESTED | dropping a half moves the logits less than three times the largest of those differences, or not at all | a stronger check first |
| STACK_UNRUN | the stack check has no result | run it before the pilot |
| REPRICE | a specialist needs more than 640 s for both tests (1,600 answers) | propose a new budget |
| PROCEED | none of the above | the pilot may be proposed |

**The stop for time.** Decoding speed on this path has not been measured. Before each base pass after the first, before the
first specialist trains and before the second process starts, the runner takes the slowest seconds per decode step so far
and prices what is left: 950 s of training and 2,400 decode steps per specialist (at least 1.25 times the steps of
reference-length answers), or what the first specialist took where that is more; 150 s for a model load; 300 s for the
stack check; and every remaining base batch at the most steps per batch seen so far. If that does not fit before the reserve, it stops and records the price. The reducer recomputes the price from
the evidence and accepts a stop only beside what ran before it. A stop before all four base passes are in is a REPRICE without a headroom reading.

One seed and 800 items give a paired standard error near 1.5 to 2 points, so 5 points is an engineering bar, not a claim
about these datasets. The other task's score of each specialist is reported and decides nothing. PROCEED starts nothing:
the rest of the pilot needs its own registration and its own approval. No default, claim or release depends on SAPI.

## Limits, ids and outcomes

- Launch commit and stack: above. Reading id `sapi-h100-1`, one started box at most. Retry ids `sapi-h100-1-r1` to
  `-r8` are only for a box that was created and did not start. An id is never reused and carries no meaning to code.
- Everything together costs at most $9. A box runs at most 9,600 s from its creation, and a launch whose rate and
  transfer could exceed what is left of the $9 is refused. A refusal at creation costs nothing and uses no id. A box that
  does not start still uses up its share of the $9.
- Guard: 540 s boot, 3,000 s setup, 2,700 s for the largest process gate and 600 s reserve, times 1.25, is 8,550 s. The
  box checks (3,000 + 2,700 + 600) x 1.25 = 7,875 s left before it installs anything. The processes need 2,700, 1,400 and
  300 s left beyond the reserve to start, and each is stopped at the reserve. Set-up and run write their start and end
  times to `phases.jsonl`.
- A box that began its install and gave no verdict other than VOID, or was not read at all, is one strike, and one strike
  ends the lane. Two refusals in a row by the guard would also be one strike. No automatic retry.
- Every gate fails closed. The tests remove each file and replace it with junk, and break the fields the verdict reads. The
  scripts that rent, guard, install and fetch are not in this repository; the guard check, the pins above and the refusal
  of links are theirs, and the result will carry their receipt. Once the lane is closed, its pins are asserted against the
  frozen commit.
- The full text of every answer is kept, so scores can be recomputed. Results ship in one pull request after the run.
