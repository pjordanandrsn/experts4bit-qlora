# MCR: does the 128-expert cut of Qwen3.6-35B-A3B lose on math and code?

Work item and authorization line: issue #2404. This document is a draft until it is pushed on `registration/mcr`, before any
measurement. The harness is on the same
branch, and the box runs that branch's head. The items are frozen in `mcr_ids.json`.

NMOE read RAZOR's frozen 128-expert cut within 4 points of the original on SQL and on API calls, untrained
([result](../nmoe/RESULTS-nmoe.md)), and HSR trained it on SQL to within its margin
([result](../hsr/RESULTS-hsr.md)). Neither read math or code. Two published methods now offer to repair such a cut
or to replace it: distilling the whole model into the cut (arXiv 2612.47585), and narrowing every expert instead of
dropping half of them (arXiv 2612.46404). Both report their largest effects on math and code. Whether this cut has
anything to repair there is the prior question, and MCR asks only that, on four public tests, before any training. It
trains nothing and times nothing.

## Model, stack and path

| arm | weights | experts per layer |
|---|---|---|
| `orig256` | `Qwen/Qwen3.6-35B-A3B` at `995ad96eacd98c81ed38be0c5b274b04031597b0` | 256 |
| `razor128` | the original weights cut to the 128 experts RAZOR's authors published | 128 |

- Both arms are NMOE's, made the same way: the kept list is `kept_expert_indices.json` of
  `Nickyang/Qwen3.6-35B-A3B-RAZOR-19B-A3B-E128of256` at `d897617a6431c5c8fca70fd646cb14f7632162e8`, SHA-256
  `a692647ffa92c3944a60f332ccebfeb6a74403fd5e74727f8dfbe5911f37e306`, and `bench/nmoe/nmoe_cut.py` makes the cut on
  the box and compares every written tensor with its source.
- Stack, kernel and original model: SAPI's pins (`bench/sapi/sapi_reduce.py`, `PINS`). The package is `main`'s at the
  registration: tree `db3860b0c5d404ecda7f9b20fc0c14c654a408c6`, which is not the tree NMOE ran. If the package or
  the stack has moved by the launch, an amendment comes first.
- Loading, the fused path, generation and the two earlier tests' scoring are SAPI's code, called unchanged. The package
  trainer runs up to its first evaluation, where every adapter is zero, and is stopped there. Experts are resident in
  NF4 with compressed absmax. Chat prompt, thinking off, greedy.
- One 32 GB card for both arms.
- A launch check in its own process records the commit, the stack, the card, the checkpoint, the kept list, the items
  and the digest of every prompt's token ids before any arm is paid for. Any difference from the pins is VOID.

## Items and scoring

| test | source, at a pinned revision | items | limit, new tokens | right when |
|---|---|---|---|---|
| `gsm8k` | `openai/gsm8k`, `main` test split | 800 of 1,319, one fixed draw | 512 | the number on the last `Answer:` line equals the reference |
| `math500` | `HuggingFaceH4/MATH-500`, test | 500 | 1,024 | the last `Answer:` line, or failing that the last boxed expression, is the reference in one spelling |
| `humaneval` | `openai/openai_humaneval`, test | 164 | 768 | the first code block passes the task's own `check` |
| `mbpp` | `google-research-datasets/mbpp`, `full` test split | 498 of 500 | 512 | the first code block passes the task's own asserts |
| `sql`, `api` | SAPI's frozen test items (`bench/sapi/sapi_ids.json`) | the first 400 of each | 320 | as in SAPI |

- **Frozen by id.** `mcr_items.py --freeze` writes the ids, the digests of the four files and of the items. The box
  rebuilds the items from the pinned files and refuses a difference. An item whose own reference answer its scorer does
  not accept is left out at the freeze and named in the ids file. Two are: `mbpp-180` and `mbpp-493`, whose reference
  code does not pass its own asserts, which compare floating-point results for equality.
- **The prompts** are in `mcr_data.py`. They ask for a few short steps and a last line `Answer: ...`, or for one code
  block and nothing else. An answer stops early once that line or that block is complete, so the limits are set
  generously: they cost time only where a model does not come to an end. In the model's own tokens, the data sets'
  reference answers written in the asked form are longer than the limit in 1 of the 1,962 items (one MATH-500 solution),
  and longer than half of it in 76. The longest prompt is 895 tokens.
- **Math is compared by spelling, not by algebra.** Boxes, `\left`, degree signs, units, `\dfrac` and `a/b`, a leading
  `x =` and thousands separators are written one way, and numbers and simple fractions are compared by value. Two
  answers that are equal but written differently beyond that count as different. That lowers both arms alike.
- **Code is run.** Each program runs in a process of its own for at most 10 s, with limits on CPU time, memory and
  file size, in an empty directory and with an empty environment; whatever it starts is killed with it. It is not cut
  off from the network or from the file system. The launch check therefore lists every key-like environment variable
  and key file a program could read, the scorer refuses to run while that list is not empty, and the verdict is VOID
  unless the launch recorded it empty. The run is started with an emptied environment, after the token that fetched
  the weights has been removed from the host.
- **The two earlier tests are a check of the harness**, not a finding. NMOE's answers to the same items by the same
  two arms are in this repository.

## Runs

Two processes, `orig256` then `razor128`, no retries. For each test `orig256` takes the first of the batch sizes 32,
16 and 8 that fits the card, and `razor128` is given the same. `orig256` also answers the first 64 items of each new
test again in batches half as large. The cut is not run if on any new test the original

- scores below 50%, or
- has more than 10% of its answers cut off by the limit on new tokens,

or if more than 8% of the 256 repeated items change score. The first keeps 4 points to at most 8% of the original's
right answers, as in NMOE. The second says the limit was set too low for a model that answers well, and a cut that
merely writes longer would then be marked down for it.

**The stop for time.** 300 s before the deadline are kept in reserve. The first arm needs 9,000 s before that; the cut
needs 400 s for the cutting and the first arm's time and a quarter again. Otherwise the run writes what it lacked and
stops.

## Verdict

`mcr_reduce.py` decides, in this order. The two families are math (`gsm8k` and `math500`, 1,300 items) and code
(`humaneval` and `mbpp`, 662). A family's loss is the share of its items the original answers correctly and the
cut does not, less the reverse, paired item by item, with one-sided 95% bounds from its paired standard error.

| verdict | when | what it licenses |
|---|---|---|
| VOID | the evidence is missing or contradicts itself, a pin differs, or a secret was within reach of the programs | nothing |
| UNTESTED | the original fails one of the three conditions above | nothing about the cut. The prompts or the limits need an amendment |
| REPRICE | the time did not allow the cut | nothing |
| UNMATCHED | on SAPI's 400 and 400 items, an arm's count of right answers is more than 12 (3 points) from NMOE's, in any of the four cells | this harness on this package does not read as NMOE did. The families are published and decide nothing |
| RECOVER | in either family the cut loses at least 4 points, and the lower bound of the loss is above 2 points | untrained and in NF4 the cut loses on that family. A test of a repair may be proposed and priced. Nothing about any repair |
| NOTHING_TO_RECOVER | in both families the upper bound of the loss is at most 4 points | untrained and in NF4 the cut stays within 4 points on both. No repair test is proposed on these grounds |
| UNCLEAR | none of the above | published. Decides nothing |

Each test's own loss, the items won and lost, the share of answers that could not be scored and the share cut off by
the limit are published for both arms beside the families, without a vote.

**What these item counts can show.** Only items that one arm gets right and the other wrong move a loss. If they are
15 to 20% of the code items, the paired standard error there is 1.5 to 1.7 points, and a bound lies 2.5 to 2.9 points
from the loss that was read. So on code a cut that truly loses nothing reads NOTHING_TO_RECOVER about four times in
five, one that truly loses 1 point only about three times in five, and a true loss of 6 points or more reads RECOVER.
Between those the likely reading is UNCLEAR, and it is reported as that. On math, with twice the items, the standard
error is about 1 point.

## What MCR cannot say

- Anything about training. HSR's result on SQL stands whatever this reads.
- Anything about another cut, another size, or a model that narrows experts. Only this kept list is read.
- Why the cut loses, if it does.
- How either arm does in full precision. Both are NF4, so a loss is the cut's in NF4 against the whole model's in NF4.
- How either arm does with thinking on, with sampling, or under another prompt. One order of items, one decoding
  setting, no seeds.
- The scores other work reports on these tests. The prompts, the limits and the scoring are this plan's.

## Limits and ids

- Reading id `mcr-5090-1`, one started box at most. Retry ids `mcr-5090-1-r1` to `-r8` are only for a box that was
  created and did not start. An id is never reused.
- The ceiling is the one on the work item. A launch that could exceed what is left of it is refused.
- Downloads are the original (71.9 GB), the kept list, SAPI's three files and the four test files (1.1 MB together).
  One cut is on disk beside the original: at least 150 GB of disk.
- From NMOE's decode rate, about six decode steps a second in batches of 32, an arm is estimated at an hour and a
  half, at a little over two hours if every batch runs to its limit, and at twice either in batches of 16. The deadline
  has to leave that for each arm, or the run ends in a stop.
- A VOID, or a box that began its install and was not read, ends the lane. No automatic retry.
- Every answer is scored a second time on another machine, the programs in the same kind of sandbox with nothing
  secret within reach.
- The scripts that rent, guard, download and install are not in this repository.

## After it, not built

RECOVER licenses only the proposal of a repair test, which needs its own registration: the arms at matched steps and
tokens, a control that separates soft targets from more training, recovery on these four tests, and SQL and API calls
read again so that a repair which costs there is seen. NOTHING_TO_RECOVER adds the four tests to what
[`docs/HALF-SIZE-MOE.md`](../../docs/HALF-SIZE-MOE.md) reports, and no more.
