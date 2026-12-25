# KBH: where does the host's share of the step go, and which edits take it away?

**An unregistered look on one box.** None of its numbers is a result, and none may be quoted. It chooses what goes into a registered test of the bar
**under 1.925 s a step in both draws, under 24.0 GB allocated in the same run**, on the same class of host.

- Pins: `E4B_SHA` and `GNF4_SHA` in [`kbh_reduce.py`](kbh_reduce.py), torch 2.14.1+cu130, Triton 3.7.1. The kit refuses to be staged while a switch of the table below, or
  the commit that holds it, is missing.
- Setting: arm F of lane KBL ([its plan](../kbl/KBL-PREREG.md)), whose files are used at the bytes of its second box: same model, rows, recipe, four micro-batches a step, 60 steps,
  and layers kept by length under 24.0 GB.
- Host: a slow one, on purpose. One core reads 15 to 19 Mops at the door (EPYC 7702P class); a faster host is refused, since the card waits for Python there less.

## Arms

One process a draw, in this order. **F runs first and last**; the profile comes after it.

| draw | what it is | what a user gets of it |
|---|---|---|
| F-1 | arm F with every switch off | all |
| B-1 | bound, before Python starts, to one group of cores that share an L3 cache on the card's NUMA node, memory from that node | nothing: a user can start training so |
| G-1 | one full `gc.collect()` and `gc.freeze()` after the model is built. Automatic collection stays on | nothing: two lines that a user can write |
| X-1 | the edits below, on and off in turn between steps. It has a difference and **never a step time** | the edits, once they are in the packages |
| A-1 | every edit on, with G's part and B's, each only if it showed no harm | the edits alone |
| F-2 | arm F again | all |
| P-1 | arm F under a sampling profile of the main thread and the backward's. Its times are not read | |

The edits, in two factors. Off, each runs the code of today:

| factor | switch | what it changes |
|---|---|---|
| kernel | `NF4_QLORA_ONE_WRITE` 0, 2 | the padded blocks of the adapters are written once |
| kernel | `GNF4_ONE_UPLOAD` 0, 1 | the tables of one grouping go to the card in one upload |
| package | the optimizer's `one_wait` | one wait for the card a step in place of one a tensor, and less Python a tensor |
| package | `kept_tensors.DIRECT` | in a kept layer, Python hooks on the 7 saved tensors that are made again, not on all 24 |

**The base arm trains with the package's optimizer class too**, with `one_wait` off, where it runs bitsandbytes' own step. Both package edits are in one commit. If the second one
is found wrong before the run, the look runs without its row in `kbh_reduce.py`, on the commit that holds the first one alone.

`E4B_DOWN_SKIP` and `E4B_BACKWARD_INDEX_CACHE` are off, as in the recipe: the box refuses to start with any `E4B_` variable set.

**When the time is short** the first of these that does not fit is dropped: P-1, B-1, G-1, X-1. Without a group of four cores B-1 is not run.

## Before any time counts

1. Before a model is fetched: both kernel switches together against neither, the same bytes for every output and gradient, with groupings that name an expert twice
   ([`kbh_pair.py`](kbh_pair.py)); then the kernel edits' own test files at the pinned commit. The seven tests that are called `on_a_card` have to pass on this card and none may be
   skipped. If this fails, no kernel edit is timed.
2. Gradients, in e4b's deterministic mode, on one step's four micro-batches: arm F twice, then the kernel edits on, the package edits on, all on. **The same bytes for every
   adapter, the sign of a zero included**, and the digest that each process wrote over all of its gradients has to agree, or neither X nor A runs. If arm F's second reading fails
   that, the run ends. The peak of the allocated memory is kept for each.
3. A gradient check takes no optimizer step, so the optimizer has its own proof: copies of every adapter take three steps each way from the same bytes. Parameters and state have
   to stay the same bytes after each of them, every tensor of 4,096 elements or more has to go to the kernel directly, and there is one wait a step against one a tensor.
4. The edit on the saved tensors can miss one without a word: its gradient stays right and the tensor is held whole. So the checks with that edit count, at every place, the tensors
   named and those that got their hook, 7 for each kept pass, and how often the backward made one again. If none was made again, neither X nor A runs. If a place falls short, the look
   says so and goes on; it never says then that the edit took everywhere.

A draw is void if its card's clock fails, if its hook saw another arm, or if a switch did not do in every step what its level says, **by the package's own count**: flat
while it is off, rising while it is on. The optimizer is judged by its waits (2 a step with the arm's own, or one a tensor and one), up to the profiled steps; the saved tensors'
edit by its passes, one for each kept layer of each micro-batch, and that number is held against the table of the lengths. Both threads' CPU masks have to be the arm's.

**One repeat.** If the card's clock fails in a draw that is otherwise sound, that draw runs once more, at once; one repeat in the whole run. Its first try stays beside it and is not
scored. Nothing else earns a repeat.

## Arm X: how the difference is read

- Steps 10 to 57 in 24 blocks of two steps, three times eight. In each eight the two factors get two different ones of four patterns. In every pattern half of the blocks are on and an
  even drift cancels, and any two patterns meet in all four joint ways twice. So each joint way runs 12 steps. The order is fixed by a seed in `kbh_reduce.py`.
- Each step is compared with the same step of the base draws, part by part on the card's clock: four times the median micro-batch, and the median rest. A stall doesn't move that, so
  the mean with the stalls stands beside it.
- **By chance:** all 216 orders that a factor could have had beside the other one's own are counted. FASTER or SLOWER needs a share of 0.05 or less; else NOT TOLD APART.
- On earlier draws of equal arms this said FASTER or SLOWER in 4 to 6 % of the orders with nothing planted. A planted change of 40 ms was told apart in 83 to 97 %, one of 25 ms in 52 to 58 %.
  **An edit worth less than some 20 ms will often not be told apart.**
- Which part of a factor gave how much is not read here.

## Rules set before the run

- **No harm.** The freeze goes into arm A if the collector takes fewer ms a step than in F-1 and no more than 10 MB more is allocated at the end. The binding goes in if B-1 is not slower
  than F-1, by the middle and by the mean. Two equal processes can differ by some 40 ms, so that second rule is no proof of a gain.
- **The parts that ship, added up:** the slower F draw, plus the differences of the two factors. This sum was not run in one process.
- **Worth a registered test: YES** if that sum, before any rounding, is under 1.925 s and arm A's peaks, the longest text among them, are under 24.0 GB allocated. It takes both F draws,
  X and A; without one of them it is NOT DECIDED. Arm A's own time doesn't decide it, because the binding and the freeze are no part of the packages.
- All steps stay in every score. The step time is the registered one, the median from step 11 on. Steps 10 to 57 are for comparing only.

## What every arm writes down

- Each run of the collector: generation, start, duration, step, micro-batch, thread. A stall counts as the collector's only if a full collection ran inside the same micro-batch.
- For each step and both threads: time on a CPU, time waiting for one, migrations, switches, faults with and without a disk, the CPU and its clock, the mask. Allocated memory at
  each step's edge.
- For each step, of the whole process: CPU time, faults that read a disk, switches, bytes read; how often and how long its container was throttled; how much host memory PyTorch
  holds pinned, and the blocks it took anew.
- **What two processes of one arm do not share:** the start of the program, heap, stack and libraries in memory, the seed of Python's hashes, the pinned buffers' addresses, huge pages, and
  the CPU and NUMA node that each thread ran on first. In the box before this one the second draw of each arm was some 20 ms a step slower than the first, from its first steps on.
- These describe a draw. **None of them takes a step out of a score.**
- The number of waits for the card, their ms, and the last one's. The last one is inside the step's time.
- The uploads of each step, and the kernels that Triton compiled or bound anew in it. A compared step with one of those is named and stays in the score.
- Tracked objects at every tenth edge, outside the timed steps, with how long the count took.
- Median and mean of every ten steps, against each base draw.

## Limits

- **Both boxes of lane KBL ran on one host with one card**, not on two. What this look says about "this class of host" may be that one machine; if it is free, this look runs there too,
  so that F can be laid beside theirs. A difference between two processes holds only as far as F-1 and F-2 agree.
- B-1 has as many OpenMP threads as its group has cores; the others have the machine's number. The arm changes both.
- F-1 and F-2 balance an even drift for A's difference only as far as the draws are evenly spaced, and nothing corrects either F against the bar.
- The profile sees a thread only when another one lets go of the interpreter. It says where to look, and no share in it is a time.
- The memory limit is PyTorch's allocated peak and not a 24 GB card.

**Time:** 15 min to set up, five checks of 2 min, seven draws of 6 min: 67 min, and one repeat and the guest make 80 of 96. The rule above says what goes first.

**A guest at the end:** after the look is scored and its digest is in the log, the kernels' own untimed checks of two later changes run for at most 6 minutes
([`gnf4_card_check_two.sh`](gnf4_card_check_two.sh)). They start only if those minutes are left, and nothing of them enters the look or this run's code.
