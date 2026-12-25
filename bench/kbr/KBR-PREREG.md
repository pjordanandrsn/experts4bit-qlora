# KBR: is a step under 1,925 ms, with every peak under 24 GB allocated, on what a user gets?

- Pins: experts4bit-qlora `3ba15753aa3de66d4c125ade9af604bd2593d1ec`, package tree `experts4bit_qlora/` `0e144a4b27ff756bf0eb25a846b0b65d61fa904d`, grouped-nf4-gemm
  `7615b745a61ef9e61d4bf51911838fb9a124ae7b`, torch 2.14.1+cu130, Triton 3.7.1, Python 3.11, and the training arm's file `bench/tc1/tc1_trainer_arm.py` by its SHA-256,
  `cdaf26d92c2d46579a15bc7f27aa85ae4a09e300b1794819cbf4a74bfd191889`. Neither commit is on its `main` yet; no result is cited before these same trees are.
- Issue: [#2391](https://github.com/pjordanandrsn/experts4bit-qlora/issues/2391). A run needs the maintainer's authorization on it. Run ids start with `kbr-5090-`.
- A change after registration is a dated amendment in its own file, written before the run it affects.

## The question

Lane KBL's second box read 1.9765 and 1.9975 s a step with layers kept by length, at 23.79 GB allocated ([its results](../kbl/RESULTS-kbl.md)). Since then four things changed in
the two packages, all of them on by default. **Is a step of the field recipe now under 1,925 ms in both draws, with every allocated peak under 24 GB, the same gradients and the
same held-out loss?**

**Setting:** as in lanes KML and KBL ([plan](../kbl/KBL-PREREG.md)): Qwen3-30B-A3B at `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`, NF4 experts and attention, r 16, bf16 expert
adapters, four micro-batches of two rows a step, 60 steps, the pinned Alpaca text, seed 3407, `adamw_8bit`, gradient clipping, one RTX 5090.

## Which recipe is measured

| arm | what it is |
|---|---|
| D | both packages as they are installed, and nothing said |
| F | the same with `keep_layers_under_gb=24.0`, the one setting that this test asks for |

**No variable is set**, in either arm: neither `NF4_QLORA_COMPACT_DELTA` nor `NF4_QLORA_ONE_WRITE` nor `GNF4_ONE_UPLOAD`, not even to its default. What F gets, it gets from the setting
and from the defaults on this card:

| part | arms | from |
|---|---|---|
| layers kept by length, by the price of lane KBL's table | F | [#2386](https://github.com/pjordanandrsn/experts4bit-qlora/pull/2386) |
| the kernels' compact adapter form, for the whole run, recomputed layers included | F, switched on by the setting | [#2394](https://github.com/pjordanandrsn/experts4bit-qlora/pull/2394) |
| a kept layer's tensors that are made again are hooked one by one | F | #2394 |
| the padded blocks of the adapters are written once | F, since only the compact form pads so | [grouped-nf4-gemm#639](https://github.com/pjordanandrsn/grouped-nf4-gemm/pull/639) |
| the grouping's tables go to the card once | D and F | grouped-nf4-gemm#639 |
| the 8-bit optimizer waits for the card once a step | D and F, both built with `build_optimizer(params, "adamw_8bit", ...)` | #2394 |

Lane KBL's F had the compact form from a variable that its page did not name at first. Here the setting itself switches it on. (A user who sets the variable to `0` turns it off in the
recomputed layers; a kept layer always uses it.)

**Triton 3.7.1 is part of the recipe.** torch 2.14.1 asks for 3.8 and pip refuses the pair in one line, so the box installs 3.7.1 in a second step, outside torch's declared range, as
lanes KML and KBL did. Both packages launch their kernels in a shorter way that they know for this version. What a step takes without that way has not been measured.

One process a draw, one host, in this order: **D F F D**. It balances an even drift between the arms, and it corrects neither draw of F against its bar.

## The host

**A slow one, on purpose:** one core at 15.0 to 19.0 Mops, by `cpu_loop_mops()` of [`host_facts.py`](../common/host_facts.py) under Python 3.11, read once at the door before anything is
installed, and used as it is written down. A faster host is refused, since the card waits less for Python there. Further: one RTX 5090 with a power limit of at least 520 W, driver 580 to
614, 64 GiB of memory, 100 GB of free disk, and lane KML's clock check: 2,700 MHz under load at the door and in the timed steps of every draw.

**One box answers.** Another one, `kbr-5090-1-r1` or `-r2`, is started only if the one before was refused before its first draw, never came up, or was lost before its first draw started. Once a draw has
started, that box's verdict is the answer.

## What shows that the defaults took

**Before the model is fetched**, the kernels' own tests of both defaults run on the card from their repository at the pinned commit, and beside them [`kbr_pair.py`](kbr_pair.py): with no
switch set, outputs and gradients have the bytes of both switches off, on small groupings and on some of a micro-batch's size. All ten that are named for a card must pass, or the box ends.

**In every draw:**

Each step's counts come from the packages themselves, read at the step's edge, outside its clock. A step of N frozen products (two a layer pass, so F's N follows from the layers it
kept) must count exactly:

| counter | D | F |
|---|---|---|
| `ONE_WRITE_STATS`: `auto` and `2` | 0 | N each. The kept layers alone cannot reach it |
| `ONE_WRITE_STATS`: `1` | 0 | 0 |
| `ONE_UPLOAD_STATS`: `auto`, and `built` + `found` | N | N |
| `ONE_UPLOAD_STATS`: `not_served` | 0 | 0 |
| `ONE_UPLOAD_STATS`: `backward` | 384 | 384 |
| `kept_tensors.CALLS`: `direct` | 0 | 6 for each kept pass, 5 where both rows have one length |
| `kept_tensors.CALLS`: `again` and `whole`, and `FELL_BACK` | 0, empty | 0, empty |
| the optimizer's `updates`: `direct`, `bitsandbytes` | 576, 0 | 576, 0 |
| each package's own launches, from step 11 on | above 0 | above 0 |

- A kept pass makes seven tensors again, at the places `gate_up input`, `activation`, `down input`, `cast_linear` (twice) and `keys and values` (two tensors). **Two rows of one length
  need no padding, so there is no mask, and torch then copies the keys and values by itself: five tensors.** The pinned rows have one such micro-batch in the 240: step 58, the fourth, 91
  tokens in each row, all 48 layers kept. The hook writes down every row's length, untimed, and the counts are held to those.
- The same counts are held in the two untimed lengths, whose peaks count.
- **Not eligible, by design:** in D nothing is written once and nothing is made again, since D has neither the compact form nor kept layers.
- The environment is written down before the training process exists, and the three variables are read again when the hook is loaded, before the package is asked for anything.

## Before any time: the gradients

D, D again, and F each run the four micro-batches of step number 43 (930, 828, 498 and 322 positions), forward and backward, untimed and in e4b's deterministic mode, from the same
weights and small adapter values that are not zero, read by the gate of lanes KML and KBL.

- D's second reading must be its first. If not, nothing can be held against it and the run ends.
- **All 576 gradients of F must equal D's**, without a tolerance: the same bytes, but for the sign of a zero, which does not count. How many tensors differ in such a sign is reported beside
  the digests over all bytes of the three readings. "Byte for byte" is said only if there is none and the digests are one. Expert slices that are zero in both are reported too.
- Each layer pass is looked at by itself: in F the compact form must be on in the kept **and** in the recomputed ones, in D in none. Each place above must have made its tensors again
  once for each kept pass, and the backward must have made **each** of them, followed one by one. One that is read twice is made twice: that is written down and refuses nothing. In D the
  backward must have made none.
- If F's gradients differ, F is not timed.

## What is read

- **Time:** the median of steps 11 to 60, of a clock that is not rounded, in the hook. It starts right after the arm's own clock and ends right after its wait for the card. Clipping,
  the optimizer and that wait are inside. It must agree with the arm's own times, which are written to 0.1 ms, within 0.1 ms.
- **Memory:** PyTorch's allocated peak in bytes: of the 60 steps, and of forward and backward of the longest micro-batch that the text can form (1,510 positions), once as the first of a
  step and once as a later one, with gradients held.
- Printed beside them: reserved memory and an estimate of the whole card's, both draws' distance from each other, steps over 1.1 medians, the median of each half, the host's load, and
  F over D in all four pairs.

## A draw counts only if

its arm passed the check and its rows form the step that was checked; it finished, on the pinned commits, torch, Triton, arm file, rows and Python; it kept the table's layers and ran
the products that follow, in every step; every count above holds in every step; its start was written down and nothing was in its environment that the plan does not name; and the card held its clock. All draws must
share the host, the card, the initial state, the first held-out loss, the checked step and the order of micro-batches.

**A repeat:** only a draw whose clock failed and that was sound in all else, with room at every length, at once, and one in the whole run. Its first try is kept. A slow draw is not repeated, nor one that died.

## The verdict

In this order. The first line that holds is the verdict, and every other miss is printed after it.

| what the box shows | what is said |
|---|---|
| another host, plan or order, a receipt whose start nobody wrote down, draws that cannot be compared, a D that does not repeat its gradients, or no valid draw of F | **void**. A void draw says nothing, good or bad |
| F's gradients are not D's, or its check ran out of memory | **not met**, and F was not timed |
| a valid draw of F with a peak of 24,000,000,000 bytes or more, or out of memory | **memory requirement missed**. One draw is enough |
| a valid draw of F with a median of 1,925 ms or more, before any rounding | **speed requirement missed**. No mean, better draw or drift rescues it |
| a draw, a peak or the held-out comparison is missing, or a draw ran out of memory at an untimed length and nobody read what else held the card | **incomplete**. It is no pass, and a miss that was read stays |
| the means of the two held-out losses, exact on the five decimals that the arm writes, differ by more than 0.005 | **quality requirement missed** |
| none of these | **the registered requirement is met on this configuration** |

F over D is a second question: a gain only if all four pairs are below 1 and the held-out loss holds.

## Limits

- **24 GB is what PyTorch allocated. This is no claim that the recipe runs on a card with 24 GB.** Lane KBL's F reserved 25.26 GB.
- No claim about any other trainer, model, recipe, card or text. One host of a named class; two draws an arm.
- The gradient check covers one step's micro-batches and the experts that they reach.
- What each part brings by itself is not read here, the kernels' two defaults included.
- **On a fast processor F may gain less.** The compact form saves work on the processor and adds some on the card: with older kernels and no kept layers it took 0.95 to 0.97 of a step's
  time on two slow hosts and 1.013 to 1.016 on a fast one ([lane TC1, amendments 36 to 38](../h2h-2026-10-02/tc1/README.md)). This box says nothing about a fast host.

## Files

[`kbr_run.sh`](kbr_run.sh), [`kbr_box.py`](kbr_box.py), [`kbr_hook.py`](kbr_hook.py), [`kbr_reduce.py`](kbr_reduce.py) and [`kbr_pair.py`](kbr_pair.py) are thin layers over lanes KBL's and KML's files, which the box holds
to their registered bytes. [`tests/test_kbr.py`](../../tests/test_kbr.py) covers the scoring, and [`tests/test_kbr_box.py`](../../tests/test_kbr_box.py) runs the whole box in miniature.
