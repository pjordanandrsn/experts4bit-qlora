# KBS: does the release's code meet the requirement on two other machines?

- Issue: [#2391](https://github.com/pjordanandrsn/experts4bit-qlora/issues/2391). A run needs the maintainer's authorization on it. Two boxes: `kbs-5090-1` and `kbs-5090-2`.
- A change after registration is a dated amendment in its own file, written before the run it affects.

## The question

Lane KBR asked whether a step of the field recipe takes less than 1,925 ms, with every allocated peak under 24 GB, the same gradients and the same held-out loss, with
`keep_layers_under_gb=24.0` and nothing else set ([its plan](../kbr/KBR-PREREG.md)). It asked that of two pinned commits on one machine. What is about to be released has more in it. **Does
the release's code meet the same requirement, on two other machines of the same class?**

First machine's verdict: **the registered requirement is met on that configuration** (`kbr-5090-1-r2`, 2026-12-25). Its numbers stand on that lane's page and are not repeated here:
they are cited only once the code that it measured is on `main` in both repositories.

## What runs: lane KBR's kit, with three lines of its scorer changed

The four draws D F F D, the three gradient checks, the counts, the bars and the host's limits are lane KBR's. These are its files:

| file of `bench/kbr/` | SHA-256 |
|---|---|
| `KBR-PREREG.md` | `9bb472015ce36207956901edf27311f4c51f09e0980fd7382b073f4537b96c68` |
| `kbr_run.sh` | `68929bbc12f398d3960bb339403e7f984393a0d359c0677bd893fd4b17a61ece` |
| `kbr_box.py` | `460b7be1f61ce5c2f6e9e75e400d063a72f2d49e73a6a6cca548209193f84e18` |
| `kbr_hook.py` | `3b920a253feb0afb48e7100ad41230adb8880be28cad996458e1713ae7119420` |
| `kbr_reduce.py` | `9c3fd3afdf2563ec76aed43613d02b2959e6fd24bcb3c40f4d8c7486539a3590` |
| `kbr_pair.py` | `454b5fb4df7bb5a36720d08259a25a4cbd7ab1adf57a69f96a9f0792166aca6e` |

[`kbs_kit.py`](kbs_kit.py) holds them to these digests and puts two files in the place of lane KBR's on the box. Nothing else differs:

| in the kit | lane KBR | here |
|---|---|---|
| experts4bit-qlora | `3ba15753aa3de66d4c125ade9af604bd2593d1ec` | `1d54d01557ac6562855a9404d1152dd0af84a9d8` |
| its package tree | `0e144a4b27ff756bf0eb25a846b0b65d61fa904d` | `f8a9fcd0f66ab70a258c80d10e21085309e627da` |
| grouped-nf4-gemm | `7615b745a61ef9e61d4bf51911838fb9a124ae7b` | `00b10cb020adf9c0d37888bf418616b7cbe6063e` |
| its tree `kernel/` | `913c382e002d574d4b3c03cf8178d47bcdd1fe69` | `dce80a7982d713898258b3e02dd5120749bff026` |
| the plan that the box holds | `KBR-PREREG.md` | this file |

- The commits and the plan's name are the three lines of [`kbr_reduce.py`](kbr_reduce.py). The trees and the plan's own digest follow from them.
- On a box this plan lies in the kit's own folder, so each draw's record names it as `bench/kbr/KBS-PREREG.md`.
- Both packages still carry their last release's version number at these commits. The commit and the tree are what is checked.
- **torch 2.14.1+cu130 and Triton 3.7.1 stay**, the latter installed in a second step as before.
- What the new commits add: errors where a second gradient would be wrong, prebound launches under Triton 3.8 and 3.9, and the compact adapter form in recomputed layers only with bf16 expert
  adapters, which this recipe has.

## What differs: the machines too

- **Two boxes with the release's code, on two other physical machines and two other cards.** Read afterwards from the ids: all three machines and all three cards are compared pairwise. With
  the same card or the same host twice nothing is said.
- The same class: one core at 15.0 to 19.0 Mops. A box reads that twice, when it comes up and about a minute later at the door. **The door's reading decides who may start**, as registered.
- **The start reading decides whether it is another machine of the class.** It has to be 15.0 to 19.0 as well, read under Python 3.11. `kbs_beside.py host` writes it down for each box before
  any two boxes are compared. One reading at the door can come out low: in earlier receipts a host read 23.03 at its start and 18.37 at the door. Both readings are given for all three
  machines. The first read 18.49 and 18.56.
- **Nineteen hosts are named beforehand, and the lane takes no other.** Eighteen are all the hosts with this card in earlier receipts whose start readings, 1 to 13 of them, were every time in
  the class: 23, less the first machine, two whose cards failed the clock check under load, and two read under Python 3.12 instead of 3.11. No host is left out for having been slow.
- **One was added although its start has never been read**, because only one of the eighteen was free within the lane's limits when the lists were made. It has a second-generation EPYC
  processor. In our receipts 25 hosts of that generation were read 52 times under Python 3.11: 51 readings from 17.33 to 19.00, and one of 11.3. The door and the start reading judge it like
  every other.
- **Two lists that share no host**, one for each box. The two hosts that were free head one list each, the added one the second. The other seventeen go to the lists in turn, in the order of
  their ids. No reading and no step time enters. Fixed by their SHA-256:

| list | hosts | SHA-256 |
|---|---|---|
| of `kbs-5090-1` | 10 | `935d4131436f62573e8d4fc6cf019812c27c0e0ab6cf862d3bed95467058382f` |
| of `kbs-5090-2` | 9 | `f3786ee9fe01d3929cc096b954d3ce636d12debf52cf286a32a554cbf8c74efd` |

- **Nobody chooses among them:** an attempt takes the host of its list that the queue ranks first among those free within the limits. It ranks by cost, never by a reading. Where the launch
  has to name one host itself, that is the first free one in the list's order.

## Which box counts

- **Both boxes count, each on its side.** They are filed together. Neither waits for the other, and neither is stopped, repeated or left out because of what the other reads. If no host of one
  list is free, that box waits and the other starts.
- A box counts **from the start of the kernels' card tests**, the first test of this code on its card. From then on its result is its side's answer, a failure or a void included, and no other
  box follows it on that side under this plan.
- Before that point nothing was learned about the code: a refusal at the door or at the clock check, a failed install, a machine that never came up or was lost. That is **not a start**. The
  next host of the same list may be taken, as `-r1`, `-r2` and so on, and the attempt is listed with its reason. The step log decides, not the exit code: a failed install and failed card tests
  end with the same one.
- One later fault allows another box too, because it says nothing about the code: the model could not be fetched. It is listed as well.
- Attempts are bounded by the budget on the issue, not by their number, and each needs the full cost of a box still unspent, beside that of the other box while it runs. If the budget ends
  without an answer on a side, that is what is published.
- **The times are judged once both sides have ended.** The kit prints each draw's median in its own log. Nothing is decided from it.
- A box that a later amendment allows is published next to its side's first answer, never in its place.

## What is said

[`kbs_beside.py`](kbs_beside.py) scores each box again with the scorer and the plan that it held, refuses a verdict that the receipts do not give, swapped folders, and a host that was not
judged first. The results are published next to lane KBR's either way.

| a box | what is said of it |
|---|---|
| **meets it** | met by the tested commits on the first machine, and by the release's code on this one |
| **meets it outside the class**: its core read outside 15.0 to 19.0 at the start | the same, and this machine is not of the class |
| **misses** any part of it, whatever else it did not get to read | the release's code missed it on this machine. A host outside the class is named as such |
| **says nothing**: void, or incomplete with nothing missed | nothing of the release's code. If it left no draw, another card was not shown |
| **fails the card tests** | the kernels' tests failed on this machine. Written by hand, since there is nothing to score. It counts as a miss |

| the two boxes | the release |
|---|---|
| both meet it, both of the class | **the release's code meets the requirement, on two machines** |
| one misses it, whatever the other says | **held, and the miss is published.** The other box's result stands beside it and takes nothing away |
| both miss it | held, and published |
| one meets it, the other meets it outside the class | not cleared. Another box for that side needs an amendment |
| one meets it, the other says nothing or never counted | not cleared: one machine, and no more is said. Another box for that side needs an amendment |
| neither misses it, and neither meets it within the class | not cleared, and nothing is said of the class |

**The release's code is read on two machines, lane KBR's on one.** So this can show a repeat of the release's code, none of lane KBR's result, no size of a gain across machines, no effect of a
single change, and not that the release is as fast as the tested commits.

Printed for each box beside the first machine, and judged by nobody: the draws of F, their lowest and highest, the distance between the two draws on each machine, the distance between the two
boxes' means, and F over D on each. **No mean over boxes is held against a bar, and none rescues a draw.** Two machines give no error bar for a third.

## Prediction, written before the runs

On both boxes: both draws of F between 1,700 and 1,880 ms; F over D between 0.77 and 0.83 in both pairs; every peak within 1 MB of the first machine's; the gradients one digest with the first
machine's, `1e09edbe985b7e1f883adbe843b778dca422c8ffbbb16a1b9843df98cadc42ec`. **The range rests on 16 of the 18 known hosts, which read 17.8 to 18.8.** The other two read 16.1 and 16.8, and
both came into the first list. If a step follows the core's speed, F would take about 1,920 to 2,060 ms there, and at least one draw would miss the bar.

A peak or a digest that differs is no miss of the requirement, but it is written down as a prediction that failed.

## If it fails: the smallest next change

**After any miss, code and machine cannot be told apart.** The next box is then a paired comparison of the two codes on **one** host, since only that begins to separate them. It is its own lane,
and no later test takes the miss away. The table says what that comparison reads beside the draws.

| what is seen | what is done next, and nothing more |
|---|---|
| **Refused at the door**, or anything else before the card tests | the next host of the same list, same kit |
| **Model not fetched** | the next host of the same list, same kit |
| **Card tests** fail | the failing test is read against the first machine's log. No other box on that side before its cause is known, and then only by an amendment |
| **Void**: the clock failed twice, or draws that cannot be compared | published as void. Another box needs an amendment that names what was wrong with this one |
| **Void**: a count, a default or a pin is not the plan's | the first machine's receipts are read for the same count. The cause is found without a card before any box |
| **Gradients** of F are not D's | the paired comparison, untimed: the gradient checks of both codes |
| **Memory**: a peak of 24 GB or more | the paired comparison, with the peaks read by length |
| **Speed**: a draw at 1,925 ms or more | the paired comparison, with the profiler's last three steps of both codes side by side. No further edit before that is read |
| **Incomplete**: the deadline, or a box lost after its card tests began | what was read stays. Another box needs an amendment with more time |
| **Quality**: held-out losses more than 0.005 apart | the same two arms on more held-out rows, untimed. Until then no claim on quality for the release's code |

## Limits

Lane KBR's, all of them: 24 GB is what PyTorch allocated and no claim about a 24 GB card; one recipe, model and text; nothing about another trainer or a fast host. **Triton 3.8 and 3.9, for
which the release adds its shorter launches, are not measured here.**
