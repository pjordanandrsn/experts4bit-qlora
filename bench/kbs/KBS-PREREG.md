# KBS: the same test on a second machine

**DRAFT. It is registered only if lane KBR's box meets its requirement; the places marked OPEN are filled in from that box before registration, and nothing after it.**

- Issue: [#2391](https://github.com/pjordanandrsn/experts4bit-qlora/issues/2391). A run needs the maintainer's authorization on it. Run ids start with `kbs-5090-`.
- A change after registration is a dated amendment in its own file, written before the run it affects.

## The question

Lane KBR asks whether a step of the field recipe takes less than 1,925 ms, with every allocated peak under 24 GB, on what a user gets ([its plan](../kbr/KBR-PREREG.md)). It asks that of one
machine. **Does the same test, with nothing changed, give the same answer on another machine of the same class?**

First machine's verdict: OPEN.

## What runs: lane KBR's kit, byte for byte

The four draws D F F D, the three gradient checks, the counts, the bars, the scorer and the plan that the box is held to are lane KBR's. No file of the kit is new or edited:

| file of `bench/kbr/` | SHA-256 |
|---|---|
| `KBR-PREREG.md` | `9bb472015ce36207956901edf27311f4c51f09e0980fd7382b073f4537b96c68` |
| `kbr_run.sh` | `68929bbc12f398d3960bb339403e7f984393a0d359c0677bd893fd4b17a61ece` |
| `kbr_box.py` | `460b7be1f61ce5c2f6e9e75e400d063a72f2d49e73a6a6cca548209193f84e18` |
| `kbr_hook.py` | `3b920a253feb0afb48e7100ad41230adb8880be28cad996458e1713ae7119420` |
| `kbr_reduce.py` | `9c3fd3afdf2563ec76aed43613d02b2959e6fd24bcb3c40f4d8c7486539a3590` |
| `kbr_pair.py` | `454b5fb4df7bb5a36720d08259a25a4cbd7ab1adf57a69f96a9f0792166aca6e` |

It installs the same pins: experts4bit-qlora `3ba15753aa3de66d4c125ade9af604bd2593d1ec`, grouped-nf4-gemm `7615b745a61ef9e61d4bf51911838fb9a124ae7b`, torch 2.14.1+cu130, Triton 3.7.1.

## What differs: the machine

- **Another card on another host.** The first machine is left out, and so are the hosts that lane KBR's door refused. That it is another card is read afterwards from the card's own id in
  every draw; with the same id nothing is said.
- The same class: one core at 15.0 to 19.0 Mops, read once at the door and used as written down. One machine's readings have differed by 2 Mops within a day, so a host near either end can be
  refused at one time and let in at another. The bound does not move for that.

## Which box counts

- A host that is refused at the door, never comes up, or is lost before its first draw starts is **not a start**. Nothing was measured, the next one may be taken, and it is listed with its reason.
- **The first box whose first draw starts is the answer**, whichever way it falls. No other box follows it under this plan.
- Attempts are bounded by the budget on the issue, not by their number.

## What is said

[`kbs_beside.py`](kbs_beside.py) scores both boxes again with lane KBR's scorer, refuses a verdict that the receipts do not give, and prints both. The result is published next to lane
KBR's either way.

| the second box | what is said |
|---|---|
| meets the requirement | met on two machines of the named class |
| misses any part of it | met on the first machine and not on the second. The claim is then about the first alone, and the miss stands beside it wherever it is made |
| void or incomplete | the second says nothing, and the claim stays one machine's |

Printed with it, and judged by nobody: all four draws of F, their lowest and highest, the distance between the two draws on each machine, the distance between the two machines' means, and
F over D on each. **No mean over both machines is held against a bar, and none rescues a draw.** Two machines give no error bar for a third.

## Prediction, written before the run

OPEN: both draws of F between ... and ... ms, F over D between ... and ..., the peaks to the byte those of the first machine, the gradients one digest with the first machine's.

A peak or a digest that differs is no miss of the requirement, but it is written down as a prediction that failed.

## If it fails: the smallest next change

| what is seen | what is done next, and nothing more |
|---|---|
| **Refused at the door**, never up, or lost before a draw | the next host, same kit |
| **Void**: the clock failed twice, or draws that cannot be compared | published as void. Another box needs an amendment that names what was wrong with this one |
| **Void**: a count, a default or a pin is not the plan's | the first machine's receipts are read for the same count. The cause is found without a card before any box |
| **Gradients** of F are not D's | one untimed check of F for each of the four parts, one part off at a time, on a machine of the first one's kind |
| **Memory**: a peak of 24 GB or more | the two machines' peaks are compared by length. The setting is lowered by one layer at the length that peaked, in a new lane |
| **Speed**: a draw at 1,925 ms or more | one draw of F with the profiler on that kind of host, to see where the time went. No further edit before that is read |
| **Incomplete**: the deadline, or a box lost after a draw started | what was read stays. Another box needs an amendment with more time |
| **Quality**: held-out losses more than 0.005 apart | the same two arms on more held-out rows, untimed. Until then no claim on quality from either machine |

## Limits

Lane KBR's, all of them: 24 GB is what PyTorch allocated and no claim about a 24 GB card; one recipe, model and text; nothing about another trainer or a fast host.
