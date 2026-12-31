# KBS amendment 3 (2026-12-30): the same test once more, on the commits that go out

Work item: #2391. Written before any machine of it was rented. The [plan](KBS-PREREG.md), [amendment 1](KBS-PREREG-AMENDMENT-1.md) and [amendment 2](KBS-PREREG-AMENDMENT-2.md) keep their bytes, and so do the
[results](RESULTS-kbs.md) of 2026-12-25 and all that those boxes ran with.

## Why

On 2026-12-29 both releases got more package code: lane DNM's training switches, all off by default ([results](../dnm/RESULTS-dnm.md)). Lane KBS read the commits before that. **Does the code that
is published as experts4bit-qlora 0.61.0 and grouped-nf4-gemm 0.54.0, with every new switch left off, still meet the same requirement on two machines?**

The earlier step times are known to everyone who decides here. So this is a repeat with a known expectation, not a blind test.

## What runs: lane KBS's kit with other pins

| | lane KBS, 2026-12-25 | here |
|---|---|---|
| experts4bit-qlora | `1d54d01557ac6562855a9404d1152dd0af84a9d8` | `4807f8a0ffe91fa7a31bb947a343d8cd24fd31ba` |
| its package tree | `f8a9fcd0f66ab70a258c80d10e21085309e627da` | `e33a1765b40157c9ee8be7b6600db0c8142a3fbb` |
| grouped-nf4-gemm | `00b10cb020adf9c0d37888bf418616b7cbe6063e` | `4dd4f227dfc5bc9b40640e9f775ada5f00037fc6` |
| its tree `kernel/` | `dce80a7982d713898258b3e02dd5120749bff026` | `16f7eb13884c10efd4dc643348cff94b209ad1a6` |
| the plan that the box holds | `KBS-PREREG.md` | this file |

- The scorers are lane KBR's with these two commits and this file's name, three lines, and on the second side the one line of amendment 2. [`kbs3.py`](../kbs3/kbs3.py) holds them to that:

| file | SHA-256 | `MOPS` |
|---|---|---|
| [`bench/kbs3/kbr_reduce.py`](../kbs3/kbr_reduce.py), for `kbs-5090-3` | `09b7fe551f2d19bd967ae923348083f3939b53ddb25a3a616eaf7aca72126c7a` | `(15.0, 19.0)` |
| [`bench/kbs4/kbr_reduce.py`](../kbs4/kbr_reduce.py), for `kbs-5090-4` | `755d22e74c46f6a1f244ee490e9543fba5ee03b8c9655940242be9200e7ad119` | `(15.0, float("inf"))` |

- The draws D F F D, the three gradient checks, the kernels' card tests, the counts, every bar, the clock check, torch 2.14.1 and Triton 3.7.1 stay. **No variable is set**, so none of the new switches is on.

## The two machines

- **`kbs-5090-3`: a machine of the class**, whose core reads 15.0 to 19.0 Mops at the start and at the door. Only machines with a second-generation EPYC processor are asked, the kind that read so before.
- **`kbs-5090-4`: at least 15.0 Mops, any processor**, as in amendment 2.
- Two different machines and cards, neither of them lane KBR's first one. A machine that ran for lane KBS may come again.
- The other limits are amendment 1's: this card, driver 580 to 614, a power limit of at least 520 W.
- **Nobody chooses:** the launcher takes the cheapest free machine within the limits. No reading and no step time enters. These two rules take the place of the earlier lists.
- **Given back before anything runs:** a machine whose start reading is outside its side's limits, or cannot be taken. Not asked at all: a machine that the door or the clock check of lane KBS
  refused, and one that other tests of ours had to give back for its network or for other tenants.
- What counts as a start, and when another machine may follow, stays as in the plan: up to three more on each side. The two sides start when a machine is there, not together.

## What is said

| `kbs-5090-3` | `kbs-5090-4` | the release |
|---|---|---|
| meets it, of the class | meets it, no reading under 15.0 | **the published code meets the requirement on two machines**, one of the class and one that is named by its readings |
| one of them misses it, on whatever machine | | held, and the miss is published |
| meets it | no answer | one machine, and no more is said |
| no answer, or not of the class | whatever it says | not established for the class |

- **The gradients have to have the digest of 2026-12-25**, `1e09edbe985b7e1f883adbe843b778dca422c8ffbbb16a1b9843df98cadc42ec`. The switches are off, so nothing may change a byte. Another digest is no
  miss of the requirement, but the release waits until its cause is known.
- The new results stand beside the old ones on the results page and take nothing away from them. Times of the two dates are printed side by side. **They are on other machines, so no gain or loss
  between the two codes is read from them.**
- If no machine of the class is to be had by the end of 2027-01-01, that side is published as open.

## Prediction

- `kbs-5090-3`: both draws of F between 1,700 and 1,880 ms, F over D between 0.77 and 0.83.
- `kbs-5090-4`: both draws of F under 1,880 ms.
- Both: that digest, and every peak within 1 MB of the first machine's.

## If it fails

As in the plan. After a miss the next box compares the two codes, that of 2026-12-25 and this one, on one machine.
