# KBS amendment 4 (2026-12-30): four more attempts at a second machine

Work item: #2391. [Amendment 3](KBS-PREREG-AMENDMENT-3.md) keeps its bytes, and every box still holds that file.

**Why.** `kbs-5090-4` has used its first attempt and all three that may follow, and none was a start by the plan: no card test began.

| attempt | why it ended |
|---|---|
| `kbs-5090-4` | the machine was still loading after 600 s |
| `kbs-5090-4-r1` | it came up and let nobody in for 420 s |
| `kbs-5090-4-r2` | still loading after 600 s |
| `kbs-5090-4-r3` | clock check: 555 MHz under load, held by the power limit, where 2,700 is asked |

**What changes.** Up to four more machines may follow on this side, `-r4` to `-r7`, one after the other, and none of the four above is asked again. The first one that is a start ends it, whatever it says.
Nothing else changes: the limits, the commits, the bars, the draws, what is said, the prediction.

**What was known.** No step time of either side had been read. `kbs-5090-3` was still running. Its three gradient checks had passed, and nothing else of it had been read but its set-up. The first four attempts gave no time at all.

If none of the four is a start either, this side is published as open.
