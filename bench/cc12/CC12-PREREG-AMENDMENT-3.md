# CC12 amendment 3 (2026-12-25): amendment 2 on the RTX 3060 as well

Work item: #2352. It is registered when this file is on `registration/cc12`, before its box runs. No box of
[amendment 2](CC12-PREREG-AMENDMENT-2.md) had run when it was written.

## Why

The advice to set `E4B_CHUNKED_LM_LOSS=1` is given for 12 GB cards, and the plan's RTX 3060 ran out of memory without it too, at step 43. It then
went on at 1,024 tokens, so 91 and 36 have never run at 2,048 on it, with the setting or without.

## What runs

One box with an RTX 3060 12 GB, run id `cc12-3060c-*`. Everything else is amendment 2's: the arm `long_set`, the package tree
`04e436981b24dcd85c68431575bf07d1a03063d2`, the 19 steps in their order, the refusals, the reading and its bar, and what is recorded.
The two boxes may run in either order or at the same time.

## What each outcome allows

Amendment 2's table, for this card. After FITS the sentence is: "with `E4B_CHUNKED_LM_LOSS=1` the 19 measured steps, among them the one that ran
out of memory without it, stayed within 11.0 GB on this card".

**The two readings stay apart.** A fit on one card says nothing for the other. The page names only the card that was read. If one fits and the
other does not, it gives both, and the advice is changed for the card that did not.

## Expected

FITS. The package's estimate does not depend on which of the two cards it is: at most 10.82 GB. The card reports 12.49 GB, 0.08 more than the
larger of the two RTX 5070s. When step 43 ran out here, PyTorch held 1.37 GiB that did not serve the request, and about 0.23 GB of the card were
outside PyTorch. With as much again, 10.8 GB in use would fill the card, so running out under the bar is possible here too.

## Limits

Those of amendment 2. Budget: at most $0.53, inside the plan's $3: $1.10 is used and amendment 2's box may take $0.60, so at most $2.23 in all.
