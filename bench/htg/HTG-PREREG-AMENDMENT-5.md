# HTG, Amendment 5 (2026-12-16, before its boxes start): the 4,096-token fixture

A sibling of `HTG-PREREG.md` and its earlier amendments, none of which is edited. Committed alone, before the harness
change it describes.

Four boxes read P1 to P5 all HELD at the registration's fixture, 8 sequences of 128 tokens (1,024 tokens). The copy the
change removes grows with the token count, so this amendment registers the same reading at four times the tokens,
before its boxes start.

- **The fixture.** 32 sequences of 128 random token ids, seed 1689: 4,096 tokens and 32,768 (token, expert) rows per
  layer. The harness takes it from a staged file, `htg_fixture.env`, holding `HTG_BATCH=32`; without the file it runs
  the registration's fixture unchanged. Every receipt records the fixture, and a run whose receipts disagree on it is
  VOID.
- **What changes in the predictions.** Only P4's bar, which scales with the copy: 4,096 x 8 x 2,048 x 4 B = 256 MiB is
  the copy at this fixture, and the bar is 56 MiB x 4 = **234,881,024 B (224 MiB)**. P1, P2, P3 and P5 keep their bars
  and verdict rules.
- **The boxes.**
  - `htg4k-5090-1`: one RTX 5090. Whether the eight training steps fit in 32 GB at this fixture is not known. If M4
    runs out of memory, P5 is VOID for this box and P1 to P4 are read as usual.
  - `htg4k-h100nvl-1`: one H100 NVL, 94 GB, where M4 is expected to fit.
- **What it licenses.** If both boxes read P1 to P5 all HELD, the default-flip pull request may say the reading holds at
  4,096 tokens as well. A FALSIFIED prediction on either box is published at full volume, and the default-flip pull
  request must say so.
- **Cost.** Worst cases from the launcher's estimate: 4.10 USD for the RTX 5090 and 10.35 USD for the H100 NVL. The
  owner line is on #2191.
