# HTG, Amendment 14 (2026-12-16, before its box starts): the re-ask of Qwen3.6 at 4,096 tokens on an H100 NVL

A sibling of `HTG-PREREG.md` and its earlier amendments, none of which is edited. No bar moves.

Amendment 10's box `htg4k-qwen36-l40s-2` (Amendment 7's Qwen3.6 reading at 4,096 tokens on an L40S) read P1 to P4 HELD
and P5 VOID: both arms' eight measured training steps ran out of the L40S's 44.4 GiB (out-of-memory in `step_R_1`,
`step_T_1`, `step_R_2` and `step_T_2`), so M4 had not two draws per arm of eight losses each. Amendment 7 had estimated
35.0 GiB for that box. Its reducer's licence allows one re-ask by amendment. This is that re-ask, registered before its
box starts.

- `htg4k-qwen36-h100nvl-1`: one H100 NVL (the card's 93.6 GiB, as the earlier H100 NVL boxes reported), family `qwen36`
  (`Qwen/Qwen3.6-35B-A3B` at `995ad96eacd98c81ed38be0c5b274b04031597b0`), the 4,096-token fixture, Amendment 7's
  predictions, bars and P4 bar of 234,881,024 B, all ten processes, read on its own.
- **The kit** is Amendment 13's (the download fix: `brotli>=1.2.0`, a decode check, up to three fetch attempts), which
  changes only the download. Everything the box measures is Amendment 7's kit.
- **What is expected, and what is not a bar.** At 1,024 tokens Qwen3.6 read P5 UNTESTED: arm R's two draws differed by
  up to 0.083 and arm T's by up to 0.173, above P5's 0.01, so the reference could not resolve the bar. The same may
  happen here. That is the registration's UNTESTED, not a failure of this box, and it licenses nothing for P5.
- **This is the one re-ask.** Its reading stands as it reads; no further Qwen3.6 4,096-token box is rented without a
  further amendment, except that a box refused at the launcher's pre-flight with nothing installed (`NOT_RUN`) may be
  replaced once by `htg4k-qwen36-h100nvl-2` on the same terms.
- **Cost.** Worst case 10.35 USD (2.5 h at 3.50 USD/h plus 80 GB at 0.02 USD/GB). The owner line is on #2191.
