# RFM, Amendment 7 (2026-12-16, before its box starts): Mixtral on Hopper

A sibling of `RFM-PREREG.md` and its amendments, none of which is edited. No bar moves.

Amendment 4's box `rfm-mixtral-l40s-1` (Ada) read P1 HELD (145 of 949, 0.153; 30 of 30 layers), P2 UNTESTED (153 local
flips, under the 200-flip floor) and P3 HELD. Amendment 5 registers the one re-ask of Mixtral's P2 at a 4,096-token
fixture on its own branch. This amendment registers, before it starts, Mixtral's 2,048-token reading on Hopper:

- `rfm-mixtral-h100nvl-1`: one H100 NVL (Hopper, sm_90), family `mixtral`, Amendment 4's kit (its launch commit
  `6d3867e1`, as Amendment 6 used it) plus Amendments 6 and 7's files, its constants, family file, download block,
  predictions and bars, read on its own.
- **What it licenses.** P1 and P3 HELD add Hopper to Mixtral's P1 and P3 licences. A FALSIFIED prediction is published
  at full volume and narrows that prediction's licence for Mixtral. P2 is expected to read UNTESTED again (the flip
  count, not the card, made it so); an UNTESTED P2 here is not the re-ask, licenses nothing, and leaves Amendment 5's
  re-ask as registered. Were P2 to reach the floor and read, it is published as read and does not replace Amendment 5.
- **Pre-flight refusals.** A box refused at the launcher's pre-flight with nothing installed (`NOT_RUN`) may be replaced
  once by `rfm-mixtral-h100nvl-2` on the same terms.
- **Cost.** Worst case 9.00 USD (2.0 h at 3.50 USD/h plus 100 GB at 0.02 USD/GB). The owner line is on #2199.
