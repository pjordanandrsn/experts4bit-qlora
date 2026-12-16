# HTG, Amendment 15 (2026-12-16, before its boxes start): Mixtral's falsified P5 asked again, and OLMoE on Ada

A sibling of `HTG-PREREG.md` and its earlier amendments, none of which is edited. No bar moves.

Amendment 7's box `htg-mixtral-l40s-1` (Mixtral-8x7B-Instruct, 1,024 tokens, one L40S) read P1 to P4 HELD and **P5
FALSIFIED**: both arms repeated themselves exactly, and arm T's loss differed from arm R's by up to 0.043 at step 8
against the 0.01 bar. That verdict stands as it reads, and is published at full volume. This amendment registers, before
they start, four more boxes on the same predictions and bars, each read on its own:

| box | family | tokens | card | what it asks |
|---|---|---|---|---|
| `htg-mixtral-h100nvl-1` | `mixtral` | 1,024 | H100 NVL (Hopper) | whether Mixtral's P5 reading holds on another architecture |
| `htg-mixtral-l40s-2` | `mixtral` | 1,024 | L40S (Ada), on a host other than `htg-mixtral-l40s-1`'s | whether it repeats on the same architecture |
| `htg-olmoe-l40s-1` | `olmoe` | 1,024 | L40S | OLMoE on Ada |
| `htg4k-olmoe-l40s-1` | `olmoe` | 4,096 | L40S | OLMoE on Ada, the 4,096-token fixture |

- **The kit** is Amendment 13's (its download fix only), at the commit of `registration/htg-a15` that holds this
  amendment; everything these boxes measure is Amendment 7's kit, with Amendment 7's family table, P4 bars (29,360,128 B
  for Mixtral at 1,024 tokens; 58,720,256 B and 234,881,024 B for OLMoE) and placement-B hashes.
- **What the Mixtral boxes license.** Each reads its own verdict. A second P5 FALSIFIED adds its architecture or host to
  the scope the default flip must name; a P5 HELD on Hopper is published beside the L40S falsification and narrows the
  scope to the architectures where P5 was falsified, not to "none". Neither box can overturn `htg-mixtral-l40s-1`'s
  verdict.
- **What the OLMoE boxes license.** As Amendment 7: the reading on Ada, per fixture, when P1 to P5 read HELD. P5 may
  read UNTESTED at 1,024 tokens, as it did on the RTX 5090 (arm R's own drift there was 0.0123).
- **Pre-flight refusals.** A box refused at the launcher's pre-flight with nothing installed (`NOT_RUN`) may be replaced
  once by the same name with the next ordinal (`-2` for `htg-mixtral-h100nvl-1`, `htg-olmoe-l40s-1` and
  `htg4k-olmoe-l40s-1`; `-3` for `htg-mixtral-l40s-2`) on the same terms.
- **Cost.** Worst cases from the launcher's estimate: `htg-mixtral-h100nvl-1` 10.75 USD (2.5 h at 3.50 USD/h plus
  100 GB at 0.02 USD/GB); `htg-mixtral-l40s-2` 4.50 USD (2.5 h at 1.00 USD/h plus 100 GB); each OLMoE box 4.10 USD
  (2.5 h at 1.00 USD/h plus 80 GB). The owner line is on #2191.
