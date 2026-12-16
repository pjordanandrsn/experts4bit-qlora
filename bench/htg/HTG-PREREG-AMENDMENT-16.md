# HTG, Amendment 16 (2026-12-16, before its boxes start): OLMoE on Hopper

A sibling of `HTG-PREREG.md` and its earlier amendments, none of which is edited. No bar moves.

OLMoE-1B-7B-0924-Instruct has read on two architectures (Amendment 7 on Blackwell, Amendment 15 on Ada): at 4,096 tokens
P1 to P5 HELD on both; at 1,024 tokens P1 to P4 HELD and P5 UNTESTED on both (arm R's own draws differed by more than
P5's bar). This amendment registers the same two readings on Hopper, before the boxes start, each read on its own:

| box | family | tokens | card |
|---|---|---|---|
| `htg-olmoe-h100nvl-1` | `olmoe` | 1,024 | H100 NVL (Hopper, sm_90) |
| `htg4k-olmoe-h100nvl-1` | `olmoe` | 4,096 | H100 NVL |

- **The kit** is Amendment 15's launch commit (Amendment 13's download fix included) plus this file: everything these
  boxes measure is Amendment 7's kit, with its family table, the P4 bars of 58,720,256 B and 234,881,024 B, and
  OLMoE's placement-B hash.
- **What it licenses.** As Amendment 7: at each fixture, P1 to P5 HELD adds Hopper to OLMoE's reading. A FALSIFIED
  prediction is published at full volume and narrows the default flip's scope. UNTESTED or VOID licenses nothing.
  P5 may read UNTESTED again at 1,024 tokens.
- **The flip.** The default flip (#2205) is held by the owner until lane FRL (#2224) reports; nothing here changes
  that.
- **Pre-flight refusals.** A box refused at the launcher's pre-flight with nothing installed (`NOT_RUN`) may be replaced
  once by the same name with `-2` on the same terms.
- **Cost.** Worst case 10.35 USD each (2.5 h at 3.50 USD/h plus 80 GB at 0.02 USD/GB), 20.70 USD for the two. The owner
  line is on #2191.
