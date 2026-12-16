# RFM, Amendment 6 (2026-12-16, before its boxes start): OLMoE and Qwen3.6 on Hopper and Ada

A sibling of `RFM-PREREG.md` and its amendments, none of which is edited. No bar moves. (Amendment 5 is reserved for the
one re-ask of Mixtral's P2 at a larger fixture, which is being written on its own branch; this amendment does not depend
on it.)

Amendment 4's boxes `rfm-olmoe-5090-1` and `rfm-qwen36-5090-1` read on one RTX 5090 each (Blackwell, sm_120):

- OLMoE: P1, P2 and P3 HELD.
- Qwen3.6: P1 HELD, P2 FALSIFIED on its part (a) (bottom-decile share 0.295 against 0.50; parts (b) and (c) cleared),
  P3 HELD.

Qwen3-30B-A3B's reading was repeated on Hopper and Ada (Amendment 2). This amendment registers the same for these two
families, before the boxes start, each box read on its own:

| box | family | card |
|---|---|---|
| `rfm-olmoe-h100nvl-1` | `olmoe` | H100 NVL (Hopper, sm_90) |
| `rfm-qwen36-h100nvl-1` | `qwen36` | H100 NVL |
| `rfm-olmoe-l40s-1` | `olmoe` | L40S (Ada, sm_89) |
| `rfm-qwen36-l40s-1` | `qwen36` | L40S |

- **The kit** is Amendment 4's launch commit (`6d3867e1`) plus this file: the same `bench/rfm/` kit, family table and
  constants, family files, download block, predictions and bars.
- **What it licenses.** Per family and prediction, as Amendment 4 licenses them, read per box: a HELD adds that
  architecture to the prediction's licence for that family; a FALSIFIED is published at full volume and narrows the
  licence to the architectures where the prediction held; Qwen3.6's P2 FALSIFIED on Blackwell stands whatever these
  boxes read. UNTESTED or VOID licenses nothing for that architecture.
- **Pre-flight refusals.** A box refused at the launcher's pre-flight with nothing installed (`NOT_RUN`) may be replaced
  once by the same name with `-2` on the same terms.
- **Cost.** Worst cases from the launcher's estimate: each H100 NVL box 8.60 USD (2.0 h at 3.50 USD/h plus 80 GB at
  0.02 USD/GB); each L40S box 3.60 USD (2.0 h at 1.00 USD/h plus 80 GB). 24.40 USD for the four. The owner line is on
  #2199.
