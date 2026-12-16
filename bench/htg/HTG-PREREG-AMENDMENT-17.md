# HTG, Amendment 17 (2026-12-16, before its box starts): Qwen3.6 at 1,024 tokens on Hopper

A sibling of `HTG-PREREG.md` and its earlier amendments, none of which is edited. No bar moves.

Amendment 7's box `htg-qwen36-5090-1` (Qwen3.6, 1,024 tokens, one RTX 5090) read P1 to P4 HELD and P5 UNTESTED: arm R's
two draws differed by up to 0.083 and arm T's by up to 0.173, above P5's 0.01, so the reference could not resolve the
bar. On Hopper the references repeated more closely (OLMoE at 1,024 tokens: arm R's drift 0.0027 on `htg-olmoe-h100nvl-1`
against 0.012 on Blackwell and Ada, and P5 HELD there). This amendment registers Qwen3.6's 1,024-token reading on Hopper,
before its box starts:

- `htg-qwen36-h100nvl-1`: one H100 NVL, family `qwen36`, 1,024 tokens, Amendment 7's predictions, bars and P4 bar of
  58,720,256 B, all ten processes, read on its own.
- **The kit** is Amendment 16's launch commit (Amendment 13's download fix included) plus this file.
- **What it licenses.** As Amendment 7: P1 to P5 HELD adds Qwen3.6 at 1,024 tokens on Hopper to the reading; a FALSIFIED
  prediction is published at full volume; UNTESTED or VOID licenses nothing. P5 may read UNTESTED again.
- **The flip** (#2205) stays held by the owner until lane FRL (#2224) reports.
- **Pre-flight refusals.** A box refused at the launcher's pre-flight with nothing installed (`NOT_RUN`) may be replaced
  once by `htg-qwen36-h100nvl-2` on the same terms.
- **Cost.** Worst case 10.35 USD (2.5 h at 3.50 USD/h plus 80 GB at 0.02 USD/GB). The owner line is on #2191.
