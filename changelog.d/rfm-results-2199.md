### RFM results (#2199): route flips between bf16 and fp32 expert compute read P1 to P3 HELD on one RTX 5090 (receipts and two claim rows; no code)

`rfm-5090-1`, the one box of `bench/rfm/RFM-PREREG.md` and its Amendment 1: Qwen3-30B-A3B with NF4 experts on the
per-expert reference loop, 2,048 tokens of Alpaca text. P1, P2 and P3 read HELD, P4 is REPORTED, nothing is VOID.

- Computing the experts in fp32 instead of bf16 flips 0.160 times as many top-8 sets within one layer as end to end,
  over layers 2 to 47, and fewer at every one of those 46 layers.
- Every flip within one layer sits within 4 bf16 ulps of a tie between the router's 8th and 9th logits; 0.591 of them
  are in their layer's bottom margin decile.
- The bf16 reference repeats its own sets and router logits exactly.
- A local route check at 4 ulps would also pass 0.565 of all decisions without looking. End-to-end flips reach beyond
  4 ulps, so the bound is for local flips only.
- One box, one model, one perturbation, one text. The run went from the pushed registration branch before #2202
  merged it; its `registration.json` is published, so `scripts/check_premerge_receipts.py` checks it against `main`.
- This changes no gate, no default and no code.

`bench/rfm/RESULTS-rfm.md`, the receipts in `bench/rfm/receipts/rfm-5090-1/`, two claims-register rows
(`e4b.parity.rfm.route-flips-accumulate.qwen3.5090.2026-12-16`, `e4b.parity.rfm.local-flip-margin.qwen3.5090.2026-12-16`)
and their `docs/STATUS.md` paragraph.
