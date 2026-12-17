### RFM results, the families (#2199): route flips on OLMoE, Qwen3.6 and Mixtral on an RTX 5090, an H100 NVL and an L40S (receipts of ten boxes, three amendments and 17 claim rows; no code)

Ten boxes of lane RFM on the three families Amendment 4 added, each registered by an amendment pushed on a protected
branch before it started, each read alone with Amendment 4's constants: OLMoE-1B-7B and Qwen3.6-35B-A3B on an RTX 5090
(Amendment 4), an H100 NVL and an L40S (Amendment 6); Mixtral-8x7B at 2,048 tokens on an L40S (Amendment 4) and an H100
NVL (Amendment 7), and at 4,096 tokens on an L40S (Amendment 5) and an H100 NVL (Amendment 8), the one re-ask of each
2,048-token box's P2. Qwen3-30B-A3B's boxes are #2208 and #2215.

- P3 HELD on all ten: each bf16 reference repeats its own top-k sets and router logits exactly, and so does each fp32
  arm. Nothing is VOID.
- P1 HELD on all three families and all three architectures: computing the experts in fp32 instead of bf16 flips
  0.147 to 0.237 times as many sets within one layer as end to end, fewer at every layer. At 4,096 tokens P1 is a
  description and is published as REPORTED (Amendments 5 and 8), though the two boxes' verdict files, written before
  #2234, say HELD.
- P2 HELD on OLMoE-1B-7B on all three architectures (0.916 to 0.940 of the local flips within 4 bf16 ulps of a tie,
  0.979 to 0.990 in the bottom margin decile) and on Mixtral-8x7B at 4,096 tokens on Ada (0.941, all 286 in the bottom
  decile) and on Hopper (0.957, all 257).
- P2 FALSIFIED on its part (a) on Qwen3.6-35B-A3B on all three architectures: 0.295 to 0.304 of the local flips in the
  bottom decile against a bar of 0.50, though at least 0.9997 lie within 4 ulps. No margin threshold is proposed for
  it.
- P2 UNTESTED on Mixtral-8x7B at 2,048 tokens, on Ada (153 local flips) and on Hopper (143), under the 200-flip floor.
  The 4,096-token re-asks answer both.
- A 4-ulp window passes about 0.02 (Mixtral), 0.12 (OLMoE) and 0.84 (Qwen3.6) of all decisions unread, and end-to-end
  flips reach beyond it on every box.
- `bench/rfm/RFM-PREREG-AMENDMENT-6.md`, `-7.md` and `-8.md` reach `main` unchanged from their registration branches.
  The reducer each box ran writes its committed `rfm_verdict.json` byte for byte from its receipts and staged files;
  for the eight 2,048-token boxes that is `bench/rfm/rfm_reduce.py` on `main` too.
- One perturbation (the expert compute dtype), one text, forward routing only. This changes no gate, no default and
  no code.

`bench/rfm/RESULTS-rfm-families.md`, the receipts in `bench/rfm/receipts/` (ten boxes), 17 claims-register rows and
their `docs/STATUS.md` paragraph.
