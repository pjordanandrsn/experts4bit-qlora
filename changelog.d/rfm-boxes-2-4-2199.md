### RFM results, boxes 2 to 4 (#2199): route flips read P1 to P3 HELD on an H100 NVL, an L40S and a second RTX 5090 (receipts, two amendments and six claim rows; no code)

Three more boxes of lane RFM, each registered by an amendment pushed on a protected branch before its box started.
Each read `bench/rfm/RFM-PREREG.md` and its Amendment 1 alone, with box 1's kit and pins: P1, P2 and P3 HELD, P4
REPORTED, nothing VOID.

- `bench/rfm/RFM-PREREG-AMENDMENT-2.md`: `rfm-h100nvl-1` (Hopper) and `rfm-l40s-1` (Ada).
- `bench/rfm/RFM-PREREG-AMENDMENT-3.md`: `rfm-5090-2`, an RTX 5090 on another machine.
- Computing Qwen3-30B-A3B's experts in fp32 instead of bf16 flips 0.152, 0.178 and 0.160 times as many top-8 sets
  within one layer as end to end over layers 2 to 47, and fewer at all 46 layers, on the three boxes.
- Every flip within one layer sits within 4 bf16 ulps of a tie between the router's 8th and 9th logits; 0.573, 0.564
  and 0.591 of them are in their layer's bottom margin decile. 0.565 to 0.566 of all decisions are within 4 ulps too.
- The bf16 reference repeats its own sets and router logits exactly on each box. The second RTX 5090 wrote box 1's
  receipts byte for byte (box 1: #2208).
- By the amendments, the registration's licences may now say they hold on Blackwell, Hopper and Ada, and the RTX 5090
  reading repeats on a second machine. One model, one fixture and one perturbation; this changes no gate, no default
  and no code.

`bench/rfm/RESULTS-rfm-boxes-2-4.md` reads the three boxes with box 1's published numbers beside them. The receipts are
in `bench/rfm/receipts/`, with two claims-register rows per box and the `docs/STATUS.md` paragraph.
