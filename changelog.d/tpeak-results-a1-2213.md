### TPEAK Amendment 1 results (#2213): the training-peak census on Hopper and Ada (P0 FALSIFIED on both, P1 to P6 HELD; bench and docs only)

- `bench/tpeak/TPEAK-PREREG-AMENDMENT-1.md`, byte-identical to the file pushed on `registration/tpeak-a1` at `4c37f4e5`
  before the boxes started, and `bench/tpeak/RESULTS-tpeak-a1.md` with `receipts/tpeak-h100nvl-1/` and
  `receipts/tpeak-l40s-1/`: the same nine-arm census on one H100 NVL (USD 1.612) and one L40S (USD 0.444), each read on its
  own, then beside the RTX 5090's (#2221).
- The L40S reads as the RTX 5090: the same brackets bind, `estimate_qlora_footprint` under-prices 8 x 128 tokens per
  micro-batch by 152,622,208 B and fp32 adapters by 621,911,168 B and covers 32 x 128, and #594 lowers the 32 x 128 step's
  peak 121,782,704 B (requested), within its bound.
- On the H100 NVL the estimate under-prices all three barred shapes (197,296,768, 116,096,128 and 678,006,400 B). sm_90's two
  cuBLAS workspaces are 33,554,432 B each, against 8,519,680 B below it. At 32 x 128 the peak is layer 47's MoE backward,
  where grouped-nf4-gemm's sm_90 grouped_mm route holds a 748,683,264 B dequantized expert stack and no padded delta buffer
  is live, so #594 changes no bracket's requested peak there.
- R1 KEEP and R2 NO CHANGE on both cards. Six measured rows in `docs/claims.json` with their `docs/STATUS.md` paragraph; each
  box's committed receipts reduce to its `tpeak_verdict.json` byte for byte. No code, estimate or default changes.
