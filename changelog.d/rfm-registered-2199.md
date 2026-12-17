### RFM registered (#2199): are the top-k route flips between two valid forward paths the decisions with a small router margin? (bench and prereg only)

- `bench/rfm/RFM-PREREG.md` registers, before any run, a forward-only measurement on Qwen3-30B-A3B: the per-expert reference loop
  as loaded (bf16 expert compute) against the same load with the experts' documented `compute_dtype` set to fp32, on 2,048 tokens
  of the TC1 Alpaca text.
- For every (token, layer) decision it records the router's margin at the top-8 boundary under the reference and whether the
  top-8 set flips, end to end and with the reference's input to the layer below fed to both arms. P1 to P3 carry numeric bars;
  P4 is a table.
- No package code changes and no default moves. A run waits for an owner line on #2199.
