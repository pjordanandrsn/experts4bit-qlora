### MRP results (#2314): staging the hybrid tier's DRAM experts through one pinned slot brings Qwen3-30B-A3B's first token about 2.0x sooner at 2,048 tokens on one RTX 5090, and issuing the copy early 1.22x sooner again (Q1, Q2, Q1d, Q2d LICENSED; P1 and P3 HELD)

Lane MRP read `mrp-5090-2` (`bench/mrp/RESULTS-mrp.md`, receipts in `bench/mrp/receipts/mrp-5090-2/`): VALID. With each
layer's 128 experts placed 96 in VRAM and 32 in DRAM, one request at a time:
- **Q2 LICENSED:** the stock route's time to the first token over `serial` staging's
  (`enable_dram_staging(model, "serial")`), R = 1.9955 and 2.0042 (bar 1.10) at 2,048 tokens with the dispatch diet off;
  2.0323 and 2.0005 with it on (Q2d).
- **Q1 LICENSED:** `serial`'s over `early`'s (the copy on a side stream before the resident experts run), R = 1.2197 and
  1.2176 (bar 1.05); 1.2268 and 1.2286 with the diet on (Q1d). Every self-pair sat inside its band.
- In the REPORTING cases (512 and 4,096 tokens, and a two-chunk prompt) `serial` was 1.71x to 2.34x the stock route and
  `early` 1.17x to 1.24x `serial`.
- **P1 HELD:** every staged request gave the stock route's bits (240 timed requests and 20 validations). **P3 HELD:** at
  most 86,040,576 B more allocated peak, against the slot's 84,934,656 B plus 16 MiB.
- On one host (an AMD Ryzen Threadripper 3960X, the card on PCIe gen 4 x16) and one placement: as registered, no claim
  row and no default change; both modes stay opt-in, and a server switch is a separate issue. The first box,
  `mrp-5090-1` (receipts in `bench/mrp/receipts/mrp-5090-1/`), read its speed questions UNTESTED on self-pairs, so the
  spare ran. `tests/test_mrp_results.py` re-derives both verdicts from their receipts byte for byte. USD 1.311 for the lane.
