### ESCALE and ESCALE2 results (#2226, #2232): the served tile builder stays as it is at today's expert counts (D1 and D2 NO_ACTION; bench and docs only)

- **ESCALE**, `bench/escale/RESULTS-escale.md` and `receipts/escale-5090-{1,2}/`:
  - Two RTX 5090 boxes; the read stopped at P0 on both, USD 0.213 and 0.182.
  - The first box was VOID, a kit fault: torch.profiler delivered 19 of 20 kernel records, and the read required all 20.
    Amendment 1 fixed the read.
  - The second box read P0 FALSIFIED. The served one-launch builder at 128 experts takes 6.688 and 11.393 µs at 128 and 256
    rows, faster than the bars from P119's October receipts.
  - Everything else is UNTESTED, and nothing is licensed.
- **ESCALE2**, `bench/escale2/RESULTS-escale2.md` and `receipts/escale2-5090-1/`: a declared replication on a third RTX 5090,
  USD 0.252.
  - G0 HELD, and R1 REPLICATED: 15.665 and 22.208 µs at 256 experts, and the four-program table's 12.352 µs.
  - ESCALE's P1 to P4 HELD.
  - D1 NO_ACTION: 15.665 µs a launch is under the 17.595 µs threshold. D1 was declared card-sensitive in advance, and this
    box's card decided it; the three boxes read 18.46, 15.81 and 15.66 µs.
  - D2 NO_ACTION: K25's compaction is 1.0075 at 256 experts on Qwen3.6, so the tile budget stays `ceil(R/16) + E`.
- **Registrations and kits.** ESCALE's registration, Amendment 1 and both kits come from `registration/escale` and
  `registration/escale2` as the boxes ran them. Each box's committed receipts reduce to its `escale_verdict.json` byte for byte.
- **Docs.** Three measured rows in `docs/claims.json`, a `docs/STATUS.md` paragraph, and an open item for the latent refusal
  above 8,192 experts (D3). This changes no code.
