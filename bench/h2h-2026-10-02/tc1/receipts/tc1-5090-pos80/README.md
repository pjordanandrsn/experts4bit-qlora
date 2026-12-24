# tc1-5090-pos80: TC1 amendment 80's reading box, the files that carry no host identifier

One rented RTX 5090 (Intel(R) Xeon(R) 676X). The kit ran from e4b `0804ea22`; the versions and the verdict are in
[`../../RESULTS-tc1-pos80.md`](../../RESULTS-tc1-pos80.md). `SHA256SUMS` lists all 69 files of the box's `tc1/` receipt with their sha256 in the private
receipt store.

- **Committed byte-identical (40):** `tc1/`.
- **Store-only (29):** `STORE-ONLY.sha256`, each file at the same sha256, with the reason.
- **Derived (`public/`):** `bench/tc1/tc1_public.py derive` wrote copies of `box.json`, the four cell receipts and `summary.txt` with exactly the
  identifying fields removed. `public/SHA256SUMS` pins them.

```
python bench/tc1/tc1_public.py rebuild bench/h2h-2026-10-02/tc1/receipts/tc1-5090-pos80 --md /tmp/RESULTS-tc1.md
```

This rebuilds `public/RESULTS-tc1.md` byte for byte. That file differs from the store's `RESULTS-tc1.md` only by the two `box.json` lines removed.
