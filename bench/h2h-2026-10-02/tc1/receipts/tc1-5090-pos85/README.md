# tc1-5090-pos85: TC1 amendment 85's reading box, the files that carry no host identifier

One rented RTX 5090 (AMD EPYC 7702P). The kit ran from e4b `cd619a84`; the versions and the verdict are in
[`../../RESULTS-tc1-pos85.md`](../../RESULTS-tc1-pos85.md). `SHA256SUMS` lists all 175 files of the box's `tc1/` receipt with their sha256 in the private
receipt store.

- **Committed byte-identical (62):** `tc1/`.
- **Store-only (113):** `STORE-ONLY.sha256`, each file at the same sha256. Its first lines say why.
- **Derived (`public/`):** `bench/tc1/tc1_public.py derive` wrote copies of `box.json`, the twelve cell receipts and `summary.txt` with exactly the
  identifying fields removed. `public/SHA256SUMS` pins them.

```
python bench/tc1/tc1_public.py rebuild bench/h2h-2026-10-02/tc1/receipts/tc1-5090-pos85 --md /tmp/RESULTS-tc1.md
```

This rebuilds `public/RESULTS-tc1.md` byte for byte. That file is byte-identical to the store's `RESULTS-tc1.md`.
