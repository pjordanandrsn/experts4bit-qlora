### Prebound Triton launches cover Triton 3.8 and 3.9

- `E4B_TRITON_PREBIND` (on by default) had no effect under Triton 3.8 and 3.9: Triton's own launch ran, with the same results. Both are now
  covered. 3.8 launches as 3.7 does; 3.9 adds one compile setting to every launch, and the shortcut's key carries it.
- On one RTX 5090 all 43 tests of the shortcut pass under Triton 3.8.0 (torch 2.14.1) and 3.9.0 (torch 2.15.0); twelve of them compare real
  outputs bit for bit with Triton's own launch (`bench/gpu-contract/receipts/e4b-triton-5090-1`). No whole training step ran, and no time was
  measured.
- Under a Triton release that is not covered, one warning now says so. That includes Triton 3.5, which comes with torch 2.9. A release that moved
  the parts the shortcut needs, or names no version, keeps Triton's launch as well.
