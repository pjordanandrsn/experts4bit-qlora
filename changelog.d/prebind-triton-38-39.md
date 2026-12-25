### Prebound Triton launches cover Triton 3.8 and 3.9

- `E4B_TRITON_PREBIND` (on by default) had no effect under Triton 3.8 and 3.9: Triton's own launch ran, with the same results and slightly
  slower. Both are now covered. 3.8 launches as 3.7 does; 3.9 adds one compile setting to every launch, and the shortcut's key carries it.
- Not tested: no card has run it under either release, and no time was measured.
- Under a Triton release that is not covered, one warning now says so. That includes Triton 3.5, which comes with torch 2.9. A release that moved
  the parts the shortcut needs, or names no version, keeps Triton's launch as well.
- The rotary and RMSNorm kernels now ask for fused multiply-adds themselves. That is Triton's default today; Triton 3.10 turns it off, which
  could have changed last bits. `TRITON_DEFAULT_FP_FUSION` no longer reaches these two kernels.
