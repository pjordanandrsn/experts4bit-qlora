### HTG results (#2191): `E4B_HYBRID_TRAIN_GATHER=tokens` reads P1 to P5 all HELD on one RTX 5090 (receipts and a claim row; no code)

`htg-5090-1`, the one box of `bench/htg/HTG-PREREG.md` and its Amendment 1: Qwen3-30B-A3B at bf16, a fixture of 1,024
random token ids. P1 to P5 all read HELD, with no VOID.

- With `E4B_HYBRID_TRAIN_GATHER=tokens`, a layer's forward output and its four adapter gradients are the same bytes as
  the default's, on layers 0 and 47 and on both placements.
- The gradient to the layer input moves by at most 4.62e-3 (bar 1e-2). The default moves by up to 4.52e-3 against
  itself; the `tokens` path reproduced its own exactly.
- One layer-0 forward allocates 64.43 MiB less on the all-VRAM placement (bar 56 MiB).
- Over eight training steps the two paths' losses stay within 0.0049 (bar 0.01).
- By the registration, `tokens` may now be proposed as the default in a separate pull request. This one changes no
  default and no code: the flag stays opt-in at `rows`.
- One box, one model, one dtype. The step's peak and time were recorded with no bar and are not a claim.

`bench/htg/RESULTS-htg.md`, the receipts in `bench/htg/receipts/htg-5090-1/`, one claims-register row
(`e4b.train.htg.token-gather.qwen3.5090.2026-12-16`) and its `docs/STATUS.md` line.
