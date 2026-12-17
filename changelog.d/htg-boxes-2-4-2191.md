### HTG results, boxes 2 to 4 (#2191): P1 to P5 all HELD on a second RTX 5090, an H100 NVL and an L40S (receipts, two amendments and three claim rows; no code)

Three more boxes of lane HTG, each registered by an amendment pushed on a protected branch before its box started.
Each read `bench/htg/HTG-PREREG.md`'s five predictions alone, with box 1's kit and pins, and each read them all HELD
with no VOID.

- `bench/htg/HTG-PREREG-AMENDMENT-3.md`: one replication box, `htg-5090-2`, an RTX 5090 on another machine.
- `bench/htg/HTG-PREREG-AMENDMENT-4.md`: `htg-h100nvl-1` (Hopper) and `htg-l40s-1` (Ada).
- With `E4B_HYBRID_TRAIN_GATHER=tokens`, one layer-0 forward allocates 63.80, 65.59 and 63.03 MiB less on the three
  boxes (bar 56 MiB; box 1 read 64.43). The layer's output and adapter gradients are the same bytes on every box.
- The gradient to the layer input moves by at most 4.72e-3 (bar 1e-2), and the loss over eight steps by at most
  0.0060 (bar 0.01).
- By the amendments, a pull request proposing `tokens` as the default may now say the reading holds on Blackwell
  (two machines), Hopper and Ada. This one changes no default and no code.
- One model at bf16 and one fixture. The step's peak and time were recorded with no bar and are not a claim.

`bench/htg/RESULTS-htg.md` now reads all four boxes, with one table side by side. The receipts are in
`bench/htg/receipts/`, with one claims-register row per box and the `docs/STATUS.md` line.
