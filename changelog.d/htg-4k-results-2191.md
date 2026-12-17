### HTG at 4,096 tokens (#2191): P1 to P5 HELD on an H100 NVL and an L40S; P5 VOID on an RTX 5090, where the step does not fit (receipts, two amendments and three claim rows; no code)

Five boxes of lane HTG read `bench/htg/HTG-PREREG.md`'s predictions at Amendment 5's fixture, 4,096 random token ids,
where P4's bar is 224 MiB. Each box was registered by an amendment pushed on a protected branch before it started, and
each is read alone.

- On the code with #2207's CPU fix: `htg4k-h100nvl-2` (Amendment 6) and `htg4k-l40s-1` (Amendment 8) read P1 to P5
  all HELD. One layer-0 forward allocates 257.00 and 256.53 MiB less with `E4B_HYBRID_TRAIN_GATHER=tokens`, the output
  and adapter gradients are the same bytes, the input gradient moves by at most 4.76e-3 (bar 1e-2) and the loss over
  eight steps by at most 0.0023 (bar 0.01).
- `htg4k-5090-2` (Amendment 9) read P1 to P4 HELD (255.01 MiB less) and P5 VOID: eight training steps at this fixture
  run out of the RTX 5090's 32 GB in both arms, as the amendment allowed for.
- On the code before #2207, Amendment 5's two boxes stopped placement B at the native CPU kernels' 512-group cap
  (#2203). `htg4k-h100nvl-1` reads P4 and P5 HELD and P1 to P3 VOID; `htg4k-5090-1` ran out of its wallclock on a slow
  host, and its receipts, reduced here, read P4 HELD and P1 to P3 and P5 VOID.
- By the amendments, a pull request proposing `tokens` as the default may say the reading holds at 4,096 tokens on
  Hopper and Ada. Blackwell is not added. This one changes no default and no code.
- `bench/htg/HTG-PREREG-AMENDMENT-8.md` and `-9.md` reach `main` byte-identical to the commits their boxes installed.

`bench/htg/RESULTS-htg-4k.md` reads the five boxes, with one table side by side. The receipts are in
`bench/htg/receipts/htg4k-*/`, each with the launcher's `registration.json`; the reducer reproduces every box-written
`htg_verdict.json` byte for byte. Three claims-register rows and the `docs/STATUS.md` paragraph.
