### HTG on three more families (#2191): the forward and adapter gradients byte-equal everywhere; Mixtral's eight-step loss FALSIFIED (receipts, Amendments 7 and 10 to 15 with their kit, and seven claim rows; no code)

- `registration/htg-a15` merges whole: Amendments 7 and 10 to 15, Amendment 7's family kit (`bench/htg/htg_family.py`,
  `bench/htg/family-*/`, the harness and its tests) and Amendment 13's model-download fix reach `main` byte-identical
  to that branch's head, `75845a89`.
- `bench/htg/RESULTS-htg-families.md` reads eleven boxes on OLMoE-1B-7B-0924-Instruct, Mixtral-8x7B-Instruct-v0.1 and
  Qwen3.6-35B-A3B, each alone. On every box P1 to P4 read HELD: the layer's output and its adapter gradients are the
  same bytes with `E4B_HYBRID_TRAIN_GATHER=tokens`, the input gradient moves by at most 4.85e-3, and one layer-0
  forward allocates 31.52 to 256.44 MiB less, above each family's bar.
- P5, the eight-step loss: HELD for OLMoE at 4,096 tokens on an RTX 5090 and an L40S and for Qwen3.6 at 4,096 on an
  H100 NVL; FALSIFIED for Mixtral on all four boxes (0.0430 on an L40S, the same bytes on two hosts, and 0.3844 on an
  H100 NVL at 1,024 tokens; 0.0137 on an H100 NVL at 4,096; bar 0.01), published at full volume, so the default flip
  must name Mixtral; UNTESTED for OLMoE and Qwen3.6 at 1,024 tokens; VOID for Qwen3.6 at 4,096 on an L40S, where the
  step does not fit.
- The kit initialises adapters with a CUDA random fill whose values depend on the card's multiprocessor count, so
  boxes on different card models start from different adapters: no number is compared across cards.
- Four boxes read nothing (two pre-flight refusals, two download failures before Amendment 13's fix) and are recorded
  with their receipts. Every box-written `htg_verdict.json` is reproduced byte for byte by the reducer from the
  committed receipts and the staged `htg_family.env`. Seven claims-register rows and a `docs/STATUS.md` paragraph.
