### RLG Amendment 4 and its kit: the routing-locked gradient gate on OLMoE, Mixtral and Qwen3.6 (bench and tests only; #2211)

- `bench/rlg/RLG-PREREG-AMENDMENT-4.md` registers three boxes, `rlg-olmoe-5090-1`, `rlg-mixtral-l40s-1` and
  `rlg-qwen36-l40s-1`, before any starts, at RFM Amendment 4's pins. The rule, the bar (k = 2), the fixture text, the adapters
  and the deterministic start-up do not move; the counts follow the depth (113 / 112, 225 / 224 and 281 / 280 gated
  statistics end to end and in the replay). Variant A's leaf keeps each stock router's own dtype, read by a probe of the
  loaded routers (fp32 on Mixtral, bf16 elsewhere), and Variant B follows each router's own arithmetic. On Qwen3.6 only the 40
  MoE routers are locked, and the local replay is read at the routed experts' own boundary, so it still equals the reference's
  step byte for byte. Mixtral's unrouted-slice check is declared vacuous and not evidence in advance; an empty envelope stays
  VOID (none in 1,575 statistics on CPU rehearsals).
- `bench/rlg/rlg_family.py` is the one family table and its parser. A staged `rlg_family.env` (`RLG_FAMILY=<name>`, nothing
  else; a bad file is refused before the install) makes `rlg_run.sh`, `rlg_measure.py` and `rlg_reduce.py` read the family's
  model, revision, counts, router and block lines, routing-weight dtype, disk floor and per-process bound from it, and its
  receipts carry a family block. Without the file the kit is the registration's: its reducer rewrites the two Qwen3-30B-A3B
  boxes' verdicts byte for byte, and a CPU rehearsal before and after the change writes identical receipts.
- `bench/rlg/family-{olmoe,mixtral,qwen36}/` hold each family's staged env file and manifest template;
  `bench/rlg/preflight/` is the GPU pre-flight kit (a tiny stand-in per family with the real tensor names and tokenizer,
  and a box script that runs every process on it and checks what the family's box needs).
- `tests/test_rlg_reduce.py`, `tests/test_rlg_measure_smoke.py` and `tests/test_rlg_preflight.py` cover each family on
  synthetic receipts, in a CPU rehearsal of the whole box script with transformers' own OLMoE, Mixtral and Qwen3.6 classes
  (a LoRA-scaling mutant included), and through the pre-flight kit with the real loader on a CPU.
