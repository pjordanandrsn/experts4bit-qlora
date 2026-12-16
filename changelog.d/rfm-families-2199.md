### RFM Amendment 4 and its kit: the same route-flip reading on OLMoE, Mixtral and Qwen3.6 (bench only; #2199)

- `bench/rfm/RFM-PREREG-AMENDMENT-4.md` registers three boxes, `rfm-olmoe-5090-1`, `rfm-qwen36-5090-1` and
  `rfm-mixtral-l40s-1`, before any starts. Each router picks its top-k from the fp32 softmax of its bf16 logits with no
  bias or correction, so the registration's margin `l(k) - l(k+1)` applies and no family is refused. P1's and P2's layer
  ranges and the two local passes are re-expressed for 16, 32 and 40 layers; P1(b) keeps its four layers of slack (10 of
  14, 26 of 30, 34 of 38). No bar moves.
- `bench/rfm/rfm_family.py` is the one family table and its parser. A staged `rfm_family.env` (`RFM_FAMILY=<name>`,
  nothing else; a bad file is refused before the install) makes `rfm_run.sh`, `rfm_measure.py` and `rfm_reduce.py` read the
  family's model, revision, layer count, router and disk floor from it, and its receipts carry the family and the process's
  memory peak. Without the file the kit runs Qwen3-30B-A3B as before: its reducer rewrites each of the four earlier boxes'
  verdicts byte for byte.
- A family box's download installs `brotli>=1.2.0`, checks that httpx2 decodes a `br` body before the fetch, and fetches
  in up to 3 attempts under the one 60-minute alarm: two of HTG's Mixtral downloads died in the image's older Brotli. The
  registration's box fetches as before.
- `bench/rfm/family-{olmoe,mixtral,qwen36}/` hold each family's staged env file and manifest template.
- `tests/test_rfm_reduce.py` and `tests/test_rfm_measure_smoke.py` cover each family on synthetic receipts and in a CPU
  rehearsal of the whole box script with transformers' own OLMoE, Mixtral and Qwen3.6 classes.
