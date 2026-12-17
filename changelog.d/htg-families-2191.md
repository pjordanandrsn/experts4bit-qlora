### HTG Amendment 7 and its kit: the same reading on OLMoE, Mixtral and Qwen3.6 (bench only; #2191)

- `bench/htg/HTG-PREREG-AMENDMENT-7.md` registers six boxes, a 1,024-token and a 4,096-token one for each of
  OLMoE-1B-7B-0924-Instruct, Mixtral-8x7B-Instruct-v0.1 and Qwen3.6-35B-A3B, before any starts; gpt-oss is a refusal
  row. P4's bar is 7/8 of each family's copy at each fixture; no other bar moves.
- `bench/htg/htg_family.py` is the one family table and its parser. A staged `htg_family.env` (`HTG_FAMILY=<name>`,
  nothing else; a bad file is refused before the install) makes `htg_run.sh`, `htg_measure.py` and `htg_reduce.py`
  read the family's model, revision, bake arguments, disk floor, module count, placement-B hash and P4 bar from it, and
  its receipts carry the family. Without the file the kit runs Qwen3-30B-A3B as before.
- `bench/htg/family-{olmoe,mixtral,qwen36}/` hold each family's placement B, staged env file and manifest templates.
