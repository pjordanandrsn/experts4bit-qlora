### SB registered: do trained per-expert LoRA adapters share a low-dimensional subspace across experts? (bench and prereg only)

- `bench/shared-basis/SHARED-BASIS-PREREG.md` registers, before any adapter value is read, a CPU read of five existing OLMoE
  expert adapters (D0's fixture pair, its second run, and an independent run): whether the experts' `A` row spaces and `B`
  column spaces overlap more than independent random subspaces, with the statistics, the seeded nulls, a power check, six
  predictions and what each outcome licenses.
- `bench/shared-basis/sb_analyze.py` is that read (CPU, torch only); `tests/test_sb_analyze.py` is its Level 1: planted
  structure detected, random factors not, the init reconstruction checked against the shipped `ExpertsLoRA`, and its mutants.
- `SHARED-BASIS-PREREG-AMENDMENT-1.md`, written before any output of the read was looked at: a pilot also needs the
  reproducibility control and P4 HELD, the run module that may produce a reading is pinned by sha256, and per-adapter runs
  are merged by one `reduce`. No bar moves.
- `SHARED-BASIS-PREREG-AMENDMENT-2.md` registers a Qwen3-30B-A3B box before it starts: two 1,000-step runs of e4b's hybrid
  training path with fp32 adapters, each saving its init so the learned change to `A` can be read; the read runs on the
  box at pinned bytes. The kit is `sb_run.sh`, `sb_train.py`, `sb_manifest_template.json` and a CPU rehearsal of the
  whole box (`tests/test_sb_box_smoke.py`) that walks every exit code.
- No run is authorized here: a run needs an owner line on the lane's issue (not yet assigned) naming a box class and a
  spend ceiling.
