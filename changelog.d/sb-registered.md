### SB registered: do trained per-expert LoRA adapters share a low-dimensional subspace across experts? (bench and prereg only)

- `bench/shared-basis/SHARED-BASIS-PREREG.md` registers, before any adapter value is read, a CPU read of five existing OLMoE
  expert adapters (D0's fixture pair, its second run, and an independent run): whether the experts' `A` row spaces and `B`
  column spaces overlap more than independent random subspaces, with the statistics, the seeded nulls, a power check, six
  predictions and what each outcome licenses.
- A shared-basis pilot or a training run is not authorized here; the issue number is not yet assigned.
