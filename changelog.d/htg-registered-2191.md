### HTG registered (#2191): hybrid training reads the gate_up input from the token rows (bench and prereg only)

- `bench/htg/HTG-PREREG.md` registers, before the change is written, an opt-in path for `enable_hybrid_train` that gathers each
  bus's rows straight from the token rows instead of first copying the layer input to one row per (token, expert).
- It is a memory lane: the forward output is claimed byte-equal, the gradient to the layer input is not, and no default moves.
- No package code changes here. The box run is capped by the owner line on #2191.
