### HTG's box script rehearsed on a CPU (tests and bench only; #2191)

- `tests/test_htg_measure_smoke.py` runs `bench/htg/htg_run.sh` itself in a sandbox, staged and started as `bench/tc1/tc1_drive.sh`
  stages and starts it. Its ten `htg_measure.py` processes are separate processes running the real `main()` over the shipped
  `enable_hybrid_train` and `_train_forward`, on a tiny `Qwen3MoeForCausalLM` with the real 48 layers, 128 experts and top-8;
  the script's own call of `htg_reduce.py` reads the receipts they wrote.
- Stood in for: the streaming loader, the tier, the kernels (dense matrices behind their signatures), the tokenizer and CUDA,
  and on the script's side `pip`, the fetch and the bake. The memory figures come from a table, so P4's path is exercised and
  P4 is not measured.
- Short rehearsals walk the script's other exits: placement B's capture failing (11, and only placement B's cells VOID), the
  first capture failing (32), the bake failing (31), the fetch failing (10), a box under the disk floor (13) and a
  `GNF4_SHA` that is not the pin (9).
- `bench/htg/htg_run.sh` refuses (9, before anything is installed) a `GNF4_SHA` that is not Amendment 1's pin:
  `bench/tc1/tc1_drive.sh` fills an unset one with its own default, and the tripwire only compares the installed commit with
  the variable. `bench/htg/HTG-PREREG-AMENDMENT-2.md` records it, and that it did not apply to the box already launched.
- `bench/htg/htg_measure.py` builds its argument parser in `_parser()`, so the test reads each `proc` line of the script through
  it. No behaviour changes.
- `htg_run.sh`'s `finish` removes the arena's directory, so every exit does. Before, the three exits after the bake each removed
  it themselves and the earlier ones left the empty directory.
- It takes about two minutes: ten interpreter starts and the 36 training steps the registration asks of M4.
