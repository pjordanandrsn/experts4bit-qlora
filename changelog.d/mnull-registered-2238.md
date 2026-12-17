### MNULL registered (#2238): a null perturbation for Mixtral's gather-order loss gap, with its kit (bench and tests only)

- `bench/mnull/MNULL-PREREG.md` registers lane MNULL, which tests whether Mixtral-8x7B's 8-step loss gap between the
  token gather and the expert gather is more than a valid rounding change of the same kind and size makes. It runs
  three arms on FRL part (b)'s kit: A (expert gather), B (token gather) and N. Arm N is the expert gather with the MoE
  input gradient's fold rounded once: the correctly rounded value of the sum that A and B each round in two steps.
- The arms run on one L40S. The worst case is 5.00 USD.
- `MNULL-PREREG-AMENDMENT-1.md`, written before any box, declares the regime: at 1,024 random tokens Mixtral's loss
  falls several times further in 8 steps than the other families' does. It keeps every licence in that regime, and
  adds to P3 the gaps divided by the loss descent, reported with no bar.
- **The kit.**
  - `bench/mnull/mnull_null.py` installs arm N as a two-line text patch of the installed `_train_forward`, and refuses
    any other source. Its shadow counts how far the three roundings lie apart in every backward call.
  - `mnull_measure_steps.py` is FRL's entry point, plus arm N and a hash of every adapter after steps 1 and 2.
  - `mnull_run_steps.sh` is FRL's box script with MNULL's arms.
  - `mnull_reduce.py` reads the gates G1 to G4 and P1 to P3, reusing FRL's step binding.
  - `mnull_manifest_template.json` is the box's manifest.
- **The tests.**
  - `tests/test_mnull_null.py` checks arm N against the shipped training forward in both gather modes, with its mutants.
  - `tests/test_mnull_reduce.py` covers every verdict and the listed reducer mutants.
  - `tests/test_mnull_sources.py` pins the hashes.
  - `tests/test_mnull_steps_smoke.py` rehearses the box script on a CPU.
- No package code changes and no default moves.
