# SB Amendment 1 (2026-12-16): a pilot needs its controls; the registered run module; the merge of per-adapter runs

Amends [`SHARED-BASIS-PREREG.md`](SHARED-BASIS-PREREG.md) (registered at `a7c24e7f`). Written after a second independent
review pass, and before any output of the Level 2 read was looked at.

**When, exactly.** The five per-adapter `run`s of Level 2 were started with the registered code (`530edd47`) before this
amendment was written. None of their outputs, logs or verdicts was opened before this amendment was pushed. The amendment
changes only the reducer and the command line, never the per-cell evaluation, so those runs are unaffected: their per-adapter
outputs are the reading's inputs, and the amended `reduce` is applied to them.

No statistic, null, seed, threshold, bar or prediction changes.

## A1. A pilot needs P4 and P5 HELD

Rule 2 (PILOT) also requires **P4 HELD and P5 HELD**. As registered, only a FALSIFIED P4 or P5 withheld a pilot (rule 1), so a
missing reproducibility control (S4x absent: P5 VOID) or an untested P4 left PILOT open. Rule 5's wording already sent those
cases to NONE; the rule now says so. Rules 1 and 3 to 5 are unchanged, and a case that fails only this condition falls to
rule 3 or a later rule.

## A2. The registered run module, and what a reading is

- The code that may produce a reading's per-adapter outputs is `bench/shared-basis/sb_analyze.py` at `530edd47`, sha256
  `db4ab753478e3b2dd20c38db04c84e581723c845bcbce02b60cfffa27f4f9ece` (`RUN_MODULES`). Each output records the sha256 of the
  module that wrote it. A later change to the evaluation code joins `RUN_MODULES` only by amendment, with its own Level 1 pass.
- **A reading** (`is_reading`, reported as `reading` in `verdicts.json`): the five registered adapters, each run by a module in
  `RUN_MODULES` with `--synthetic` off, at the registered draws (200, 50 and 20), all under one torch version and one CPU
  capability.
- This amended file differs from `530edd47` only in `outcome`, `reduce`, the new `is_reading`, `main` and the `RUN_MODULES`
  constant (`git diff 530edd47 -- bench/shared-basis/sb_analyze.py`). Its Level 1 pass covers the evaluation functions, which
  are textually unchanged.

## A3. One process per adapter, then one `reduce`

Each per-adapter `run` writes into its own empty directory. The reading is `reduce --out <dir>` over a directory holding the
five per-adapter JSON outputs; the `verdicts.json` a single-adapter `run` writes beside its own output is not a reading (its
`reading` is false). `reduce` refuses a directory that does not exist. `run` refuses a fixture name given twice and an
`--init` name that is not one of its fixtures.

## A4. Level 1 additions

- **L1-h′:** with S4x absent (P5 VOID), and with P4 UNTESTED, no side is PILOT; a missing primary makes P3 VOID; PILOT needs
  both primaries USABLE (one weak primary gives SHARED_NOT_LICENSED), and NULL_RESULT needs both primaries NOT_DETECTED (one
  mixed primary gives NONE).
- **L1-f′:** four heavy experts sharing one subspace beside sixteen light random ones are DETECTED with (b)'s `F(2r)` above
  0.5, but the median per-expert capture is below 0.5, so the cell is not USABLE.
- **L1-l:** `is_reading` is true for five registered outputs from a registered module under one environment, and false when
  one output's module differs, when all five share an unregistered module, when the torch versions differ, when the draws
  differ, or when an adapter is missing.
- **L1-m:** a non-finite value in one layer's `down_lora_B` VOIDs every side of that layer, the ΔA sides included, and leaves
  the init match and the other layers alone.
- **Mutants added** (each caught): USABLE without the median capture; PILOT on any primary; NULL_RESULT on any primary;
  PILOT without its controls; the reading ignores the run module; the reading allows mixed environments; a non-finite layer
  keeps its ΔA sides. The independent-run mutant is now applied to `outcome` itself (its `indep == HELD` term removed), not
  to `side_verdict`. Mutants that change a line are applied to the shipped source text, which must contain the line exactly
  once. 27 mutants in all.
- Not given a dedicated test: the power check's boundary (it passes on more than half of its draws, `2 · hits > draws`).

## A5. Corrections to the registered text

- "The null for P5's comparison is drawn with the same seeds for both adapters of a pair, so null noise cannot by itself make
  them disagree" overstates. (b)'s null and the power check use each adapter's own `σ`, so shared seeds **reduce** the null
  noise between a pair; they do not remove it.
- The torch pin of S3x's trainer (2.8.0+cu128) is at `bench/p224/p224_run.sh` lines 87-89. Lines 210-215 are the Loggetta
  training command.
- A non-finite value in any `A` tensor fails the init match for the whole adapter: the acceptance needs every tensor's
  correlation. P3 is then UNTESTED for that adapter, not only that layer VOID. This is the code's behaviour, and the
  conservative one.
