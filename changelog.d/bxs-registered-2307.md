### BXS registered (#2307): BIX on a slow-CPU host, the gate for making backward prefetch with the backward index cache the default (bench and tests only)

Lane BXS repeats lane BIX (#2303, #2304) unchanged on one RTX 5090 whose host's single-thread CPU loop reads between 12.00
and 22.00, and registers the default decision. No run has happened; none is authorized until #2307 carries an owner line.
- **The registration** (`bench/bxs/BXS-PREREG.md`, committed alone on `registration/bxs` before the kit): BIX's
  questions, bars and checks unchanged; the CPU band and a 60 GiB host RAM floor resting on `rdf-5090-r1`'s and
  `bix-5090-1`'s measured memory; the gate G: the pair becomes the default only if both `moe_group` readings are at least
  1.00 with their self-pairs held and every identity, memory and upload check holds, else it stays opt-in.
- **The kit** (`bench/bxs/`): `bxs_run.sh` and `bxs_drive.sh` are BIX's by named substitution (the CPU band, the 60 GiB
  floor, the staged files checked against `staged.sha256`, BXS's gate after BIX's reducer); `bxs_gate.py` writes
  `gate.json` from BIX's `verdict.json` and never edits it. BIX's box script and reducer run unchanged.
- **Tests** (`tests/test_bxs_kit.py`): the gate's rule and self-test, BIX's own reading through the gate (DEFAULT_ON),
  the band's edges, the RAM floor, the refusal order, the driver's codes and token refusal, the premise count, and a CPU
  rehearsal through BXS's path (flat staging checked by `sha256sum`, BIX's box script and reducer, the gate: UNTESTED on
  the rehearsal's VOID).
- **Amendment 1** (`bench/bxs/BXS-PREREG-AMENDMENT-1.md`, pushed alone before any box, after an independent review):
  RDF's memory ranges cited in full, and that no P140 step has run on a host below its peak; the cgroup's out-of-memory
  events and the major-fault count recorded around the box script, an `oom_kill` voiding the reading; the CPU loop after
  the run; the gate reads only finite positive numbers, Q1 only as LICENSED, NO_GAIN or SLOWER, and Q1's own
  self-pairs; licence rows for Q1 LICENSED without a default and for a REFUSED_MEMORY verdict; coherent predictions
  (66 / 19 / 15 %); the four additions to BIX's runner named; the cap raised to 3.0 h (4.45 USD a box).
