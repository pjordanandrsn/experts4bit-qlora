### BXS registered (#2307): BIX on a slow-CPU host, the gate for making backward prefetch with the backward index cache the default (bench and tests only)

Lane BXS repeats lane BIX (#2303, #2304) unchanged on one RTX 5090 whose host's single-thread CPU loop reads between 12.00
and 22.00, and registers the default decision. No run has happened; none is authorized until #2307 carries an owner line.
- **The registration** (`bench/bxs/BXS-PREREG.md`, committed alone on `registration/bxs` before the kit): BIX's
  questions, bars and checks unchanged; the CPU band and a 60 GiB host RAM floor resting on `rdf-5090-r1`'s and
  `bix-5090-1`'s measured memory; the gate G: the pair becomes the default only if both `moe_group` readings are at least
  1.00 with their self-pairs held and every identity, memory and upload check holds, else it stays opt-in.
