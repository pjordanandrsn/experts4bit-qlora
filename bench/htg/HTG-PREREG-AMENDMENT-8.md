# HTG, Amendment 8 (2026-12-16, before its box starts): the 4,096-token reading on an L40S

A sibling of `HTG-PREREG.md` and its earlier amendments, none of which is edited. No bar moves. (Amendment 7, the other
model families, is being written on its own branch; this one does not depend on it.)

Amendment 6's re-ask read the 4,096-token fixture P1 to P5 HELD on an H100 NVL, on the CPU 512-group fix (#2207, now on
`main`). This amendment registers the same reading on Ada before its box starts:

- `htg4k-l40s-1`: one L40S (sm_89, 48 GB), the 4,096-token fixture (`bench/htg/fixture-4k/htg_fixture.env`),
  Amendment 5's predictions and bars, all ten processes, read on its own.
- **The kit** is Amendment 6's launch commit's kit with `main` merged in: the same `bench/htg/` files and the same
  package, the 512-group fix included.
- **What it licenses.** If it reads P1 to P5 HELD, the 4,096-token reading holds on Hopper and Ada. A FALSIFIED
  prediction is published at full volume and narrows the default flip's stated scope. UNTESTED or VOID licenses
  nothing for Ada at this fixture.
- **Cost.** Worst case 4.10 USD (2.5 h at 1.00 USD/h plus 80 GB at 0.02 USD/GB). The owner line is on #2191.
