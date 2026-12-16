# HTG, Amendment 2 (2026-12-16): the box refuses a grouped-nf4-gemm commit other than the pin

A sibling of `HTG-PREREG.md` and `HTG-PREREG-AMENDMENT-1.md`, neither of which is edited. No bar moves.

`bench/htg/htg_run.sh` now refuses (exit 9, before anything is installed) when `GNF4_SHA` is not Amendment 1's pin
`30adb1bfa76f95f9ce4a4c29734b8f36de907eca`; the check was added after box `htg-5090-1` was launched, so it did not apply to that
box, whose receipts record the commit it ran in their `versions` block.
