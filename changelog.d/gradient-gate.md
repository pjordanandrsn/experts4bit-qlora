### A training speed claim needs a gradient check

`bench/common/grad_gate.py` compares one step of a timed training arm with a reference arm: every installed adapter's gradient must be there and be the same bytes, or lie within a tolerance registered before the run. Without a record that passes, a reducer reads the speed as VOID, and `scripts/check_gradient_records.py` refuses the claim row. The rule covers training rows measured from 2026-12-25 on. No earlier claim or package behaviour changes.
