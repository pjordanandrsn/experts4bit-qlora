### RLG's box rehearsals run its kit against the fused forward it registered (tests only; #2211)

Lane RLG's kit refuses a fused forward whose source lacks the registration's lines, such as
`order = torch.argsort(flat, stable=True)`. Its box installed its pinned commit. #2248 moved the dispatch plan out of
`fused_experts_train_forward`, so `tests/test_rlg_measure_smoke.py`'s box rehearsals stopped at the tripwire (exit 9)
on `main`. CI never saw it: those tests run only with the box's bitsandbytes 0.50.2, and CI has 0.51.0. #2248's fix
covered RLG's citation test only.

- `tests/rlg_registered.py` builds the rehearsal's package with `engines/fast.py` as the registered file. That is git
  blob `2aed6612…`, the copy #2248 already keeps in `tests/fixtures/rlg/` and checks.
- The sandbox's Python puts that package first. It sits beside the sandbox, as a box's install sits outside `/root`.

The kit, its registration, its receipts and the shipped engine are unchanged. This follows MNULL's fix (#2250).
