### MNULL's tests run its kit against the gather code it registered (tests only; #2238)

Lane MNULL's kit refuses any `engines/hybrid_train.py` but the registration's bytes, and its box installed its launch
commit. When #2205 made `tokens` the default gather it rewrote that file, so MNULL's own tests, which ran the kit
against the shipped file, failed on `main` (29 tests in `tests/test_mnull_null.py`, `tests/test_mnull_sources.py` and
`tests/test_mnull_steps_smoke.py`). Each PR had passed CI alone, because #2205's run started before MNULL merged.

- `tests/fixtures/mnull/hybrid_train.py.ce918a13` keeps the registered file byte for byte: git blob
  `ce918a13a4edd7d627d706fd3bfc0ba0d12753ea` (the one MNULL-PREREG.md names), sha256 `bbef01de…` (the kit's pin).
- `tests/mnull_registered.py` loads it as `experts4bit_qlora.engines.hybrid_train` for one test at a time
  (`monkeypatch`), and builds the box rehearsal's package: the shipped one with that file in `engines/`.
- The three test files use it; `test_mnull_sources.py` also checks the kept file is the blob the registration names.

The kit, the registration, the receipts and the shipped engine are unchanged, and no other test sees the registered
module.
