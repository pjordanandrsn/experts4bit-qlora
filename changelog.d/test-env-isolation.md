### Tests: four tests that leaked `os.environ` variables now restore them, and the DSK box smoke test starts from fresh checkpoint counters (main's full suite was red at 2dfb396a)

- **`tests/test_dsk_box_smoke.py` restores the whole environment after the box runs.** `tests/test_dsk_box_smoke.py`
  runs the DSK box in-process, and the box sets `E4B_DOWN_SKIP` in `os.environ` itself. `monkeypatch.delenv` of an
  absent variable records nothing, so the box's last value (`1`) reached every later test.
  `tests/test_route_plan_reuse.py`'s flag-off test then saw `engines/down_skip.py`'s wrapper where it expected the
  function itself.
- **The same fixture zeroes `ckpt_offload.CKPT_OFFLOAD_STATS` for the box's run** and puts the old counters back
  afterwards. On a box the process is fresh. In the suite the counter held every earlier test's checkpointed layers
  (251 on main), and the reducer requires exactly the tiny model's 2.
- **`tests/test_route_plan_reuse.py` clears `E4B_DOWN_SKIP`** along with the other variables its autouse fixture clears.
- **Three more tests no longer leak variables.** A per-test `os.environ` recorder run over the full suite at 2dfb396a
  found them, all with the same absent-variable `delenv` pattern. Each now calls `setenv` before `delenv`, so
  monkeypatch records the absence and removes the variable afterwards.
  - `tests/test_load_sync_debug.py` leaked `CUDA_LAUNCH_BLOCKING=1`.
  - `tests/test_train_determinism.py`'s autouse `_clean` let `E4B_TRAIN_DET_GATHER=1` through.
  - `tests/test_tc1_arm.py` leaked the three `UNSLOTH_MOE_*` knobs.
- **No suite-wide environment fixture was added.** `tests/conftest.py` is sha256-pinned by the registered P229, P232 and
  P233 kits. Both failures appear only in the full suite's order: the fast path runs only the tests a change selects,
  and never ran these files together. Nothing under `experts4bit_qlora/` or `bench/` changes.
