### Tests: every test ends with `os.environ` as it began, and the DSK box smoke test starts from fresh checkpoint counters (main's full suite was red at 2dfb396a)

- **`tests/conftest.py` has a new autouse fixture, `_restore_environ`.** It snapshots `os.environ` before each test and
  puts it back afterwards. `monkeypatch` restores only what it set itself, and `monkeypatch.delenv` of an absent
  variable records nothing. The DSK box, run in-process by `tests/test_dsk_box_smoke.py`, sets `E4B_DOWN_SKIP` in
  `os.environ` itself, and its last value (`1`) reached every later test. `tests/test_route_plan_reuse.py`'s flag-off
  test then saw `engines/down_skip.py`'s wrapper where it expected the function itself.
- **`tests/test_dsk_box_smoke.py` restores the environment itself as well**, and it zeroes
  `ckpt_offload.CKPT_OFFLOAD_STATS` for the box's run, then puts the old counters back. On a box the process is fresh.
  In the suite the counter held every earlier test's checkpointed layers (251 on main), and the reducer requires
  exactly the tiny model's 2.
- **`tests/test_route_plan_reuse.py` clears `E4B_DOWN_SKIP`** with the other variables its autouse fixture clears.
- Both failures appear only in the full suite's order. The fast path, which runs only the tests a change selects,
  never ran these files together. Nothing under `experts4bit_qlora/` or `bench/` changes.
