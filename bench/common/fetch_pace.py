"""Can a download still finish in time? For a box script that polls its fetch, so that a throttled host costs cents.

``hf_fetch_watchdog.py`` restarts a fetch that stops; this answers for one that runs, but too slowly. Judge by the average since
the fetch began, never by the last few minutes: lane EAD's box had a host whose address was over the hub's allowance for downloads
without a login. It crawled twice, for about 5 and 9 minutes, and still finished with about 7 to spare
(``tests/test_fetch_pace.py`` replays it). Standard library only.
"""


def can_finish(done, total, spent_s, left_s, grace_s=120.0):
    """False once ``done`` bytes of ``total`` in ``spent_s`` seconds is too slow, on average, for the ``left_s`` seconds that remain.
    The first ``grace_s`` seconds are not judged."""
    if done >= total:
        return True
    if left_s <= 0:
        return False
    return spent_s < grace_s or done / spent_s * left_s >= total - done
