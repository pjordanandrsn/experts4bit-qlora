"""bench/common/fetch_pace.py on a real download that crawled twice and finished, and on ones that cannot."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.common.fetch_pace import can_finish

# Lane EAD's box, 2026-12-23: GB received at each minute of the fetch (interface counters). 71.9 GB had to be in after 2,013 s.
EAD = [0, 6.91, 13.38, 14.74, 15.05, 15.5, 16.08, 17.94, 21.39, 28.1, 35.09, 41.51, 46.71, 49.73, 52.05, 53.88, 54.49, 55.15, 55.9,
       56.78, 58.42, 59.02, 59.7, 60.66, 63.29, 67.53, 73.43]
TOTAL, LIMIT = 71.93, 2013


def stops_at(readings, total=TOTAL, limit=LIMIT):
    """The first minute at which the rule gives the download up, or None."""
    return next((i for i, g in enumerate(readings) if not can_finish(g, total, 60 * i, limit - 60 * i)), None)


def test_a_download_that_crawls_twice_and_finishes_is_never_stopped():
    assert stops_at(EAD) is None
    # The rule it replaces: the pace of the last two minutes would have stopped it in the first crawl.
    recent = [i for i in range(2, len(EAD)) if EAD[i] < TOTAL and (EAD[i] - EAD[i - 2]) / 120 * (LIMIT - 60 * i) < TOTAL - EAD[i]]
    assert recent[0] == 4


def test_the_same_download_is_stopped_when_it_does_not_recover():
    crawl = EAD[:6] + [EAD[5] + 0.45 * i for i in range(1, 28)]
    at = stops_at(crawl)
    assert at is not None and 6 <= at <= 12


def test_a_host_slow_from_the_start_is_stopped_as_soon_as_it_is_judged():
    assert stops_at([0.45 * i for i in range(34)]) == 2


def test_one_that_never_sends_a_byte_is_stopped():
    assert stops_at([0] * 34) == 2


@pytest.mark.parametrize("done, spent, left, ok", [
    (50, 500, 500, True), (49.9, 500, 500, False),          # on average, just enough and just too slow
    (0, 119.9, 10, True), (0, 120, 10, False),              # not judged before the grace
    (0, 0, 10, True), (99, 10, 0, False), (100, 10**6, -5, True)])
def test_the_edges(done, spent, left, ok):
    assert can_finish(done, 100, spent, left) is ok
