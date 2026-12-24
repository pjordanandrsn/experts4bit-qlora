### `bench/common/fetch_pace.py`: a box script can give up a download that is too slow to finish (bench only)

`can_finish(done, total, spent_s, left_s)` judges by the average since the download began. Its test replays a real download that
crawled twice and still finished in time. No existing lane's kit changes.
