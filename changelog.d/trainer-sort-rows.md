### Training: how many rows are sorted by length at a time can be set (`SORT_ROWS`, 64 by default)

The trainer sorts its rows by length, 64 at a time, before it cuts them into micro-batches. Each lot begins with its shortest rows, right behind the
longest of the lot before, and a micro-batch across that border is mostly padding. On alpaca with `TOKEN_BUDGET=4096` half of all positions are padding.
`SORT_ROWS=256` leaves 23 %, and 4,000 rows need 103 micro-batches in place of 161. With the same `GRAD_ACCUM` a pass then has fewer steps. On one
RTX 5090, with the three switches above on in both, one pass took 17 % less time, and in six seeds it ended at a held-out loss that was no higher. Both had arrived
from about 3,000 rows on. After the first 500 rows the loss was 10 % higher, so this doesn't say that a training learns as much from each row
(`bench/dnm/RESULTS-dnm.md`). The three switches and `SORT_ROWS=256` together took 56 % less time than today's settings, 108 s in place of 247. A resumed run refuses another value, because its place in the data depends on it.
