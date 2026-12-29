### Training: how many rows are sorted by length at a time can be set (`SORT_ROWS`, 64 by default)

The trainer sorts its rows by length, 64 at a time, before it cuts them into micro-batches. Each lot begins with its shortest rows, right behind the
longest of the lot before, and a micro-batch across that border is mostly padding. On alpaca with `TOKEN_BUDGET=4096` half of all positions are padding.
`SORT_ROWS=256` leaves 23 %, and 4,000 rows need 103 micro-batches in place of 161. With the same `GRAD_ACCUM` a pass then has fewer steps. **What it
saves on a card, and whether a training learns as much, is not measured yet.** A resumed run refuses another value, because its place in the data depends on it.
