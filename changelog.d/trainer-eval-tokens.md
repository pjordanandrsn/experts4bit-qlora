### Training: a held-out evaluation can take several rows in one forward (`EVAL_TOKENS`, off by default)

The trainer sent every held-out row through the model alone. `EVAL_TOKENS=4096` puts rows of like length into one forward of at most 4,096 places. Every row still counts
with the mean of its own tokens, so the number is the same up to rounding. Rows for which the card has no room together go one by one. On one
RTX 5090 with all experts on the card a look at 256 rows took 3 s in place of 40, and its loss was 0.01 and 0.19 % higher in two trainings (the bar was 0.3 %). With the
experts in the host's memory 64 rows took 3 s in place of 47, but the loss was up to 0.31 % higher, so it isn't recommended there. The number is the mean of the rows' own
means, and with few rows one very short answer can move it that far (`bench/dnm/RESULTS-dnm.md`).
