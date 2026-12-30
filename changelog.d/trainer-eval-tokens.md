### Training: a held-out evaluation can take several rows in one forward (`EVAL_TOKENS`, off by default)

The trainer sent every held-out row through the model alone. `EVAL_TOKENS=4096` puts rows of like length into one forward of at most 4,096 places. Every row still counts
with the mean of its own tokens, so the number is the same up to rounding. Rows for which the card has no room together go one by one. **What it saves on a card is not
measured yet.**
