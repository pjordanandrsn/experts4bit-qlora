### The benchmark card-clock floor can be read over the timed steps alone

`bench/common/card_clock_timed.py` judges a rented card on the clock samples inside a draw's timed steps, and refuses a card whose power limit is under stock before install. The older check took the median over the whole log. A card slows while it waits, so an arm that finished sooner could fail on a healthy card: in TC1's stored logs that split 7 of 28 boxes, six against e4b and one against Unsloth. Only lanes registered from now on use it. No past verdict or published figure changes, and the package is untouched.
