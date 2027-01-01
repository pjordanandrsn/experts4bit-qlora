### MCR read: untrained, the 128-expert cut loses less than 4 points on math, and code is not settled (UNCLEAR, bench only)

In NF4 and untrained, the original Qwen3.6-35B-A3B answers 975 of 1,050 math items and 551 of 662 code items, and RAZOR's 128-expert
cut 958 and 533. The loss on math is 1.6 points, with an upper bound of 2.7. On code it is 2.7 points with an upper bound of 4.5, above
the 4 points set beforehand, so the reading decides nothing. A first box had left the cut untested. See `bench/mcr/RESULTS-mcr.md`.
