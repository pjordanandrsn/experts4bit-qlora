### MCR read: untrained, the 128-expert cut loses on code, and less than 4 points on math (RECOVER, bench only)

In NF4 and untrained, RAZOR's 128-expert cut of Qwen3.6-35B-A3B solves 1,307 of 2,077 LeetCode problems where the original solves
1,584, a loss of 13.3 points, and it runs into the limit of 1,024 new tokens on 18.4% of them against 6.5%. Over 2,551 new code items
the loss is 11.1 points with a lower bound of 9.8, above the 4 points set beforehand. On the shorter code tests it is 1.2 to 3.2
points, and on math 1.6 with an upper bound of 2.7. The registered table allows the proposal of a repair test and no more, and none
was run. `docs/HALF-SIZE-MOE.md` names the loss. See `bench/mcr/RESULTS-mcr.md`.
