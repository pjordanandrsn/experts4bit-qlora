### MCR: whether the 128-expert cut of Qwen3.6-35B-A3B loses on math and code, untrained (bench only)

The original and RAZOR's published 128-expert cut, in NF4 and untrained, on GSM8K, MATH-500, HumanEval and MBPP, with SAPI's
first SQL and API items read again as a check of the harness. Code answers are run, in a process with limits and with nothing
secret within reach. Amendment 1, after a first box that left the cut untested, gives MATH-500's answers 2,048 new tokens and
reads half of its items. Amendment 2, after a reading that left the code family unclear, reads it again on two tests of items
that no box has read.
