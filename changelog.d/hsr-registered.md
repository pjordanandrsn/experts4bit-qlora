### HSR: the half-size Qwen3.6-35B-A3B against the whole one on SQL, five seeds each (bench only)

RAZOR's published 128-expert checkpoint and the original, trained five times each with SAPI's recipe and scored on 2,304
SQL items no lane has used. Score, stability, speed and memory each have their own bar. SAPI's scorer now adds `median()`
where SQLite was built without it, and the final score is taken under one SQLite version.
