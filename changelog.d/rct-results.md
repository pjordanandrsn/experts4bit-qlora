### RCT results: trained on SQL, the frozen 128-expert cut did not meet the registered bar (STOP_SQL, bench only)

With SAPI's recipe the half-size Qwen3.6-35B-A3B answers 563 of 800 SQL items against the whole model's 588, inside the bar for the score. Its
held-out loss fell 80% as far, and 90% was required. The API task was not run. The cut started from a lower loss, which the bar did not allow
for, and its training broke down once and recovered. See `bench/rct/RESULTS-rct.md`.
