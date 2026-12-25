### HSR read: the half-size Qwen3.6-35B-A3B trains on SQL as well as the whole model, within 4.5 points (PASS, bench only)

Five seeds each, 2,304 items: the cut scored 0.6 points above the whole model (one-sided 95 % bounds: 2.1 above, 0.8 below), and no
run's gradients broke down, 0 of 5 for both. It trained 1.16 times as many tokens per second and peaked 10 GB lower. One task, one recipe, one
cut, on a 32 GB card. RCT's STOP_SQL stands. See `bench/hsr/RESULTS-hsr.md`.
