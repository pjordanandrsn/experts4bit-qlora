### SAPI: room to train an SQL and an API specialist on Qwen3.6-35B-A3B (bench only)

A first-stage check for stacking two separately trained expert-LoRA adapters. It scores the base model and one rank-2
specialist per task by running the SQL and matching the API calls, and checks a stacked adapter on the fused path.
