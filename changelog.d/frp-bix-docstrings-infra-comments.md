### Docs: the FRP and BIX readings in their modules' docstrings; package comments name no hosting provider or machine

- `engines/fp32_router.py` and `engines/layer_major.py` now say what lane FRP read (#2297): on OLMoE, `moe_group > 1`
  wants the fp32 router option; its step-time cost was not read; on Qwen3-30B-A3B the fp32 router costs held-out loss of
  its own (lane XNF). These are the registered consequence's docstring lines, kept out of #2299 so that pull request
  merged the package exactly as its box installed it.
- `engines/index_cache.py` cites lane BIX (#2303): with `E4B_BACKWARD_PREFETCH=1`, the cache gave 1.16-1.17x at
  `moe_group=1` and about 1.12x at `moe_group=4` on one GPU-bound host; opt-in, no default.
- Four package comments in `loader.py`, `util.py` and `serve.py` no longer name a hosting provider or a machine id.
- Docstrings and comments only: every changed module's syntax tree, docstrings aside, is unchanged.
