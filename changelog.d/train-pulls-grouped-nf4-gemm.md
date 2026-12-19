### `[train]` installs grouped-nf4-gemm, so training gets the backward index cache

`pip install "experts4bit-qlora[train]"` now also installs `grouped-nf4-gemm>=0.43.0`, the same floor as `[fast]`.
The backward index cache (`engines/index_cache.py`, `E4B_BACKWARD_INDEX_CACHE`) keeps a layer-major step's routing
indices in grouped-nf4-gemm's upload memo; with only `[train]` installed the package was absent, so the cache could not
engage (and with #2310 making it the default for an offloaded `layer_major_step`, the step would warn and run without it).

- grouped-nf4-gemm ships one pure-Python wheel (`py3-none-any`) with no compiled extension; its `triton` dependency is
  marked Linux-only, so `[train]` still installs on macOS. On a Linux install with a CPU-only torch it adds `triton`.
- grouped-nf4-gemm requires `torch>=2.8.0.dev0` (dev and nightly builds accepted). `[train]` already raised torch past
  the base package's 2.2 through `accelerate`; an environment holding torch 2.6 or 2.7 will now have it upgraded. Install
  a CUDA torch at 2.8 or newer first to keep the build you chose.
- `tests/test_check_system_manifest_pin.py` fails if `[train]`'s grouped-nf4-gemm floor differs from `[fast]`'s.
