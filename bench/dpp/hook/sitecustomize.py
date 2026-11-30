"""dpp probe hook for e4b's ``serve_paged`` (explore, never a reading). Loaded as ``sitecustomize`` by the server when this
directory is on PYTHONPATH; inert unless ``DPP_COUNTERS_OUT`` names a file. Same form as ``bench/pgx/hook_e4b``.

Once ``experts4bit_qlora.engines.hybrid`` imports, it wraps ``_HybridTier``:

- **the counters** (always, when on): per layer call, by phase (decode = at most ``DPP_MAX_DECODE_ROWS`` token rows,
  default 4): ``routed`` (every routed slot), ``nonvram`` (rows the tier sent off the VRAM stack), ``dram_cpu_rows`` (rows
  computed in place on the host, ``_dram_contrib``), ``dram_gpu_rows`` and ``dram_gpu_unique`` (rows and distinct experts
  sent to the GPU from the DRAM stacks, ``_dram_on_gpu``), ``calls`` (layer calls). Counts are ``numel()`` of indexes the
  methods already hold; ``dram_gpu_unique`` reads the flat ids of those rows on the host, as ``_dram_on_gpu`` itself does.
  A daemon thread appends the cumulative counters with a wall epoch ``t`` to the file once a second.
- **the decode toggle** (``DPP_FORCE_GPU_DECODE=1`` only): ``prefill_gpu_only`` ignores its argument and holds the GPU
  route on. The served runner calls it with True before each prefill and False before each decode
  (``paged_runner._mode``), so prefill is unchanged and decode's DRAM rows take ``_dram_on_gpu``.

Fails loud: if on and a wrapped method is missing, it raises at import.
"""
import os

_OUT = os.environ.get("DPP_COUNTERS_OUT")
if _OUT:
    import importlib.abc
    import importlib.util
    import json
    import sys
    import threading
    import time

    _HYBRID = "experts4bit_qlora.engines.hybrid"
    ROUTES = ("forward", "_cold_contrib", "_dram_contrib", "_dram_on_gpu", "prefill_gpu_only")
    KEYS = ("calls", "routed", "nonvram", "dram_cpu_rows", "dram_gpu_rows", "dram_gpu_unique")

    def _patch(mod):
        cls = getattr(mod, "_HybridTier", None)
        missing = [r for r in ROUTES if cls is None or r not in cls.__dict__]
        if missing:
            raise RuntimeError(f"dpp hook: {_HYBRID}._HybridTier lacks {missing}")
        force = os.environ.get("DPP_FORCE_GPU_DECODE", "0") == "1"
        max_decode = int(os.environ.get("DPP_MAX_DECODE_ROWS", "4"))
        c = {f"{ph}_{k}": 0 for ph in ("decode", "prefill") for k in KEYS}
        c["force_gpu_decode"] = int(force)
        c["mode_calls_false"] = 0                # decode-mode requests the toggle overrode (0 when the toggle is off)
        o = {r: cls.__dict__[r] for r in ROUTES}

        def ph(rows):
            return "decode_" if rows <= max_decode else "prefill_"

        def forward(self, hidden_states, top_k_index, *a, **kw):
            p = ph(hidden_states.shape[0])
            c[p + "calls"] += 1
            c[p + "routed"] += top_k_index.numel()
            return o["forward"](self, hidden_states, top_k_index, *a, **kw)

        def _cold_contrib(self, x, flat, row_token, row_slot, cr, *a, **kw):
            c[ph(x.shape[0]) + "nonvram"] += cr.numel()
            return o["_cold_contrib"](self, x, flat, row_token, row_slot, cr, *a, **kw)

        def _dram_contrib(self, x, flat, row_token, row_slot, dr, *a, **kw):
            c[ph(x.shape[0]) + "dram_cpu_rows"] += dr.numel()
            return o["_dram_contrib"](self, x, flat, row_token, row_slot, dr, *a, **kw)

        def _dram_on_gpu(self, x, flat, row_token, row_slot, dr, *a, **kw):
            p = ph(x.shape[0])
            c[p + "dram_gpu_rows"] += dr.numel()
            c[p + "dram_gpu_unique"] += len(set(flat.index_select(0, dr).tolist()))
            return o["_dram_on_gpu"](self, x, flat, row_token, row_slot, dr, *a, **kw)

        def prefill_gpu_only(self, on=True):
            if force and not on:
                c["mode_calls_false"] += 1
                on = True
            return o["prefill_gpu_only"](self, on)

        for r, fn in (("forward", forward), ("_cold_contrib", _cold_contrib), ("_dram_contrib", _dram_contrib),
                      ("_dram_on_gpu", _dram_on_gpu), ("prefill_gpu_only", prefill_gpu_only)):
            fn.__wrapped__ = o[r]
            fn.__qualname__ = f"dpp_hook.{r}"
            setattr(cls, r, fn)
        mod._dpp_counters = c

        def append():
            with open(_OUT, "a", encoding="utf-8") as f:
                f.write(json.dumps(dict(c, t=time.time())) + "\n")

        def loop():
            while True:
                append()
                time.sleep(float(os.environ.get("DPP_COUNTERS_PERIOD_S", "1")))
        mod._dpp_append = append
        threading.Thread(target=loop, name="dpp-counters", daemon=True).start()

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name != _HYBRID:
                return None
            sys.meta_path.remove(self)
            try:
                spec = importlib.util.find_spec(name)
            finally:
                sys.meta_path.insert(0, self)
            if spec is None or spec.loader is None:
                return None
            orig = spec.loader.exec_module

            def exec_module(module):
                orig(module)
                _patch(module)
            spec.loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _Finder())
