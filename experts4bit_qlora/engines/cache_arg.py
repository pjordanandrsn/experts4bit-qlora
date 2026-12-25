# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""transformers' KV cache as an argument, for the forwards of this package that stand in for transformers' own.

Up to 5.23 a decoder layer hands its attention the cache as ``past_key_values``, from 5.24.0 as ``cache``. A stand-in that knows only
one name lets the other fall into ``**kwargs``: nothing is stored, every new token attends to itself alone, and no error says so.

``cache`` was in use before that, for the paged cache of continuous batching (``generate_batch``). There attention leaves it among its
keywords, and the paged attention function that they go to does the update. So the name alone does not say what to do with it: whether
transformers' own forward has a parameter of that name does."""
from __future__ import annotations

import inspect

_TAKES_CACHE: dict = {}


def takes_cache(cls) -> bool:
    """Whether the forward of transformers' attention class ``cls`` has a parameter named ``cache`` (5.24.0 on)."""
    if cls not in _TAKES_CACHE:
        _TAKES_CACHE[cls] = "cache" in inspect.signature(inspect.unwrap(cls.forward)).parameters
    return _TAKES_CACHE[cls]


def update_cache(mod, past_key_values, kwargs: dict, key_states, value_states) -> tuple:
    """The step of the attention ``mod`` that hands its keys and values to its cache, as this transformers version's own forward does it:
    returns what to attend to. A ``cache`` that forward has no parameter for stays in ``kwargs``, for the attention function; from 5.24.0
    the cache's ``update`` gets ``kwargs`` itself and may write to it. Raises on two caches, and on one under a name no version uses (a
    value with ``get_seq_length`` is a cache), so that the next renaming stops instead of losing it."""
    own = takes_cache(type(mod))
    cache = kwargs.pop("cache", None) if own else None
    if cache is not None and past_key_values is not None:
        raise TypeError(f"fused {type(mod).__name__}: one cache as past_key_values= and another as cache=")
    unknown = [name for name, value in kwargs.items() if name != "cache" and hasattr(value, "get_seq_length")]
    if unknown:
        raise TypeError(f"fused {type(mod).__name__}: a cache came as {unknown[0]}=, a name this release does not know (it knows "
                        "past_key_values= and cache=); this transformers version is newer than the fused attention supports")
    cache = past_key_values if cache is None else cache
    if cache is None:
        return key_states, value_states
    return cache.update(key_states, value_states, mod.layer_idx, **({"kwargs": kwargs} if own else {}))


def pass_cache(past_key_values, kwargs: dict) -> dict:
    """The keywords for a call handed on: ``kwargs``, with ``past_key_values`` only where it was given and then without an empty ``cache``.
    So the callee gets a cache under the caller's own name, and never beside a ``None`` under the other."""
    if past_key_values is None:
        return kwargs
    return {**{k: v for k, v in kwargs.items() if k != "cache" or v is not None}, "past_key_values": past_key_values}


def refuse_paged_batch(kwargs, who: str) -> None:
    """For the package's own caches. From 5.24.0 attention hands a cache's ``update`` its own keywords (``kwargs=``: position ids,
    ``use_cache``, ...). Only the paged cache of continuous batching needs them: they say which rows of a shared store to read and write."""
    paged = [name for name in ("block_table", "read_index", "write_index") if (kwargs or {}).get(name) is not None]
    if paged:
        raise NotImplementedError(f"{who} does not serve transformers' continuous batching (got {', '.join(paged)})")
