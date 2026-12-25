# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""transformers' KV cache as an argument, for the forwards of this package that stand in for transformers' own.

Up to 5.23 a decoder layer hands its attention the cache as ``past_key_values``, from 5.24.0 as ``cache``. A stand-in that knows only
one name lets the other fall into ``**kwargs``: nothing is stored, every new token attends to itself alone, and no error says so."""
from __future__ import annotations


def take_cache(past_key_values, kwargs: dict, who: str):
    """The cache ``who`` was called with, under either name; it is removed from ``kwargs``. Raises on two caches, and on one under any
    name but these two (a value with ``get_seq_length`` is a cache), so that the next renaming stops instead of losing it. The
    stand-ins call the cache's ``update`` without their keywords, so a call that needs those there raises too."""
    cache = kwargs.pop("cache", None)
    if cache is not None and past_key_values is not None:
        raise TypeError(f"{who}: one cache as past_key_values= and another as cache=")
    unknown = [name for name, value in kwargs.items() if hasattr(value, "get_seq_length")]
    if unknown:
        raise TypeError(f"{who}: a cache came as {unknown[0]}=, a name this release does not know (it knows past_key_values= and "
                        "cache=); this transformers version is newer than the fused attention supports")
    cache = past_key_values if cache is None else cache
    if cache is not None:
        refuse_paged_batch(kwargs, who)
    return cache


def pass_cache(past_key_values, kwargs: dict) -> dict:
    """The keywords for a call handed on: ``kwargs``, with ``past_key_values`` only where it was given, so the callee gets the cache
    under the caller's own name and never both names."""
    return kwargs if past_key_values is None else {**kwargs, "past_key_values": past_key_values}


def refuse_paged_batch(kwargs, who: str) -> None:
    """From 5.24.0 attention also hands the cache's ``update`` its own keywords (``kwargs=``: position ids, ``use_cache``, ...). Only
    transformers' continuous batching needs a cache to act on them: they say which rows of a shared store to read and write."""
    paged = [name for name in ("block_table", "read_index", "write_index") if (kwargs or {}).get(name) is not None]
    if paged:
        raise NotImplementedError(f"{who} does not serve transformers' continuous batching (got {', '.join(paged)})")
