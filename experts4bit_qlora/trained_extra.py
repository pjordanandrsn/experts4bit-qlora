# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""What a training run changed besides its LoRA tensors, in a file beside the adapter file.

``adapter_<tag>.pt`` holds LoRA tensors: the server and other tools read it that way. A run that also trained something else
(``TRAIN_ROUTER=1``: the router weights) writes those tensors to ``adapter_<tag>.extra.pt``. The adapter was trained, and its
held-out loss measured, with both, so its file then holds one more entry, ``trained_extra_sha256``: the digest of exactly those
tensors. An adapter whose extra file is missing, or is another run's, is refused; a tool that knows only LoRA tensors meets a
name the model does not have.

A file with attention LoRA alone fits a base of any number of experts, so it holds ``base_experts_per_layer`` as well: the
experts per layer of the model it was trained on. Expert LoRA and a router show that number in their shapes and need no entry.
"""
import hashlib
import os

import torch

from .expert_count import base_experts_entry, refuse_adapter_count

EXTRA_KEY = "trained_extra_sha256"


def extra_path(adapter_path):
    """``out/adapter_best.pt`` -> ``out/adapter_best.extra.pt``."""
    root, ext = os.path.splitext(os.fspath(adapter_path))
    return f"{root}.extra{ext}"


def find_extra(adapter_path):
    """The extra file beside ``adapter_path``, or beside the file it links to; None when there is none."""
    for path in (adapter_path, os.path.realpath(adapter_path)):
        if os.path.exists(extra_path(path)):
            return extra_path(path)
    return None


def _digest(tensors):
    """SHA-256 over every tensor's name, dtype, shape and bytes, in name order, as a uint8 tensor."""
    h = hashlib.sha256()
    for n in sorted(tensors):
        t = tensors[n].detach().cpu().contiguous()
        h.update(repr((n, str(t.dtype), tuple(t.shape))).encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy())
    return torch.tensor(list(h.digest()), dtype=torch.uint8)


def save_adapter_files(model, lora, path):
    """Write ``lora`` to ``path`` and every other trainable parameter to its extra file; returns how many tensors. Frozen
    weights are never written. A run with nothing extra writes no extra file and removes the one an earlier run left
    at this path. The extra file is written first, so a crash in between leaves a pair that is refused."""
    extra = {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad and n not in lora}
    beside = extra_path(path)
    if extra:
        torch.save(extra, beside)
    elif os.path.exists(beside):
        os.remove(beside)
    entries = {**({EXTRA_KEY: _digest(extra)} if extra else {}), **base_experts_entry(model, lora, extra)}
    torch.save({**lora, **entries} if entries else lora, path)
    return len(lora) + len(extra)


def read_adapter(adapter_path, map_location="cpu", *, model=None):
    """``(lora, extra)`` of a saved adapter; ``extra`` is empty for one that holds LoRA only. A missing extra file, or one of
    another save, raises, and so does an adapter whose base had another number of experts than ``model``. Without ``model``
    that is not checked, and an entry that says so stays in ``lora``."""
    lora, extra = _read(adapter_path, map_location)
    if model is not None:
        refuse_adapter_count(model, lora, f"adapter {adapter_path}", extra)
    return lora, extra


def _read(adapter_path, map_location):
    lora = torch.load(adapter_path, map_location=map_location, weights_only=True)
    want, beside = lora.pop(EXTRA_KEY, None), find_extra(adapter_path)
    if want is None and beside is None:
        return lora, {}
    if beside is None:
        raise RuntimeError(f"{adapter_path} was trained together with other weights (its router), and "
                           f"{extra_path(adapter_path)}, which holds them, is missing")
    extra = torch.load(beside, map_location=map_location, weights_only=True)
    if want is None or not torch.equal(want.cpu(), _digest(extra)):
        raise RuntimeError(f"{beside} does not belong to {adapter_path}: the two files are from different saves")
    return lora, extra


def load_extra(model, extra):
    """Copy ``extra`` into ``model``; a name or a shape the model does not have raises before anything is written."""
    params = dict(model.named_parameters())
    bad = [n for n, t in extra.items() if n not in params or params[n].shape != t.shape]
    if bad:
        raise RuntimeError(f"{len(bad)} weights trained besides LoRA do not match the model (first: {bad[0]}) -- check MODEL "
                           "against the training run")
    with torch.no_grad():
        for n, t in extra.items():
            params[n].copy_(t)
