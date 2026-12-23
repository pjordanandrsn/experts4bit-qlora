# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""What a training run changed besides its LoRA tensors, in a file beside the adapter file.

``adapter_<tag>.pt`` holds LoRA tensors only: the server rejects any other key, and other tools read it that way. A run that
also trained something else (``TRAIN_ROUTER=1``: the router weights) writes those tensors to ``adapter_<tag>.extra.pt``. The
two files belong together: the adapter was trained, and its held-out loss measured, with both. The extra file names its
adapter by SHA-256, so a pair that does not belong together is refused. The adapter file cannot say that an extra file is
missing: moved alone, it loads as an ordinary LoRA adapter.
"""
import hashlib
import os

import torch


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


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def save_extra(model, saved, adapter_path):
    """Write every trainable parameter whose name is not in ``saved``, for the adapter file already at ``adapter_path``;
    returns how many. Frozen weights are never written. A run with none removes the file an earlier run left at this path,
    which belonged to the adapter just overwritten."""
    path = extra_path(adapter_path)
    extra = {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad and n not in saved}
    if extra:
        torch.save({"adapter_sha256": _sha256(adapter_path), "weights": extra}, path)
    elif os.path.exists(path):
        os.remove(path)
    return len(extra)


def load_extra(model, adapter_path):
    """Copy the extra file of ``adapter_path``, if there is one, into ``model``; returns how many tensors. A file written
    for another adapter raises, and so does a name or a shape the model does not have."""
    path = find_extra(adapter_path)
    if path is None:
        return 0
    doc, params = torch.load(path, map_location="cpu", weights_only=True), dict(model.named_parameters())
    if doc["adapter_sha256"] != _sha256(adapter_path):
        raise RuntimeError(f"{path} was not written with {adapter_path}: the two files are from different saves")
    extra = doc["weights"]
    bad = [n for n, t in extra.items() if n not in params or params[n].shape != t.shape]
    if bad:
        raise RuntimeError(f"{path}: {len(bad)} trained tensors do not match the model (first: {bad[0]}) -- check MODEL "
                           "against the training run")
    with torch.no_grad():
        for n, t in extra.items():
            params[n].copy_(t)
    return len(extra)
