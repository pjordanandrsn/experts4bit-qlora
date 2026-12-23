# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""One file from which an interrupted ``python -m experts4bit_qlora.train`` run goes on where it stood.

``SAVE_EVERY=N`` writes ``OUT/resume.pt`` after every N completed optimizer steps (and after the evaluation due at that step);
``RESUME_FROM=<path>`` continues from such a file with the same settings. It is a training snapshot, not an adapter: it holds
every trained tensor, the optimizer, the schedule, the random states, the place in the data, the token budget in force and the
best adapter so far, and not the frozen base, which is loaded and quantized again.

What must match is compared field by field and named when it differs: the settings, the training and evaluation rows, and the
name, shape and dtype of every trained tensor in the optimizer's own order (PyTorch keys optimizer state by position alone, so
two swapped tensors of one shape would load without an error). The base is checked by its config, by its revision where the
model came from the Hub, and by the held-out loss before training, which a fresh adapter leaves to the base alone.

On one machine with deterministic kernels a resumed run is bit for bit the uninterrupted one. On CUDA it is as close as two
runs of the same command are.
"""
import hashlib
import json
import os

import torch

SCHEMA = "e4b-train-resume/1"
MAX_BASE_DRIFT = 0.005      # held-out loss of the untrained model, then and now: same base, possibly another card


def rows_digest(*datasets):
    h = hashlib.sha256()
    for data in datasets:
        for r in data:
            h.update(json.dumps([list(r["input_ids"]), list(r["labels"])]).encode())
        h.update(b"|")
    return h.hexdigest()


def trained(model, opt):
    """``[(name, parameter)]`` in the optimizer's order."""
    names = {id(p): n for n, p in model.named_parameters()}
    return [(names[id(p)], p) for g in opt.param_groups for p in g["params"]]


def identity(model, opt, settings, data, eval_data):
    """Everything that must be equal for a snapshot to continue this run."""
    config = model.config.to_dict() if hasattr(model.config, "to_dict") else dict(vars(model.config))
    config = {k: v for k, v in config.items() if k not in ("_name_or_path", "transformers_version", "use_cache")}
    return {
        **{f"setting {k}": v for k, v in settings.items()},
        "base config": hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest(),
        "base revision": getattr(model.config, "_commit_hash", None),
        "data": rows_digest(data, eval_data),
        "trained tensors": [[n, list(p.shape), str(p.dtype)] for n, p in trained(model, opt)],
    }


def _files(paths):
    """The files' own bytes, as tensors, so that the safe loader takes them."""
    return {os.path.basename(p): torch.frombuffer(bytearray(open(p, "rb").read()), dtype=torch.uint8)
            for p in paths if os.path.exists(p)}


def save(path, model, opt, sched, ident, progress, best_files):
    """Write the snapshot whole or not at all: a crash while writing leaves the previous file."""
    doc = {
        "schema": SCHEMA, "identity": ident, "progress": progress,
        "weights": {n: p.detach().cpu() for n, p in trained(model, opt)},
        "optimizer": opt.state_dict(), "schedule": sched.state_dict(),
        "rng": {"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []},
        "best_files": _files(best_files),
        "written_with": {"torch": str(torch.__version__)},              # recorded, not compared
    }
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "wb") as f:
        torch.save(doc, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read(path):
    try:
        doc = torch.load(path, map_location="cpu", weights_only=True)
    except FileNotFoundError:
        raise SystemExit(f"RESUME_FROM={path}: no such file") from None
    except Exception as e:                                               # truncated or not a torch file: many exception types
        raise SystemExit(f"RESUME_FROM={path}: cannot be read ({type(e).__name__}: {e})") from None
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        raise SystemExit(f"RESUME_FROM={path}: not a {SCHEMA} snapshot")
    return doc


def differences(saved, now):
    out = []
    for k in sorted({*saved, *now}):
        a, b = saved.get(k), now.get(k)
        if a == b:
            continue
        if k == "trained tensors" and a and b:
            i = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            a, b = (f"{len(x)} tensors, number {i} is {x[i] if i < len(x) else 'absent'}" for x in (a, b))
        out.append(f"{k}: snapshot {a!r}, this run {b!r}")
    return out


def restore(doc, model, opt, sched, ident, eval_before, out):
    """Check, then load, everything; returns the saved progress. Nothing is changed when a check fails."""
    diff = differences(doc["identity"], ident)
    then = doc["progress"]["eval_before"]
    if not abs(then - eval_before) <= MAX_BASE_DRIFT:                    # also when either is NaN
        diff.append(f"held-out loss before training: snapshot {then:.4f}, this run {eval_before:.4f} (another base?)")
    if diff:
        raise SystemExit("RESUME_FROM is from a different run:\n  " + "\n  ".join(diff))
    with torch.no_grad():
        for n, p in trained(model, opt):
            p.copy_(doc["weights"][n])
    opt.load_state_dict(doc["optimizer"])
    sched.load_state_dict(doc["schedule"])
    torch.set_rng_state(doc["rng"]["cpu"])
    if torch.cuda.is_available() and len(doc["rng"]["cuda"]) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all(doc["rng"]["cuda"])
    os.makedirs(out, exist_ok=True)
    for name in ("adapter_best.pt", "adapter_best.extra.pt"):            # the best so far, not one of steps that are run again
        path = os.path.join(out, name)
        if name in doc["best_files"]:
            with open(path, "wb") as f:
                f.write(doc["best_files"][name].numpy().tobytes())
        elif os.path.exists(path):
            os.remove(path)
    return doc["progress"]
