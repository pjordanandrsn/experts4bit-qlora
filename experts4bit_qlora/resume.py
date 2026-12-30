# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""One file from which an interrupted ``python -m experts4bit_qlora.train`` run goes on where it stood.

``SAVE_EVERY=N`` writes ``OUT/resume.pt`` after every N completed optimizer steps (and after the evaluation due at that step);
``RESUME_FROM=<path>`` continues from such a file with the same settings. It is a training snapshot, not an adapter: it holds
every trained tensor, the optimizer, the schedule, the random states, the place in the data, the token budget in force and the
best adapter so far, and not the frozen base, which is loaded and quantized again.

What must match is compared field by field and named when it differs. Before the model loads: the settings, the environment
variables that change the arithmetic (``MATH_ENV``) and the base, by a fingerprint of its files, so the same weights in another
folder or on another card are the same base. After it: the rows, and the name, shape and dtype of every trained tensor in the
optimizer's own order (PyTorch keys optimizer state by position alone, so two swapped tensors of one shape would load without
an error). Other ``E4B_`` / ``GNF4_`` / ``NF4_`` variables are only recorded, and a difference is logged. A frozen expert ``A``
(``E4B_EXPERT_ADAPTER="freeze_a=1"``) is not a trained tensor: it is drawn again from ``SEED``, as the whole run drew it.

On one machine with deterministic kernels a resumed run is bit for bit the uninterrupted one. On CUDA it is as close as two
runs of the same command are.
"""
import hashlib
import json
import os

import torch

from .engines import kept_tensors
from .engines.chunked_lm_loss import update_logits_limit

SCHEMA = "e4b-train-resume/1"
# Environment variables outside the trainer's own settings that change what a run computes, with their defaults.
MATH_ENV = {"SEED": "0", "E4B_LORA_INIT": "normal", "E4B_REFERENCE_EXPERT_ORDER": "ascending", "E4B_CHUNKED_LM_LOSS": "auto",
            "E4B_TRAIN_DETERMINISTIC": "0", "E4B_TRAIN_DET_GATHER": "0", "E4B_EXPERT_ADAPTER": ""}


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


def base_fingerprint(model_id):
    """The checkpoint's identity from the files the loader reads: ``config.json``, and every tensor's name, dtype and shape and
    256 bytes from its middle, in name order. How it is sharded, where it lies and what card loads it do not enter. A change to
    a weight outside those bytes is not seen."""
    from .loader import _resolve_snapshot

    snap, seen = _resolve_snapshot(model_id, None), []
    index = os.path.join(snap, "model.safetensors.index.json")
    if os.path.exists(index):
        with open(index) as f:
            names = set(json.load(f)["weight_map"].values())
    else:
        names = {"model.safetensors"}
    with open(os.path.join(snap, "config.json")) as f:
        config = {k: v for k, v in json.load(f).items() if k not in ("_name_or_path", "transformers_version", "use_cache")}
    for name in sorted(names):
        with open(os.path.join(snap, name), "rb") as f:
            start = 8 + int.from_bytes(f.read(8), "little")
            for tensor, t in json.loads(f.read(start - 8)).items():
                if tensor != "__metadata__":
                    a, b = t["data_offsets"]
                    f.seek(start + a + max(0, (b - a - 256) // 2))
                    seen.append((tensor, t["dtype"], t["shape"], hashlib.sha256(f.read(min(256, b - a))).hexdigest()))
    return hashlib.sha256(json.dumps([config, sorted(seen)], sort_keys=True).encode()).hexdigest()


def before_load(settings, model_id):
    """The part of the identity that is known before the model is loaded."""
    return {**{f"setting {k}": v for k, v in settings.items()},
            **{f"environment {k}": os.environ.get(k, "").strip() or default for k, default in MATH_ENV.items()},
            "base model": base_fingerprint(model_id)}


def after_load(model, opt, data, eval_data, absmax_stacks):
    return {"data": rows_digest(data, eval_data), "expert stacks with double-quantized absmax": absmax_stacks,
            "trained tensors": [[n, list(p.shape), str(p.dtype)] for n, p in trained(model, opt)]}


def other_env():
    """The library's other variables, by a digest of the value: a snapshot travels, and ``E4B_TOKEN`` is a server's password."""
    ours = {kept_tensors.COMPACT} if kept_tensors._ASKED else set()          # set by keep_layers_under and not from outside
    return {k: hashlib.sha256(v.encode()).hexdigest()[:12] for k, v in os.environ.items()
            if k.startswith(("E4B_", "GNF4_", "NF4_")) and k not in MATH_ENV and k != "E4B_TOKEN" and k not in ours}


def _files(paths):
    """The files' own bytes, as tensors, so that the safe loader takes them."""
    return {os.path.basename(p): torch.frombuffer(bytearray(open(p, "rb").read()), dtype=torch.uint8)
            for p in paths if os.path.exists(p)}


def save(path, model, opt, sched, ident, progress, best_files, log=print):
    """Write the snapshot whole or not at all: a crash or an error while writing leaves the previous file. Returns whether it
    was written; a full disk costs the snapshot, not the run."""
    doc = {
        "schema": SCHEMA, "identity": ident, "progress": progress,
        "weights": {n: p.detach().cpu() for n, p in trained(model, opt)},
        "optimizer": opt.state_dict(), "schedule": sched.state_dict(),
        "rng": {"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []},
        "written_with": {"torch": str(torch.__version__), "env": other_env(),       # recorded, not compared
                         "update_logits_limit": update_logits_limit(model)},
    }
    tmp = f"{path}.tmp"
    try:
        doc["best_files"] = _files(best_files)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(tmp, "wb") as f:
            torch.save(doc, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except (OSError, RuntimeError, ValueError) as e:                     # torch's zip writer: RuntimeError on a full disk; an empty best file: ValueError
        if os.path.exists(tmp):
            os.remove(tmp)
        log(f"[resume] step {progress['step']}: snapshot not written ({type(e).__name__}: {e}); the previous one is kept")
        return False
    return True


def read(path):
    try:
        doc = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except FileNotFoundError:
        raise SystemExit(f"RESUME_FROM={path}: no such file") from None
    except Exception as e:                                               # truncated or not a torch file: many exception types
        raise SystemExit(f"RESUME_FROM={path}: cannot be read ({type(e).__name__}: {e})") from None
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        raise SystemExit(f"RESUME_FROM={path}: not a {SCHEMA} snapshot")
    return doc


def differences(saved, now):
    out = []
    for k in now:
        a, b = saved.get(k), now.get(k)
        if a == b:
            continue
        if k == "trained tensors" and a and b:
            i = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            a, b = (f"{len(x)} tensors, number {i} is {x[i] if i < len(x) else 'absent'}" for x in (a, b))
        out.append(f"{k}: snapshot {a!r}, this run {b!r}")
    return out


def check(doc, now):
    """Refuse a snapshot that differs from this run in any field of ``now``, naming each."""
    diff = differences({"setting SORT_ROWS": 64, **doc["identity"]}, now)      # a snapshot from before that setting sorted 64 at a time
    if any(d.startswith("setting ABSMAX_DQ") for d in diff):
        diff.append("(the expert absmax is double-quantized by default in resident training and never under OFFLOAD_EXPERTS=1: "
                    "to move between them, start with E4B_ABSMAX_DQ=0)")
    if diff:
        raise SystemExit("RESUME_FROM is from a different run:\n  " + "\n  ".join(diff))


def restore(doc, model, opt, sched, out, log=print):
    """Load everything from a snapshot that ``check`` passed; returns the saved progress."""
    with torch.no_grad():
        for n, p in trained(model, opt):
            p.copy_(doc["weights"][n])
    # cloned: PyTorch keeps what it is given, and that is the mapped file, whose disk space would stay taken for the whole run
    opt.load_state_dict({**doc["optimizer"], "state": {i: {k: v.clone() if torch.is_tensor(v) else v for k, v in s.items()}
                                                       for i, s in doc["optimizer"]["state"].items()}})
    sched.load_state_dict(doc["schedule"])
    torch.set_rng_state(doc["rng"]["cpu"].clone())
    cuda, devices = doc["rng"]["cuda"], torch.cuda.device_count() if torch.cuda.is_available() else 0
    if len(cuda) != devices:
        log(f"[resume] WARNING: the CUDA random states were not restored (the snapshot has {len(cuda)}, this machine {devices} CUDA "
            "devices): a model with dropout will not repeat the original run")
    elif cuda:
        torch.cuda.set_rng_state_all([s.clone() for s in cuda])
    os.makedirs(out, exist_ok=True)
    for name in ("adapter_best.pt", "adapter_best.extra.pt"):            # the best so far, not one of steps that are run again
        path = os.path.join(out, name)
        if name in doc["best_files"]:
            with open(f"{path}.tmp", "wb") as f:
                f.write(doc["best_files"][name].numpy().tobytes())
            os.replace(f"{path}.tmp", path)                              # a kill here leaves a whole file
        elif os.path.exists(path):
            os.remove(path)
    if doc["progress"]["best"] < float("inf") and "adapter_best.pt" not in doc["best_files"]:
        log("[resume] adapter_best.pt was gone when the snapshot was written: only a later, better one will be saved")
    if doc["written_with"]["torch"] != str(torch.__version__):
        log(f"[resume] the snapshot was written with torch {doc['written_with']['torch']}, this is {torch.__version__}; that is not compared")
    then, now = doc["written_with"]["env"], other_env()
    for k in sorted(k for k in {*then, *now} if then.get(k) != now.get(k)):
        log(f"[resume] {k} is set differently than in the first run; that is not compared")
    then, now = doc["written_with"].get("update_logits_limit"), update_logits_limit(model)        # absent from older snapshots
    if doc["identity"].get("setting LAYER_MAJOR") and then and now and then != now:
        log(f"[resume] E4B_CHUNKED_LM_LOSS=auto allows an update {now / 2**30:.2f} GiB of whole logits on this card, {then / 2**30:.2f} on the "
            "first run's: an update between the two takes the other loss here, which rounds differently; that is not compared")
    return doc["progress"]
