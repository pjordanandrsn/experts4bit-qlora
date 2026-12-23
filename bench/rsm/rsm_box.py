# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""RSM on the box: one subcommand per process (RSM-PREREG.md; rsm_run.sh calls them in order).

    pins | fetch | arm NAME | keep | measure          (--out EVIDENCE --work SCRATCH)

``arm`` runs the package trainer's own ``main()`` with the registered settings. What it adds only reads: the rows of every
micro-batch, every loss, and at every snapshot and at the first micro-batch of the process a digest of what the trainer then holds.
A killed process kills itself with SIGKILL at its registered place, so nothing of it is flushed, closed or caught."""
import argparse
import hashlib
import io
import json
import math
import os
import secrets
import shutil
import signal
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rsm_reduce as rule  # noqa: E402


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write(path, doc):
    with open(path, "x", encoding="utf-8") as f:
        f.write(json.dumps(doc, indent=1, sort_keys=True, allow_nan=False) + "\n")


def digest(obj):
    """sha256 of a nest of dicts, lists, numbers and tensors: names, types, shapes and every byte, wherever a tensor lies."""
    import torch
    h = hashlib.sha256()

    def feed(o):
        if torch.is_tensor(o):
            h.update(f"T{o.dtype}{tuple(o.shape)}".encode())
            plain = torch.empty(tuple(o.shape), dtype=o.dtype).copy_(o.detach())      # a plain CPU copy, whatever its class
            h.update(plain.reshape(-1).view(torch.uint8).numpy())
        elif isinstance(o, dict):
            h.update(f"D{len(o)}".encode())
            for k in sorted(o, key=str):
                feed(str(k))
                feed(o[k])
        elif isinstance(o, (list, tuple)):
            h.update(f"L{len(o)}".encode())
            for x in o:
                feed(x)
        else:
            h.update(f"V{o!r};".encode())
    feed(obj)
    return h.hexdigest()


# ---- before the processes -------------------------------------------------------------------------------------------
def pins(args):
    """What is installed, against what is registered; the card. Exit 9 for the software, 12 for the card, 18 without CUDA."""
    import importlib.metadata as md

    import torch
    if not torch.cuda.is_available():
        print("no CUDA")
        return 18
    from experts4bit_qlora import resume, train
    commit = {n: json.loads(md.distribution(n).read_text("direct_url.json"))["vcs_info"]["commit_id"]
              for n in ("experts4bit-qlora", "grouped-nf4-gemm")}
    doc = {"versions": {n: torch.__version__ if n == "torch" else md.version(n) for n in rule.VERSIONS},
           "e4b": commit["experts4bit-qlora"], "e4b_asked": os.environ["E4B_SHA"], "gnf4": commit["grouped-nf4-gemm"],
           "code": {Path(m.__file__).name: sha_file(m.__file__) for m in (train, resume)}, "card": torch.cuda.get_device_name(0),
           "card_gib": torch.cuda.get_device_properties(0).total_memory / 2**30, "python": sys.version.split()[0]}
    print(json.dumps(doc))
    if doc["versions"] != rule.VERSIONS or doc["code"] != rule.CODE or doc["gnf4"] != rule.GNF4_SHA or doc["e4b"] != doc["e4b_asked"]:
        return 9
    if not rule.MIN_CARD_GIB <= doc["card_gib"] <= rule.MAX_CARD_GIB or torch.cuda.device_count() != 1:
        return 12
    write(args.work / "pins.part.json", doc)
    return 0


def fetch(args):
    from huggingface_hub import hf_hub_download, snapshot_download
    for attempt in (1, 2, 3):
        try:
            snap = snapshot_download(rule.MODEL, revision=rule.REVISION, allow_patterns=["*.json", "*.safetensors"], max_workers=8)
            data = hf_hub_download(rule.DATA, rule.DATA_FILE, repo_type="dataset", revision=rule.DATA_REVISION)
            break
        except Exception as e:
            print(f"fetch attempt {attempt} of 3 failed: {type(e).__name__}: {e}", flush=True)
            if attempt == 3:
                return 15
            time.sleep(20)
    doc = json.loads((args.work / "pins.part.json").read_text())
    doc.update(revision=Path(snap).name, config_sha256=sha_file(Path(snap) / "config.json"), data_sha256=sha_file(data))
    write(args.out / "pins.json", doc)
    if (doc["revision"], doc["config_sha256"], doc["data_sha256"]) != (rule.REVISION, rule.CONFIG_SHA256, rule.DATA_SHA256):
        print("a fetched file is not the pinned one")
        return 15
    (args.work / "data.parquet").symlink_to(data)
    view = args.work / "model"                                        # the pinned checkpoint, with attention dropout on
    view.mkdir()
    for p in Path(snap).iterdir():
        if p.name != "config.json":
            (view / p.name).symlink_to(p.resolve())
    config = json.loads((Path(snap) / "config.json").read_text())
    config["attention_dropout"] = rule.DROPOUT
    (view / "config.json").write_text(json.dumps(config, indent=2))
    return 0


# ---- one training process -------------------------------------------------------------------------------------------
def environment(name, work):
    """The trainer's whole environment for one process. A resumed run is the first run's command with RESUME_FROM."""
    path, source, _, _ = rule.ARMS[name]
    env = {**rule.SETTINGS, **rule.PATHS[path], "MODEL": str(work / "model"), "OUT": str(work / "runs" / (source or name))}
    if source:
        env["RESUME_FROM"] = str(work / "runs" / source / "resume.pt")
    if name == "REFUSE":
        env["LR"] = rule.REFUSED_LR
    if name == "X":
        env.update(OUT=str(work / "runs" / "X"), RESUME_FROM=str(work / "control.pt"))
    return env


def held(frame, resume):
    """What the trainer's ``main`` holds now, read from its own local variables."""
    import torch
    names = frame.f_locals
    v = {k: names[k] for k in ("model", "opt", "sched", "stream", "step", "budget", "tok_seen", "ema", "best", "eval_before")}
    if type(names) is dict:                                           # before Python 3.13 it is a copy that outlives this call
        names.clear()
    return v, {"weights": digest(dict(resume.trained(v["model"], v["opt"]))), "optimizer": digest(v["opt"].state_dict()),
               "schedule": digest(v["sched"].state_dict()), "rng_cpu": digest(torch.get_rng_state()), "rng_cuda": digest(cuda_rng()),
               "step": v["step"], "rows": v["stream"].trained, "budget": v["budget"], "tokens": v["tok_seen"], "ema": v["ema"],
               "best": v["best"] if v["best"] < math.inf else None, "eval_before": v["eval_before"]}


def cuda_rng():
    import torch
    return torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []


def in_file(doc):
    p = doc["progress"]
    return {"weights": digest(doc["weights"]), "optimizer": digest(doc["optimizer"]), "schedule": digest(doc["schedule"]),
            "rng_cpu": digest(doc["rng"]["cpu"]), "rng_cuda": digest(doc["rng"]["cuda"]),
            **{k: p[k] for k in ("step", "rows", "budget", "tokens", "ema", "eval_before")},
            "best": p["best"] if p["best"] < math.inf else None}


def arm(args):
    name = args.name
    path, source, _, kill = rule.ARMS[name]
    env = environment(name, args.work)
    if path == "det" and os.environ.get("CUBLAS_WORKSPACE_CONFIG") != env["CUBLAS_WORKSPACE_CONFIG"]:
        raise SystemExit("CUBLAS_WORKSPACE_CONFIG has to be set before the process starts")
    os.environ.update(env)                                            # before the import: the trainer reads its settings there
    import datasets
    import torch

    from experts4bit_qlora import resume, train
    log = os.open(args.out / "events" / f"{name}.jsonl", os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_APPEND, 0o644)
    t0 = time.monotonic()

    def emit(kind, **fields):
        os.write(log, (json.dumps({"kind": kind, **fields}, allow_nan=False) + "\n").encode())

    def die(*at):
        emit("kill", at=list(at))
        os.kill(os.getpid(), signal.SIGKILL)

    emit("start", name=name, token=secrets.token_hex(16), resumes=bool(source),
         settings={k: os.environ.get(k) for k in {**rule.SETTINGS, **rule.PATHS[path]}},
         code={Path(m.__file__).name: sha_file(m.__file__) for m in (train, resume)})

    # The trainer's own encoding, on the pinned file; a short held-out set.
    real_load, real_encode, real_model = datasets.load_dataset, train.encode_alpaca, train.load_moe_4bit_streaming
    loaded = []

    def load_dataset(which, split):
        assert which == rule.DATA, which
        return real_load("parquet", data_files=str(args.work / "data.parquet"), split=split)

    def encode_alpaca(tok, split):
        rows = real_encode(tok, split)
        return rows if split.startswith("train[:") else list(rows)[:rule.HELD_OUT]

    def load_model(*a, **k):
        loaded.append(1)
        if name == "REFUSE":
            raise SystemExit("the changed run was not refused before the model loaded")
        model, cfg = real_model(*a, **k)
        model.register_forward_hook(lambda m, i, out: emit("loss", loss=float(out.loss.detach().float())) if m.training else None)
        return model, cfg
    datasets.load_dataset, train.encode_alpaca, train.load_moe_4bit_streaming = load_dataset, encode_alpaca, load_model

    class Stream(train._BatchStream):
        handed = 0

        def next(self):
            frame = sys._getframe(1)
            if not self.handed:
                v, state = held(frame, resume)
                model, opt = v["model"], v["opt"]
                mine = {id(p) for g in opt.param_groups for p in g["params"]}
                frozen = {n: p for n, p in [*model.named_parameters(), *model.named_buffers()] if id(p) not in mine}
                rates = {float(m.attention_dropout) for m in model.modules() if hasattr(m, "attention_dropout")}
                emit("begin", state=state, base=digest(frozen), dropout=rates.pop() if len(rates) == 1 else sorted(rates),
                     tensors=len(mine), cuda_states=len(cuda_rng()), train_rows=len(self.data))
                if not source:
                    torch.save({n: p.detach().cpu() for n, p in resume.trained(model, opt)}, args.work / f"init-{name}.pt")
                self.first = state["step"]
                del v, model, opt, frozen
            step, micro = self.first + self.handed // rule.ACCUM + 1, self.handed % rule.ACCUM + 1
            if kill == (step, micro):
                die(step, micro)
            out = super().next()
            emit("batch", i=self.handed, step=step, rows=int(out[0].shape[0]), sha256=digest(list(out)))
            self.handed += 1
            return out

        def rewind(self, budget):
            emit("oom", budget=budget)                                # unregistered: the reducer voids the run
            super().rewind(budget)
    train._BatchStream = Stream

    real_save, real_restore, real_dump = resume.save, resume.restore, torch.save

    def half(doc, f):
        whole = io.BytesIO()
        real_dump(doc, whole)
        f.write(whole.getvalue()[:whole.tell() // 2])
        f.flush()
        die(kill[0], "save")

    def save(file, *a, **k):
        _, state = held(sys._getframe(1), resume)
        if kill == (state["step"], "save"):
            torch.save = half
        torch.cuda.synchronize()
        before, t = torch.cuda.max_memory_allocated(), time.monotonic()
        written = real_save(file, *a, **k)
        emit("save", state=state, written=written, seconds=time.monotonic() - t, bytes=os.path.getsize(file), peak_before=before,
             peak_after=torch.cuda.max_memory_allocated())
        return written

    def restore(doc, *a, **k):
        emit("restore", state=in_file(doc))
        return real_restore(doc, *a, **k)
    resume.save, resume.restore = save, restore

    sys.argv = ["train"]
    folder = Path(env["OUT"])
    if name == "REFUSE":
        def files():
            return {p.name: sha_file(p) for p in sorted(folder.iterdir())}
        before = files()
        try:
            train.main()
        except SystemExit as e:
            emit("refused", message=str(e), loaded=bool(loaded), before=before, after=files())
            raise
    train.main()
    emit("end", adapter=digest(torch.load(folder / "adapter_last.pt", weights_only=True)), seconds=time.monotonic() - t0,
         peak=torch.cuda.max_memory_allocated())
    shutil.copy(folder / "adapter_last.pt", args.work / f"final-{name}.pt")
    return 0


# ---- between and after them -----------------------------------------------------------------------------------------
def keep(args):
    """The control's snapshot: A1's, made to say that no row was trained yet."""
    import torch
    doc = torch.load(args.work / "runs" / "A1" / "resume.pt", weights_only=True)
    doc["progress"]["rows"] = 0
    torch.save(doc, args.work / "control.pt")
    return 0


def measure(args):
    """Squared L2 distances of the final adapters, tensor by tensor, and of the first run's change since its first step."""
    import torch

    def ssd(a, b):
        assert set(a) == set(b)
        return {n: float((a[n].double() - b[n].double()).square().sum()) for n in sorted(a)}
    doc = {"paths": {}}
    for path, names in rule.FINAL.items():
        if not all((args.work / f"final-{n}.pt").exists() for n in names):
            print(f"{path}: not every run finished")
            continue
        final = {n: torch.load(args.work / f"final-{n}.pt", weights_only=True) for n in names}
        init = torch.load(args.work / f"init-{names[0]}.pt", weights_only=True)
        doc["paths"][path] = {"adapters": {n: digest(final[n]) for n in names}, "init": digest(init), "update": ssd(final[names[0]], init),
                              "pairs": {f"{a}-{b}": ssd(final[a], final[b]) for a, b in rule.pairs_of(path)}}
    write(args.out / "measure.json", doc)
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("pins", "fetch", "arm", "keep", "measure"))
    p.add_argument("name", nargs="?", choices=sorted(rule.ARMS))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    args = p.parse_args(argv)
    return globals()[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
