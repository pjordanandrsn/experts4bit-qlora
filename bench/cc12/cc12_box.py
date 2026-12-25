# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""CC12 on the box: one subcommand per process (CC12-PREREG.md; cc12_run.sh calls them in order).

    pins | rows | plan [--freeze] | fetch | run NAME | arm NAME          (--out EVIDENCE --work SCRATCH)

``arm`` is the package trainer's own ``main()`` with one row of ``cc12_recipes.ARMS`` in its environment, after the instruments of lane
P146 (bench/p146): the trainer's step clock, the offload engine's copy counter and the allocator's peaks. They read and change nothing,
with one exception, written in the plan: after the timed steps the trainer's row stream is moved to the steps of the same run that rank
worst for memory. ``run`` starts one arm in a fresh process and watches the card and the host from outside, once a second."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "p146"), str(HERE.parent / "sapi")]        # flat on the box, in the tree elsewhere
import cc12_recipes as R  # noqa: E402

STEPS_FILE, UPDATE_FILE = HERE / "cc12_steps.json", HERE / "cc12_steps_update.json"


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def frozen():
    return json.loads(STEPS_FILE.read_text())


def update():
    """The steps Amendment 1 adds, in a run of either amendment; else None."""
    return json.loads(UPDATE_FILE.read_text()) if R.amended(os.environ.get("TC1_RUN_ID", "")) else None


# ---- before the arms ------------------------------------------------------------------------------------------------
def pins(args):
    """What is installed and which card this is. Exit 9 for the software, 12 for another card, 18 for the host: no CUDA, a slow
    link, or a card that is already in use."""
    import importlib.metadata as md

    import torch
    if not torch.cuda.is_available():
        print("no CUDA")
        return 18
    import experts4bit_qlora
    from p146_box import h2d_pinned_gbps
    commit = {n: json.loads(md.distribution(n).read_text("direct_url.json"))["vcs_info"]["commit_id"]
              for n in ("experts4bit-qlora", "grouped-nf4-gemm")}
    idle, total = card_line(), torch.cuda.get_device_properties(0).total_memory
    doc = {"run_id": os.environ["TC1_RUN_ID"], "versions": {n: torch.__version__ if n == "torch" else md.version(n) for n in R.VERSIONS},
           "e4b": commit["experts4bit-qlora"], "gnf4": commit["grouped-nf4-gemm"],
           "package_sha256": R.package_digest(Path(experts4bit_qlora.__file__).parent),
           "card": torch.cuda.get_device_name(0), "cards": torch.cuda.device_count(), "card_bytes": total,
           "idle_mib": int(idle[4]) if idle else None, "link_gbps": h2d_pinned_gbps(), "smi": smi(HOST), "python": sys.version.split()[0]}
    print(json.dumps(doc))
    (args.out / "pins.json").write_text(json.dumps(doc, indent=1) + "\n")
    if (doc["versions"], doc["gnf4"], doc["e4b"], doc["package_sha256"]) != (R.VERSIONS, R.GNF4_SHA, os.environ["E4B_SHA"],
                                                                                 R.package_of(doc["run_id"])):
        return 9
    if doc["card"] != R.card_of(os.environ["TC1_RUN_ID"]) or doc["cards"] != 1 or not R.MIN_CARD_GIB <= total / 2**30 <= R.MAX_CARD_GIB:
        return 12
    if R.amended(doc["run_id"]) and R.limit_of(total) != R.LIMIT:       # its last step was picked for this limit
        return 12
    return 0 if doc["link_gbps"] >= R.MIN_LINK_GBPS and idle and doc["idle_mib"] <= R.MAX_USED_MIB else 18


def tool_rows(source, ids):
    """SAPI's rows by id, rebuilt by SAPI's own code from the pinned file and checked against SAPI's digests, in Alpaca's columns."""
    import sapi_data as D
    raw, out = json.loads(Path(source).read_text(encoding="utf-8")), []
    for part, n in R.TOOL_PARTS:
        want = ids["items"]["api"][part]
        items = [D.api_item(int(i.split("-")[1]), raw[int(i.split("-")[1])])[0] for i in want["ids"]]
        if len(items) != n or None in items or D.digest(items) != want["sha256"]:
            raise SystemExit(f"SAPI's {part} rows are not the ones it froze")
        out += [{"instruction": it["question"], "input": it["tools"], "output": it["reference"], "text": ""} for it in items]
    return out


def retried(get):
    for attempt in (1, 2, 3):
        try:
            return get()
        except Exception as e:
            print(f"fetch attempt {attempt} of 3 failed: {type(e).__name__}: {e}", flush=True)
            time.sleep(20 if attempt < 3 else 0)
    raise SystemExit(15)


def snapshot(*patterns):
    from huggingface_hub import snapshot_download
    return Path(retried(lambda: snapshot_download(R.MODEL, revision=R.REVISION, allow_patterns=list(patterns), max_workers=8)))


def rows(args):
    """The two row files and the tokenizer at their pins, before the checkpoint is paid for. Exit 15."""
    from huggingface_hub import hf_hub_download
    data = {n: retried(lambda d=d: hf_hub_download(d["dataset"], d["file"], repo_type="dataset", revision=d["revision"]))
            for n, d in (("alpaca", R.ALPACA), ("tools", R.TOOLS))}
    snap = snapshot("*.json", "*.txt")
    if (snap.name, sha_file(snap / "config.json"), sha_file(data["alpaca"]), sha_file(data["tools"])) != (
            R.REVISION, R.CONFIG_SHA256, R.ALPACA["sha256"], R.TOOLS["sha256"]):
        print("a fetched file is not the pinned one")
        return 15
    (args.work / "model").symlink_to(snap)
    (args.work / "alpaca.parquet").symlink_to(data["alpaca"])
    write_tools(args.work, data["tools"])
    return 0


def fetch(args):
    """The checkpoint, beside its tokenizer. Exit 15."""
    snap = snapshot("*.json", "*.txt", "*.safetensors")
    shards = set(json.loads((snap / "model.safetensors.index.json").read_text())["weight_map"].values())
    missing = sorted(n for n in shards if not (snap / n).exists())
    print(f"{len(shards)} shards, {sum((snap / n).stat().st_size for n in shards - set(missing))} bytes; missing: {missing}")
    return 0 if snap == (args.work / "model").resolve() and not missing else 15


def write_tools(work, source):
    ids = next(p for p in (HERE / "sapi_ids.json", HERE.parent / "sapi" / "sapi_ids.json") if p.exists())
    with open(work / "tools.jsonl", "w", encoding="utf-8") as f:
        for row in tool_rows(source, json.loads(ids.read_text())):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def staged_rows(work, rows):
    """``datasets.load_dataset`` for the trainer's one request, answered from the files of ``fetch``."""
    import datasets
    real = getattr(datasets.load_dataset, "real", datasets.load_dataset)      # not an earlier stand-in of this function

    def load_dataset(which, split):
        assert which == R.ALPACA["dataset"], which
        if rows == "alpaca":
            return real("parquet", data_files=str(work / "alpaca.parquet"), split=split)
        return real("json", data_files=str(work / "tools.jsonl"), split=split)
    load_dataset.real = real
    datasets.load_dataset = load_dataset


def micro_batches(train, data, budget, accum, run):
    """Every micro-batch of a run as the trainer's own stream makes it: [[rows, width], ...] a step, the rows trained before it, and each
    micro-batch's answer tokens."""
    stream, steps, before, answers = train._BatchStream(data, budget, 0, "cpu"), [], [], []
    while len(steps) < run if run else stream.trained < len(data):
        before.append(stream.trained)
        made = [stream.next() for _ in range(accum)]
        steps.append([list(ids.shape) for ids, _, _ in made])
        answers.append([int((labels != -100).sum()) for _, labels, _ in made])
        stream.commit()
    return steps, before, answers


def plan(args):
    """The micro-batches of every arm's run, from the staged rows. They must be the registered ones (exit 19)."""
    from transformers import AutoTokenizer

    from experts4bit_qlora import train
    tok, out, more = AutoTokenizer.from_pretrained(str(args.work / "model")), {}, None
    for name in R.ARMS:
        s = R.settings(name)
        gates = {R.chunk_from(a) for a in R.ARMS if R.key(a) == R.key(name)}
        for budget in (s["TOKEN_BUDGET"], *([s["TOKEN_BUDGET"] // 2] if R.ARMS[name]["spare"] else ())):
            if R.key(name, budget) in out:
                continue
            train.SEQ = s["SEQ"]
            staged_rows(args.work, R.ARMS[name]["rows"])
            data = [dict(r) for r in train.encode_alpaca(tok, f"train[:{s['N_TRAIN']}]")]
            steps, before, answers = micro_batches(train, data, budget, s["GRAD_ACCUM"], R.ARMS[name]["run"])
            first, _, _ = micro_batches(train, data, budget, s["GRAD_ACCUM"], R.WARM + R.TIMED)     # the timed ones, past the end of a short run too
            out[R.key(name, budget)] = {
                "train_rows": len(data), "tokens_sha256": R.digest([r["input_ids"] for r in data]), "steps": len(steps), "sha256": R.digest(steps),
                "rows_a_step": round(sum(r for x in steps for r, _ in x) / len(steps), 3), "padded_a_step": round(R.padded(steps), 1),
                "first": first,
                "worst": {str(g): [{"step": i, "before": before[i], "micro_batches": steps[i]} for i in R.worst(steps, g, answers)]
                           for g in sorted(gates)}}
            if R.key(name, budget) == R.key("long_auto"):
                listed = [x["step"] for x in out[R.key(name)]["worst"][str(R.CHUNK_FROM)]]
                after = range(listed[-1] + 1, listed[-1] + 1 + R.ARMS["long_auto"]["spare"])          # where the stream goes on
                on, _, _ = micro_batches(train, data, budget, s["GRAD_ACCUM"], after.stop)
                more = {"spare": on[after.start:], "more": [
                    {"step": i, "before": before[i], "micro_batches": steps[i]} for i in R.worst(steps, R.CHUNK_FROM, answers, R.LIMIT)
                    if i not in {*range(R.WARM), *listed, *after}]}
    text = json.dumps(out, sort_keys=True).replace('}, "', '},\n "').replace('], "', '],\n  "') + "\n"
    if args.freeze:
        STEPS_FILE.write_text(text)
        UPDATE_FILE.write_text(json.dumps(more, sort_keys=True) + "\n")
        return 0
    (args.out / "plan.json").write_text(text)
    if update():
        (args.out / "plan_update.json").write_text(json.dumps(more, sort_keys=True) + "\n")
    if out != frozen() or update() not in (None, more):
        print("the micro-batches are not the registered ones")
        return 19
    return 0


# ---- one training process -------------------------------------------------------------------------------------------
def environment(name, work):
    """The trainer's whole environment for one arm: its row of the table, and what the instruments need."""
    return {**R.ARMS[name]["env"], "STEPS": str(R.steps_wanted(name, frozen(), update())), "DO_GEN": "0", "MODEL": str(work / "model"),
            "OUT": str(work / "runs" / name), "TR1_CENSUS": "1", "TR1_CENSUS_OUT": str(work / "runs" / f"{name}.census.json"),
            "E4B_OFFLOAD_STATS": "1", "HF_DATASETS_CACHE": str(work / "cache" / name)}


def watch_the_room(torch, path, t0):
    """Amendment 4: what of the card is free, as CUDA gives it, whoever holds the rest. Ten times a second on this process's own clock, so no
    sample is of a time after its end; and just before and after the copy stream is made, the package's margin is set and the first backward.
    Returns the function that ends the sampling. It reads, and changes nothing."""
    import threading

    from experts4bit_qlora.engines import card_memory
    from experts4bit_qlora.engines import offload as off
    log, over = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_APPEND, 0o644), threading.Event()

    def now():
        free, total = torch.cuda.mem_get_info()
        return {"t": time.monotonic() - t0, "free": free, "total": total, "reserved": torch.cuda.memory_reserved()}

    def write(row):
        os.write(log, (json.dumps(row) + "\n").encode())

    def look():
        try:
            return now()
        except RuntimeError:                                          # a look never ends the run, nor hides the error that did
            return None

    def around(kind, call, *a, **k):
        before = look()
        try:
            return call(*a, **k)
        finally:
            write({"kind": kind, "before": before, "after": look()})
    real_stream, real_room, real_backward, seen = off._prefetch_stream, card_memory.leave_room_for_the_driver, torch.autograd.backward, []

    def prefetch_stream(device):
        return real_stream(device) if device in off._PREFETCH_STREAMS else around("stream", real_stream, device)

    def leave_room(device):
        kept = around("margin", real_room, device)
        write({"kind": "kept", "t": time.monotonic() - t0, "kept": kept})
        return kept

    def backward(*a, **k):
        if seen:                                                      # a checkpointed layer's own backward runs inside the first one
            return real_backward(*a, **k)
        seen.append(1)
        return around("backward", real_backward, *a, **k)

    def sample():
        while not over.is_set():
            try:
                free, _ = torch.cuda.mem_get_info()
                write({"t": time.monotonic() - t0, "free": free})
            except RuntimeError as e:                                 # for the reducer: one is enough to leave the margin unread
                write({"kind": "unread", "t": time.monotonic() - t0, "why": str(e)[:200]})
            over.wait(R.SAMPLE_S)
    off._prefetch_stream, card_memory.leave_room_for_the_driver, torch.autograd.backward = prefetch_stream, leave_room, backward
    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()

    def end():
        over.set()
        sampler.join(10)
    return end


def arm(args):
    name, t0 = args.name, time.monotonic()
    cfg, table = R.ARMS[name], frozen()
    env = environment(name, args.work)
    os.environ.update(env)                                            # before the import: the trainer reads its settings there
    import torch
    from p146_box import host_snapshot, host_window, psi_source

    from experts4bit_qlora import census, train
    from experts4bit_qlora.engines import chunked_lm_loss, fast, layer_major
    from experts4bit_qlora.engines import offload as off
    log = os.open(args.out / "events" / f"{name}.jsonl", os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_APPEND, 0o644)
    ran_out, end_of_watch, whose = (lambda e: isinstance(e, torch.cuda.OutOfMemoryError)), lambda: None, {}
    watched = R.watches_the_room(os.environ["TC1_RUN_ID"])

    def error(e):
        return {"error": {"type": type(e).__name__, "code": getattr(e, "error_code", None), "message": str(e)[:900]}} if watched else {}
    if watched:
        from experts4bit_qlora.engines import card_memory
        ran_out, end_of_watch = card_memory.is_out_of_memory, watch_the_room(torch, args.out / f"room_{name}.jsonl", t0)

        def asked(e):                                                 # the trainer asks this of every error before it tries a step again
            whose.clear()
            whose.update(error(e))
            return ran_out(e)
        card_memory.is_out_of_memory = asked
    reset = torch.cuda.reset_peak_memory_stats

    def emit(kind, **fields):
        os.write(log, (json.dumps({"kind": kind, "t": time.monotonic() - t0, **fields}) + "\n").encode())

    def memory():
        """The allocator's peaks since the last call."""
        got = {"allocated": torch.cuda.max_memory_allocated(), "reserved": torch.cuda.max_memory_reserved(),
               "requested": torch.cuda.memory_stats().get("requested_bytes.all.peak")}
        reset()
        return got

    emit("start", name=name, settings={k: getattr(train, k) for k in R.DEFAULTS}, steps=train.STEPS, fast=bool(train.FAST_TRAIN),
         layer_major=bool(train.LAYER_MAJOR), offload=bool(train.OFFLOAD_EXPERTS), attention=bool(train.TRAIN_ATTENTION),
         experts=bool(train.TRAIN_EXPERTS), chunk=[chunked_lm_loss.chunked_lm_loss_requested(), chunked_lm_loss.chunked_lm_loss_min_bytes()],
         allocator=os.environ.get("PYTORCH_CUDA_ALLOC_CONF"), device=list(torch.cuda.mem_get_info()))
    staged_rows(args.work, cfg["rows"])
    # The trainer resets the peak counter once the model is loaded, so its own figure leaves the load out. Every reset is read first.
    torch.cuda.reset_peak_memory_stats = lambda *a, **k: emit("reset", **memory())

    real_enable, real_eval, real_layer_major = fast.enable_fast_train, train.eval_loss, layer_major.layer_major_step
    real_start, real_end, state = census.PhaseClock.step_start, census.PhaseClock.step_end, {"n": 0, "psi": psi_source()}

    def enable_fast_train(model, *a, **k):
        n = real_enable(model, *a, **k)
        adapters = {}
        for q in model.parameters():
            if q.requires_grad:
                adapters[str(q.dtype)] = adapters.get(str(q.dtype), 0) + q.numel()
        emit("fast", patched=n, offloaded=len(off.offload_handles(model)), adapters=adapters)
        return n

    def eval_loss(model, rows):
        t = time.monotonic()
        loss = real_eval(model, rows)
        emit("eval", loss=loss, seconds=time.monotonic() - t, rows=len(rows), **memory())
        return loss

    def layer_major_step(model, *a, **k):
        if hasattr(chunked_lm_loss, "update_logits_limit"):
            state["limit"] = chunked_lm_loss.update_logits_limit(model)
        stats = chunked_lm_loss.CHUNKED_LM_LOSS_STATS
        before = [stats.get(k, 0) for k in ("updates_chunked", "updates_whole")]
        try:
            return real_layer_major(model, *a, **k)
        except RuntimeError as e:
            if ran_out(e):
                emit("allocator", message=str(e)[:900])
            raise
        finally:
            chunked, whole = (stats.get(k, 0) > n for k, n in zip(("updates_chunked", "updates_whole"), before))
            state["all_in_chunks"] = chunked if chunked or whole else None         # what the package chose for this update; None: nothing yet

    def under_way():
        """The step a process died in. The stream counts a step once its rows are used, before the optimizer; between steps it is none."""
        stream = state.get("stream")
        if not stream or not stream.shapes:
            return {"step": state["n"], "of": None, "micro_batches": None}
        return {"step": state["n"], "of": stream.last if stream.done > state["n"] else stream.of, "micro_batches": stream.shapes}

    def step_start(self):
        if "epoch" not in state:                                      # once, also when the first step runs out of memory and is tried again
            emit("ready")
        if state["n"] == R.WARM:
            state["host"] = host_snapshot(psi_path=state["psi"])
        state["epoch"], state["began"], state["all_in_chunks"] = time.time(), time.monotonic() - t0, None
        real_start(self)

    def step_end(self, extra=None):
        real_end(self, extra)
        row, stream = self.steps[-1], state["stream"]
        copies, kernel = [c[4] for c in off._stats().copies], sys.modules["nf4_qlora"].LORA_PAD_WASTE       # the trainer imported it
        padding, kernel["max"] = kernel["max"], 0.0
        off.reset_offload_stats()
        emit("step", i=state["n"], of=stream.last, epoch=state["epoch"], began=state["began"], wall_s=row["step_wall_ms"] / 1e3, loss=row["loss"],
             micro_batches=stream.shapes, tokens=stream.tokens, answer_tokens=stream.answers, budget=stream.budget,
             copies={p: copies.count(p) for p in sorted(set(copies))}, losses=dict(state["losses"]()), calls=order[:],
             logits_limit=state.get("limit"), padding=padding, **memory())
        order.clear()
        state["n"] += 1
        stream.shapes, stream.tokens, stream.answers = [], 0, 0
        if state["n"] == R.WARM + cfg["timed"] > R.WARM:
            emit("host", **host_window(state["host"], host_snapshot(psi_path=state["psi"])))

    counted, order = {k: 0 for k in ("chunked_calls", "small_calls", "stock_calls")}, []

    class InOrder(dict):
        """The package's counters, which also keep the order of the calls."""
        def __setitem__(self, k, v):
            super().__setitem__(k, v)
            if k in counted:
                order.append(k)
    chunked_lm_loss.CHUNKED_LM_LOSS_STATS = InOrder(chunked_lm_loss.CHUNKED_LM_LOSS_STATS)

    def losses():
        """Training forwards since the last step whose loss was chunked, kept whole under the size gate, or kept whole for another reason."""
        now = {k: chunked_lm_loss.CHUNKED_LM_LOSS_STATS[k] for k in counted}
        new = {k: now[k] - counted[k] for k in counted}
        counted.update(now)
        return new
    state["losses"] = losses

    class Stream(train._BatchStream):
        """The trainer's stream. Once the timed steps are done it goes to the registered worst steps of the same run, one after another."""

        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            state["stream"], self.shapes, self.tokens, self.answers, self.of, self.last, self.done = self, [], 0, 0, 0, None, 0
            self.todo = list(table[R.key(name)]["worst"][R.worst_by(name)])
            if update():                                              # after the spare steps, for which the stream is left where it is
                self.todo += ["on" if "worst_of" in cfg else None] * cfg["spare"] + update()["more"]

        def next(self):
            if not self.out and self.done >= R.WARM + cfg["timed"]:   # the first micro-batch of a step after the timed ones
                self.of = None
                at = self.todo.pop(0) if self.todo else None
                if at == "on":                                        # the step after the last one, by its number
                    self.of = self.last + 1
                elif at:
                    self.it, self.buf, self.of = iter(self.data), [], at["step"]
                    self.skip(at["before"])
            out = super().next()
            self.shapes.append(list(out[0].shape))
            rows = self.out[-out[0].shape[0]:]
            self.tokens += sum(len(r["input_ids"]) for r in rows)
            self.answers += sum(t != -100 for r in rows for t in r["labels"])         # those the loss is taken over
            return out

        def commit(self):
            super().commit()
            self.done += 1
            self.last, self.of = self.of, self.done                   # which step of the registered run this one was

        def rewind(self, budget):
            emit("oom", step=self.done, of=self.of, micro_batches=self.shapes, all_in_chunks=state.get("all_in_chunks"), was=self.budget,
                 budget=budget, **whose, **memory())
            whose.clear()
            super().rewind(budget)
            self.shapes, self.tokens, self.answers = [], 0, 0
            half = table.get(R.key(name, budget), {}).get("worst", {})      # from here on the run is another one: its own worst steps
            self.todo = list(half.get(R.worst_by(name), []))
            self.of = None

    census.PhaseClock.step_start, census.PhaseClock.step_end = step_start, step_end
    fast.enable_fast_train, train.eval_loss, layer_major.layer_major_step = enable_fast_train, eval_loss, layer_major_step
    train._BatchStream = Stream
    sys.argv = ["train"]
    try:
        train.main()
    except BaseException as e:
        emit("died", type=type(e).__name__, out_of_memory=ran_out(e), message=str(e)[:900],
             all_in_chunks=state.get("all_in_chunks"), **error(e), **under_way(), **memory())
        raise
    finally:
        end_of_watch()
    emit("end", **memory())
    return 0


# ---- around it ------------------------------------------------------------------------------------------------------
CARD = "clocks.sm,clocks.mem,temperature.gpu,{}.active,memory.used,power.draw"
HOST = "name,driver_version,memory.total,power.limit,power.default_limit,pcie.link.gen.max,pcie.link.width.max"
STATUS = ("VmHWM", "VmRSS", "RssAnon", "RssFile", "RssShmem", "VmSwap")


def smi(query):
    """nvidia-smi's fields for card 0, or []."""
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits", "-i", "0"], capture_output=True, text=True,
                             timeout=10)
    except (OSError, subprocess.SubprocessError):
        return []
    return [p.strip() for p in out.stdout.strip().split("\n")[0].split(",")] if out.returncode == 0 else []


def card_line():
    """[sm, mem, temperature, reasons, MiB in use, W] or None. Drivers before 535 call the reasons by their older name."""
    for reasons in ("clocks_event_reasons", "clocks_throttle_reasons"):
        parts = smi(CARD.format(reasons))
        if len(parts) == 6 and parts[4].isdigit():
            return parts
    return None


def table_kb(path, names):
    """The named lines of a /proc table, in bytes; {} where there is none."""
    try:
        rows = dict(line.split(":", 1) for line in open(path) if ":" in line)
        return {n: int(rows[n].split()[0]) * 1024 for n in names if n in rows}
    except (OSError, ValueError):
        return {}


def run(args):
    """One arm in a fresh process. It always leaves a row in processes.jsonl; what the arm's end means is for the reducer."""
    name, w = args.name, args.out
    idle = card_line()
    for _ in range(30):                                               # the arm before it may still be giving its memory back
        if idle and int(idle[4]) <= R.MAX_USED_MIB:
            break
        time.sleep(1)
        idle = card_line()
    t0, high, device, last = time.monotonic(), {}, [], 0.0
    child = [sys.executable, str(HERE / "cc12_box.py"), "arm", name, "--out", str(w), "--work", str(args.work)]
    if args.python:
        child[:1] = args.python.split("\0")
    with open(w / "logs" / f"{name}.log", "w") as out, open(w / f"card_{name}.txt", "w") as card:
        p, rc = subprocess.Popen(child, stdout=out, stderr=subprocess.STDOUT), None
        while rc is None:
            now, line = int(time.time()), card_line()
            if line:
                card.write(f"{now} {', '.join(line)}\n")
                device.append(int(line[4]))
            seen = {**table_kb(f"/proc/{p.pid}/status", STATUS), **table_kb("/proc/meminfo", ("SwapTotal", "SwapFree", "MemAvailable"))}
            if "SwapTotal" in seen:
                seen["SwapUsed"] = seen.pop("SwapTotal") - seen.pop("SwapFree")
            if "RssAnon" in seen:
                seen["RssAnon+RssShmem"] = seen["RssAnon"] + seen.get("RssShmem", 0)      # what cannot be dropped and read again
            available = seen.pop("MemAvailable", None)
            if available is not None:
                high["MemAvailable_least"] = min(available, high.get("MemAvailable_least", available))
            for k, v in seen.items():
                high[k] = max(v, high.get(k, 0))
            if time.monotonic() - t0 > args.seconds:
                p.kill()
                p.wait()
                rc = 124
                break
            try:
                rc = p.wait(timeout=max(0.05, 1.0 - (time.monotonic() - last)))
            except subprocess.TimeoutExpired:
                last = time.monotonic()
    row = {"name": name, "rc": rc, "seconds": round(time.monotonic() - t0, 1), "idle_mib": int(idle[4]) if idle else None,
           "device_mib": max(device, default=None), "device_samples": len(device), "host": high}
    with open(w / "processes.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    shutil.rmtree(args.work / "runs" / name, ignore_errors=True)
    print(json.dumps(row))
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("pins", "rows", "plan", "fetch", "run", "arm"))
    p.add_argument("name", nargs="?", choices=sorted(R.ARMS))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--seconds", type=float, default=5400.0)
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--python", default="", help=argparse.SUPPRESS)    # the rehearsal's stand-in interpreter
    args = p.parse_args(argv)
    return globals()[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
