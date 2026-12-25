# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""bench/cc12/cc12_run.sh itself, rehearsed on a CPU: real processes of the package trainer on a tiny random Qwen3-MoE with offloaded
experts and layer-major steps, the real row builder, micro-batch table, seek to the worst steps, back-off and reducer, and every exit code.

Stood in for: the install and the download; what only the box can say of itself (its card, versions, commits, link, nvidia-smi, disk and
memory); ``torch.cuda``'s memory figures, streams and events; the trainer's ``DEVICE``; the frozen grouped kernel (the stand-in of
tests/test_lin_measure_smoke.py); and running out of memory, which is raised where a test says. The staged recipe table names the tiny
model's and rows' hashes and counts, and its micro-batch table is frozen from the tiny rows by the kit's own command.
So real memory, real kernels and real time are not covered.

This file is also the sandbox's ``python``: ``python test_cc12_box.py --box-python <arguments>``."""
import hashlib
import importlib.util
import json
import os
import random
import re
import runpy
import shlex
import shutil
import signal
import subprocess
import sys
import time
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
KIT = REPO / "bench" / "cc12"
E4B, NONCE = "e4b0" * 10, "cc12" * 8
BASH = shutil.which("bash") or "/bin/bash"
WORDS = "alpha beta gamma delta red green blue cat dog fish one two three sun moon star river stone".split()
STAGED = ("cc12_run.sh", "cc12_box.py", "cc12_reduce.py", "cc12_recipes.py")
BORROWED = ("p146/p146_box.py", "sapi/sapi_data.py", "common/card_clock.py", "common/card_clock_timed.py")
GB = 10**9
ROWS = 600                                                            # the longer arms' rows: Amendment 1's rule adds a step, as in the real run
PATHS = os.pathsep.join(filter(None, (str(REPO), os.environ.get("PYTHONPATH"))))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---- the tiny checkpoint and rows -----------------------------------------------------------------------------------
def build(root):
    """A tiny Qwen3-MoE with one tensor per expert, as the real checkpoint names them, a byte tokenizer, Alpaca-shaped rows, and
    ToolACE-shaped conversations with the ids and digests SAPI would have frozen for them."""
    import torch
    from safetensors.torch import save_file
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen3MoeConfig, Qwen3MoeForCausalLM
    snap = root / "snap"
    snap.mkdir()
    vocab = {c: i for i, c in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    vocab["<|endoftext|>"] = len(vocab)
    tk = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    tk.decoder = decoders.ByteLevel()
    PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<|endoftext|>").save_pretrained(snap)
    cfg = Qwen3MoeConfig(vocab_size=len(vocab), hidden_size=64, intermediate_size=64, moe_intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=2, num_key_value_heads=2, head_dim=32, num_experts=4, num_experts_per_tok=2,
                         max_position_embeddings=2048, eos_token_id=len(vocab) - 1, pad_token_id=1, bos_token_id=None)
    torch.manual_seed(20261224)
    sd = {}
    for name, w in Qwen3MoeForCausalLM(cfg).to(torch.bfloat16).state_dict().items():
        if m := re.fullmatch(r"(.*\.mlp\.experts)\.(gate_up_proj|down_proj)", name):
            for e in range(4):
                parts = dict(zip(("gate_proj", "up_proj"), w[e].chunk(2))) if m[2] == "gate_up_proj" else {"down_proj": w[e]}
                sd.update({f"{m[1]}.{e}.{k}.weight": v.contiguous().clone() for k, v in parts.items()})
        else:
            sd[name] = w.contiguous().clone()
    save_file(sd, str(snap / "model.safetensors"))
    (snap / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: "model.safetensors" for k in sd}}))
    cfg.save_pretrained(snap)
    r = random.Random(1224)

    def words(a, b):
        return " ".join(r.choice(WORDS) for _ in range(r.randint(a, b)))
    rows = [{"instruction": words(1, 6), "input": "" if i % 3 else words(1, 3), "output": words(1, 20), "text": ""} for i in range(2100)]
    if importlib.util.find_spec("datasets"):
        import pyarrow as pa
        import pyarrow.parquet as pq
        pq.write_table(pa.Table.from_pylist(rows), root / "alpaca.parquet")
    else:                                                             # CI has neither package; the stand-in below reads this back
        (root / "alpaca.parquet").write_text("".join(json.dumps(r) + "\n" for r in rows))
    D = _load("sapi_data", REPO / "bench" / "sapi" / "sapi_data.py")
    talks = [{"system": "You may call: " + json.dumps([{"name": f"f{i}", "description": words(5, 60), "parameters": {
        "properties": {"x": {"type": "string"}}}}]), "conversations": [{"from": "user", "value": words(3, 30)},
        {"from": "assistant", "value": f"[f{i}(x='{r.choice(WORDS)}')]"}]} for i in range(ROWS + 80)]
    (root / "data.json").write_text(json.dumps(talks))
    parts = {"train": range(8, 8 + ROWS), "val": range(8)}
    api = {p: {"ids": [f"api-{i}" for i in ids], "sha256": D.digest([D.api_item(i, talks[i])[0] for i in ids])} for p, ids in parts.items()}
    (root / "sapi_ids.json").write_text(json.dumps({"items": {"api": api}}))


# ---- the sandbox's python -------------------------------------------------------------------------------------------
def _stand_in_datasets(mp):
    """Where the package is not installed: ``load_dataset(kind, data_files=, split=)`` as cc12_box uses it, over JSON lines."""
    if importlib.util.find_spec("datasets"):
        return

    def load_dataset(kind, data_files, split):
        assert kind in ("parquet", "json")
        a, b = re.fullmatch(r"train\[(\d*):(\d+)\]", split).groups()
        rows = [json.loads(x) for x in Path(data_files).read_text(encoding="utf-8").splitlines()]
        return _load("lin_rows", REPO / "tests" / "test_lin_measure_smoke.py")._Rows(rows[int(a or 0):int(b)])
    mp.setitem(sys.modules, "datasets", types.SimpleNamespace(load_dataset=load_dataset))


HELD, LOAD, EVAL, A_TOKEN, CACHE, ROUNDING = 2 * GB, 3 * GB, 4 * GB, 400_000, 700_000_000, 5


def _step_peak(base, micro_batches):
    """What the stand-in allocator holds at most in a step: more for every padded token."""
    return int(base * GB) + A_TOKEN * sum(r * w for r, w in micro_batches)


def _stand_in_cuda(mp, torch, train, base):
    """An allocator whose peak rises with what is run, goes back to what is held when it is reset, and is never what is held now."""
    mem = {"peak": LOAD, "tokens": 0}

    def rise(to):
        mem["peak"] = max(mem["peak"], to)

    def reset(*a, **k):
        mem.update(peak=HELD, tokens=0)
    real_batch, real_eval = train._pad_batch, train.eval_loss

    def pad_batch(rows, *a, **k):
        out = real_batch(rows, *a, **k)
        mem["tokens"] += out[0].numel()
        rise(_step_peak(base, [(1, mem["tokens"])]))
        return out

    def eval_loss(*a, **k):
        rise(EVAL)
        return real_eval(*a, **k)
    mp.setattr(train, "_pad_batch", pad_batch)
    mp.setattr(train, "eval_loss", eval_loss)

    class Event:
        def __init__(self, *a, **k):
            pass

        def record(self, *a):
            pass

        def elapsed_time(self, other):
            return 0.01
    for name in ("synchronize", "empty_cache"):
        mp.setattr(torch.cuda, name, lambda *a, **k: None)
    mp.setattr(torch.cuda, "reset_peak_memory_stats", reset)
    mp.setattr(torch.cuda, "memory_allocated", lambda *a, **k: HELD)
    mp.setattr(torch.cuda, "memory_reserved", lambda *a, **k: HELD + CACHE)
    mp.setattr(torch.cuda, "max_memory_allocated", lambda *a, **k: mem["peak"])
    mp.setattr(torch.cuda, "max_memory_reserved", lambda *a, **k: mem["peak"] + CACHE)
    mp.setattr(torch.cuda, "memory_stats", lambda *a, **k: {"requested_bytes.all.peak": mem["peak"] - ROUNDING})
    mp.setattr(torch.cuda, "mem_get_info", lambda *a, **k: (11 * GB, 12 * GB))
    mp.setattr(torch.cuda, "current_stream", lambda *a, **k: None)
    mp.setattr(torch.cuda, "Event", Event)


def _fault(mp, torch, name, fault):
    """``optimizer``: the first optimizer step runs out of memory. ``step``: so does every layer-major step over 6,000 tokens. ``crash`` and
    ``hang``: the first optimizer step is a defect, or never ends. ``optimizer_3``: the third one runs out of memory. ``by_size``: a package that says it limits an update's whole logits and still
    judges each loss by its own size. ``old_rule``: the same, on a card where an update over the limit runs out of memory. ``driver``: CUDA itself
    runs out while the third step's second micro-batch is built, with the error PyTorch raises for that, and PyTorch when that step is tried again."""
    def raises():
        raise torch.cuda.OutOfMemoryError("CUDA out of memory. A stand-in.")
    if fault == "optimizer":
        mp.setattr(torch.optim.AdamW, "step", lambda *a, **k: raises())
    elif fault == "optimizer_3":
        real, calls = torch.optim.AdamW.step, []
        mp.setattr(torch.optim.AdamW, "step", lambda *a, **k: raises() if calls.append(1) or len(calls) == 3 else real(*a, **k))
    elif fault == "driver":
        import experts4bit_qlora.train as train
        from experts4bit_qlora.engines import layer_major
        real, build, calls, built = layer_major.layer_major_step, train._pad_batch, [], []

        def step(*a, **k):
            return raises() if calls.append(1) or len(calls) == 3 else real(*a, **k)

        def pad_batch(*a, **k):
            if len(calls) == 2 and (built.append(1) or len(built) == 2):
                raise torch.AcceleratorError("CUDA error: out of memory\nA stand-in.")
            return build(*a, **k)
        mp.setattr(layer_major, "layer_major_step", step)
        mp.setattr(train, "_pad_batch", pad_batch)
    elif fault == "crash":
        mp.setattr(torch.optim.AdamW, "step", lambda *a, **k: 1 / 0)
    elif fault == "hang":
        mp.setattr(torch.optim.AdamW, "step", lambda *a, **k: time.sleep(3600))
    elif fault == "step":
        from experts4bit_qlora.engines import layer_major
        real = layer_major.layer_major_step
        mp.setattr(layer_major, "layer_major_step", lambda model, mbs, *a, **k: raises() if sum(
            b["input_ids"].numel() for b in mbs) > 6000 else real(model, mbs, *a, **k))
    elif fault in ("by_size", "old_rule"):
        import cc12_recipes as rule

        from experts4bit_qlora.engines import chunked_lm_loss, layer_major
        real = layer_major._forward
        mp.setattr(chunked_lm_loss, "auto_chunks_update", lambda *a, **k: False)

        def over(mbs):
            shapes = [b["input_ids"].shape for b in mbs]
            return any(rule.kept_whole(shapes, rule.CHUNK_FROM)) and not any(rule.kept_whole(shapes, rule.CHUNK_FROM, rule.LIMIT))
        mp.setattr(layer_major, "_forward", lambda model, inner, cfg, mbs, *a: raises() if fault == "old_rule" and over(mbs) else real(
            model, inner, cfg, mbs, *a))                              # inside the step, once the package has chosen
    else:
        assert not fault, fault


def _stand_in_room(mp, torch, total, free):
    """Amendment 4: a card with ``free`` MiB left, whose copy stream and margin the package makes itself, on a trainer that runs on the CPU."""
    from experts4bit_qlora import loader
    from experts4bit_qlora.engines import card_memory, offload
    real_enable, real_room = loader.enable_expert_offload, card_memory.leave_room_for_the_driver

    def enable(*a, **k):
        offload._prefetch_stream(torch.device("cuda"))                # the package asks for it only where the experts' card is one
        return real_enable(*a, **k)
    mp.setattr(torch.cuda, "Stream", type("Stream", (), {"__init__": lambda self, *a, **k: None}))      # a class: transformers puts it in annotations
    mp.setattr(torch.cuda, "mem_get_info", lambda *a, **k: (free << 20, total))
    mp.setattr(torch.cuda.memory, "get_per_process_memory_fraction", lambda *a, **k: 1.0, raising=False)
    mp.setattr(torch.cuda, "set_per_process_memory_fraction", lambda *a, **k: None)
    mp.setattr(loader, "enable_expert_offload", enable)
    mp.setattr(card_memory, "leave_room_for_the_driver", lambda device: real_room("cuda"))


def _box_python(argv):
    say = json.loads(os.environ["CC12_SMOKE"])
    if argv[:3] == ["-m", "pip", "install"]:
        return say.get("pip", 0)
    if argv[0] == "-c":
        sys.path.insert(0, os.getcwd())
        exec(compile(argv[1], "<cc12_run.sh>", "exec"), {"__name__": "__main__"})
        return 0
    mp, tiny = pytest.MonkeyPatch(), Path(say["tiny"])
    command = argv[1] if Path(argv[0]).name == "cc12_box.py" else "reduce"
    sys.path.insert(0, os.getcwd())
    rule = _load("cc12_recipes", Path("cc12_recipes.py"))
    if command in ("plan", "arm"):
        _stand_in_datasets(mp)
    if command == "pins":
        import importlib.metadata as md

        import p146_box
        import torch

        import experts4bit_qlora  # noqa: F401  (bitsandbytes asks for CUDA at import: before the stand-in)
        commit = {"experts4bit-qlora": say.get("installed", os.environ["E4B_SHA"]),         # pip records what it was asked for
                  "grouped-nf4-gemm": os.environ["GNF4_SHA"]}
        distribution, version = md.distribution, md.version
        mp.setattr(md, "distribution", lambda n: types.SimpleNamespace(
            read_text=lambda f: json.dumps({"vcs_info": {"commit_id": commit[n]}})) if n in commit else distribution(n))
        mp.setattr(md, "version", lambda n: rule.VERSIONS.get(n) or version(n))
        mp.setattr(torch, "__version__", rule.VERSIONS["torch"])
        mp.setattr(torch.cuda, "is_available", lambda: say.get("cuda", True))
        mp.setattr(torch.cuda, "device_count", lambda: 1)
        mp.setattr(torch.cuda, "get_device_name", lambda *a: say.get("card", "NVIDIA GeForce RTX 3060"))
        mp.setattr(torch.cuda, "get_device_properties", lambda *a: types.SimpleNamespace(total_memory=int(say.get("gib", 11.8) * 2**30)))
        mp.setattr(p146_box, "h2d_pinned_gbps", lambda: say.get("link", 11.0))
    if command in ("rows", "fetch"):
        import huggingface_hub
        snap = Path(os.environ["CC12_ROOT"]) / "hub" / rule.REVISION

        def snapshot_download(repo, revision, allow_patterns, **k):
            assert (repo, revision) == (rule.MODEL, rule.REVISION)
            if command == say.get("fetch_fails"):
                raise OSError("a stand-in for a refused download")
            snap.mkdir(parents=True, exist_ok=True)
            for p in (tiny / "snap").iterdir():
                if any(p.match(x) for x in allow_patterns):
                    shutil.copy(p, snap / p.name)
            return str(snap)
        mp.setattr(huggingface_hub, "snapshot_download", snapshot_download)
        mp.setattr(huggingface_hub, "hf_hub_download", lambda repo, file, **k: str(tiny / Path(file).name.replace(
            Path(rule.ALPACA["file"]).name, "alpaca.parquet")))
        mp.setattr(time, "sleep", lambda s: None)
    if command == "plan" and say.get("other_rows"):
        with open(Path(argv[argv.index("--work") + 1]) / "tools.jsonl", "r+") as f:
            f.write('{"instruction": "x')                             # another first row, of the same length
    if command == "run":                                              # its child is this interpreter too
        argv = [*argv, "--python", "\0".join((sys.executable, str(Path(__file__).resolve()), "--box-python"))]
    if command == "arm":
        import torch
        name = argv[2]
        box = _load("cc12_box_env", Path("cc12_box.py"))
        os.environ.update(box.environment(name, Path(argv[argv.index("--work") + 1])))   # as cc12_box sets it, before the import
        import experts4bit_qlora.train as train
        from experts4bit_qlora.engines import chunked_lm_loss
        _stand_in_cuda(mp, torch, train, say.get("base", {}).get(name, 5.0))
        mp.setattr(chunked_lm_loss, "AUTO_MIN_LOGITS_BYTES", rule.GATE)                   # the tiny model's logits are small too
        mp.setattr(chunked_lm_loss, "UPDATE_LOGITS_CARD_SHARE", rule.SHARE)
        if rule.amended(os.environ["TC1_RUN_ID"]):                    # on a CPU no update is judged as a whole
            mp.setattr(chunked_lm_loss, "_card_bytes", lambda device: int(say["gib"] * 2**30))
        mp.setattr(train, "DEVICE", "cpu")
        _load("lin_standins", REPO / "tests" / "test_lin_measure_smoke.py").install_fused_standin(mp)
        if rule.watches_the_room(os.environ["TC1_RUN_ID"]):
            _stand_in_room(mp, torch, int(say["gib"] * 2**30), say.get("free_mib", 300))
        _fault(mp, torch, name, say.get("fault", {}).get(name))
    sys.argv = list(argv)
    runpy.run_path(argv[0], run_name="__main__")
    return 0


# ---- the sandbox ----------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    pytest.importorskip("bitsandbytes")
    pytest.importorskip("nf4_qlora", reason="the fused path needs grouped-nf4-gemm")
    root = tmp_path_factory.mktemp("cc12_tiny")
    build(root)
    stage(root / "stage", root)
    # The table of the tiny rows' micro-batches, frozen by the kit's own command.
    work = root / "work"
    work.mkdir()
    (work / "model").symlink_to(root / "snap")
    (work / "alpaca.parquet").symlink_to(root / "alpaca.parquet")
    env = {**os.environ, "PYTHONPATH": PATHS, "HF_DATASETS_CACHE": str(root / "cache"), "CC12_SMOKE": json.dumps({"tiny": str(root)})}
    kit = root / "stage"
    subprocess.run([sys.executable, "-c", f"import cc12_box as B; from pathlib import Path; B.write_tools(Path({str(work)!r}), "
                    f"{str(root / 'data.json')!r})"], cwd=kit, env=env, check=True)
    subprocess.run([sys.executable, str(Path(__file__).resolve()), "--box-python", "cc12_box.py", "plan", "--freeze", "--out", str(root),
                    "--work", str(work)], cwd=kit, env=env, check=True)
    return root


def stage(w, tiny):
    """The box's flat folder, with the tiny model and rows registered in its recipe table."""
    w.mkdir(parents=True)
    for f in (*(KIT / n for n in STAGED), *(REPO / "bench" / n for n in BORROWED), tiny / "sapi_ids.json"):
        shutil.copy(f, w / f.name)
    for f in (tiny / "stage").glob("cc12_steps*.json"):
        shutil.copy(f, w / f.name)
    text, rule = (w / "cc12_recipes.py").read_text(), _load("cc12_recipes", w / "cc12_recipes.py")
    for old, new in ((rule.CONFIG_SHA256, _sha(tiny / "snap" / "config.json")), (rule.ALPACA["sha256"], _sha(tiny / "alpaca.parquet")),
                     (rule.TOOLS["sha256"], _sha(tiny / "data.json")), (rule.PACKAGE_SHA256, rule.package_digest(REPO / "experts4bit_qlora")),
                     (rule.UPDATED_PACKAGE_SHA256, rule.package_digest(REPO / "experts4bit_qlora")),
                     (rule.SET_PACKAGE_SHA256, rule.package_digest(REPO / "experts4bit_qlora")),
                     (rule.ROOM_PACKAGE_SHA256, rule.package_digest(REPO / "experts4bit_qlora")),
                     ("0.1, 5.0, 5.0\n", "0.1, 5.0, 0.5\n"),                # a busy test machine
                     ("GATE = 1 << 30", f"GATE = {1767 * 4 * 257}"), ("SHARE = 5 ", "SHARE = 2956 "),       # 1,767 tokens again, and 2.4 of those
                     ("LAYERS = 48", "LAYERS = 2"), ("WARM, TIMED = 2, 32", "WARM, TIMED = 2, 8"),
                     ("VOCAB = 151_936", "VOCAB = 257"), ('(("train", 3000), ("val", 64))', f'(("train", {ROWS}), ("val", 8))'),
                     ('"N_TRAIN": "3000"', f'"N_TRAIN": "{ROWS}"')):
        if old == new:                                            # this tree has one of the registered packages
            continue
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    (w / "cc12_recipes.py").write_text(text)


def rehearse(root, tiny, left=36000, env=None, interrupt=None, **say):
    w = root / "tc1"
    stage(w, tiny)
    if (more := say.pop("added_steps", None)) is not None:            # what the driver staged as Amendment 1's table
        (w / "cc12_steps_update.json").write_text(more)
    (root / "bin").mkdir()
    (root / "meminfo").write_text(f"MemTotal: {say.pop('ram_gib', 60) * 2**20} kB\n")
    for name, gib in say.pop("cgroup", {}).items():
        (root / "cgroup" / name).parent.mkdir(parents=True, exist_ok=True)
        (root / "cgroup" / name).write_text(f"{gib * 2**30}\n")
    shims = {"python": f'exec {shlex.quote(sys.executable)} {shlex.quote(str(Path(__file__).resolve()))} --box-python "$@"',
             "git": "exit 0", "df": f"echo Avail; echo {say.pop('free_gb', 500)}G",
             "nvidia-smi": 'case "$*" in *event_reasons*) exit 6;; *throttle_reasons*) '     # a driver that knows only the older name
                           f"echo 1777, 7300, 61, 0x0000000000000004, {say.pop('idle_mib', 12)}, 165.5;; "
                           "*) echo a card, 550.1, 12288, 170.00, 170.00, 4, 16;; esac"}
    if not sys.platform.startswith("linux"):
        shims["timeout"] = 'shift; exec "$@"'                         # Linux runs its own
    for name, body in shims.items():
        (root / "bin" / name).write_text(f"#!/bin/sh\n{body}\n")
        (root / "bin" / name).chmod(0o755)
    full = {"PATH": f"{root / 'bin'}:/usr/bin:/bin", "HOME": str(root), "PYTHONPATH": PATHS, "CC12_ROOT": str(root), "TC1_RUN_NONCE": NONCE,
            "TC1_DEADLINE_EPOCH": str(int(time.time()) + left), "TC1_RUN_ID": "cc12-3060-1", "TC1_BOX": "A", "E4B_SHA": E4B,
            "GNF4_SHA": "5216f9fb2b9ebf3d0d26c0e5ed2151172e7dad5d", "OMP_NUM_THREADS": "1", "CC12_MEMINFO": str(root / "meminfo"),
            "CC12_CGROUP": str(root / "cgroup"),
            "CC12_SMOKE": json.dumps({"tiny": str(tiny), **say}), **(env or {})}
    p = subprocess.Popen([BASH, "cc12_run.sh"], cwd=w, env=full, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, start_new_session=True)
    if interrupt:
        while not (w / interrupt).exists():
            assert p.poll() is None, p.stdout.read()
            time.sleep(0.1)
        os.killpg(p.pid, signal.SIGTERM)
    said = p.communicate(timeout=1800)[0][-4000:]
    assert (w / f"TC1_EXIT_CODE.{NONCE}").read_text().strip() == str(p.returncode), said
    assert (w / f"TC1_SUCCESS.{NONCE}").exists() == (p.returncode == 0) and (w / f"TP_DONE.{NONCE}").exists(), said
    return p.returncode, w, said


@pytest.fixture(scope="module")
def rehearsals(tiny, tmp_path_factory):
    """The two long rehearsals, at the same time: each has its own folder and processes, and shares only what it reads."""
    with ThreadPoolExecutor(2) as pool:
        yield {"whole": pool.submit(rehearse, tmp_path_factory.mktemp("whole"), tiny),
               "short": pool.submit(rehearse, tmp_path_factory.mktemp("short"), tiny, base={"long": 8.5},
                                    fault={"default": "optimizer", "long_auto": "step", "stock": "crash"}),
               **{f"updated {f}": pool.submit(rehearse, tmp_path_factory.mktemp("updated"), tiny, fault={"long_auto": f}, **UPDATED)
                  for f in ("", "by_size", "old_rule", "optimizer_3")},
               **{f"set {f}": pool.submit(rehearse, tmp_path_factory.mktemp("set"), tiny, fault={"long_set": f}, **SET) for f in ("", "old_rule")},
               "set 3060": pool.submit(rehearse, tmp_path_factory.mktemp("set"), tiny, **SET_3060),
               "set room": pool.submit(rehearse, tmp_path_factory.mktemp("room"), tiny, **ROOM),
               "set driver": pool.submit(rehearse, tmp_path_factory.mktemp("room"), tiny, fault={"long_set": "driver"}, free_mib=100, **ROOM_3060)}


def _peaks_are_the_allocators(w, name, base):
    """Every peak the arm wrote down is the one the stand-in allocator had there: the load's, the evaluations' and each step's own."""
    events = [json.loads(x) for x in (w / "events" / f"{name}.jsonl").read_text().splitlines()]
    for e in events:
        want = {"reset": LOAD, "eval": EVAL, "end": HELD}.get(e["kind"])
        if e["kind"] == "step":
            want = _step_peak(base, e["micro_batches"])
        if want is not None:
            assert (e["allocated"], e["reserved"], e["requested"]) == (want, want + CACHE, want - ROUNDING), (name, e)
    return [e for e in events if e["kind"] == "step"]


def test_the_whole_box_run(rehearsals):
    rc, w, said = rehearsals["whole"].result()
    assert (w / "verdict.json").exists(), said
    v = json.loads((w / "verdict.json").read_text())
    assert rc == 0 and v["verdict"] == "READ", (said, v)
    assert {n: a["verdict"] for n, a in v["arms"].items()} == dict.fromkeys(("default", "long", "long_auto", "stock"), "FITS"), v
    assert v["stock_over_default"] > 0 and v["arms"]["default"]["time"]["timed_steps"] == 8
    for name, a in v["arms"].items():
        steps = _peaks_are_the_allocators(w, name, 5.0)
        timed = 0 if name == "long_auto" else 8
        parts = {"load": LOAD, "evaluations": EVAL, "timed_steps": max(s["allocated"] for s in steps[:2 + timed]),
                 "worst_steps": max(s["allocated"] for s in steps[2 + timed:])}
        assert a["peak_by_part"] == parts and a["peak"]["allocated"] == max(parts.values()), (name, a)
        assert a["peak"]["reserved"] == a["peak"]["allocated"] + CACHE and a["peak"]["whole_card_at_least"] == 12 * 2**20
        assert ("time_verdict" in a) == bool(timed) and a["with_a_desktop"]["room"]
    watched = (w / "card_default.txt").read_text().splitlines()       # as tests/test_cc12_kit.py gives them to the reducer
    assert watched and all(re.fullmatch(r"\d{10} 1777, 7300, 61, 0x0000000000000004, 12, 165\.5", x) for x in watched), watched[:3]
    if sys.platform.startswith("linux"):
        assert all(v["arms"][n]["host_memory"]["VmHWM"] > 2**27 and "VmSwap" in v["arms"][n]["host_memory"] for n in v["arms"])
    assert all(0 < t["answer_tokens_a_s"] < t["tokens_a_s"] for t in (v["arms"][n]["time"] for n in ("default", "long", "stock")))
    assert v["arms"]["default"]["time"]["run_steps"] == 1000 and v["arms"]["long"]["time"]["run_rows"] >= ROWS
    assert all(len(v["arms"][n]["worst"]) >= 3 for n in v["arms"])
    assert all(x["padding"] >= 1 for a in v["arms"].values() for x in a["worst"])            # the kernel counted, step by step


def test_running_out_of_memory_is_a_reading_and_the_later_arms_still_run(rehearsals):
    rc, w, said = rehearsals["short"].result()
    v = json.loads((w / "verdict.json").read_text())
    a = v["arms"]
    assert rc == 0 and v["verdict"] == "READ", (said, v)
    assert {n: (x["verdict"], x.get("how")) for n, x in a.items()} == {
        "default": ("DOES_NOT_FIT", "ran out of memory and died"), "long": ("DOES_NOT_FIT", "held more than the bar"),
        "long_auto": ("DOES_NOT_FIT", "backed off to a smaller token budget"), "stock": ("VOID", None)}
    assert "ZeroDivisionError" in a["stock"]["why"]
    assert max(s["allocated"] for s in _peaks_are_the_allocators(w, "long", 8.5)) == a["long"]["peak"]["allocated"] > 11 * GB
    assert a["long_auto"]["token_budget"] == {"asked": 2048, "settled": 1024} and a["long_auto"]["ran_out"]["backed_off_to"] == [1024]
    assert "time" not in a["default"] and "time" not in a["long_auto"] and "stock_over_default" not in v


def _updated(rehearsals, fault):
    rc, w, said = rehearsals[f"updated {fault}"].result()
    v = json.loads((w / "verdict.json").read_text())
    assert rc == 0 and v["verdict"] == "READ" and list(v["arms"]) == ["long_auto"], (said, v)
    assert [json.loads(x)["name"] for x in (w / "processes.jsonl").read_text().splitlines()] == ["long_auto"]
    return v["arms"]["long_auto"], w


def test_amendment_1_reads_the_step_that_ran_out_and_the_recipe(rehearsals):
    a, w = _updated(rehearsals, "")
    got, more = a["the_step_that_ran_out"], json.loads((w / "cc12_steps_update.json").read_text())["more"]
    assert (a["verdict"], got["reading"], got["counts_match_after_the_first_step"]) == ("FITS", "CURED", True), a
    assert got["steps"][2]["step"] == got["step"] and got["steps"][2]["chunked"] == 4 > sum(
        r * c >= 1767 for r, c in got["micro_batches"])                                            # by size alone fewer would be in chunks
    assert more and [s["step"] for s in got["steps"][-len(more):]] == [x["step"] for x in more]
    assert all(s["the_same_ones"] for s in got["steps"])              # the self-checking first step too: its own four calls come last
    assert len(got["steps"]) == a["steps_taken"] and {s["chunked"] for s in got["steps"]} - {4}     # and not every step is chunked
    _peaks_are_the_allocators(w, "long_auto", 5.0)


def test_amendment_1_names_a_pass_that_was_not_the_new_rules(rehearsals):
    a, _ = _updated(rehearsals, "by_size")
    got = a["the_step_that_ran_out"]
    assert (a["verdict"], got["reading"], got["counts_match_after_the_first_step"]) == ("FITS", "PASSED_WITH_WHOLE_LOGITS", False), a


def test_amendment_1_reads_a_step_that_still_runs_out(rehearsals):
    a, _ = _updated(rehearsals, "old_rule")
    assert (a["verdict"], a["the_step_that_ran_out"]["reading"], a["token_budget"]["settled"]) == ("DOES_NOT_FIT", "RAN_OUT", 1024), a
    assert a["ran_out"]["of"] == a["the_step_that_ran_out"]["step"] and a["ran_out"]["after_steps"] == 2
    assert a["the_step_that_ran_out"]["to_be_all_in_chunks"] is False                              # that package judges each loss by its own size


def test_amendment_1_reads_a_step_that_dies_after_its_losses(rehearsals):
    """In the optimizer the trainer has no answer to an out-of-memory, and its stream has already counted the step."""
    a, _ = _updated(rehearsals, "optimizer_3")
    got = a["the_step_that_ran_out"]
    assert (a["verdict"], a["how"], got["reading"]) == ("DOES_NOT_FIT", "ran out of memory and died", "RAN_OUT"), a
    assert got["step"] not in (2, 3)                                  # nor could a count of steps pass for its number
    assert got["to_be_all_in_chunks"] is True and a["ran_out"]["of"] == got["step"] and a["ran_out"]["micro_batches"] == got["micro_batches"]


def _set(rehearsals, fault):
    rc, w, said = rehearsals[f"set {fault}"].result()
    v = json.loads((w / "verdict.json").read_text())
    assert rc == 0 and v["verdict"] == "READ" and list(v["arms"]) == ["long_set"], (said, v)
    assert [json.loads(x)["name"] for x in (w / "processes.jsonl").read_text().splitlines()] == ["long_set"]
    return v["arms"]["long_set"], [e for e in map(json.loads, (w / "events" / "long_set.jsonl").read_text().splitlines()) if e["kind"] == "step"]


def test_amendment_2_runs_the_same_steps_with_every_loss_in_chunks(rehearsals):
    a, steps = _set(rehearsals, "")
    _, w = _updated(rehearsals, "")
    before = [e for e in map(json.loads, (w / "events" / "long_auto.jsonl").read_text().splitlines()) if e["kind"] == "step"]
    last = max(k for k, s in enumerate(before) if s["of"] is None) - 6                               # of the worst steps: six follow it, then the added ones
    numbers = [s["of"] if s["of"] is not None else before[last]["of"] + k - last for k, s in enumerate(before)]
    assert a["verdict"] == "FITS" and [(s["of"], s["micro_batches"], s["budget"]) for s in steps] == [
        (n, s["micro_batches"], 2048) for n, s in zip(numbers, before)]
    assert all(s["losses"]["small_calls"] == s["losses"]["stock_calls"] == 0 for s in steps) and {s["losses"]["chunked_calls"] for s in steps[1:]} == {4}
    assert {s["logits_limit"] for s in steps} == {None}               # the setting decides, not the rule


def test_amendment_3_runs_the_same_on_the_other_card(rehearsals):
    a, steps = _set(rehearsals, "3060")
    b, before = _set(rehearsals, "")
    assert a["verdict"] == b["verdict"] == "FITS" and json.loads((rehearsals["set 3060"].result()[1] / "pins.json").read_text())["card"] == "NVIDIA GeForce RTX 3060"
    same = ("of", "micro_batches", "budget", "losses", "calls", "loss")
    assert [[s[k] for k in same] for s in steps] == [[s[k] for k in same] for s in before]


def test_amendment_2_names_the_step_that_ran_out_with_the_setting(rehearsals):
    a, steps = _set(rehearsals, "old_rule")                           # the stand-in card runs out at the step that did before
    b, _ = _updated(rehearsals, "old_rule")
    assert (a["verdict"], a["ran_out"]["of"], a["ran_out"]["after_steps"], a["ran_out"]["where"]) == (
        "DOES_NOT_FIT", b["ran_out"]["of"], 2, "in this step"), a
    assert [s["budget"] for s in steps[:3]] == [2048, 2048, 1024]


def test_amendment_4_runs_the_same_steps_and_watches_what_stays_free(rehearsals):
    a, steps = _set(rehearsals, "room")
    b, before = _set(rehearsals, "")
    same = ("of", "micro_batches", "budget", "losses", "calls", "loss")
    assert a["verdict"] == "FITS" and [[s[k] for k in same] for s in steps] == [[s[k] for k in same] for s in before]         # the watch changes nothing
    r, w = a["room"], rehearsals["set room"].result()[1]
    assert (r["reading"], r["least_free"], r["package"]["margin"]) == ("KEPT", 300 << 20, 256 << 20) and r["longest_gap_s"] < 5, r
    assert r["package"]["cap"] == r["package"]["total"] - r["package"]["outside"] - (256 << 20) and r["samples"] > 5
    assert r["package"]["free"] == 300 << 20
    assert set(r["around"]) == {"stream", "margin", "backward"} and "room" not in b
    rows = [json.loads(x) for x in (w / "room_long_set.jsonl").read_text().splitlines()]
    assert [x["kind"] for x in rows if "kind" in x] == ["stream", "margin", "kept", "backward"]        # each once, over all the steps
    end = next(json.loads(x)["t"] for x in (w / "events" / "long_set.jsonl").read_text().splitlines() if json.loads(x)["kind"] == "end")
    assert max(x["t"] for x in rows if "kind" not in x) <= end                                         # no look at a card the process has left


def test_amendment_4_reads_cudas_own_out_of_memory_as_running_out(rehearsals):
    a, steps = _set(rehearsals, "driver")
    assert (a["verdict"], a["how"]) == ("DOES_NOT_FIT", "backed off to a smaller token budget"), a
    assert (a["ran_out"]["of"], a["ran_out"]["after_steps"], a["ran_out"]["where"]) == (steps_named(rehearsals)[2], 2, "in this step")
    assert a["ran_out"]["message"].startswith("CUDA error: out of memory") and [s["budget"] for s in steps[:3]] == [2048, 2048, 512]
    assert (a["ran_out"]["whose_error"], a["ran_out"]["every_error"], a["ran_out"]["times"]) == ("CUDA", ["CUDA", "PyTorch"], 2)
    assert len(a["ran_out"]["micro_batches"]) == 1                    # it ran out while the second was made
    assert (a["room"]["reading"], a["room"]["least_free"], a["room"]["package"]["free"]) == ("NOT_KEPT", 100 << 20, 100 << 20)


def steps_named(rehearsals):
    return [s["of"] for s in _set(rehearsals, "")[1]]


UPDATED = {"env": {"TC1_RUN_ID": "cc12-5070u-1"}, "card": "NVIDIA GeForce RTX 5070", "gib": 11.5}
SET = {**UPDATED, "env": {"TC1_RUN_ID": "cc12-5070c-1"}}
ROOM = {**UPDATED, "env": {"TC1_RUN_ID": "cc12-5070m-1"}}
SET_3060 = {"env": {"TC1_RUN_ID": "cc12-3060c-1"}, "card": "NVIDIA GeForce RTX 3060", "gib": 11.63}
ROOM_3060 = {**SET_3060, "env": {"TC1_RUN_ID": "cc12-3060m-1"}}


@pytest.mark.parametrize("more,code,why", [
    ({**UPDATED, "card": "NVIDIA GeForce RTX 3060"}, 12, "the pins"),
    ({**UPDATED, "gib": 11.0}, 12, "the pins"),                       # its limit would be another one
    ({**UPDATED, "added_steps": ""}, 9, "was not staged"),
    ({**SET, "added_steps": ""}, 9, "was not staged"),
    ({**SET, "card": "NVIDIA GeForce RTX 3060"}, 12, "the pins"),
    ({**SET_3060, "card": "NVIDIA GeForce RTX 5070"}, 12, "the pins"),
    ({**SET_3060, "added_steps": ""}, 9, "was not staged"),
    ({**ROOM, "added_steps": ""}, 9, "was not staged"),
    ({**ROOM_3060, "added_steps": ""}, 9, "was not staged"),
    ({**ROOM_3060, "card": "NVIDIA GeForce RTX 5070"}, 12, "the pins"),
    ({**UPDATED, "added_steps": '{"more": [], "spare": []}'}, 19, "not the registered ones"),
    ({"env": {"SEQ": "64"}}, 9, "settings already in the environment: SEQ"),
    ({"env": {"LAYER_MAJOR": "0"}}, 9, "settings already in the environment: LAYER_MAJOR"),
    ({"env": {"PYTORCH_CUDA_ALLOC_CONF": "x"}}, 9, "PYTORCH_CUDA_ALLOC_CONF"),
    ({"free_gb": 80}, 13, "90 GB"),
    ({"ram_gib": 32}, 18, "32 GiB of host memory"),
    ({"cgroup": {"memory.max": 36}}, 18, "36 GiB of host memory"),
    ({"cgroup": {"memory/memory.limit_in_bytes": 31}}, 18, "31 GiB of host memory"),
    ({"pip": 1}, 9, "the install"),
    ({"installed": "0" * 40}, 9, "the pins"),
    ({"env": {"GNF4_SHA": "0" * 40}}, 9, "the pins"),
    ({"cuda": False}, 18, "the pins"),
    ({"card": "NVIDIA GeForce RTX 5070"}, 12, "the pins"),
    ({"env": {"TC1_RUN_ID": "cc12-5090-1"}}, 12, "the pins"),
    ({"gib": 7.8}, 12, "the pins"),
    ({"gib": 15.7}, 12, "the pins"),
    ({"link": 3.0}, 18, "the pins"),
    ({"idle_mib": 900}, 18, "the pins"),
    ({"fetch_fails": "rows"}, 15, "the rows or the tokenizer"),
    ({"other_rows": True}, 19, "not the registered ones"),
    ({"fetch_fails": "fetch"}, 15, "the checkpoint"),
    ({"left": 500}, 29, "stock not started")])
def test_a_box_that_cannot_give_a_reading_says_why(tiny, tmp_path, more, code, why):
    rc, w, said = rehearse(tmp_path, tiny, **more)
    assert rc == code and why in (w / "summary.txt").read_text(), said
    assert (w / "logs" / "fetch.log").exists() == (why in ("the checkpoint", "stock not started"))      # nothing big was paid for before
    assert not list((w / "events").iterdir())


def test_a_required_arm_that_hangs_is_cut_and_the_box_is_not_read(tiny, tmp_path):
    rc, w, said = rehearse(tmp_path, tiny, left=75, env={"CC12_RESERVE_S": "5", "CC12_LEAST_S": "5"}, fault={"default": "hang"})
    v = json.loads((w / "verdict.json").read_text())
    assert rc == 29 and v["arms"]["default"] == {"verdict": "VOID", "why": "cut at its time limit"}, (said, v)
    assert {v["arms"][n]["verdict"] for n in ("long", "long_auto", "stock")} == {"NOT_RUN"}


def test_an_interrupted_box_says_so(tiny, tmp_path):
    rc, w, said = rehearse(tmp_path, tiny, interrupt="events/default.jsonl", fault={"default": "hang"})
    assert rc == 130 and not (w / "verdict.json").exists(), said


if __name__ == "__main__" and sys.argv[1:2] == ["--box-python"]:
    sys.exit(_box_python(sys.argv[2:]))
