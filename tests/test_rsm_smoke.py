# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""bench/rsm/rsm_run.sh itself, rehearsed on a CPU: twelve real training processes of a tiny random OLMoE, with the real SIGKILLs,
the real snapshots and resumes, the real refusal and the real reducer.

Stood in for: the install and the download; what only the box can say of itself (its card, its versions, its commits);
``torch.cuda``'s memory figures; the trainer's ``DEVICE``; ``datasets``, where it is not installed; and, in the deterministic runs, the frozen grouped kernel (the stand-in of
tests/test_lin_measure_smoke.py). Four registered constants are edited in the staged reducer: the tiny model's and the made-up
rows' hashes, the trainer's (today's ``train.py`` and ``resume.py`` are rehearsed, not the two files the lane ran), and the number of
CUDA random states, which is none here. So CUDA's random state and real kernels are not covered.

This file is also the sandbox's ``python``: ``python test_rsm_smoke.py --box-python <arguments>``."""
import hashlib
import importlib.util
import json
import os
import random
import re
import runpy
import shlex
import shutil
import subprocess
import sys
import time
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
KIT = REPO / "bench" / "rsm"
E4B, NONCE = "e4b0" * 10, "25a1" * 8
BASH = shutil.which("bash") or "/bin/bash"
WORDS = "alpha beta gamma delta red green blue cat dog fish one two three sun moon star river stone".split()


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---- the tiny checkpoint and rows -----------------------------------------------------------------------------------
def build(root):
    """A tiny OLMoE with one tensor per expert, as the real checkpoint names them, a byte tokenizer, and Alpaca-shaped rows."""
    import torch
    from safetensors.torch import save_file
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import OlmoeConfig, OlmoeForCausalLM, PreTrainedTokenizerFast
    snap = root / "snap"
    snap.mkdir()
    vocab = {c: i for i, c in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    vocab["<|endoftext|>"] = len(vocab)
    tk = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    tk.decoder = decoders.ByteLevel()
    PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<|endoftext|>").save_pretrained(snap)
    cfg = OlmoeConfig(vocab_size=len(vocab), hidden_size=64, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=4, num_experts=8, num_experts_per_tok=2, max_position_embeddings=512, attention_dropout=0.0,
                      eos_token_id=len(vocab) - 1, pad_token_id=1, bos_token_id=None)
    torch.manual_seed(20261223)
    sd = {}
    for name, w in OlmoeForCausalLM(cfg).to(torch.bfloat16).state_dict().items():
        if m := re.fullmatch(r"(.*\.mlp\.experts)\.(gate_up_proj|down_proj)", name):
            for e in range(8):
                parts = dict(zip(("gate_proj", "up_proj"), w[e].chunk(2))) if m[2] == "gate_up_proj" else {"down_proj": w[e]}
                sd.update({f"{m[1]}.{e}.{k}.weight": v.contiguous().clone() for k, v in parts.items()})
        else:
            sd[name] = w.contiguous().clone()
    save_file(sd, str(snap / "model.safetensors"))
    (snap / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: "model.safetensors" for k in sd}}))
    cfg.save_pretrained(snap)
    r = random.Random(1223)
    rows = [{"instruction": f"List {r.choice(WORDS)} things.", "input": "" if i % 3 else "now", "text": "",
             "output": " ".join(r.choice(WORDS) for _ in range(r.randint(3, 18)))} for i in range(400)]
    if importlib.util.find_spec("datasets"):
        import pyarrow as pa
        import pyarrow.parquet as pq
        pq.write_table(pa.Table.from_pylist(rows), root / "rows.parquet")
    else:                                                             # CI has neither package; the stand-in below reads this back
        (root / "rows.parquet").write_text(json.dumps(rows))


# ---- the sandbox's python -------------------------------------------------------------------------------------------
def _stand_in_cuda(mp, torch):
    for name in ("synchronize", "reset_peak_memory_stats", "empty_cache"):
        mp.setattr(torch.cuda, name, lambda *a, **k: None)
    for name in ("memory_allocated", "max_memory_allocated"):
        mp.setattr(torch.cuda, name, lambda *a, **k: 5 << 30)


def _stand_in_datasets(mp):
    """Where the package is not installed: ``load_dataset("parquet", data_files=, split=)`` as the trainer's encoder uses it."""
    if importlib.util.find_spec("datasets"):
        return

    def load_dataset(kind, data_files, split):
        assert kind == "parquet"
        a, b = re.fullmatch(r"train\[(\d*):(\d+)\]", split).groups()
        return _load("lin_rows", REPO / "tests" / "test_lin_measure_smoke.py")._Rows(json.loads(Path(data_files).read_text())[int(a or 0):int(b)])
    mp.setitem(sys.modules, "datasets", types.SimpleNamespace(load_dataset=load_dataset))


def _box_python(argv):
    if argv[:3] == ["-m", "pip", "install"]:
        return int(os.environ.get("RSM_SMOKE_PIP_RC", "0"))
    if argv[0] == "-c":
        exec(compile(argv[1], "<rsm_run.sh>", "exec"), {"__name__": "__main__"})
        return 0
    mp, tiny = pytest.MonkeyPatch(), Path(os.environ["RSM_SMOKE_TINY"])
    command = argv[1] if argv[0] == "rsm_box.py" else "reduce"
    if command in ("pins", "arm"):
        for k in ("causal_conv1d", "fla", "mamba_ssm"):
            mp.setitem(sys.modules, k, None)
    if command == "pins":
        import importlib.metadata as md

        import torch

        import experts4bit_qlora  # noqa: F401  (bitsandbytes asks for CUDA at import: before the stand-in)
        rule = _load("rsm_rule", Path("rsm_reduce.py"))
        commit = {"experts4bit-qlora": os.environ.get("RSM_SMOKE_INSTALLED", os.environ["E4B_SHA"]), "grouped-nf4-gemm": rule.GNF4_SHA}
        distribution, version = md.distribution, md.version
        mp.setattr(md, "distribution", lambda n: types.SimpleNamespace(
            read_text=lambda f: json.dumps({"vcs_info": {"commit_id": commit[n]}})) if n in commit else distribution(n))
        mp.setattr(md, "version", lambda n: rule.VERSIONS.get(n) or version(n))
        mp.setattr(torch, "__version__", rule.VERSIONS["torch"])
        mp.setattr(torch.cuda, "is_available", lambda: True)
        mp.setattr(torch.cuda, "device_count", lambda: 1)
        mp.setattr(torch.cuda, "get_device_name", lambda *a: "a CPU")
        mp.setattr(torch.cuda, "get_device_properties", lambda *a: types.SimpleNamespace(
            total_memory=int(os.environ.get("RSM_SMOKE_GIB", "24")) << 30))
    if command == "fetch":
        import huggingface_hub
        rule = _load("rsm_rule", Path("rsm_reduce.py"))
        snap = Path(os.environ["RSM_ROOT"]) / "hub" / rule.REVISION

        def snapshot_download(repo, revision, **k):
            assert (repo, revision) == (rule.MODEL, rule.REVISION)
            return str(snap if snap.exists() else shutil.copytree(tiny / "snap", snap))
        mp.setattr(huggingface_hub, "snapshot_download", snapshot_download)
        mp.setattr(huggingface_hub, "hf_hub_download", lambda *a, **k: str(tiny / "rows.parquet"))
    if command == "arm":
        import torch
        name = argv[2]
        sys.path.insert(0, os.getcwd())
        box = _load("rsm_box_env", Path("rsm_box.py"))
        os.environ.update(box.environment(name, Path(argv[argv.index("--work") + 1])))   # as rsm_box sets it, before the import
        import experts4bit_qlora.train as train
        _stand_in_cuda(mp, torch)
        _stand_in_datasets(mp)
        mp.setattr(train, "DEVICE", "cpu")
        if train.FAST_TRAIN:
            _load("lin_standins", REPO / "tests" / "test_lin_measure_smoke.py").install_fused_standin(mp)
        if name in os.environ.get("RSM_SMOKE_BREAK", "").split(","):    # a resume that forgets one thing
            from experts4bit_qlora import resume
            real = resume.restore

            def forgetful(*a, **k):
                rng = torch.get_rng_state()
                done = real(*a, **k)
                torch.set_rng_state(rng)
                return done
            resume.restore = forgetful
    sys.argv = list(argv)
    runpy.run_path(argv[0], run_name="__main__")
    return 0


# ---- the sandbox ----------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    pytest.importorskip("bitsandbytes")
    pytest.importorskip("nf4_qlora", reason="the deterministic runs need grouped-nf4-gemm")
    root = tmp_path_factory.mktemp("rsm_tiny")
    build(root)
    return root


def _rehearse(root, tiny, left=36000, **more):
    w = root / "tc1"
    for d in (w, root / "bin"):
        d.mkdir(parents=True)
    for name in ("rsm_run.sh", "rsm_box.py", "rsm_reduce.py"):
        shutil.copy(KIT / name, w / name)
    text = (w / "rsm_reduce.py").read_text()
    code = {n: _sha(REPO / "experts4bit_qlora" / n) for n in ("train.py", "resume.py")} | more.pop("code", {})
    for old, new in (*((rf'"{re.escape(n)}": "[0-9a-f]{{64}}"', f'"{n}": "{x}"') for n, x in code.items()),
                     (r'CONFIG_SHA256 = "[0-9a-f]{64}"', f'CONFIG_SHA256 = "{_sha(tiny / "snap" / "config.json")}"'),
                     (r'DATA_SHA256 = "[0-9a-f]{64}"', f'DATA_SHA256 = "{_sha(tiny / "rows.parquet")}"'),
                     (r"MIN_CUDA_STATES = 22, 1", "MIN_CUDA_STATES = 22, 0")):
        text, n = re.subn(old, new, text)
        assert n == 1, old
    (w / "rsm_reduce.py").write_text(text)
    shims = {"python": f'exec {shlex.quote(sys.executable)} {shlex.quote(str(Path(__file__).resolve()))} --box-python "$@"',
             "git": "exit 0", "df": f"echo Avail; echo {more.pop('free', 500)}G"}
    if not sys.platform.startswith("linux"):
        shims["timeout"] = 'shift; exec "$@"'                         # Linux runs its own
    for name, body in shims.items():
        (root / "bin" / name).write_text(f"#!/bin/sh\n{body}\n")
        (root / "bin" / name).chmod(0o755)
    env = {"PATH": f"{root / 'bin'}:/usr/bin:/bin", "HOME": str(root), "PYTHONPATH": str(REPO), "RSM_ROOT": str(root),
           "TC1_RUN_NONCE": NONCE, "TC1_DEADLINE_EPOCH": str(int(time.time()) + left), "TC1_RUN_ID": "rsm-cpu", "TC1_BOX": "A",
           "E4B_SHA": E4B, "GNF4_SHA": "5216f9fb2b9ebf3d0d26c0e5ed2151172e7dad5d", "RSM_SMOKE_TINY": str(tiny), "OMP_NUM_THREADS": "2",
           **{k: str(v) for k, v in more.items()}}
    done = subprocess.run([BASH, "rsm_run.sh"], cwd=w, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=1800)
    said = done.stdout[-3000:] + done.stderr[-2000:]
    assert (w / f"TC1_EXIT_CODE.{NONCE}").read_text().strip() == str(done.returncode), said
    assert (w / f"TC1_SUCCESS.{NONCE}").exists() == (done.returncode == 0) and (w / f"TP_DONE.{NONCE}").exists(), said
    return done.returncode, w, said


@pytest.fixture(scope="module")
def rehearsals(tiny, tmp_path_factory):
    """The two long rehearsals, at the same time: each has its own folder and processes, and shares only the checkpoint it reads."""
    with ThreadPoolExecutor(2) as pool:
        runs = {"whole": pool.submit(_rehearse, tmp_path_factory.mktemp("whole"), tiny),
                "forgetful": pool.submit(_rehearse, tmp_path_factory.mktemp("forgetful"), tiny, left=899,
                                         RSM_SMOKE_BREAK="A2,X,B2")}
        yield runs


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_the_whole_box_run(rehearsals):
    rc, w, said = rehearsals["whole"].result()
    assert (w / "verdict.json").exists(), said
    v = json.loads((w / "verdict.json").read_text())
    assert rc == 0 and v["verdict"] == "RESUMES", (said, v)
    assert v["stock"]["read"] == v["det"]["read"] == "IDENTICAL"       # on a CPU the two whole runs are alike, so all are
    d = v["stock"]["distance"]
    assert d["W1-W2"] == d["W1-A2"] == d["W1-B2"] == 0 < d["W1-X"]
    rows = [json.loads(x) for x in (w / "processes.jsonl").read_text().splitlines()]
    assert [(r["name"], r["rc"]) for r in rows] == [("W1", 0), ("W2", 0), ("A1", 137), ("REFUSE", 1), ("A2", 0), ("X", 0), ("B1", 137),
                                                    ("B2", 0), ("D1", 0), ("D2", 0), ("E1", 137), ("E2", 0)]
    assert v["stock"]["rows_into_the_pass"]["A2"] and v["det"]["rows_into_the_pass"]["E2"]      # both lie inside a pass
    half = w.parent / "rsm-work" / "runs" / "B1" / "resume.pt.tmp"
    assert not half.exists()                                            # B2's own snapshots replaced the half-written file
    assert not [p for p in w.rglob("*") if p.suffix in (".pt", ".safetensors")]     # nothing big is copied back


def test_a_resume_that_forgets_the_random_state_is_broken(rehearsals):
    """In every resumed process, the control among them, as a defect of the feature would be."""
    rc, w, said = rehearsals["forgetful"].result()
    v = json.loads((w / "verdict.json").read_text())
    assert rc == 0 and v["verdict"] == "BROKEN", (said, v)
    assert "A2: rng_cpu of the resumed run is not what was saved" in v["stock"]["why"]
    assert v["det"]["why"] == ["not run: too little time was left"]


@pytest.mark.parametrize("more,code,why", [
    ({"SAVE_EVERY": 3}, 9, "settings already in the environment: SAVE_EVERY"), ({"E4B_ABSMAX_DQ": 0}, 9, "E4B_ABSMAX_DQ"),
    ({"free": 20}, 13, "40 GB"), ({"RSM_SMOKE_PIP_RC": 1}, 9, "install"), ({"RSM_SMOKE_INSTALLED": "0" * 40}, 9, "pins"),
    ({"code": {"train.py": "0" * 64}}, 9, "pins"), ({"code": {"resume.py": "0" * 64}}, 9, "pins"),
    ({"RSM_SMOKE_GIB": 16}, 12, "card"), ({"RSM_SMOKE_GIB": 80}, 12, "card")])
def test_a_wrong_box_is_refused_before_the_fetch(tiny, tmp_path, more, code, why):
    rc, w, said = _rehearse(tmp_path, tiny, **more)
    assert rc == code and why in (w / "summary.txt").read_text(), said
    assert not (w / "logs" / "fetch.log").exists()


if __name__ == "__main__" and sys.argv[1:2] == ["--box-python"]:
    sys.exit(_box_python(sys.argv[2:]))
