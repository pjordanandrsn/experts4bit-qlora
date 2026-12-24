# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""NMOE's kit for real on a tiny CPU model in the released layout: the cuts, one process per arm through the package trainer
and loader, generation, and the verdict. Also whether a cut checkpoint loads as the same model with fewer experts to pick."""

import functools
import importlib.util
import json
import os
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
TINY = dict(MODULES=2, EXPERTS={"orig256": 8, "rec128": 4, "razor128": 4, "rec256": 8}, BATCHES=(4, 2), REPEAT=2, MIN_BASE=-1.0,
            MAX_FLIPS=1.0)
ORDER = [[5, 0, 7, 2, 1, 3, 4, 6], [3, 6, 1, 0, 2, 4, 5, 7]]


def helper(name):
    spec = importlib.util.spec_from_file_location("nmoe_" + name, ROOT / "tests" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build(root):
    """The tiny checkpoint of LIN's rehearsal renamed to the released layout, and a slightly moved copy as the release."""
    import torch
    from safetensors.torch import load_file, save_file

    text = helper("test_lin_measure_smoke").build_tiny(root)
    weights = load_file(text / "model.safetensors")
    config = json.loads((text / "config.json").read_text())
    for who, move in (("original", 0.0), ("nested", 0.02)):
        snap = root / who
        snap.mkdir()
        for f in text.glob("token*"):
            (snap / f.name).write_bytes(f.read_bytes())
        part = {n.replace("model.", "model.language_model.", 1) if n.startswith("model.") else n: (t + move * t.roll(1, -1)).contiguous()
                for n, t in weights.items()}
        save_file(part, snap / "model.safetensors", metadata={"format": "pt"})
        (snap / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict.fromkeys(part, "model.safetensors")}))
        (snap / "config.json").write_text(json.dumps(
            {"architectures": ["Qwen3_5MoeForConditionalGeneration"], "model_type": "qwen3_5_moe", "text_config": config}))
    (root / "nested" / "expert_order.json").write_text(json.dumps({"order": ORDER}))
    (root / "razor.json").write_text(json.dumps({"main_0": [0, 1, 2, 3], "main_1": [2, 3, 4, 7]}))
    assert torch.equal(weights["model.layers.0.mlp.gate.weight"], load_file(root / "original" / "model.safetensors")[
        "model.language_model.layers.0.mlp.gate.weight"])


def shrink(mp):
    from bench.nmoe import nmoe_cut as C
    from bench.nmoe import nmoe_reduce as R

    sapi = helper("test_sapi_smoke")
    for k, v in sapi.SMALL.items():
        mp.setattr(R.base, k, v)
    for k, v in TINY.items():
        mp.setattr(R, k, v)
    mp.setattr(R.base, "frozen_ids", lambda: {t: [it["id"] for it in p["test"]] for t, p in sapi.tiny_items().items()})
    mp.setattr(R, "launched", lambda out: R.read(out / "launch.json"))      # the pins are the box's; tests/test_nmoe.py covers them
    mp.setattr(R, "expert_bytes", functools.partial(R.expert_bytes, layers=2, hidden=64, inter=64))
    return C, R


def child(arm, snapshot, out, batch=None):
    mp = pytest.MonkeyPatch()
    fx = helper("test_lin_measure_smoke")
    for k in fx.KERNELS:
        mp.setitem(sys.modules, k, None)
    import torch

    torch.set_num_threads(2)
    shrink(mp)
    from bench.nmoe import nmoe_run
    from bench.sapi import sapi_run

    sapi_run.environment("sql", snapshot, out / f"trainer-{arm}")
    fx.install_standins(mp)
    fx.install_fused_standin(mp)
    from transformers import AutoTokenizer

    from experts4bit_qlora import train
    mp.setattr(train, "DEVICE", "cpu")
    load = AutoTokenizer.from_pretrained

    def with_template(*a, **k):
        tok = load(*a, **k)
        tok.chat_template = "{% for m in messages %}<u>{{ m['content'] }}</u>{% endfor %}<a>"
        return tok
    mp.setattr(AutoTokenizer, "from_pretrained", with_template)
    items = helper("test_sapi_smoke").tiny_items()
    if arm == "launch":                                             # ``snapshot`` is the folder that holds both checkpoints
        sapi_run.write(out / "launch.json", dict(schema=sapi_run.rule.SCHEMA, **nmoe_run.models(types.SimpleNamespace(
            original=snapshot / "original", nested=snapshot / "nested", razor=snapshot / "razor.json"), items)))
        return
    bound = nmoe_run.bound
    mp.setattr(nmoe_run, "bound", lambda *a: dict(bound(*a), allocated=1, peak=1))              # no card to read
    nmoe_run.measure(torch, train, items, types.SimpleNamespace(arm=arm, snapshot=snapshot, out=out, device="cpu", cap=6, batch=batch))


def start(*argv):
    env = helper("test_lin_measure_smoke")._inherited_env()
    env.update(HF_HUB_OFFLINE="1", OMP_NUM_THREADS="2", PYTHONPATH=os.pathsep.join([str(ROOT), env.get("PYTHONPATH", "")]))
    r = subprocess.run([sys.executable, __file__, *map(str, argv)], cwd=ROOT, env=env, timeout=280, text=True, capture_output=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-5000:]
    return r.stdout


@pytest.fixture()
def tiny(tmp_path):
    for dep in ("torch", "transformers", "bitsandbytes", "safetensors"):
        pytest.importorskip(dep)
    start("build", tmp_path)
    (tmp_path / "out" / "passes").mkdir(parents=True)
    return tmp_path


def test_the_whole_run(tiny, monkeypatch):
    pytest.importorskip("nf4_qlora")
    C, R = shrink(monkeypatch)
    from bench.nmoe import nmoe_run

    pins = {k: {"config_sha256": C.sha(tiny / k / "config.json")} for k in ("original", "nested")}
    monkeypatch.setattr(R, "SOURCE", {a: pins["nested" if a.startswith("rec") else "original"] for a in R.ARMS})
    monkeypatch.setattr(R, "KEEP", {"rec128": C.sha(tiny / "nested" / "expert_order.json"), "razor128": C.sha(tiny / "razor.json")})
    args = types.SimpleNamespace(original=tiny / "original", nested=tiny / "nested", razor=tiny / "razor.json", scratch=tiny / "scratch",
                                 out=tiny / "out", deadline=time.time() + 1e5)
    names = json.loads((tiny / "original" / "model.safetensors.index.json").read_text())["weight_map"]
    monkeypatch.setattr(R, "COMPARED", sum(not n.startswith("mtp.") for n in names))
    start("arm", "launch", tiny, args.out)
    told = json.loads((args.out / "launch.json").read_text())
    assert told["keep"] == R.KEEP and told["prompts"]["original"] == told["prompts"]["nested"]
    assert told["original"] == dict(pins["original"], revision="original") and told["nested"]["config_sha256"] == pins["nested"]["config_sha256"]
    seen = []

    def call(arm, snapshot, batch, seconds):
        seen.append((arm, batch, sorted(p.name for p in args.scratch.glob("*"))))
        start("arm", arm, snapshot, args.out, *([batch] if batch else []))
    nmoe_run.arms(args, call)
    assert seen == [("orig256", None, []), ("rec128", 4, ["rec128"]), ("razor128", 4, ["razor128"]), ("rec256", 4, [])]
    doc = R.reduce_dir(args.out)
    assert doc["verdict"] in ("PASS", "DROP_MATCHED", "DROP_TRAILS") and "not_read" not in doc and doc["batch"] == 4, doc
    assert len(list((args.out / "passes").glob("*.json"))) == 10 and not list(args.scratch.glob("*"))
    held = {a: json.loads((args.out / f"arm-{a}.json").read_text())["expert_bytes"] for a in R.ARMS}
    assert held == {a: R.expert_bytes(n) for a, n in R.EXPERTS.items()}
    text = {a: [r["text"] for t in R.TASKS for r in json.loads((args.out / "passes" / f"{a}-chat-{t}.json").read_text())["rows"]]
            for a in R.ARMS}
    assert text["orig256"] != text["rec128"] != text["razor128"]                # the arms are different models
    # An arm that loaded the wrong size is refused by its own process, and by the reducer when only the label is wrong.
    with pytest.raises(AssertionError, match="not the arm's expert count"):
        start("arm", "rec128", tiny / "nested", tiny / "wrong")
    arm = json.loads((args.out / "arm-rec128.json").read_text())
    (args.out / "arm-rec128.json").write_text(json.dumps(dict(arm, cut=json.loads((args.out / "arm-razor128.json").read_text())["cut"])))
    assert R.reduce_dir(args.out)["verdict"] == "VOID"


def test_a_cut_is_the_same_model_with_fewer_experts_to_pick(tiny):
    got = json.loads(start("logits", tiny).split("LOGITS ")[1])
    assert got["experts"] == [4, 4] and got["nf4_equal"] and got["router_equal"], got
    assert got["against_restricted"] == 0 < got["against_whole"], got            # routing the whole model over the kept rows is the cut
    assert "checkpoint holds (8, 64) but the model declares (4, 64)" in got["config_only"], got
    assert "not the arm's expert count" in got["router_only"], got              # whole stacks behind a cut router: only the kit sees it


def logits(root):
    """The cut against the whole model routed over the kept experts only, on e4b's loader and transformers' forward."""
    import torch

    from bench.nmoe import nmoe_cut as C
    from bench.nmoe import nmoe_run
    from bench.nmoe import nmoe_reduce as R
    from experts4bit_qlora.loader import load_moe_4bit_streaming
    from experts4bit_qlora.lora import ExpertsLoRA

    fx = helper("test_lin_measure_smoke")
    for k in fx.KERNELS:
        sys.modules[k] = None
    torch.set_num_threads(2)
    order, src = root / "nested" / "expert_order.json", root / "nested"
    C.cut(src, root / "cut", order, 4)
    keep = C.keep_sets(order, 2, 8, 4)
    whole, small = (load_moe_4bit_streaming(str(p), "cpu", torch.bfloat16, 2, 4)[0].eval() for p in (src, root / "cut"))
    mods = [[m.base for m in x.modules() if isinstance(m, ExpertsLoRA)] for x in (whole, small)]
    gates = [[m for n, m in x.named_modules() if n.endswith("mlp.gate")] for x in (whole, small)]
    out = {"experts": [m.num_experts for m in mods[1]],
           "nf4_equal": all(torch.equal(getattr(a, n).reshape(8, -1)[k], getattr(b, n).reshape(4, -1)) for a, b, k in zip(*mods, keep)
                            for n in ("gate_up_proj", "down_proj", "gate_up_absmax", "down_absmax")),
           "router_equal": all(torch.equal(a.weight[k], b.weight) for a, b, k in zip(*gates, keep))}
    x = torch.randint(0, 200, (2, 24), generator=torch.Generator().manual_seed(0))

    def run(model):
        with torch.no_grad():
            return model(input_ids=x, use_cache=False).logits.float()
    plain, got = run(whole), run(small)

    def only(k):                                                   # on the kept rows themselves, so tied scores break the same way
        def hook(module, args, result):
            w, i = torch.softmax(result[0][..., k], -1, dtype=torch.float).topk(2, -1)
            return result[0], (w / w.sum(-1, keepdim=True)).to(result[1].dtype), torch.tensor(k)[i]
        return hook
    for g, k in zip(gates[0], keep):
        g.register_forward_hook(only(k))
    out.update(against_restricted=float((run(whole) - got).abs().max()), against_whole=float((plain - got).abs().max()))

    # A config that disagrees with the tensors: the loader refuses the router; with only the stacks wrong, the kit has to.
    from safetensors.torch import load_file, save_file
    good = json.loads((src / "config.json").read_text())
    bad = json.loads((root / "cut" / "config.json").read_text())
    (src / "config.json").write_text(json.dumps(bad))
    try:
        load_moe_4bit_streaming(str(src), "cpu", torch.bfloat16, 2, 4)
        out["config_only"] = "loaded"
    except Exception as e:
        out["config_only"] = str(e)
    t = load_file(src / "model.safetensors")
    for n in list(t):
        if n.endswith("mlp.gate.weight"):
            t[n] = t[n][:4].clone()
    save_file(t, src / "model.safetensors", metadata={"format": "pt"})
    R.MODULES, R.EXPERTS = 2, {"rec128": 4}
    try:
        m, _ = load_moe_4bit_streaming(str(src), "cpu", torch.bfloat16, 2, 4)
        nmoe_run.bound(m, "rec128", src)
        out["router_only"] = "loaded"
    except Exception as e:
        out["router_only"] = f"{type(e).__name__}: {e}"
    (src / "config.json").write_text(json.dumps(good))
    print("LOGITS " + json.dumps(out))


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(Path(sys.argv[2]))
    elif sys.argv[1] == "logits":
        logits(Path(sys.argv[2]))
    else:
        Path(sys.argv[4], "passes").mkdir(parents=True, exist_ok=True)
        child(sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]), *map(int, sys.argv[5:]))
