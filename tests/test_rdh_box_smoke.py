# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane RDH's box script and reducer, run end to end on a CPU (bench/rdh/, RDH-PREREG.md, #2278).

The real ``rdh_box.main`` runs all eight registered segments, in the order A N N A N A A N, on a tiny random 2-layer
Qwen3-MoE: the load with experts offloaded and ``enable_fast_train``, the warm-up with layer-major's drift guard and
XMB's split guard, the speed run with its Williams order, the trajectory stash and the optimizer step, the held-out
loss. The real ``rdh_reduce`` then reads the eight records. Both kinds of segment run THIS tree (one process cannot hold
two releases; the box's release-specific branch is the call without ``moe_group`` at A, which this tree accepts too).
What is stood in for, and nothing else:
- grouped-nf4-gemm's kernels: the stand-in package of ``tests/test_down_skip.py``;
- CUDA itself: ``torch.cuda``'s synchronize, memory, event, stream and sync-debug calls are no-ops, and the box's device
  is the CPU;
- the tokenizer: a character tokenizer; the model's dtype: fp32, nothing pinned;
- the step counts: 4 steps (2 warm, 2 timed) at sequence 64 (the reducer reads the same counts);
- a fresh process per segment: the module-level counters a new process would start from are reset between segments.
It checks that the records bind: RPX's plan and dispatch counts per arm, the stagings, step 0's bit-equal pairs, the
trajectory arm, and that the reducer reads the run VALID with every question answered."""
import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
tr = pytest.importorskip("transformers")
pytest.importorskip("safetensors")

REPO = Path(__file__).resolve().parents[1]
RDH = REPO / "bench" / "rdh"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_down_skip as tds  # noqa: E402


@pytest.fixture(autouse=True)
def _the_synchronous_staging_path(monkeypatch):
    """This lane's registered stagings are the synchronous path's: backward prefetch and the backward index cache, on by
    default in layer_major_step since lanes BIX (#2303) and BXS (#2307), are set off here."""
    monkeypatch.setenv("E4B_BACKWARD_PREFETCH", "0")
    monkeypatch.setenv("E4B_BACKWARD_INDEX_CACHE", "0")

VOCAB = 97
STEPS = 4


def _module(name):
    spec = importlib.util.spec_from_file_location(name, RDH / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _checkpoint(d):
    from safetensors.torch import save_file
    torch.manual_seed(0)
    model = tr.Qwen3MoeForCausalLM(tr.Qwen3MoeConfig(
        hidden_size=128, intermediate_size=256, moe_intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, head_dim=32, num_experts=8, num_experts_per_tok=2, vocab_size=VOCAB, decoder_sparse_step=1,
        mlp_only_layers=[], max_position_embeddings=160))
    new = {}
    for key, v in model.state_dict().items():
        if key.endswith("experts.gate_up_proj"):
            base = key[: -len("gate_up_proj")]
            for e in range(v.shape[0]):
                g, u = v[e].chunk(2, dim=0)
                new[f"{base}{e}.gate_proj.weight"], new[f"{base}{e}.up_proj.weight"] = g, u
        elif key.endswith("experts.down_proj"):
            base = key[: -len("down_proj")]
            for e in range(v.shape[0]):
                new[f"{base}{e}.down_proj.weight"] = v[e]
        else:
            new[key] = v
    new = {key: v.to(torch.bfloat16).contiguous().clone() for key, v in new.items()}
    os.makedirs(d, exist_ok=True)
    save_file(new, os.path.join(d, "model.safetensors"))
    with open(os.path.join(d, "model.safetensors.index.json"), "w") as f:
        json.dump({"weight_map": {key: "model.safetensors" for key in new}}, f)
    model.config.save_pretrained(d)


class _Event:
    """``torch.cuda.Event`` for the offload census on a CPU: every interval reads 0 ms."""

    def __init__(self, *a, **k):
        pass

    def record(self, *a, **k):
        pass

    def synchronize(self):
        pass

    def query(self):
        return True

    def elapsed_time(self, other):
        return 0.0


class _Tok:
    eos_token = "~"
    pad_token_id = 0

    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": [1 + ord(c) % (VOCAB - 1) for c in text]}


@pytest.fixture
def cpu_box(monkeypatch, tmp_path):
    q, r = tds._stub_modules()
    monkeypatch.setitem(sys.modules, "nf4_qlora", q)
    monkeypatch.setitem(sys.modules, "nf4_route", r)
    for var in ("E4B_FUSED_ROPE", "E4B_FUSED_RMSNORM", "E4B_TRAIN_FUSE_QKV", "E4B_CHUNKED_LM_LOSS"):
        monkeypatch.setenv(var, "0")
    for var in ("E4B_DOWN_SKIP", "E4B_ROUTE_PLAN_REUSE", "E4B_CKPT_OFFLOAD", "GNF4_TRAIN_GEMM", "E4B_ABSMAX_DQ",
                "E4B_TRAIN_DETERMINISTIC", "E4B_TRAIN_DET_GATHER"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("E4B_OFFLOAD_STATS", "0")      # the box sets it to 1 itself; monkeypatch restores it afterwards
    monkeypatch.setenv("E4B_SHA", "a" * 40)
    # The box records whether the token gather's module was imported (`in sys.modules`). On a box each segment is a fresh
    # process; here the box runs inside pytest, so an earlier test file's import would read True. Hide it for this test.
    monkeypatch.delitem(sys.modules, "experts4bit_qlora.engines.hybrid_train", raising=False)
    for name, fn in (("synchronize", lambda *a, **k: None), ("reset_peak_memory_stats", lambda *a, **k: None),
                     ("max_memory_allocated", lambda *a, **k: 0), ("memory_allocated", lambda *a, **k: 0),
                     ("empty_cache", lambda *a, **k: None), ("set_sync_debug_mode", lambda *a, **k: None),
                     ("get_device_name", lambda *a, **k: "cpu (smoke test)"), ("Event", _Event),
                     ("current_stream", lambda *a, **k: None)):
        monkeypatch.setattr(torch.cuda, name, fn)
    monkeypatch.setattr(tr.AutoTokenizer, "from_pretrained", staticmethod(lambda *a, **k: _Tok()))
    from experts4bit_qlora import loader
    real_load = loader.load_moe_4bit_streaming
    monkeypatch.setattr(loader, "load_moe_4bit_streaming",
                        lambda path, dev, dt, **kw: real_load(path, "cpu", torch.float32, **{**kw, "pin": False}))
    from experts4bit_qlora.engines import down_skip, route_plan
    box, red = _module("rdh_box"), _module("rdh_reduce")
    real_encode = box.P.encode
    monkeypatch.setattr(box, "DEVICE", "cpu")
    monkeypatch.setattr(box.P, "encode", lambda tok, ex, seq=64: real_encode(tok, ex, seq=seq))
    monkeypatch.setattr(box, "STEPS", STEPS)
    monkeypatch.setattr(box, "TIMED", STEPS - box.WARM)
    monkeypatch.setattr(red, "STEPS", STEPS)
    monkeypatch.setattr(red, "TIMED", STEPS - red.WARM)
    model = tmp_path / "rdh-tiny"
    _checkpoint(str(model))
    g = torch.Generator().manual_seed(1)
    words = ["alpha", "beta", "gamma", "delta", "sigma", "omega"]
    rows = [{"instruction": " ".join(words[int(i)] for i in torch.randint(0, 6, (3,), generator=g)), "input": "",
             "output": " ".join(words[int(i)] for i in torch.randint(0, 6, (4,), generator=g))} for _ in range(400)]
    (tmp_path / "data.json").write_text(json.dumps(rows))
    down_skip.reset_down_skip()
    route_plan.reset_route_plan_reuse()
    yield box, red, model, tmp_path
    down_skip.reset_down_skip()
    route_plan.reset_route_plan_reuse()


def test_eight_segments_and_the_reducer_end_to_end(cpu_box):
    box, red, model, tmp = cpu_box
    out = tmp / "out"
    out.mkdir()
    from experts4bit_qlora.engines import ckpt_offload, route_plan
    for k, rel in enumerate(box.SEGMENTS, 1):
        ckpt_offload.CKPT_OFFLOAD_STATS["layers"] = 0                   # what a fresh process starts from
        route_plan.reset_route_plan_reuse()
        assert box.main(["--release", rel, "--segment", str(k), "--model", str(model), "--data", str(tmp / "data.json"),
                         "--outdir", str(out)]) == 0
    segs, missing = red.load(str(out))
    assert not missing
    for k, s in segs.items():
        assert s["error"] is None, (k, s["error"])
        assert s["hybrid_train_imported"] is False, k                 # the token gather's module is off this path
        assert s["heldout"] is not None and s["speed"]["adapter_sha_end"] != s["speed"]["adapter_sha_at_start"]
    n2 = segs[2]["speed"]["steps"]
    for st in n2:                                                      # the trajectory arm is B, wherever B ran
        assert st["order"][st["trajectory_position"] - 1] == "B" and st["stash_bytes"] > 0
    for st in segs[1]["speed"]["steps"]:
        assert st["trajectory_position"] == 1 and st["order"] == ["A"] * 4
    # A and N run the same tree here, from the same snapshot, so their trajectories (A's and B's) are the same bytes
    assert segs[1]["speed"]["adapter_sha_end"] == segs[2]["speed"]["adapter_sha_end"]
    guard = [c for c in segs[2]["warmup"]["calls"] if c["arm"] == "C"][0]["guard"]
    assert guard is not None and guard["moe_group"] == 4
    v = red.reduce(segs, missing, segs[2]["versions"]["e4b"], rehearsal=True)
    assert v["verdict"] == "VALID", v["reasons"]
    assert v["n_layers"] == 2 and set(v["Q"]) == {"Q1", "Q2", "Q3", "Q4"}
    assert v["reporting"]["step0"]["A_equals_B"] is True and v["reporting"]["snapshot_equal_across_releases"] is True
    # the reducer's binding is not vacuous here: one reused plan fewer on one presentation VOIDs the run
    segs[5]["speed"]["steps"][3]["presentations"][0]["rpr"]["built"] += 1
    assert red.reduce(segs, missing, "x", rehearsal=True)["verdict"] == "VOID"
