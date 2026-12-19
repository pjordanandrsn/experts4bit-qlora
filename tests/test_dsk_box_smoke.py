# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane DSK's box script and reducer, run end to end on a CPU (bench/dsk/, DSK-PREREG.md).

The real ``dsk_box.run`` drives a tiny random 2-layer Qwen3-MoE named ``dsk-tiny`` (the dry fixture's name and layer
count) through the whole registered sequence: the load with experts offloaded, the warm-up with the module probes, the
census, the eight speed arms and the eight-arm identity probe under the deterministic mode. The real ``dsk_reduce``
then reads what it wrote. What is stood in for, and nothing else:
- grouped-nf4-gemm's kernels: the stand-in package of ``tests/test_down_skip.py`` (CUDA and Triton);
- CUDA itself: ``torch.cuda``'s synchronize, memory, event, stream and sync-debug calls are no-ops, and ``pad`` keeps
  tensors on the CPU;
- the tokenizer: a character tokenizer; AdamW 8-bit: torch's AdamW;
- the step counts: 2 warm and 1 timed step per arm, at sequence 128 (the reducer reads the same counts).
It checks that the box's records bind (every on step skips every recompute, no arm probes, the flag is read once per
backward), that the warm-up probes both modules, and that P1 reads HELD with the last layer's adapters byte-equal."""
import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
tr = pytest.importorskip("transformers")
pytest.importorskip("bitsandbytes")
pytest.importorskip("safetensors")

REPO = Path(__file__).resolve().parents[1]
DSK = REPO / "bench" / "dsk"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_down_skip as tds  # noqa: E402

VOCAB = 97


def _module(name):
    spec = importlib.util.spec_from_file_location(name, DSK / f"{name}.py")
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
    # The box runs in this process, and it writes os.environ itself (E4B_DOWN_SKIP per arm, E4B_OFFLOAD_STATS,
    # E4B_TRAIN_DETERMINISTIC). monkeypatch restores only what it set: delenv of an absent variable records nothing, so
    # the box's E4B_DOWN_SKIP=1 outlived this test and turned the skip on for every later one. The whole environment is
    # put back as it was instead.
    environ = dict(os.environ)
    # On the box the process is fresh: ckpt_offload's counters start at zero. In the suite they hold every earlier test's
    # layers (and a stale "skipped"), and the reducer requires exactly this model's 2.
    from experts4bit_qlora.engines import ckpt_offload
    ckpt_stats = dict(ckpt_offload.CKPT_OFFLOAD_STATS)
    ckpt_offload.CKPT_OFFLOAD_STATS.clear()
    ckpt_offload.CKPT_OFFLOAD_STATS.update(layers=0, skipped=None)
    q, r = tds._stub_modules()
    monkeypatch.setitem(sys.modules, "nf4_qlora", q)
    monkeypatch.setitem(sys.modules, "nf4_route", r)
    for var in ("E4B_FUSED_ROPE", "E4B_FUSED_RMSNORM", "E4B_TRAIN_FUSE_QKV", "E4B_CHUNKED_LM_LOSS"):
        monkeypatch.setenv(var, "0")
    for var in ("E4B_DOWN_SKIP", "E4B_ROUTE_PLAN_REUSE", "E4B_CKPT_OFFLOAD", "GNF4_TRAIN_GEMM", "E4B_ABSMAX_DQ"):
        monkeypatch.delenv(var, raising=False)
    # the box's deterministic probe sets these in os.environ; monkeypatch restores them afterwards
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    monkeypatch.setenv("E4B_TRAIN_DET_GATHER", "1")
    monkeypatch.setenv("E4B_TRAIN_DETERMINISTIC", "0")
    monkeypatch.setenv("E4B_OFFLOAD_STATS", "0")
    monkeypatch.setenv("E4B_SHA", "a" * 40)
    for name, fn in (("synchronize", lambda *a, **k: None), ("reset_peak_memory_stats", lambda *a, **k: None),
                     ("max_memory_allocated", lambda *a, **k: 0), ("memory_allocated", lambda *a, **k: 0),
                     ("empty_cache", lambda *a, **k: None), ("set_sync_debug_mode", lambda *a, **k: None),
                     ("get_device_name", lambda *a, **k: "cpu (smoke test)"), ("Event", _Event),
                     ("current_stream", lambda *a, **k: None)):
        monkeypatch.setattr(torch.cuda, name, fn)
    monkeypatch.setattr(tr.AutoTokenizer, "from_pretrained", staticmethod(lambda *a, **k: _Tok()))
    import bitsandbytes
    monkeypatch.setattr(bitsandbytes.optim, "AdamW8bit", torch.optim.AdamW)
    from experts4bit_qlora import loader
    real_load = loader.load_moe_4bit_streaming
    monkeypatch.setattr(loader, "load_moe_4bit_streaming",
                        lambda path, dev, dt, **kw: real_load(path, "cpu", torch.float32, **{**kw, "pin": False}))
    from experts4bit_qlora.engines import down_skip, train_determinism
    from torch.utils import deterministic
    fill = deterministic.fill_uninitialized_memory
    box, red = _module("dsk_box"), _module("dsk_reduce")
    real_pad, real_encode = box.pad, box.encode
    monkeypatch.setattr(box, "pad", lambda mb, pad_id, device: real_pad(mb, pad_id, "cpu"))
    monkeypatch.setattr(box, "encode", lambda tok, ex, seq=128: real_encode(tok, ex, seq=seq))
    monkeypatch.setattr(box, "TIMED", 1)
    monkeypatch.setattr(red, "TIMED_REG", 1)
    model = tmp_path / "dsk-tiny"
    _checkpoint(str(model))
    g = torch.Generator().manual_seed(1)
    words = ["alpha", "beta", "gamma", "delta", "sigma", "omega"]
    rows = [{"instruction": " ".join(words[int(i)] for i in torch.randint(0, 6, (3,), generator=g)), "input": "",
             "output": " ".join(words[int(i)] for i in torch.randint(0, 6, (4,), generator=g))} for _ in range(120)]
    (tmp_path / "data.json").write_text(json.dumps(rows))
    down_skip.reset_down_skip()
    yield box, red, model, tmp_path
    for var in set(os.environ) - set(environ):
        del os.environ[var]
    os.environ.update(environ)
    ckpt_offload.CKPT_OFFLOAD_STATS.clear()
    ckpt_offload.CKPT_OFFLOAD_STATS.update(ckpt_stats)
    down_skip.reset_down_skip()
    train_determinism.STATE["enabled"] = False
    deterministic.fill_uninitialized_memory = fill
    torch.use_deterministic_algorithms(False)


def test_the_box_and_the_reducer_end_to_end(cpu_box, monkeypatch):
    # DSK registers the synchronous path's stagings: backward prefetch and the backward index cache, on by default in an
    # offloaded layer_major_step since lanes BIX (#2303) and BXS (#2307), are set off for this test
    monkeypatch.setenv("E4B_BACKWARD_PREFETCH", "0")
    monkeypatch.setenv("E4B_BACKWARD_INDEX_CACHE", "0")
    box, red, model, tmp = cpu_box
    out = tmp / "out"
    out.mkdir()
    assert box.main(["--model", str(model), "--data", str(tmp / "data.json"), "--outdir", str(out), "--dry"]) == 0
    recs, probe, census, err = red.load(str(out))
    assert err is None and all(recs.values()) and all(probe.values())
    for t, r in {**recs, **probe}.items():
        assert not any(r.get(k) for k in ("oom", "check_error", "error")), (t, r.get("error"), r.get("traceback"))
    wu = recs["L_off_a"]["warmup"]
    assert wu["probes_1"] == 2 and wu["probe_failures_1"] == 0 and wu["layer_major_probes_1"] == 0
    v = red.reduce(recs, probe, census, err, "a" * 40, dry=True)
    assert v["verdict"] == "VALID", v.get("reasons")
    assert v["P1"]["L"]["verdict"] == "HELD" and v["P1"]["A"]["verdict"] == "HELD", v["P1"]
    for k in ("L", "A"):
        rep = v["P1"][k]["report"]
        assert rep["step0_identity_set_equal"] and rep["step0_byte_equal"] >= 4 and rep["step0_rel_diff_rest"]["n"] >= 1
        assert rep["step0_rel_diff_rest"]["max"] < 5e-2
    assert v["P5"]["verdict"] == "HELD" and v["P4"]["verdict"] == "HELD"
    assert {k: v["P6"][k]["flagged_off_minus_on"] for k in "LA"} == {"L": 0, "A": 0}     # no sync debug on a CPU
    assert probe["PL_on_1"]["identity_set"] == sorted(
        f"model.layers.1.mlp.experts.{p}_lora_{m}" for p in ("gate_up", "down") for m in "AB")
