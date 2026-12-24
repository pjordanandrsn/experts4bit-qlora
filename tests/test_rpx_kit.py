"""Lane RPX's kit (bench/rpx/, RPX-PREREG.md, #2252): the reducer's and the box's self-tests; the bars, the order and the
counts against the registration and the runner; the manifest template; and a CPU rehearsal of the real box script and
the real reducer, each as a real process, on a tiny Qwen3-MoE with an offline character tokenizer (XMB's rehearsal by
named substitution; never a reading: the reducer must VOID it, and say why).
"""
import json
import os
import re
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RPX = os.path.join(ROOT, "bench", "rpx")
sys.path.insert(0, RPX)
sys.path.insert(0, os.path.join(ROOT, "bench", "p140"))

import rpx_reduce  # noqa: E402
from manifest_guard import holds  # noqa: E402


def _read(*p):
    with open(os.path.join(ROOT, *p)) as f:
        return f.read()


def test_reducer_self_test():
    assert rpx_reduce.self_test() == 0


def test_box_self_test():
    r = subprocess.run([sys.executable, os.path.join(RPX, "rpx_box.py"), "--self-test"], capture_output=True, text=True,
                       timeout=300)
    assert r.returncode == 0 and "self-test OK" in r.stdout, (r.stdout, r.stderr)


def test_the_box_and_the_reducer_agree_on_the_order():
    import importlib.util
    spec = importlib.util.spec_from_file_location("rpx_box", os.path.join(RPX, "rpx_box.py"))
    box = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(box)
    assert box.ARMS == rpx_reduce.ARMS and box.ROWS == rpx_reduce.ROWS and box.PROBE_TAGS == rpx_reduce.PROBE_TAGS
    assert all(box.order(s) == rpx_reduce.order(s) for s in range(34))
    assert box.recipe() == rpx_reduce.RECIPE


def test_the_reducer_holds_the_registered_bars():
    prereg = _read("bench", "rpx", "RPX-PREREG.md")
    r = rpx_reduce
    assert (r.RHO_HELD, r.RHO_FALSIFIED, r.GATE, r.PROD_MIN, r.I_SUB, r.I_SUPER) == (0.45, 0.60, 1.05, 0.65, 0.97, 1.03)
    assert (r.SELF_LO, r.SELF_HI, r.G1_BAR, r.G2_BAR, r.MEM_BAR) == (0.98, 1.02, 1e-2, 0.9, 16 * 2 ** 20)
    assert (r.N_LAYERS, r.STAGE0, r.STEADY, r.WARM, r.TIMED, r.STEPS, r.PROBE_STEPS) == (48, 96, 95, 2, 32, 34, 3)
    assert r.SYNC_DIFF == {"1": 191, "4": 47}
    assert r.BANDS == {"S_R1": (1.0029, 1.0120), "S_X4": (1.07, 1.55), "S_R4": (1.0008, 1.0045),
                       "S_both": (1.0708, 1.5570)}
    for text in ("**HELD** iff `rho_a <= 0.45` and `rho_b <= 0.45`", "**FALSIFIED** iff `rho_a >= 0.60` and `rho_b >= 0.60`",
                 "at least **0.65**", "inside **[0.98, 1.02]**", "relative **1e-2**",
                 "at least **0.9**", "at most **16 MiB**", "rows `0 1 3 2`, `1 2 0 3`, `2 3 1 0`, `3 0 2 1`",
                 "| `1off` | 384 | 0 | 0 | 0 | 384 |", "| `1on` | 192 | 192 | 192 | 1 | 193 |",
                 "| `4off` | 96 | 0 | 0 | 0 | 96 |", "| `4on` | 48 | 48 | 48 | 1 | 49 |",
                 "[1.0008, 1.0045]", "[1.0708, 1.5570]", "so **136**"):
        assert text in prereg, text
    amendment = _read("bench", "rpx", "RPX-PREREG-AMENDMENT-1.md")
    for text in ("`min(S_R1a, S_R1b)` at least **1.05**", "Vast machine **34917** is excluded",
                 "**A1.2 The self-pair band is unchanged: [0.98, 1.02]**"):
        assert text in amendment, text
    for arm, built in (("1off", 384), ("1on", 192), ("4off", 96), ("4on", 48)):
        assert r.plan_counts(arm)["built"] == built
    assert r.xmb_counts("4off") == {"dispatches": 96, "micro_batches": 384}
    run = _read("bench", "rpx", "rpx_run.sh")
    assert f"GNF4_PIN={r.PINS['gnf4_commit']}" in run and f"QWEN_REV={r.PINS['model_revision']}" in run
    assert "DATA_SHA=68e3d31c194ebd8fee4330808a46642f443aecf4e16b78e5eb39fd21b16079c5" in run
    assert "export CUBLAS_WORKSPACE_CONFIG=:4096:8" in run and r.PINS["cublas_workspace_config"] == ":4096:8"
    assert re.search(r"^PREMISE_PASSED=136 ", run, re.M)
    for f in ("test_route_plan_reuse.py", "test_layer_major.py", "test_offload_hold.py", "test_offload.py",
              "test_layer_major_xmb.py"):
        assert f"tests/{f}" in run, f


def test_manifest_template():
    m = json.loads(_read("bench", "rpx", "rpx_manifest_template.json"))
    run = _read("bench", "rpx", "rpx_run.sh")
    assert m["preregistration"] == "experts4bit-qlora bench/rpx/RPX-PREREG.md, at the launch commit"
    assert m["work_id"] == "experts4bit-qlora#2252" and m["gpu"] == "RTX 5090"
    assert "heads" not in m and "heads" in m["lane_record"]["filled_at_launch"]
    assert m["lane_record"]["launcher_head"] == "9c918090918e02c5eb20c43a65efb9006274568a"
    assert m["est_usd"] <= m["usd_per_hour"] * m["wallclock_h"] and m["usd_per_hour"] <= 1.0
    worst = m["usd_per_hour"] * m["wallclock_h"] + m["download_gb"] * m["max_download_usd_per_gb"]
    assert abs(worst - m["lane_record"]["worst_usd"]) < 1e-9 and worst <= 6.0
    assert re.search(r"^MIN_DISK_GB=(\d+);", run, re.M).group(1) == str(m["lane_record"]["min_disk_gb"])
    assert [x["machine_id"] for x in m["exclude_vast_machines"]] == ["56838", "34917"]
    for g in m["guards"]:
        assert g["repo"] == "e4b" and holds(g["pattern"], _read(g["path"])), g
    staged = re.search(r'TC1_EXTRA_STAGE=\\?"([^"\\]+)', m["command"]).group(1).split()
    for f in staged:
        if not f.startswith("$HOME"):
            assert os.path.exists(os.path.join(ROOT, f)), f
    assert "TC1_RUNNER=rpx_run.sh" in m["command"] and "GNF4_SHA=" + rpx_reduce.PINS["gnf4_commit"] in m["command"]


# ------------------------------------------------------------------------------------------------- the rehearsal --

def _tiny_checkpoint(d):
    torch = pytest.importorskip("torch")
    tr = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    from safetensors.torch import save_file

    chars = [chr(c) for c in range(32, 127)] + ["\n"]
    vocab = {"<unk>": 0, "</s>": 1, **{c: i + 2 for i, c in enumerate(chars)}}
    tk = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="<unk>"))
    tk.pre_tokenizer = tokenizers.pre_tokenizers.Split(pattern="", behavior="isolated")
    tok = tr.PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="</s>", unk_token="<unk>")
    tok.save_pretrained(d)
    torch.manual_seed(0)
    model = tr.Qwen3MoeForCausalLM(tr.Qwen3MoeConfig(
        hidden_size=128, intermediate_size=256, moe_intermediate_size=128, num_hidden_layers=3, num_attention_heads=4,
        num_key_value_heads=2, head_dim=32, num_experts=8, num_experts_per_tok=2, vocab_size=len(vocab),
        decoder_sparse_step=1, mlp_only_layers=[], max_position_embeddings=4096, tie_word_embeddings=False))
    new = {}
    for k, v in model.state_dict().items():
        if k.endswith("experts.gate_up_proj"):
            base = k[: -len("gate_up_proj")]
            for e in range(v.shape[0]):
                g, u = v[e].chunk(2, dim=0)
                new[f"{base}{e}.gate_proj.weight"] = g
                new[f"{base}{e}.up_proj.weight"] = u
        elif k.endswith("experts.down_proj"):
            base = k[: -len("down_proj")]
            for e in range(v.shape[0]):
                new[f"{base}{e}.down_proj.weight"] = v[e]
        else:
            new[k] = v
    save_file({k: v.to(torch.bfloat16).contiguous().clone() for k, v in new.items()}, os.path.join(d, "model.safetensors"))
    with open(os.path.join(d, "model.safetensors.index.json"), "w") as f:
        json.dump({"weight_map": {k: "model.safetensors" for k in new}}, f)
    model.config.save_pretrained(d)


def test_cpu_rehearsal_of_the_box_and_the_reducer(tmp_path):
    """The real box script on CPU (``--smoke``: fp32, nothing pinned, no fused path), then the real reducer. The warm-up,
    the census, the 34 x 8 interleaved presentations in the registered order and the probe all run; the change's dispatch
    counters show the grouping per presentation (the CPU path builds no fused plan, so the plan counters read 0); the
    probe's controls reproduce; the reducer VOIDs the rehearsal and names why."""
    pytest.importorskip("bitsandbytes")
    model_dir = tmp_path / "tiny"
    model_dir.mkdir()
    _tiny_checkpoint(str(model_dir))
    rows = [{"instruction": f"say {i % 7} things", "input": "", "output": f"ok {i}"} for i in range(400)]
    (tmp_path / "data.json").write_text(json.dumps(rows))
    out = tmp_path / "out"
    out.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("E4B_", "GNF4_", "NF4_QLORA_"))}
    env["PYTHONPATH"] = ROOT + os.pathsep + env.get("PYTHONPATH", "")
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"          # the runner's; the probe's deterministic mode reads it
    r = subprocess.run([sys.executable, os.path.join(RPX, "rpx_box.py"), "--smoke", "--model", str(model_dir), "--data",
                        str(tmp_path / "data.json"), "--outdir", str(out), "--revision", "tiny"],
                       capture_output=True, text=True, timeout=3000, env=env)
    assert r.returncode == 0, (r.stdout[-3000:], r.stderr[-3000:])
    layers = 3
    warm = json.loads((out / "warmup.json").read_text())
    assert warm["error"] is None and [c["arm"] for c in warm["calls"]] == list(rpx_reduce.ARMS)
    assert [c["guard"] is not None for c in warm["calls"]] == [False, False, True, False]
    census = json.loads((out / "census.json").read_text())
    assert census["error"] is None and set(census["arms"]) == set(rpx_reduce.ARMS)
    speed = json.loads((out / "speed.json").read_text())
    assert speed["error"] is None and len(speed["steps"]) == 34
    assert speed["adapter_sha_at_start"] == speed["adapter_sha_snapshot"]
    for s, st in enumerate(speed["steps"]):
        assert [(p["arm"], p["draw"]) for p in st["presentations"]] == rpx_reduce.order(s)
        for p in st["presentations"]:
            assert p["xmb"] == rpx_reduce.xmb_counts(p["arm"], n=layers), (s, p["arm"], p["xmb"])
            assert p["rpr"]["built"] == 0 and p["rpr"]["reused"] == 0          # no fused path on CPU: no plan
    p0 = speed["steps"][0]["presentations"]
    assert p0[0]["arm"] == "1off" and p0[0]["draw"] == "a" and p0[0]["grads_vs_ref"]["cosine"] == pytest.approx(1.0)
    assert all(p["grads_vs_ref"]["cosine"] > 0.9 for p in p0)
    for g in "14":                                   # step 0's same-g losses are the same bytes (the forward is)
        assert len({tuple(p["losses_hex"]) for p in p0 if p["arm"].startswith(g)}) == 1
    probe = json.loads((out / "probe.json").read_text())
    assert probe["error"] is None and set(probe["arms"]) == set(rpx_reduce.PROBE_TAGS)
    assert all(a.get("error") is None and len(a["steps"]) == 3 for a in probe["arms"].values())
    v = subprocess.run([sys.executable, os.path.join(RPX, "rpx_reduce.py"), "--dir", str(out), "--out",
                        str(out / "verdict.json")], capture_output=True, text=True, timeout=300)
    assert v.returncode == 0, v.stderr
    verdict = json.loads((out / "verdict.json").read_text())
    assert verdict["verdict"] == "VOID"
    assert any("patched 0, not 48" in x for x in verdict["reasons"]) and any("off-pin" in x for x in verdict["reasons"])
    assert verdict["P5"]["verdict"] == "HELD"
    # on CPU the probe's binding cannot hold (no plans are built), so P1 reads UNTESTED and says why
    assert verdict["P1"]["verdict"] == "UNTESTED" and "binding" in json.dumps(verdict["P1"])
