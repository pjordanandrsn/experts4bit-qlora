"""Lane XMB's kit (bench/xmb/, XMB-PREREG.md): the reducer's, the box's and the census's self-tests; the manifest template
against the registration and the runner; and a CPU rehearsal of the real box script and the real reducer, each as a real
process, on a tiny Qwen3-MoE with an offline character tokenizer (never a reading: the reducer must VOID it, and say why).
"""
import json
import os
import re
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XMB = os.path.join(ROOT, "bench", "xmb")
sys.path.insert(0, XMB)
sys.path.insert(0, os.path.join(ROOT, "bench", "p140"))

import xmb_reduce  # noqa: E402
from manifest_guard import holds  # noqa: E402


def _read(*p):
    with open(os.path.join(ROOT, *p)) as f:
        return f.read()


def test_reducer_self_test():
    assert xmb_reduce.self_test() == 0


def test_box_and_census_self_tests():
    for script in ("xmb_box.py", "xmb_census.py"):
        r = subprocess.run([sys.executable, os.path.join(XMB, script), "--self-test"], capture_output=True, text=True,
                           timeout=300)
        assert r.returncode == 0 and "self-test OK" in r.stdout, (script, r.stdout, r.stderr)


def test_the_reducer_holds_the_registered_bars():
    prereg = _read("bench", "xmb", "XMB-PREREG.md")
    r = xmb_reduce
    assert (r.S_BAR, r.MEM_BAR, r.G1_BAR, r.G2_BAR, r.N3_BAR) == (1.05, 25_769_803_776, 1e-2, 0.9, 0.02)
    assert (r.SELF_LO, r.SELF_HI, r.STAGE0, r.STEADY, r.N_LAYERS, r.TIMED) == (0.97, 1.03, 96, 95, 48, 32)
    assert r.BANDS == {4: (1.07, 1.55), 2: (1.04, 1.32)}
    for text in ("**24 GiB** (25,769,803,776 B)", "| `S_g < 1.05` | NO_GAIN |", "S_4 in [1.07, 1.55]", "S_2 in [1.04, 1.32]",
                 "at least **0.9**", "relative **1e-2**", "outside **[0.97, 1.03]**"):
        assert text in prereg, text
    assert r.expected_xmb(2) == {"dispatches": 192, "micro_batches": 384}
    assert r.expected_xmb(4) == {"dispatches": 96, "micro_batches": 384}
    run = _read("bench", "xmb", "xmb_run.sh")
    assert f"GNF4_PIN={r.PINS['gnf4_commit']}" in run and f"QWEN_REV={r.PINS['model_revision']}" in run
    assert "DATA_SHA=68e3d31c194ebd8fee4330808a46642f443aecf4e16b78e5eb39fd21b16079c5" in run
    assert "DATA_SHA=68e3d31c194ebd8fee4330808a46642f443aecf4e16b78e5eb39fd21b16079c5" in _read("bench", "p140", "p140_run.sh")


def test_manifest_template():
    m = json.loads(_read("bench", "xmb", "xmb_manifest_template.json"))
    run = _read("bench", "xmb", "xmb_run.sh")
    assert m["preregistration"] == "experts4bit-qlora bench/xmb/XMB-PREREG.md, at the launch commit"
    assert m["work_id"] == "experts4bit-qlora#2245" and m["gpu"] == "RTX 5090"
    assert "heads" not in m and "heads" in m["lane_record"]["filled_at_launch"]
    assert m["lane_record"]["launcher_head"] == "9c918090918e02c5eb20c43a65efb9006274568a"
    assert m["est_usd"] <= m["usd_per_hour"] * m["wallclock_h"] and m["usd_per_hour"] <= 1.0
    worst = m["usd_per_hour"] * m["wallclock_h"] + m["download_gb"] * m["max_download_usd_per_gb"]
    assert abs(worst - m["lane_record"]["worst_usd"]) < 1e-9 and worst <= 6.0
    assert re.search(r"^MIN_DISK_GB=(\d+);", run, re.M).group(1) == str(m["lane_record"]["min_disk_gb"])
    assert [x["machine_id"] for x in m["exclude_vast_machines"]] == ["56838"]
    for g in m["guards"]:
        assert g["repo"] == "e4b" and holds(g["pattern"], _read(g["path"])), g
    staged = re.search(r'TC1_EXTRA_STAGE=\\?"([^"\\]+)', m["command"]).group(1).split()
    for f in staged:
        if not f.startswith("$HOME"):
            assert os.path.exists(os.path.join(ROOT, f)), f
    assert "TC1_RUNNER=xmb_run.sh" in m["command"] and "GNF4_SHA=" + xmb_reduce.PINS["gnf4_commit"] in m["command"]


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
    """The real box script on CPU (``--smoke``: fp32, nothing pinned, no fused path), then the real reducer. Every arm and the
    warm-up run; the change's counters show the grouping per arm; the reducer VOIDs the rehearsal and names why."""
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
    r = subprocess.run([sys.executable, os.path.join(XMB, "xmb_box.py"), "--smoke", "--model", str(model_dir), "--data",
                        str(tmp_path / "data.json"), "--outdir", str(out), "--revision", "tiny"],
                       capture_output=True, text=True, timeout=1800, env=env)
    assert r.returncode == 0, (r.stdout[-3000:], r.stderr[-3000:])
    warm = json.loads((out / "warmup.json").read_text())
    assert warm["error"] is None and [c["moe_group"] for c in warm["calls"]] == [1, 2, 4]
    assert warm["calls"][0]["guard"] is None and all(c["guard"]["moe_group"] == g for c, g in zip(warm["calls"][1:], (2, 4)))
    assert warm["self_compare"]["cosine"] == pytest.approx(1.0) and warm["heldout_untrained"] > 0
    layers = 3
    for tag in xmb_reduce.TAGS:
        a = json.loads((out / f"arm_{tag}.json").read_text())
        g = int(tag[1])
        assert a["adapter_sha_at_start"] == a["adapter_sha_snapshot"] == warm["adapter_sha_snapshot"]
        assert len(a["steps"]) == 34 and "oom" not in a and len(a["step0_losses"]) == 4
        want = {"dispatches": 0, "micro_batches": 0} if g == 1 else {"dispatches": 2 * layers * -(-4 // g),
                                                                       "micro_batches": 2 * layers * 4}
        assert all(s["xmb"] == want for s in a["steps"]), (tag, a["steps"][0]["xmb"])
        cmp0 = a["steps"][0]["grads_vs_ref"]
        assert cmp0["n_tensors"] > 0 and (cmp0["cosine"] == pytest.approx(1.0) if tag == "G1a" else cmp0["cosine"] > 0.9)
    v = subprocess.run([sys.executable, os.path.join(XMB, "xmb_reduce.py"), "--dir", str(out), "--out",
                        str(out / "verdict.json")], capture_output=True, text=True, timeout=300)
    assert v.returncode == 0, v.stderr
    verdict = json.loads((out / "verdict.json").read_text())
    assert verdict["verdict"] == "VOID"
    assert any("patched 0, not 48" in x for x in verdict["reasons"]) and any("off-pin" in x for x in verdict["reasons"])
